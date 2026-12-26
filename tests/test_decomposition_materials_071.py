"""D02–D03, D08 версии 0.7.1: автономный подбор материалов и границы бюджета."""
import copy
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from typer.testing import CliRunner

from llm_client import DecompositionPlan, LLMClient, MaterialPlanner, PlanError, SearchIndex
from llm_client import cli
from llm_client.settings import profiles
from llm_client.storage import models as m


def migrate(path):
    root = Path(__file__).resolve().parents[1]
    config = Config(str(root / "alembic.ini"))
    config.set_main_option("script_location", str(root / "migrations"))
    config.attributes["database_path"] = path
    command.upgrade(config, "head")


def setup_profile(base, budget=4000, *, merge=False, extra=None):
    data = {"default": "small", "profiles": {"small": {
        "provider": "openai_compat", "model": "small", "base_url": "https://example.invalid/v1",
        "api_key_env": None, "context_window": budget + 100,
        "usable_context": budget + 100, "max_output": 100, "tokenizer_safety": 1.0,
        "capabilities": {"merge_user_messages": merge},
    }}}
    if extra:
        data["profiles"]["another"] = dict(data["profiles"]["small"], api_key_env=extra)
    (base / "config").mkdir(exist_ok=True)
    (base / "config" / "models.yaml").write_text(json.dumps(data), encoding="utf-8")


class Lab:
    def __init__(self, base, db, root, pid, sid, other_pid, other_sid, foreign_session, factory):
        self.base, self.db, self.root, self.pid, self.sid = base, db, root, pid, sid
        self.other_pid, self.other_sid, self.foreign_session, self.factory = other_pid, other_sid, foreign_session, factory
        self.req = {"requirements": [
            {"id": "R1", "text": "Исправить расчёт отрицательного значения, CALCULATE_REQUIREMENT"},
            {"id": "R2", "text": "Отклонить отрицательный аргумент, VALIDATE_REQUIREMENT",
             "conditions": [{"subject": "input.accept_negative", "operator": "eq", "value": False}]},
            {"id": "R3", "text": "Проверить ноль и отрицательное значение, CHECK_REQUIREMENT"}]}
        self.plan = {"subtasks": [
            {"id": "tests", "task": "Проверить тесты отрицательных значений", "requirements": ["R3"],
             "depends_on": ["calculate", "validate"]},
            {"id": "calculate", "task": "Обновить calculator.total", "requirements": ["R1"],
             "depends_on": ["validate"]},
            {"id": "validate", "task": "Обновить validator.validate", "requirements": ["R2"],
             "depends_on": []}]}
        self.spec = {"steps": [
            {"id": "tests", "required": [{"path": "tests/test_negative.py"}]},
            {"id": "calculate", "required": [{"symbol": "calculator.total"}]},
            {"id": "validate", "required": [{"symbol": "validator.validate"}]}]}

    def prepare(self, spec=None, **options):
        return MaterialPlanner(self.db, base_dir=self.base).prepare(
            DecompositionPlan(self.req, self.plan), self.spec if spec is None else spec,
            project_id=self.pid, session_id=self.sid, **options)

    def index(self):
        with SearchIndex(self.db, base_dir=self.base) as idx:
            idx.refresh(self.pid, session_id=self.sid)

    def documents(self):
        paths = tuple(self.base / n for n in ("requirements.json", "plan.json", "materials.json"))
        for path, data in zip(paths, (self.req, self.plan, self.spec)):
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return paths


@pytest.fixture
def lab(tmp_path, monkeypatch, context):
    base = tmp_path / "client"
    base.mkdir()
    setup_profile(base)
    (base / "prompts").mkdir()
    (base / "prompts" / "analyst.md").write_text("Анализировать указанную подзадачу.", encoding="utf-8")
    (base / "prompts" / "alternate.md").write_text("Иная инструкция.", encoding="utf-8")
    monkeypatch.setattr(profiles, "load_dotenv", Mock())
    root = tmp_path / "calculator_project"
    root.mkdir()
    (root / "tests").mkdir()
    files = {
        "calculator.py": "from validator import validate\n\n"
                         "def total(value):\n    return validate(value) * 2  # CALCULATOR_BODY\n",
        "validator.py": "def validate(value):\n    return value  # VALIDATOR_BODY\n",
        "tests/test_negative.py": "from calculator import total\nfrom validator import validate\n\n"
                                  "def test_negative():\n    assert total(0) == 0  # NEGATIVE_TEST_BODY\n",
        "other.py": "def unrelated():\n    return 'calculator validate negative UNRELATED_BODY'\n",
    }
    for name, body in files.items():
        (root / name).write_text(body, encoding="utf-8")
    other = tmp_path / "other_project"
    other.mkdir()
    (other / "calculator.py").write_text("def total(x): return 'FOREIGN_PROJECT_BODY'\n", encoding="utf-8")
    db = tmp_path / "lab.sqlite3"
    migrate(db)
    factory = Mock(side_effect=AssertionError("В этапе 2 нельзя создавать провайдер"))
    with LLMClient(base, database=db, provider_factory=factory) as cl:
        pid = cl.register_project(root).id
        sid = cl.create_session(pid).id
        foreign_session = cl.create_session(pid).id
        other_pid = cl.register_project(other).id
        other_sid = cl.create_session(other_pid).id
        # Активный выбор не определяет область новой команды.
        cl.select_session(other_pid, other_sid)
    with SearchIndex(db, base_dir=base) as idx:
        with idx.factory.begin() as work:
            for current, label in ((sid, "OWN_HISTORY_BODY"), (foreign_session, "OTHER_SESSION_BODY")):
                for seq, role, content in ((1, "user", "calculator negative"), (2, "assistant", label)):
                    work.add(m.Message(id=uuid4(), session_id=current, sequence_number=seq,
                                       role=role, content=content, created_at=datetime.now(timezone.utc)))
        idx.refresh(pid, session_id=sid)
        idx.refresh(pid, session_id=foreign_session)
        idx.refresh(other_pid, session_id=other_sid)
    result = Lab(base, db, root, pid, sid, other_pid, other_sid, foreign_session, factory)
    yield result
    factory.assert_not_called()


def all_text(step):
    return "\n".join(message.content for message in step.messages)


def selected_paths(step):
    return {f.path for f in step.required_files} | {d.path for d in step.search.decisions if d.included}


def test_d02_d03_each_step_finds_its_source_and_related_tests_not_outsider(lab, monkeypatch):
    from llm_client import application, workflow, review
    forbidden = Mock(side_effect=AssertionError("Нельзя выполнять подзадачи"))
    monkeypatch.setattr(application.LLMClient, "run", forbidden)
    monkeypatch.setattr(application, "create_provider", forbidden)
    monkeypatch.setattr(workflow.WorkflowRunner, "start", forbidden)
    monkeypatch.setattr(review.ReviewRunner, "run", forbidden)
    original_files = {p: p.read_bytes() for p in lab.root.rglob("*.py")}
    original_db = sha256(lab.db.read_bytes()).digest()
    preview = lab.prepare()
    assert preview.ready
    assert (preview.project_id, preview.session_id) == (lab.pid, lab.sid)
    assert tuple(s.step_id for s in preview.steps) == ("validate", "calculate", "tests")
    expected = {"validate": ("validator.py","VALIDATE_REQUIREMENT"),
                "calculate": ("calculator.py","CALCULATE_REQUIREMENT"),
                "tests": ("tests/test_negative.py","CHECK_REQUIREMENT")}
    for step in preview.steps:
        filename, text = expected[step.step_id]
        assert [x.path for x in step.required_files] == [filename]
        assert selected_paths(step) == {"calculator.py","validator.py","tests/test_negative.py"}
        joined = all_text(step)
        assert text in joined and "UNRELATED_BODY" not in joined
        assert all(marker not in joined for marker in ("OWN_HISTORY_BODY","OTHER_SESSION_BODY","FOREIGN_PROJECT_BODY"))
        assert step.estimated_tokens <= preview.prompt_budget
        assert sum(len(msg.content) for msg in step.messages) == step.estimated_tokens
        assert step.required_tokens <= step.estimated_tokens
        assert step.search.status == "ready" and not step.search.include_history
        assert all(d.path != "other.py" for d in step.search.decisions)
    assert '"value": false' in all_text(preview.steps[0])
    assert "результатов пока нет" in all_text(preview.steps[1])
    assert sha256(lab.db.read_bytes()).digest() == original_db
    assert {p: p.read_bytes() for p in lab.root.rglob("*.py")} == original_files
    forbidden.assert_not_called()


@pytest.mark.parametrize("merge", [False, True])
def test_d08_exact_numeric_boundary_of_every_step_and_optional_budget(lab, merge):
    spec = copy.deepcopy(lab.spec)
    for row in spec["steps"]: row["include_related"] = False
    setup_profile(lab.base, merge=merge)
    control = lab.prepare(spec)
    required = {step.step_id: sum(len(m.content) for m in step.messages) for step in control.steps}
    assert control.ready and all(step.required_tokens == required[step.step_id] for step in control.steps)
    # Каждый шаг поочерёдно проверяется точно на своей границе и на токен ниже.
    for budget in {cost + offset for cost in required.values() for offset in (-1, 0)}:
        setup_profile(lab.base, budget, merge=merge)
        result = lab.prepare()
        assert result.prompt_budget == budget
        assert result.ready == all(value <= budget for value in required.values())
        for step in result.steps:
            value = required[step.step_id]
            assert step.required_tokens == value
            assert step.deficit == max(0, value-budget)
            if value > budget:
                assert step.status == "budget" and not step.messages and step.estimated_tokens is None
            else:
                assert step.status == "ready" and step.estimated_tokens <= budget
                assert step.estimated_tokens == sum(len(m.content) for m in step.messages)
                if value == budget:
                    assert selected_paths(step) == {f.path for f in step.required_files}


@pytest.mark.parametrize("kind", ["missing_path","missing_symbol","ambiguous","stale","blocked","deleted"])
def test_d08_required_unavailable_never_yields_partial_step(lab, kind):
    spec = copy.deepcopy(lab.spec)
    row = next(r for r in spec["steps"] if r["id"]=="validate")
    if kind == "missing_path":
        row["required"].append({"path":"not_indexed_728.json"})
    elif kind == "missing_symbol":
        row["required"].append({"symbol":"validator.not_present_728"})
    elif kind == "ambiguous":
        (lab.root/"duplicate.py").write_text("def validate(x): return x\n", encoding="utf-8")
        lab.index()
        row["required"]=[{"symbol":"validate"}]
    elif kind == "stale":
        (lab.root/"validator.py").write_text("def validate(x): return x + 1\n", encoding="utf-8")
    elif kind == "blocked":
        (lab.root/".llmignore").write_text("validator.py", encoding="utf-8")
    else:
        (lab.root/"validator.py").unlink()
    result = lab.prepare(spec)
    step = result.steps[0]
    assert not result.ready and step.status=="missing"
    assert not step.messages and not step.required_files and step.search is None
    assert step.required_tokens is None and step.deficit is None
    assert any(i.required and i.reason == ("ambiguous" if kind=="ambiguous" else "unavailable") for i in step.issues)
    assert "not_indexed_728" not in repr(step) and "not_present_728" not in repr(step)


def test_d03_explicit_optional_scope_and_limit_before_ranking(lab, monkeypatch):
    from llm_client import search_index
    monkeypatch.setattr(search_index, "_fts", lambda chunks, terms: (False, {}))
    spec = copy.deepcopy(lab.spec)
    for row in spec["steps"]:
        row["include_related"] = False
        row["optional"] = [{"path":"missing_optional_829.py"}]
        if row["id"] != "tests":
            row["optional"].append({"path":"tests/test_negative.py"})
    result = lab.prepare(spec, search_limit=1)
    assert result.ready
    for step in result.steps:
        assert step.search.fts_available is False
        assert all(not issue.required for issue in step.issues)
        assert selected_paths(step) == ({f.path for f in step.required_files} | {"tests/test_negative.py"})
        assert all(d.path != "other.py" for d in step.search.decisions)


def fragment(lab, project, sid, query, path=None, history=False):
    with SearchIndex(lab.db, base_dir=lab.base) as idx:
        hits = idx.search(project, query, session_id=sid, include_history=history,
                          include_files=not history, limit=30, use_active=False).hits
    return next(hit for hit in hits if (hit.path==path if not history else hit.historical and hit.role=="assistant"))


@pytest.mark.parametrize("case", ["valid","same_manual_file","stale","foreign","history","other_history","unknown"])
def test_required_chunk_uuid_is_scoped_and_counted(lab, case):
    spec=copy.deepcopy(lab.spec)
    row=next(r for r in spec["steps"] if r["id"]=="validate")
    row["include_related"]=False
    if case=="foreign":
        hit=fragment(lab,lab.other_pid,lab.other_sid,"total","calculator.py")
    elif case in ("history","other_history"):
        sid=lab.sid if case=="history" else lab.foreign_session
        hit=fragment(lab,lab.pid,sid,"OWN_HISTORY_BODY" if case=="history" else "OTHER_SESSION_BODY",history=True)
    else:
        hit=fragment(lab,lab.pid,lab.sid,"validate","validator.py")
    uid=uuid4() if case=="unknown" else hit.id
    row["required"]=([{"path":"validator.py"}] if case=="same_manual_file" else [])+[{"chunk_id":str(uid)}]
    if case=="stale":
        (lab.root/"validator.py").write_text("def validate(v):return v\n",encoding="utf-8")
    answer=lab.prepare(spec)
    step=answer.steps[0]
    if case in ("valid","same_manual_file"):
        assert step.status=="ready"
        decision=next(d for d in step.search.decisions if d.chunk_id==uid)
        assert decision.pinned
        if case=="valid":
            assert decision.included and "VALIDATOR_BODY" in all_text(step)
            assert not step.required_files
        else:
            assert not decision.included and decision.reason=="duplicate_manual"
            assert all_text(step).count("VALIDATOR_BODY")==1
        setup_profile(lab.base,step.required_tokens-1)
        result=lab.prepare(spec)
        assert result.steps[0].status=="budget" and result.steps[0].deficit==1
    else:
        assert not answer.ready and step.status=="missing"
        assert not step.messages and step.search is None
        assert step.issues[0].required and step.issues[0].reason=="unavailable"


@pytest.mark.parametrize("broken", ["missing_step","extra_step","duplicate_step","empty_required","unknown_field",
                                  "absolute_path","parent_path","wrong_id","double_anchor","invalid_uuid",
                                  "duplicate_anchor","bool_flag","optional_pin","same_required_optional","limit"])
def test_strict_separate_material_manifest_before_database(lab, broken, monkeypatch):
    from llm_client import decomposition_materials as module
    spec=copy.deepcopy(lab.spec)
    opts={}
    first=spec["steps"][0]
    if broken=="missing_step": spec["steps"].pop()
    elif broken=="extra_step": spec["steps"].append({"id":"unknown","required":[{"path":"x.py"}]})
    elif broken=="duplicate_step": spec["steps"].append(copy.deepcopy(first))
    elif broken=="empty_required": first["required"]=[]
    elif broken=="unknown_field": first["command"]="not a command"
    elif broken=="absolute_path": first["required"]=[{"path":"/outside.py"}]
    elif broken=="parent_path": first["required"]=[{"path":"../outside.py"}]
    elif broken=="wrong_id": first["id"]="../tests"
    elif broken=="double_anchor": first["required"]=[{"path":"a.py","symbol":"a"}]
    elif broken=="invalid_uuid": first["required"]=[{"chunk_id":"not-a-uuid"}]
    elif broken=="duplicate_anchor": first["required"]*=2
    elif broken=="bool_flag": first["include_related"]=1
    elif broken=="optional_pin": first["optional"]=[{"chunk_id":str(uuid4())}]
    elif broken=="same_required_optional": first["optional"]=list(first["required"])
    else: opts["search_limit"]=False
    monkeypatch.setattr(module,"CodeIndex",Mock(side_effect=AssertionError("Нет доступа к БД при неверном манифесте")))
    with pytest.raises(PlanError) as err: lab.prepare(spec,**opts)
    assert err.value.code in {"structure","material_structure"}


def test_wrong_dialog_or_project_rejected(lab):
    checked=DecompositionPlan(lab.req,lab.plan)
    planner=MaterialPlanner(lab.db,base_dir=lab.base)
    for pid,sid in ((lab.pid,lab.other_sid),(uuid4(),lab.sid),(lab.pid,uuid4())):
        with pytest.raises(PlanError) as err:
            planner.prepare(checked,lab.spec,project_id=pid,session_id=sid)
        assert err.value.code=="material_context"


def test_changes_during_preparation_do_not_publish_any_preview(lab,monkeypatch):
    from llm_client import decomposition_materials as module
    real=module.prepare_retrieval
    calls=[]
    def changed(*args,**kwargs):
        result=real(*args,**kwargs)
        calls.append(True)
        if len(calls)==1:
            (lab.root/".llmignore").write_text("calculator.py",encoding="utf-8")
        return result
    monkeypatch.setattr(module,"prepare_retrieval",changed)
    with pytest.raises(PlanError) as err:lab.prepare()
    assert err.value.code in {"material_changed","material_context"}
    assert "calculator.py" not in str(err.value)


def test_stage2_checks_all_configured_keys_not_only_selected_profile(lab, monkeypatch):
    # Синтетическая метка, не реальный ключ пользователя.
    fake="stage2_fixture_colour"
    name="LLMC_STAGE2_FIXTURE"
    setup_profile(lab.base,extra=name)
    monkeypatch.setenv(name,fake)
    (lab.root/"validator.py").write_text(f"def validate(v): return '{fake}'\n",encoding="utf-8")
    lab.index()
    result=lab.prepare()
    assert result.steps[0].status=="missing" and not result.steps[0].messages
    assert fake not in repr(result)


def test_cli_files_and_python_api_match_without_source_text_in_cli(lab):
    req, plan, spec=lab.documents()
    planner=MaterialPlanner(lab.db,base_dir=lab.base)
    a=lab.prepare()
    b=planner.prepare_files(req,plan,spec,project_id=lab.pid,session_id=lab.sid)
    assert a==b
    with pytest.raises(FrozenInstanceError):b.steps[0].messages[0].content="changed"
    opts=["decomposition-materials","--requirements",str(req),"--plan",str(plan),
          "--materials",str(spec),"--project-id",str(lab.pid),"--session-id",str(lab.sid),
          "--database",str(lab.db),"--base-dir",str(lab.base)]
    result=CliRunner().invoke(cli.app,opts)
    assert result.exit_code==0, result.output
    assert all(v in result.output for v in ("validator.py","calculator.py","tests/test_negative.py","Выполнение не запускалось."))
    assert not any(v in result.output for v in ("VALIDATOR_BODY","CALCULATOR_BODY","NEGATIVE_TEST_BODY","other.py","OWN_HISTORY_BODY"))
    setup_profile(lab.base, min(s.required_tokens for s in a.steps)-1)
    result=CliRunner().invoke(cli.app,opts)
    assert result.exit_code!=0 and result.output.count("дефицит")==3
    assert "Все материалы готовы" not in result.output
    first=lab.spec["steps"][0]
    first["required"].append({"path":"missing-private-fixture-274.py"})
    spec.write_text(json.dumps(lab.spec),encoding="utf-8")
    result=CliRunner().invoke(cli.app,opts)
    assert result.exit_code!=0 and "не найдены обязательные материалы" in result.output
    assert "missing-private-fixture-274.py" not in result.output



def test_scoped_search_filters_before_limit_even_without_fts(lab,monkeypatch):
    from llm_client import search_index
    monkeypatch.setattr(search_index,"_fts",lambda chunks,terms:(False,{}))
    with SearchIndex(lab.db,base_dir=lab.base) as idx:
        global_top=idx.search(lab.pid,"unrelated tests/test_negative.py",session_id=lab.sid,
                              include_history=False,limit=1,use_active=False)
        scoped=idx.search(lab.pid,"unrelated tests/test_negative.py",session_id=lab.sid,
                          include_history=False,limit=1,use_active=False,
                          _allowed_paths=frozenset({"tests/test_negative.py"}))
    assert global_top.hits[0].path=="other.py"
    assert scoped.hits[0].path=="tests/test_negative.py"


def test_file_interface_refuses_revised_requirements_between_steps(lab,monkeypatch):
    paths=lab.documents()
    planner=MaterialPlanner(lab.db,base_dir=lab.base)
    real=planner._prepare_step
    marked=[]
    def changed(*args,**kwargs):
        result=real(*args,**kwargs)
        if not marked:
            data=copy.deepcopy(lab.req)
            data["requirements"].append({"id":"R4","text":"Новая обязательная проверка"})
            paths[0].write_text(json.dumps(data),encoding="utf-8")
            marked.append(True)
        return result
    monkeypatch.setattr(planner,"_prepare_step",changed)
    with pytest.raises(PlanError) as err:
        planner.prepare_files(*paths,project_id=lab.pid,session_id=lab.sid)
    assert err.value.code=="material_changed" and "requirements.json" not in str(err.value)


@pytest.mark.parametrize("kind", ["profile","prompt"])
def test_profile_or_instruction_drift_rejects_all_step_previews(lab, monkeypatch, kind):
    from llm_client import decomposition_materials as module
    actual=module.prepare_retrieval
    seen=[]
    def changed(*args,**kwargs):
        result=actual(*args,**kwargs)
        if not seen:
            if kind=="profile":
                setup_profile(lab.base, 3900)
            else:
                (lab.base/"prompts/analyst.md").write_text("Иная новая инструкция",encoding="utf-8")
            seen.append(True)
        return result
    monkeypatch.setattr(module,"prepare_retrieval",changed)
    with pytest.raises(PlanError) as err:lab.prepare()
    assert err.value.code=="material_changed"


def test_common_budget_error_retains_legacy_valueerror_and_numeric_details(context):
    from llm_client.context.builder import RequiredBudgetExceeded, build_messages
    import pickle
    with pytest.raises(ValueError) as err:
        build_messages(instruction="a",history=[],materials="",task="bc",budget=2,safety=1)
    original=err.value
    assert isinstance(original,RequiredBudgetExceeded)
    assert original.required==3 and original.budget==2 and original.deficit==1
    # Только собственное локальное исключение, не входной pickle.
    clone=pickle.loads(pickle.dumps(original))
    assert clone.args==original.args and clone.deficit==1



def test_long_search_hint_is_bounded_but_the_required_task_is_not_cut(lab):
    import re
    from llm_client.decomposition_materials import _search_hint
    task = " ".join(f"word{i}" for i in range(1000))
    hint = _search_hint({"calculator.py","tests/test_negative.py"}, task)
    assert len(hint) <= 4096 and len(set(re.findall(r"\w+", hint.casefold()))) <= 128
    lab.plan["subtasks"][2]["task"] = task
    setup_profile(lab.base, budget=20_000)
    preview = lab.prepare()
    assert preview.ready
    assert task in all_text(preview.steps[0])
