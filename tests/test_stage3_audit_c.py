"""Независимые диагностические сценарии этапа 3 версии 0.7.0.

Подмены производятся только в памяти или на тестовых данных pytest.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import socket
from statistics import median
import subprocess
import sys
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

import rag_benchmark as rb
from llm_client import LLMClient, SearchIndex
from llm_client.search_index import SearchHit
from llm_client.retrieval import _render


def hash_text(text):
    return sha256(text.encode("utf-8")).hexdigest()


def file_hit(text="__needle", start=2, source_text="xx__needle__"):
    return SearchHit(uuid4(), rb.PID, "file", 0, start, start+len(text), hash_text(text),
                     hash_text(source_text), text, file_version_id=uuid4(), path="sample.py",
                     start_line=1, end_line=1, start_column=1)


def history_hit():
    q="Искусственный вопрос"
    a="Искусственный ответ"
    return SearchHit(uuid4(), rb.PID, "message", 0, 0, len(a), hash_text(a), hash_text(a), a,
                     session_id=rb.PAST, message_id=rb.message_id(rb.PAST, 0, True), sequence_number=2,
                     role="assistant", question_id=rb.message_id(rb.PAST, 0), question=q,
                     historical=True, question_sha256=hash_text(q), answer_sha256=hash_text(a))


def witness():
    return dict(id="needle",source="sample.py",source_sha256=hash_text("xx__needle__"),
                start=4,end=10,anchor="needle")


def plan_with(text, role="user"):
    return SimpleNamespace(messages=[dict(role=role, content=text)])


@pytest.mark.parametrize("invalid", ["absolute", "alias"])
def test_c01_reject_before_any_io(tmp_path, monkeypatch, invalid):
    spec=rb.read_fixture()
    name=str(tmp_path/"unexpected.txt") if invalid=="absolute" else "ambiguous//name.txt"
    spec["files"][name]="X"
    spec["file_sha256"][name]=hash_text("X")
    calls=[]
    def no_io(*args, **kwargs):
        calls.append(True)
        raise AssertionError("Проверка должна завершиться до первого изменения")
    monkeypatch.setattr(Path,"mkdir",no_io)
    with pytest.raises((ValueError, AssertionError)):
        rb.setup(tmp_path,spec)
    assert not calls


@pytest.mark.parametrize("kind", ["offset","text_hash","foreign","stale"])
def test_c02_meets_must_reject_invalid_provenance(kind):
    hit=file_hit()
    assert rb.meets(hit,witness())
    if kind=="offset":
        hit=replace(hit,text="needle__",text_sha256=hash_text("needle__"))
    elif kind=="text_hash":
        hit=replace(hit,text_sha256="0"*64)
    elif kind=="foreign":
        hit=replace(hit,project_id=UUID(int=999))
    else:
        hit=replace(hit,is_current=False)
    assert not rb.meets(hit,witness()), f"Эталон засчитал недостоверное свидетельство: {kind}"


@pytest.mark.parametrize("kind", ["system_role","missing_close","altered_header"])
def test_c03_file_placed_must_validate_exact_data_block(kind):
    hit=file_hit()
    body=_render(hit,False).body
    assert rb.placed(hit,plan_with(body))
    if kind=="system_role":
        plan=plan_with(body,"system")
    elif kind=="missing_close":
        plan=plan_with(body.replace("===== КОНЕЦ sample.py =====",""))
    else:
        plan=plan_with(body.replace("] =====","] ложный заголовок"))
    assert not rb.placed(hit,plan), f"Недействительный файловый блок принят: {kind}"


def test_c03_history_placed_must_validate_correct_range_and_dialog():
    hit=history_hit()
    question=f"Исторический вопрос {hit.question_id}:\n{hit.question}\n"
    body=_render(hit,False).body
    assert rb.placed(hit,plan_with(question+body))
    bad=body.replace(str(hit.session_id),str(UUID(int=999))).replace(
        f"символы {hit.start_char}-{hit.end_char}","символы 800-900")
    assert not rb.placed(hit,plan_with(question+bad)), "Неверные диалог и координаты ответа засчитаны"


def test_c03_formfeed_is_not_line_break_in_real_protocol():
    # Продуктивный renderer считает только CR/LF концами строки.
    hit=file_hit("alpha\fbeta\n",start=0,source_text="alpha\fbeta\n")
    actual=_render(hit,False).body
    assert "1 | alpha\fbeta\n" in actual
    assert rb.placed(hit,plan_with(actual)), "Корректный переданный блок с FF ошибочно не засчитан"


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    base=tmp_path_factory.mktemp("stage3_actual")
    spec=rb.read_fixture()
    with rb.offline():
        rb.setup(base,spec)
        with LLMClient(base,database=base/"bench.sqlite3",provider_factory=rb.forbid_provider) as client, \
             SearchIndex(base/"bench.sqlite3",base_dir=base) as index:
            yield SimpleNamespace(base=base,spec=spec,client=client,index=index,
                 case=next(c for c in spec["cases"] if c["id"]=="past"))


def audit_mutation(env,monkeypatch,change):
    old=rb.preview
    observation={}
    def mutated(client,query,spec,**kwargs):
        plan=old(client,query,spec,**kwargs)
        change(plan,observation)
        return plan
    monkeypatch.setattr(rb,"preview",mutated)
    try:
        result=rb.measure(env.index,env.client,env.spec,env.case,"exact",1)
    except ValueError:
        assert observation, "Отказ произошёл ещё до изменения плана"
        return
    pytest.fail(f"Мутация не обнаружена: {observation}; результат={result['delivered']}, "
                f"оценка={result['estimated_tokens']}, число включённых={result['included_fragments']}")


def test_c04_actual_transport_budget_must_be_recounted(env,monkeypatch):
    from llm_client.context_manager import estimate_tokens
    def change(plan,obs):
        plan.messages[-1]["content"]+=" token"*10000
        obs["actual_tokens"]=sum(estimate_tokens(m["content"],1.0) for m in plan.messages)
        obs["budget"]=plan.prompt_budget
        assert obs["actual_tokens"]>obs["budget"]
    audit_mutation(env,monkeypatch,change)


def test_c04_reserve_and_usable_window_must_equal_spec(env,monkeypatch):
    def change(plan,obs):
        plan.max_output=1
        plan.usable_context=plan.prompt_budget+1
        obs["reserve"]=plan.max_output
        obs["expected"]=env.spec["output_reserve"]
    audit_mutation(env,monkeypatch,change)


def test_c05_excluded_flag_cannot_hide_actual_delivered_evidence(env,monkeypatch):
    def change(plan,obs):
        target=next(d for d in plan.search.decisions if d.included and d.path=="docs/export_resume.md")
        assert any("report_resume_marker" in m["content"] for m in plan.messages)
        obs["actual_block_present"]=True
        plan.search=replace(plan.search,decisions=tuple(
            replace(d,included=False,reason="budget",order=None) if d.chunk_id==target.chunk_id else d
            for d in plan.search.decisions))
    audit_mutation(env,monkeypatch,change)


def test_c05_duplicate_decisions_must_be_rejected(env,monkeypatch):
    def change(plan,obs):
        duplicate=next(d for d in plan.search.decisions if d.included)
        plan.search=replace(plan.search,decisions=(*plan.search.decisions,duplicate))
        obs["decisions"]=len(plan.search.decisions)
        obs["unique_ids"]=len({d.chunk_id for d in plan.search.decisions})
    audit_mutation(env,monkeypatch,change)


def test_c05_b07_control_must_not_report_zero_with_included_decision(env,monkeypatch):
    old=rb.preview
    seen=[]
    def changed(client,query,spec,**kwargs):
        plan=old(client,query,spec,**kwargs)
        if query=="select_history_pairs" and kwargs.get("search_limit")==1 and kwargs.get("search_exclude"):
            d=plan.search.decisions[0]
            assert d.reason=="excluded"
            plan.search=replace(plan.search,decisions=(replace(d,included=True),))
            seen.append(True)
        return plan
    monkeypatch.setattr(rb,"preview",changed)
    try:
        result=rb.controls(env.index,env.client,env.spec,env.base)
    except ValueError:
        assert seen, "Отказ произошёл до проверки B07"
        return
    assert seen
    pytest.fail(f"B07 объявил {result['b07_limit1_included']} включённых, хотя included=True")


def test_c06_report_digest_must_describe_loaded_snapshot(tmp_path,monkeypatch):
    path=tmp_path/"fixture.json"
    initial=rb.FIXTURE.read_bytes()
    path.write_bytes(initial)
    monkeypatch.setattr(rb,"FIXTURE",path)
    old=rb.setup
    def changed(base,spec):
        result=old(base,spec)
        edited=json.loads(initial)
        next(c for c in edited["cases"] if c["id"]=="past")["exact"]+=" edited"
        path.write_text(json.dumps(edited,ensure_ascii=False),encoding="utf-8")
        return result
    monkeypatch.setattr(rb,"setup",changed)
    result=rb.run_benchmark(1,case_ids={"past"},run_controls=False)
    assert result["fixture_sha256"]==sha256(initial).hexdigest(), (
        "Хеш отчёта относится к изменённому файлу, а оценивался исходный запрос")


def test_c06_frozen_identity_cannot_silently_change(tmp_path,monkeypatch):
    path=tmp_path/"fixture.json"
    data=rb.read_fixture()
    data["cases"][0]["ru"]+=" изменённый вопрос"
    path.write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
    monkeypatch.setattr(rb,"FIXTURE",path)
    # Изменена разметка/задача под тем же rag-070-1; хеши файлов не менялись.
    with pytest.raises((ValueError,AssertionError)):
        rb.read_fixture()


@pytest.mark.parametrize("function",["gethostbyname","gethostbyname_ex","gethostbyaddr","getnameinfo"])
def test_c07_all_dns_calls_blocked_without_network(function,monkeypatch):
    called=[]
    def fake(*args,**kwargs):
        called.append(True)
        return "synthetic"
    monkeypatch.setattr(socket,function,fake)
    with rb.offline():
        try:
            getattr(socket,function)("synthetic.invalid")
        except (AssertionError,RuntimeError,ValueError):
            pass
    assert not called, f"Вызов {function} дошёл до подставного DNS-резолвера"


def test_c08_limit_must_match_metric_cutoff(tmp_path,monkeypatch):
    data=rb.read_fixture()
    data["limit"]=1
    path=tmp_path/"fixture.json"
    path.write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
    monkeypatch.setattr(rb,"FIXTURE",path)
    with pytest.raises((ValueError,AssertionError)):
        rb.read_fixture()


def test_c08_optimized_python_must_not_skip_fixture_integrity(tmp_path):
    data=rb.read_fixture()
    data["file_sha256"][next(iter(data["file_sha256"]))]="0"*64
    path=tmp_path/"fixture.json"
    path.write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
    code=("from pathlib import Path; import rag_benchmark as r; "
          "r.FIXTURE=Path(__import__('sys').argv[1]); r.read_fixture()")
    run=subprocess.run([sys.executable,"-B","-O","-X","utf8","-c",code,str(path)],
                       cwd=Path(__file__).parent,capture_output=True,text=True,encoding="utf-8")
    assert run.returncode!=0,"python -O принял заведомо неверный хеш файла корпуса"


def test_control_current_manifest_and_published_summary():
    path=rb.ROOT/"docs/RAG_070_BASELINE.json"
    recorded=json.loads(path.read_text("utf-8"))
    data=rb.read_fixture()
    # Сырой отпечаток описывает исходный замер Windows; канонический переносим между ОС.
    assert recorded["fixture_sha256"] == "5c34c40d80a1c3635cdef39145a3cfdf0763328a5804881a08eea94574684a60"
    assert rb.read_snapshot(rb.FIXTURE)[1] == sha256(rb.FIXTURE.read_bytes()).hexdigest()
    assert recorded["version"]==data["version"]
    assert recorded["budget"]==data["prompt_budget"]
    assert recorded["reserve"]==data["output_reserve"]
    assert recorded["safety"]==data["safety"]
    assert recorded["limit"]==20==data["limit"]
    assert len(recorded["runs"])==20 and recorded["repeats"]==3
    assert len({(r["mode"],r["case"],r["variant"]) for r in recorded["runs"]})==20
    for label,metric in recorded["summary"].items():
        mode,variant=label.split("/")
        rows=[r for r in recorded["runs"] if r["mode"]==mode and r["variant"]==variant]
        assert len(rows)==5 and metric["evidence_total"]==19
        recall={str(k):sum(rank is not None and rank<=k for r in rows for rank in r["evidence_ranks"].values())
                for k in (1,5,10,20)}
        reasons=Counter(reason for r in rows for reason in r["delivered"].values())
        assert metric["recall_counts"]==recall
        assert metric["delivered"]==reasons["delivered"] and metric["reasons"]==reasons
        assert metric["complete_top20"]==sum(all(rank is not None and rank<=20 for rank in r["evidence_ranks"].values()) for r in rows)
        assert metric["complete_context"]==sum(all(v=="delivered" for v in r["delivered"].values()) for r in rows)
        assert metric["precision_top20"]==round(sum(r["relevant_top20"] for r in rows)/max(1,sum(r["candidates"] for r in rows)),6)
        rrs=[1/min((rank for rank in r["evidence_ranks"].values() if rank is not None and rank<=20),default=float("inf")) for r in rows]
        assert metric["mean_reciprocal_rank"]==round(sum(rrs)/len(rows),6)
        for group in ("search","preview"):
            assert metric[f"{group}_median_of_query_medians_ms"]==round(median(r[group]["median_ms"] for r in rows),2)
            for r in rows:
                t=r[group]
                assert t["n"]==3 and 0<t["min_ms"]<=t["median_ms"]<=t["max_ms"]
        for r in rows:
            assert r["estimated_tokens"]+r["remaining_tokens"]==recorded["budget"]
            assert r["query"]==next(c for c in data["cases"] if c["id"]==r["case"])[variant]


def test_control_ignored_corpus_and_results():
    from llm_client.file_policy import FilePolicy
    from llm_client.project_loader import scan_project
    policy=FilePolicy()
    for path in ("tests/fixtures/rag_070.json","docs/RAG_070_BASELINE.json","rag_070_result.json"):
        assert policy.reason(rb.ROOT/path)=="исключён по .llmignore"
    allowed=set(scan_project(rb.ROOT,log=lambda _:None))
    assert rb.ROOT/"tests/fixtures/rag_070.json" not in allowed
    assert rb.ROOT/"docs/RAG_070_BASELINE.json" not in allowed
    assert rb.ROOT/"docs/RAG_070_BASELINE.md" in allowed


def test_control_native_missing_fts_branch():
    # Вложенный fallback имитирует машину, на которой FTS5 вообще недоступен.
    with rb.no_fts():
        result=rb.run_benchmark(1,case_ids={"past"},run_controls=False)
    assert not result["native_fts"]
    assert {(r["mode"],r["variant"]) for r in result["runs"]}=={("no_fts","ru"),("no_fts","exact")}
    exact=next(r for r in result["runs"] if r["variant"]=="exact")
    assert exact["delivered"]=={"doc":"delivered","answer":"not_ranked"}



def test_c08_changed_limit_must_not_mislabel_top20_precision(env):
    spec=deepcopy(env.spec)
    spec["limit"]=1
    evidence=rb.gold(spec,env.case)
    expanded=rb.raw(env.index,env.case["exact"],20)
    expected=sum(any(rb.meets(h,g) for g in evidence) for h in expanded.hits)
    if expected<2:
        pytest.skip("Для контроля требуются два релевантных результата FTS5")
    try:
        measured=rb.measure(env.index,env.client,spec,env.case,"exact",1)
    except (ValueError,AssertionError):
        return
    assert measured["relevant_top20"]==expected, (
        f"Полноразмерный top20={expected}, но поле relevant_top20={measured['relevant_top20']} "
        f"при лимите кандидатов {spec['limit']}")


def test_control_published_markdown_and_frozen_sources():
    spec=rb.read_fixture()
    recorded=json.loads((rb.ROOT/"docs/RAG_070_BASELINE.json").read_text("utf-8"))
    text=(rb.ROOT/"docs/RAG_070_BASELINE.md").read_text("utf-8")
    labels={"fts/ru":"FTS5 / русский","fts/exact":"FTS5 / имена",
            "no_fts/ru":"Без FTS5 / русский","no_fts/exact":"Без FTS5 / имена"}
    for key,label in labels.items():
        lines=[l for l in text.splitlines() if l.startswith(f"| {label} |")]
        assert len(lines)==2
        cells=[c.strip() for c in lines[0].strip("|").split("|")]
        stat=recorded["summary"][key]
        expected=[label,*[f"{stat['recall_counts'][str(k)]}/19" for k in (1,5,10,20)],
                  f"{stat['delivered']}/19 ({100*stat['delivered']/19:.1f}%)".replace(".",","),
                  f"{stat['complete_context']}/5",f"{100*stat['precision_top20']:.1f}%".replace(".",","),
                  f"{stat['mean_reciprocal_rank']:.3f}",
                  f"{stat['search_median_of_query_medians_ms']:.2f}".replace(".",","),
                  f"{stat['preview_median_of_query_medians_ms']:.2f}".replace(".",",")]
        assert cells==expected,(cells,expected)
        reasons=stat["reasons"]
        assert [c.strip() for c in lines[1].strip("|").split("|")]==[
            label,*[str(reasons.get(x,0)) for x in ("delivered","not_ranked","candidate_limit","budget","fts_missing")]]
    # Контролируем неизменность образца, но не запрещаем дальнейшие правки настоящего проекта.
    fixed_sources = [n for n in spec["files"] if n.startswith(("src/", "tests/"))]
    assert len(fixed_sources) == 9
    for name in fixed_sources + ["docs/INTERFACES.md", "docs/ARCHITECTURE.md"]:
        assert hash_text(spec["files"][name]) == spec["file_sha256"][name]


@pytest.mark.parametrize("names", [
    ["A.py", "a.PY"], ["é.py", "e\\u0301.py"], ["Dir/a.py", "dir/b.py"], ["Dir", "Dir/a.py"],
    ["Dir/a.py", "dir"], ["a/../b.py"], ["NUL.txt"], ["AUX "],
    ["a//b"], ["a."], ["C:local.txt"], ["data:stream"], ["a\\b"],
])
def test_c01_pure_name_policy(names):
    from rag_fixture import check_paths
    with pytest.raises(ValueError):
        check_paths(names)


def test_c01_valid_layout_and_nonempty_base(tmp_path):
    from rag_fixture import check_paths, materialize
    check_paths(["a/lib.py","a/doc.md","b/lib.py"])
    (tmp_path/"keep.txt").write_text("Не менять",encoding="utf-8")
    with pytest.raises(ValueError,match="пустой"):
        materialize(tmp_path,rb.read_fixture())
    assert [p.name for p in tmp_path.iterdir()]==["keep.txt"]
    assert (tmp_path/"keep.txt").read_text("utf-8")=="Не менять"


def test_c01_link_attribute_checked_without_filesystem():
    from rag_fixture import no_link
    import stat
    for mode, attr in ((stat.S_IFLNK,0),(stat.S_IFDIR,stat.FILE_ATTRIBUTE_REPARSE_POINT)):
        fake=SimpleNamespace(lstat=lambda:SimpleNamespace(st_mode=mode,st_file_attributes=attr))
        with pytest.raises(ValueError,match="ссылки"):
            no_link(fake)


@pytest.mark.parametrize("change", ["version","fragment","role","question","answer","column"])
def test_c02_compare_to_registry_and_real_snapshot(env,change):
    from rag_oracle import verify_hits
    output=rb.raw(env.index,env.case["exact"],20)
    history=change in {"role","question","answer"}
    if history and not output.fts_available:
        pytest.skip("Для исторического текста требуется FTS5")
    hit=next(h for h in output.hits if (h.message_id is not None)==history)
    mutations={
        "version": {"file_version_id":UUID(int=7)}, "fragment":{"id":UUID(int=8)},
        "role":{"role":"user"}, "question":{"question": "другая пара"},
        "answer":{"answer_sha256":"a"*64}, "column":{"start_column":0},
    }
    bad=replace(hit,**mutations[change])
    with pytest.raises(ValueError):
        verify_hits(env.index,env.spec,replace(output,hits=(bad,)))


@pytest.mark.parametrize("source", ["первая\rвторая\n","первая\r\nвторая\r\n",
                                    "первая\fстрока","\n\n",
                                    "===== КОНЕЦ sample.py =====\nповтор","\u2028"])
def test_c03_complete_block_for_control_characters(source):
    hit=file_hit(source,start=0,source_text=source)
    block=_render(hit,False).body
    assert rb.placed(hit,plan_with(block))
    assert not rb.placed(hit,plan_with(block+" посторонний маркер"))


def test_c03_question_must_precede_answer_in_same_user_message():
    h=history_hit()
    b=_render(h,False).body
    q=f"Исторический вопрос {h.question_id}:\n{h.question}"
    assert not rb.placed(h,SimpleNamespace(messages=[{"role":"user","content":q},
                                                     {"role":"user","content":b}]))
    assert not rb.placed(h,plan_with(b+"\n\n"+q))
    assert rb.placed(h,plan_with(q+"\n\n"+b))


@pytest.mark.parametrize("kind", ["sections","request_limit","window","extra","history","reason"])
def test_c04_c05_consistency_not_just_totals(env,monkeypatch,kind):
    def change(plan,obs):
        obs[kind]=True
        if kind=="sections":
            plan.tokens_by_section["task"]+=1
            plan.tokens_by_section["system"]-=1
        elif kind=="request_limit":
            plan.parameters["max_tokens"]-=1
        elif kind=="window":
            plan.context_window+=1
        elif kind=="extra":
            plan.messages.insert(1,{"role":"assistant","content":""})
        elif kind=="history":
            plan.history_message_ids=()
        else:
            d=next(x for x in plan.search.decisions if x.included)
            plan.search=replace(plan.search,decisions=tuple(
                replace(x,reason="budget") if x.chunk_id==d.chunk_id else x for x in plan.search.decisions))
    audit_mutation(env,monkeypatch,change)


def test_c06_line_endings_same_manifest_different_snapshot(tmp_path):
    from rag_fixture import CANONICAL, validate_spec
    raw=rb.FIXTURE.read_bytes().replace(b"\r\n",b"\n")
    items=[]
    for i,bytes_ in enumerate((raw,raw.replace(b"\n",b"\r\n"))):
        path=tmp_path/f"{i}.json"
        path.write_bytes(bytes_)
        spec,actual=rb.read_snapshot(path)
        validate_spec(spec)
        assert actual==sha256(bytes_).hexdigest()
        assert hash_text(json.dumps(spec,sort_keys=True,ensure_ascii=False,separators=(",",":")))==CANONICAL
        items.append((spec,actual))
    assert items[0][0]==items[1][0] and items[0][1]!=items[1][1]


def test_c06_no_repeated_json_keys(tmp_path):
    path=tmp_path/"bad.json"
    path.write_text('{"limit":20,"limit":20}',encoding="utf-8")
    with pytest.raises(ValueError,match="повтор"):
        rb.read_snapshot(path)


def test_c07_guard_nested_restored_without_any_io():
    # Свойство собственного audit hook нужно проверять отдельно: более ранний
    # внешний hook вправе остановить sys.audit первым, своим типом исключения.
    code = """
import sys, socket
sys.path.insert(0,sys.argv[1])
from rag_fixture import offline
original=socket.getaddrinfo
event='socket.gethostbyname'
def synthetic_event():
    sys.audit(event,'offline.invalid')
synthetic_event()
with offline():
    protected=socket.getaddrinfo
    assert protected is not original
    with offline():
        assert socket.getaddrinfo is protected
    assert socket.getaddrinfo is protected
    try:
        synthetic_event()
    except AssertionError as exc:
        assert 'эталона' in str(exc)
    else:
        raise AssertionError('Событие внутри защиты не отклонено')
assert socket.getaddrinfo is original
synthetic_event()
a,b=offline(),offline()
a.__enter__()
b.__enter__()
a.__exit__(None,None,None)
assert socket.getaddrinfo is protected
b.__exit__(None,None,None)
assert socket.getaddrinfo is original
"""
    # Только синтетическое событие CPython, сетевой вызов не выполняется.
    run=subprocess.run([sys.executable,"-B","-I","-S","-X","utf8","-c",code,str(Path(__file__).parent)],
                       capture_output=True,encoding="utf-8")
    assert run.returncode == 0,run.stderr


@pytest.mark.parametrize("repeats", [False,0,-1,1.5,"1"])
def test_c08_reject_invalid_repeats_before_setup(repeats):
    with pytest.raises(ValueError,match="число измерений"):
        rb.run_benchmark(repeats)


@pytest.mark.parametrize("ids", [[],{"неизвестно"},"past",["past","past"],[None]])
def test_c08_reject_empty_or_invalid_selection(ids):
    with pytest.raises(ValueError,match="фильтр"):
        rb.run_benchmark(1,case_ids=ids)


@pytest.mark.parametrize(("key","value"), [("limit",20.0),("safety",True),("prompt_budget",6000),
                                           ("output_reserve",1000),("version","rag-070-2")])
def test_c08_strict_profile_and_versions(key,value):
    from rag_fixture import validate_spec
    spec=rb.read_fixture()
    spec[key]=value
    with pytest.raises(ValueError):
        validate_spec(spec)
