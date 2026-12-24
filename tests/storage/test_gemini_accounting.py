from pathlib import Path
from uuid import uuid4
import json
from alembic import command
from alembic.config import Config
import sqlalchemy as sa
from llm_client import LLMClient
from llm_client.providers.base import ChatResult, Usage
from llm_client.storage import models as m
from llm_client.storage.database import create_sqlite_engine


def test_g11_existing_db_and_restart_export(tmp_path,run_client):
    path=tmp_path/"prior.sqlite3"
    cfg=Config(str(Path(__file__).resolve().parents[2]/"alembic.ini"));cfg.attributes["database_path"]=path
    command.upgrade(cfg,"0004")
    root=tmp_path/"project";root.mkdir()
    with LLMClient(tmp_path,database=path,provider_factory=run_client.factory) as client:
        project=client.register_project(root); session=client.create_session(project.id)
    engine=create_sqlite_engine(path)
    old=uuid4()
    with engine.begin() as conn:
        conn.execute(sa.insert(m.LLMRequest).values(id=old,session_id=session.id,status="COMPLETED",profile_name="old",provider="openai_compat",model_name="old",parameters={},plan_metadata={"old_version":True},prompt_tokens=2,completion_tokens=3,total_tokens=5,cost_usd_nano=123))
        conn.execute(sa.insert(m.Message),[dict(session_id=session.id,request_id=old,sequence_number=i,role=role,content=text) for i,role,text in [(1,"user","old question"),(2,"assistant","old answer")]])
    command.upgrade(cfg,"head");command.check(cfg)
    with engine.connect() as conn:
        assert conn.scalar(sa.select(m.LLMRequest.cost_usd_nano).where(m.LLMRequest.id==old))==123
        assert conn.scalar(sa.select(m.LLMRequest.plan_metadata).where(m.LLMRequest.id==old))=={"old_version":True}
        assert conn.exec_driver_sql("PRAGMA foreign_key_check").all()==[]
    engine.dispose()
    usage=Usage.from_native({"promptTokenCount":49,"candidatesTokenCount":3,"thoughtsTokenCount":45,"totalTokenCount":97})
    run_client.chat.return_value=ChatResult("new answer","stop",usage,reasoning="DO_NOT_PERSIST")
    rid=uuid4()
    pricing=tmp_path/"config/pricing.yaml"
    pricing.write_text("rates:\n  - provider: gemini\n    base_url: https://example.invalid/v1\n    model: test-cloud\n    effective_from: 2026-01-01\n    source: local\n    input: 1.50\n    output: 7.50\n",encoding="utf-8")
    with LLMClient(tmp_path,database=path,provider_factory=run_client.factory) as client:
        first=client.ask("new question",project_id=project.id,session_id=session.id,request_id=rid)
        original=first.output_path.read_bytes()
        assert first.cost_usd_nano==433500
    (tmp_path/"config/pricing.yaml").write_text("rates: []",encoding="utf-8")
    with LLMClient(tmp_path,database=path,provider_factory=run_client.factory) as client:
        state=client.ask("new question",project_id=project.id,session_id=session.id,request_id=rid)
        assert state.stats.usage().adapter=="gemini_native" and state.stats.usage().reasoning==45
        assert state.stats.usage_details["accounted_total"]==97
        assert state.cost_usd_nano==433500 and state.tariff.input=="1.50"
        assert client.export_answer(rid,project_id=project.id,overwrite=True).read_bytes()==original
        assert b"DO_NOT_PERSIST" not in original
    assert run_client.factory.call_count==1


def test_g12_mixed_accounting_and_json_v2(tmp_path,run_client):
    db=tmp_path/"mixed.sqlite3";cfg=Config(str(Path(__file__).resolve().parents[2]/"alembic.ini"));cfg.attributes["database_path"]=db
    command.upgrade(cfg,"head")
    project=tmp_path/"project";project.mkdir()
    a=Usage.from_api({"prompt_tokens":49,"completion_tokens":3,"total_tokens":128})
    b=Usage.from_native({"promptTokenCount":49,"candidatesTokenCount":3,"thoughtsTokenCount":45,"totalTokenCount":97})
    run_client.chat.side_effect=[ChatResult("answer1","stop",a),ChatResult("answer2","stop",b)]
    with LLMClient(tmp_path,database=db,provider_factory=run_client.factory) as client:
        pr=client.register_project(project); ss=client.create_session(pr.id)
        for task in ("one","two"):
            client.ask(task,project_id=pr.id,session_id=ss.id)
        row=client.stats(project_id=pr.id,session_id=ss.id).total
        assert row.total_tokens==row.accounted_tokens==225 and row.unattributed_tokens==76
        assert row.reasoning_tokens==45 and row.reasoning_known==1
        assert row.cost_unknown==2 and row.cost_usd_nano is None
    run_client.chat.side_effect=None;run_client.chat.return_value=ChatResult("json answer","stop",b,reasoning="DO_NOT_PERSIST")
    result=run_client.client.ask("json task")
    data=json.loads(result.session_path.read_text(encoding="utf-8"))
    assert data["version"]==2 and data["messages"][-1]["usage"]=={"prompt":49,"completion":3,"total":97}
    assert data["messages"][-1]["usage_details"]["counts"]["reasoning"]==45
    assert "DO_NOT_PERSIST" not in str(data)
    prior=data["messages"][-1]["usage_details"]
    second=run_client.client.ask("json second")
    reopened=json.loads(second.session_path.read_text(encoding="utf-8"))
    assert reopened["messages"][-3]["usage_details"]==prior


def test_g12_partial_cache_tool_metadata(tmp_path, run_client):
    from llm_client.usage import UsageComparison
    from llm_client import format_report
    from typer.testing import CliRunner
    from llm_client import cli
    db=tmp_path/"partial.sqlite3"
    cfg=Config(str(Path(__file__).resolve().parents[2]/"alembic.ini"))
    cfg.attributes["database_path"]=db
    command.upgrade(cfg,"head")
    root=tmp_path/"project"; root.mkdir()
    data=[Usage.from_native({"toolUsePromptTokenCount":7}),
          Usage.from_native({"cachedContentTokenCount":0}), Usage.from_native({})]
    run_client.chat.side_effect=[ChatResult("answer","stop",usage) for usage in data]
    with LLMClient(tmp_path,database=db,provider_factory=run_client.factory) as client:
        project=client.register_project(root); session=client.create_session(project.id)
        for _ in data:
            client.ask("task",project_id=project.id,session_id=session.id)
        row=client.stats(session_id=session.id).total
        assert (row.partial,row.missing,row.complete)==(2,1,0)
        assert row.tool_tokens==7 and row.tool_known==1
        assert [UsageComparison.from_usage(None,u).status for u in data]==["partial","partial","missing"]
        report = format_report(client.stats(session_id=session.id))
        assert "частичная 2" in report and "отсутствует 1" in report
    result = CliRunner().invoke(cli.app, ["stats", "--database", str(db), "--session-id", str(session.id)])
    assert result.exit_code == 0 and "частичная 2" in result.output


def test_g12_old_cached_zero_is_partial(tmp_path,run_client):
    db=tmp_path/"old.sqlite3"
    cfg=Config(str(Path(__file__).resolve().parents[2]/"alembic.ini"))
    cfg.attributes["database_path"]=db
    command.upgrade(cfg,"0004")
    root=tmp_path/"project"; root.mkdir()
    with LLMClient(tmp_path,database=db,provider_factory=run_client.factory) as client:
        project=client.register_project(root); session=client.create_session(project.id)
    engine=create_sqlite_engine(db); rid=uuid4()
    with engine.begin() as conn:
        conn.execute(sa.insert(m.LLMRequest).values(id=rid,session_id=session.id,status="COMPLETED",
            profile_name="old",provider="openai_compat",model_name="old",parameters={},
            plan_metadata={"cached_tokens":0},cost_usd_nano=123))
    engine.dispose()
    with LLMClient(tmp_path,database=db,provider_factory=run_client.factory) as client:
        result=client.ask("task",project_id=project.id,session_id=session.id,request_id=rid)
        assert result.stats.usage().cached==0 and result.usage_comparison.status=="partial"
        assert result.cost_usd_nano==123
        assert client.stats(session_id=session.id).total.partial==1
    run_client.factory.assert_not_called()
