"""Статистика на временной SQLite без внешних вызовов."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from typer.testing import CliRunner

from llm_client import LLMClient, StatsRow, StoredSession, cli, format_report
from llm_client.storage import models as m
from llm_client.storage.database import create_sqlite_engine


@pytest.fixture
def journal(tmp_path):
    path = tmp_path / "report.sqlite3"
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    cfg.attributes["database_path"] = path
    command.upgrade(cfg, "head")
    provider = Mock(side_effect=AssertionError("Вызов модели при чтении"))
    engine = create_sqlite_engine(path)
    try:
        with LLMClient(tmp_path, database=path, provider_factory=provider) as client:
            projects = []
            for name in ("alpha", "beta"):
                root = tmp_path / name
                root.mkdir()
                projects.append(client.register_project(root).id)
            a, b = projects
            s1, s2, s3, empty = [client.create_session(pid).id for pid in (a, a, b, b)]
            yield SimpleNamespace(path=path, client=client, engine=engine, a=a, b=b,
                                  s1=s1, s2=s2, s3=s3, empty=empty)
            provider.assert_not_called()
    finally:
        engine.dispose()


def add(env, sid, status="COMPLETED", provider=None, model="model-a", profile="cloud",
        prompt=None, completion=None, total=None, reasoning=None, cost=None):
    meta = {"tariff": {"provider": provider}} if provider else {}
    with env.engine.begin() as conn:
        conn.execute(sa.insert(m.LLMRequest).values(
            session_id=sid, status=status, provider="openai_compat", model_name=model,
            profile_name=profile, plan_metadata=meta, parameters={}, prompt_tokens=prompt,
            completion_tokens=completion, total_tokens=total, reasoning_tokens=reasoning,
            cost_usd_nano=cost))


@pytest.fixture
def data(journal):
    j = journal
    add(j, j.s1, provider="first", prompt=20, completion=10, reasoning=9, total=30, cost=1500000001)
    add(j, j.s1, provider="first", prompt=0, completion=0, total=0, cost=0)
    add(j, j.s1, profile="old")
    add(j, j.s2, provider="second", model="model-b", prompt=5, completion=3, cost=600000002)
    add(j, j.s2, provider="second", model="model-b", reasoning=0)
    add(j, j.s3, provider="first", profile="other")
    add(j, j.s3, provider="first", profile="other", total=12)
    for status in ("FAILED", "CANCELLED", "INTERRUPTED", "RUNNING"):
        add(j, j.s1, status, provider="first", prompt=999, total=999, cost=999)
    add(j, j.s2, "PENDING")
    return j


def test_overall(data):
    row = data.client.stats().total
    assert row.requests == 12 and row.completed == 7
    assert (row.failed, row.cancelled, row.interrupted, row.pending, row.running) == (1, 1, 1, 1, 1)
    assert (row.complete, row.partial, row.missing) == (2, 3, 2)
    assert row.missing_percent == pytest.approx(200 / 7)
    assert (row.prompt_tokens, row.completion_tokens, row.reasoning_tokens, row.total_tokens) == (25, 13, 9, 42)
    assert (row.prompt_known, row.completion_known, row.reasoning_known, row.total_known) == (3, 3, 2, 3)
    assert row.cost_usd_nano == 2100000003
    assert row.cost_known == 3 and row.cost_unknown == 4
    assert row.cost_coverage_percent == pytest.approx(300 / 7)


@pytest.mark.parametrize("dimension", ["project", "session", "provider", "model", "profile"])
def test_group_totals(data, dimension):
    report = data.client.stats(group_by=dimension)
    assert report.total == data.client.stats().total
    assert len(report.groups) >= 2
    assert sum(row.requests for row in report.groups) == report.total.requests
    for row in report.groups:
        if row.key is not None:
            key = dimension + "_id" if dimension in ("project", "session") else dimension
            current = data.client.stats(**{key: row.key}, group_by=dimension)
            assert current.groups == (row,)


def test_combined_filters_and_identity(data):
    row = data.client.stats(project_id=data.a, session_id=str(data.s1), provider="first",
                            model="model-a", profile="cloud").total
    assert row.completed == row.cost_known == 2 and row.missing_percent == 0
    assert row.cost_coverage_percent == 100
    assert data.client.stats(provider="openai_compat").total == StatsRow()
    groups = {r.key: r for r in data.client.stats(group_by="provider").groups}
    assert set(groups) == {None, "first", "second"}
    assert groups[None].missing == 1 and groups[None].cost_usd_nano is None
    assert groups["second"].total_tokens is None and groups["second"].reasoning_tokens == 0
    assert data.client.stats(session_id=data.empty).total == StatsRow()


def test_empty_and_no_completed(journal):
    j = journal
    report = j.client.stats(group_by="project")
    assert report.groups == () and report.total == StatsRow()
    assert "нет данных" in format_report(report)
    add(j, j.s1, "FAILED")
    row = j.client.stats().total
    assert row.requests == row.failed == 1
    assert row.completed == 0 and row.missing_percent is row.cost_coverage_percent is None
    assert row.total_tokens is row.cost_usd_nano is None


def test_zero_and_big_integer(journal):
    j = journal
    add(j, j.s1, prompt=0, completion=0, total=0, cost=0)
    row = j.client.stats().total
    assert row.total_tokens == row.cost_usd_nano == 0
    assert row.cost_unknown == 0 and row.complete == 1
    for sid in (j.s2, j.s3):
        add(j, sid, cost=2**63 - 1)
    assert j.client.stats().total.cost_usd_nano == 2 * (2**63 - 1)
    assert j.client.stats(group_by="project").total == j.client.stats().total


def test_scopes_and_invalid_filters(data):
    with pytest.raises(ValueError):
        data.client.stats(project_id=data.a, session_id=data.s3)
    for options in (dict(session_id=uuid4()), dict(project_id=uuid4()), dict(group_by="bad"),
                    dict(session_id="invalid"), dict(model=" ")):
        with pytest.raises(ValueError):
            data.client.stats(**options)
    with LLMClient(database=data.path, stored_session=StoredSession(data.a, data.s1)) as bound:
        assert bound.stats().total == data.client.stats(session_id=data.s1).total
        for options in (dict(project_id=data.b), dict(session_id=data.s2)):
            with pytest.raises(ValueError):
                bound.stats(**options)


def test_cli_read_only(data):
    before = data.path.read_bytes()
    args = ["stats", "--database", str(data.path)]
    runner = CliRunner()
    result = runner.invoke(cli.app, [*args, "--group-by", "provider"])
    assert result.exit_code == 0, result.output
    assert "Поставщик: неизвестен" in result.output and "2.100000003 USD" in result.output
    assert "отсутствует 2 (28.57%)" in result.output and "без расчёта 4" in result.output
    assert "вход 25 (3/7)" in result.output and "всего по API 42 (3/7)" in result.output
    result = runner.invoke(cli.app, [*args, "--project-id", str(data.a), "--session-id", str(data.s1),
                                     "--provider", "first", "--profile", "cloud", "--model", "model-a"])
    assert result.exit_code == 0 and "1.500000001 USD" in result.output
    assert runner.invoke(cli.app, [*args, "--group-by", "oops"]).exit_code != 0
    assert data.path.read_bytes() == before
