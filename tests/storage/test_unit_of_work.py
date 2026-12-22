"""Проверки границ транзакций без СУБД и обращения к модели."""
import json
from datetime import datetime, timezone
from unittest.mock import Mock, call
from uuid import uuid4

import pytest

from llm_client import LLMClient
from llm_client.storage import ManagedUnitOfWork
from llm_client.storage.contracts import Transaction
from llm_client.storage.entities import Project, RequestStats, SessionInfo, SessionState


@pytest.fixture
def transaction():
    return Mock(spec_set=Transaction)


def test_commit_uses_one_transaction_and_closes_it(transaction):
    begin = Mock(return_value=transaction)
    work = ManagedUnitOfWork(begin)
    begin.assert_not_called()
    with work as uow:
        assert uow.projects is transaction.projects
        assert uow.sessions is transaction.sessions
        assert uow.requests is transaction.requests
        assert uow.contexts is transaction.contexts
        uow.commit()
        with pytest.raises(RuntimeError, match="Нет активной"):
            uow.rollback()
    begin.assert_called_once_with()
    assert transaction.method_calls == [call.commit(), call.close()]


@pytest.mark.parametrize("explicit", [True, False])
def test_uncommitted_work_rolls_back_once(transaction, explicit):
    with ManagedUnitOfWork(lambda: transaction) as uow:
        if explicit:
            uow.rollback()
    assert transaction.method_calls == [call.rollback(), call.close()]


@pytest.mark.parametrize("during_commit", [True, False])
def test_error_rolls_back_and_propagates(transaction, during_commit):
    failure = ValueError("сбой")
    transaction.commit.side_effect = failure
    with pytest.raises(ValueError) as caught:
        with ManagedUnitOfWork(lambda: transaction) as uow:
            if during_commit:
                uow.commit()
            else:
                raise failure
    assert caught.value is failure
    expected = [call.commit()] if during_commit else []
    assert transaction.method_calls == expected + [call.rollback(), call.close()]


def test_close_even_if_rollback_fails(transaction):
    transaction.rollback.side_effect = ValueError("откат")
    with pytest.raises(ValueError, match="откат"):
        with ManagedUnitOfWork(lambda: transaction):
            pass
    transaction.close.assert_called_once_with()


def test_single_scope_only(transaction):
    work = ManagedUnitOfWork(lambda: transaction)
    with pytest.raises(RuntimeError, match="Нет активной"):
        work.commit()
    with work:
        with pytest.raises(RuntimeError, match="новую единицу"):
            with work:
                pass
    with pytest.raises(RuntimeError, match="Нет активной"):
        _ = work.sessions
    with pytest.raises(RuntimeError, match="новую единицу"):
        with work:
            pass


def test_storage_defaults():
    now = datetime.now(timezone.utc)
    project = Project(uuid4(), "demo", "Demo", "demo", now)
    state = SessionState(SessionInfo(uuid4(), project.id, "Диалог", now, now))
    assert not project.snapshot_enabled
    assert state.info.revision == 0
    assert state.messages == state.selected_files == ()
    assert RequestStats().total_tokens is None
    assert RequestStats(total_tokens=0).total_tokens == 0


def test_factory_is_optional_and_lazy(run_client, tmp_path):
    with pytest.raises(RuntimeError, match="не настроена"):
        run_client.client.unit_of_work()
    factory = Mock(side_effect=lambda: ManagedUnitOfWork(lambda: Mock(spec_set=Transaction)))
    client = LLMClient(tmp_path, provider_factory=run_client.factory, uow_factory=factory)
    plan = client.ask("Задача", dry_run=True)
    run_client.factory.assert_not_called()
    assert not (tmp_path / "sessions").exists()
    result = client.ask("Задача")
    assert result.plan == plan
    assert result.session_path == tmp_path / "sessions/session.json"
    assert json.loads(result.session_path.read_text(encoding="utf-8"))["version"] == 2
    assert result.output_path.is_file()
    factory.assert_not_called()
    with client.unit_of_work() as first:
        first.commit()
    with client.unit_of_work() as second:
        assert first is not second
    assert factory.call_count == 2
