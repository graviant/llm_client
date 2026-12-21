"""Старый формат воспроизводится без содержимого реальной переписки."""
import json

import pytest

from llm_client.context.history import SESSION_VERSION, Session


@pytest.fixture
def legacy(tmp_path):
    path = tmp_path / "sessions/session.json"
    path.parent.mkdir()
    messages = [{"role": role, "content": f"Старое сообщение {role}"}
                for role in ("system", "user", "assistant")]
    raw = json.dumps(messages, ensure_ascii=False, indent=2).encode("utf-8")
    path.write_bytes(raw)
    return path, raw


def test_preview_ignores_old_messages_without_writing(run_client, legacy, capsys):
    path, raw = legacy
    plan = run_client.client.ask(dry_run=True)
    assert "[warn]" in capsys.readouterr().out
    assert plan.tokens_by_section["history"] == 0
    assert "Старое сообщение" not in str(plan.messages)
    run_client.factory.assert_not_called()
    assert path.read_bytes() == raw
    assert list(path.parent.iterdir()) == [path]


def test_failure_preserves_legacy_file(run_client, legacy):
    path, raw = legacy
    run_client.chat.side_effect = RuntimeError("offline")
    with pytest.raises(RuntimeError, match="offline"):
        run_client.client.ask()
    assert path.read_bytes() == raw
    assert list(path.parent.iterdir()) == [path]


def test_first_success_backs_up_original_once(run_client, legacy):
    path, raw = legacy
    first = run_client.client.ask("Новая задача")
    assert "Старое сообщение" not in str(run_client.chat.call_args)
    assert first.backup_path.read_bytes() == raw
    assert json.loads(path.read_text("utf-8"))["version"] == SESSION_VERSION
    assert Session.load(path).transport_history() == [
        {"role": "user", "content": "Новая задача"},
        {"role": "assistant", "content": "Ответ"},
    ]
    second = run_client.client.ask("Продолжение")
    assert second.backup_path is None
    assert list(path.parent.glob("session_*.json")) == [first.backup_path]
    assert first.backup_path.read_bytes() == raw


@pytest.mark.parametrize("data", ["{", '{"version": 999}'])
def test_unreadable_or_unknown_format_warns_without_overwrite(legacy, data):
    path, _ = legacy
    path.write_text(data, encoding="utf-8")
    warnings = []
    session = Session.load(path, log=warnings.append)
    assert warnings and "[warn]" in warnings[0]
    assert session.messages == [] and session.files == []
    assert path.read_text(encoding="utf-8") == data
