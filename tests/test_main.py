from pathlib import Path

import pytest

from llm_client.context.history import Session, file_sha256
from llm_client.providers.base import ChatResult

# run_client выполняет main.py в отдельном временном каталоге для каждого теста.
SESSION = Path("sessions/session.json")


def snapshot():
    return {p: p.read_bytes() for folder in ("sessions", "outputs")
            for p in Path(folder).glob("*") if p.is_file()}


def test_save_and_switch_profile(run_client):
    run_client()
    saved = Session.load(SESSION)
    assert saved.messages[-1]["profile"] == "cloud"
    assert saved.messages[-1]["usage"] == {"prompt": 10, "completion": 4, "total": 14}
    assert saved.transport_history() == [
        {"role": "user", "content": "Задача"},
        {"role": "assistant", "content": "Ответ"},
    ]
    Path("task.md").write_text("Уточнение", encoding="utf-8")
    run_client("--model", "local")
    assert run_client.factory.call_args.args[0].model == "test-local"
    sent = run_client.chat.call_args.args[0]
    assert sent[1:-1] == saved.transport_history()
    assert sent[-1] == {"role": "user", "content": "Уточнение"}
    assert Session.load(SESSION).messages[-1]["profile"] == "local"


def test_file_selection_refresh_and_no_files(run_client):
    a, b = Path("one.py"), Path("two.py")
    a.write_text("FIRST_VERSION", encoding="utf-8")
    b.write_text("SECOND_FILE", encoding="utf-8")
    run_client("--files", a)
    assert "FIRST_VERSION" in str(run_client.chat.call_args)
    assert "SECOND_FILE" not in str(run_client.chat.call_args)
    a.write_text("UPDATED_VERSION", encoding="utf-8")
    run_client("--add", a, b)
    sent = str(run_client.chat.call_args)
    assert "UPDATED_VERSION" in sent and "SECOND_FILE" in sent
    assert "FIRST_VERSION" not in sent
    run_client("--no-files")
    sent = str(run_client.chat.call_args)
    assert "UPDATED_VERSION" not in sent and "SECOND_FILE" not in sent
    saved = Session.load(SESSION)
    assert saved.files == [a.resolve(), b.resolve()]
    assert saved.hashes[str(a.resolve())] == file_sha256(a)
    assert saved.messages[-2]["files"] == []


def test_dry_run_preserves_session_and_outputs(run_client):
    run_client()
    before = snapshot()
    run_client.factory.reset_mock()
    run_client.chat.reset_mock()
    run_client("--dry-run", "--new-session")
    run_client.factory.assert_not_called()
    run_client.chat.assert_not_called()
    assert snapshot() == before


def test_new_session_backup(run_client):
    run_client()
    original = SESSION.read_bytes()
    run_client("--new-session")
    backup, = SESSION.parent.glob("session_*.json")
    assert backup.read_bytes() == original
    assert len(Session.load(SESSION).messages) == 2


@pytest.mark.parametrize("failure", ["empty", "error"])
def test_failed_request_keeps_previous_state(run_client, failure):
    run_client()
    before = snapshot()
    if failure == "empty":
        run_client.chat.return_value = ChatResult("   ", "stop")
        message = "Пустой ответ"
    else:
        run_client.chat.side_effect = RuntimeError("offline")
        message = "offline"
    with pytest.raises(RuntimeError, match=message):
        run_client("--new-session")
    assert snapshot() == before


def test_partial_answer_is_saved(run_client, capsys):
    run_client.chat.return_value = ChatResult("Часть ответа", "length")
    run_client()
    assert "[warn]" in capsys.readouterr().out
    answer = Session.load(SESSION).messages[-1]
    assert answer["finish_reason"] == "length"
    output, = Path("outputs").glob("answer_*.md")
    assert "Часть ответа" in output.read_text(encoding="utf-8")


def test_budget_overflow_stops_before_api(run_client):
    Path("big.py").write_text("x" * 1001, encoding="utf-8")
    with pytest.raises(ValueError, match="бюджета"):
        run_client("--files", "big.py")
    run_client.factory.assert_not_called()
    assert not snapshot()


def test_env_file_rejected(run_client):
    Path(".env.local").write_text("dummy", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.env"):
        run_client("--files", ".env.local")
    run_client.factory.assert_not_called()


def test_conflicting_options(run_client):
    with pytest.raises(SystemExit) as exc:
        run_client("--no-files", "--files", "one.py")
    assert exc.value.code == 2
    run_client.factory.assert_not_called()
