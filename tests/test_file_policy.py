"""Проверки границы отправки. Все данные искусственные."""
import json
from unittest.mock import patch

import pytest

from llm_client.file_policy import FileBlocked
from llm_client.project_loader import build_chunks, read_text, scan_project


def write(path, text="НЕ_ОТПРАВЛЯТЬ"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("name", [
    ".env", ".ENV.local", ".env.json", "id_ed25519", "credentials.JSON", "secrets.yaml",
    "client_secret_x.json", "key.pem", "cert.pfx", ".ssh/settings.txt", ".aws/config",
    ".git/config", "sessions/chat.json", "outputs/log.md", "data.db", ".llmignore",
])
def test_builtin_rules_cover_direct_loading(tmp_path, name):
    file = write(tmp_path / name)
    with pytest.raises(FileBlocked):
        read_text(file)
    with pytest.raises(FileBlocked):
        build_chunks([file])


def test_scan_patterns_and_nested_rules(tmp_path):
    write(tmp_path / ".llmignore", "\ufeff# Тест\n/private/\n*.local.*\nsrc/**/test?.py\n")
    write(tmp_path / "src/.llmignore", "sub/notes.md\n")
    for name in ("private/x.py", "src/a.LOCAL.json", "src/test1.py", "src/z/test2.py",
                 "src/sub/notes.md", "src/credentials.json", "src/.env.json"):
        write(tmp_path / name)
    keep = [write(tmp_path / name) for name in ("src/main.py", "src/private/a.py")]
    assert scan_project(tmp_path) == keep
    assert scan_project(tmp_path / "src") == keep


def test_scan_never_sends_exclusions(run_client, tmp_path):
    root = tmp_path / "repo"
    write(root / ".llmignore", "local/\n")
    write(root / "local/source.py")
    write(root / "credentials.json")
    keep = write(root / "main.py", "print(42)")
    result = run_client.client.ask(project=root)
    assert result.plan.files == [keep]
    assert "НЕ_ОТПРАВЛЯТЬ" not in str(run_client.chat.call_args)


@pytest.mark.parametrize("flag", ["--files", "--add", "--task"])
def test_explicit_block_before_hash_or_api(run_client, tmp_path, flag):
    write(tmp_path / "other/.llmignore", "sub/*.txt")
    private = write(tmp_path / "other/sub/input.txt")
    with patch("llm_client.preparation.read_source") as read_file:
        with pytest.raises(FileBlocked, match="llmignore"):
            run_client(flag, private)
        read_file.assert_not_called()
    run_client.factory.assert_not_called()


def test_session_rechecks_rules_and_no_files_skips_read(run_client, tmp_path):
    source = write(tmp_path / "old.py", "pass")
    run_client("--files", source)
    session = tmp_path / "sessions/session.json"
    before = session.read_bytes()
    write(tmp_path / ".llmignore", "old.py")
    run_client.factory.reset_mock()
    with pytest.raises(FileBlocked):
        run_client()
    run_client.factory.assert_not_called()
    assert session.read_bytes() == before
    with patch("llm_client.preparation.read_source") as read_file:
        run_client("--no-files")
        read_file.assert_not_called()
    assert json.loads(session.read_text("utf-8"))["files"][0]["path"] == str(source)


def test_invalid_rules_stop_request(run_client, tmp_path):
    write(tmp_path / ".llmignore", "private/\n!private/a.py")
    with pytest.raises(FileBlocked, match="строка 2"):
        run_client("--project", tmp_path)
    run_client.factory.assert_not_called()


def test_link_cannot_bypass_rules(tmp_path):
    target = write(tmp_path / ".env.json")
    alias = tmp_path / "public.py"
    try:
        alias.symlink_to(target)
    except OSError:
        pytest.skip("ОС не разрешает создание символических ссылок")
    assert alias not in scan_project(tmp_path)
    with pytest.raises(FileBlocked):
        build_chunks([alias])


@pytest.mark.parametrize("where", ["file", "task", "prompt", "history"])
def test_marker_stops_before_provider_without_echo(run_client, tmp_path, where):
    marker = "pplx-" + "X" * 30
    options = {}
    if where == "file":
        options["files"] = [write(tmp_path / "settings.py", marker)]
    elif where == "task":
        options["task"] = marker
    elif where == "prompt":
        write(tmp_path / "prompts/analyst.md", marker)
    else:
        write(tmp_path / "sessions/session.json", json.dumps({
            "version": 2, "messages": [{"role": "user", "content": marker},
                                       {"role": "assistant", "content": "ok"}]}))
        options["no_files"] = True
    with pytest.raises(FileBlocked) as exc:
        run_client.client.ask(**options)
    assert marker not in str(exc.value)
    run_client.factory.assert_not_called()


def test_profile_key_rejected_even_without_known_prefix(run_client, monkeypatch):
    key = "test-value-without-standard-prefix"
    monkeypatch.setenv("LLMC_TEST_KEY", key)
    with pytest.raises(FileBlocked) as exc:
        run_client.client.ask("Проверь " + key)
    assert key not in str(exc.value)
    run_client.factory.assert_not_called()


def test_inline_credential_in_json(tmp_path):
    source = write(tmp_path / "settings.json", json.dumps({"api_key": "X" * 24}))
    with pytest.raises(FileBlocked):
        read_text(source)
