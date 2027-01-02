"""Первая волна C/D: TestClient и подмена Uvicorn, без запуска сервера."""
from dataclasses import replace
from datetime import datetime
from html.parser import HTMLParser
import re
from unittest.mock import Mock
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from llm_client import cli
from test_application_090 import history, index_sources, rows, workspace


pytest.importorskip("fastapi")
pytest.importorskip("jinja2")
uvicorn = pytest.importorskip("uvicorn")
from fastapi.testclient import TestClient
from llm_client.web.app import create_app


ORIGIN = "http://127.0.0.1:8000"
API = "/api/v1"


def browser(app, *, address="127.0.0.1"):
    return TestClient(app, base_url=ORIGIN, client=(address, 50123), raise_server_exceptions=False)


def ok(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    return response.json()


def error(response, status):
    assert response.status_code == status
    data = response.json()
    assert set(data) == {"code", "message", "next_action"}
    assert re.search("[А-Яа-яЁё]", data["message"])
    assert data["code"] and data["next_action"]
    assert "Traceback" not in response.text
    return data


class Page(HTMLParser):
    """Проверяем разметку и реальные адреса ресурсов, а не пробелы шаблона."""

    def __init__(self, response):
        super().__init__()
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        self.tags = []
        self.feed(response.text)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def token(self):
        [token] = [a["content"] for t, a in self.tags if t == "meta" and a.get("name") == "csrf-token"]
        assert token and "{{" not in token
        return token


@pytest.mark.parametrize("port", [8000, 9127])
def test_web01_cli_loopback_only(monkeypatch, tmp_path, port):
    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)
    args = ["web", "--demo"] if port == 8000 else ["web", "--demo", "--port", str(port)]
    runner = CliRunner()
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    run.assert_called_once()
    server = run.call_args.kwargs
    assert (server["host"], server["port"]) == ("127.0.0.1", port)
    assert server["proxy_headers"] is False and server["access_log"] is False
    with TestClient(run.call_args.args[0], base_url=f"http://127.0.0.1:{port}",
                    client=("127.0.0.1", 50123)) as http:
        error(http.get(API + "/projects"), 503)
    absent = tmp_path / "not-created.sqlite3"
    for extra in (["--host", "0.0.0.0"], ["--port", "0"], ["--port", "65536"],
                  ["--database", str(absent)]):
        assert runner.invoke(cli.app, ["web", *extra]).exit_code != 0
    assert not absent.exists()
    run.assert_called_once()


@pytest.mark.parametrize("demo", [True, False])
def test_web01_web02_web38_local_resources_and_controls(workspace, demo):
    w = workspace
    with browser(create_app(None if demo else w.client)) as http:
        response = http.get("/")
        page = Page(response)
        token = page.token()
        [html] = [a for t, a in page.tags if t == "html"]
        assert html["lang"] == "ru" and html["data-theme"] == "dark"
        assert all(name in response.text for name in ("Чат", "Цепочки", "Ревью", "Статистика", "Настройки"))
        tabs = [a for _, a in page.tags if a.get("role") == "tab"]
        assert len(tabs) == 3
        assert sum(a.get("aria-selected") == "true" for a in tabs) == 1
        assert {a["aria-controls"] for a in tabs} == {a["id"] for _, a in page.tags
                                                     if a.get("role") == "tabpanel"}
        splitters = [a for _, a in page.tags if a.get("role") == "separator"]
        assert len(splitters) == 2 and all(a["tabindex"] == "0" and a["aria-label"] for a in splitters)
        assert any(t == "textarea" and a.get("id") == "task" for t, a in page.tags)
        resources = {a["href"] if t == "link" else a["src"] for t, a in page.tags
                     if t in ("link", "script", "img", "iframe")}
        assert {"/static/app.css", "/static/app.js", "/static/vendor/htmx.min.js"} <= resources
        assert ("/static/demo.js" in resources) is demo
        assert ("/static/read.js" in resources) is not demo
        for asset in ("actions.js", "workflows.js", "markdown.js"):
            assert ("/static/" + asset in resources) is not demo
        for url in resources:
            assert url.startswith("/static/")
            static = http.get(url, follow_redirects=False)
            assert static.status_code == 200 and static.content
            assert token not in static.text
            if url.endswith(".css"):
                assert "text/css" in static.headers["content-type"]
                assert not re.search(r"""(?:@import|url\()\s*['"]?(?:https?:)?//""", static.text)
            elif url.endswith(".js"):
                assert "javascript" in static.headers["content-type"]
        error(http.get("/static/index.html"), 404)
    w.factory.assert_not_called()


def test_web29_local_boundary_and_csrf_before_route():
    app = create_app()
    accepted = []

    @app.post(API + "/check")
    def check():
        accepted.append(True)
        return {"ok": True}

    @app.get(API + "/check/events")
    def events():
        return {"ok": True}

    path = API + "/check"
    with browser(app) as http, browser(create_app()) as other, browser(app, address="192.0.2.40") as remote:
        token = Page(http.get("/")).token()
        other_token = Page(other.get("/")).token()
        assert token != other_token
        for headers in ({"Host": "remote.invalid:8000"}, {"Host": "127.0.0.1:8001"},
                        {"Origin": "https://remote.invalid"}, {"Origin": "null"}):
            rejected = http.get("/", headers=headers)
            error(rejected, 403)
            assert token not in rejected.text
            assert "access-control-allow-origin" not in rejected.headers
        error(remote.get("/"), 403)
        origin = {"Origin": ORIGIN}
        error(http.get(path + "/events"), 403)
        assert ok(http.get(path + "/events", headers=origin)) == {"ok": True}
        chromium = {"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "cors",
                    "Accept": "text/event-stream"}
        assert ok(http.get(path + "/events", headers=chromium)) == {"ok": True}
        for name in chromium:
            error(http.get(path + "/events", headers={k: v for k, v in chromium.items() if k != name}), 403)
        for bad in ({"Origin": "null"}, {"Origin": "http://127.0.0.1:8001"},
                    {"Sec-Fetch-Mode": "navigate"}, {"Sec-Fetch-Site": "cross-site"}):
            error(http.get(path + "/events", headers={**chromium, **bad}), 403)
        proof = {"X-CSRF-Token": token}
        for headers in ({}, proof, origin, {**origin, "X-CSRF-Token": other_token},
                        {**proof, "Origin": "http://127.0.0.1:8001"}):
            error(http.post(path, headers=headers), 403)
        assert not accepted
        assert ok(http.post(path, headers={**origin, **proof})) == {"ok": True}
        assert accepted == [True]


def test_web29_web30_safe_error_projection(workspace, caplog):
    app = create_app(workspace.client)
    marker = "private-input-never-echo"

    @app.get(API + "/check-error")
    def fail():
        raise RuntimeError(f"{marker}: {workspace.db}")

    with browser(app) as http:
        raw = http.get(API + "/check-error")
        error(raw, 500)
        assert marker not in raw.text and workspace.db.name not in raw.text
        assert marker not in caplog.text
        validation = http.get(f"{API}/sessions/{marker}/messages", params={"project_id": str(workspace.pid)})
        error(validation, 422)
        assert marker not in validation.text
    workspace.factory.assert_not_called()


@pytest.mark.parametrize("workspace", ["0005", "0006"], indirect=True)
def test_web03_web31_web49_explicit_read_pages(workspace):
    w = workspace
    for task in ("Первый", "Второй", "Третий"):
        w.client.run(replace(w.task, task=task))
    w.client.run(replace(w.task, task="Иной диалог", session_id=w.second))
    w.factory.reset_mock()
    before = history(w.db)
    with browser(create_app(w.client)) as http:
        projects = ok(http.get(API + "/projects"))["items"]
        assert {p["id"]: p["name"] for p in projects} == {str(w.pid): "Проект", str(w.foreign): "Сосед"}
        assert all(set(p) == {"id", "name", "created_at"} for p in projects)
        sessions = f"{API}/projects/{w.pid}/sessions"
        first = ok(http.get(sessions, params={"limit": 1}))
        assert first["next_after"] == 1
        rest = ok(http.get(sessions, params={"after": first["next_after"]}))
        assert rest["next_after"] is None
        dialogs = first["items"] + rest["items"]
        assert [s["id"] for s in dialogs] == [str(s.id) for s in w.client.list_sessions(w.pid)]
        assert all(s["project_id"] == str(w.pid) and "import_hash" not in s for s in dialogs)
        path = f"{API}/sessions/{w.sid}/messages"
        params = {"project_id": str(w.pid)}
        first = ok(http.get(path, params={**params, "limit": 3}))
        assert first["next_after"] == 3
        rest = ok(http.get(path, params={**params, "after": first["next_after"]}))
        assert rest["next_after"] is None
        records = first["items"] + rest["items"]
        assert [m["sequence_number"] for m in records] == list(range(1, 7))
        assert [m["content"] for m in records] == ["Первый", "Ответ", "Второй", "Ответ", "Третий", "Ответ"]
        assert all(datetime.fromisoformat(m["created_at"].replace("Z", "+00:00")).tzinfo for m in records)
        error(http.get(path), 422)
        for extra in ({"after": -1}, {"limit": 101}, {"limit": 0}, {"database": "private-folder"}):
            error(http.get(path, params={**params, **extra}), 422)
        error(http.get(f"{path}?project_id={w.pid}&project_id={w.foreign}"), 422)
        missing = error(http.get(f"{API}/sessions/{uuid4()}/messages", params=params), 404)
        assert error(http.get(path, params={"project_id": str(w.foreign)}), 404) == missing
    assert history(w.db) == before
    w.factory.assert_not_called()


def test_web29_web46_saved_status_and_ownership(workspace):
    w = workspace
    result = w.client.run(w.task)
    w.factory.reset_mock()
    w.config.unlink()
    w.source.unlink()
    path = f"{API}/requests/{result.request_id}"
    scope = {"project_id": str(w.pid), "session_id": str(w.sid)}
    before = history(w.db)
    with browser(create_app(w.client)) as http:
        response = http.get(path, params=scope)
        data = ok(response)
        assert data["answer"] == result.answer
        assert data["state"]["id"] == str(result.request_id)
        assert data["state"]["status"] == "COMPLETED"
        assert data["state"]["stats"]["total_tokens"] == 14
        assert data["state"]["stats"]["cost_usd_nano"] is None
        for private in ("private-folder", "sample.py", "11434", "LLMC_TEST_KEY", "Разбор"):
            assert private not in response.text
        for missing in scope:
            error(http.get(path, params={k: v for k, v in scope.items() if k != missing}), 422)
        unknown = error(http.get(f"{API}/requests/{uuid4()}", params=scope), 404)
        for pid, sid in ((w.foreign, w.outside), (w.foreign, w.sid), (w.pid, w.second)):
            denied = http.get(path, params={"project_id": str(pid), "session_id": str(sid)})
            assert error(denied, 404) == unknown
    assert history(w.db) == before
    w.factory.assert_not_called()


def test_web06_web29_source_range_and_revocation(workspace):
    w = workspace
    index_sources(w)
    root = f"{API}/projects/{w.pid}"
    with browser(create_app(w.client)) as http:
        [item] = ok(http.get(root + "/files"))["items"]
        assert set(item) == {"file_id", "path", "sha256"}
        assert item["path"] == w.source.name
        params = {"file_id": item["file_id"]}
        [symbol] = ok(http.get(root + "/symbols", params=params))["items"]
        assert symbol["name"] == "sample" and symbol["start_line"] == 1
        excerpt = ok(http.get(root + "/source", params={**params, "start_line": 2, "end_line": 2}))
        assert excerpt["text"].splitlines() == ["    return 10"]
        assert excerpt["sha256"] == item["sha256"]
        for extra in ({"start_line": 0}, {"start_line": 2, "end_line": 1}, {"end_line": 201},
                      {"path": str(w.source)}, {"file_id": str(w.source)}):
            invalid = http.get(root + "/source", params={**params, **extra})
            error(invalid, 422)
            assert "private-folder" not in invalid.text
        for route in ("symbols", "source"):
            error(http.get(f"{API}/projects/{w.foreign}/{route}", params=params), 404)
        (w.source.parent / ".llmignore").write_text(w.source.name, encoding="utf-8")
        assert not ok(http.get(root + "/files"))["items"]
        for route in ("symbols", "source"):
            revoked = http.get(f"{root}/{route}", params=params)
            error(revoked, 404)
            assert "sample" not in revoked.text and item["sha256"] not in revoked.text
    w.factory.assert_not_called()


def test_web01_missing_default_and_demo_are_explicit(tmp_path, monkeypatch):
    absent = tmp_path / "missing.sqlite3"
    monkeypatch.setattr(cli, "DEFAULT_DATABASE", absent)
    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)
    runner = CliRunner()
    result = runner.invoke(cli.app, ["web"])
    assert result.exit_code != 0 and "missing.sqlite3" in result.output and "demo" in result.output
    assert runner.invoke(cli.app, ["web", "--demo", "--database", str(absent)]).exit_code != 0
    run.assert_not_called()
    assert not absent.exists()


@pytest.mark.parametrize("workspace", ["0005", "coord_0005", "coord_0006"], indirect=True)
def test_web01_web31_default_and_explicit_sqlite(workspace, monkeypatch, tmp_path):
    w = workspace
    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)
    runner = CliRunner()
    monkeypatch.setattr(cli, "DEFAULT_DATABASE", w.db)
    writable = rows(w.db, "SELECT version_num FROM alembic_version")[0][0].startswith("coord_")
    for args in (["web"], ["web", "--database", str(w.db)]):
        if len(args) > 1:
            monkeypatch.setattr(cli, "DEFAULT_DATABASE", tmp_path / "absent.sqlite3")
        result = runner.invoke(cli.app, args)
        assert result.exit_code == 0, result.output
        assert ("Рабочий режим" if writable else "Только чтение") in result.output
        run.assert_called_once()
        app = run.call_args.args[0]
        assert app.state.client._database == w.db and app.state.writable is writable
        run.reset_mock()
    w.factory.assert_not_called()
