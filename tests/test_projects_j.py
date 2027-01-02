"""J01–J03: временные SQLite, подмена системного диалога, без сети."""
import subprocess
from uuid import uuid4

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jinja2")
from llm_client.web.routes import projects
from llm_client import search_index
from test_application_090 import history, rows, workspace
from test_web_090 import API, ORIGIN, Page, browser, create_app, error, ok

PROJECTS = API + "/projects"
PICK = PROJECTS + "/pick-folder"


@pytest.fixture
def http(workspace):
    with browser(create_app(workspace.client, start_dispatcher=False)) as client:
        client.headers.update({"Origin": ORIGIN, "X-CSRF-Token": Page(client.get("/")).token()})
        yield client


@pytest.mark.parametrize("workspace", ["coord_0005", "coord_0006"], indirect=True)
def test_j01_j02_register_repeat_rename(workspace, http, monkeypatch, tmp_path):
    before = history(workspace.db)
    root = tmp_path / "hidden_parent" / workspace.source.parent.name
    root.mkdir(parents=True)
    monkeypatch.setattr(projects, "pick_folder", lambda: root)
    picked = ok(http.post(PICK, json={}))
    assert picked["folder"] == root.name and "hidden_parent" not in str(picked)
    body = dict(ticket=picked["ticket"], name=" Первый ")
    error(http.post(PROJECTS, json=dict(body, path=str(root))), 422)
    error(http.post(PROJECTS, json=dict(body, name=str(root))), 422)
    with browser(http.app) as other:
        other.headers.update({"Origin": ORIGIN, "X-CSRF-Token": http.headers["X-CSRF-Token"]})
        error(other.post(PROJECTS, json=body), 409)
    project = ok(http.post(PROJECTS, json=body))
    assert project["created"] and project["name"] == "Первый"
    assert project["session_count"] == project["file_count"] == 0
    assert project["indexed_at"] is None and "hidden_parent" not in str(project)
    assert project["id"] != str(workspace.pid)
    error(http.post(PROJECTS, json=body), 409)
    body.update(ticket=ok(http.post(PICK, json={}))["ticket"], name="Другой")
    assert ok(http.post(PROJECTS, json=body)) == dict(project, created=False)
    url = PROJECTS + "/" + project["id"]
    for name in (" ", "x" * 121, "a\nb", "C:/folder"):
        error(http.patch(url, json={"name": name}), 422)
    renamed = ok(http.patch(url, json={"name": "Второй"}))
    assert renamed["name"] == "Второй" and renamed == ok(http.get(url))
    assert len(ok(http.get(PROJECTS))["items"]) == 3
    assert history(workspace.db) == before


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_j01_picker_guards(workspace, http, monkeypatch, tmp_path):
    root = tmp_path / "folder"
    root.mkdir()
    monkeypatch.setattr(projects, "pick_folder", lambda: None)
    assert ok(http.post(PICK, json={})) == {"ticket": None, "folder": None}
    error(http.post(PICK, json={"path": str(root)}), 422)
    error(http.post(PICK, json={}, headers={"X-CSRF-Token": "invalid"}), 403)
    monkeypatch.setattr(projects, "pick_folder", lambda: root)
    monkeypatch.setattr(projects, "monotonic", lambda: 1)
    body = dict(ticket=ok(http.post(PICK, json={}))["ticket"], name="Проверка")
    monkeypatch.setattr(projects, "monotonic", lambda: 901)
    assert error(http.post(PROJECTS, json=body), 409)["code"] == "folder_ticket_invalid"
    body.update(ticket=ok(http.post(PICK, json={}))["ticket"])
    root.rename(tmp_path / "old")
    root.mkdir()
    error(http.post(PROJECTS, json=body), 409)
    assert len(workspace.client.list_projects()) == 2


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_j01_missing_tk(http, monkeypatch):
    def failed(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "hidden_marker")

    monkeypatch.setattr(projects.subprocess, "run", failed)
    response = http.post(PICK, json={})
    assert error(response, 503)["code"] == "folder_picker_unavailable"
    assert "hidden_marker" not in response.text


@pytest.mark.parametrize("workspace", ["0005", "0006"], indirect=True)
def test_j02_read_only(workspace, http, monkeypatch):
    monkeypatch.setattr(projects, "pick_folder", lambda: pytest.fail("Диалог недопустим"))
    url = f"{PROJECTS}/{workspace.pid}"
    assert ok(http.get(url))["session_count"] == 2
    error(http.post(PICK, json={}), 409)
    error(http.patch(url, json={"name": "Другое"}), 409)
    error(http.post(url + "/index", json={}), 409)


@pytest.mark.parametrize("workspace", ["coord_0005", "coord_0006"], indirect=True)
def test_j03_index(workspace, http, monkeypatch):
    w = workspace
    before = history(w.db)
    root = w.source.parent
    (root / ".llmignore").write_text("skip.py\n", encoding="utf-8")
    (root / "skip.py").write_text("ignored = 1", encoding="utf-8")
    url = f"{PROJECTS}/{w.pid}"
    monkeypatch.setattr("llm_client.search_index.SearchIndex._active",
                        lambda *a, **kw: pytest.fail("Нельзя читать выбор CLI"))
    monkeypatch.setattr("llm_client.search_index.SearchIndex.refresh_embeddings",
                        lambda *a, **kw: pytest.fail("Эмбеддинги не разрешены"))
    error(http.post(f"{PROJECTS}/{uuid4()}/index", json={}), 404)
    error(http.post(url + "/index", json={"search": 1}), 422)
    indexed = ok(http.post(url + "/index", json={"search": False}))
    assert indexed["file_count"] == 1 and not indexed["search_ready"]
    assert indexed["indexed_at"] and not rows(w.db, "SELECT id FROM search_chunks")
    searched = ok(http.post(url + "/index", json={}))
    assert searched["file_count"] == 1 and searched["search_ready"] == search_index._fts((), set())[0]
    assert searched["indexed_at"] == ok(http.get(url))["indexed_at"]
    assert rows(w.db, "SELECT DISTINCT project_id, message_id FROM search_chunks") == [(w.pid.hex, None)]
    assert ok(http.get(f"{PROJECTS}/{w.foreign}"))["file_count"] == 0
    assert history(w.db) == before
    w.factory.assert_not_called()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_j03_without_fts(workspace, http, monkeypatch):
    monkeypatch.setattr(search_index, "_fts", lambda chunks, terms: (False, {}))
    result = ok(http.post(f"{PROJECTS}/{workspace.pid}/index", json={"search": True}))
    assert not result["search_ready"] and result["file_count"] == 1
    assert rows(workspace.db, "SELECT id FROM search_chunks")
    with search_index.SearchIndex(workspace.db, base_dir=workspace.client.base_dir) as index:
        found = index.search(workspace.pid, "sample", use_active=False)
    assert not found.fts_available and found.hits[0].path == "sample.py"


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_j01_two_folder_choices_in_one_browser(workspace, http, monkeypatch, tmp_path):
    roots = [tmp_path / name for name in ("first-folder", "second-folder")]
    for root in roots:
        root.mkdir()
    monkeypatch.setattr(projects, "pick_folder", iter(roots).__next__)
    picks = [ok(http.post(PICK, json={})) for _ in roots]
    assert picks[0]["ticket"] != picks[1]["ticket"]
    for pick in picks:
        saved = ok(http.post(PROJECTS, json={"name": pick["folder"], "ticket": pick["ticket"]}))
        assert saved["created"] and saved["folder"] == pick["folder"]


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_j06_tree_continuation_is_scoped(workspace, http):
    w = workspace
    (w.source.parent / "zzz.py").write_bytes(b"last_item = 10\n")
    for pid in (w.pid, w.foreign):
        ok(http.post(f"{PROJECTS}/{pid}/index", json={"search": False}))
    url = f"{PROJECTS}/{w.pid}/files"
    first = ok(http.get(url, params={"limit": 1}))["items"][0]
    more = {"after_id": first["file_id"]}
    assert [item["path"] for item in ok(http.get(url, params=more))["items"]] == ["zzz.py"]
    error(http.get(url, params={**more, "after": 1}), 422)
    error(http.get(f"{PROJECTS}/{w.foreign}/files", params=more), 404)
    w.source.write_bytes(b"replaced = True\n")
    error(http.get(url, params=more), 404)


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_j04_j09_changed_profile_and_required_budget(workspace):
    from test_http_090 import draft, opened, preview

    w = workspace
    with opened(w) as http:
        pair = {"project_id": str(w.pid)}
        profiles = ok(http.get(API + "/profiles", params=pair))["items"]
        selected = next(item for item in profiles if item["name"] == "cloud")
        binding = {"model": "cloud", "profile_revision": selected["profile_revision"]}
        large = draft(http, w, payload={**binding, "task": "never_include_this" * 500})
        info = error(http.post(API + "/preview", json={k: v for k, v in large.items()
                                                       if k != "session_revision"}), 422)
        assert info["code"] == "context_over_budget" and "токенов" in info["message"]
        assert "never_include_this" not in str(info)
        body = draft(http, w, payload={**binding, "task": "Разбор", "max_output": 90})
        assert preview(http, body)["plan"]["max_output"] == 90
        simple = draft(http, w, payload={**binding, "task": "Без просмотра"})
        original = w.config.read_text("utf-8")
        w.config.write_text(original.replace("example.invalid", "replacement.invalid"), encoding="utf-8")
        for path, data in (("/preferences", {**pair, **binding, "mode": "simple"}),
                           ("/requests", simple)):
            send = http.patch if path == "/preferences" else http.post
            assert error(send(API + path, json=data), 409)["code"] == "profile_changed"
        assert not rows(w.db, "SELECT id FROM llm_requests")
        w.factory.assert_not_called()
