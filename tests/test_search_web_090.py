"""WEB07–09: только временные индексы и заранее известные векторы."""
from dataclasses import replace

import pytest

from llm_client import SearchIndex, embeddings, search_index
from test_application_090 import history, workspace
from test_http_090 import API, accepted, confirmed, draft, error, ok, opened, preview, scope, wait_for
from test_semantic_search_080 import Offline, sq


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
@pytest.mark.parametrize("fts", [True, False])
def test_web07_lexical_ranking_pin_and_exclude(workspace, monkeypatch, fts):
    w = workspace
    w.source.with_name("sample.md").write_text("sample: описание функции", encoding="utf-8")
    if not fts:
        monkeypatch.setattr(search_index, "_fts", lambda *args: (False, {}))
    with SearchIndex(w.db, base_dir=w.db.parent) as index:
        index.refresh(w.pid, all_sessions=True)
        reference = index.search(w.pid, "sample", session_id=w.sid, use_active=False)
    assert len(reference.hits) >= 2
    with opened(w) as http:
        query = {**scope(w), "query": "sample"}
        data = ok(http.post(API + "/search", json=query))
        assert data["fts_available"] == reference.fts_available
        assert data["status"] == ("ok" if reference.fts_available else "no_fts")
        if not fts:
            assert not data["fts_available"]
        assert [(item["id"], item["path"], item["reasons"]) for item in data["items"]] == [
            (str(hit.id), hit.path, list(hit.reasons)) for hit in reference.hits]
        error(http.post(API + "/search", json={**query, "session_id": str(w.outside)}), 404)
        pin, exclude = reference.hits[1].id, reference.hits[0].id
        task = replace(w.task, files=(), model="cloud", task="sample", search=True,
                       search_pin=[pin], search_exclude=[exclude])
        direct = w.client.prepare(task).plan.search
        actual = preview(http, draft(http, w, payload=dict(model="cloud", task="sample", search=True,
                         search_pin=[str(pin)], search_exclude=[str(exclude)])))["plan"]["search"]
        assert [(item["chunk_id"], item["included"], item["reason"], item["explanation"])
                for item in actual["decisions"]] == [
            (str(d.chunk_id), d.included, d.reason, d.explanation) for d in direct.decisions]
        assert any(d.chunk_id == pin and d.included and d.pinned for d in direct.decisions)
        assert any(d.chunk_id == exclude and d.reason == "excluded" for d in direct.decisions)
    w.factory.assert_not_called()


@pytest.mark.parametrize("workspace", ["coord_0006"], indirect=True)
@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_web08_web31_one_query_two_previews_and_generation(workspace, monkeypatch, mode):
    pytest.importorskip("numpy")
    w = workspace
    provider = Offline()
    monkeypatch.setattr(embeddings, "create_embedding_provider", lambda profile: provider)
    w.config.write_text(w.config.read_text("utf-8") + """
embedding_profiles:
  offline:
    provider: openai_compat
    model: fake
    dimension: 2
    base_url: http://127.0.0.1:1/v1
""", encoding="utf-8")
    w.source.with_name("z.py").write_text("def vehicle(): return 'машина'", encoding="utf-8")
    query = dict(**scope(w), query="автомобиль", search_mode=mode, embedding_profile="offline")
    url = API + "/search/prepare-semantic"
    with opened(w) as http:
        error(http.post(url, json=query), 403)
        error(http.post(url, json={**query, "confirmed": True}), 422)
        assert not provider.queries and not provider.docs
        with SearchIndex(w.db, base_dir=w.db.parent) as index:
            index.refresh(w.pid, all_sessions=True)
            index.refresh_embeddings(w.pid, provider, all_sessions=True)
            reference = index.search(w.pid, query["query"], session_id=w.sid, use_active=False,
                                     semantic=sq(mode=mode))
        from test_application_090 import rows
        vectors = rows(w.db, "SELECT * FROM chunk_embeddings ORDER BY chunk_id")
        assert vectors and reference.hits[0].path == "z.py"
        key = ok(http.post(url, json={**query, "confirmed": True}))["semantic_id"]
        assert provider.queries == ["автомобиль"]
        request = {**query, "semantic_id": key}
        error(http.post(API + "/search", json={**request, "session_id": str(w.second)}), 409)
        found = ok(http.post(API + "/search", json=request))["items"]
        assert [(item["id"], item["reasons"]) for item in found] == [
            (str(h.id), list(h.reasons)) for h in reference.hits]
        for model in ("local", "cloud"):
            payload = dict(task=query["query"], semantic_id=key, search=True, model=model,
                           embedding_profile="offline", search_mode=mode)
            body = draft(http, w, payload=payload, mode="full")
            assert preview(http, body)["plan"]["search"]["decisions"]
        accepted(http, confirmed(http, body))
        assert wait_for(http, body)["status"] == "COMPLETED"
        assert "машина" in str(w.chat.call_args.args[0])
        assert provider.queries == ["автомобиль"]
        assert rows(w.db, "SELECT * FROM chunk_embeddings ORDER BY chunk_id") == vectors
        w.chat.assert_called_once()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web09_three_summary_levels_and_source_change(workspace):
    w = workspace
    # Лёгкое сжатие не вытесняет исходный текст, если оно длиннее него.
    repeated = "Цель: сверить исходники. " + "Сохранить границы проверяемого проекта. " * 5
    for _ in range(2):
        w.client.run(replace(w.task, model="cloud", task=repeated))
    for n in range(2):
        w.client.run(replace(w.task, task=f"Продолжение {n}", model="cloud", files=(), no_files=True))
    w.factory.reset_mock()
    before = history(w.db)
    with opened(w) as http:
        def plan(**options):
            payload = dict(task="Дальше", model="cloud", history_summary=True, **options)
            direct = w.client.prepare(replace(w.task, files=(), **payload)).plan
            data = preview(http, draft(http, w, payload=payload))["plan"]
            assert data["messages"] == direct.messages
            assert data["summary_pairs"] == direct.summary_pairs
            assert data["history_pairs_included"] == direct.history_pairs_included
            return data

        for level in ("light", "medium", "strong"):
            actual = plan(history_summary_level=level)
            assert actual["summary_level"] == level and actual["summary_pairs"] == 2
            assert actual["history_pairs_included"] == 2
            for n in range(2):
                assert str(actual["messages"]).count(f"Продолжение {n}") == 1
        off = plan(include_history=False)
        assert off["summary_pairs"] == off["history_pairs_included"] == 0
        assert plan(no_files=True)["summary_pairs"] == 0
        w.source.write_bytes(w.source.read_bytes().replace(b"10", b"11"))
        assert plan()["summary_pairs"] == 0
    assert history(w.db) == before
    w.factory.assert_not_called()
