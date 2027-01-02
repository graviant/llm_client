"""Регрессии локальной формы, поиска и статистики на временной SQLite."""
from __future__ import annotations

from hashlib import sha256
import re
from threading import Event

import pytest
from playwright.sync_api import expect

from benchmarks.web_response_090 import server
from llm_client import SearchIndex
from llm_client.coordination import Coordinator
from test_application_090 import index_sources, workspace
from test_http_090 import chain_data
from web_browser_090 import _prepare, _preview, _select, engine, session


def _switch(page, sid):
    page.click("#tab-dialogs")
    page.click(f'#sessions [data-id="{sid}"]')
    expect(page.locator("#task")).to_be_enabled()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_selection_locked_until_draft_saved(engine, workspace, monkeypatch):
    w = workspace
    index_sources(w)
    entered, release = Event(), Event()
    original = Coordinator.create_draft

    def delayed(self, **kwargs):
        draft = original(self, **kwargs)
        entered.set()
        if not release.wait(20):
            raise TimeoutError("Не снят барьер ответа POST /drafts")
        return draft

    monkeypatch.setattr(Coordinator, "create_draft", delayed)
    with server(w.client) as origin, session(engine, origin, w) as page:
        try:
            _prepare(page, w.task.task)
            _select(page, "confirmation", "full")
            page.click("#tab-files")
            page.click("#tree [data-action=manual]")
            clear = page.locator("#clear-files")
            expect(clear).to_be_enabled()
            page.click("#save-draft")
            assert entered.wait(6)
            for selector in ("#select-visible", "#clear-files", ".group-check", "#add-range"):
                expect(page.locator(selector).first).to_have_js_property("inert", True)
            clear.click(force=True)
            expect(page.locator("#pinned .chip")).to_have_count(1)
        finally:
            release.set()
        expect(page.locator("#chat-note")).to_contain_text("Черновик сохранён")
        expect(clear).to_have_js_property("inert", False)
        clear.click()
        expect(page.locator("#pinned")).to_be_empty()
        with page.expect_response(lambda r: r.url.endswith("/preview")) as response:
            preview = _preview(page)
        assert not response.value.json()["plan"]["files"]
        expect(preview).not_to_contain_text("return 10")
    w.factory.assert_not_called()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_navigation_waits_for_draft_id_and_revision(engine, workspace, monkeypatch):
    w = workspace
    entered, release = Event(), Event()

    def delayed(method):
        def save(*args, **kwargs):
            draft = method(*args, **kwargs)
            entered.set()
            if not release.wait(20):
                raise TimeoutError("Не снят барьер сохранения")
            return draft
        return save

    for method in ("create_draft", "edit_draft"):
        monkeypatch.setattr(Coordinator, method, delayed(getattr(Coordinator, method)))
    with server(w.client) as origin, session(engine, origin, w) as page:
        _prepare(page, "Первая редакция")
        _select(page, "confirmation", "full")
        saved = []
        for number, method in enumerate(("POST", "PATCH", "PATCH"), 1):
            text = f"Редакция {number}"
            page.fill("#task", text)
            entered.clear()
            release.clear()
            with page.expect_response(lambda r: "/drafts" in r.url and r.request.method == method) as response:
                try:
                    page.click("#save-draft")
                    assert entered.wait(6)
                    for selector in ("#project", "#project-tools", "#dialogs"):
                        expect(page.locator(selector)).to_have_js_property("inert", True)
                    page.locator(f'#sessions [data-id="{w.second}"]').dispatch_event("click")
                    page.locator("#project").evaluate("""(node, other) => {
                        node.value = other;
                        node.dispatchEvent(new Event('change', {bubbles:true}));
                    }""", str(w.foreign))
                    expect(page.locator("#project")).to_have_value(str(w.pid))
                    expect(page.locator("#sessions [aria-current]")).to_have_attribute("data-id", str(w.sid))
                finally:
                    release.set()
            assert response.value.ok
            saved.append(response.value.json())
            expect(page.locator("#dialogs")).to_have_js_property("inert", False)
            _switch(page, w.second)
            _switch(page, w.sid)
            expect(page.locator("#task")).to_have_value(text)
        assert len({item["draft_id"] for item in saved}) == 1
        assert [item["draft_revision"] for item in saved] == [0, 1, 2]
    w.factory.assert_not_called()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_same_profile_name_new_recipient_requires_full_preview(engine, workspace):
    w = workspace
    with server(w.client) as origin, session(engine, origin, w) as page:
        _prepare(page, "Проверить получателя")
        _select(page, "confirmation", "simple")
        with page.expect_response(lambda r: r.url.endswith("/drafts")) as created:
            page.click("#save-draft")
        before = created.value.json()
        assert before["mode"] == "simple"
        first = before["payload"]["profile_revision"]
        assert first
        expect(page.locator("#chat-note")).to_contain_text("Черновик сохранён")
        page.select_option("#project", str(w.foreign))
        expect(page.locator("#title")).to_have_text("Чужой")
        expect(page.locator("#task")).to_be_enabled()
        # Меняем только модель в YAML временного стенда, не имя профиля.
        config = w.config.read_text(encoding="utf-8")
        w.config.write_text(config.replace("model: test-local", "model: new-recipient"), encoding="utf-8")
        page.select_option("#project", str(w.pid))
        _switch(page, w.sid)
        expect(page.locator("#destination")).to_contain_text("new-recipient")
        expect(page.locator("#confirmation")).to_have_value("full")
        expect(page.locator("#send")).to_be_hidden()
        expect(page.locator("#chat-note")).to_contain_text("Проверьте получателя")
        with page.expect_response(lambda r: "/drafts/" in r.url and r.request.method == "PATCH") as edited:
            preview = _preview(page)
        after = edited.value.json()
        assert after["mode"] == "full"
        assert after["draft_id"] == before["draft_id"]
        assert after["payload"]["profile_revision"] != first
        expect(preview).to_contain_text("new-recipient")
    w.factory.assert_not_called()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_partial_editors_are_scoped_to_project_and_session(engine, workspace):
    w = workspace
    chain_data(w)
    index_sources(w)
    with server(w.client) as origin, session(engine, origin, w) as page:
        _prepare(page, "")
        _select(page, "instruction", "analyst")
        page.click("#tab-files")
        page.click("#tree [data-action=manual]")
        page.check("#no-files")
        page.click("nav [data-view=review]")
        page.fill("#candidate", "Первый кандидат")
        page.fill("#criteria", "Строка\n\n")
        page.fill("#corrections", "0")
        page.click("nav [data-view=chain]")
        page.select_option("#spec", "development")
        page.click("#chain details > summary")
        page.select_option("#chain-routes [data-key=implement]", "B")
        page.fill("#chain-cost", "0,")
        page.fill("#chain-tokens", "123")
        _switch(page, w.second)
        expect(page.locator("#pinned")).to_be_empty()
        expect(page.locator("#candidate")).to_have_value("")
        expect(page.locator("#instruction")).to_have_value("")
        expect(page.locator("#chain-tokens")).to_have_value("")
        page.fill("#task", "Второй вопрос")
        page.select_option("#project", str(w.foreign))
        expect(page.locator("#title")).to_have_text("Чужой")
        expect(page.locator("#task")).to_be_enabled()
        expect(page.locator("#task")).to_have_value("")
        expect(page.locator("#pinned")).to_be_empty()
        expect(page.locator("#candidate")).to_have_value("")
        page.select_option("#project", str(w.pid))
        _switch(page, w.sid)
        expect(page.locator("#task")).to_have_value("")
        expect(page.locator("#instruction")).to_have_value("analyst")
        expect(page.locator("#pinned .chip")).to_have_count(1)
        expect(page.locator("#no-files")).to_be_checked()
        expect(page.locator("#candidate")).to_have_value("Первый кандидат")
        expect(page.locator("#criteria")).to_have_value("Строка\n\n")
        expect(page.locator("#corrections")).to_have_value("0")
        expect(page.locator("#chain-cost")).to_have_value("0,")
        expect(page.locator("#chain-tokens")).to_have_value("123")
        expect(page.locator("#chain-routes [data-key=implement]")).to_have_value("B")
        _switch(page, w.second)
        expect(page.locator("#task")).to_have_value("Второй вопрос")
    w.factory.assert_not_called()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_ranges_survive_switch_without_expanding_to_files(engine, workspace):
    w = workspace
    index_sources(w)
    chain_data(w)
    [source] = w.client.list_files(w.pid)
    part = dict(file_id=str(source.file_id), start_line=2, end_line=2, sha256=sha256(w.source.read_bytes()).hexdigest())
    with server(w.client) as origin, session(engine, origin, w) as page:
        _prepare(page, "")
        # Восстановление серверного формата не зависит от развёрнутого дерева.
        page.evaluate("part => LlmControls.restore({payload:{model:'local',file_ranges:[part]}})", part)
        page.check("#no-files")
        _switch(page, w.second)
        expect(page.locator("#pinned")).to_be_empty()
        _switch(page, w.sid)
        expect(page.locator("#no-files")).to_be_checked()
        expect(page.locator("#pinned .chip")).to_have_count(1)
        data = page.evaluate("LlmControls.requestPayload()")
        assert data["file_ids"] == data["file_ranges"] == []
        page.uncheck("#no-files")
        data = page.evaluate("LlmControls.requestPayload()")
        assert data["file_ids"] == [] and data["file_ranges"] == [part]
        for key in ("chain", "review"):
            page.click(f"nav [data-view={key}]")
            page.fill(f"#{key}-task", "Проверка фрагмента")
            page.click(f"#{key}-preview")
            expect(page.locator(f"#{key}-status")).to_contain_text("выберите целые файлы")
        page.click("nav [data-view=chat]")
        page.click("#pinned .chip")
        assert page.evaluate("LlmControls.requestPayload().file_ranges") == []
    w.factory.assert_not_called()


@pytest.mark.parametrize(("workspace", "vector"), [("coord_0005", False), ("coord_0006", True)], indirect=["workspace"])
def test_search_before_tree_and_stats_dates(engine, workspace, vector):
    w = workspace
    index_sources(w)
    with SearchIndex(w.db, base_dir=w.db.parent) as index:
        index.refresh(w.pid, session_id=w.sid, use_active=False)
    with server(w.client) as origin, session(engine, origin, w) as page:
        expect(page.locator("#task")).to_be_enabled()
        page.click("#tab-search")
        expect(page.locator("#tree .file-row")).to_have_count(0)
        for mode in ("semantic", "hybrid"):
            assert page.locator(f"#search-mode option[value={mode}]").is_disabled() == (not vector)
        if not vector:
            expect(page.locator("#search-info")).to_contain_text("0006")
            expect(page.locator("#embedding")).to_be_disabled()
        page.fill("#query", "sample")
        page.click("#search-run")
        row = page.locator("#matches .match").filter(has_text="sample.py").first
        row.get_by_role("button", name="Открыть").click()
        expect(page.locator("#source-code")).to_contain_text("sample")
        page.keyboard.press("Escape")
        for kind in ("pin", "exclude"):
            row.locator(f"[data-action={kind}]").click()
            expect(page.locator("#pinned .chip")).to_have_text(re.compile(r"sample\.py:\d+–\d+"))
        _switch(page, w.second)
        expect(page.locator("#query")).to_have_value("")
        expect(page.locator("#pinned")).to_be_empty()
        _switch(page, w.sid)
        expect(page.locator("#query")).to_have_value("sample")
        expect(page.locator("#pinned .chip")).to_contain_text("sample.py:")
        page.click("nav [data-view=stats]")
        page.fill("#stats-from", "2026-02-02")
        page.fill("#stats-to", "2026-02-01")
        page.click("#report")
        expect(page.locator("#records")).to_contain_text("Дата начала")
        page.fill("#stats-from", "2026-02-01")
        page.click("#report")
        expect(page.locator("#records .record").first).to_be_visible()
    w.factory.assert_not_called()
