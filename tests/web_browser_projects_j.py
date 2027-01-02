"""J10: проекты и ручной выбор в изолированном Chromium, без системного диалога."""
import re
from unittest.mock import Mock

import pytest
from playwright.sync_api import expect

from web_browser_090 import (
    _layout, _prepare, _preview, _width, engine, index_sources, server, session, workspace,
)


pytestmark = pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
SIZE = (1366, 768)


def _reachable(page, *selectors):
    _width(page)
    for selector in selectors:
        target = page.locator(selector)
        expect(target).to_be_in_viewport(ratio=0.98)
        expect(target).to_be_enabled()
        target.click(trial=True)


def _only(page, included, excluded):
    data = _preview(page)
    messages = "\n".join(data.locator(".prose").all_text_contents())
    for part in included:
        assert messages.count(part) == 1, part
    for part in excluded:
        assert part not in messages, part
    page.keyboard.press("Escape")
    expect(data).to_be_hidden()


def _estimate(page, count):
    expect(page.locator("#selection-count")).to_contain_text(
        re.compile(rf"Выбрано файлов: {count} · материалы ≈ [1-9][\d\s]* токенов")
    )


def test_j01_j02_j08_connect_folder_and_preview_ranges(engine, workspace, monkeypatch):
    w = workspace
    index_sources(w)
    folder = w.db.parent / "new-folder"
    folder.mkdir()
    (folder / "sample.py").write_bytes(
        b"# before_marker\ndef chosen():\n    return 'inner_marker'\n# after_marker\n"
    )
    pick = Mock(side_effect=[None, folder])
    monkeypatch.setattr("llm_client.web.routes.projects.pick_folder", pick)
    with server(w.client) as origin, session(engine, origin, w, size=SIZE) as page:
        _layout(page)
        _reachable(page, "#add-project", "#manage-projects")
        page.click("#add-project")
        _reachable(page, "#pick-folder")
        with page.expect_response("**/projects/pick-folder"):
            page.click("#pick-folder")
        expect(page.locator("#save-project")).to_be_disabled()
        page.click("#pick-folder")
        expect(page.locator("#project-create")).to_contain_text(folder.name)
        page.fill("#project-input", "Подключённый")
        page.check("#project-index-files")
        page.check("#project-first-session")
        page.fill("#project-session-title", "Новый разбор")
        _reachable(page, "#save-project")
        with page.expect_request(lambda r: r.method == "POST" and r.url.endswith("/projects")) as sent:
            page.click("#save-project")
        assert set(sent.value.post_data_json) == {"ticket", "name"}
        expect(page.locator("#project-create")).to_be_hidden()
        assert pick.call_count == 2
        expect(page.locator("#project option:checked")).to_have_text("Подключённый")
        expect(page.locator("#sessions [aria-current]")).to_have_text("Новый разбор")
        assert page.locator("#project").input_value() not in {str(w.pid), str(w.foreign)}
        _prepare(page, "Проверить выбранное")
        page.click("#tab-files")
        page.click("#tree .file-row .path")
        expect(page.locator("#source-code")).to_contain_text("after_marker")
        page.fill("#range-start", "3")
        page.fill("#range-end", "3")
        _reachable(page, "#range-start", "#range-end", "#add-range")
        page.click("#add-range")
        expect(page.locator("#pinned .chip")).to_have_count(1)
        _estimate(page, 1)
        excluded = ("before_marker", "after_marker", "foreign_marker", "return 10")
        _only(page, ("inner_marker",), (*excluded, "def chosen"))
        page.click("#clear-files")
        expect(page.locator("#pinned .chip")).to_have_count(0)
        page.click("#tree .symbols-list summary")
        page.locator("#tree .symbol").filter(has_text="chosen").click()
        expect(page.locator("#range-start")).to_have_value("2")
        expect(page.locator("#range-end")).to_have_value("3")
        page.click("#add-range")
        page.click("#select-visible")  # Группа не должна расширять символ до целого файла.
        _only(page, ("def chosen", "inner_marker"), excluded)
        page.select_option("#project", str(w.foreign))
        expect(page.locator("#sessions [aria-current]")).to_have_attribute("data-id", str(w.outside))
        expect(page.locator("#pinned .chip")).to_have_count(0)
        expect(page.locator("#task")).to_have_value("")
        expect(page.locator("#draft-data")).to_be_empty()
        _prepare(page, "Проверить соседний проект")
        page.click("#tree [data-action=manual]")
        _only(page, ("foreign_marker",), ("inner_marker", "def chosen", "return 10"))
    w.factory.assert_not_called()


def test_j06_j07_filter_group_select_and_clear(engine, workspace):
    w = workspace
    (w.source.parent / "match_first.py").write_bytes(b"first_marker = 42\n")
    index_sources(w)
    with server(w.client) as origin, session(engine, origin, w, size=SIZE) as page:
        _prepare(page, "Проверить набор")
        page.click("#tab-files")
        visible = page.locator("#tree .file-row:visible")
        expect(visible).to_have_count(2)
        _reachable(page, "#index-files", "#file-filter", "#select-visible")
        nested = w.source.parent / "subdir"
        nested.mkdir()
        (nested / "match_second.py").write_bytes(b"second_marker = 42\n")
        page.click("#index-files")
        page.uncheck("#index-search")
        with page.expect_response(f"**/projects/{w.pid}/index") as indexed:
            page.click("#start-index")
        assert indexed.value.ok
        assert indexed.value.request.post_data_json == {"search": False}
        expect(visible).to_have_count(3)
        page.click("#index-project .close")
        page.fill("#file-filter", "match_")
        expect(visible).to_have_count(2)
        expect(page.locator("#tree .group-check")).to_have_count(2)
        root = page.locator("#tree summary").filter(has_text=re.compile(r"^\.$")).locator(".group-check")
        root.check()
        expect(page.locator("#pinned .chip")).to_have_text("match_first.py")
        root.uncheck()
        expect(page.locator("#pinned .chip")).to_have_count(0)
        page.click("#select-visible")
        _estimate(page, 2)
        expect(page.locator("#tree .group-check:checked")).to_have_count(2)
        expect(page.locator("#pinned .chip")).to_have_count(2)
        page.fill("#file-filter", "")
        expect(visible).to_have_count(3)
        expect(root).to_have_js_property("indeterminate", True)
        _only(page, ("first_marker", "second_marker"), ("return 10", "foreign_marker"))
        _reachable(page, "#clear-files")
        page.click("#clear-files")
        expect(page.locator("#selection-count")).to_be_hidden()
        expect(page.locator("#tree .group-check:checked")).to_have_count(0)
        expect(page.locator("#pinned .chip")).to_have_count(0)
        _only(page, (), ("first_marker", "second_marker", "return 10"))
    w.factory.assert_not_called()


def test_j03_rename_archive_last_and_restore(engine, workspace):
    w = workspace
    with server(w.client) as origin, session(engine, origin, w, size=SIZE) as page:
        page.click("#manage-projects")
        listing = page.locator("#project-list")
        listing.select_option(str(w.pid))
        _reachable(page, "#rename-project", "#archive-project", "#open-project")
        page.click("#rename-project")
        page.fill("#project-rename-input", "Новое имя")
        page.click("#save-project-name")
        expect(listing.locator("option:checked")).to_contain_text("Новое имя")
        archive = page.locator("#archive-project")
        for pid in (w.pid, w.foreign):
            listing.select_option(str(pid))
            expect(archive).not_to_contain_text("Восстановить")
            archive.click()
            expect(archive).to_contain_text("Восстановить")
            expect(page.locator(f'#project option[value="{pid}"]')).to_have_count(0)
        page.click("#project-manager .close")
        page.reload()
        expect(page.locator("#project")).to_be_disabled()
        expect(page.locator("#sessions [aria-current]")).to_have_count(0)
        expect(page.locator("#preview")).to_be_disabled()
        _reachable(page, "#add-project", "#manage-projects")
        page.click("#manage-projects")
        listing.select_option(str(w.pid))
        expect(listing.locator("option:checked")).to_contain_text(re.compile("Архив.*Новое имя"))
        expect(archive).to_contain_text("Восстановить")
        archive.click()
        expect(page.locator(f'#project option[value="{w.pid}"]')).to_have_text("Новое имя")
        page.click("#open-project")
        expect(page.locator("#project")).to_have_value(str(w.pid))
        expect(page.locator("#sessions .session")).to_have_count(2)
        expect(page.locator("#sessions")).not_to_contain_text("Чужой")
        _layout(page)
    w.factory.assert_not_called()
