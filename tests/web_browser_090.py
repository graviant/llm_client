r"""Функциональная проверка в изолированном Chromium, без рабочей БД и внешней сети.

Явный запуск: .venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -W error -q tests/web_browser_090.py
Нужны зависимости web/dev, Playwright и тестовая поставка Chromium.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from threading import Event
from urllib.parse import urlsplit
from uuid import UUID

import pytest
from playwright.sync_api import expect

from benchmarks.web_response_090 import chromium, server
from llm_client import SearchIndex
from llm_client.providers.base import ChatResult, Usage
from test_application_090 import history, index_sources, rows, workspace
from test_http_090 import chain_data


SIZES = [(1920, 1080), (1366, 768)]
CODE = 'def sample():\n    return "' + 'x' * 350 + '"'
ANSWER = ('# Пример\n**Результат**\n<img src="https://example.invalid/unused">\n'
          '![текст](https://example.invalid/unused)\n~~~py\n' + CODE + '\n~~~')


def pytest_generate_tests(metafunc):
    if "workspace" in metafunc.fixturenames:
        legacy = metafunc.function is test_web31_legacy_read_only
        metafunc.parametrize("workspace", ["0005", "0006"] if legacy else ["coord_0005"], indirect=True)


@pytest.fixture(scope="module")
def engine():
    with chromium() as browser:
        yield browser


@contextmanager
def session(engine, origin, w, *, size=SIZES[0], scale=1, sid=None):
    # Плотность и рабочая область CSS при том же физическом размере окна.
    width, height = size
    context = engine.new_context(viewport=dict(width=round(width/scale), height=round(height/scale)),
                                 device_scale_factor=scale, locale="ru-RU", service_workers="block")
    unexpected = []

    def local(route):
        if not route.request.url.startswith(origin + "/"):
            unexpected.append("внешний запрос")
            route.abort()
        else:
            route.continue_()

    try:
        context.route("**/*", local)
        page = context.new_page()
        page.set_default_timeout(6000)
        page.add_init_script("""Object.defineProperty(navigator, 'clipboard', {
            value: {writeText: async text => {window.copied = text;}}
        })""")
        page.on("pageerror", lambda error: unexpected.append(error.name))
        page.on("response", lambda r: unexpected.append(urlsplit(r.url).path)
                if r.status >= 400 and "/static/" in r.url else None)
        page.goto(f"{origin}/#project={w.pid}&session={sid or w.sid}")
        expect(page.locator("#sessions [aria-current]")).to_have_attribute("data-id", str(sid or w.sid))
        yield page
        assert not unexpected
    finally:
        context.close()


def _width(page):
    sizes = page.evaluate("""() => ({
        section: document.querySelector('nav [aria-current]').dataset.view,
        viewport: innerWidth, document: document.documentElement.scrollWidth,
        grid: getComputedStyle(document.body).gridTemplateColumns,
        elements: [...document.querySelectorAll('body > *, #workspace > *')]
            .filter(el => el.getBoundingClientRect().right > innerWidth)
            .map(el => [el.id || el.tagName, el.getBoundingClientRect().right])
    })""")
    assert sizes["document"] <= sizes["viewport"], str(sizes)


def _layout(page):
    _width(page)
    expect(page.locator("#stop")).to_be_hidden()
    for control in ("#task", "#preview", ".toggle[aria-controls=right]"):
        target = page.locator(control)
        expect(target).to_be_in_viewport(ratio=0.98)
        assert target.evaluate("""el => {
            const r = el.getBoundingClientRect();
            return el.contains(document.elementFromPoint(r.x + r.width/2, r.y + r.height/2));
        }"""), control


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("scale", [1, 1.25])
def test_web01_web38_accessible_controls_and_layout(engine, workspace, size, scale):
    w = workspace
    w.chat.return_value = ChatResult(ANSWER, "stop", Usage(10, 4, 14))
    w.client.run(w.task)
    w.factory.reset_mock()
    with server(w.client) as origin, session(engine, origin, w, size=size, scale=scale) as page:
        assert urlsplit(origin).hostname == "127.0.0.1"
        assert page.evaluate("devicePixelRatio") == scale
        expect(page.locator("#messages .code-box")).to_have_count(1)
        for theme in ("dark", "light"):
            if theme == "light":
                page.click("#theme")
            expect(page.locator("html")).to_have_attribute("data-theme", theme)
            for section in ("chain", "review", "stats", "settings", "chat"):
                link = page.locator(f"nav [data-view={section}]")
                link.click()
                expect(link).to_have_attribute("aria-current", "page")
                expect(page.locator("#" + section)).to_be_visible()
                _width(page)
            page.focus("#tab-dialogs")
            for tab in ("files", "search", "dialogs"):
                page.keyboard.press("ArrowRight")
                selected = page.locator("#tab-" + tab)
                expect(selected).to_be_focused()
                expect(selected).to_have_attribute("aria-selected", "true")
                expect(page.locator("#" + tab)).to_be_visible()
            _layout(page)
            page.click("#help")
            expect(page.locator("#guide")).to_be_visible()
            page.keyboard.press("Escape")
            expect(page.locator("#help")).to_be_focused()
            code = page.locator("#messages pre")
            code.focus()
            expect(code).to_be_focused()
            code.press("End")
            assert code.evaluate("el => el.scrollWidth > el.clientWidth")
            _layout(page)
        for index, side in enumerate(("left", "right"), 1):
            splitter = page.locator(f".split[aria-controls={side}]")
            initial = int(splitter.get_attribute("aria-valuenow"))
            splitter.press("ArrowRight" if side == "left" else "ArrowLeft")
            resized = int(splitter.get_attribute("aria-valuenow"))
            assert resized > initial
            page.keyboard.press(f"Alt+{index}")
            expect(page.locator("#" + side)).to_be_hidden()
            page.reload()
            expect(page.locator("html")).to_have_attribute("data-theme", "light")
            expect(page.locator("#" + side)).to_be_hidden()
            page.keyboard.press(f"Alt+{index}")
            expect(splitter).to_have_attribute("aria-valuenow", str(resized))
            box = splitter.bounding_box()
            x, y = box["x"] + box["width"]/2, box["y"] + 30
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + (-8 if side == "left" else 8), y)
            page.mouse.up()
            assert int(splitter.get_attribute("aria-valuenow")) < resized
        _layout(page)
        page.set_viewport_size({"width": 800, "height": 650})
        for i, side in enumerate(("left", "right"), 1):
            expect(page.locator("#" + side)).to_be_hidden()
            page.keyboard.press(f"Alt+{i}")
            expect(page.locator("#" + side)).to_be_visible()
            page.keyboard.press("Escape")
            expect(page.locator(f".toggle[aria-controls={side}]")).to_be_focused()
        _layout(page)
    w.factory.assert_not_called()


def test_web03_web04_web30_paging_and_markdown(engine, workspace):
    w = workspace
    raw = w.source.read_bytes()
    for n in range(26):
        if n == 25:
            w.chat.return_value = ChatResult(ANSWER, "stop", Usage(10, 4, 14))
        w.client.run(replace(w.task, task=f"Задача {n}", include_history=False))
    w.factory.reset_mock()
    expected = rows(w.db, "SELECT id FROM messages WHERE session_id=? ORDER BY sequence_number", (w.sid.hex,))
    with server(w.client) as origin, session(engine, origin, w) as page:
        articles = page.locator("#messages article")
        expect(articles).to_have_count(50)
        page.get_by_role("button", name="Загрузить ещё").click()
        expect(articles).to_have_count(52)
        ids = articles.evaluate_all("nodes => nodes.map(n => n.dataset.id)")
        assert [(UUID(i).hex,) for i in ids] == expected
        item = articles.last
        expect(item.locator("h3")).to_have_text("Пример")
        expect(item.locator("img, iframe, script, a")).to_have_count(0)
        expect(item.locator(".line")).to_have_count(2)
        expect(item.locator(".line").last).to_have_attribute("data-line", "2")
        for name, text in (("Копировать код", CODE), ("Копировать сообщение", ANSWER)):
            item.get_by_role("button", name=name).click()
            assert page.evaluate("window.copied") == text
        collapse = item.locator(".code-head [aria-expanded]")
        collapse.click()
        expect(item.locator("pre")).to_be_hidden()
        collapse.click()
        expand = item.get_by_role("button", name="На всё окно")
        expand.click()
        expect(page.locator("#full-message pre")).to_be_visible()
        page.keyboard.press("Escape")
        expect(expand).to_be_focused()
        page.fill("#filter", "Задача 25")
        expect(page.locator("#message-results button")).to_have_count(1)
        page.fill("#filter", "")
        page.click(f'#sessions [data-id="{w.second}"]')
        expect(articles).to_have_count(0)
        for button, title in (("new-session", "Временный"), ("rename", "Изменённый")):
            page.click("#" + button)
            page.fill("#new-name", title)
            page.click("#save-name")
            expect(page.locator("#title")).to_have_text(title)
        page.fill("#filter", "Изменённый")
        expect(page.locator("#sessions .session:visible")).to_have_count(1)
        page.select_option("#project", str(w.foreign))
        expect(page.locator("#title")).to_have_text("Чужой")
        expect(articles).to_have_count(0)
        expect(page.locator("#task")).to_have_value("")
    assert {s.title for s in w.client.list_sessions(w.pid)} == {"Первый", "Второй", "Изменённый"}
    assert w.source.read_bytes() == raw
    w.factory.assert_not_called()


def _prepare(page, task):
    expect(page.locator("#preview")).to_be_enabled()
    page.select_option("#profile", "local")
    expect(page.locator("#preview")).to_be_enabled()
    expect(page.locator("#destination")).to_contain_text("test-local")
    page.fill("#task", task)


def _select(page, name, option):
    group = page.locator(f"details:has(#{name})")
    if not group.evaluate("n => n.open"):
        group.locator("summary").first.click()
    page.select_option("#" + name, option)


def _preview(page):
    page.click("#preview")
    expect(page.locator("#draft")).to_be_visible()
    expect(page.locator("#confirm")).to_be_enabled()
    return page.locator("#draft-data")


def _messages(plan):
    return [row["content"] for row in plan.messages]


def _subscribe(page):
    with page.expect_response(lambda r: urlsplit(r.url).path.endswith("/events")) as result:
        page.click("#confirm")
    response = result.value
    assert response.status == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    expect(page.locator("#operation")).to_have_attribute("data-subscribed", "true")


def test_web04_web06_web10_source_and_preview(engine, workspace):
    w = workspace
    index_sources(w)
    w.client.run(replace(w.task, task="Прошлая реплика", files=(), no_files=True))
    w.factory.reset_mock()
    before = history(w.db)
    plan = w.client.prepare(w.task).plan
    with server(w.client) as origin, session(engine, origin, w) as page:
        _prepare(page, w.task.task)
        page.click("#tab-files")
        expect(page.locator("#tree .file-row")).to_have_count(1)
        page.click("#tree .symbols-list summary")
        symbol = page.locator("#tree .symbol")
        expect(symbol).to_contain_text("sample")
        symbol.click()
        expect(page.locator("#source-code .mark")).to_contain_text("def sample")
        page.fill("#line", "2")
        page.click("#jump")
        expect(page.locator("#source-code .mark")).to_have_attribute("data-line", "2")
        expect(page.locator("#source-code .mark")).to_contain_text("return 10")
        page.keyboard.press("Escape")
        expect(symbol).to_be_focused()
        expect(page.locator("#pinned .chip")).to_have_count(0)
        expect(page.locator("#task")).to_have_value(w.task.task)
        page.click("#tree [data-action=manual]")
        expect(page.locator("#pinned .chip")).to_have_count(1)
        for mode in ("simple", "adaptive", "full"):
            _select(page, "confirmation", mode)
            data = _preview(page)
            assert data.locator(".prose").all_text_contents() == _messages(plan)
            for part in (plan.model, plan.base_url, "sample.py", "Остаток", str(plan.remaining_tokens),
                         "Вход, оценка", str(plan.estimated_tokens), "Прошлая реплика"):
                expect(data).to_contain_text(part)
            assert "foreign_marker" not in data.inner_text()
            page.keyboard.press("Escape")
            expect(page.locator("#preview")).to_be_focused()
        page.click("#pinned .chip")
        page.check("#no-files")
        no_files = w.client.prepare(replace(w.task, files=(), no_files=True)).plan
        data = _preview(page)
        assert data.locator(".prose").all_text_contents() == _messages(no_files)
        assert "return 10" not in data.inner_text()
        page.keyboard.press("Escape")
        page.uncheck("#no-files")
        page.click("#tree [data-action=manual]")
        page.click("#tab-dialogs")
        page.click(f'#sessions [data-id="{w.second}"]')
        expect(page.locator("#task")).to_have_value("")
        expect(page.locator("#pinned .chip")).to_have_count(0)
        expect(page.locator("#draft-data")).to_be_empty()
        page.click(f'#sessions [data-id="{w.sid}"]')
        expect(page.locator("#task")).to_have_value(w.task.task)
        expect(page.locator("#pinned .chip")).to_have_count(1)
    w.factory.assert_not_called()
    assert history(w.db) == before


def test_web05_web18_web29_web32_browser_request(engine, workspace):
    w = workspace
    index_sources(w)
    # Разрешение менять резерв задаёт только тестовый профиль.
    config = w.config.read_text(encoding="utf-8")
    w.config.write_text(config.replace("max_output: 100", "max_output: 100\n    max_output_limit: 100"),
                        encoding="utf-8")
    task = replace(w.task, prompt="analyst", preset="code", temperature=0.6, max_output=80)
    plan = w.client.prepare(task).plan
    entered, release = Event(), Event()

    def chat(*args, **kwargs):
        entered.set()
        if not release.wait(25):
            raise TimeoutError("Не снят барьер модели")
        return ChatResult("Итог стенда", "stop", Usage(10, 4, 14))

    w.chat.side_effect = chat
    with server(w.client) as origin, session(engine, origin, w) as page:
        try:
            _prepare(page, task.task)
            page.click("#tab-files")
            page.click("#tree [data-action=manual]")
            _select(page, "confirmation", "full")
            _select(page, "instruction", task.prompt)
            _select(page, "preset", task.preset)
            page.fill("#temperature", str(task.temperature))
            page.fill("#reserve", "101")
            page.click("#preview")
            expect(page.locator("#reserve:invalid")).to_have_count(1)
            w.chat.assert_not_called()
            page.fill("#reserve", str(task.max_output))
            data = _preview(page)
            assert data.locator(".prose").all_text_contents() == _messages(plan)
            expect(data).to_contain_text("0.6")
            expect(data).to_contain_text("80")
            _subscribe(page)
            assert entered.wait(6)
            op = page.locator("#operation")
            rid = UUID(op.get_attribute("data-id"))
            assert str(rid) in page.url
            page.reload()
            expect(op).to_have_attribute("data-id", str(rid))
            expect(op).to_have_attribute("data-subscribed", "true")
            expect(op).to_have_attribute("data-status", "RUNNING")
        finally:
            release.set()
        expect(op).to_have_attribute("data-status", "COMPLETED")
        expect(page.locator("#messages article.assistant .prose")).to_have_text("Итог стенда")
        page.reload()
        expect(op).to_have_attribute("data-id", str(rid))
        expect(op).to_have_attribute("data-status", "COMPLETED")
        expect(page.locator("#messages article")).to_have_count(2)
        # Недопустимая область и отсутствие CSRF проверяются в той же вкладке.
        for suffix in ("", "/events", "/export"):
            path = f"/api/v1/requests/{rid}{suffix}?project_id={w.pid}&session_id={w.second}"
            assert page.evaluate("""async url => {
                const headers = url.includes('/events?') ? {Accept: 'text/event-stream'} : {};
                return (await fetch(url, {headers})).status;
            }""", path) == 404
        path = f"/api/v1/requests/{rid}/cancel"
        assert page.evaluate("async url => (await fetch(url, {method:'POST'})).status", path) == 403
    w.chat.assert_called_once()
    assert w.chat.call_args.args[0] == plan.messages
    profile = w.factory.call_args.args[0]
    assert profile.model == plan.model and profile.provider == plan.provider
    assert profile.sampling["temperature"] == task.temperature
    assert profile.max_output == plan.max_output == task.max_output
    assert len(rows(w.db, "SELECT * FROM op_dispatches")) == 1
    state = w.client.get_status(w.pid, w.sid, rid).state
    assert state.stats.total_tokens == 14


@pytest.mark.parametrize("claimed", [False, True])
def test_web19_stop_before_first_transport(engine, workspace, monkeypatch, claimed):
    w = workspace
    entered, release = Event(), Event()
    original = w.client._run

    def held(*args, **kwargs):
        if kwargs.get("accepted") is not None:
            entered.set()
            if not release.wait(20):
                raise TimeoutError("Не снят барьер подготовки")
        return original(*args, **kwargs)

    monkeypatch.setattr(w.client, "_run", held)
    with server(w.client, start_dispatcher=claimed) as origin, session(engine, origin, w) as page:
        try:
            _prepare(page, w.task.task)
            _preview(page)
            _subscribe(page)
            op = page.locator("#operation")
            if claimed:
                assert entered.wait(6)
            else:
                expect(op).to_have_attribute("data-status", "PENDING")
            expect(page.locator("#task")).to_be_editable()
            page.fill("#task", "После отмены")
            with page.expect_response(lambda r: r.url.endswith("/cancel")) as stopped:
                page.click("#stop")
            assert stopped.value.ok
        finally:
            release.set()
        expect(op).to_have_attribute("data-status", "CANCELLED")
        expect(page.locator("#stop")).to_be_hidden()
        expect(page.locator("#task")).to_have_value("После отмены")
        expect(page.locator("#preview")).to_be_enabled()
        expect(page.locator("#messages article")).to_have_count(0)
    assert not rows(w.db, "SELECT 1 FROM op_intervals WHERE finished_at IS NULL")
    assert not rows(w.db, "SELECT 1 FROM op_dispatches")
    assert not w.client.list_messages(w.pid, w.sid)
    w.chat.assert_not_called()


def _metric(group, name, value):
    expect(group.locator("dt", has_text=name).first.locator("xpath=following-sibling::dd[1]")).to_have_text(str(value))


@pytest.mark.parametrize("profile,default", [("local", "simple"), ("cloud", "full")])
@pytest.mark.parametrize("mode,windows", [("full", (1, 1)), ("simple", (0, 0)), ("adaptive", (1, 0))])
def test_web33_web34_web35_web36_web37_dialog_counts(engine, workspace, profile, default, mode, windows):
    """Две обычные реплики без порога и смены области. Границы стоимости отдельно в HTTP."""
    w = workspace
    with server(w.client) as origin, session(engine, origin, w) as page:
        expect(page.locator("#preview")).to_be_enabled()
        page.select_option("#profile", profile)
        expect(page.locator("#preview")).to_be_enabled()
        expect(page.locator("#destination")).to_contain_text("test-" + profile)
        expect(page.locator("#confirmation")).to_have_value(default)
        _select(page, "confirmation", mode)
        page.evaluate("""() => {
            window.openings = 0;
            new MutationObserver(records => {
                for (const r of records) if (r.oldValue === null) window.openings++;
            }).observe(document.querySelector('#draft'), {attributeFilter:['open'], attributeOldValue:true});
        }""")
        accepted = []
        page.on("response", lambda r: accepted.append(r.status) if r.request.method == "POST"
                and urlsplit(r.url).path == "/api/v1/requests" and r.ok else None)
        counts = []
        for i, task in enumerate(("Разбор", "Уточнение")):
            expect(page.locator("#confirmation")).to_have_value(mode)
            page.fill("#task", task)
            page.click("#preview" if mode == "full" else "#send")
            page.wait_for_function("""n => document.querySelector('#draft').open ||
                document.querySelectorAll('#messages article .prose').length === n""", arg=2*(i+1))
            if page.locator("#draft").is_visible():
                assert len(accepted) == w.chat.call_count == i
                page.click("#confirm")
            expect(page.locator("#messages article .prose")).to_have_count(2*(i+1))
            expect(page.locator("#operation")).to_have_attribute("data-status", "COMPLETED")
            expect(page.locator("#task")).to_have_value("")
            counts.append((page.evaluate("window.openings"), len(accepted), w.chat.call_count))
        print(profile, mode, "накопительно (окна, принято, вызовы):", counts)
        assert counts == [(windows[0], 1, 1), (sum(windows), 2, 2)]
        assert len(rows(w.db, "SELECT 1 FROM op_intervals")) == 2
        assert len(rows(w.db, "SELECT 1 FROM op_dispatches")) == 2


def test_web18_web28_web47_two_turns_without_switching(engine, workspace):
    w = workspace
    turns = [("Первая задача", "Первый итог"), ("Вторая задача", "Второй итог")]
    w.chat.side_effect = [ChatResult(text, "stop", Usage(10, 4, 14)) for _, text in turns]
    with server(w.client) as origin, session(engine, origin, w) as page:
        _prepare(page, turns[0][0])
        _select(page, "confirmation", "full")
        page.click("#save-draft")
        expect(page.locator("#chat-note")).to_contain_text("Черновик сохранён")
        assert "draft=" in page.url
        page.reload()
        expect(page.locator("#task")).to_have_value(turns[0][0])
        expect(page.locator("#profile")).to_have_value("local")
        expect(page.locator("#draft")).to_be_hidden()
        w.chat.assert_not_called()
        identifiers = set()
        for i, (task, answer) in enumerate(turns):
            if i:
                page.fill("#task", task)
            preview = _preview(page)
            if i:
                for text in turns[0]:
                    expect(preview).to_contain_text(text)
            page.click("#confirm")
            messages = page.locator("#messages article .prose")
            expect(messages).to_have_count(2 * (i + 1))
            expect(messages.last).to_have_text(answer)
            expect(page.locator("#operation")).to_have_attribute("data-status", "COMPLETED")
            expect(page.locator("#task")).to_have_value("")
            identifiers.add(UUID(page.locator("#operation").get_attribute("data-id")))
        assert len(identifiers) == w.chat.call_count == 2
        assert len(rows(w.db, "SELECT 1 FROM op_dispatches")) == 2
        assert [m.content for m in w.client.list_messages(w.pid, w.sid)] == [s for pair in turns for s in pair]
        assert turns[0][1] in str(w.chat.call_args.args[0])
        page.click("nav [data-view=stats]")
        page.select_option("#stats-session", str(w.sid))
        page.select_option("#stats-profile", "local")
        page.click("#report")
        records = page.locator("#records .record")
        expect(records).to_have_count(2)
        expect(records.last.locator("h3")).to_contain_text("test-local")
        for item in (records.first, records.last):
            _metric(item, "Запросов", 2)
            _metric(item, "Завершены", 2)
            _metric(item, "Всего токенов", 28)
            _metric(item, "Фактическая стоимость", "Неизвестно")
        page.select_option("#stats-session", str(w.second))
        page.click("#report")
        expect(records).to_have_count(1)
        _metric(records.first, "Запросов", 0)


def test_web10_web24_workflow_and_review(engine, workspace):
    w = workspace
    chain_data(w)
    before = history(w.db)
    with server(w.client) as origin, session(engine, origin, w) as page:
        _prepare(page, "Чат отдельно")
        _select(page, "confirmation", "simple")
        page.click("nav [data-view=review]")
        page.fill("#review-task", "Независимое ревью")
        page.fill("#candidate", "candidate")
        page.fill("#criteria", "Понятный ответ")
        page.click("#review-preview")
        data = page.locator("#draft-data")
        expect(data).to_contain_text(sha256(b"candidate").hexdigest())
        expect(data).to_contain_text("test-local")
        page.keyboard.press("Escape")
        expect(page.locator("#review-preview")).to_be_focused()
        page.click("nav [data-view=chain]")
        page.select_option("#spec", "development")
        page.fill("#chain-task", "Задача цепочки")
        page.click("#chain details > summary")
        for key, model in (("analyst", "A"), ("reviewer", "C"), ("implement", "B"), ("fix", "B")):
            page.select_option(f"#chain-routes [data-key={key}]", model)
        page.click("#chain-preview")
        steps = data.locator(".step")
        expect(steps).to_have_count(6)
        for i, model in enumerate("ABCBCA"):
            expect(steps.nth(i)).to_contain_text("engine-" + model)
        w.factory.assert_not_called()
        assert history(w.db) == before
        page.click("#confirm")
        expect(page.locator("#chain-status")).to_have_attribute("data-status", "COMPLETED", timeout=15000)
        _metric(page.locator("#chain-result"), "Вызовов", 6)
        _metric(page.locator("#chain-result"), "Всего токенов", 84)
        assert [call.args[0].name for call in w.factory.call_args_list] == list("ABCBCA")
        assert w.chat.call_count == 6
        assert not w.client.list_messages(w.pid, w.sid)
        page.click("nav [data-view=chat]")
        expect(page.locator("#task")).to_have_value("Чат отдельно")


def test_web44_late_block_never_reaches_dom(engine, workspace):
    w = workspace
    entered, release = Event(), Event()
    marker = "NEVER_PUBLISH_FRAGMENT"

    def chat(messages, on_token):
        on_token(marker)
        entered.set()
        if not release.wait(20):
            raise TimeoutError("Не снят барьер ответа")
        return ChatResult(marker, "content_filter", Usage(10, 4, 14))

    w.chat.side_effect = chat
    with server(w.client) as origin, session(engine, origin, w) as page:
        try:
            _prepare(page, "Пример с блокировкой")
            page.check("#stream")
            _preview(page)
            page.evaluate("""marker => {
                window.seenMarker = false;
                const check = text => {if (text?.includes(marker)) window.seenMarker = true;};
                new MutationObserver(records => {
                    for (const record of records) {
                        check(record.oldValue);
                        check(record.target.textContent);
                        for (const n of record.addedNodes) check(n.textContent);
                    }
                }).observe(document.body, {subtree:true, childList:true, characterData:true,
                                           characterDataOldValue:true});
            }""", marker)
            _subscribe(page)
            assert entered.wait(5)
            expect(page.locator("#operation")).to_have_attribute("data-status", "RUNNING")
            page.fill("#task", "После отказа")
            assert marker not in page.content()
        finally:
            release.set()
        expect(page.locator("#operation")).to_have_attribute("data-status", "FAILED")
        expect(page.locator("#task")).to_have_value("После отказа")
        expect(page.locator("#stop")).to_be_hidden()
        expect(page.locator("#operation")).to_contain_text("Ответ заблокирован")
        page.locator("#operation").get_by_role("button", name="Подробности").click()
        expect(page.locator("#detail-body")).to_contain_text("blocked_response")
        assert not page.evaluate("window.seenMarker")
        assert marker not in page.content()
        page.reload()
        expect(page.locator("#operation")).to_have_attribute("data-status", "FAILED")
        assert marker not in page.content()
    assert not w.client.list_messages(w.pid, w.sid)
    w.chat.assert_called_once()


def test_web31_legacy_read_only(engine, workspace):
    w = workspace
    index_sources(w)
    w.client.run(w.task)
    with SearchIndex(w.db, base_dir=w.db.parent) as index:
        index.refresh(w.pid, session_id=w.sid, use_active=False)
    w.factory.reset_mock()
    before = history(w.db)
    with server(w.client) as origin, session(engine, origin, w) as page:
        expect(page.locator("#migration-note")).to_be_visible()
        expect(page.locator("#messages article")).to_have_count(2)
        for name in ("task", "preview", "send", "new-session", "rename", "save-draft", "search-prepare"):
            expect(page.locator("#" + name)).to_be_disabled()
        page.click("#tab-search")
        page.fill("#query", "sample")
        page.click("#search-run")
        expect(page.locator("#matches")).to_contain_text("sample.py")
        expect(page.locator("#matches [data-action=pin]").first).to_be_disabled()
    assert before == history(w.db)
    w.factory.assert_not_called()


@pytest.mark.parametrize("mode", ["simple", "full", "adaptive"])
def test_web19_next_input_during_generation(engine, workspace, mode):
    """Следующий текст не меняет исполняемую команду и ждёт явного действия."""
    w = workspace
    entered, release = Event(), Event()
    following = "Следующий вопрос\nВторая строка"

    def chat(*args, **kwargs):
        entered.set()
        if not release.wait(30):
            raise TimeoutError("Не снят барьер ответа")
        return ChatResult("Первый ответ", "stop", Usage(10, 4, 14))

    w.chat.side_effect = chat
    with server(w.client) as origin, session(engine, origin, w) as page:
        task, stop, op = (page.locator("#" + key) for key in ("task", "stop", "operation"))
        try:
            _prepare(page, "Первый запрос")
            _select(page, "confirmation", mode)
            expect(stop).to_be_hidden()
            page.click("#preview" if mode == "full" else "#send")
            if mode != "simple":
                expect(page.locator("#draft")).to_be_visible()
                page.click("#confirm")
            # Сначала даём Playwright обработать локальные запросы, включая POST черновика.
            expect(op).to_have_attribute("data-status", "RUNNING")
            assert entered.wait(6)
            expect(stop).to_be_in_viewport()
            expect(stop).to_have_text("Стоп")
            expect(stop).to_be_enabled()
            expect(page.locator("#preview")).to_be_hidden()
            expect(page.locator("#send")).to_be_hidden()
            expect(task).to_be_editable()
            expect(task).to_have_value("")
            task.fill(following)
            task.press("Control+Enter")
            expect(page.locator("#draft")).to_be_hidden()
            expect(task).to_have_value(following)
            if mode == "simple":
                page.click(f'#sessions [data-id="{w.second}"]')
                expect(task).to_have_value("")
                expect(stop).to_be_hidden()
                page.click(f'#sessions [data-id="{w.sid}"]')
                expect(op).to_have_attribute("data-status", "RUNNING")
                expect(task).to_have_value(following)
                task.focus()
            if mode == "adaptive":
                # Транспорт уже вызван и не умеет прерываться. Ждём его фактический итог.
                with page.expect_response(lambda r: r.url.endswith("/cancel")) as cancelled:
                    stop.click()
                assert cancelled.value.ok
                expect(op).to_contain_text("остановка запрошена")
                expect(stop).to_have_text("Остановка…")
                expect(stop).to_be_disabled()
                expect(task).to_be_editable()
                expect(task).to_have_value(following)
                following += " после нажатия"
                task.fill(following)
            expect(task).to_be_focused()
        finally:
            release.set()
        expect(op).to_have_attribute("data-status", "COMPLETED")
        if mode == "adaptive":
            expect(op).to_contain_text("Остановка запрошена слишком поздно")
        expect(page.locator("#messages article")).to_have_count(2)
        expect(task).to_be_focused()
        expect(task).to_have_value(following)
        expect(stop).to_be_hidden()
        expect(page.locator("#preview")).to_be_enabled()
        expect(page.locator("#send")).to_be_visible(visible=mode != "full")
        assert following not in str(w.chat.call_args)
        if mode == "full":
            page.click("#save-draft")
            expect(page.locator("#chat-note")).to_contain_text("Черновик сохранён")
            page.reload()
            expect(task).to_have_value(following)
        expect(_preview(page)).to_contain_text(following)
        w.chat.assert_called_once()
        assert len(rows(w.db, "SELECT 1 FROM op_dispatches")) == 1
