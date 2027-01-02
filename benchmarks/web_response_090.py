"""WEB53. Замер только с временной базой и двумя подставными исполнителями."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import HTTPConnection
from importlib.metadata import version
import json
from math import ceil
from pathlib import Path
import platform
from random import SystemRandom
import re
import socket
import sqlite3
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic, perf_counter_ns
from unittest.mock import Mock, patch
from urllib.parse import urlencode, urlsplit
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5


ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))


@contextmanager
def server(client, **options):
    """Занять порт до запуска сервера; не выбирать его повторно после bind."""
    import uvicorn
    from llm_client.web.app import create_app

    host = "127.0.0.1"
    # На Windows bind(0) может вернуть, например, 6000. Chromium такой порт
    # блокирует. Пробуем высокие порты, сохраняя занятый сокет до остановки.
    for port in SystemRandom().sample(range(49152, 65536), 64):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind((host, port))
        except OSError:
            sock.close()
        else:
            break
    else:
        raise RuntimeError("Не удалось выделить локальный порт для браузерной проверки")
    with sock:
        port = sock.getsockname()[1]
        app = create_app(client, port=port, **options)
        config = uvicorn.Config(app, host=host, port=port, access_log=False, log_config=None,
                                ws="none", proxy_headers=False, timeout_graceful_shutdown=5)
        running = uvicorn.Server(config)
        thread = Thread(target=running.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            limit = monotonic() + 15
            while not running.started:
                if not thread.is_alive() or monotonic() >= limit:
                    raise RuntimeError("Не запустился временный сервер")
                Event().wait(0.01)
            yield f"http://{host}:{port}"
        finally:
            running.should_exit = True
            thread.join(15)
            if thread.is_alive():
                raise RuntimeError("Не завершился временный сервер")


@contextmanager
def chromium():
    """Изолированный профиль Playwright, без подключения к пользовательскому браузеру."""
    from playwright.sync_api import Error, sync_playwright

    with sync_playwright() as driver:
        args = [
            "--disable-background-networking", "--disable-component-update",
            "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
            "--proxy-server=http://127.0.0.1:1", "--proxy-bypass-list=127.0.0.1",
        ]
        for channel in (None, "chrome", "msedge"):
            try:
                browser = driver.chromium.launch(headless=True, channel=channel, args=args)
                break
            except Error:
                if channel == "msedge":
                    raise
        try:
            yield browser
        finally:
            browser.close()


API = "/api/v1"
GOALS = {"status": 500, "history": 1000, "cancel": 500, "sse": 500, "reload": 2000}
HISTORY = tuple(f"{n:04d}" + "A" * 1020 for n in range(50))
SCHEMA = "coord_0005"


@contextmanager
def database(base):
    from alembic import command
    from alembic.config import Config
    from llm_client.settings import profiles

    db = base / "synthetic.sqlite3"
    assert not db.exists()
    for section, target in (("alembic", "0005"), ("coord", SCHEMA)):
        config = Config(str(ROOT / "alembic.ini"), ini_section=section)
        config.attributes.update(database_path=db, maintenance=True)
        command.upgrade(config, target)
    folder = base / "config"
    folder.mkdir()
    (base / "prompts").mkdir()
    (base / "prompts" / "analyst.md").write_text("Роль", encoding="utf-8")
    models = {"default": "a", "profiles": {
        name: dict(provider="openai_compat", model="synthetic-" + name,
                   base_url=f"http://127.0.0.1:{port}/v1", api_key_env=None,
                   context_window=2000, max_output=100, tokenizer_safety=1.0)
        for name, port in (("a", 11434), ("b", 11435))}}
    (folder / "models.yaml").write_text(json.dumps(models), encoding="utf-8")
    with patch.object(profiles, "ROOT", base), patch.object(profiles, "load_dotenv"), \
            patch("tiktoken.get_encoding", return_value=Mock(encode_ordinary=list)):
        yield db


def seed(client, base):
    from llm_client.storage.entities import Message, SessionInfo, SessionState

    folder = base / "synthetic"
    folder.mkdir()
    project = client.register_project(folder, "Стенд").id
    sessions = [client.create_session(project, f"Диалог {n:02d}").id for n in range(13)]
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    info = SessionInfo(uuid4(), project, "История", now, now)
    items = tuple(Message(uuid4(), i + 1, "assistant" if i % 2 else "user", text, now)
                  for i, text in enumerate(HISTORY))
    with client.unit_of_work() as work:
        work.sessions.create(SessionState(info, messages=items))
        work.commit()
    return project, sessions, info.id


class Barrier:
    def __init__(self):
        self.calls = []
        self.entered = {name: Event() for name in ("a", "b")}
        self.release = Event()
        self.lock = Lock()

    def provider(self, profile):
        from llm_client.providers.base import ChatResult, Usage

        def chat(messages, **options):
            task, = re.findall(r"WEB53-\d{4}", messages[-1]["content"])
            with self.lock:
                self.calls.append((profile.name, task))
                self.entered[profile.name].set()
            if not self.release.wait(900):
                raise TimeoutError("Исполнитель не дождался окончания измерений")
            return ChatResult("Ответ " + task, "stop", Usage(10, 4, 14))
        return Mock(chat=chat)


@dataclass(frozen=True)
class Job:
    project: UUID
    session: UUID
    number: int

    @property
    def model(self):
        return "ab"[self.number % 2]

    @property
    def task(self):
        return f"WEB53-{self.number:04d}"

    @property
    def id(self):
        return str(uuid5(NAMESPACE_URL, self.task))

    @property
    def pair(self):
        return dict(project_id=str(self.project), session_id=str(self.session))

    def url(self, suffix=""):
        return f"{API}/requests/{self.id}{suffix}?" + urlencode(self.pair)


class Http:
    def __init__(self, origin):
        self.origin = origin
        self.address = urlsplit(origin).netloc
        self.connection = HTTPConnection(self.address, timeout=10)
        self.headers = {"Origin": origin, "Content-Type": "application/json"}

    def init(self):
        self.connection.request("GET", "/")
        with self.connection.getresponse() as response:
            assert response.status == 200
            [csrf] = re.findall(r'name="csrf-token" content="([^"]+)"', response.read().decode())
            self.headers["X-CSRF-Token"] = csrf

    def close(self):
        self.connection.close()

    def send(self, path, data=None, expect=(200,)):
        self.connection.request("GET" if data is None else "POST", path,
                                None if data is None else json.dumps(data), self.headers)
        with self.connection.getresponse() as response:
            value = json.loads(response.read())
            assert response.status in expect, (response.status, value)
            return value

    def start(self, job, *, full=False):
        fields = dict(**job.pair, mode="simple", payload=dict(model=job.model, task=job.task))
        draft = self.send(API + "/drafts", dict(**fields, kind="request"), (200, 201))
        body = {**fields, "operation_id": job.id, **{key: draft[key] for key in
                ("draft_id", "draft_revision", "session_revision")}}
        result = self.send(API + "/requests", body, (503,) if full else (202,))
        if full:
            assert result["code"] == "queue_full"
        else:
            assert result["operation_id"] == job.id

    @contextmanager
    def listen(self, job):
        cursor = self.send(job.url())["cursor"]
        with closing(HTTPConnection(self.address, timeout=10)) as connection:
            connection.request("GET", job.url("/events"),
                               headers={"Origin": self.origin, "Last-Event-ID": cursor})
            with connection.getresponse() as response:
                assert response.status == 200
                assert response.headers["Content-Type"].startswith("text/event-stream")
                yield response, cursor


def receive(response, cursor, job):
    generation, last = cursor.split(":")
    seq, fields = int(last), {}
    deadline = monotonic() + 10
    while monotonic() < deadline:
        line = response.readline()
        assert line, "Обрыв до события отмены"
        line = line.decode().strip()
        if line:
            key, _, value = line.partition(":")
            fields[key] = value.strip()
        elif "data" in fields:
            data = json.loads(fields["data"])
            observed = perf_counter_ns()
            seq += 1
            assert fields["id"] == f"{generation}:{seq}"
            assert data["seq"] == seq and data["stream_id"] == generation
            assert data["operation_id"] == job.id and data["type"] == fields["event"] != "reset"
            if data["payload"].get("status") == "CANCELLED":
                return observed
            fields.clear()
    raise TimeoutError("Нет события отмены")


def timed(func, *args, **kwargs):
    start = perf_counter_ns()
    result = func(*args, **kwargs)
    return perf_counter_ns() - start, result


def restore(page, job):
    page.reload(wait_until="domcontentloaded", timeout=10000)
    page.wait_for_function("""({project, session, id}) => {
        const current = document.querySelector('#sessions [aria-current=true]');
        const state = document.querySelector('#operation');
        return document.querySelector('#project')?.value === project &&
            current?.dataset.id === session && state?.dataset.id === id &&
            state.dataset.status === 'RUNNING' && state.dataset.subscribed === 'true' &&
            state.getClientRects().length > 0 && state.innerText.includes(id);
    }""", arg=dict(project=str(job.project), session=str(job.session), id=job.id), timeout=10000)


def sample(http, page, active, history, job, commits, reader):
    measurements = {}
    with http.listen(job) as (stream, cursor):
        received = reader.submit(receive, stream, cursor, job)
        measurements["status"], value = timed(http.send, active.url())
        assert value["operation_id"] == active.id and value["status"] == "RUNNING"
        url = f"{API}/sessions/{history}/messages?project_id={job.project}&limit=50"
        measurements["history"], value = timed(http.send, url)
        assert tuple(item["content"] for item in value["items"]) == HISTORY
        measurements["reload"], _ = timed(restore, page, active)
        url = f"{API}/requests/{job.id}/cancel"
        measurements["cancel"], value = timed(http.send, url, job.pair)
        assert value["operation_id"] == job.id and value["status"] == "CANCELLED"
        measurements["sse"] = received.result(timeout=10) - commits.pop(job.id)
        assert measurements["sse"] >= 0
    return measurements


def reconcile(db, barrier, completed, cancelled):
    expected = Counter((job.model, job.task) for job in completed)
    assert Counter(barrier.calls) == expected
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as sql:
        assert not sql.execute("PRAGMA foreign_key_check").fetchall()
        states = sql.execute("SELECT id,status FROM llm_requests").fetchall()
        assert dict(states) == {UUID(job.id).hex: status for status, group in
                                (("COMPLETED", completed), ("CANCELLED", cancelled)) for job in group}
        assert sql.execute("SELECT count(*) FROM op_dispatches").fetchone() == (len(completed),)
        actual = sql.execute("SELECT request_id,session_id,role,content FROM messages "
                             "WHERE request_id IS NOT NULL").fetchall()
        pairs = [(UUID(job.id).hex, job.session.hex, role, prefix + job.task)
                 for job in completed for role, prefix in (("user", ""), ("assistant", "Ответ "))]
        assert sorted(actual) == sorted(pairs)
        usage = sql.execute("SELECT sum(prompt_tokens),sum(completion_tokens),sum(total_tokens) "
                            "FROM llm_requests").fetchone()
        assert usage == tuple(n * len(completed) for n in (10, 4, 14))
        return dict(completed=len(completed), cancelled=len(cancelled), calls=len(barrier.calls),
                    pairs=len(actual) // 2, total_tokens=usage[-1])


def exercise(http, browser, data, barrier, commits, warmup, count, results):
    project, sessions, history = data
    active = [Job(project, sessions[i], i) for i in range(2)]
    waiting = deque(Job(project, sessions[i], i) for i in range(2, 12))
    cancelled = []
    blocked, errors = [], []
    context = browser.new_context(service_workers="block")

    def guard(route):
        if route.request.url.startswith(http.origin + "/"):
            route.continue_()
        else:
            blocked.append(route.request.url)
            route.abort()

    context.route("**/*", guard)
    try:
        http.init()
        for job in active:
            http.start(job)
            assert barrier.entered[job.model].wait(10), job
        for job in waiting:
            http.start(job)
        http.start(Job(project, sessions[12], 9999), full=True)
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        first = active[0]
        page.goto(f"{http.origin}/#project={project}&session={first.session}&kind=request&id={first.id}",
                  wait_until="domcontentloaded", timeout=10000)
        with ThreadPoolExecutor(max_workers=1) as reader:
            for i in range(warmup + count):
                assert len(waiting) == 10 and len(barrier.calls) == 2
                current = waiting.popleft()
                observation = sample(http, page, first, history, current, commits, reader)
                assert not errors and not blocked, (errors, blocked)
                if i >= warmup:
                    for key, value in observation.items():
                        results[key].append(value)
                cancelled.append(current)
                replacement = Job(project, current.session, 12 + i)
                http.start(replacement)
                waiting.append(replacement)
    finally:
        barrier.release.set()
        context.close()
    completed = active + list(waiting)
    for job in completed:
        limit = monotonic() + 30
        while True:
            status = http.send(job.url())
            if status["terminal"]:
                break
            assert monotonic() < limit, status
            Event().wait(0.025)
        assert status["status"] == "COMPLETED" and status["answer"] == "Ответ " + job.task
    return completed, cancelled


def main():
    import psutil
    from sqlalchemy import event
    from sqlalchemy.orm import Session
    from llm_client import LLMClient

    if not __debug__:
        raise RuntimeError("Стенд нельзя запускать с отключёнными проверками")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Проверка стенда, не приёмка WEB53")
    args = parser.parse_args()
    warmup, count = (1, 2) if args.smoke else (10, 100)
    barrier, commits = Barrier(), {}
    results = {key: [] for key in GOALS}

    def committed(session):
        rid = session.info.get("cancelled_operation")
        if rid is not None:
            commits[str(rid)] = perf_counter_ns()

    with TemporaryDirectory(prefix="web53-") as tmp, database(Path(tmp)) as db, \
            LLMClient(tmp, database=db, provider_factory=barrier.provider) as client, chromium() as browser:
        data = seed(client, Path(tmp))
        print(json.dumps(dict(os=platform.platform(), cpu=platform.processor(), ram=psutil.virtual_memory().total,
                              python=platform.python_version(), chromium=browser.version, schema=SCHEMA,
                              sqlite=sqlite3.sqlite_version, app=version("llm-client"), playwright=version("playwright"),
                              workers=2, waiting=10, queue_timeout=900, sessions=14, history="50x1024",
                              warmup=warmup, n=count, smoke=args.smoke)), flush=True)
        event.listen(Session, "after_commit", committed)
        try:
            with server(client, workers=2, waiting=10, queue_timeout=900) as origin, closing(Http(origin)) as http:
                completed, cancelled = exercise(http, browser, data, barrier, commits, warmup, count, results)
        finally:
            event.remove(Session, "after_commit", committed)
        assert not commits
        print(json.dumps(reconcile(db, barrier, completed, cancelled)))
    exceeded = []
    for key, limit in GOALS.items():
        values = sorted(results[key])
        assert len(values) == count
        p95 = values[ceil(0.95 * count) - 1] / 1e6
        print(f"{key}: N={count} P95={p95:.3f} ms max={values[-1] / 1e6:.3f} ms")
        if p95 > limit:
            exceeded.append(key)
    assert not exceeded, exceeded


if __name__ == "__main__":
    main()
