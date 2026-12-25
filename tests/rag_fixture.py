"""Доверенная граница эталона rag-070-1: снимок, имена и изолированный ввод-вывод."""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
import re
import socket
import stat
import sys
from threading import Lock
from unicodedata import normalize
from unittest.mock import patch
from uuid import UUID

PID, ACTIVE, PAST = (UUID(int=i) for i in (101, 102, 103))
KS = (1, 5, 10, 20)
INSTRUCTION = "Анализируй только представленные источники. Указывай доказательства по коду."
CASE_IDS = {"history", "overflow", "fts", "limit", "past"}
CANONICAL = "42c2004e50376d2dc647fd9f7363cb628578dd9663a45501834bb85eb6f09d6f"
VERIFIER_VERSION = "rag-check-2"
_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])", re.I)


def require(ok, text):
    if not ok:
        raise ValueError(f"Ошибка проверки эталона: {text}")


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def message_id(session, pair, answer=False):
    return UUID(int=session.int * 1000 + pair * 2 + 1 + int(answer))


def check_paths(names):
    """Проверка всего пространства имён без обращения к файловой системе."""
    paths, dirs = {}, {}
    for name in names:
        require(type(name) is str and name and not PureWindowsPath(name).anchor
                and "\\" not in name, "нужен относительный путь с разделителем /")
        parts = name.split("/")
        for part in parts:
            require(part not in ("", ".", "..") and part.rstrip(". ") == part
                    and not any(ord(c) < 32 or c in '<>:"|?*' for c in part)
                    and not _DEVICE.fullmatch(part.split(".", 1)[0].rstrip(" ")),
                    "недопустимый компонент имени")
        folded = normalize("NFC", name).casefold()
        require(folded not in paths and folded not in dirs, "коллизия имён файлов")
        for i in range(1, len(parts)):
            directory = "/".join(parts[:i])
            key = normalize("NFC", directory).casefold()
            require(key not in paths and dirs.get(key, directory) == directory,
                    "коллизия имени каталога")
            dirs[key] = directory
        paths[folded] = name


def validate_spec(spec):
    require(type(spec) is dict and set(spec) == {
        "version", "provenance", "prompt_budget", "output_reserve", "safety",
        "limit", "files", "file_sha256", "active_history", "past_history", "cases"
    }, "структура манифеста")
    for key, expected in (("version", "rag-070-1"), ("prompt_budget", 6144),
                          ("output_reserve", 1024), ("safety", 1.0), ("limit", KS[-1])):
        require(type(spec[key]) is type(expected) and spec[key] == expected, key)
    files, hashes = spec["files"], spec["file_sha256"]
    require(type(files) is dict and type(hashes) is dict and files.keys() == hashes.keys(),
            "файлы и их контрольные суммы")
    check_paths(files)
    require(all(type(text) is str and digest(text) == hashes[name] for name, text in files.items()),
            "контрольная сумма файла")
    require(type(spec["cases"]) is list and all(type(c) is dict and
            set(c) == {"id", "ru", "exact", "evidence"} for c in spec["cases"]), "задачи")
    require(len(spec["cases"]) == len(CASE_IDS) and {c["id"] for c in spec["cases"]} == CASE_IDS,
            "набор задач")
    # Полный независимый отпечаток фиксирует также историю, параметры, запросы и разметку.
    canonical = json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(digest(canonical) == CANONICAL, "манифест изменён под прежней версией")


def read_snapshot(path):
    def unique(pairs):
        d = {}
        for key, value in pairs:
            require(key not in d, "повтор поля JSON")
            d[key] = value
        return d
    raw = path.read_bytes()
    spec = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    validate_spec(spec)
    return spec, sha256(raw).hexdigest()


def no_link(path):
    info = path.lstat()
    require(not stat.S_ISLNK(info.st_mode) and not
            (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT),
            "ссылки и точки повторной обработки не допускаются")


def materialize(base, spec):
    """Вход проверяется целиком до первой записи; каталог принадлежит одному запуску."""
    validate_spec(spec)
    base = Path(base).absolute()
    for part in (base, *base.parents):
        no_link(part)
    require(base.is_dir() and not any(base.iterdir()), "нужен отдельный пустой каталог")
    root = base / "corpus"
    targets = [(root / name, body.encode("utf-8")) for name, body in spec["files"].items()]
    for path, _ in targets:
        require(path.resolve().is_relative_to(root.resolve()) and not path.exists(),
                "недопустимая конечная точка записи")
    root.mkdir()
    for path, data in targets:
        no_link(root)
        parent = root
        for part in path.relative_to(root).parts[:-1]:
            parent = parent / part
            parent.mkdir(exist_ok=True)
            no_link(parent)
        require(path.resolve().is_relative_to(root), "выход за каталог корпуса")
        with path.open("xb") as file:
            file.write(data)
    return root


# Хук CPython может перехватить и заранее сохранённую ссылку на сетевую функцию.
# Вне контекста он не действует; один хук на процесс, счётчик поддерживает вложенность.
_OFFLINE_DEPTH = 0
_HOOK_READY = False
_LOCK = Lock()
_NETWORK_EVENTS = {"socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg",
                   "socket.gethostbyname", "socket.gethostbyaddr", "socket.getaddrinfo",
                   "socket.getnameinfo"}


def _audit(event, args):
    if _OFFLINE_DEPTH and (event in _NETWORK_EVENTS or
            (event == "socket.__new__" and len(args) > 1 and args[1] in (socket.AF_INET, socket.AF_INET6))):
        raise AssertionError("Сетевое событие запрещено для эталона")


def _blocked(*args, **kwargs):
    raise AssertionError("Сетевое обращение запрещено для эталона")


def _install_blocks(stack):
    for obj, names in (
        (socket, ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr",
                  "getnameinfo", "getfqdn", "create_connection", "create_server")),
        (socket.socket, ("connect", "connect_ex", "send", "sendall", "sendto", "sendmsg",
                         "sendfile", "bind", "listen", "accept", "recv", "recvfrom", "recvmsg")),
    ):
        for name in names:
            if hasattr(obj, name) and getattr(obj, name) is not _blocked:
                stack.enter_context(patch.object(obj, name, _blocked))


_PATCHES = None


@contextmanager
def offline():
    """Охватывает и пересекающиеся входы в этом процессе, но не чужой код или процессы ОС."""
    global _HOOK_READY, _OFFLINE_DEPTH, _PATCHES
    with _LOCK:
        if not _HOOK_READY:
            sys.addaudithook(_audit)
            _HOOK_READY = True
        if _OFFLINE_DEPTH == 0:
            with ExitStack() as pending:
                _install_blocks(pending)
                _PATCHES = pending.pop_all()
        else:
            # Между входами тест или библиотека могли установить другой резолвер.
            # Возвращаем защиту до передачи управления; восстановление общее и обратное.
            _install_blocks(_PATCHES)
        _OFFLINE_DEPTH += 1
    try:
        yield
    finally:
        with _LOCK:
            if _OFFLINE_DEPTH == 1:
                _PATCHES.close()
                _PATCHES = None
            _OFFLINE_DEPTH -= 1
