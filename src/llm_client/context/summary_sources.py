"""Восстановление резюме из исходной истории и ревизий, без отдельной копии текста."""
from hashlib import sha256
from pathlib import Path

from . import summary
from .history import Session, source_manifest_digest
from ..file_policy import ContextChanged, FilePolicy
from ..storage.entities import SessionState


def _revisions(session, size, execution, root):
    if isinstance(session, SessionState):
        # Источники привязаны к исходным UUID запросов, а не к текущему набору файлов.
        with execution.factory() as work:
            for i in range(0, size, 2):
                user, answer = session.messages[i:i+2]
                if (user.sequence_number != i + 1 or answer.sequence_number != i + 2
                        or user.request_id != answer.request_id):
                    raise ContextChanged("Изменились источники пары")
                if user.request_id is None:
                    raise ContextChanged("У пары нет подтверждённых ревизий запроса")
                request = work.requests.get(user.request_id)
                if request is None or request.session_id != session.info.id:
                    raise ContextChanged("Запрос не принадлежит диалогу")
                verify = getattr(work.contexts, "verified_fragments", None)
                fragments = verify(user.request_id, revision=i // 2) if verify else None
                if fragments is None:
                    raise ContextChanged("Не подтверждён состав исторического запроса")
                for fragment in fragments:
                    yield fragment.relative_path, fragment.sha256
    else:
        if session.project_root is not None and session.project_root != root:
            raise ContextChanged("Сменился корень проекта JSON")
        root_hash = sha256(str(root).encode()).hexdigest()
        no_root_hash = sha256(str(None).encode()).hexdigest()
        for i in range(0, size, 2):
            files = session.messages[i].get("files")
            answer = session.messages[i+1]
            hashes = answer.get("source_hashes")
            if (not isinstance(files, list) or not isinstance(hashes, list)
                    or len(files) != len(hashes)
                    or not all(isinstance(item, str) and item for item in (*files, *hashes))):
                raise ContextChanged("Не подтверждён состав источников JSON")
            owner = answer.get("project_root_sha256")
            if not isinstance(owner, str):
                raise ContextChanged("Не подтверждён корень JSON")
            # Для прежних пар без корня передача файлов была невозможна.
            legacy_empty = not files and owner == no_root_hash and "source_manifest_sha256" not in answer
            if not legacy_empty and answer.get("source_manifest_sha256") != source_manifest_digest(owner, files, hashes):
                raise ContextChanged("Не подтверждён состав источников JSON")
            # До первой привязки корня допустимы только явно бесфайловые пары.
            if not files and owner == no_root_hash:
                continue
            if session.project_root is None or owner != root_hash:
                raise ContextChanged("Пара относится к другому корню JSON")
            yield from zip(files, hashes)


def checked_sources(session, size, execution, root, no_files, api_key_env):
    revisions = tuple(dict.fromkeys(_revisions(session, size, execution, root)))
    return verify_revisions(revisions, root, no_files, api_key_env)


def verify_revisions(revisions, root, no_files, api_key_env):
    """Проверяем файлы в момент использования, в том числе при прямой подготовке."""
    from ..retrieval import current_source

    current = []
    for name, digest in revisions:
        relative = Path(name)
        if (no_files or root is None or relative.anchor or ".." in relative.parts
                or name.startswith("[внешний файл ")):
            raise ContextChanged("Источник резюме недоступен")
        actual = current_source(root / relative, api_key_env).sha256
        if actual != digest:
            raise ContextChanged("Источник резюме изменился")
        current.append((name, actual))
    return tuple(current)


def prepare_summary(session, execution, root, no_files, api_key_env, level=summary.DEFAULT_LEVEL):
    """Две последние пары остаются целиком. Сокращаем только более старые сообщения."""
    size = len(session.messages) - 4
    if size <= 0:
        return None
    try:
        if isinstance(session, SessionState):
            prefix = session.messages[:size]
            pairs = [dict(role=m.role, content=m.content) for m in prefix]
            ids = tuple(m.id for m in prefix)
            scope = dict(project_id=session.info.project_id, session_id=session.info.id,
                         revision=session.info.revision)
        else:
            pairs = session.transport_history()[:size]
            ids = ()
            scope = dict(revision=len(session.messages)//2)
        sources = checked_sources(session, size, execution, root, no_files, api_key_env)
        policy = FilePolicy(api_key_env)
        for msg in pairs:
            policy.check_text(msg["content"], "история")
        result = summary.safe_summarize_history(pairs, ids, sources, level=level, **scope)
        item = result
        while item is not None:
            policy.check_text(item.summary_text, "резюме")
            item = item.fallback
        return result
    except (ValueError, OSError, TypeError, KeyError):
        return None


def verify_summary(saved, session, execution, root, no_files, api_key_env):
    """После публикации не заменяем уже проверенный план другим."""
    if isinstance(session, SessionState):
        project, current, _ = execution.load(None)
        if (Path(project.root_path) != root or current.info.id != session.info.id
                or current.info.project_id != session.info.project_id
                or current.info.revision != session.info.revision or current.messages != session.messages):
            raise ContextChanged("История изменилась")
    else:
        current = Session.load(session.path, log=lambda _: None)
        if (current.created != session.created or current.messages != session.messages
                or current.project_root != session.project_root):
            raise ContextChanged("История JSON изменилась")
    sources = checked_sources(current, saved.last_sequence_number, execution, root, no_files, api_key_env)
    if sources != saved.source_hashes:
        raise ContextChanged("Изменились ревизии источников")
    policy = FilePolicy(api_key_env)
    for msg in current.messages[:saved.last_sequence_number]:
        policy.check_text(msg.content if isinstance(current, SessionState) else msg["content"], "история")
