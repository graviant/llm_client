"""Выполнение задач без зависимости от командной строки."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from .context.builder import build_messages
from .context.history import Session, file_sha256
from .file_policy import FilePolicy
from .project_loader import build_chunks, common_root, file_label, render_materials, scan_project
from .providers.base import ChatResult, Provider, Usage
from .providers.registry import create_provider
from .settings.profiles import ROOT, ModelProfile, load_profile


class InputError(ValueError):
    """Ошибки входных данных, для которых CLI показывает справку."""


@dataclass(frozen=True)
class TaskRequest:
    """Если задача не указана, читается task.md из каталога клиента."""

    task: str | None = None
    task_file: str | Path | None = None
    model: str | None = None
    project: str | Path | None = None
    files: Sequence[str | Path] = ()
    add: Sequence[str | Path] = ()
    no_files: bool = False
    new_session: bool = False
    dry_run: bool = False


@dataclass
class ContextPlan:
    profile: str
    model: str
    base_url: str
    messages: list[dict[str, str]]
    files: list[Path]
    estimated_tokens: int
    prompt_budget: int
    tokens_by_section: dict[str, int] = field(default_factory=dict)


@dataclass
class TaskResult:
    plan: ContextPlan
    answer: str
    finish_reason: str | None
    usage: Usage
    elapsed: float
    output_path: Path
    session_path: Path
    backup_path: Path | None


class LLMClient:
    """Клиент для Python и CLI. Сессия перечитывается при каждом вызове."""

    def __init__(
        self,
        base_dir: str | Path = ROOT,
        *,
        provider_factory: Callable[[ModelProfile], Provider] = create_provider,
        log: Callable[[str], None] | None = None,
    ):
        self.base_dir = Path(base_dir).resolve()
        self._provider_factory = provider_factory
        self._log = log if log is not None else lambda message: None

    def ask(self, task: str | None = None, **options) -> TaskResult | ContextPlan:
        """Краткая форма run(TaskRequest(...)). При dry_run=True возвращает план."""
        return self.run(TaskRequest(task=task, **options))

    def run(self, request: TaskRequest) -> TaskResult | ContextPlan:
        if request.no_files and (request.project is not None or request.files or request.add):
            raise InputError('--no-files нельзя совмещать с --project, --files и --add')
        if request.task is not None and request.task_file is not None:
            raise InputError('Укажите только task или task_file')

        profile = load_profile(request.model, self.base_dir / 'config' / 'models.yaml',
                               env_file=self.base_dir / '.env')
        self._log(f'[profile] {profile.name}, model={profile.model}')
        policy = FilePolicy(profile.api_key_env)
        prompt = self._read_required(self.base_dir / 'prompts' / 'analyst.md', policy)
        if request.task is None:
            path = Path(request.task_file) if request.task_file is not None else self.base_dir / 'task.md'
            task = self._read_required(path, policy)
        else:
            task = request.task.strip()
            if not task:
                raise InputError('Текст задачи пуст')

        policy.check_text(prompt, "системная инструкция")
        policy.check_text(task, "задача")
        path = self.base_dir / 'sessions' / 'session.json'
        session = Session.new(path) if request.new_session else Session.load(path, log=self._log)
        if request.no_files:
            files, hashes = session.files, {}
            self._log('[files] Файлы не читаются и не отправляются')
        else:
            files, hashes = self._select_files(request, session, policy)
        plan = self._build_plan(profile, prompt, task, session, [] if request.no_files else files, policy)
        if request.dry_run:
            self._log('[dry-run] Запрос в API не отправлялся. Сессия не изменена.')
            return plan

        response = self._provider_factory(profile).chat(plan.messages)
        if not response.content.strip():
            raise RuntimeError(f'Пустой ответ модели: {response.finish_reason}. Сессия не изменена. '
                               'Если reason=length, увеличьте max_output в профиле.')
        if response.finish_reason == 'length':
            self._log('[warn] Ответ оборван по max_output. Увеличьте max_output в профиле.')

        session.files = files
        for sent in plan.files:
            session.hashes[str(sent)] = hashes[str(sent)]
        return self._save(session, plan, task, response)

    def _display(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.base_dir))
        except ValueError:
            return str(path)

    def _read_required(self, path: Path, policy: FilePolicy) -> str:
        path = policy.require(path)
        if not path.is_file():
            raise InputError(f'Файл не найден: {path}')
        text = path.read_text('utf-8-sig').strip()
        if not text:
            raise InputError(f'Файл пуст или содержит только пробелы: {path}. Введите текст и сохраните файл.')
        self._log(f'[input] {self._display(path)}: {len(text)} символов')
        return text

    def _select_files(self, request: TaskRequest, session: Session,
                      policy: FilePolicy) -> tuple[list[Path], dict[str, str]]:
        if isinstance(request.files, (str, Path)) or isinstance(request.add, (str, Path)):
            raise InputError('Для files и add передайте список путей')
        project = (policy.require(Path(request.project), directory=True)
                   if request.project is not None else None)
        if project is not None or request.files:
            if project is not None and not project.is_dir():
                raise InputError(f'Папка не найдена: {project}')
            file_set = (scan_project(project, policy=policy, log=self._log) if project else []) + list(request.files)
            session.project_root = project
            source = 'новый набор'
        else:
            file_set = list(session.files)
            source = 'набор из сессии' if file_set else 'набор пуст'
        file_set += request.add
        file_set = list(dict.fromkeys(policy.require(Path(p)) for p in file_set))

        for path in file_set:
            if not path.is_file():
                raise InputError(f'Файл из набора не найден: {path}. Задайте набор заново через --project или --files.')

        if session.project_root is None:
            session.project_root = (self.base_dir if all(p.is_relative_to(self.base_dir) for p in file_set)
                                    else common_root(file_set))

        hashes = {str(p): file_sha256(p) for p in file_set}
        self._log(f'[files] {source}: {len(file_set)}')
        for index, path in enumerate(file_set, 1):
            label = file_label(path, session.project_root, index)
            status = session.file_status(path, hashes[str(path)])
            self._log(f'[file] {label}' + (f'  ({status})' if status else ''))
        return file_set, hashes

    def _build_plan(self, profile: ModelProfile, system_prompt: str, task: str,
                    session: Session, send: list[Path], policy: FilePolicy) -> ContextPlan:
        chunks = build_chunks(send, project_root=session.project_root, policy=policy, log=self._log)
        history = session.transport_history()
        prepared = build_messages(
            instruction=system_prompt, history=history,
            materials=render_materials(chunks) if chunks else '', task=task,
            budget=profile.prompt_budget, safety=profile.tokenizer_safety,
            merge_user_messages=profile.capabilities.merge_user_messages,
        )
        for message in prepared.history:
            policy.check_text(message["content"], "история диалога")
        costs = prepared.tokens
        total = sum(costs.values())
        url = urlsplit(profile.base_url)
        endpoint = url._replace(netloc=url.netloc.rsplit('@', 1)[-1], query='', fragment='').geturl()
        self._log(f'[request] {endpoint} | {profile.model} | сообщений: {len(prepared.messages)} | '
                  f'файлов: {len(send)}')
        self._log(f'[history] сообщений в запросе: {len(prepared.history)} из {len(history)}')
        self._log(f'[budget] инструкция ≈{costs["system"]:,}, история ≈{costs["history"]:,}, '
                  f'материалы ≈{costs["materials"]:,}, задача ≈{costs["task"]:,}; '
                  f'итого ≈{total:,} / {profile.prompt_budget:,} токенов')
        return ContextPlan(profile.name, profile.model, profile.base_url, prepared.messages,
                           send, total, profile.prompt_budget, costs)

    def _save(self, session: Session, plan: ContextPlan, task: str, res: ChatResult) -> TaskResult:
        answer, reason = res.content, res.finish_reason
        stamp = datetime.now().strftime('%Y-%m-%d_%H%M%S_%f')
        labels = [file_label(p, session.project_root, i) for i, p in enumerate(plan.files, 1)]
        session.add_turn(task, labels, answer,
                         profile=plan.profile, model=plan.model,
                         finish_reason=reason, usage=asdict(res.usage))
        backup = session.save(stamp)
        if backup:
            self._log(f'[backup] {backup}')

        out = self.base_dir / 'outputs' / f'answer_{stamp}.md'
        out.parent.mkdir(exist_ok=True)
        out.write_text(f'# Ответ {plan.profile}\n\nmodel: {plan.model}\n'
                       f'finish_reason: {reason}\n'
                       f'usage: {res.usage}\n'
                       f'время: {res.elapsed:.1f} c\n'
                       f'файлы: {len(plan.files)}\n\n---\n\n{answer}', encoding='utf-8')
        return TaskResult(plan, answer, reason, res.usage, res.elapsed, out, session.path, backup)
