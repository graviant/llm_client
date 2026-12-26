"""Локальный реестр исходников и AST-метаданных, без полнотекстового поиска."""
from __future__ import annotations

import ast
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa

from .catalog import InputError, parse_id
from .file_policy import FilePolicy, FileBlocked
from .project_loader import scan_project, read_source, split_source
from .storage import models as m
from .storage.database import create_session_factory, create_sqlite_engine
from .settings.profiles import ROOT, IndexKeyPolicy

PARSER_VERSION = f"ast-2.{sys.version_info.major}.{sys.version_info.minor}"


@dataclass(frozen=True)
class Symbol:
    name: str
    kind: str
    signature: str
    decorators: tuple[str, ...]
    start_line: int
    end_line: int


@dataclass(frozen=True)
class Dependency:
    kind: str
    source: str
    target: str
    line: int
    target_path: str | None = None
    uncertain: bool = True


@dataclass(frozen=True)
class IndexEntry:
    path: str
    sha256: str
    encoding: str
    status: str
    ranges: tuple[tuple[int, int, int], ...]
    symbols: tuple[Symbol, ...]
    dependencies: tuple[Dependency, ...]


@dataclass(frozen=True)
class IndexUpdate:
    parsed: int
    unchanged: int
    removed: int
    syntax_errors: int


def _module(path: str) -> str:
    pieces = list(Path(path).with_suffix("").parts)
    if pieces[0] == "src" and len(pieces) > 1:
        pieces.pop(0)
    if pieces[-1] == "__init__":
        pieces.pop()
    return ".".join(pieces)


@dataclass
class _Scope:
    kind: str
    parent: _Scope | None
    bindings: dict[str, list[tuple[str | None, tuple[int, int]]]] = field(default_factory=dict)
    globals: set[str] = field(default_factory=set)
    nonlocals: set[str] = field(default_factory=set)
    wildcard: bool = False
    conditional_level: int = 0

    def bind(self, name, target=None, line=0, column=0):
        # Привязка в ветви могла не выполниться (поиск имени в классе может перейти к глобальной области).
        self.bindings.setdefault(name, []).append((None if self.conditional_level else target, (line, column)))

    def module(self):
        scope = self
        while scope.parent is not None:
            scope = scope.parent
        return scope

    def nonlocal_scope(self, name):
        scope = self.parent
        while scope is not None and scope.parent is not None:
            if name in scope.bindings and name not in scope.globals and name not in scope.nonlocals:
                return scope
            scope = scope.parent
        return None

    def resolve(self, name, position=None):
        if self.parent is not None and name in self.globals:
            return self.module().resolve(name)
        if name in self.nonlocals:
            scope = self.nonlocal_scope(name)
            return scope.resolve(name) if scope is not None else None
        if self.wildcard:
            return None
        bindings = self.bindings.get(name)
        if bindings is not None:
            targets = {target for target, _ in bindings}
            # Не считаем целью несвязанное локальное имя, повторное присваивание или неоднозначный импорт.
            if len(targets) != 1 or position is not None and all(at >= position for _, at in bindings):
                return None
            return next(iter(targets))
        return self.parent.resolve(name, position if self.kind in {"class", "comprehension"} else None) if self.parent is not None else None


def _import_targets(node, package):
    """Имена целей импорта для индекса и координат поиска."""
    if isinstance(node, ast.Import):
        return tuple(alias.name for alias in node.names)
    prefix = node.module or ""
    if node.level:
        parts = package.split(".") if package else []
        if node.level > len(parts):
            prefix = "." * node.level + prefix
        else:
            prefix = ".".join(parts[:len(parts) - node.level + 1] + ([prefix] if prefix else []))
    return tuple(prefix + alias.name if prefix.endswith(".") else
                 f"{prefix}.{alias.name}" if prefix else alias.name for alias in node.names)


class _Python(ast.NodeVisitor):
    def __init__(self, path: str):
        self.module = _module(path)
        self.package = self.module if Path(path).stem == "__init__" else self.module.rpartition(".")[0]
        self.stack: list[str] = []
        self.kinds: list[str] = []
        self.scope = _Scope("module", None)
        self.scopes = [self.scope]
        self.calls: list[tuple[int, _Scope, str, tuple[int, int]]] = []
        self.symbols: list[Symbol] = []
        self.dependencies: list[Dependency] = []

    def _dep(self, node, kind, target):
        self.dependencies.append(Dependency(kind, ".".join(self.stack), target, node.lineno))

    def _enter(self, kind):
        old = self.scope
        # Пространства имён классов не являются внешними лексическими областями методов, лямбда-функций и вложенных классов.
        parent = old.parent if old.kind == "class" else old
        self.scope = _Scope(kind, parent)
        self.scopes.append(self.scope)
        return old

    def visit_Import(self, node):
        for alias, target in zip(node.names, _import_targets(node, self.package)):
            first = alias.name.split(".")[0]
            self.scope.bind(alias.asname or first, target if alias.asname else first, node.lineno, node.col_offset)
            self._dep(node, "import", target)

    def visit_ImportFrom(self, node):
        for alias, target in zip(node.names, _import_targets(node, self.package)):
            if alias.name == "*":
                self.scope.wildcard = True
            else:
                self.scope.bind(alias.asname or alias.name, target, node.lineno, node.col_offset)
            self._dep(node, "import", target)

    def _conditional(self, nodes):
        self.scope.conditional_level += 1
        try:
            for node in nodes:
                self.visit(node)
        finally:
            self.scope.conditional_level -= 1

    def visit_If(self, node):
        self.visit(node.test)
        self._conditional([*node.body, *node.orelse])

    visit_While = visit_If

    def visit_For(self, node):
        self.visit(node.iter)
        self._conditional([node.target, *node.body, *node.orelse])

    visit_AsyncFor = visit_For

    def _conditional_children(self, node):
        self._conditional(ast.iter_child_nodes(node))

    visit_Try = visit_TryStar = visit_With = visit_AsyncWith = visit_Match = _conditional_children

    def visit_Global(self, node):
        self.scope.globals.update(node.names)

    def visit_Nonlocal(self, node):
        self.scope.nonlocals.update(node.names)

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.scope.bind(node.id, line=node.lineno)

    def visit_ExceptHandler(self, node):
        if node.name:
            self.scope.bind(node.name, line=node.lineno)
        self.generic_visit(node)

    def visit_MatchAs(self, node):
        if node.name:
            self.scope.bind(node.name, line=node.lineno)
        self.generic_visit(node)

    visit_MatchStar = visit_MatchAs

    def visit_MatchMapping(self, node):
        if node.rest:
            self.scope.bind(node.rest, line=node.lineno)
        self.generic_visit(node)

    def visit_NamedExpr(self, node):
        scope = self.scope
        while scope.kind == "comprehension":
            scope = scope.parent
        scope.bind(node.target.id, line=node.lineno)
        self.visit(node.value)

    def _definition(self, node, kind, signature):
        self.scope.bind(node.name, f"{self.module}.{'.'.join([*self.stack, node.name])}", node.lineno, node.col_offset)
        self.stack.append(node.name)
        self.kinds.append(kind)
        decorators = tuple(ast.unparse(d) for d in node.decorator_list)
        self.symbols.append(Symbol(".".join(self.stack), kind, signature, decorators,
                                   min([node.lineno, *(d.lineno for d in node.decorator_list)]),
                                   node.end_lineno or node.lineno))
        # Значения по умолчанию, декораторы и базовые классы вычисляются во внешнем пространстве имён.
        for decorator in node.decorator_list:
            self.visit(decorator)
        if isinstance(node, ast.ClassDef):
            for item in [*node.bases, *node.keywords]:
                self.visit(item)
        else:
            self.visit(node.args)
            if node.returns is not None:
                self.visit(node.returns)
        old = self._enter("class" if kind == "class" else "function")
        if not isinstance(node, ast.ClassDef):
            self._bind_args(node.args)
        for param in getattr(node, "type_params", ()):
            self.scope.bind(param.name, line=node.lineno)
        for item in node.body:
            self.visit(item)
        self.scope = old
        self.stack.pop()
        self.kinds.pop()

    def _bind_args(self, args):
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None:
                self.scope.bind(arg.arg, line=arg.lineno)

    def visit_FunctionDef(self, node):
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        signature = f"{prefix} {node.name}({ast.unparse(node.args)})"
        if node.returns is not None:
            signature += f" -> {ast.unparse(node.returns)}"
        self._definition(node, "method" if self.kinds and self.kinds[-1] == "class" else "function", signature)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        bases = ", ".join(ast.unparse(base) for base in [*node.bases, *node.keywords])
        self._definition(node, "class", f"class {node.name}({bases})")

    def visit_Lambda(self, node):
        self.visit(node.args)
        old = self._enter("function")
        self._bind_args(node.args)
        self.visit(node.body)
        self.scope = old

    def _comprehension(self, node):
        # Первый итератор вычисляется вне неявной области видимости генераторного выражения.
        self.visit(node.generators[0].iter)
        old = self._enter("comprehension")
        for i, gen in enumerate(node.generators):
            if i:
                self.visit(gen.iter)
            self.visit(gen.target)
            for condition in gen.ifs:
                self.visit(condition)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self.scope = old

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _comprehension

    def visit_Call(self, node):
        if isinstance(node.func, (ast.Name, ast.Attribute)):
            name = ast.unparse(node.func)
            if all(part.isidentifier() for part in name.split(".")):
                self.calls.append((len(self.dependencies), self.scope, name, (node.lineno, node.col_offset)))
        self._dep(node, "call", "<dynamic>")
        self.generic_visit(node)

    def resolve_calls(self):
        # Записи через global/nonlocal затрагивают другие области видимости, поэтому не утверждаем однозначность цели.
        for scope in self.scopes:
            if scope.parent is None:
                continue
            for name in scope.globals & scope.bindings.keys():
                scope.module().bind(name)
            for name in scope.nonlocals & scope.bindings.keys():
                outer = scope.nonlocal_scope(name)
                if outer is not None:
                    outer.bind(name)
        for index, scope, name, position in self.calls:
            dep = self.dependencies[index]
            first, sep, rest = name.partition(".")
            target = scope.resolve(first, position)
            if target is not None:
                self.dependencies[index] = replace(dep, target=target + (sep + rest if sep else ""))


def parse_source(source, path):
    ranges = tuple((c["start_line"], c["end_line"], c["start_column"])
                   for c in split_source(source, path, log=lambda _: None))
    if Path(path).suffix.lower() != ".py":
        return IndexEntry(path, source.sha256, source.encoding, "text", ranges, (), ())
    try:
        tree = ast.parse(source.text, filename=path)
        visitor = _Python(path)
        visitor.visit(tree)
        visitor.resolve_calls()
    except (SyntaxError, ValueError, RecursionError):
        return IndexEntry(path, source.sha256, source.encoding, "syntax_error", ranges, (), ())
    return IndexEntry(path, source.sha256, source.encoding, "python", ranges,
                      tuple(visitor.symbols), tuple(visitor.dependencies))


def _resolved(dep: Dependency, inventory: dict[str, set[str]]) -> Dependency:
    # Не угадываем цель динамического вызова или совпадения нескольких модулей.
    exact = [path for path, names in inventory.items() if dep.target in names]
    return replace(dep, target_path=exact[0] if len(exact) == 1 else None,
                   uncertain=len(exact) != 1 or dep.kind == "call")


class CodeIndex:
    def __init__(self, database, *, base_dir=ROOT, api_key_env=None, _key_policy=None):
        path = Path(database).resolve()
        if not path.is_file():
            raise InputError("База не найдена. Сначала выполните миграции Alembic.")
        self._key_policy = _key_policy if _key_policy is not None else IndexKeyPolicy(base_dir, api_key_env)
        self._key_policy.names()
        self.engine = create_sqlite_engine(path)
        try:
            if not sa.inspect(self.engine).has_table("file_versions"):
                raise InputError("Для индекса нужна миграция Alembic 0003.")
        except BaseException:
            self.engine.dispose()
            raise
        self.factory = create_session_factory(self.engine)

    @property
    def api_key_env(self):
        return self._key_policy.names()

    @api_key_env.setter
    def api_key_env(self, names):
        self._key_policy.set_explicit(names)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.engine.dispose()

    @staticmethod
    def _root(db, pid, *, api_key_env=None):
        project = db.get(m.Project, parse_id(pid, "project_id"))
        if project is None:
            raise InputError("Проект не найден.")
        root = Path(project.root_path)
        if not root.is_absolute():
            raise InputError("Корень проекта должен быть абсолютным путём.")
        return FilePolicy(api_key_env).require(root, directory=True)

    @staticmethod
    def _current(db, pid):
        return db.execute(sa.select(m.ProjectFile, m.FileVersion)
                          .join(m.FileVersion, m.FileVersion.file_id == m.ProjectFile.id)
                          .where(m.ProjectFile.project_id == pid, m.FileVersion.is_current)
                          .order_by(m.ProjectFile.relative_path)).all()

    @staticmethod
    def _read(root, path, *, api_key_env=None):
        # Не переносим кеш .llmignore со стадии scan и между файлами.
        try:
            policy = FilePolicy(api_key_env)
            checked = policy.require(path)
            if not checked.is_relative_to(root):
                return None
            source = read_source(checked, policy=policy)
            # Правила и ссылки могли измениться, пока читались байты.
            latest = FilePolicy(api_key_env)
            resolved = latest.require(path)
            if resolved != source.path or not resolved.is_relative_to(root):
                return None
            latest.check_text(source.text, "исходный файл")
            return source
        except (FileBlocked, OSError, UnicodeError):
            return None

    @staticmethod
    def _entry(db, file, version):
        symbols = db.scalars(sa.select(m.CodeSymbol).where(m.CodeSymbol.version_id == version.id)
                             .order_by(m.CodeSymbol.start_line, m.CodeSymbol.name, m.CodeSymbol.kind)).all()
        deps = db.scalars(sa.select(m.Dependency).where(m.Dependency.version_id == version.id)
                          .order_by(m.Dependency.line, m.Dependency.kind, m.Dependency.source, m.Dependency.target)).all()
        return IndexEntry(file.relative_path, version.sha256, version.encoding, version.status,
                          tuple(tuple(r) for r in version.ranges),
                          tuple(Symbol(s.name, s.kind, s.signature, tuple(s.decorators), s.start_line, s.end_line) for s in symbols),
                          tuple(Dependency(d.kind, d.source, d.target, d.line, d.target_path, d.uncertain) for d in deps))

    @staticmethod
    def _allowed_entry(entry, api_key_env):
        # AST может изменить написание строки (например, раскрыть escape).
        # Проверяем сами метаданные до записи и до выдачи старой версии.
        policy = FilePolicy(api_key_env)
        try:
            policy.check_text(entry.path, "путь индекса")
            for symbol in entry.symbols:
                for value in (symbol.name, symbol.signature, *symbol.decorators):
                    policy.check_text(value, "метаданные символа")
            for dep in entry.dependencies:
                for value in (dep.source, dep.target, dep.target_path):
                    if value is not None:
                        policy.check_text(value, "метаданные связи")
        except FileBlocked:
            return False
        return True

    @staticmethod
    def _inventory(entries):
        return {r.path: {_module(r.path), *(f"{_module(r.path)}.{s.name}" for s in r.symbols)}
                for r in entries if r.status == "python"}

    def refresh(self, project_id: UUID | str, *, force=False) -> IndexUpdate:
        pid = parse_id(project_id, "project_id")
        names, stamp = self._key_policy.snapshot()
        policy = FilePolicy(names)
        parsed = unchanged = removed = syntax = 0
        with self.factory.begin() as db:
            root = self._root(db, pid, api_key_env=names)
            if not root.is_dir():
                raise InputError("Корень проекта недоступен.")
            existing = {f.relative_path: (f, v) for f, v in self._current(db, pid)}
            for path in scan_project(root, policy=policy, log=lambda _: None):
                source = self._read(root, path, api_key_env=names)
                if source is None:
                    continue
                rel = source.path.relative_to(root).as_posix()
                prior = existing.get(rel)
                same = bool(prior and prior[1].sha256 == source.sha256
                            and prior[1].parser_version == PARSER_VERSION)
                if same and not force:
                    if self._allowed_entry(self._entry(db, *prior), names):
                        existing.pop(rel)
                        unchanged += 1
                        syntax += prior[1].status == "syntax_error"
                    continue
                entry = parse_source(source, rel)
                if not self._allowed_entry(entry, names):
                    continue
                if prior:
                    existing.pop(rel)
                    file, version = prior
                    if not same:
                        version.is_current = False
                        db.flush()
                        version = None
                else:
                    file = m.ProjectFile(project_id=pid, relative_path=rel)
                    db.add(file)
                    db.flush()
                    version = None
                if version is None:
                    version = m.FileVersion(file_id=file.id, sha256=source.sha256,
                                            encoding=source.encoding, parser_version=PARSER_VERSION,
                                            is_current=True, status=entry.status, ranges=entry.ranges)
                    db.add(version)
                    db.flush()
                else:
                    version.status, version.ranges = entry.status, entry.ranges
                    db.execute(sa.delete(m.CodeSymbol).where(m.CodeSymbol.version_id == version.id))
                    db.execute(sa.delete(m.Dependency).where(m.Dependency.version_id == version.id))
                db.add_all([m.CodeSymbol(version_id=version.id, **s.__dict__) for s in entry.symbols])
                db.add_all([m.Dependency(version_id=version.id, **d.__dict__) for d in entry.dependencies])
                parsed += 1
                syntax += entry.status == "syntax_error"
            for file, _ in existing.values():
                db.delete(file)
                removed += 1
            db.flush()
            # Правило для раннего файла могло измениться во время разбора
            # позднего. До фиксации удаляем все ставшие закрытыми версии.
            def prune():
                gone = 0
                for file, version in self._current(db, pid):
                    if (self._read(root, root / file.relative_path, api_key_env=names) is None
                            or not self._allowed_entry(self._entry(db, file, version), names)):
                        db.delete(file)
                        gone += 1
                db.flush()
                return gone

            def resolve_dependencies():
                current = self._current(db, pid)
                inventory = self._inventory([self._entry(db, f, v) for f, v in current])
                for _, version in current:
                    for dep in db.scalars(sa.select(m.Dependency).where(m.Dependency.version_id == version.id)):
                        resolved = _resolved(Dependency(dep.kind, dep.source, dep.target, dep.line), inventory)
                        dep.target_path, dep.uncertain = resolved.target_path, resolved.uncertain

            removed += prune()
            resolve_dependencies()
            final_removed = prune()
            removed += final_removed
            if final_removed:
                resolve_dependencies()
            syntax = sum(v.status == "syntax_error" for _, v in self._current(db, pid))
            db.flush()
            self._key_policy.ensure_current(names, stamp)
        return IndexUpdate(parsed, unchanged, removed, syntax)

    def entries(self, project_id: UUID | str) -> tuple[IndexEntry, ...]:
        """Выдаёт только актуальные, разрешённые версии; без текста источника."""
        pid = parse_id(project_id, "project_id")
        names, stamp = self._key_policy.snapshot()
        entries = []
        with self.factory() as db:
            root = self._root(db, pid, api_key_env=names)
            for file, version in self._current(db, pid):
                path = root / file.relative_path
                source = self._read(root, path, api_key_env=names)
                if source is None or source.sha256 != version.sha256 or version.parser_version != PARSER_VERSION:
                    continue
                entry = self._entry(db, file, version)
                if self._allowed_entry(entry, names):
                    entries.append(entry)
            current = []
            for entry in entries:
                source = self._read(root, root / entry.path, api_key_env=names)
                if (source is not None and source.sha256 == entry.sha256
                        and self._allowed_entry(entry, names)):
                    current.append(entry)
            entries = current
        inventory = self._inventory(entries)
        result = tuple(replace(entry, dependencies=tuple(_resolved(d, inventory) for d in entry.dependencies))
                       for entry in entries)
        self._key_policy.ensure_current(names, stamp)
        return result
