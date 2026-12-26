"""Строгий договор сборки и статическая сверка сигнатур без импорта кода."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from hashlib import sha256
from inspect import Parameter, Signature
import keyword
import sys
import unicodedata
import warnings
from pathlib import PurePosixPath

from .code_index import _module
from .decomposition import PlanError, _MAX_TEXT, _identifier, _json, _row, _rows, _text
from .file_policy import FilePolicy

_MAX_ITEMS = 128
_MAX_SOURCE = 250_000


def _fail(code, message):
    raise PlanError(code, message) from None


def _name(value):
    value = _text(value, "имя символа сборки", limit=120, exact=True)
    if not value.isidentifier() or keyword.iskeyword(value):
        _fail("assembly_structure", "Требуется имя функции или класса Python.")
    return value


def _module_names(path):
    """Имена одного файла от корня проекта и от корня исходников src."""
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    physical = ".".join(parts)
    layout = _module(path)
    names = tuple(dict.fromkeys(name for name in (physical, layout) if name))
    if PurePosixPath(path).name == "__init__.py":
        # Явный импорт pkg.__init__ читает тот же файл, что и импорт pkg.
        explicit = tuple(f"{name}.__init__" for name in names)
        # От корня исходников src/__init__.py доступен и без префикса.
        return names + explicit + (("__init__",) if path == "src/__init__.py" else ())
    return names


def _path(value):
    value = _text(value, "путь результата сборки", limit=1024, exact=True)
    path = PurePosixPath(value)
    if (path.is_absolute() or path.as_posix() != value or ".." in path.parts
            or "\\" in value or ":" in value or path.suffix != ".py"
            or any(c in value for c in "\r\n\t")
            or any(not part.isidentifier() or keyword.iskeyword(part)
                    or unicodedata.normalize("NFKC", part) != part
                    for part in (*path.parts[:-1], path.stem))
            or not _module_names(value)):
        _fail("assembly_structure", "Требуется точный относительный путь к модулю Python.")
    return value


@dataclass(frozen=True, slots=True)
class RequirementEvidence:
    requirement: str
    path: str
    symbol: str


@dataclass(frozen=True, slots=True)
class ModuleInterface:
    consumer: str
    provider: str
    symbol: str


@dataclass(frozen=True, slots=True)
class _StepAssembly:
    id: str
    outputs: tuple[str, ...]
    coverage: tuple[RequirementEvidence, ...]


@dataclass(frozen=True, slots=True)
class _Assembly:
    steps: tuple[_StepAssembly, ...]
    interfaces: tuple[ModuleInterface, ...]

    def step(self, uid):
        return next(s for s in self.steps if s.id == uid)


@dataclass(frozen=True, slots=True)
class ProposedFile:
    """Снимок предложения модели, а не изменённый рабочий файл."""
    path: str
    sha256: str
    source: str = field(repr=False)


def _evidence(row):
    _row(row, {"requirement", "path", "symbol"})
    return RequirementEvidence(_identifier(row["requirement"]), _path(row["path"]), _name(row["symbol"]))


def _assembly(plan, value):
    _row(value, {"steps", "interfaces"})
    by_id = {s.id: s for s in plan.subtasks}
    owners, modules, seen, steps = {}, set(), set(), []
    for row in _rows(value["steps"], _MAX_ITEMS):
        _row(row, {"id", "outputs", "coverage"})
        uid = _identifier(row["id"])
        if uid not in by_id or uid in seen:
            _fail("assembly_structure", "Неизвестная или повторная подзадача сборки.")
        seen.add(uid)
        outputs = tuple(_path(p) for p in _rows(row["outputs"], _MAX_ITEMS))
        for path in outputs:
            # Строго один владелец, без неоднозначности модулей и регистра.
            names = {name.casefold() for name in _module_names(path)}
            if path.casefold() in owners or names & modules or len(owners) >= _MAX_ITEMS:
                _fail("assembly_structure", "Повтор или неоднозначность файлов сборки.")
            owners[path.casefold()] = (path, uid)
            modules.update(names)
        coverage = tuple(_evidence(e) for e in _rows(row["coverage"], _MAX_ITEMS))
        if (len(coverage) != len(by_id[uid].requirements)
                or {e.requirement for e in coverage} != set(by_id[uid].requirements)
                or any(e.path not in outputs for e in coverage)):
            _fail("assembly_coverage", "Нужен один независимый якорь результата для каждого требования шага.")
        steps.append(_StepAssembly(uid, outputs, coverage))
    if seen != set(by_id):
        _fail("assembly_structure", "Нужна запись сборки для каждой подзадачи.")
    interfaces = []
    for row in _rows(value["interfaces"], _MAX_ITEMS, empty=True):
        _row(row, {"consumer", "provider", "symbol"})
        edge = ModuleInterface(_path(row["consumer"]), _path(row["provider"]), _name(row["symbol"]))
        if (edge.consumer == edge.provider
                or any(owners.get(path.casefold(), (None,))[0] != path for path in (edge.consumer, edge.provider))
                or edge in interfaces):
            _fail("assembly_structure", "Неизвестный, повторный или внутренний интерфейс одного файла.")
        caller, called = (owners[p.casefold()][1] for p in (edge.consumer, edge.provider))
        if caller != called and called not in by_id[caller].depends_on:
            _fail("assembly_dependency", "Межмодульному интерфейсу между шагами нужна явная прямая зависимость.")
        interfaces.append(edge)
    return _Assembly(tuple(steps), tuple(interfaces))


def _check_module_paths(contract, indexed_paths):
    """Проверяем, что точечное имя имеет однозначные файловые компоненты."""
    indexed = [(p, {m.casefold() for m in _module_names(p)})
               for p in indexed_paths if p.endswith(".py")]
    for step in contract.steps:
        for path in step.outputs:
            names = {m.casefold() for m in _module_names(path)}
            parents = {".".join(parts[:i]) for name in names
                       for parts in (name.split("."),) for i in range(1, len(parts))}
            for other, aliases in indexed:
                if other == path:
                    continue
                other_path = PurePosixPath(other)
                ancestor = other_path.parent.as_posix().casefold() + "/"
                if (aliases & names or aliases & parents
                        and (other_path.name != "__init__.py" or not path.casefold().startswith(ancestor))):
                    _fail("assembly_interface_unsupported", "Имя модуля или его пакета неоднозначно в текущем индексе.")


def _check_data(contract, names):
    policy = FilePolicy(names)
    for step in contract.steps:
        for path in step.outputs:
            policy.check_text(path, "путь результата сборки")
        for entry in step.coverage:
            policy.check_text(entry.symbol, "якорь результата сборки")
    for edge in contract.interfaces:
        policy.check_text(edge.symbol, "интерфейс сборки")


def _parse_source(source):
    try:
        # Компиляция проверяет синтаксические ограничения (например, повтор
        # аргумента, return вне функции). Байт-код отбрасывается без исполнения.
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            compile(source, "<предложение>", "exec", dont_inherit=True)
            return ast.parse(source, filename="<предложение>")
    except (SyntaxError, SyntaxWarning, ValueError, OverflowError, RecursionError):
        _fail("assembly_syntax", "Предложение не является корректным исходным текстом Python.")


def _response(text, step, names):
    policy = FilePolicy(names)
    if type(text) is not str or len(text) > _MAX_TEXT:
        _fail("assembly_response", "Ожидается текстовый JSON результата допустимого размера.")
    try:
        policy.check_text(text, "ответ подзадачи")
        value = _json(text)
        _row(value, {"step_id", "files", "coverage"})
        if value["step_id"] != step.id or type(value["step_id"]) is not str:
            _fail("assembly_response", "Ответ не соответствует текущей подзадаче.")
        files = {}
        for row in _rows(value["files"], _MAX_ITEMS):
            _row(row, {"path", "source"})
            path = _path(row["path"])
            if path not in step.outputs or path in files:
                _fail("assembly_output", "Неожиданный или повторный файл результата.")
            source = _text(row["source"], "исходный текст результата", limit=_MAX_SOURCE, exact=True)
            policy.check_text(source, "предложение исходного текста")
            files[path] = ProposedFile(path, sha256(source.encode("utf-8")).hexdigest(), source)
        if set(files) != set(step.outputs):
            _fail("assembly_output", "Отсутствует обязательный файл результата.")
        coverage = tuple(_evidence(e) for e in _rows(value["coverage"], _MAX_ITEMS))
        if len(coverage) != len(step.coverage) or set(coverage) != set(step.coverage):
            _fail("assembly_coverage", "В ответе пропущен, повторён или подменён якорь требования.")
        ordered = tuple(files[path] for path in step.outputs)
        trees = {f.path: _parse_source(f.source) for f in ordered}
        for e in step.coverage:
            _definition(trees[e.path], e.symbol)
        return ordered, trees
    except PlanError:
        raise
    except (ValueError, UnicodeError, RecursionError):
        _fail("assembly_response", "Ответ не прошёл проверку формата и политики.")


@dataclass(eq=False)
class _LexicalScope:
    parent: "_LexicalScope | None"
    kind: str
    private_class: str | None = None
    bindings: dict = field(default_factory=dict)
    globals: set[str] = field(default_factory=set)
    nonlocals: set[str] = field(default_factory=set)

    def effective(self, name):
        # Компилятор преобразует приватные имена по ближайшему классу,
        # включая тело метода, вложенные функции и выражения-генераторы.
        if self.private_class and name.startswith("__") and not name.endswith("__") and "." not in name:
            owner = self.private_class.lstrip("_")
            if owner:
                return "_" + owner + name
        return name

    def bind(self, name, node):
        if name is not None:
            self.bindings.setdefault(self.effective(name), []).append(node)


class _ScopeMap(ast.NodeVisitor):
    """Связывания по лексическим областям, без исполнения и импорта кода."""
    def __init__(self, tree):
        self.module = self.scope = _LexicalScope(None, "module")
        self.scopes = [self.module]
        self.locations = {}
        self.loads = []
        self.deferred_annotations = sys.version_info >= (3, 14) or any(
            isinstance(stmt, ast.ImportFrom) and not stmt.level and stmt.module == "__future__"
            and any(alias.name == "annotations" for alias in stmt.names)
            for stmt in tree.body
        )
        self.type_parameters = set()
        try:
            self.visit(tree)
        except RecursionError:
            _fail("assembly_interface_unsupported", "Слишком сложная вложенность для сверки связываний.")

    def visit(self, node):
        self.locations[node] = self.scope
        return super().visit(node)

    def _enter(self, kind, callback, *, class_name=None):
        prior = self.scope
        self.scope = _LexicalScope(prior, kind, class_name if kind == "class" else prior.private_class)
        self.scopes.append(self.scope)
        try:
            callback()
        finally:
            self.scope = prior

    def _visit_many(self, nodes):
        for node in nodes:
            if node is not None:
                self.visit(node)

    def _function(self, node):
        # Имя, декораторы, defaults и аннотации находятся во внешней области.
        if not isinstance(node, ast.Lambda):
            self.scope.bind(node.name, node)
            self._visit_many(node.decorator_list)
            self._visit_many(getattr(node, "type_params", ()))
            if not self.deferred_annotations:
                self._visit_many((node.returns,))
        args = node.args
        arguments = (*args.posonlyargs, *args.args, *args.kwonlyargs,
                     *([args.vararg] if args.vararg else []), *([args.kwarg] if args.kwarg else []))
        self._visit_many((*args.defaults, *args.kw_defaults))
        if not self.deferred_annotations:
            self._visit_many(arg.annotation for arg in arguments)

        def body():
            for arg in arguments:
                self.scope.bind(arg.arg, arg)
            self._visit_many((node.body,) if isinstance(node, ast.Lambda) else node.body)

        self._enter("function", body)

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _function

    def visit_ClassDef(self, node):
        self.scope.bind(node.name, node)
        self._visit_many((*node.decorator_list, *node.bases, *node.keywords, *getattr(node, "type_params", ())))
        self._enter("class", lambda: self._visit_many(node.body), class_name=node.name)

    def _comprehension(self, node):
        self.visit(node.generators[0].iter)

        def body():
            for i, generator in enumerate(node.generators):
                if i:
                    self.visit(generator.iter)
                self.visit(generator.target)
                self._visit_many(generator.ifs)
            self._visit_many((node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,))

        self._enter("comprehension", body)

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _comprehension

    def visit_NamedExpr(self, node):
        self.visit(node.value)
        # Морж в comprehension связывает имя во внешней области.
        target = self.scope
        while target.kind == "comprehension":
            target = target.parent
        target.bind(node.target.id, node.target)

    def visit_Global(self, node):
        self.scope.globals.update(self.scope.effective(name) for name in node.names)

    def visit_Nonlocal(self, node):
        self.scope.nonlocals.update(self.scope.effective(name) for name in node.names)

    def visit_AnnAssign(self, node):
        # Локальная аннотация не вычисляется. Цель и правая часть
        # присваивания остаются значимыми и при отложенных аннотациях.
        self._visit_many((node.target, node.value))
        if self.deferred_annotations:
            return
        start = len(self.loads)
        self.visit(node.annotation)
        if self.scope.kind == "function":
            # Таблица символов учитывает := даже в невычисляемой аннотации.
            # Сохраняем связывания с учётом lambda и comprehension, но ни одно
            # чтение внутри аннотации не подтверждает вызов интерфейса.
            del self.loads[start:]

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self.loads.append(node)
        elif isinstance(node.ctx, (ast.Store, ast.Del)):
            self.scope.bind(node.id, node)

    def visit_alias(self, node):
        self.scope.bind(node.asname or node.name.split(".")[0], node)

    def generic_visit(self, node):
        if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            self.scope.bind(node.name, node)
        elif isinstance(node, ast.MatchMapping):
            self.scope.bind(node.rest, node)
        # При совпадении с параметром типа 3.12+ подтверждение запрещено.
        if type(node).__name__ in ("TypeVar", "ParamSpec", "TypeVarTuple"):
            self.type_parameters.add(self.scope.effective(node.name))
        super().generic_visit(node)

    def conflicts(self, name, permitted):
        if name in self.type_parameters or any(name in scope.globals for scope in self.scopes):
            return True
        return any(node is not permitted for node in self.module.bindings.get(name, ()))

    def resolution(self, node, name):
        scope = self.locations[node]
        direct = True
        while scope.kind != "module":
            if name in scope.globals:
                return "global"
            if name in scope.nonlocals:
                return "local"
            if scope.kind == "class":
                # В теле класса локальный поиск зависит от порядка исполнения;
                # методы же не наследуют обычные имена пространства класса.
                if (direct and name in scope.bindings) or (not direct and name == "__class__"):
                    return "ambiguous"
            elif name in scope.bindings:
                return "local"
            direct = False
            scope = scope.parent
        return "global"


def _bindings(tree, name, permitted):
    return _ScopeMap(tree).conflicts(name, permitted)


def _definition(tree, name, *, interface=False):
    definitions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
                   and n.name == name]
    if len(definitions) != 1 or _bindings(tree, name, definitions[0]):
        _fail("assembly_interface" if interface else "assembly_coverage",
              "Нет однозначного определения обязательного символа.")
    definition = definitions[0]
    if interface and (not isinstance(definition, ast.FunctionDef) or definition.decorator_list):
        _fail("assembly_interface_unsupported", "Сверка поддерживает обычную функцию без декораторов.")
    return definition


def _signature(node):
    """Создаём только описатель сигнатуры, не вычисляя аннотации и defaults."""
    arguments = node.args
    positional = (*arguments.posonlyargs, *arguments.args)
    optional_from = len(positional) - len(arguments.defaults)
    # Python допускает некоторые исходные Unicode-имена, которые после
    # NFKC в AST становятся ключевыми словами и не представимы в inspect.
    try:
        items = [Parameter(arg.arg, Parameter.POSITIONAL_ONLY if i < len(arguments.posonlyargs)
                           else Parameter.POSITIONAL_OR_KEYWORD,
                           default=None if i >= optional_from else Parameter.empty)
                 for i, arg in enumerate(positional)]
        if arguments.vararg is not None:
            items.append(Parameter(arguments.vararg.arg, Parameter.VAR_POSITIONAL))
        items.extend(Parameter(arg.arg, Parameter.KEYWORD_ONLY,
                               default=None if default is not None else Parameter.empty)
                     for arg, default in zip(arguments.kwonlyargs, arguments.kw_defaults))
        if arguments.kwarg is not None:
            items.append(Parameter(arguments.kwarg.arg, Parameter.VAR_KEYWORD))
        return Signature(items)
    except ValueError:
        _fail("assembly_interface_unsupported", "Сигнатуру функции нельзя представить для статической проверки.")


def _bind(signature, call):
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(k.arg is None for k in call.keywords):
        _fail("assembly_interface_unsupported", "Распаковку аргументов нельзя подтвердить статически.")
    keys = [k.arg for k in call.keywords]
    if len(keys) != len(set(keys)):
        _fail("assembly_interface", "Повторный именованный аргумент межмодульного вызова.")
    try:
        signature.bind(*([None] * len(call.args)), **dict.fromkeys(keys))
    except TypeError:
        _fail("assembly_interface", "Межмодульный вызов не соответствует сигнатуре функции.")


def _import_base(path, node, src_package):
    if not node.level:
        return node.module or ""
    # При наличии src/__init__.py относительные импорты разрешаются и
    # в самом пакете src; в обычном src-layout сохраняем границу пакета.
    parts = (_module_names(path)[0] if src_package else _module(path)).split(".")
    if PurePosixPath(path).name != "__init__.py":
        parts.pop()
    if not parts or node.level > len(parts):
        _fail("assembly_interface_unsupported", "Не удалось однозначно определить относительный импорт.")
    if node.level > 1:
        parts = parts[:-(node.level - 1)]
    return ".".join((*parts, *([node.module] if node.module else [])))


def _calls(path, tree, modules, src_package):
    """Прямые вызовы функций собранных модулей; неоднозначность не считается успехом."""
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    # Звёздочка может заменить любое глобальное имя, даже если исходный
    # модуль не входит в договор. Без импорта кода подтвердить это нельзя.
    if any(isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names)
           for node in ast.walk(tree)):
        _fail("assembly_interface_unsupported", "Импорт звёздочкой не позволяет подтвердить связывание.")
    scopes = _ScopeMap(tree)
    imports = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        base = _import_base(path, node, src_package) if isinstance(node, ast.ImportFrom) else ""
        for alias in node.names:
            target, symbol = None, None
            if isinstance(node, ast.Import):
                target = modules.get(alias.name)
                if target is not None and "." in alias.name and alias.asname is None:
                    _fail("assembly_interface_unsupported", "Для составного имени модуля нужен явный псевдоним.")
            else:
                package_module = modules.get(f"{base}.{alias.name}" if base else alias.name)
                target = modules.get(base)
                if target is not None and package_module is not None:
                    _fail("assembly_interface_unsupported", "Имя импортируемого символа неоднозначно.")
                if package_module is not None:
                    target = package_module
                elif target is not None:
                    symbol = alias.name
            if target is None:
                continue
            if parents[node] is not tree or symbol == "*":
                _fail("assembly_interface_unsupported", "Межмодульный импорт должен быть явным на уровне модуля.")
            name = alias.asname or alias.name.split(".")[0]
            if scopes.conflicts(name, alias):
                _fail("assembly_interface_unsupported", "Импортированное имя повторно связывается.")
            imports.append((name, target, symbol))
    calls = []
    imported_names = {name for name, _, _ in imports}
    for name, target, imported in imports:
        local_use, global_use = False, False
        for node in scopes.loads:
            actual = scopes.locations[node].effective(node.id)
            if actual != name:
                if (node.id == name and actual not in imported_names
                        and scopes.resolution(node, actual) != "local"):
                    _fail("assembly_interface_unsupported", "Приватное имя внутри класса не соответствует импорту.")
                continue
            resolution = scopes.resolution(node, name)
            if resolution == "ambiguous":
                _fail("assembly_interface_unsupported", "Связывание имени в области класса неоднозначно.")
            if resolution == "local":
                local_use = True
                continue
            global_use = True
            parent = parents.get(node)
            if imported is not None:
                function, symbol = node, imported
            elif isinstance(parent, ast.Attribute) and parent.value is node:
                function, symbol = parent, parent.attr
            else:
                _fail("assembly_interface_unsupported", "Динамическое использование импортированного модуля.")
            # Непосредственно написанный приватный атрибут модуля внутри
            # класса нельзя принимать за одноимённый символ договора.
            if imported is None and scopes.locations[node].effective(symbol) != symbol:
                _fail("assembly_interface_unsupported", "Приватный атрибут внутри класса преобразуется компилятором.")
            call = parents.get(function)
            if not isinstance(call, ast.Call) or call.func is not function:
                _fail("assembly_interface_unsupported", "Использование интерфейса не является прямым вызовом.")
            if target != path:
                calls.append((ModuleInterface(path, target, symbol), call))
            else:
                _fail("assembly_interface_unsupported", "Самоимпорт модуля не подтверждается.")
        if local_use and not global_use:
            _fail("assembly_interface_unsupported", "Локальное имя не подтверждает межмодульный вызов.")
    return calls


def _check_interfaces(contract, trees, *, final=False, src_package=False):
    # Полная независимая карта ожидаемых модулей. Даже необъявленный прямой
    # вызов другого предложенного модуля не разрешаем потерять при проверке.
    modules = {name: path for step in contract.steps for path in step.outputs for name in _module_names(path)}
    src_package = src_package or modules.get("src") == "src/__init__.py"
    declared = set(contract.interfaces)
    signatures = {edge: _signature(_definition(trees[edge.provider], edge.symbol, interface=True))
                  for edge in contract.interfaces if edge.provider in trees}
    witnessed = set()
    for path, tree in trees.items():
        for edge, call in _calls(path, tree, modules, src_package):
            if edge not in declared:
                _fail("assembly_interface", "Незаявленный межмодульный вызов в сборке.")
            if edge.provider not in trees:
                _fail("assembly_dependency", "Результат модуля-зависимости ещё не получен.")
            _bind(signatures[edge], call)
            witnessed.add(edge)
    # Обязательность интерфейса проверяется не по отчёту модели, а по
    # фактическому вызову в тексте уже полученного потребителя.
    needed = {edge for edge in declared if final or edge.consumer in trees}
    if witnessed != needed:
        _fail("assembly_interface", "Обязательный прямой вызов не найден в предложенном коде.")
    return len(witnessed)
