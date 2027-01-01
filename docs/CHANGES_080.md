# Перенос 0.8.0 из тестовой копии

Чеклист для ручного переноса в основной проект из исходников, без сборки и установки wheel. Проверено по дереву от 01.01.2027: **13 существующих файлов обновить, 21 новый добавить**. Номер пакета остаётся 0.4.0. Перенос кода не означает включения внешних моделей, миграции рабочей БД или приёмки версии.

| Роль | Каталог |
|---|---|
| Откуда копировать | `J:\Programmation\PythonProjectsAI\llm_client_test_080` |
| Куда копировать | `J:\Programmation\PythonProjectsAI\llm_client` |

Отмечайте пункты в отдельной копии чеклиста. Ниже все пути файлов указаны относительно корней. Команды рассчитаны на одно новое окно PowerShell 5.1. Они не выполняют перенос автоматически.

## До копирования

- [ ] Закройте запущенные процессы клиента, остановите отладку и сохраните открытые файлы в PyCharm. Не запускайте клиент посреди переноса.
- [ ] В новом окне PowerShell задайте пути и проверьте исходное состояние:

```powershell
$from = 'J:\Programmation\PythonProjectsAI\llm_client_test_080'
$to   = 'J:\Programmation\PythonProjectsAI\llm_client'
Set-Location -LiteralPath $to -ErrorAction Stop
if ($PWD.Path -ne $to -or !(Test-Path "$from\src\llm_client\embeddings.py")) {
    throw 'Проверьте направление переноса'
}
git --no-optional-locks status -sb
git rev-parse --short HEAD
```

- [ ] Сохраните вывод Git. При сверке HEAD был `6bdf21f`. Уже менялись AGENTS.md, docs/AUDIT_HISTORY.md, docs/DATABASE.md, docs/ROADMAP.md и src/llm_client/storage/database.py. Файл tests/test_foreign_sqlite_072.py был новым, ещё не отслеживался Git. Это прежние правки, не ошибки переноса.
- [ ] Создайте вне обоих проектов отдельную папку резервной копии. Сохраните в ней все 13 исходных файлов из следующего раздела с подкаталогами и перечисленные локальные правки, включая неотслеживаемый тест. Откройте копии models.yaml и database.py, убедитесь, что они читаются. Не полагайтесь только на Git: в HEAD нет всех этих изменений.
- [ ] Убедитесь, что 21 новый путь ещё свободен. Если файл уже существует, сначала сохраните его и сравните версии. Если после контрольной сверки были дополнительные изменения, объединяйте их вручную.
- [ ] Не заменяйте папку проекта целиком и не включайте зеркальную синхронизацию. Не трогайте .git, .venv, .env, рабочую SQLite, файлы WAL/SHM, данные и локальные настройки IDE. Не копируйте AGENTS.md, ROADMAP.md и старые тесты поверх оригинала.

## Обновить 13 существующих файлов

### Сначала вручную объединить два файла

- [ ] `config/models.yaml` : добавьте один верхнеуровневый раздел embedding_profiles с local-example и pplx-embed-v2-context-0.6b. Если раздел есть, объедините записи. Сохраните свои default, presets, profiles и адреса. Для Perplexity оставьте allow_external_embeddings: false, dimension: 1024 и api_key_env: PERPLEXITY_API_KEY. Сам ключ не вписывайте.
- [ ] `src/llm_client/storage/database.py` : сравните обе версии. Сохраните уже внесённую в 0.7.2 проверку чужой SQLite до включения WAL и добавьте поддержку схемы 0006. При отсутствии иных расхождений можно взять файл тестовой копии.

### Затем сравнить и заменить остальные 11 файлов

Используйте сравнение файлов в PyCharm или другом редакторе. Если в основном проекте появились более поздние правки, не затирайте их простой заменой.

- [ ] `pyproject.toml`
- [ ] `setup.py`
- [ ] `alembic.ini`
- [ ] `migrations/env.py`
- [ ] `src/llm_client/settings/profiles.py`
- [ ] `src/llm_client/application.py`
- [ ] `src/llm_client/catalog.py`
- [ ] `src/llm_client/cli.py`
- [ ] `src/llm_client/retrieval.py`
- [ ] `src/llm_client/run_cli.py`
- [ ] `src/llm_client/search_index.py`

Файлы pyproject.toml и setup.py нужны для согласованного описания зависимостей. Запускать setup.py или переустанавливать llm-client не требуется.

## Добавить 21 новый файл

### Код и миграция: 4

- [ ] `src/llm_client/embeddings.py`
- [ ] `src/llm_client/semantic.py`
- [ ] `src/llm_client/storage/vector_schema.py`
- [ ] `migrations/versions/semantic/0006_chunk_embeddings.py`

Сохраните вложенную папку semantic. Если положить 0006 непосредственно в versions, изменится обычная цепочка миграций. Копирование файла не обновляет базу.

### Тесты и измерители: 6

- [ ] `tests/test_embedding_providers_080.py`
- [ ] `tests/test_perplexity_embeddings_080.py`
- [ ] `tests/test_semantic_search_080.py`
- [ ] `benchmarks/rag_quality_080.py`
- [ ] `benchmarks/search_scale_080.py`
- [ ] `benchmarks/vector_scale_080.py`

### Документация и результаты: 11

- [ ] `docs/ACCEPTANCE_072.md`
- [ ] `docs/ACCEPTANCE_080.md`
- [ ] `docs/BENCHMARK_080.md`
- [ ] `docs/CHANGES_080.md`
- [ ] `docs/EXECUTION_STATUS_080.md`
- [ ] `docs/LIVE_MODEL_TESTS_080.md`
- [ ] `docs/PLAN_080.md`
- [ ] `docs/QUALITY_080.json`
- [ ] `docs/QUALITY_080.md`
- [ ] `docs/REFACTORING_080_PREP.md`
- [ ] `docs/SEMANTIC_080.md`

## Проверить перенос без установки пакета

### Сверка всех 34 путей

- [ ] Выполните в том же PowerShell. Команды читают список из тестовой копии чеклиста и сравнивают файлы по SHA-256. Ничего не перезаписывают.

```powershell
$items = @(Get-Content "$from\docs\CHANGES_080.md" -Encoding UTF8 |
    ForEach-Object {
        if ($_ -match '^- \[[ xX]\] `([^\x60]+\.[a-z0-9]+)`') { $Matches[1] }
    })
if ($items.Count -ne 34 -or @($items | Sort-Object -Unique).Count -ne 34) {
    throw 'Не удалось прочитать 34 уникальных пути'
}
$issues = @(foreach ($rel in $items) {
    $a = Join-Path $from $rel
    $b = Join-Path $to $rel
    if (!(Test-Path -LiteralPath $a -PathType Leaf)) { "Нет в источнике: $rel" }
    elseif (!(Test-Path -LiteralPath $b -PathType Leaf)) { "Не перенесён: $rel" }
    elseif ((Get-FileHash -LiteralPath $a).Hash -ne (Get-FileHash -LiteralPath $b).Hash) {
        "Сравнить вручную: $rel"
    }
})
if ($issues.Count) { $issues } else { 'Совпали все 34 файла' }
git --no-optional-locks status -sb --untracked-files=all
git diff --check
```

- [ ] Устраните все пропуски. Для отличающихся файлов подтвердите каждую ручную правку, в том числе сохранённые настройки YAML. Отличие контрольной суммы не означает, что нужно автоматически заменить файл. Git показывает и прежние изменения, поэтому не ожидайте ровно 34 строки в status.

### Проверка импорта и CLI без NumPy

- [ ] Работайте из основного каталога. Используйте модуль Python, а не команду llmc из PATH. Изменения переменных среды действуют только в текущем окне.

```powershell
Set-Location -LiteralPath $to -ErrorAction Stop
$py = Join-Path $to '.venv\Scripts\python.exe'
$env:PYTHONPATH = Join-Path $to 'src'
$env:PYTHON_DOTENV_DISABLED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $py -B -c "from pathlib import Path; import llm_client as c; from llm_client.embeddings import PerplexityEmbeddingProvider; p=Path(c.__file__).resolve(); print(p); assert p.parent == Path('src/llm_client').resolve()"
if ($LASTEXITCODE) { throw 'Проверьте импорт из основного src' }
& $py -B -m llm_client.cli search --help
if ($LASTEXITCODE) { throw 'Ошибка справки search' }
& $py -B -m llm_client.cli search-index --help
if ($LASTEXITCODE) { throw 'Ошибка справки search-index' }
& $py -B -m alembic heads
if ($LASTEXITCODE) { throw 'Ошибка обычной цепочки' }
& $py -B -m alembic -n semantic heads
if ($LASTEXITCODE) { throw 'Ошибка цепочки semantic' }
```

- [ ] Проверьте, что путь импорта ведёт именно в основной llm_client\src\llm_client, не в тестовую копию или site-packages. В справке поиска должны быть --search-mode и --embedding-profile. Обычный head должен быть 0005, semantic head должен быть 0006. Команда heads читает файлы миграций, не мигрирует БД.
- [ ] Не запускайте upgrade, downgrade, search-index без --help, ping или реальные запросы. Для обычного поиска оставьте схему 0005 и не указывайте профиль эмбеддингов.

### Целевой и полный pytest

На момент сверки в основной .venv были Python 3.12.10 и pytest, но **не было NumPy**. Для полного векторного набора нужен NumPy версии от 1.24 до 3, не включая 3. В автономном прогоне использовался 2.2.1. Не меняйте основную .venv ради переноса.

- [ ] Если у вас уже есть отдельное совместимое окружение со всеми зависимостями проекта, pytest и NumPy, укажите в $py полный путь к его python.exe. Оставьте PYTHONPATH направленным в основной src. Если такого окружения нет, остановитесь после проверки CLI и отметьте полную регрессию как невыполненную.
- [ ] Для автономного прогона используйте подготовленный локальный кэш tiktoken и запрет внешней сети. Выполните блок только при готовой среде:

```powershell
& $py -B -c "import llm_client,numpy,pytest; from pathlib import Path; print(llm_client.__file__,numpy.__version__); assert Path(llm_client.__file__).resolve().parent == Path('src/llm_client').resolve()"
if ($LASTEXITCODE) { throw 'Нужна готовая среда с NumPy и pytest' }
& $py -B -m pytest -q -p no:cacheprovider -W error -ra tests/test_foreign_sqlite_072.py tests/test_embedding_providers_080.py tests/test_perplexity_embeddings_080.py tests/test_semantic_search_080.py
if ($LASTEXITCODE) { throw 'Остановитесь: целевые проверки не прошли' }
& $py -B -m pytest -q -p no:cacheprovider -W error -ra
if ($LASTEXITCODE) { throw 'Остановитесь: регрессия не прошла' }
```

- [ ] Ориентир для неизменённого набора: 2 358 прошедших тестов, код выхода 0, без предупреждений. Это результат тестовой копии, а не подтверждение проверки основного проекта. Не ослабляйте старые тесты. При несовпадении числа проверок выясните причину.
- [ ] Повторно проверьте git status -sb --untracked-files=all. Закройте окно PowerShell, чтобы сбросить временные настройки. Не выполняйте commit и не отмечайте 0.8.0 в ROADMAP до отдельного решения.

## Если что-то пошло не так

1. Остановите клиент и тесты. Сохраните сообщение об ошибке и список отличий. Если проблема только в отсутствии NumPy, не считайте это повреждением кода.
2. Для возврата к 0.7.2 восстановите 13 прежних файлов из своей резервной копии. Файлы, которые действительно были добавлены при переносе, переместите в отдельную папку вне проекта. Если какой-то путь существовал раньше, восстановите прежний вариант.
3. Сравните git status с сохранённым до переноса. Не используйте git reset --hard или git clean: можно потерять старые изменения. Рабочая БД по этому чеклисту не меняется, поэтому откат схемы не нужен.
4. Если рабочая БД всё же была отдельно обновлена до 0006, не запускайте старый код на ней и не делайте downgrade вслепую: он удалит векторы. Сначала подготовьте проверенную совместимую копию через SQLite backup.

## Итог ручной проверки

- [ ] Все 34 пути на месте, отличия объяснены, прежние изменения сохранены.
- [ ] Импорт, справка CLI и обе цепочки миграций проверены.
- [ ] Полный pytest из основного src: __________ пройдено, дата __________.
- [ ] Внешние эмбеддинги выключены, рабочая БД и окружение не изменены.

Справочные документы после переноса: [протокол проверки](ACCEPTANCE_080.md), [настройка семантического поиска](SEMANTIC_080.md) и [результаты на синтетических данных](LIVE_MODEL_TESTS_080.md).
