# LLM-CLIENT

Python-клиент для анализа проектов с помощью LLM: внешние модели по API (Perplexity Orchestrator и другие OpenAI-совместимые) и локальные модели (Ollama, llama.cpp, vLLM, LM Studio).

## Установка (один раз)

Из корня проекта, в активном `.venv`:

    pip install -e .

Зависимости ставятся из `pyproject.toml`: openai, python-dotenv, pyyaml, tiktoken, typer.

Ключ API — в файле `.env` в корне проекта:

    PERPLEXITY_API_KEY=...

Для локальных моделей ключ не нужен: в профиле `api_key_env: null`.

## Команды

### Проверка моделей (llmc)

| Команда | Что делает |
|---|---|
| `llmc profiles` | список профилей из `config\models.yaml`, `*` — профиль по умолчанию |
| `llmc ping` | короткий тестовый запрос к профилю по умолчанию |
| `llmc ping -m local-100b-int4` | тест другого профиля |
| `llmc ping --no-stream` | тест без потокового вывода |

Без установки пакета: `$env:PYTHONPATH="src"; python -m llm_client.cli ping`

### Запросы к модели (src\main.py)

| Ключ | Что делает |
|---|---|
| без ключей | задача из `task.md`, история и набор файлов из сессии |
| `--model имя` | выбрать профиль на один запуск |
| `--project папка` | заменить набор файлов: все текстовые файлы папки |
| `--files a.py b.yaml` | заменить набор файлов: указанные файлы |
| `--add c.py` | добавить файлы к текущему набору |
| `--no-files` | не отправлять файлы в этом запросе (набор сохраняется) |
| `--task файл.md` | взять задачу из другого файла |
| `--new-session` | очистить историю и набор файлов (старая сессия сохраняется копией) |
| `--dry-run` | показать файлы и бюджет, не обращаясь к API |

`--project` принимает только папку, `--files` и `--add` — только файлы. `--project` и `--files` можно указать вместе.

### Примеры

Новая задача с набором файлов:

    python src\main.py --new-session --project src --files config\models.yaml pyproject.toml --dry-run
    python src\main.py --new-session --project src --files config\models.yaml pyproject.toml

Следующий вопрос по тем же файлам (новый текст в `task.md`):

    python src\main.py

Уточнение без кода, например «объясни пункт 3 подробнее»:

    python src\main.py --no-files

Добавить файл к набору:

    python src\main.py --add src\project_loader.py

Анализ другой папки:

    python src\main.py --new-session --project J:\путь\к\проекту\src

Обычный порядок: сначала с `--dry-run`, проверить список `[file]` и строку `[budget]`, затем та же команда без `--dry-run`. Ответ печатается в консоли и сохраняется в `outputs\answer_<дата>.md`.

## Как работает контекст

### Сессия

Сессия хранится в `sessions\session.json`. В ней:

- набор файлов: пути и хеши последней отправленной версии;
- история: ваши задачи, ответы модели, список отправленных файлов, профиль, `usage`.

Тексты файлов в историю не пишутся. При каждом запросе файлы из набора читаются с диска заново, поэтому модель видит текущую версию кода. В выводе отмечается, какие файлы `новый` или `изменён` с прошлой отправки.

Сессия сохраняется только после успешного ответа. Если запрос упал или ответ пустой, сессия не меняется.

Сессии старого формата (до версии 2) не читаются: программа начинает новую, а старый файл сохраняет копией `session_<дата>.json`.

### Что уходит в запрос

1. Системное сообщение: `prompts\analyst.md` и, если файлы отправляются, раздел «МАТЕРИАЛЫ ПРОЕКТА» с актуальными версиями файлов.
2. История: прошлые задачи и ответы, без текстов файлов.
3. Новая задача из `task.md`.

| Запуск | Файлы | История | Задача |
|---|---|---|---|
| `--new-session --project src` | новый набор, с диска | пусто | `task.md` |
| без ключей | набор из сессии, с диска | да | `task.md` |
| `--no-files` | нет | да | `task.md` |

Модель не хранит память между запросами: если файлов нет в запросе, она их не видит и опирается только на текст прошлых ответов.

### Бюджет токенов

- Бюджет промпта = `usable_context − max_output` из профиля.
- Если системный промпт, файлы и задача вместе не помещаются в бюджет, запрос не отправляется. Уменьшите набор файлов.
- Файлы важнее истории: при нехватке места отбрасываются самые старые сообщения истории.
- Токены оцениваются приблизительно: токенизатор `cl100k_base` × `tokenizer_safety`. Точное число возвращает сервер, оно записано в `usage` в файле ответа.

Строка `[budget]` показывает раздельно: промпт и файлы, история, задача, итог.

История одна на все модели: после переключения модели новая модель видит ответы предыдущей. Для новой задачи используйте `--new-session`.

## Переключение моделей

- На один запуск: `--model имя` для `main.py` или `-m имя` для `llmc`.
- Насовсем: поменять `default:` в `config\models.yaml`.
- На локальную модель: `--model local-100b-int4`. Сначала нужно запустить локальный сервер и вписать имя модели в профиль.

### Профиль модели (config\models.yaml)

| Поле | Значение |
|---|---|
| `provider` | `openai_compat` — любой OpenAI-совместимый сервер |
| `model` | ID модели на сервере |
| `base_url` | адрес API |
| `api_key_env` | имя переменной с ключом или `null` |
| `context_window` | заявленное окно модели |
| `usable_context` | сколько реально отдавать модели (промпт + ответ) |
| `max_output` | лимит ответа; у моделей с рассуждением сюда входят и рассуждения |
| `tokenizer_safety` | запас для оценки токенов, не меньше 1 |
| `reasoning_field` | поле с рассуждениями в ответе API, например `reasoning_content` |
| `timeout` | секунды на запрос |
| `preset` | набор параметров из раздела `presets` |
| `sampling` | параметры сверх пресета: `temperature`, `top_p`, `top_k`, `min_p`... |
| `extra` | прочие параметры для сервера |
| `capabilities` | `stream`, `stream_usage`, `json_schema`, `reasoning` |

Опечатка в имени поля даёт понятную ошибку при загрузке профиля.

### Модели с рассуждением

Если ответ пустой с `finish_reason: length`, модель потратила весь `max_output` на рассуждения. Увеличьте `max_output` (например, до 32000) или добавьте в пресет `reasoning_effort: low`.

## Другие модели Perplexity

Адрес `https://api.perplexity.ai/orchestrator/v1` — это Orchestrator API. Он принимает любую модель из каталога по полному ID, например `perplexity/glm-5.3` или `openai/gpt-6-luna`.

- Каталог, окна контекста и цены: https://docs.perplexity.ai/docs/orchestrator/models
- Поддерживаемые параметры запроса: https://docs.perplexity.ai/api-reference/gateway-chat-completions-post

Список моделей, доступных вашему ключу:

    python -c "import os; from dotenv import load_dotenv; load_dotenv(); from openai import OpenAI; c=OpenAI(base_url='https://api.perplexity.ai/orchestrator/v1', api_key=os.environ['PERPLEXITY_API_KEY']); [print(m.id) for m in c.models.list()]"

Чтобы добавить модель, скопируйте блок профиля, дайте ему новое имя и поменяйте `model`:

    pplx-glm53:
      provider: openai_compat
      model: "perplexity/glm-5.3"
      base_url: "https://api.perplexity.ai/orchestrator/v1"
      api_key_env: PERPLEXITY_API_KEY
      context_window: 1000000
      usable_context: 200000
      max_output: 32000
      tokenizer_safety: 1.35
      reasoning_field: reasoning_content
      timeout: 600
      preset: analysis
      capabilities: {stream: true, stream_usage: true, reasoning: true}

Проверка: `llmc ping -m pplx-glm53`, затем `python src\main.py --model pplx-glm53 ...`.

Orchestrator учитывает `temperature`, `top_p`, `reasoning_effort`, `stream_options.include_usage`. Параметры `top_k`, `min_p`, `repeat_penalty` имеют смысл только для локальных моделей.

## Структура

    config\models.yaml           профили моделей
    prompts\analyst.md           системный промпт
    task.md                      текущая задача
    src\main.py                  запросы к модели
    src\context_manager.py       оценка токенов и обрезка истории
    src\project_loader.py        чтение файлов проекта
    src\llm_client\cli.py        команды llmc
    src\llm_client\settings\     загрузка профилей
    src\llm_client\providers\    обмен с моделью, повторы при сбоях
    src\llm_client\context\      сессия: история и набор файлов
    sessions\                    сессии (не в git)
    outputs\                     ответы (не в git)
