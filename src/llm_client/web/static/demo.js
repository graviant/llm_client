"use strict";

// Только примеры для проверки окна: без API, подсчёта бюджета и изменения состояния операций.
(() => {
  const {$, el, button, icon, message, codeBlock, exportMessages, modal, title, tab, section} = window.LlmUI;
  const project = $("project");
  const task = $("task");
  const fence = "`".repeat(3);
  const sample = [
    "def unique_tags(tags: list[str]) -> list[str]:",
    '    """Убирает повторы, сохраняя порядок."""',
    "    return list(dict.fromkeys(tags))",
    "",
    'tags = ["web", "api", "web", "db"]',
    'assert unique_tags(tags) == ["web", "api", "db"]'
  ].join("\n");
  const projects = [
    {
      name: "Atlas API",
      files: [
        {path: "src/tags.py", text: [
          '"""Обработка тегов в каталоге материалов."""',
          "", "",
          "def parse_tags(raw: str) -> list[str]:",
          '    return [tag.strip() for tag in raw.split(",") if tag.strip()]',
          "", "",
          "def unique_tags(tags: list[str]) -> list[str]:",
          "    return list(set(tags))",
          "", "",
          "def format_tags(tags: list[str]) -> str:",
          '    return ", ".join(tags)',
          "", "",
          "def display_tags(raw: str) -> str:",
          "    return format_tags(unique_tags(parse_tags(raw)))",
          "", "",
          '# Пример длинной строки для проверки горизонтальной прокрутки и переноса в окне просмотра исходника без изменения ширины соседних панелей.',
          'EXAMPLE = "python, api, database, python, tools, repository, catalog, testing, metrics, tools, api, web, data, storage, examples, web, database, documentation, python, search, tools, worker"'
        ].join("\n")},
        {path: "src/catalog.py", text: 'from .tags import display_tags\n\n\ndef catalog_label(item: dict) -> str:\n    return display_tags(item.get("tags", ""))'},
        {path: "src/cache.py", text: 'from functools import lru_cache\n\n\n@lru_cache(maxsize=64)\ndef normalise(key: str) -> str:\n    return key.strip().lower()'},
        {path: "tests/test_tags.py", text: 'from src.tags import parse_tags\n\n\ndef test_empty():\n    assert parse_tags(" , ") == []\n\n\ndef test_parse():\n    assert parse_tags("api, ui") == ["api", "ui"]'}
      ],
      examples: [
        ["Порядок тегов в списке", "Как убрать дубликаты тегов в unique_tags и сохранить исходный порядок? Покажи вариант без дополнительных зависимостей."],
        ["Кэширование запросов", "Где ограничить число записей в кэше?", 2],
        ["Фильтры каталога", "Как разделить отбор и форматирование материалов?", 1],
        ["Тесты парсера", "Какие граничные случаи проверить для пустой строки?", 3],
        ["Нормализация ключей", "Нужно ли учитывать регистр ключа?", 2],
        ["Структура пакета", "Предложи структуру модулей каталога."],
        ["Форматирование меток", "Как оставить единый разделитель между тегами?"],
        ["Проверка входных данных", "Что произойдёт, если поле tags отсутствует?", 1],
        ["Поиск по каталогу", "Какие тесты нужны при поиске по тегу?", 1],
        ["Разбор строки тегов", "Какие пробелы удаляет strip()?"]
      ]
    },
    {
      name: "Orbit CLI",
      files: [
        {path: "src/cli.py", text: 'from argparse import ArgumentParser\n\n\ndef parser():\n    result = ArgumentParser()\n    result.add_argument("--format", default="text")\n    return result'},
        {path: "tests/test_cli.py", text: 'from src.cli import parser\n\n\ndef test_format():\n    assert parser().parse_args([]).format == "text"'}
      ],
      examples: [
        ["Параметры команды", "Как добавить выбор формата отчёта?"],
        ["Тестирование CLI", "Проверь значение по умолчанию для формата.", 1]
      ]
    }
  ];

  // Поддерживаем только абзацы и фрагменты кода в демонстрационной разметке.
  function sampleAnswer(body) {
    body.append(el("p", "", "Замените множество на словарь. В Python 3.7 и новее словарь сохраняет порядок добавления ключей."));
    body.append(codeBlock(sample));
    const explanation = el("p");
    explanation.append(el("code", "", "dict.fromkeys"), " оставляет первое вхождение каждого тега. Время в среднем O(n), память O(k), где k — число уникальных тегов.");
    body.append(explanation, button("src/tags.py:8", () => openSource(0, 8), "file", "link"));
  }

  const answer = {
    role: "assistant", label: "Пример ответа", time: "Coder 14B · 14:32",
    render: sampleAnswer,
    content: "Замените множество на словарь. В Python 3.7 и новее словарь сохраняет порядок добавления ключей.\n\n" +
      fence + "python\n" + sample + "\n" + fence + "\n\n" +
      "`dict.fromkeys` оставляет первое вхождение каждого тега. Время в среднем O(n), память O(k), где k — число уникальных тегов.\n\nИсточник: src/tags.py:8",
    info: "Пример: 1,8 с · 186 токенов · стоимость неизвестна · stop"
  };

  function makeSession(name, text, file, first) {
    const items = text ? [{role: "user", label: "Пример запроса", time: first ? "14:32" : "", content: text}] : [];
    if (first) items.push(answer);
    return {name, items, task: "", pinned: new Set(file == null ? [] : [file]), excluded: new Set()};
  }
  projects.forEach((data, index) => {
    project.add(new Option(data.name, index));
    data.sessions = data.examples.map(([name, text, file = 0], i) => makeSession(name, text, file, !i && !index));
  });

  let current;
  let session;
  let creating = false;
  function list() {
    const host = $("sessions");
    const value = $("filter").value.toLowerCase().trim();
    host.replaceChildren();
    current.sessions.forEach((item, index) => {
      if (value && ![item.name, ...item.items.map(row => row.content)].some(text => text.toLowerCase().includes(value))) return;
      if (!value && [0, 3, 6].includes(index)) {
        host.append(el("small", "group", index === 0 ? "Сегодня" : index === 3 ? "Вчера" : "За неделю"));
      }
      const control = button(item.name, () => {
        select(item);
        $("sessions").querySelector("[aria-current]")?.focus({preventScroll: true});
      }, "chat", "session");
      if (session === item) control.setAttribute("aria-current", "true");
      host.append(control);
    });
    if (!host.children.length) host.append(el("p", "note", "Совпадений нет"));
  }
  $("filter").oninput = list;

  function select(item) {
    session = item;
    task.value = session.task;
    section("chat");
    title(item.name);
    list();
    $("messages").replaceChildren(...item.items.map(row => message(row)));
    if (!item.items.length) $("messages").append(el("p", "note", "Диалог пуст. Введите задачу и посмотрите черновик."));
    $("export").disabled = !item.items.length;
    $("history").scrollTop = 0;
    refreshFiles();
  }
  project.onchange = () => {
    current = projects[project.selectedIndex];
    $("project-status").textContent = current.name;
    $("filter").value = $("query").value = "";
    for (const id of ["draft-data", "source-code", "full-message"]) $(id).replaceChildren();
    for (const id of ["dialogs", "files", "search"]) $(id).scrollTop = 0;
    select(current.sessions[0]);
  };
  task.oninput = () => { session.task = task.value; };
  $("export").onclick = () => exportMessages(session.items, true);
  function editName(create) {
    creating = create;
    $("name-title").textContent = create ? "Новый диалог" : "Переименовать диалог";
    $("new-name").value = create ? "" : session.name;
    $("save-name").disabled = create;
    modal("name");
    $("new-name").select();
  }
  $("new-session").onclick = () => editName(true);
  $("rename").onclick = () => editName(false);
  $("new-name").oninput = event => { $("save-name").disabled = !event.target.value.trim(); };
  $("new-name").onkeydown = event => {
    if (event.key === "Enter" && !event.isComposing) $("save-name").click();
  };
  $("save-name").onclick = () => {
    const name = $("new-name").value.trim();
    if (!name) return;
    $("name").close();
    $("filter").value = "";
    if (creating) {
      current.sessions.unshift(makeSession(name));
      select(current.sessions[0]);
    } else {
      session.name = name;
      list();
      title(name);
    }
  };

  function jump() {
    const field = $("line");
    if (!field.reportValidity()) return;
    const code = $("source-code");
    const line = code.querySelectorAll(".line")[field.valueAsNumber - 1];
    if (!line) return;
    if (code.querySelector("pre").hidden) code.querySelector("button").click();
    code.querySelector(".mark")?.classList.remove("mark");
    line.classList.add("mark");
    line.scrollIntoView({block: "center"});
    code.querySelector("pre").focus({preventScroll: true});
  }
  $("jump").onclick = jump;
  $("line").onkeydown = event => { if (event.key === "Enter") jump(); };
  function openSource(index, line) {
    const {path, text} = current.files[index];
    $("source-title").textContent = path;
    $("source-code").replaceChildren(codeBlock(text));
    $("line").max = text.split("\n").length;
    $("line").value = line;
    modal("source");
    jump();
  }

  function choose(index, kind) {
    const remove = session[kind].has(index);
    session.excluded.delete(index);
    session.pinned.delete(index);
    if (!remove) session[kind].add(index);
    refreshFiles();
  }
  function fileRow(index, line = 1) {
    const row = el("div", "file-row");
    row.dataset.file = index;
    const path = current.files[index].path;
    row.append(button(path.split("/").pop(), () => openSource(index, line), "file", "path"));
    for (const [key, label, symbol] of [["pinned", "Закрепить", "pin"], ["excluded", "Исключить", "minus"]]) {
      const action = button(label + " " + path, () => {
        const panel = action.closest('[role="tabpanel"]');
        choose(index, key);
        panel.querySelector('[data-file="' + index + '"] .' + key)?.focus({preventScroll: true});
      }, symbol);
      action.classList.add(key);
      action.setAttribute("aria-pressed", session[key].has(index));
      row.append(action);
    }
    return row;
  }
  function search() {
    const host = $("matches");
    host.replaceChildren();
    const query = $("query").value.toLowerCase().trim();
    if (!query) {
      host.append(el("p", "note", "Введите текст, чтобы найти его в примерах проекта."));
      return;
    }
    current.files.forEach((file, i) => {
      const lines = file.text.split("\n").map((text, index) => [text, index + 1])
        .filter(([text]) => text.toLowerCase().includes(query));
      if (!lines.length && !file.path.toLowerCase().includes(query)) return;
      host.append(fileRow(i, lines[0]?.[1]));
      for (const [text, number] of lines) {
        host.append(button(number + ": " + text, () => openSource(i, number), "code", "path symbol"));
      }
    });
    if (!host.children.length) host.append(el("p", "note", "Совпадений нет"));
  }
  $("query").oninput = search;
  function refreshFiles() {
    const tree = $("tree");
    tree.replaceChildren();
    let group;
    current.files.forEach((file, i) => {
      const directory = file.path.split("/")[0];
      if (group !== directory) tree.append(el("small", "group", directory + "/"));
      group = directory;
      tree.append(fileRow(i));
      file.text.split("\n").forEach((text, j) => {
        const symbol = /^def (\w+)\(/.exec(text);
        if (symbol) tree.append(button(symbol[1] + " · " + (j + 1), () => openSource(i, j + 1), "code", "path symbol"));
      });
    });
    search();
    const host = $("pinned");
    host.replaceChildren();
    if ($("context").value === "none") host.append(el("small", "", "Без файлов · выбор сохранён"));
    else for (const index of session.pinned) {
      const path = current.files[index].path;
      const chip = button(path, () => choose(index, "pinned"), "file", "chip");
      chip.append(icon("close"));
      chip.title = "Открепить " + path;
      chip.setAttribute("aria-label", chip.title);
      host.append(chip);
    }
  }
  $("context").onchange = refreshFiles;
  $("attach").onclick = $("choose").onclick = () => tab("files");
  $("find").onclick = () => { tab("search"); $("query").focus(); };

  const modes = {local: "Упрощённый", cloud: "Полный"};
  $("confirmation").onchange = () => { modes[$("profile").value] = $("confirmation").value; };
  $("profile").onchange = () => {
    const cloud = $("profile").value === "cloud";
    $("address").classList.toggle("external", cloud);
    $("address").textContent = cloud ? "Внешний · atlas.example" : "Локальный · 127.0.0.1";
    $("destination").textContent = $("profile").selectedOptions[0].textContent;
    $("confirmation").value = modes[$("profile").value];
  };

  $("preview").onclick = () => {
    const data = $("draft-data");
    data.replaceChildren();
    const paths = files => [...files].map(index => current.files[index].path).join(", ") || "Нет";
    const fields = [
      ["Профиль", $("destination").textContent], ["Получатель", $("address").textContent],
      ["Режим", $("confirmation").value], ["Инструкция", $("instruction").value],
      ["История", $("memory").value], ["Контекст", $("context").selectedOptions[0].textContent],
      ["Закрепления", paths(session.pinned)], ["Исключения", paths(session.excluded)],
      ["Задача", task.value || "Не введена"], ["Пресет", $("preset").value],
      ["Температура", $("temperature").value], ["Резерв", $("reserve").value]
    ];
    for (const [label, value] of fields) data.append(el("dt", "", label), el("dd", "", value));
    modal("draft");
  };
  task.onkeydown = event => {
    if (event.ctrlKey && event.key === "Enter" && !event.isComposing) {
      event.preventDefault();
      $("preview").click();
    }
  };

  function statistics() {
    const rows = [
      ["Atlas API", "Порядок тегов в списке", "Сегодня", "Локальный", "Coder 14B", "Вход 326 · выход 186 · всего 512 токенов", "1,8 с · стоимость неизвестна · stop"],
      ["Atlas API", "Тесты парсера", "Вчера", "Внешний", "Atlas Pro", "Вход 520 · выход 128 · всего 648 токенов", "2,5 с · 0,004 USD · length"],
      ["Orbit CLI", "Тестирование CLI", "Сегодня", "Локальный", "Check 7B", "Вход, выход и общее число токенов неизвестны", "Время и стоимость неизвестны · NOT_SENT"]
    ];
    const filters = ["Проект", "Диалог", "Период", "Профиль", "Модель"].map((name, i) => {
      const label = el("label", "", name);
      const select = el("select");
      select.add(new Option("Все", ""));
      for (const value of new Set(rows.map(row => row[i]))) select.add(new Option(value));
      select.onchange = render;
      label.append(select);
      $("filters").append(label);
      return select;
    });
    function render() {
      const host = $("records");
      host.replaceChildren();
      for (const row of rows.filter(row => filters.every((select, i) => !select.value || select.value === row[i]))) {
        const record = el("div", "record");
        record.append(el("strong", "", row[1]), el("p", "muted", [row[0], ...row.slice(2, 5)].join(" · ")),
          el("p", "", row[5]), el("p", "", row[6]));
        host.append(record);
      }
      if (!host.children.length) host.append(el("p", "note", "Для выбранных фильтров нет примеров."));
    }
    render();
  }

  $("candidate").append(codeBlock(sample.split("\n\n")[0]));
  statistics();
  $("profile").onchange();
  project.onchange();
})();
