"use strict";

window.LlmProjects = (() => {
  const {$, button, modal, notice} = window.LlmUI;
  const {api, ctx, date, describe, encode, fields} = window.LlmWeb;
  const archiveKey = "llmc.archivedProjects.v1";
  const uuid = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;
  const path = id => "projects/" + encode(id);
  const refresh = (...args) => window.LlmRead.refreshProjects(...args);
  const list = $("project-list");
  const manager = $("project-manager");
  const creator = $("project-create");
  const projectName = $("project-input");
  const firstSession = $("project-first-session");
  const sessionTitle = $("project-session-title");
  const scan = $("project-index-files");
  const search = $("project-index-search");
  let ticket = null;

  function archivedIds() {
    try {
      const values = JSON.parse(localStorage.getItem(archiveKey));
      if (Array.isArray(values)) return new Set(values.filter(id => typeof id === "string" && uuid.test(id)));
    } catch { /* Настройки браузера не должны блокировать доступ к проектам. */ }
    return new Set();
  }
  let archived = archivedIds();
  const isArchived = id => archived.has(id);
  window.addEventListener("storage", event => {
    if (event.key === archiveKey || event.key === null) archived = archivedIds();
  });
  function archive(id, hide) {
    const next = archivedIds();
    if (hide) next.add(id);
    else next.delete(id);
    try {
      localStorage.setItem(archiveKey, JSON.stringify([...next]));
      archived = next;
    } catch {
      throw Object.assign(new Error(), {publicMessage: "Браузер запретил запись. Архив не изменён."});
    }
  }

  function status(host, text, warning = false) {
    host.classList.toggle("warning", warning);
    host.textContent = text;
  }
  // Не позволяем сменить проект или повторно отправить форму до ответа сервера.
  async function run(dialog, text, action) {
    const group = dialog.querySelector("fieldset");
    if (group.disabled) return;
    const output = dialog.querySelector("[role=status]");
    const close = dialog.querySelector(".close");
    const prevent = event => event.preventDefault();
    group.disabled = close.disabled = true;
    dialog.addEventListener("cancel", prevent);
    status(output, text);
    try { await action(output); }
    catch (error) { status(output, describe(error), true); }
    finally {
      group.disabled = close.disabled = false;
      dialog.removeEventListener("cancel", prevent);
    }
  }

  function validate() {
    search.disabled = !scan.checked;
    $("project-session-label").hidden = sessionTitle.disabled = !firstSession.checked;
    $("save-project").disabled = !ticket || !projectName.value.trim() ||
      (firstSession.checked && !sessionTitle.value.trim());
  }
  function add() {
    $("project-form").hidden = false;
    $("project-form").reset();
    ticket = null;
    $("project-folder").textContent = "Папка не выбрана";
    status($("create-status"), "");
    validate();
    modal(creator.id);
    $("pick-folder").focus();
  }
  creator.addEventListener("close", () => {
    ticket = null;
    $("project-form").reset();
    $("project-folder").textContent = "";
  });
  $("project-form").oninput = validate;
  $("pick-folder").onclick = async () => {
    await run(creator, "Выберите папку в системном окне…", async output => {
      const selection = await api("projects/pick-folder", "POST", {});
      if (!selection.ticket) {
        status(output, "Выбор отменён.");
        return;
      }
      ticket = selection.ticket;
      $("project-folder").textContent = selection.folder;
      projectName.value = selection.folder.slice(0, projectName.maxLength);
      status(output, "");
      validate();
    });
    if (ticket) projectName.select();
  };

  async function index(id, withSearch) {
    const result = await api(path(id) + "/index", "POST", {search: withSearch});
    if (ctx.pid === id) window.LlmRead.loadFiles();
    const count = "Файлов в индексе: " + result.file_count + ". ";
    if (!withSearch) return count + "Поисковый индекс не обновлялся.";
    return count + (result.search_ready ? "Поисковый индекс готов." :
      "Полнотекстовый поиск недоступен. Используйте поиск по именам и связям.");
  }
  $("project-form").onsubmit = event => {
    event.preventDefault();
    if ($("save-project").disabled) return;
    run(creator, "Добавляем проект…", async output => {
      const body = {ticket, name: projectName.value.trim()};
      ticket = null;
      validate();
      let item;
      try { item = await api("projects", "POST", body); }
      catch (error) {
        $("project-folder").textContent = "Снова выберите папку";
        throw error;
      }
      const messages = [];
      const failures = [];
      let sessionId = null;
      if (!item.created) messages.push("Папка уже зарегистрирована. Сохранены прежнее имя и диалоги.");
      if (isArchived(item.id)) {
        try { archive(item.id, false); }
        catch (error) { failures.push(describe(error)); }
      }
      if (firstSession.checked && !item.session_count) {
        status(output, "Создаём первый диалог…");
        try {
          const row = await api(path(item.id) + "/sessions", "POST", {title: sessionTitle.value.trim()});
          sessionId = row.id;
        } catch (error) { failures.push("Первый диалог: " + describe(error)); }
      }
      if (scan.checked) {
        status(output, "Индексируем файлы…");
        try { messages.push(await index(item.id, search.checked)); }
        catch (error) { failures.push("Индексация: " + describe(error)); }
      }
      try { await refresh(item.id, sessionId); }
      catch (error) { failures.push("Обновление списка: " + describe(error)); }
      if (failures.length) {
        $("project-form").hidden = true;
        status(output, ["Проект сохранён.", ...messages, ...failures].join(" "), true);
        return;
      }
      creator.close();
      notice(messages.join(" ") || "Проект открыт.");
    });
  };

  async function details() {
    const id = list.value;
    const host = $("project-info");
    const hidden = isArchived(id);
    $("project-rename").hidden = true;
    $("rename-project").disabled = $("archive-project").disabled = !id;
    $("archive-project").textContent = hidden ? "Восстановить" : "В архив";
    $("archive-project").dataset.action = hidden ? "restore" : "archive";
    $("open-project").disabled = !id || hidden;
    host.textContent = id ? "Загрузка сведений…" : "Нет доступных проектов.";
    if (!id) return;
    try {
      const item = await api(path(id));
      if (list.value !== id || !manager.open) return;
      host.replaceChildren();
      fields(host, {"Проект": item.name, "Папка": item.folder, "Создан": date(item.created_at),
        "Диалогов": item.session_count, "Файлов в индексе": item.file_count,
        "Последняя версия файла": date(item.indexed_at), "UUID": item.id});
    } catch (error) {
      if (list.value === id && manager.open) host.textContent = describe(error);
    }
  }
  async function populate(id) {
    const {items} = await api("projects");
    list.replaceChildren();
    for (const item of items) {
      const option = new Option((isArchived(item.id) ? "Архив · " : "") + item.name, item.id);
      option.dataset.name = item.name;
      list.add(option);
    }
    if (items.some(item => item.id === id)) list.value = id;
    await details();
    status($("manager-status"), "");
  }
  function manage() {
    list.replaceChildren();
    details();
    modal(manager.id);
    run(manager, "Загрузка проектов…", () => populate(ctx.pid));
  }
  list.onchange = () => {
    status($("manager-status"), "");
    details();
  };
  $("reload-projects").onclick = () => run(manager, "Обновляем список…", async () => {
    await refresh();
    await populate(list.value);
  });
  $("open-project").onclick = () => run(manager, "Открываем проект…", async () => {
    await refresh(list.value);
    manager.close();
  });
  $("archive-project").onclick = () => run(manager, "Обновляем архив…", async () => {
    const id = list.value;
    archive(id, $("archive-project").dataset.action === "archive");
    await refresh();
    await populate(id);
  });
  $("rename-project").onclick = () => {
    $("project-rename").hidden = false;
    $("project-rename-input").value = list.selectedOptions[0].dataset.name;
    $("project-rename-input").select();
  };
  $("cancel-project-name").onclick = () => { $("project-rename").hidden = true; };
  $("project-rename").onsubmit = event => {
    event.preventDefault();
    const name = $("project-rename-input").value.trim();
    if (!name) return status($("manager-status"), "Введите название проекта.", true);
    run(manager, "Сохраняем название…", async () => {
      const id = list.value;
      await api(path(id), "PATCH", {name});
      await refresh();
      await populate(id);
    });
  };

  const createButton = button("Добавить проект", add, "plus", "project-action");
  createButton.id = "add-project";
  const manageButton = button("Проекты", manage, "folder", "project-action");
  manageButton.id = "manage-projects";
  $("project-tools").append(createButton, manageButton);
  const reindex = $("index-files");
  reindex.disabled = true;
  document.addEventListener("llmc:project", () => { reindex.disabled = !ctx.pid; });
  reindex.onclick = () => {
    const id = ctx.pid;
    if (!id) return;
    $("index-project-name").textContent = $("project").selectedOptions[0].textContent;
    $("index-search").checked = true;
    $("start-index").disabled = false;
    status($("index-status"), "");
    $("start-index").onclick = () => run($("index-project"), "Индексируем файлы…", async output => {
      const result = await index(id, $("index-search").checked);
      $("start-index").disabled = true;
      status(output, result);
    });
    modal("index-project");
  };
  return {isArchived};
})();
