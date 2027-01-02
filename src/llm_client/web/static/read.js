"use strict";

// Общая HTTP-граница и область текущей вкладки. В адресе только несекретные UUID.
window.LlmWeb = (() => {
  const {$, el, button, message, codeBlock, title, section, modal, notice, tab} = window.LlmUI;
  const project = $("project");
  const sessions = $("sessions");
  const messages = $("messages");
  const reads = new Map();
  const query = data => new URLSearchParams(Object.entries(data).filter(([, value]) => value != null));
  const date = value => value ? new Date(value).toLocaleString("ru-RU") : "Нет данных";
  const encode = encodeURIComponent;
  const event = (type, detail) => document.dispatchEvent(new CustomEvent("llmc:" + type, {detail}));
  const known = new URLSearchParams(location.hash.slice(1));
  const initial = Object.fromEntries(["project", "session", "draft", "id", "kind"].map(key => [key, known.get(key)]));
  const writable = document.documentElement.dataset.writable === "true";
  const ctx = {writable, pid: null, row: null, activation: 0, files: new Map(), rows: new Map(),
    profiles: [], selections: new Map(), ranges: new Map(), sourceLabels: new Map(),
    vectorSupported: document.documentElement.dataset.vector === "true"};
  const scope = () => ({project_id: ctx.pid, session_id: ctx.row?.id});
  const describe = error => error.publicMessage || "Нет ответа локального сервера. Проверьте соединение.";
  const labels = {
    pending: "В очереди", queued: "В очереди", ready: "Готово к запуску", running: "Выполняется",
    completed: "Завершено", failed: "Ошибка", cancelled: "Отменено", interrupted: "Прервано",
    unknown: "Исход неизвестен", limit: "Достигнут лимит", skipped: "Пропущено", not_sent: "Не отправлено",
    cancel_requested: "Запрошена остановка", waiting: "Ожидание", blocked: "Заблокировано",
    paused: "Приостановлено", preparation_cancelled: "Подготовка отменена",
    input_unavailable: "Входные данные недоступны.", unchanged_candidate: "Кандидат не изменился.",
    passed: "Пройдены", unavailable: "Недоступны", approved: "Одобрено", rejected: "Отклонено", needs_changes: "Нужны изменения",
    changes_requested: "Нужны исправления", unverified: "Не проверено", not_run: "Не запускались",
    no_confirmation_required: "Отдельное подтверждение не требуется.",
    confirmed: "План подтверждён.", confirmation_required: "Требуется явное подтверждение.",
    plan_changed: "План изменился. Проверьте обновлённый состав.",
    preview_changed: "Привязка просмотра изменилась. Проверьте новый план.",
    preview_expired: "Предыдущий просмотр истёк. Проверьте новый план.",
    scope_changed: "Новый получатель или состав запроса не подтверждены.",
    upper_cost_unknown: "Верхняя граница стоимости неизвестна.",
    threshold_exceeded: "Верхняя граница стоимости выше порога подтверждения.",
    budget_unknown: "Не удалось определить остаток бюджета.",
    cost_limit: "Верхняя граница стоимости неизвестна или превышает лимит.",
    context_changed: "Контекст изменился. Нужен новый план.", context_error: "Не удалось подготовить контекст.",
    outcome_unknown: "Результат передачи неизвестен.", before_send: "Прервано до передачи.",
    queue_timeout: "Истекло время ожидания в очереди.", execution_timeout: "Истёк срок выполнения.",
    blocked_response: "Ответ заблокирован.", empty_response: "Ответ пуст.", completion_error: "Ошибка генерации.",
    provider_error: "Ошибка поставщика.", request_failed: "Не удалось выполнить запрос.",
    stop: "Обычное завершение", length: "Достигнут лимит ответа", tool_calls: "Вызов инструментов",
    content_filter: "Отказ по политике содержимого", function_call: "Вызов функции",
    correction_limit: "Достигнут предел исправлений.", invalid_verdict: "Не удалось проверить вердикт.",
    interrupted_between_attempts: "Работа прервана между попытками.", review_failed: "Ошибка ревью."
  };
  function label(code) {
    const key = String(code || "").toLowerCase();
    if (key.startsWith("http_429")) return "Поставщик ограничил частоту запросов.";
    return Object.hasOwn(labels, key) ? labels[key] : "Нет расшифровки";
  }
  function address(ref = {}) {
    const fragment = query({project: ctx.pid, session: ctx.row?.id, ...ref});
    history.replaceState(null, "", "#" + fragment);
  }

  async function api(path, method = "GET", body, signal, download = false) {
    if (!writable && method !== "GET" && !(method === "POST" && path === "search")) {
      throw Object.assign(new Error(), {publicMessage: $("migration-note").textContent});
    }
    const headers = {};
    if (method !== "GET") {
      headers["Content-Type"] = "application/json";
      headers["X-CSRF-Token"] = document.querySelector('meta[name="csrf-token"]').content;
    }
    let response;
    try {
      response = await fetch("/api/v1/" + path, {
        method, signal, headers, mode: "same-origin", redirect: "error", cache: "no-store",
        body: body == null ? undefined : JSON.stringify(body)
      });
    } catch (error) {
      if (!signal?.aborted) $("connection").textContent = "Нет связи с локальным сервером";
      throw error;
    }
    $("connection").textContent = "Локальный сервер · ответ получен";
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw Object.assign(new Error(), {status: response.status, code: data.code,
        publicMessage: data.message || "Не удалось выполнить действие."});
    }
    if (response.status === 204) return null;
    return download ? response.blob() : response.json();
  }

  function cancel(key) {
    reads.get(key)?.abort();
    reads.delete(key);
  }
  async function load(key, path, host, render) {
    cancel(key);
    const controller = new AbortController();
    reads.set(key, controller);
    const loading = el("p", "note", "Загрузка…");
    host.append(loading);
    try {
      const data = await api(path, "GET", undefined, controller.signal);
      if (reads.get(key) === controller) render(data);
    } catch (error) {
      if (reads.get(key) !== controller) return;
      const retry = button(describe(error) + " Повторить", () => {
        retry.remove();
        load(key, path, host, render);
      }, null, "wide");
      host.append(retry);
    } finally {
      loading.remove();
      if (reads.get(key) === controller) reads.delete(key);
    }
  }

  function more(host, cursor, next) {
    if (!Number.isInteger(cursor)) return;
    const control = button("Загрузить ещё", () => {
      control.remove();
      next(cursor);
    }, null, "wide");
    host.append(control);
  }
  function fill(select, values, empty) {
    select.replaceChildren();
    if (empty) select.add(new Option(empty, ""));
    for (const value of values) select.add(new Option(value.label || value.name || value, value.name || value));
  }
  function fields(host, data) {
    const dl = el("dl", "data");
    for (const [key, value] of Object.entries(data)) {
      const cell = el("dd");
      if (value && typeof value === "object") fields(cell, value);
      else cell.textContent = value == null ? "Неизвестно" : value === true ? "Да" : value === false ? "Нет" : String(value);
      dl.append(el("dt", "", key), cell);
    }
    host.append(dl);
  }
  function ask(text, label) {
    return new Promise(resolve => {
      const dialog = $("decision");
      $("warning").textContent = text;
      $("accept").textContent = label;
      let accepted = false;
      $("accept").onclick = () => { accepted = true; dialog.close(); };
      dialog.addEventListener("close", () => resolve(accepted), {once: true});
      modal("decision");
    });
  }
  function showDetails(heading, data) {
    $("detail-title").textContent = heading;
    $("detail-body").replaceChildren();
    fields($("detail-body"), data);
    modal("detail");
  }

  function messageTools(row, host) {
    const active = ctx.activation;
    const url = "requests/" + encode(row.request_id);
    const suffix = "?" + query(scope());
    host.append(button("Параметры и расход", async () => {
      try {
        const [snapshot, extra] = await Promise.all([api(url + suffix), api(url + "/sources" + suffix).catch(() => null)]);
        if (ctx.activation !== active) return;
        const data = snapshot.state || snapshot;
        const stats = data.stats || {};
        showDetails("Параметры и расход", {"Профиль": extra?.profile, "Модель": extra?.model,
          "Время, мс": stats.elapsed_ms, "Вход": stats.prompt_tokens, "Выход": stats.completion_tokens,
          "Всего токенов": stats.total_tokens,
          "Фактическая стоимость": stats.cost_usd_nano == null ? null : window.LlmControls.decimal(stats.cost_usd_nano) + " USD",
          "Завершение": label(data.finish_reason || data.error_code || data.status), "UUID": row.request_id});
        if (extra?.sources?.length) {
          $("detail-body").append(el("h3", "", "Доступные источники"));
          for (const item of extra.sources) $("detail-body").append(button(item.path + ":" + item.start_line,
            () => source(item, item.start_line || 1, item.end_line || item.start_line || 1), "file", "path"));
        }
      } catch (error) { if (ctx.activation === active) notice(describe(error)); }
    }, "stats"), button("Экспорт ответа в Markdown", async () => {
      try {
        const blob = await api(url + "/export" + suffix, "GET", null, null, true);
        if (ctx.activation !== active) return;
        const link = el("a");
        link.href = URL.createObjectURL(blob);
        link.download = "answer-" + row.request_id + ".md";
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      } catch { notice("Не удалось скачать Markdown. Сохранённый ответ не изменён."); }
    }, "download"));
  }

  function reloadMessages(toEnd = false) {
    messages.replaceChildren();
    $("message-results").replaceChildren();
    if (!ctx.row) return;
    const seen = new Set();
    function page(after) {
      const path = "sessions/" + encode(ctx.row.id) + "/messages?" + query({project_id: ctx.pid, after, limit: 50});
      load("messages", path, messages, data => {
        for (const row of data.items) {
          if (seen.has(row.id)) continue;
          seen.add(row.id);
          const assistant = row.role === "assistant";
          const article = message({
            role: row.role, label: assistant ? "Модель" : "Вы", time: date(row.created_at), content: row.content,
            render: assistant ? host => window.LlmMarkdown(host, row.content) : null,
            tools: assistant && row.request_id ? host => messageTools(row, host) : null
          });
          article.dataset.id = row.id;
          messages.append(article);
        }
        $("count").textContent = seen.size;
        if (!seen.size) messages.append(el("p", "note", "В диалоге пока нет сообщений."));
        if (toEnd && data.next_after != null) page(data.next_after);
        else more(messages, data.next_after, page);
        filter();
        if (toEnd) $("history").scrollTop = $("history").scrollHeight;
      });
    }
    page(0);
  }
  function filter() {
    const value = $("filter").value.trim().toLowerCase();
    for (const item of sessions.querySelectorAll(".session")) item.hidden = !item.title.toLowerCase().includes(value);
    const results = $("message-results");
    results.replaceChildren();
    if (!value) return;
    results.append(el("small", "", "В загруженных сообщениях"));
    for (const item of messages.querySelectorAll("article")) {
      const text = item.querySelector(".prose").textContent;
      const index = text.toLowerCase().indexOf(value);
      if (index < 0) continue;
      results.append(button(text.slice(Math.max(0, index - 12), index + 70), () => {
        section("chat");
        item.tabIndex = -1;
        item.focus();
        item.scrollIntoView({block: "center"});
      }, "chat", "path"));
    }
    if (!results.querySelector("button")) results.append(el("small", "group", "Нет совпадений"));
  }
  $("filter").oninput = filter;

  function leave() {
    if (ctx.row) event("leave");
    ctx.activation++;
    for (const key of ["messages", "source"]) cancel(key);
    ctx.row = null;
    ctx.selections.clear();
    ctx.ranges.clear();
    ctx.sourceLabels.clear();
    for (const id of ["messages", "full-message", "message-results", "matches", "source-code", "draft-data", "detail-body"]) $(id).replaceChildren();
    $("history").scrollTop = 0;
    $("query").value = "";
    $("budget-note").textContent = "Оценки появятся после предпросмотра.";
    $("rename").disabled = true;
    $("session-name").textContent = $("session-date").textContent = "Не выбран";
    $("count").textContent = "0";
    title("Чат");
    displaySelection();
  }
  function selectSession(item, control, ref = null) {
    if (item === ctx.row) { section("chat"); return; }
    leave();
    ctx.row = item;
    section("chat");
    sessions.querySelector("[aria-current]")?.removeAttribute("aria-current");
    control.setAttribute("aria-current", "true");
    title(control.title);
    $("rename").disabled = !writable;
    $("session-name").textContent = control.title;
    $("session-date").textContent = date(item.updated_at);
    reloadMessages();
    displaySelection();
    event("session", ref);
  }

  function addSession(item, first = false) {
    if (ctx.rows.has(item.id)) return;
    ctx.rows.set(item.id, item);
    const control = button(item.title || "Без названия", () => selectSession(item, control), "chat", "session");
    control.dataset.id = item.id;
    if (first) sessions.prepend(control);
    else sessions.append(control);
    $("stats-session").add(new Option(item.title, item.id));
    return control;
  }

  function selectProject(ref = null) {
    leave();
    for (const key of reads.keys()) cancel(key);
    ctx.pid = project.value || null;
    ctx.rows.clear();
    ctx.files.clear();
    sessions.replaceChildren();
    resetTree();
    $("filter").value = "";
    $("dialogs").scrollTop = 0;
    $("project-status").textContent = $("project-name").textContent = project.selectedOptions[0]?.textContent || "Проект не выбран";
    fill($("stats-session"), [], "Все");
    $("new-session").disabled = !writable || !ctx.pid;
    $("reload-files").disabled = $("file-filter").disabled = !ctx.pid;
    event("project");
    if (!ref) address();
    if (!ctx.pid) {
      messages.append(el("p", "note", !project.disabled ? "Указанный проект недоступен. Выберите другой." :
        writable ? "Добавьте проект или восстановите его из архива в разделе «Проекты»." : "Нет доступных проектов."));
      return;
    }
    if (!$("files").hidden) loadFiles();
    function page(after) {
      load("sessions", "projects/" + encode(ctx.pid) + "/sessions?after=" + after + "&limit=50", sessions, data => {
        for (const item of data.items) {
          const control = addSession(item);
          if (!ctx.row && control && (!ref?.session || ref.session === item.id)) selectSession(item, control, ref);
        }
        if (ref?.session && !ctx.row && data.next_after != null) {
          page(data.next_after);
          return;
        }
        if (!ctx.row) messages.append(el("p", "note", ref?.session ? "Диалог недоступен." :
          writable ? "Создайте первый диалог проекта." : "В этом проекте пока нет диалогов."));
        more(sessions, data.next_after, page);
        filter();
      });
    }
    page(0);
  }
  project.onchange = () => selectProject();

  function editName(create) {
    const active = ctx.row;
    const pid = ctx.pid;
    const input = $("new-name");
    const save = $("save-name");
    $("name-title").textContent = create ? "Новый диалог" : "Переименовать диалог";
    input.value = create ? "" : active.title;
    save.disabled = create;
    input.oninput = () => { save.disabled = !input.value.trim(); };
    input.onkeydown = e => { if (e.key === "Enter" && !e.isComposing) save.click(); };
    save.onclick = async () => {
      const name = input.value.trim();
      if (!name || save.disabled) return;
      input.disabled = save.disabled = true;
      try {
        const item = create ? await api("projects/" + encode(pid) + "/sessions", "POST", {title: name})
          : await api("sessions/" + encode(active.id), "PATCH", {title: name, project_id: pid,
            expected_revision: active.revision, expected_title: active.title});
        if (pid !== ctx.pid || ctx.row !== active) return;
        $("name").close();
        $("filter").value = "";
        if (create) selectSession(item, addSession(item, true));
        else {
          Object.assign(active, item);
          const control = sessions.querySelector("[aria-current]");
          control.title = $("session-name").textContent = control.querySelector("span").textContent = item.title;
          control.setAttribute("aria-label", item.title);
          for (const option of $("stats-session").options) if (option.value === item.id) option.text = item.title;
          title(item.title);
        }
        filter();
      } catch (error) { notice(describe(error)); }
      finally { input.disabled = save.disabled = false; }
    };
    modal("name");
    input.focus();
    input.select();
  }
  $("new-session").onclick = () => editName(true);
  $("rename").onclick = () => editName(false);

  const fileUI = window.LlmFilePanel({ctx, api, cancel, load, more, query, encode, event, describe, ask});
  const {displaySelection, source, loadFiles, resetTree} = fileUI;
  $("attach").onclick = $("choose").onclick = () => $("tab-files").click();
  $("find").onclick = () => { tab("search"); $("query").focus(); };

  project.disabled = $("new-session").disabled = $("rename").disabled = true;
  if (!writable) {
    for (const id of ["use-task", "search-mode", "search-prepare", "embedding", "use-search", "attach",
      "choose", "save-preferences", "save-name", "accept"]) $(id).disabled = true;
    $("task").placeholder = "Режим чтения";
  }
  function populateProjects(items, preferredId, sessionId, first = false) {
    const visible = items.filter(item => !window.LlmProjects?.isArchived(item.id));
    const wanted = preferredId || ctx.pid;
    project.replaceChildren(...visible.map(item => new Option(item.name, item.id)));
    project.disabled = visible.length === 0;
    if (wanted && (first || visible.some(item => item.id === wanted))) project.value = wanted;
    if (ctx.pid && project.value === ctx.pid && (!sessionId || sessionId === ctx.row?.id)) {
      $("project-status").textContent = $("project-name").textContent = project.selectedOptions[0].textContent;
      return;
    }
    selectProject(first ? initial : sessionId ? {session: sessionId} : null);
  }
  async function refreshProjects(preferredId = null, sessionId = null) {
    cancel("projects");
    const {items} = await api("projects");
    populateProjects(items, preferredId, sessionId);
  }
  document.addEventListener("DOMContentLoaded", () => load("projects", "projects", sessions,
    data => populateProjects(data.items, initial.project, initial.session, true)));
  return {ctx, api, scope, address, query, date, encode, event, describe, ask, fields, showDetails,
    reloadMessages, fill, refreshProjects, ...fileUI, label};
})();
window.LlmRead = window.LlmWeb;
