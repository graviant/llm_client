"use strict";

// У каждого диалога и вида запуска свой редактор. Разрешение на отправку,
// ревизии, истечение просмотра и итог операции проверяет исключительно сервер.
window.LlmActions = (() => {
  const {$, el, button, modal, notice, section} = window.LlmUI;
  const {api, scope, ctx, query, address, encode, describe, ask, fields, date, reloadMessages, label} = window.LlmWeb;
  const {requestPayload, restore, nano, decimal, problem} = window.LlmControls;
  const {watch, routes, path} = window.LlmMonitor;
  const kinds = ["request", "workflow", "review"];
  const pages = {request: "chat", workflow: "chain", review: "review"};
  const id = (kind, name) => kind === "request" ? name : pages[kind] + "-" + name;
  const host = kind => $(kind === "request" ? "operation" : id(kind, "status"));
  const value = kind => $(id(kind, "task"));
  const separate = new Map();
  const editorKey = () => JSON.stringify([ctx.pid, ctx.row.id]);
  const create = kind => ({kind, row: ctx.row, scope: scope(), dirty: true});
  let current = {};
  let active = "request";
  let editing = null;
  const taskPlaceholder = $("task").placeholder;
  const navigation = document.querySelectorAll("#project,#project-tools,#dialogs");
  // И клавиатурное, и программное переключение должны дождаться UUID и ревизии.
  function guardNavigation(event) {
    const node = event.currentTarget;
    if (!node.inert) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    if (node === $("project")) node.value = ctx.pid;
  }
  for (const node of navigation) {
    for (const type of ["click", "input", "change"]) node.addEventListener(type, guardNavigation, true);
  }
  function here(state) { return current[state.kind] === state && ctx.row === state.row; }
  function locked(state) { return !state || !!(state.busy || state.loading || state.uncertain || state.running); }
  function saveRef(state) {
    if (!here(state) || active !== state.kind) return;
    address({kind: state.kind, draft: state.draft?.draft_id, id: state.accepted || state.transmitting ? state.intent : null});
  }
  function render() {
    for (const kind of kinds) {
      const state = current[kind];
      const lock = !ctx.writable || locked(state);
      const unavailable = lock || !ctx.configured || state?.blocked;
      const composing = kind === "request" && state?.accepted && state.running;
      value(kind).disabled = !ctx.writable || (lock && !composing);
      $(id(kind, "preview")).disabled = !!unavailable;
      const canStop = ctx.writable && state && (state.running || state.uncertain || state.savingForSend ||
        (state.preparing && state.intent && state.draft));
      const stopping = state?.cancelBusy || state?.stopAfterSave || state?.cancelRequested;
      $(id(kind, "stop")).disabled = !canStop || !!stopping;
      $(kind === "request" ? "discard-draft" : id(kind, "discard")).disabled = !!lock;
      if (kind === "request") {
        $("task").placeholder = composing ? "Введите следующий вопрос. Отправить его можно после завершения запроса…" : taskPlaceholder;
        $("stop").hidden = !canStop;
        $("stop-label").textContent = stopping ? "Остановка…" : "Стоп";
        $("send").disabled = !!unavailable;
        $("save-draft").disabled = !!unavailable || (!!state?.accepted && !$("task").value.trim());
      }
    }
    const busy = kinds.some(kind => current[kind] && locked(current[kind]));
    const saving = kinds.some(kind => current[kind]?.savingDraft);
    for (const node of navigation) node.inert = saving;
    ctx.selectionLocked = busy;
    const editors = "#right input,#right select,#search input,#search select,#chain input,#chain select," +
      "#review input,#review select,#review textarea:not(#review-task),[data-source],#pinned button," +
      "#select-visible,#clear-files,.group-check,#add-range";
    for (const input of document.querySelectorAll(editors)) input.inert = busy;
    const state = kinds.map(kind => current[kind]).find(item => item?.running) || current[active];
    $("activity").textContent = state?.status || (state?.busy ? "Подготовка…" : "Нет активной операции");
  }
  function note(state, text) {
    if (!here(state)) return;
    if (state.kind === "request") $("chat-note").textContent = text;
    else host(state.kind).textContent = text;
  }
  function showError(state, error) {
    if (!here(state)) return;
    if (["draft_changed", "preparation_cancelled"].includes(error.code)) state.blocked = true;
    const text = describe(error) + (state.blocked ? " Обновите страницу или откажитесь от черновика." : "");
    note(state, text);
    notice(text);
  }
  function input(kind) {
    if (!value(kind).value.trim()) throw problem("Введите задачу.");
    if (!ctx.configured) throw problem("Выберите доступный профиль.");
    return {
      payload: kind === "request" ? requestPayload() : window.LlmFlows.payload(kind),
      mode: kind === "request" ? $("confirmation").value : "full",
      threshold_nano: kind === "request" ? nano("threshold") : null,
      limit_nano: nano("limit")
    };
  }
  const draftScope = s => ({...s.scope, kind: s.kind});
  const draftPath = s => "drafts/" + encode(s.draft.draft_id);
  const revision = s => ({draft_id: s.draft.draft_id, draft_revision: s.draft.draft_revision});
  const usd = n => n == null ? "Неизвестно" : decimal(n) + " USD";

  function previewContent(state, data, reason) {
    const host = $("draft-data");
    const plan = data.plan;
    host.replaceChildren();
    if (reason) host.append(el("p", "warning", label(reason)));
    if (data.reason && data.reason !== reason) host.append(el("p", "muted", label(data.reason)));
    if (data.changes?.length) host.append(el("p", "warning", "Изменились условия: " + data.changes.join(", ") + "."));
    host.append(el("p", "muted", "Просмотр действителен до " + date(data.expires_at)));
    if (state.kind !== "request") {
      window.LlmFlows.preview(host, state.kind, plan);
      return;
    }
    const recipient = [plan.external === false ? "Локальная модель" : "Внешняя модель", plan.provider, plan.host, plan.model].filter(Boolean);
    host.append(el("h3", "", recipient.join(" · ")));
    const budget = {"Вход, оценка": plan.estimated_tokens, "Окно": plan.context_window,
      "Резерв": plan.max_output, "Остаток": plan.remaining_tokens};
    if ($("show-cost").checked) budget["Оценка стоимости"] = usd(plan.estimated_cost_usd_nano);
    budget["Верхняя граница стоимости"] = usd(plan.upper_cost_usd_nano);
    fields(host, budget);
    $("budget-note").textContent = Object.entries(budget).map(([key, val]) => key + ": " + (val ?? "неизвестно")).join(" · ");
    fields(host, {"Профиль": plan.profile, "Пресет": plan.preset || "По профилю", "Параметры": plan.parameters,
      "Инструкция": plan.prompt_name, "Пар истории": plan.history_pairs_included,
      "Пропущено пар": plan.history_pairs_skipped, "Пар в резюме": plan.summary_pairs,
      "По разделам": plan.tokens_by_section, "Файлы": plan.files?.length ? plan.files : "Нет"});
    if (plan.file_ranges?.length) fields(host, {"Фрагменты": plan.file_ranges.map(
      ([path, start, end]) => path + ":" + start + "–" + end).join(", ")});
    if (plan.search?.decisions?.length) {
      host.append(el("h3", "", "Отбор источников"));
      for (const choice of plan.search.decisions) {
        host.append(el("p", "", [choice.included ? "Включён" : "Исключён", choice.path,
          choice.explanation || choice.reason].filter(Boolean).join(" · ")));
      }
    }
    host.append(el("h3", "", "Сообщения в порядке передачи"));
    for (const item of plan.messages || []) {
      const role = {system: "Инструкция", user: "Пользователь", assistant: "Модель", tool: "Инструмент"};
      host.append(el("strong", "", role[item.role] || "Сообщение"), el("div", "prose", item.content));
    }
  }

  async function ensureDraft(state) {
    if (!state.dirty && state.draft) return;
    const values = input(state.kind);
    state.savingDraft = true;
    render();
    try {
      state.draft = await api(state.draft ? draftPath(state) : "drafts", state.draft ? "PATCH" : "POST",
        {...draftScope(state), draft_revision: state.draft?.draft_revision, ...values});
      state.values = values;
      state.intent = crypto.randomUUID();
      state.dirty = false;
      state.view = null;
      saveRef(state);
    } finally {
      state.savingDraft = false;
      render();
    }
  }
  function submission(state) {
    return {...state.scope, ...revision(state), operation_id: state.intent, ...state.values};
  }
  async function preview(state, reason) {
    const url = state.kind === "request" ? "preview" : routes[state.kind] + "/preview";
    const data = await api(url, "POST", submission(state));
    if (!here(state) || state.stopped) return;
    $("draft-title").textContent = {request: "Предпросмотр запроса", workflow: "Предпросмотр цепочки",
      review: "Предпросмотр ревью"}[state.kind];
    state.view = {id: data.preview_id, revision: data.session_revision};
    previewContent(state, data, reason);
    editing = state;
    $("confirm").disabled = data.action === "deny";
    modal("draft", state.trigger || $(id(state.kind, "preview")));
  }
  $("draft").addEventListener("close", () => {
    editing = null;
    $("draft-data").replaceChildren();
    $("confirm").disabled = true;
  });
  $("confirm").onclick = () => {
    const state = editing;
    if (!state || !here(state) || state.busy || !state.view || state.dirty) return;
    $("confirm").disabled = true;
    $("draft").close();
    start(state.kind, true, true);
  };
  $("discard").onclick = () => {
    const state = editing;
    $("draft").close();
    if (state) decline(state);
  };
  $("save-draft").onclick = async () => {
    if (current.request?.accepted && !locked(current.request)) changed("request");
    const state = current.request;
    if (locked(state) || state.accepted) return;
    state.busy = true;
    render();
    try {
      await ensureDraft(state);
      note(state, "Черновик сохранён на локальном сервере. Для восстановления используется адрес этой вкладки.");
    } catch (error) { showError(state, error); }
    finally { state.busy = false; if (here(state)) render(); }
  };

  async function decline(state) {
    if (!here(state) || locked(state)) return;
    state.busy = state.dirty = true;
    state.view = null;
    render();
    try {
      // Новая ревизия аннулирует прежний просмотр, но оставляет ввод в редакторе.
      await ensureDraft(state);
      note(state, "Отправка отклонена. Черновик сохранён.");
    } catch (error) { showError(state, error); }
    finally { state.busy = false; if (here(state)) render(); }
  }

  function follow(state) {
    if (!here(state)) return;
    const place = host(state.kind);
    place.hidden = false;
    place.dataset.id = state.intent;
    place.textContent = "Проверка состояния · " + state.intent;
    state.monitor?.close();
    state.monitor = watch(state.kind, state.intent, state.scope, place,
      data => snapshot(state, data), error => {
        if (!here(state)) return;
        place.replaceChildren(el("span", "", describe(error) + " · " + state.intent),
          button("Проверить состояние", () => state.monitor.refresh(), null, "link"));
        if (!state.accepted && error.status === 404 && !state.stopped) {
          if (state.command) place.append(button("Повторить тот же запрос", () => repeat(state), null, "link"));
          else place.append(button("Вернуться к черновику", () => {
            state.uncertain = false;
            state.transmitting = false;
            state.blocked = true;
            saveRef(state);
            location.reload();
          }, null, "link"));
        }
      });
  }
  // Редактор переходит к следующей реплике один раз, при приёме, а не при каждом событии SSE.
  function accept(state) {
    if (state.kind === "request" && !state.accepted && here(state)) $("task").value = "";
    state.accepted = true;
  }
  function snapshot(state, response) {
    if (!here(state)) return;
    const data = response.state || response;
    const terminal = !!response.terminal || !!response.state;
    const place = host(state.kind);
    state.uncertain = false;
    accept(state);
    state.running = !terminal;
    state.cancelRequested = !terminal && !!data.cancel_requested;
    state.transmitting = false;
    state.status = label(data.status) + (data.cancel_requested && !terminal ? " · остановка запрошена" : "");
    state.draft = null;
    state.view = null;
    state.command = null;
    place.dataset.id = state.intent;
    place.dataset.status = data.status;
    place.hidden = false;
    place.replaceChildren(el("span", "", [state.status, state.intent, data.error_code && label(data.error_code)].filter(Boolean).join(" · ")));
    const unknown = data.unknown_attempt_id && data.attempts?.find(item => item.attempt_id === data.unknown_attempt_id);
    const warning = data.unknown_attempt_id
      ? "Исход неизвестен. Повтор может привести к повторной оплате. Резерв: " +
        usd(data.reserved_cost_usd_nano ?? unknown?.reserved_cost_usd_nano) + "."
      : data.cancel_requested && data.status === "COMPLETED"
        ? "Остановка запрошена слишком поздно. Ответ сохранён, возможно списание средств." : "";
    if (warning) place.prepend(el("p", "warning", warning));
    if (data.finish_reason === "length") place.append(el("strong", "", "Ответ прерван по лимиту."));
    place.append(button("Подробности", () => window.LlmWeb.showDetails("Операция", response), null, "link"));
    if (state.kind === "request") {
      if (Number.isInteger(response.session_revision)) state.row.revision = response.session_revision;
      if (terminal) {
        reloadMessages(true);
        note(state, data.error_code && !warning ? "Причина остановки: " + label(data.error_code) : "Состояние получено с сервера.");
        if (["FAILED", "INTERRUPTED", "CANCELLED"].includes(data.status)) {
          place.append(button("Новая попытка", () => retry(state, data), null, "link"));
        }
      }
    } else window.LlmFlows.result(state, response);
    saveRef(state);
    render();
  }

  async function transmit(state) {
    state.transmitting = true;
    saveRef(state);
    try {
      const data = await api(routes[state.kind], "POST", state.command);
      accept(state);
      state.running = true;
      if (!here(state)) return;
      if (data.terminal) snapshot(state, data);
      else { render(); follow(state); }
    } catch (error) {
      if (!here(state) || state.stopped) return;
      if (error.status && (error.status < 500 || error.code === "queue_full")) {
        state.transmitting = false;
        state.command = null;
        saveRef(state);
        if (["confirmation_required", "plan_changed", "preview_expired"].includes(error.code)) {
          await preview(state, error.code);
          return;
        }
        throw error;
      }
      state.uncertain = true;
      follow(state);
    }
  }
  async function start(kind, send, confirmed = false) {
    let state = current[kind];
    if (locked(state) || state.blocked) return;
    if (state.accepted) {
      state.monitor?.close();
      state = current[kind] = create(kind);
      host(kind).replaceChildren();
    }
    state.trigger = confirmed ? $(id(kind, "preview")) : document.activeElement;
    state.busy = true;
    state.savingForSend = send && (state.dirty || !state.draft);
    render();
    note(state, "Подготовка…");
    try {
      await ensureDraft(state);
      state.savingForSend = false;
      if (state.stopAfterSave) {
        await stop(state);
        return;
      }
      if (!here(state) || state.stopped) return;
      state.preparing = true;
      render();
      if (!send) await preview(state);
      else {
        state.command = {...submission(state), confirmed,
          session_revision: state.view?.revision ?? state.draft.session_revision,
          preview_id: state.view?.id, retry_of: state.retryOf, unknown_attempt_id: state.unknown};
        await transmit(state);
      }
      if (!state.accepted && !state.stopped) note(state, state.uncertain ? "Приём пока не подтверждён." : "Черновик сохранён на сервере.");
    } catch (error) { if (!state.stopped) showError(state, error); }
    finally {
      state.savingForSend = state.stopAfterSave = state.busy = state.preparing = false;
      if (here(state)) render();
    }
  }
  async function repeat(state) {
    if (!here(state) || state.busy || !state.command || state.stopped) return;
    state.busy = true;
    state.uncertain = false;
    try { await transmit(state); }
    catch (error) { showError(state, error); }
    finally { state.busy = false; render(); }
  }
  async function stop(state) {
    // При первом сохранении ждём привязку новой ревизии, не отменяя предыдущую.
    if (state?.savingForSend) {
      state.stopAfterSave = true;
      note(state, "Остановка запрошена. После сохранения черновика запуск не состоится.");
      render();
      return;
    }
    if (!state || state.cancelBusy || !state.intent) return;
    state.stopped = state.cancelBusy = true;
    state.command = null;
    render();
    try {
      if (state.accepted) {
        await api(path(state.kind, state.intent) + "/cancel", "POST", state.scope);
        state.cancelRequested = state.running;
      }
      else if (state.draft) {
        const data = await api(draftPath(state) + "/cancel-preparation", "POST",
          {...draftScope(state), operation_id: state.intent, draft_revision: state.draft.draft_revision});
        if (data.status === "preparation_cancelled" || data.code === "preparation_cancelled") {
          state.monitor?.close();
          state.uncertain = state.transmitting = false;
          state.blocked = true;
          state.status = "Подготовка отменена";
          note(state, "Подготовка отменена. Откажитесь от закрытого черновика, чтобы начать новый.");
          saveRef(state);
          return;
        }
      }
      follow(state);
    } catch (error) {
      state.uncertain = true;
      showError(state, error);
      follow(state);
    } finally { state.cancelBusy = false; if (here(state)) render(); }
  }

  async function discard(state) {
    if (locked(state)) return;
    state.busy = true;
    render();
    try {
      if (state.draft && !state.blocked) await api(draftPath(state), "DELETE",
        {...draftScope(state), draft_revision: state.draft.draft_revision});
      if (!here(state)) return;
      state.monitor?.close();
      const replacement = current[state.kind] = create(state.kind);
      value(state.kind).value = "";
      host(state.kind).replaceChildren();
      if (state.kind !== "request") window.LlmFlows.restore(state.kind, null);
      saveRef(replacement);
      note(replacement, "Открыт новый черновик.");
    } catch (error) { showError(state, error); }
    finally { state.busy = false; render(); }
  }

  async function retry(state, data) {
    if ($("task").value) return notice("В поле есть следующий вопрос. Скопируйте и очистите его перед повтором.");
    if (!await ask("Новая попытка получит другой UUID. Если исход неизвестен, возможна повторная оплата.", "Подготовить новую попытку")) return;
    if (!here(state)) return;
    const next = current.request = create("request");
    next.retryOf = state.intent;
    next.unknown = data.unknown_attempt_id || undefined;
    $("task").value = state.values?.payload.task || "";
    host("request").replaceChildren();
    saveRef(next);
    note(next, "Проверьте все поля перед новой попыткой.");
    if ($("task").value) start("request", false);
    else $("task").focus();
  }
  function changed(kind) {
    const state = current[kind];
    if (!state || locked(state)) return;
    if (state.accepted) {
      if (!value(kind).value) return;
      state.monitor?.close();
      current[kind] = create(kind);
      if (kind !== "request") {
        host(kind).replaceChildren();
        $(id(kind, "result")).replaceChildren();
      }
      saveRef(current[kind]);
      render();
      return;
    }
    state.dirty = true;
    state.view = null;
    if (state.draft && kind === "request") note(state, "Есть несохранённые изменения. Сохраните черновик или обновите предпросмотр.");
    $("budget-note").textContent = "Обновите предпросмотр для проверки бюджета.";
  }
  for (const kind of kinds) {
    const target = kind === "request" ? value(kind) : $(pages[kind]);
    target.addEventListener("input", () => changed(kind));
    $(id(kind, "preview")).onclick = () => start(kind, false);
    $(id(kind, "stop")).onclick = () => stop(current[kind]);
    $(kind === "request" ? "discard-draft" : id(kind, "discard")).onclick = async () => {
      const state = current[kind];
      if (await ask("Закрыть черновик и очистить его текст?", "Отказаться от черновика") && here(state)) discard(state);
    };
  }
  $("task").onkeydown = e => {
    if (e.ctrlKey && e.key === "Enter" && !e.isComposing) { e.preventDefault(); $("preview").click(); }
  };
  $("send").onclick = () => start("request", true);
  $("right").addEventListener("input", () => kinds.forEach(changed));
  $("search").addEventListener("input", () => changed("request"));
  document.addEventListener("llmc:change", () => kinds.forEach(changed));
  document.addEventListener("llmc:configuration", render);
  document.addEventListener("llmc:view", e => {
    const kind = kinds.find(key => pages[key] === e.detail);
    if (!kind) return;
    active = kind;
    if (current[kind]) saveRef(current[kind]);
    render();
  });
  document.addEventListener("llmc:leave", () => {
    const memory = {};
    const loading = current.request?.loading;
    if (!loading) memory.controls = window.LlmControls.capture();
    for (const kind of kinds) {
      const state = current[kind];
      if (!state) continue;
      state.monitor?.close();
      memory[kind] = {text: value(kind).value, values: state.values, draft: state.draft, intent: state.intent,
        editor: kind === "request" ? null : window.LlmFlows.capture(kind),
        dirty: state.dirty, blocked: state.blocked, accepted: state.accepted, cancelRequested: state.cancelRequested,
        running: state.running || state.transmitting};
      value(kind).value = "";
      host(kind).replaceChildren();
      for (const key of ["id", "status", "subscribed"]) delete host(kind).dataset[key];
    }
    // Быстрый переход через ещё не восстановленный диалог не затирает его ввод.
    if (!loading) separate.set(editorKey(), memory);
    current = {};
    $("operation").hidden = true;
    $("chat-note").textContent = "Выберите проект и диалог.";
    window.LlmControls.resetEditor();
    render();
  });

  document.addEventListener("llmc:session", async event => {
    if (!ctx.writable) {
      $("chat-note").textContent = "Доступны просмотр, лексический поиск и экспорт.";
      address();
      return;
    }
    const ref = event.detail;
    const memory = separate.get(editorKey()) || {};
    const kind = kinds.includes(ref?.kind) ? ref.kind : "request";
    active = kind;
    for (const key of kinds) {
      const state = current[key] = create(key);
      const saved = memory[key];
      state.loading = true;
      if (saved) Object.assign(state, saved);
      value(key).value = saved?.text || "";
      if (key !== "request") window.LlmFlows.restore(key, saved?.editor);
    }
    const state = current[kind];
    if (ref?.id) {
      state.intent = ref.id;
      state.uncertain = state.transmitting = true;
      if (ref.draft) state.draft = {draft_id: ref.draft};
      follow(state);
    }
    for (const key of kinds) if (memory[key]?.running || memory[key]?.accepted) follow(current[key]);
    note(current.request, "Выберите профиль и проверьте получателя.");
    render();
    try {
      if (ref?.draft && !ref.id) {
        state.draft = await api("drafts/" + encode(ref.draft) + "?" + query(draftScope(state)));
        if (!here(state)) return;
        if (!state.draft.payload || state.draft.state !== "open") throw problem("Черновик недоступен. Текст не восстановлен.");
        state.intent = crypto.randomUUID();
        const {payload, mode, threshold_nano, limit_nano} = state.draft;
        state.values = {payload, mode, threshold_nano, limit_nano};
        value(kind).value = state.draft.payload.task;
        if (kind !== "request") window.LlmFlows.restore(kind, state.draft.payload);
        note(state, "Черновик восстановлен. Проверьте план заново.");
      }
      const recipientChanged = await restore(state.values, memory.controls, kind);
      if (here(state) && recipientChanged) {
        current.request.dirty = true;
        current.request.view = null;
        const warning = "Профиль изменился или его версия неизвестна. Включён полный просмотр. Проверьте получателя заново.";
        note(current.request, warning);
        notice(warning);
      }
      if (here(state) && (kind !== "request" || memory.workflow || memory.review)) {
        await window.LlmFlows.ready();
        if (here(state)) for (const key of ["workflow", "review"]) {
          const editor = memory[key]?.editor || current[key].values?.payload;
          if (editor) window.LlmFlows.restore(key, editor);
        }
      }
    } catch (error) {
      state.blocked = true;
      showError(state, error);
    } finally {
      if (here(state)) {
        for (const key of kinds) current[key].loading = false;
        section(pages[kind]);
        saveRef(state);
        render();
      }
    }
  });
  render();
  return {follow, here, render, snapshot};
})();
