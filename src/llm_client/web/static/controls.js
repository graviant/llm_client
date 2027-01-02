"use strict";

// Отображаем возможности сервера. Состав контекста, тарифы и допуск определяет ядро.
window.LlmControls = (() => {
  const {$, el, button, notice} = window.LlmUI;
  const {api, scope, ctx, fill, query, event, ask, displaySelection, choose, describe} = window.LlmWeb;
  const value = id => $(id).value;
  const checked = id => $(id).checked;
  const problem = text => Object.assign(new Error(), {publicMessage: text});
  const selected = kind => [...ctx.selections].filter(([, key]) => key === kind).map(([id]) => id);
  const profile = () => ctx.profiles.find(item => item.name === value("profile"));
  let prompts = [];
  let embeddings = [];
  let serial = 0;
  let semantic = null;
  let searchGeneration = 0;
  let preferred;
  const temporary = new Map();
  const vectorNote = "Для векторного и гибридного поиска нужна схема 0006. Доступен лексический поиск.";
  if (!ctx.vectorSupported) {
    for (const option of $("search-mode").options) option.disabled = option.value !== "lexical";
    $("embedding").disabled = true;
    $("vector-note").hidden = false;
    $("vector-note").textContent = $("search-info").textContent = vectorNote;
  }

  // Передаём десятичное значение без округления через двоичную дробь.
  function nano(id) {
    const raw = value(id).trim().replace(",", ".");
    if (!raw) return null;
    const match = /^(\d{1,16})(?:\.(\d{1,9}))?$/.exec(raw);
    const amount = match && Number(match[1] + (match[2] || "").padEnd(9, "0"));
    if (!Number.isSafeInteger(amount)) throw problem("Введите сумму USD с точностью до девяти знаков после запятой.");
    return amount;
  }
  function decimal(amount) {
    if (amount == null) return "";
    const raw = String(amount).padStart(10, "0");
    return (raw.slice(0, -9) + "." + raw.slice(-9)).replace(/0+$/, "").replace(/\.$/, "");
  }

  function preference() {
    return {mode: value("confirmation"), threshold_nano: nano("threshold"),
      show_recipient: checked("show-target"), show_estimate: checked("show-cost"), warn_new_files: checked("warn-files")};
  }
  function updateDestination() {
    const data = profile();
    const external = data?.external !== false;
    const destination = !data ? "Нет профиля" : external ? "Внешняя модель" : "Локальная модель";
    $("target-kind").textContent = destination;
    $("target-kind").classList.toggle("demo", external);
    $("destination").textContent = data ? destination + " · " + data.model : destination;
    $("destination").title = $("destination").textContent;
    $("address").textContent = data ? [data.provider, data.host, data.model].filter(Boolean).join(" · ") : "";
    $("address").classList.toggle("external", external);
    $("address").hidden = !checked("show-target") && !external;
    $("send").hidden = value("confirmation") === "full";
    $("send").classList.toggle("primary", !$("send").hidden);
    $("preview").classList.toggle("primary", $("send").hidden);
  }
  function applyPreferences(data) {
    $("confirmation").value = data.mode;
    $("threshold").value = decimal(data.threshold_nano);
    $("show-target").checked = data.show_recipient !== false;
    $("show-cost").checked = data.show_estimate !== false;
    $("warn-files").checked = data.warn_new_files !== false;
    updateDestination();
  }
  function configure(data) {
    fill($("preset"), data?.presets || [], "По профилю");
    fill($("context"), data?.contexts || []);
    if (data?.contexts?.includes("default")) $("context").value = "default";
    $("capabilities").textContent = data ? "Окно: " + (data.context_window ?? "неизвестно") +
      " · поток: " + (data.stream ? "да" : "нет") : "Нет доступных профилей";
    $("temperature").disabled = !data?.temperature_supported;
    $("stream").disabled = !data?.stream;
    $("stream").checked = false;
    $("temperature").placeholder = data?.temperature == null ? "Профиль" : data.temperature;
    $("reserve").disabled = !data?.max_output_limit;
    $("reserve").placeholder = data?.max_output ?? "Профиль";
    $("reserve").max = data?.max_output_limit ?? "";
    $("temperature").value = $("reserve").value = "";
    updateDestination();
  }
  async function selectProfile() {
    const data = profile();
    const id = ++serial;
    ctx.configured = false;
    configure(data);
    window.LlmWeb.estimate();
    event("configuration");
    if (!data) return;
    const params = {project_id: ctx.pid, model: data.name};
    const response = temporary.get(data.name) || await api("preferences?" + query(params));
    if (id !== serial) return;
    applyPreferences(response);
    ctx.configured = true;
    event("configuration");
  }
  function settingsChanged() {
    if (profile()) {
      try { temporary.set(value("profile"), preference()); }
      catch { /* Ошибка суммы будет показана при попытке применения. */ }
    }
    updateDestination();
  }
  $("profile").onchange = () => {
    preferred = selectProfile().catch(error => notice(describe(error)));
  };
  for (const id of ["confirmation", "threshold", "show-target", "show-cost", "warn-files"]) $(id).onchange = settingsChanged;
  $("save-preferences").onclick = async () => {
    try {
      const current = profile();
      if (!current) return;
      await api("preferences", "PATCH", {project_id: ctx.pid, model: current.name,
        profile_revision: current.profile_revision, ...preference()});
      if (profile() === current) notice("Настройки сохранены для этого профиля.");
    } catch (error) { notice(describe(error)); }
  };
  function updateInstruction() {
    $("prompt-text").textContent = prompts.find(item => item.name === value("instruction"))?.content || "";
    $("summary-level").disabled = value("memory") !== "summary";
    $("files-note").hidden = !checked("no-files") || value("memory") === "none";
  }
  for (const id of ["memory", "instruction", "no-files"]) $(id).onchange = updateInstruction;

  document.addEventListener("llmc:project", () => {
    const pid = ctx.pid;
    const id = ++serial;
    temporary.clear();
    ctx.configured = false;
    ctx.profiles = [];
    embeddings = prompts = [];
    for (const name of ["profile", "instruction", "embedding", "stats-profile"]) fill($(name), []);
    configure(null);
    updateInstruction();
    if (!pid) {
      ctx.ready = Promise.resolve();
      return;
    }
    const suffix = "?" + query({project_id: pid});
    ctx.ready = Promise.all([api("profiles" + suffix), api("prompts" + suffix)]).then(async ([profiles, instructions]) => {
      if (id !== serial) return;
      ctx.profiles = profiles.items;
      prompts = instructions.items;
      embeddings = profiles.embedding_profiles || [];
      fill($("profile"), ctx.profiles, profiles.default ? null : "Выберите профиль");
      fill($("stats-profile"), ctx.profiles, "Все");
      fill($("instruction"), prompts, "По умолчанию");
      fill($("embedding"), embeddings, "Не выбран");
      if (profiles.default) $("profile").value = profiles.default;
      updateInstruction();
      preferred = selectProfile();
      await preferred;
    }).catch(error => {
      if (ctx.pid === pid) $("chat-note").textContent = describe(error);
    });
  });

  function clearSearch() {
    semantic = null;
    searchGeneration++;
    const lexical = value("search-mode") === "lexical";
    $("search-prepare").hidden = lexical;
    $("rerank").disabled = lexical;
    $("search-info").textContent = !ctx.vectorSupported ? vectorNote :
      lexical ? "" : "Вектор нужен отдельно. Автоматической передачи нет.";
    $("matches").replaceChildren();
  }
  for (const id of ["query", "search-mode", "embedding", "rerank", "all-sessions", "search-limit", "memory", "no-files"]) $(id).oninput = clearSearch;
  $("use-task").onclick = () => {
    $("query").value = value("task");
    clearSearch();
    $("query").focus();
  };
  function searchMode() {
    return value("search-mode") === "lexical" ? {} :
      {embedding_profile: value("embedding"), search_mode: value("search-mode"), search_rerank: checked("rerank")};
  }
  $("search-prepare").onclick = async () => {
    if (!ctx.vectorSupported) return notice(vectorNote);
    const embedding = embeddings.find(row => row.name === value("embedding"));
    const text = value("query");
    if (!ctx.row || !text.trim() || !embedding) return notice("Выберите диалог, профиль эмбеддингов и введите текст.");
    const label = [embedding.provider, embedding.host, embedding.model].filter(Boolean).join(" · ");
    const generation = ++searchGeneration;
    const accepted = await ask((embedding.external === false ? "Локальная" : "Внешняя") +
      " векторизация: " + label + ". Передать текст поиска этому получателю?", "Подготовить вектор");
    if (!accepted || generation !== searchGeneration) return;
    try {
      const data = await api("search/prepare-semantic", "POST", {...scope(), query: text, ...searchMode(),
        all_sessions: checked("all-sessions"), include_history: value("memory") !== "none",
        include_files: !checked("no-files"), confirmed: true});
      if (generation !== searchGeneration) return;
      semantic = {id: data.semantic_id, text};
      $("search-info").textContent = "Вектор подготовлен для текущего текста.";
      event("change");
    } catch (error) { if (generation === searchGeneration) notice(describe(error)); }
  };

  async function search(historyOnly) {
    const text = value(historyOnly ? "filter" : "query");
    if (!ctx.row || !text.trim()) return notice("Выберите диалог и введите запрос.");
    const mode = historyOnly ? {} : searchMode();
    if (mode.embedding_profile != null && !semantic) return notice("Сначала подготовьте вектор для этого запроса.");
    const host = $(historyOnly ? "message-results" : "matches");
    const generation = ++searchGeneration;
    host.replaceChildren(el("p", "note", "Поиск…"));
    try {
      const data = await api("search", "POST", {...scope(), query: text, ...mode,
        semantic_id: !historyOnly ? semantic?.id : undefined, all_sessions: checked("all-sessions"),
        include_files: !historyOnly && !checked("no-files"), include_history: historyOnly || value("memory") !== "none",
        limit: Number(value("search-limit"))});
      if (generation !== searchGeneration) return;
      host.replaceChildren();
      if (data.fts_available === false) host.append(el("p", "muted", "FTS5 недоступен. Поиск по именам и связям."));
      if (!data.items.length) host.append(el("p", "note", "Совпадений нет."));
      for (const item of data.items) {
        const row = el("div", "match");
        const path = item.path ? item.path + (item.start_line ? ":" + item.start_line + "–" +
          (item.end_line ?? item.start_line) : "") : "Сообщение № " + item.sequence_number;
        ctx.sourceLabels.set(item.id, path);
        row.append(el("strong", "", path), el("p", "", item.text), el("small", "", (item.reasons || []).join(" · ")));
        if (item.warning) row.append(el("p", "warning", item.warning));
        if (item.path && item.file_version_id && item.is_current && !item.historical) {
          const file = {file_id: item.file_version_id, path: item.path};
          row.append(button("Открыть", () => window.LlmWeb.source(file, item.start_line || 1,
            item.end_line || item.start_line || 1), "file"));
        }
        for (const [kind, label, glyph] of [["pin", "Закрепить", "pin"], ["exclude", "Исключить", "minus"]]) {
          const control = button(label, () => choose(item.id, kind), glyph);
          control.dataset.source = item.id;
          control.dataset.action = kind;
          row.append(control);
        }
        host.append(row);
      }
      displaySelection();
    } catch (error) {
      if (generation === searchGeneration) host.replaceChildren(el("p", "note", describe(error)));
    }
  }
  $("search-run").onclick = () => search(false);
  $("find-messages").onclick = () => search(true);
  $("query").onkeydown = e => { if (e.key === "Enter") search(false); };
  $("filter").addEventListener("input", () => { searchGeneration++; });
  $("filter").onkeydown = e => { if (e.key === "Enter") search(true); };

  function common() {
    const files = checked("no-files") ? [] : selected("manual").filter(id => !ctx.ranges.has(id));
    return {model: value("profile"), file_ids: files, context: value("context") || "default",
      preset: value("preset") || undefined};
  }
  function requestPayload() {
    const useSearch = checked("use-search");
    const mode = useSearch ? searchMode() : {};
    if (mode.embedding_profile != null && (!semantic || semantic.text !== value("task"))) {
      throw problem("Для векторного поиска подготовьте вектор по точному тексту задачи во вкладке «Поиск».");
    }
    for (const id of ["temperature", "reserve", "search-limit"]) {
      if (!$(id).reportValidity()) throw problem("Проверьте параметры генерации и лимит поиска.");
    }
    return {...common(), task: value("task"), prompt: value("instruction") || undefined, stream: checked("stream"),
      profile_revision: profile()?.profile_revision,
      file_ranges: checked("no-files") ? [] : window.LlmWeb.fileRanges(),
      no_files: checked("no-files"), include_history: value("memory") !== "none",
      history_summary: value("memory") === "summary",
      history_summary_level: value("memory") === "summary" ? value("summary-level") : undefined,
      temperature: value("temperature") ? Number(value("temperature")) : undefined,
      max_output: value("reserve") ? Number(value("reserve")) : undefined,
      search: useSearch, search_all_sessions: useSearch && checked("all-sessions"),
      search_limit: useSearch ? Number(value("search-limit")) : 20, search_pin: useSearch ? selected("pin") : [],
      search_exclude: useSearch ? selected("exclude") : [], ...mode, semantic_id: useSearch ? semantic?.id : undefined};
  }

  // Локальный снимок формы не является валидированным запросом. Сохраняем
  // и выключенные источники, и незаконченные суммы, не вызывая requestPayload.
  function capture() {
    const names = ["instruction", "preset", "context", "temperature", "reserve", "memory", "summary-level",
      "confirmation", "threshold", "limit", "search-limit", "search-mode", "embedding", "query"];
    const flags = ["stream", "no-files", "use-search", "all-sessions", "rerank", "show-target", "show-cost", "warn-files"];
    return {
      model: value("profile"), profile_revision: profile()?.profile_revision, semantic,
      values: names.map(name => [name, value(name)]),
      flags: flags.map(name => [name, checked(name)]),
      selections: [...ctx.selections], ranges: window.LlmWeb.fileRanges(),
      labels: [...ctx.sourceLabels].filter(([id]) => ctx.selections.has(id))
    };
  }
  function resetEditor() {
    $("instruction").value = $("query").value = $("limit").value = "";
    $("search-mode").value = "lexical";
    $("use-search").checked = $("all-sessions").checked = $("no-files").checked = false;
    updateInstruction();
    clearSearch();
  }
  async function restore(data, editor, kind = "request") {
    const active = ctx.activation;
    await ctx.ready;
    if (ctx.activation !== active) return;
    const input = editor ? null : data?.payload;
    const model = editor?.model ?? input?.model;
    if (model != null && (model !== value("profile") || !ctx.configured)) {
      $("profile").value = model;
      await selectProfile();
      if (ctx.activation !== active) return;
      if (model && !profile()) notice("Сохранённый профиль недоступен. Выберите профиль заново.");
    }
    const previous = editor || (kind === "request" ? input : null);
    const recipientChanged = !!previous && (!previous.profile_revision ||
      previous.profile_revision !== profile()?.profile_revision);
    if (data?.mode && !recipientChanged) $("confirmation").value = data.mode;
    if (data && Object.hasOwn(data, "threshold_nano")) $("threshold").value = decimal(data.threshold_nano);
    $("limit").value = decimal(data?.limit_nano);
    ctx.selections.clear();
    ctx.ranges.clear();
    for (const [id, label] of editor?.labels || []) ctx.sourceLabels.set(id, label);
    for (const [id, kind] of editor?.selections || []) ctx.selections.set(id, kind);
    for (const {file_id, start_line, end_line, sha256} of editor?.ranges || input?.file_ranges || []) {
      ctx.selections.set(file_id, "manual");
      if (!ctx.ranges.has(file_id)) ctx.ranges.set(file_id, []);
      ctx.ranges.get(file_id).push({start_line, end_line, sha256});
    }
    for (const [name, kind] of [["file_ids", "manual"], ["search_pin", "pin"], ["search_exclude", "exclude"]]) {
      for (const key of input?.[name] || []) ctx.selections.set(key, kind);
    }
    displaySelection();
    $("memory").value = input?.include_history === false ? "none" : input?.history_summary ? "summary" : "pairs";
    $("summary-level").value = input?.history_summary_level || "medium";
    $("no-files").checked = !!input?.no_files;
    $("instruction").value = input?.prompt || "";
    $("preset").value = input?.preset || "";
    $("context").value = input?.context || "default";
    $("temperature").value = input?.temperature ?? "";
    $("reserve").value = input?.max_output ?? "";
    $("stream").checked = !!input?.stream;
    $("search-limit").value = input?.search_limit ?? 10;
    $("use-search").checked = !!input?.search;
    $("all-sessions").checked = !!input?.search_all_sessions;
    $("search-mode").value = input?.semantic_id ? input.search_mode : "lexical";
    $("rerank").checked = !!input?.search_rerank;
    $("embedding").value = input?.embedding_profile || "";
    if (editor) {
      for (const [name, text] of editor.values) {
        if (!recipientChanged || name !== "confirmation") $(name).value = text;
      }
      for (const [name, flag] of editor.flags) $(name).checked = flag;
    }
    if (recipientChanged) $("confirmation").value = "full";
    if (!ctx.vectorSupported) $("search-mode").value = "lexical";
    clearSearch();
    if (ctx.vectorSupported && editor?.semantic) semantic = editor.semantic;
    if (ctx.vectorSupported && input?.semantic_id) {
      $("query").value = input.task;
      semantic = {id: input.semantic_id, text: input.task};
    }
    updateInstruction();
    updateDestination();
    window.LlmWeb.estimate();
    return recipientChanged;
  }
  return {common, requestPayload, capture, resetEditor, restore, nano, decimal, problem, clearSearch, profile};
})();
