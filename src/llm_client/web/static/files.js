"use strict";

// Ручные материалы хранятся по UUID конкретной версии, а не по имени файла.
window.LlmFilePanel = ({ctx, api, cancel, load, more, query, encode, event, describe, ask}) => {
  const {$, el, button, notice, modal, codeBlock} = window.LlmUI;
  const tree = $("tree"), filter = $("file-filter"), count = $("selection-count");
  const groups = new Map();
  const editing = () => ctx.writable && !!ctx.row;
  const canChange = () => editing() && !ctx.selectionLocked;
  const manual = () => [...ctx.selections.keys()].filter(id => ctx.selections.get(id) === "manual");
  const fileRanges = () => manual().flatMap(file_id => (ctx.ranges.get(file_id) || []).map(r => ({file_id, ...r})));
  let timer, pending, sourceCheck, partial = false, loading = false;

  function chips() {
    const host = $("pinned");
    host.replaceChildren();
    for (const [id, kind] of ctx.selections) {
      const path = ctx.files.get(id)?.path || ctx.sourceLabels.get(id) || "Источник " + id.slice(0, 8);
      const prefix = kind === "exclude" ? "Исключён: " : kind === "pin" ? "Закреплён: " : "";
      const parts = ctx.ranges.get(id);
      if (!parts) host.append(button(prefix + path, () => choose(id, kind), "close", "chip"));
      else for (const range of parts) {
        const label = path + " · " + range.start_line + "–" + range.end_line;
        host.append(button(label, () => {
          if (!canChange()) return;
          parts.splice(parts.indexOf(range), 1);
          if (!parts.length) removeFile(id);
          changed();
        }, "close", "chip"));
      }
    }
  }
  function estimate() {
    clearTimeout(timer);
    pending?.abort();
    const ids = manual();
    const prefix = "Выбрано файлов: " + ids.length;
    count.hidden = !editing() || !ids.length;
    count.textContent = prefix + " · 0 токенов";
    count.removeAttribute("data-warning");
    if (count.hidden) return;
    if ($("no-files").checked) {
      count.textContent = prefix + " · «Без файлов»: в запросе 0 токенов файлов";
      count.dataset.warning = "";
      return;
    }
    const model = $("profile").value;
    count.textContent = prefix + (model ? " · оценка…" : " · выберите профиль");
    if (!model) return;
    const body = {project_id: ctx.pid, model, file_ids: ids.filter(id => !ctx.ranges.has(id)), file_ranges: fileRanges()};
    const controller = pending = new AbortController();
    timer = setTimeout(async () => {
      try {
        const result = await api("files/estimate", "POST", body, controller.signal);
        if (controller.signal.aborted) return;
        for (const item of result.items) ctx.sourceLabels.set(item.file_id, item.path);
        chips();
        count.textContent = prefix + " · материалы ≈ " + result.tokens.toLocaleString("ru-RU") + " токенов";
      } catch (error) {
        if (controller.signal.aborted) return;
        count.dataset.warning = "";
        count.textContent = prefix + (error.status === 404 ?
          " · источник изменён или недоступен. Обновите индекс и выбор." :
          " · нет оценки. Проверьте состав в предпросмотре.");
      }
    }, 220);
  }
  function displaySelection() {
    chips();
    for (const control of document.querySelectorAll("[data-source]")) {
      control.setAttribute("aria-pressed", ctx.selections.get(control.dataset.source) === control.dataset.action);
      control.disabled = !editing();
    }
    updateGroups();
    estimate();
  }
  function changed() {
    displaySelection();
    event("change");
  }
  function removeFile(id) {
    ctx.selections.delete(id);
    ctx.ranges.delete(id);
  }
  function choose(id, kind) {
    if (!canChange()) return;
    if (ctx.selections.get(id) === kind) removeFile(id);
    else {
      if (kind === "manual" && manual().length >= 1000) return notice("Можно выбрать не более 1000 файлов.");
      ctx.selections.set(id, kind);
      if (kind !== "manual" && !$("use-search").checked) notice("Отбор фрагментов применяется только при включении поиска в запросе.");
      else if ($("no-files").checked) notice("Выбран режим «Без файлов». Ручной выбор сохранён, файлы не включаются.");
      else if (kind === "manual" && $("warn-files").checked) notice("Файл выбран. Проверьте получателя перед отправкой.");
    }
    changed();
  }
  function sourceRow(item, line = 1) {
    const id = item.file_id;
    ctx.files.set(id, item);
    const host = el("div", "file-row");
    const open = button(item.path.split("/").pop(), () => source(item, line), "file", "path");
    open.title = item.path;
    const control = button("Выбрать " + item.path, () => choose(id, "manual"), "plus");
    control.dataset.source = id;
    control.dataset.action = "manual";
    host.append(open, control);
    return host;
  }
  function source(item, line = 1, last = line) {
    const host = $("source-code"), input = $("line"), add = $("add-range");
    const first = $("range-start"), end = $("range-end");
    const active = ctx.activation;
    $("source-title").textContent = item.path;
    input.value = line;
    const endpoint = "projects/" + encode(ctx.pid) + "/source?";
    function jump(to = null) {
      if (!input.value || !input.reportValidity()) return;
      sourceCheck?.abort();
      const target = input.valueAsNumber;
      host.replaceChildren();
      if (add) {
        add.disabled = true;
        first.value = target;
        end.value = to ?? target;
      }
      load("source", endpoint + query({file_id: item.file_id, start_line: target}), host, result => {
        const code = codeBlock(result.text, result.path.split(".").pop(), result.start_line);
        code.querySelector(".line")?.classList.add("mark");
        host.append(code, el("small", "", "Строки " + result.start_line + "–" + result.end_line));
        code.querySelector("pre").focus();
        if (!add || !editing() || !result.text) return;
        add.disabled = false;
        add.onclick = async () => {
          if (!canChange() || !first.reportValidity() || !end.reportValidity() || add.disabled || active !== ctx.activation) return;
          const start_line = first.valueAsNumber, end_line = end.valueAsNumber;
          if (end_line < start_line) return notice("Последняя строка должна быть не раньше первой.");
          const id = result.file_id;
          const parts = ctx.ranges.get(id) || [];
          if (fileRanges().length >= 1000) return notice("Можно добавить не более 1000 фрагментов.");
          if (parts.some(r => r.start_line === start_line && r.end_line === end_line)) return notice("Эти строки уже выбраны.");
          const check = sourceCheck = new AbortController();
          const current = () => !check.signal.aborted && active === ctx.activation && $("source").open &&
            canChange() && first.valueAsNumber === start_line && end.valueAsNumber === end_line;
          add.disabled = true;
          try {
            const tail = await api(endpoint + query({file_id: id, start_line: end_line, end_line}),
              "GET", undefined, check.signal);
            if (!current() || tail.sha256 !== result.sha256) return;
            if (!parts.length && ctx.selections.has(id) && !await ask("Заменить весь файл выбранными строками?", "Заменить")) return;
            if (!current()) return;
            ctx.sourceLabels.set(id, result.path);
            ctx.selections.set(id, "manual");
            ctx.ranges.set(id, [...parts, {start_line, end_line, sha256: result.sha256}]);
            $("source").close();
            changed();
            if ($("no-files").checked) notice("Строки выбраны, но действует режим «Без файлов».");
          } catch (error) {
            if (current()) notice(error.status === 422 ? "Проверьте номера строк. Конец диапазона должен быть в пределах файла." : describe(error));
          } finally { if (!check.signal.aborted) add.disabled = false; }
        };
      });
    }
    $("jump").onclick = () => jump();
    input.onkeydown = e => { if (e.key === "Enter") jump(); };
    $("source").addEventListener("close", () => {
      sourceCheck?.abort();
      cancel("source");
      host.replaceChildren();
    }, {once: true});
    modal("source");
    jump(last);
  }
  function applyGroup(ids, select) {
    if (!canChange()) return;
    if (select && new Set([...manual(), ...ids]).size > 1000) return notice("Уточните фильтр: выбрано более 1000 файлов.");
    for (const id of ids) {
      // Добавление папки не расширяет уже выбранные фрагменты до целых файлов.
      if (select) ctx.selections.set(id, "manual");
      else removeFile(id);
    }
    changed();
    if (select) notice($("no-files").checked ? "Выбор сохранён. Включён режим «Без файлов»." :
      "Проверьте состав и получателя в предпросмотре. Выбранные диапазоны сохранены.");
  }
  function visibleIds(group) {
    return group.rows.filter(row => !row.host.hidden).map(row => row.id);
  }
  function updateGroups() {
    let total = 0;
    for (const group of groups.values()) {
      const ids = visibleIds(group);
      total += ids.length;
      group.node.hidden = !ids.length;
      if (!group.check) continue;
      const selected = ids.filter(id => ctx.selections.get(id) === "manual").length;
      group.check.disabled = !editing() || loading;
      group.check.checked = !!selected && selected === ids.length;
      group.check.indeterminate = !!selected && selected < ids.length;
    }
    if (ctx.writable) {
      $("select-visible").disabled = !editing() || !total || loading;
      $("clear-files").disabled = !editing() || !manual().length;
      $("select-visible").textContent = partial || filter.value ? "Выбрать найденные" : "Выбрать все";
    }
    $("file-results").textContent = !ctx.pid ? "" : (loading ? "Загружаем файлы…" :
      "Найдено: " + total + (partial ? " среди загруженных. Загрузите ещё для полного списка." : ""));
  }
  function filterFiles() {
    const term = filter.value.trim().toLowerCase();
    for (const group of groups.values()) {
      for (const row of group.rows) row.host.hidden = !row.path.includes(term);
      if (term) group.node.open = true;
    }
    updateGroups();
  }
  function folderGroup(folder) {
    const node = el("details"), summary = el("summary");
    const group = {node, rows: []};
    node.open = true;
    if (ctx.writable) {
      const check = group.check = el("input", "group-check");
      check.type = "checkbox";
      check.title = "Выбрать файлы группы " + folder + " с учётом фильтра";
      check.setAttribute("aria-label", check.title);
      check.onchange = () => applyGroup(visibleIds(group), check.checked);
      summary.append(check);
    }
    summary.append(el("span", "folder-name", folder));
    node.append(summary);
    groups.set(folder, group);
    tree.append(node);
    return group;
  }
  function appendFile(item, base) {
    const folder = item.path.split("/").slice(0, -1).join("/") || ".";
    const group = groups.get(folder) || folderGroup(folder);
    const host = el("div","file-entry"), symbols = el("details", "symbols-list"), list = el("div");
    symbols.append(el("summary", "", "Символы"), list);
    function showSymbols(cursor) {
      const path = base + "/symbols?" + query({file_id: item.file_id, after: cursor});
      load(item.file_id, path, list, result => {
        if (!cursor && !result.items.length) list.append(el("small", "", "Символов нет"));
        for (const symbol of result.items) list.append(button(symbol.name + " · " + symbol.start_line,
          () => source(item, symbol.start_line, symbol.end_line), "code", "path symbol"));
        more(list, result.next_after, showSymbols);
      });
    }
    symbols.ontoggle = () => { if (symbols.open && !list.children.length) showSymbols(0); };
    host.append(sourceRow(item), symbols);
    group.node.append(host);
    group.rows.push({host, id: item.file_id, path: item.path.toLowerCase()});
  }
  function resetTree() {
    cancel("files");
    for (const id of ctx.files.keys()) cancel(id);
    tree.replaceChildren();
    groups.clear();
    ctx.files.clear();
    filter.value = "";
    loading = partial = false;
    updateGroups();
  }
  function loadFiles() {
    const term = filter.value;
    resetTree();
    filter.value = term;
    const base = "projects/" + encode(ctx.pid);
    function page(after, afterId) {
      loading = true;
      updateGroups();
      load("files", base + "/files?" + query({limit: 100, after_id: afterId}), tree, data => {
        for (const item of data.items) appendFile(item, base);
        if (!after && !data.items.length) tree.append(el("p", "note", ctx.writable ?
          "Нет доступных файлов. Нажмите «Индексировать» и проверьте правила доступа." : "Нет доступных файлов."));
        partial = data.next_after != null;
        const next = after + data.items.length;
        const nextPage = () => page(next, data.items.at(-1).file_id);
        loading = partial && next % 1000 !== 0;
        filterFiles();
        if (loading) nextPage();
        else {
          more(tree, data.next_after, nextPage);
          displaySelection();
        }
      });
    }
    if (ctx.pid) page(0);
  }
  if (ctx.writable) {
    $("select-visible").onclick = () => applyGroup([...groups.values()].flatMap(visibleIds), true);
    $("clear-files").onclick = () => applyGroup(manual(), false);
    $("no-files").addEventListener("change", estimate);
    $("profile").addEventListener("change", estimate);
  }
  filter.oninput = filterFiles;
  $("reload-files").onclick = loadFiles;
  $("tab-files").addEventListener("click", () => { if (!tree.children.length) loadFiles(); });
  return {displaySelection, choose, sourceRow, source, loadFiles, resetTree, estimate, fileRanges};
};
