"use strict";

window.LlmFlows = (() => {
  const {$, el, button, notice} = window.LlmUI;
  const {ctx, api, fill, query, fields, ask, describe, label} = window.LlmWeb;
  const {common, problem, nano, decimal} = window.LlmControls;
  const {path} = window.LlmMonitor;
  const {here, follow, render} = window.LlmActions;
  const page = kind => kind === "workflow" ? "chain" : "review";
  const cost = amount => amount == null ? "Неизвестно" : decimal(amount) + " USD";
  const list = values => values?.length ? values.join(", ") : "Нет";
  let definitions = [];
  let generation = 0;
  let reportGeneration = 0;

  function routes(kind, saved) {
    const parent = $(page(kind) + "-routes");
    parent.replaceChildren();
    const steps = kind === "workflow" ? definitions.find(item => item.name === $("spec").value)?.steps || []
      : [{name: "check", prompt: "reviewer"}, {name: "fix", prompt: "analyst"}];
    if (kind === "workflow") {
      $("spec-info").replaceChildren();
      for (const step of steps) $("spec-info").append(el("p", "muted", step.name + " · " + step.prompt +
        " · зависимости: " + list(step.depends_on)));
    }
    const labels = {role_profiles: "Роль", step_profiles: "Шаг"};
    for (const [type, names] of [["role_profiles", new Set(steps.map(step => step.prompt))],
      ["step_profiles", steps.map(step => step.name)]]) {
      for (const name of names) {
        const label = el("label", "row", labels[type] + " · " + name);
        const select = el("select");
        select.dataset.type = type;
        select.dataset.key = name;
        fill(select, ctx.profiles, "По сценарию");
        if (saved?.[type]?.[name]) select.value = saved[type][name];
        label.append(select);
        parent.append(label);
      }
    }
    for (const profile of ctx.profiles.filter(item => item.external)) {
      const label = el("label", "row", "Разрешить внешний профиль " + profile.name + " · " + profile.host);
      const input = el("input");
      input.type = "checkbox";
      input.value = profile.name;
      input.checked = !!saved?.allow_external_profiles?.includes(profile.name);
      label.append(input);
      parent.append(label);
    }
  }
  $("spec").onchange = () => routes("workflow");
  function restore(kind, saved) {
    const prefix = page(kind);
    $(prefix + "-result").replaceChildren();
    if (kind === "workflow") {
      if (saved?.spec) $("spec").value = saved.spec;
      else $("spec").selectedIndex = 0;
    } else {
      $("candidate").value = saved?.candidate || "";
      $("criteria").value = saved?.criteriaText ?? saved?.criteria?.join("\n") ?? "";
      $("corrections").value = saved?.max_corrections ?? 1;
    }
    for (const key of ["requests", "tokens", "seconds"]) $(prefix + "-" + key).value = saved?.limits?.["max_" + key] ?? "";
    $(prefix + "-cost").value = saved?.costText ?? decimal(saved?.limits?.max_cost_usd_nano);
    routes(kind, saved);
  }
  let definitionsReady;
  document.addEventListener("llmc:project", () => {
    const version = ++generation;
    definitions = [];
    $("spec").replaceChildren();
    $("spec-info").replaceChildren();
    $("records").replaceChildren();
    $("stats-model").value = "";
    reportGeneration++;
    if (!ctx.writable || !ctx.pid) return;
    definitionsReady = Promise.all([ctx.ready, api("workflows?" + query({project_id: ctx.pid}))])
      .then(([, data]) => {
        if (version !== generation) return;
        definitions = data.items;
        fill($("spec"), definitions);
        if (!definitions.length) $("spec-info").textContent = "Нет доступных сценариев.";
        routes("workflow");
        routes("review");
      }).catch(error => { if (version === generation) $("spec-info").textContent = describe(error); });
  });
  document.addEventListener("llmc:leave", () => {
    for (const key of ["chain-result", "review-result", "records"]) $(key).replaceChildren();
    for (const kind of ["workflow", "review"]) restore(kind, null);
    reportGeneration++;
  });
  $("candidate").oninput = () => $("review-result").replaceChildren();

  function routeSettings(kind) {
    const prefix = page(kind);
    const data = {allow_external_profiles: []};
    for (const type of ["role_profiles", "step_profiles"]) {
      const selected = [...$(prefix + "-routes").querySelectorAll("select")].filter(node => node.dataset.type === type && node.value);
      data[type] = Object.fromEntries(selected.map(node => [node.dataset.key, node.value]));
    }
    for (const node of $(prefix + "-routes").querySelectorAll("input:checked")) data.allow_external_profiles.push(node.value);
    return data;
  }
  // Неполный ввод, включая свободный текст критериев, не является командой запуска.
  function capture(kind) {
    const prefix = page(kind);
    const limits = {};
    for (const key of ["requests", "tokens", "seconds"]) limits["max_" + key] = $(prefix + "-" + key).value;
    const fields = kind === "workflow" ? {spec: $("spec").value} : {
      candidate: $("candidate").value, criteriaText: $("criteria").value, max_corrections: $("corrections").value
    };
    return {...routeSettings(kind), ...fields, limits, costText: $(prefix + "-cost").value};
  }
  function payload(kind) {
    if (!$("no-files").checked && ctx.ranges.size)
      throw problem("Для цепочки и ревью выберите целые файлы или включите „Без файлов“.");
    const prefix = page(kind);
    const data = {...common(), task: $(prefix + "-task").value, limits: {}, ...routeSettings(kind)};
    for (const key of ["requests", "tokens", "seconds"]) {
      const node = $(prefix + "-" + key);
      if (!node.validity.valid) throw problem("Проверьте ограничения маршрута.");
      if (node.value) data.limits["max_" + key] = node.valueAsNumber;
    }
    data.limits.max_cost_usd_nano = nano(prefix + "-cost");
    if (kind === "workflow") {
      data.spec = $("spec").value;
      if (!data.spec) throw problem("Выберите сценарий цепочки.");
    } else {
      data.criteria = $("criteria").value.split("\n").map(item => item.trim()).filter(Boolean);
      data.candidate = $("candidate").value;
      data.max_corrections = $("corrections").valueAsNumber;
      if (!data.candidate.trim() || !data.criteria.length) throw problem("Укажите текст кандидата и критерии.");
    }
    return data;
  }
  function preview(parent, kind, plan) {
    parent.append(el("h3", "", "Маршрут и получатели"));
    if (kind === "review") fields(parent, {"Версия кандидата": plan.candidate_sha256, "Исправлений": plan.max_corrections});
    fields(parent, {"Ограничения": plan.limits});
    for (const [index, step] of plan.steps.entries()) {
      const card = el("details", "step");
      card.open = true;
      card.append(el("summary", "", (index + 1) + ". " + step.name + " · " + step.profile));
      fields(card, {"Роль": step.prompt, "Получатель": [step.external ? "Внешний" : "Локальный", step.provider, step.model].join(" · "),
        "Статус": step.blocked ? "Заблокирован" : "В маршруте",
        "Зависимости": list(step.depends_on), "Неизвестные входы": list(step.pending_inputs),
        "Источники": list(step.files), "Виды данных": list(step.data_types), "Верхняя граница токенов": step.upper_tokens,
        "Верхняя граница стоимости": cost(step.upper_cost_usd_nano)});
      parent.append(card);
    }
  }
  function usage(row) {
    return {"Вход": row.prompt_tokens, "Выход": row.completion_tokens,
      "Всего токенов": row.total_tokens, "Время, мс": row.elapsed_ms, "Фактическая стоимость": cost(row.cost_usd_nano)};
  }
  function reportRows(parent, data) {
    for (const step of data.steps || []) {
      const item = el("details", "step");
      item.append(el("summary", "", [step.name, step.profile, label(step.status)].join(" · ")));
      fields(item, {...usage(step), "Модель": step.model, "Ошибка": step.error_code ? label(step.error_code) : "Нет"});
      if (step.answer) {
        const answer = el("div", "prose");
        window.LlmMarkdown(answer, step.answer);
        item.append(answer);
      }
      for (const attempt of step.attempts || []) {
        item.append(el("strong", "", "Попытка " + attempt.number + " · " + label(attempt.status)));
        fields(item, {"UUID": attempt.request_id, "Передано": attempt.sent, ...usage(attempt),
          "Причина завершения": label(attempt.finish_reason || attempt.error_code)});
        if (attempt.reserved_tokens != null || attempt.reserved_cost_usd_nano != null || attempt.status === "UNKNOWN") {
          fields(item, {"Зарезервировано токенов": attempt.reserved_tokens, "Резерв стоимости": cost(attempt.reserved_cost_usd_nano)});
        }
      }
      parent.append(item);
    }
    if (data.models?.length) parent.append(el("h3", "", "По моделям"));
    for (const model of data.models || []) fields(parent, {"Модель": model.model, "Профиль": model.profile, ...usage(model)});
  }

  async function resume(state, data, control) {
    if (!here(state) || state.running) return;
    const attempt = data.unknown_attempt_id;
    if (attempt && !await ask("Попытка " + attempt + " имеет неизвестный исход. Повтор может привести к повторной оплате.",
      "Разрешить повтор этой попытки")) return;
    if (!here(state)) return;
    control.disabled = true;
    state.busy = true;
    render();
    const command = state.resumeCommand ||= {...state.scope, command_id: crypto.randomUUID(),
      revision: data.revision, candidate_sha256: data.candidate_sha256,
      retry_unknown: !!attempt, attempt_id: attempt || undefined};
    try {
      await api(path(state.kind, state.intent) + "/resume", "POST", command);
      state.running = true;
      state.resumeCommand = null;
      follow(state);
    } catch (error) {
      if (here(state)) {
        notice(describe(error));
        follow(state);
      }
    } finally {
      state.busy = control.disabled = false;
      render();
    }
  }
  function result(state, data) {
    const parent = $(page(state.kind) + "-result");
    parent.replaceChildren();
    if (data.kind === "review") {
      fields(parent, {"Вердикт модели": data.model_status ? label(data.model_status) : "Не проверено",
        "Тесты": data.tool_status ? label(data.tool_status) : "Не запускались",
        "Итерация": data.iteration, "Версия кандидата": data.candidate_sha256, "Дочерние цепочки": data.workflow_ids});
      if (data.verdict) fields(parent, {"Замечания": data.verdict.violations, "Рекомендации": data.verdict.recommendations});
    }
    if (data.terminal && data.can_resume) {
      if (state.resumeCommand && state.resumeCommand.revision !== data.revision) state.resumeCommand = null;
      const control = button(data.unknown_attempt_id ? "Повторить попытку с неизвестным исходом" : "Возобновить",
        () => resume(state, data, control), null, "primary");
      parent.append(control);
    }
    if (data.kind === "workflow") {
      fields(parent, {"Вызовов": data.sent_requests, ...usage(data)});
      parent.append(button("Отчёт о попытках", async () => {
        try {
          const report = await api(path(state.kind, state.intent) + "/report?" + query(state.scope));
          if (!here(state)) return;
          $("detail-title").textContent = "Отчёт по шагам и попыткам";
          $("detail-body").replaceChildren();
          reportRows($("detail-body"), report);
          window.LlmUI.modal("detail");
        } catch (error) { notice(describe(error)); }
      }, "stats", "link"));
    }
    reportRows(parent, data);
  }
  function statsRow(parent, row) {
    const article = el("div", "record");
    article.append(el("h3", "", row.key || "Всего по выборке"));
    fields(article, {"Запросов": row.requests, "Завершены": row.completed, "Ошибки": row.failed,
      "Отменены": row.cancelled, "Прерваны": row.interrupted, "В очереди": row.pending, "В работе": row.running});
    const coverage = (data, count) => ({"Известно число токенов": data.total_known + " из " + count,
      "Известна стоимость": data.cost_known + " из " + count});
    article.append(el("h4", "", "Завершены успешно"));
    fields(article, {...usage(row), ...coverage(row, row.completed), "Без сведений о стоимости": row.cost_unknown,
      "Причины завершения": Object.entries(row.finish_reasons || {}).map(([key, n]) =>
        (key === "unknown" ? "Неизвестна" : label(key)) + ": " + n).join(", ") || "Нет"});
    const other = row.other_usage;
    if (other?.requests > 0) {
      article.append(el("h4", "", "Переданы, но не завершены успешно"),
        el("p", "muted", "Известные суммы приведены отдельно и не входят в расход успешных запросов."));
      fields(article, {"Передано": other.requests, ...usage(other), ...coverage(other, other.requests)});
    }
    parent.append(article);
  }
  function dateTime(id, nextDay) {
    if (!$(id).validity.valid) throw problem("Введите дату полностью или очистите поле.");
    if (!$(id).value) return undefined;
    const date = new Date($(id).value + "T00:00:00");
    if (nextDay) date.setDate(date.getDate() + 1);
    if (!Number.isFinite(date.getTime()) || date.getUTCFullYear() < 1 || date.getUTCFullYear() > 9999)
      throw problem("Дата выходит за допустимый диапазон. Укажите другую дату.");
    return date.toISOString();
  }
  $("report").onclick = async () => {
    if (!ctx.pid) return notice("Сначала выберите проект.");
    const version = ++reportGeneration;
    const parent = $("records");
    parent.replaceChildren(el("p", "", "Загрузка отчёта…"));
    try {
      const from = dateTime("stats-from", false);
      const to = dateTime("stats-to", true);
      if (from && to && from >= to) throw problem("Дата начала не может быть позже даты окончания.");
      const data = await api("stats?" + query({project_id: ctx.pid, session_id: $("stats-session").value || undefined,
        model: $("stats-model").value.trim() || undefined, profile: $("stats-profile").value || undefined,
        from, to, group_by: "model"}));
      if (version !== reportGeneration) return;
      parent.replaceChildren();
      statsRow(parent, data.total);
      for (const group of data.groups) statsRow(parent, group);
    } catch (error) { if (version === reportGeneration) parent.textContent = describe(error); }
  };
  return {capture, restore, payload, preview, result, ready: () => definitionsReady};
})();
