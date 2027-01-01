"use strict";

// Режим чтения: только серверные списки. Данные не переносятся в настройки или URL страницы.
(() => {
  const {$, el, button, message, title, section} = window.LlmUI;
  const project = $("project");
  const sessions = $("sessions");
  const history = $("messages");
  const reads = new Map();
  const date = value => value ? new Date(value).toLocaleString("ru-RU") : "Нет данных";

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
      const response = await fetch("/api/v1/" + path, {
        signal: controller.signal, mode: "same-origin", redirect: "error", cache: "no-store"
      });
      if (!response.ok) throw new Error();
      const data = await response.json();
      if (reads.get(key) !== controller) return;
      if (!Array.isArray(data.items)) throw new Error();
      $("connection").textContent = "Локальный сервер · ответ получен";
      render(data);
    } catch {
      if (reads.get(key) !== controller) return;
      $("connection").textContent = "Ошибка чтения с локального сервера";
      const retry = button("Повторить загрузку", () => {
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

  function clearMessages() {
    cancel("messages");
    history.replaceChildren();
    $("full-message").replaceChildren();
    $("history").scrollTop = 0;
    $("session-name").textContent = $("session-date").textContent = "Не выбран";
    $("count").textContent = "0";
    title("Чат");
  }

  function selectSession(item, control) {
    clearMessages();
    section("chat");
    sessions.querySelector("[aria-current]")?.removeAttribute("aria-current");
    control.setAttribute("aria-current", "true");
    title(control.title);
    $("session-name").textContent = control.title;
    $("session-date").textContent = date(item.updated_at);
    const id = encodeURIComponent(item.id);
    const projectId = encodeURIComponent(project.value);
    function page(after) {
      load("messages", "sessions/" + id + "/messages?project_id=" + projectId +
        "&after=" + after + "&limit=50", history, data => {
        for (const row of data.items) {
          const label = row.role === "assistant" ? "Модель" : row.role === "user" ? "Вы" : "Сообщение";
          history.append(message({role: row.role, label, time: date(row.created_at), content: row.content}));
        }
        const count = history.querySelectorAll("article").length;
        $("count").textContent = count;
        if (!count) history.append(el("p", "note", "В диалоге пока нет сообщений."));
        more(history, data.next_after, page);
      });
    }
    page(0);
  }

  function selectProject() {
    clearMessages();
    sessions.replaceChildren();
    $("dialogs").scrollTop = 0;
    $("project-status").textContent = $("project-name").textContent = project.selectedOptions[0].textContent;
    const id = encodeURIComponent(project.value);
    function page(after) {
      load("sessions", "projects/" + id + "/sessions?after=" + after + "&limit=50", sessions, data => {
        for (const item of data.items) {
          const control = button(item.title || "Без названия", () => selectSession(item, control), "chat", "session");
          sessions.append(control);
          if (!after && !sessions.querySelector("[aria-current]")) selectSession(item, control);
        }
        if (!after && !data.items.length) {
          sessions.append(el("p", "note", "Нет диалогов"));
          history.append(el("p", "note", "В выбранном проекте нет диалогов."));
        }
        more(sessions, data.next_after, page);
      });
    }
    page(0);
  }

  project.onchange = selectProject;
  project.disabled = true;
  load("projects", "projects", sessions, data => {
    if (!data.items.length) {
      history.append(el("p", "note", "Нет доступных проектов."));
      $("project-status").textContent = "Проект не выбран";
      return;
    }
    for (const item of data.items) project.add(new Option(item.name, item.id));
    project.disabled = false;
    selectProject();
  });
})();
