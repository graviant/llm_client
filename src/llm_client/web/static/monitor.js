"use strict";

// Подписка только наблюдает за операцией. Восстановление всегда заменяет
// представление снимком сервера и никогда не вызывает POST запуска.
window.LlmMonitor = (() => {
  const {api, query, encode} = window.LlmWeb;
  const routes = {request: "requests", workflow: "workflows", review: "reviews"};
  const path = (kind, id) => routes[kind] + "/" + encode(id);

  function watch(kind, id, scope, host, update, failure) {
    let source;
    let timer;
    let generation = 0;
    const base = path(kind, id);
    function close() {
      ++generation;
      clearTimeout(timer);
      source?.close();
      source = null;
      host.dataset.subscribed = "false";
    }
    async function refresh() {
      close();
      const version = generation;
      try {
        const data = await api(base + "?" + query(scope));
        if (version !== generation) return;
        update(data);
        if (data.terminal || data.state || version !== generation) return;
        subscribe(data.cursor);
      } catch (error) {
        if (version === generation) failure(error);
      }
    }
    function subscribe(cursor) {
      const version = generation;
      const parts = cursor?.split(":") || [];
      let stream = parts[0];
      let seq = Number(parts[1] || 0);
      const events = new EventSource("/api/v1/" + base + "/events?" + query({...scope, cursor}));
      source = events;
      events.onopen = () => {
        if (version === generation) host.dataset.subscribed = "true";
      };
      function receive(event) {
        if (version !== generation) return;
        if (!event.data) {
          close();
          timer = setTimeout(refresh, 700);
          return;
        }
        let data;
        try { data = JSON.parse(event.data); }
        catch { refresh(); return; }
        if (data.operation_id !== id) return;
        if (data.type === "reset" || (stream && data.stream_id !== stream) ||
            !Number.isInteger(data.seq) || data.seq > seq + 1) {
          host.replaceChildren();
          refresh();
          return;
        }
        if (data.seq <= seq) return;
        stream = data.stream_id;
        seq = data.seq;
        // Метаданные и ответ берём только из согласованного снимка.
        if (data.type === "delta") return;
        clearTimeout(timer);
        if (["done", "error"].includes(data.type)) refresh();
        else timer = setTimeout(refresh, 80);
      }
      for (const type of ["message", "status", "delta", "usage", "step_started", "step_completed",
        "cancel_requested", "done", "error", "reset"]) events.addEventListener(type, receive);
    }
    refresh();
    return {refresh, close};
  }
  return {watch, routes, path};
})();
