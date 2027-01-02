"use strict";

// Общие элементы окна. Данные и действия режима подключает отдельный скрипт.
window.LlmUI = (() => {
  const $ = id => document.getElementById(id);
  const all = query => [...document.querySelectorAll(query)];
  const root = document.documentElement;
  const narrow = matchMedia("(max-width: 1000px)");
  const sides = ["left", "right"];
  const settingsKey = "llmc.view.v1";
  const defaults = {theme: "dark", font: "16", wrap: false, left: true, right: true,
    leftWidth: 0, rightWidth: 0};
  const view = {...defaults};
  let drawer = null;
  let noticeTimer;

  function el(tag, className = "", content = "") {
    const node = document.createElement(tag);
    node.className = className;
    node.textContent = content;
    return node;
  }

  function icon(name) {
    const node = document.querySelector("h1 svg").cloneNode(true);
    node.querySelector("use").setAttribute("href", "#i-" + name);
    return node;
  }

  function button(label, action, symbol, className = "tool") {
    const node = el("button", className);
    node.title = label;
    node.setAttribute("aria-label", label);
    if (symbol) node.append(icon(symbol));
    if (!symbol || className !== "tool") node.append(el("span", "", label));
    node.addEventListener("click", action);
    return node;
  }

  function notice(text) {
    clearTimeout(noticeTimer);
    const host = document.querySelector("dialog[open]") || document.body;
    host.append($("notice"));
    $("notice").textContent = text;
    noticeTimer = setTimeout(() => { $("notice").textContent = ""; }, 2600);
  }

  function modal(id, trigger = document.activeElement) {
    const dialog = $(id);
    dialog.addEventListener("close", () => {
      if (trigger.isConnected) trigger.focus({preventScroll: true});
      else $("main").focus();
    }, {once: true});
    dialog.showModal();
    dialog.scrollTop = 0;
  }
  for (const close of all(".close")) close.onclick = () => close.closest("dialog").close();
  $("help").onclick = () => modal("guide");

  function restore() {
    try {
      const stored = JSON.parse(localStorage.getItem(settingsKey));
      if (stored?.theme === "light") view.theme = "light";
      if (["15", "16", "17", "18"].includes(stored?.font)) view.font = stored.font;
      for (const key of ["wrap", ...sides]) {
        if (typeof stored?.[key] === "boolean") view[key] = stored[key];
      }
      for (const key of ["leftWidth", "rightWidth"]) {
        if (Number.isInteger(stored?.[key]) && stored[key] > 0) view[key] = stored[key];
      }
    } catch { /* При отключённом хранилище настройки действуют до перезагрузки. */ }
  }

  function save() {
    try { localStorage.setItem(settingsKey, JSON.stringify(view)); }
    catch { notice("Браузер не сохранил настройки вида"); }
  }

  function appearance() {
    root.dataset.theme = $("palette").value = view.theme;
    root.style.fontSize = ($("font").value = view.font) + "px";
    root.classList.toggle("wrap", view.wrap);
    $("wrap").checked = view.wrap;
    const dark = view.theme === "dark";
    $("theme").replaceChildren(icon(dark ? "sun" : "moon"));
    $("theme").title = dark ? "Светлая тема" : "Тёмная тема";
    $("theme").setAttribute("aria-label", $("theme").title);
    layout();
  }

  const toggles = all(".toggle");
  const splits = all(".split");
  const minWidth = 230;
  const maxWidth = () => Math.max(minWidth, Math.min(520, Math.floor((innerWidth - 458) / 2)));
  const width = value => Math.min(maxWidth(), Math.max(minWidth, value));

  function layout() {
    sides.forEach((side, index) => {
      const show = narrow.matches ? drawer === side : view[side];
      const panel = $(side);
      const split = splits[index];
      const preferred = view[side + "Width"] || Math.max(236, Math.min(400, Math.round(innerWidth / 5)));
      panel.hidden = !show;
      split.hidden = !show || narrow.matches;
      panel.style.setProperty("--side", width(preferred) + "px");
      toggles[index].setAttribute("aria-expanded", String(show));
      split.setAttribute("aria-valuemin", minWidth);
      split.setAttribute("aria-valuemax", maxWidth());
      split.setAttribute("aria-valuenow", width(preferred));
    });
  }

  function toggle(side, open) {
    if (narrow.matches) drawer = open ? side : null;
    else {
      view[side] = open;
      save();
    }
    layout();
    if (narrow.matches && open) $(side).querySelector("button, select, summary")?.focus();
  }

  function dismissDrawer() {
    if (drawer) {
      const index = sides.indexOf(drawer);
      toggle(drawer, false);
      toggles[index].focus();
    }
  }

  sides.forEach((side, index) => {
    const split = splits[index];
    const direction = index === 0 ? 1 : -1;
    let drag = null;
    toggles[index].onclick = () => toggle(side, $(side).hidden);
    function resize(size) {
      view[side + "Width"] = width(Math.round(size));
      layout();
    }
    split.onkeydown = event => {
      const now = $(side).offsetWidth;
      const sizes = {ArrowLeft: now - 16 * direction, ArrowRight: now + 16 * direction,
        Home: minWidth, End: maxWidth()};
      if (!Object.hasOwn(sizes, event.key)) return;
      event.preventDefault();
      resize(sizes[event.key]);
      save();
    };
    split.onpointerdown = event => {
      if (event.button !== 0) return;
      split.setPointerCapture(event.pointerId);
      split.classList.add("drag");
      drag = {start: event.clientX, size: $(side).offsetWidth};
    };
    split.onpointermove = event => {
      if (drag) resize(drag.size + (event.clientX - drag.start) * direction);
    };
    split.onlostpointercapture = () => {
      drag = null;
      split.classList.remove("drag");
      save();
    };
  });

  $("theme").onclick = () => {
    view.theme = view.theme === "dark" ? "light" : "dark";
    appearance();
    save();
  };
  for (const id of ["palette", "font", "wrap"]) {
    $(id).onchange = () => {
      view.theme = $("palette").value;
      view.font = $("font").value;
      view.wrap = $("wrap").checked;
      appearance();
      save();
    };
  }
  $("reset").onclick = () => {
    Object.assign(view, defaults);
    appearance();
    save();
  };
  narrow.onchange = () => { drawer = null; layout(); };
  window.addEventListener("resize", layout);
  window.addEventListener("keydown", event => {
    if (document.querySelector("dialog[open]")) return;
    if (event.key === "Escape") dismissDrawer();
    if (event.altKey && ["1", "2"].includes(event.key)) {
      event.preventDefault();
      toggles[Number(event.key) - 1].click();
    }
  });

  const tabs = all('[role="tab"]:not(:disabled)');
  function tab(id, focus = true) {
    toggle("left", true);
    for (const item of tabs) {
      const panel = $(item.getAttribute("aria-controls"));
      const active = panel.id === id;
      panel.hidden = !active;
      item.tabIndex = active ? 0 : -1;
      item.setAttribute("aria-selected", String(active));
      if (active && focus) item.focus();
    }
  }
  tabs.forEach((item, index) => {
    item.onclick = () => tab(item.getAttribute("aria-controls"));
    item.onkeydown = event => {
      const keys = {ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: tabs.length - 1};
      if (!Object.hasOwn(keys, event.key)) return;
      event.preventDefault();
      tabs[(keys[event.key] + tabs.length) % tabs.length].click();
    };
  });

  const navigation = all("nav button:not(:disabled)");
  let chatTitle = "Чат";
  function title(text) {
    chatTitle = text;
    if (!$("chat").hidden) $("title").title = $("title").textContent = text;
  }
  function section(id) {
    dismissDrawer();
    for (const item of navigation) {
      const current = item.dataset.view;
      $(current).hidden = current !== id;
      if (current === id) {
        item.setAttribute("aria-current", "page");
        $("title").title = $("title").textContent = id === "chat" ? chatTitle : item.textContent.trim();
      } else item.removeAttribute("aria-current");
    }
    $("chat-tools").hidden = id !== "chat";
    document.dispatchEvent(new CustomEvent("llmc:view", {detail: id}));
  }
  for (const item of navigation) item.onclick = () => section(item.dataset.view);
  if ($("composer")) {
    new ResizeObserver(() => {
      $("workspace").style.setProperty("--composer-height", $("composer").offsetHeight + "px");
    }).observe($("composer"));
  }

  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text);
      notice("Скопировано");
    } catch { notice("Нет доступа к буферу обмена. Выделите текст вручную."); }
  }

  // Подсвечиваем лексемы, не интерпретируя исходник как HTML.
  function codeBlock(source, language = "Python", start = 1) {
    const box = el("div", "code-box");
    const head = el("div", "code-head");
    const pre = el("pre");
    const code = el("code");
    pre.tabIndex = 0;
    pre.setAttribute("aria-label", "Код: " + language);
    const collapse = button(language, () => {
      pre.hidden = !pre.hidden;
      collapse.setAttribute("aria-expanded", String(!pre.hidden));
    }, "code", "link");
    collapse.setAttribute("aria-expanded", "true");
    collapse.title = "Свернуть или развернуть код";
    head.append(collapse, button("Копировать код", () => copy(source), "copy"));
    const pattern = /(#.*|".*?"|'.*?'|\b(?:def|return|import|from|if|else|for|in|not|or|and|class|raise|assert|None|True|False)\b|\b\d+\b|\b\w+(?=\())/g;
    source.split("\n").forEach((text, i) => {
      const line = el("span", "line");
      line.dataset.line = i + start;
      const tokens = text.length > 2048 || i > 2000 ? [text] : text.split(pattern);
      tokens.forEach((token, j) => {
        if (j % 2 === 0) line.append(token);
        else {
          const cls = token.startsWith("#") ? "muted" : /^['"\d]/.test(token) ? "str"
            : text.includes(token + "(") ? "fn" : "kw";
          line.append(el("span", cls, token));
        }
      });
      code.append(line);
    });
    pre.append(code);
    box.append(head, pre);
    return box;
  }

  function message(item, full = false) {
    const article = el("article", item.role === "assistant" ? "assistant" : "");
    const author = el("div", "author");
    const avatar = el("span", "avatar");
    avatar.append(icon(item.role === "user" ? "user" : "terminal"));
    author.append(avatar, el("strong", "", item.label), el("small", "", item.time));
    const body = el("div", "prose");
    if (item.render) item.render(body);
    else body.textContent = item.content;
    const actions = el("div", "message-tools");
    actions.append(el("small", "", item.info || ""),
      button("Копировать сообщение", () => copy(item.content), "copy"));
    if (item.tools) item.tools(actions);
    if (!full) actions.append(button("На всё окно", () => {
      $("full-message").replaceChildren(message(item, true));
      modal("expanded");
    }, "expand"));
    article.append(author, body, actions);
    return article;
  }

  function exportMessages(items, demo = false) {
    const text = items.map(item => "## " + item.label + "\n\n" + item.content).join("\n\n");
    const link = el("a");
    const file = new Blob([demo ? "# Демонстрационный пример\n\n" : "", text], {type: "text/markdown;charset=utf-8"});
    link.href = URL.createObjectURL(file);
    link.download = demo ? "example.md" : "dialog.md";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  restore();
  appearance();
  $("expanded").addEventListener("close", () => $("full-message").replaceChildren());
  return {$, el, button, icon, message, codeBlock, exportMessages, modal, notice, title, tab, section};
})();
