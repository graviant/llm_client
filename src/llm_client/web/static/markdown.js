"use strict";

// Небольшое подмножество Markdown. HTML, ссылки и изображения остаются текстом.
// Адреса источников создаются только по разрешённым идентификаторам от сервера.
window.LlmMarkdown = (() => {
  const {el, codeBlock} = window.LlmUI;
  function inline(host, line) {
    if (line.length > 8192) {
      host.append(line);
      return;
    }
    const fragments = line.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
    fragments.forEach((part, index) => {
      if (index % 2 === 0) host.append(part);
      else if (part[0] === "`") host.append(el("code", "", part.slice(1, -1)));
      else host.append(el("strong", "", part.slice(2, -2)));
    });
  }
  return function markdown(host, text) {
    host.classList.add("markdown");
    const lines = text.split("\n");
    if (lines.length > 5000 || text.length > 500000) {
      host.textContent = text;
      return;
    }
    let list = null;
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const fence = /^ {0,3}(`{3,}|~{3,})\s*([\w.+#-]*)/.exec(line);
      if (fence) {
        const block = [];
        while (++i < lines.length && !lines[i].trimStart().startsWith(fence[1])) block.push(lines[i]);
        host.append(codeBlock(block.join("\n"), fence[2] || "Код"));
        list = null;
        continue;
      }
      const bullet = /^\s*([-+*]|\d+\.)\s+(.+)/.exec(line);
      if (bullet) {
        const tag = bullet[1].endsWith(".") ? "ol" : "ul";
        if (list?.localName !== tag) {
          list = el(tag);
          host.append(list);
        }
        const item = el("li");
        inline(item, bullet[2]);
        list.append(item);
        continue;
      }
      list = null;
      if (!line.trim()) continue;
      const heading = /^#{1,6}\s+/.exec(line);
      const quote = /^>\s?/.exec(line);
      const node = el(heading ? "h3" : quote ? "blockquote" : "p");
      inline(node, line.slice((heading || quote)?.[0].length || 0));
      host.append(node);
    }
  };
})();
