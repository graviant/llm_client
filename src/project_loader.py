from pathlib import Path
import fnmatch

SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", "sessions", "outputs"}
TEXT_EXTS = {".py", ".txt", ".md", ".bas", ".vba", ".sql", ".json", ".yaml", ".yml", ".xml", ".csv"}

def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1251", "latin-1"):  # Access/VBA часто cp1251
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Не удалось прочитать {path}")

def scan_project(root: Path, patterns: list[str] | None = None) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        if not path.is_file() or any(d in SKIP_DIRS for d in path.parts):
            continue
        if path.suffix.lower() not in TEXT_EXTS:
            continue
        if patterns and not any(fnmatch.fnmatch(path.name, p) for p in patterns):
            continue
        files.append(path)
    return sorted(files)

def build_chunks(files: list[Path], max_chars_per_chunk: int = 60_000) -> list[dict]:
    """Чанк = файл целиком (или его половина по функциям).
    Никакого head+tail внутри модуля: файл либо целиком, либо разбит."""
    chunks = []
    for path in files:
        text = read_text(path)
        if len(text) <= max_chars_per_chunk:
            chunks.append({"name": path.name, "text": text})
        else:
            half = max_chars_per_chunk // 2
            chunks.append({"name": path.name + " [часть 1]",
                           "text": text[:half]})
            chunks.append({"name": path.name + " [часть 2]",
                           "text": text[half:]})
            print(f"[warn] {path.name}: разбит на 2 чанка, "
                  f"граница может резать функцию — укажите файл точнее")
    return chunks

def render_materials(chunks: list[dict]) -> str:
    index = "\n".join(f"- {c['name']}: {len(c['text']):,} символов" for c in chunks)
    body = "\n\n".join(
        f"===== {c['name']} =====\n{c['text']}\n===== КОНЕЦ {c['name']} ====="
        for c in chunks
    )
    return f"Оглавление:\n{index}\n\n{body}"