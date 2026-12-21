import pytest

from llm_client.project_loader import build_chunks, read_text, render_materials, scan_project


def test_scan_project(tmp_path):
    for name in ("src/main.py", "notes.md", "image.png", ".venv/lib.py",
                 "sessions/session.json", "outputs/answer.md", ".git/config.txt"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert scan_project(tmp_path) == [tmp_path / "notes.md", tmp_path / "src/main.py"]
    assert scan_project(tmp_path, ["*.py"]) == [tmp_path / "src/main.py"]


def test_vba_encoding(tmp_path):
    path = tmp_path / "legacy.bas"
    path.write_bytes("Пример".encode("cp1251"))
    assert read_text(path) == "Пример"


def test_long_file_preserves_text(tmp_path):
    path = tmp_path / "large.py"
    source = "0123456789" * 10_000
    path.write_text(source, encoding="utf-8")
    chunks = build_chunks([path])
    assert len(chunks) > 1
    assert "".join(chunk["text"] for chunk in chunks) == source


def test_long_file_chunk_limit(tmp_path):
    path = tmp_path / "large.py"
    path.write_text("x" * 100_000, encoding="utf-8")
    chunks = build_chunks([path], max_chars_per_chunk=60_000)
    assert [len(c["text"]) for c in chunks] == [60_000, 40_000]
    assert [c["start_column"] for c in chunks] == [1, 60_001]
    assert all(c["start_line"] == c["end_line"] == 1 for c in chunks)


@pytest.mark.parametrize("limit", [1, 2, 4, 9, 60_000])
def test_mixed_separators_and_long_lines(tmp_path, limit):
    source = "Я\r\n\n" + "x" * 22 + "\r\nend\rlast"
    path = tmp_path / "source.py"
    path.write_bytes(source.encode())
    chunks = build_chunks([path], limit)
    assert "".join(c["text"] for c in chunks) == source
    assert all(0 < len(c["text"]) <= limit for c in chunks)
    assert chunks[-1]["end_line"] == 5
    assert [c["part"] for c in chunks] == list(range(1, len(chunks) + 1))
    if limit > 1:
        assert all(not (a["text"].endswith("\r") and b["text"].startswith("\n"))
                   for a, b in zip(chunks, chunks[1:]))


def test_line_boundaries_and_continuation(tmp_path):
    path = tmp_path / "source.py"
    path.write_bytes(b"abc\n\n  def\n1234567890\nlast")
    chunks = build_chunks([path], 6)
    assert [c["text"] for c in chunks] == ["abc\n\n", "  def\n", "123456", "7890\n", "last"]
    assert [(c["start_line"], c["end_line"]) for c in chunks] == [
        (1, 2), (3, 3), (4, 4), (4, 4), (5, 5)]
    rendered = render_materials(chunks)
    assert "1 | abc\n2 | \n" in rendered
    assert "3 |   def" in rendered
    assert "4 | 123456" in rendered and "4 | 7890" in rendered
    assert "[с символа 7]" in rendered and "5 | last" in rendered


def test_empty_file_and_invalid_limit(tmp_path):
    path = tmp_path / "empty.py"
    path.touch()
    chunks = build_chunks([path])
    assert chunks[0]["text"] == ""
    assert "empty.py (пустой файл)" in render_materials(chunks)
    assert "0 |" not in render_materials(chunks)
    with pytest.raises(ValueError, match="max_chars_per_chunk"):
        build_chunks([path], 0)


def test_same_names_in_two_directories(tmp_path):
    paths = [tmp_path / sub / "utils.py" for sub in ("a", "b")]
    for path in paths:
        path.parent.mkdir()
        path.write_bytes(b"pass\n")
    assert [c["name"] for c in build_chunks(paths)] == ["a/utils.py", "b/utils.py"]
    external = build_chunks(paths, project_root=paths[0].parent)
    assert external[0]["name"] == "utils.py"
    assert external[1]["name"] == "../b/utils.py"
    assert tmp_path.as_posix() not in render_materials(external)
