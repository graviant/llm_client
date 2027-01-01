"""Цена векторного поиска на том же корпусе, что и search_scale_080.py."""
from argparse import ArgumentParser
from dataclasses import replace
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import tracemalloc

from alembic import command
from alembic.config import Config
from rag_quality_080 import TokenProjection, ref
import search_scale_080 as scale


def timed(operation, n):
    samples = []
    for _ in range(n):
        start = perf_counter()
        operation()
        samples.append((perf_counter() - start) * 1000)
    gc.collect()
    tracemalloc.start()
    try:
        operation()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {"repeats": n, "ms": scale.stats(samples), "peak_python_bytes": peak}


def run(base, size, n):
    from llm_client.semantic import SemanticQuery
    from llm_client.storage.models import Project
    from llm_client.search_index import SearchIndex
    count = scale.SIZES[size]
    db = base / "scale.sqlite3"
    scale.materialize(base, count)
    cfg = Config(str(scale.ROOT / "alembic.ini"), ini_section="semantic")
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, "head")
    provider = TokenProjection()
    provider.profile = replace(provider.profile, batch_size=2048)
    total = count * scale.SECTIONS
    report = {"size": size, "chunks": total, "dimension": provider.profile.dimension}
    with SearchIndex(db, base_dir=base) as index:
        with index.factory.begin() as session:
            for pid, name in ((scale.PID, "main"), (scale.OTHER, "other")):
                root = str(base / name)
                session.add(Project(id=pid, name=name, root_path=root, root_key=root,
                                    created_at=datetime.now(timezone.utc)))
        index.refresh(scale.OTHER)
        scale.require(index.refresh(scale.PID).added == total, "Неполный индекс")
        start = perf_counter()
        index.refresh_embeddings(scale.PID, provider)
        report["index_ms"] = round((perf_counter() - start) * 1000, 2)
        report["encoded"] = provider.documents
        scale.require(provider.documents == total, "Ожидались уникальные фрагменты")
        start = perf_counter()
        index.refresh_embeddings(scale.PID, provider)
        report["unchanged_ms"] = round((perf_counter() - start) * 1000, 2)
        scale.require(provider.documents == total, "Повторная векторизация неизменных данных")
        for mode in ("semantic", "hybrid"):
            vector = provider.embed_query(scale.QUERY)
            sq = SemanticQuery.from_vector(provider.profile, scale.QUERY, vector, mode=mode)

            def search():
                result = index.search(scale.PID, scale.QUERY, semantic=sq, use_active=False, limit=20)
                scale.require(len(result.hits) == 20 and all(h.project_id == scale.PID for h in result.hits),
                              "Неверная область поиска")

            report[mode] = timed(search, n)
        # Изменяем примерно 1% файлов, не меняя разбиение. Одна операция без трассировки.
        touched = max(1, count // 100)
        for i in range(touched):
            path = base / "main" / f"unit{i}.md"
            path.write_bytes(path.read_bytes().replace(b"payload", b"updated"))
        start = perf_counter()
        index.refresh(scale.PID)
        index.refresh_embeddings(scale.PID, provider)
        report["increment_ms"] = round((perf_counter() - start) * 1000, 2)
        report["updated_files"] = touched
        report["reencoded"] = provider.documents - total
        scale.require(report["reencoded"] == touched * scale.SECTIONS, "Избыточная векторизация")
    report["sqlite_bytes"] = db.stat().st_size
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=tuple(scale.SIZES) + ("all",), default="smoke")
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    with ref.offline():
        for size in (("small", "medium", "large") if args.size == "all" else (args.size,)):
            with TemporaryDirectory(prefix="scale-vectors-") as temp:
                print(json.dumps(run(Path(temp), size, args.repeats)), flush=True)
