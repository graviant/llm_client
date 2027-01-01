"""Сверка с эталоном 0.7.0, без сети, пользовательской SQLite и вызовов LLM.

Векторизатор хеширует слова без обучения и доступа к разметке. Это воспроизводимый
контроль ранжирования, а не оценка качества реальной семантической модели.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import rag_benchmark as ref


class TokenProjection:
    """Локальный тестовый провайдер. Размерность и метод зафиксированы."""
    def __init__(self):
        from llm_client.embeddings import EmbeddingProfile
        self.profile = EmbeddingProfile("offline", "openai_compat", "token-projection",
                                        "http://127.0.0.1:1/v1", 768, revision="1")
        self.documents = 0
        self.document_calls = 0
        self.query_calls = 0

    def embed_query(self, text):
        self.query_calls += 1
        return self._project(text)

    def _project(self, text):
        vector = [0.0] * self.profile.dimension
        for term in re.findall(r"[^\W_]+", text.casefold()) or ["<blank>"]:
            key = int.from_bytes(hashlib.sha256(term.encode()).digest()[:4], "big")
            vector[key % len(vector)] += 1.0
        return vector

    def embed_documents(self, texts):
        self.document_calls += 1
        self.documents += len(texts)
        return [self._project(text) for text in texts]


class SearchView:
    """Передаёт один зафиксированный вектор исходному измерителю и планировщику."""
    def __init__(self, index, client, semantic):
        self.factory = index.factory
        self.index, self.client, self.semantic = index, client, semantic

    def search(self, *args, **kwargs):
        return self.index.search(*args, **kwargs, semantic=self.semantic)

    def ask(self, *args, **kwargs):
        return self.client.ask(*args, **kwargs, semantic=self.semantic)


def run(repeats, smoke):
    from alembic.config import Config
    from alembic import command
    from llm_client import LLMClient, SearchIndex
    from llm_client.semantic import SemanticQuery
    spec, fingerprint = ref.read_snapshot(ref.FIXTURE)
    reference = json.loads((ROOT / "docs/RAG_070_BASELINE.json").read_text("utf-8-sig"))
    baseline = {(r["mode"], r["variant"], r["case"]): r for r in reference["runs"]}
    stable = ("evidence_ranks", "recall_counts", "estimated_tokens", "included_fragments")
    report = {"fixture": fingerprint, "repeats": repeats, "smoke": smoke, "results": {}, "runs": {}}
    with tempfile.TemporaryDirectory(prefix="rag080-") as folder:
        base = Path(folder)
        report["corpus"] = ref.setup(base, spec)
        db = base / "bench.sqlite3"
        cfg = Config(str(ROOT / "alembic.ini"), ini_section="semantic")
        cfg.attributes["database_path"] = db
        command.upgrade(cfg, "head")
        provider = TokenProjection()
        with LLMClient(base, database=db, provider_factory=ref.forbid_provider) as client, \
                SearchIndex(db, base_dir=base) as index:
            start = perf_counter()
            index.refresh_embeddings(ref.PID, provider, session_id=ref.ACTIVE, all_sessions=True)
            report["vector_index_ms"] = round((perf_counter() - start) * 1000, 2)
            report["encoded"] = provider.documents
            report["document_calls"] = provider.document_calls
            ref.require(provider.documents > 0, "Векторизация не выполнена")
            for mode in ("lexical", "semantic", "hybrid", "hybrid_rerank"):
                rows = []
                start_calls = provider.query_calls
                for fts in ("fts", "no_fts"):
                    with ref.no_fts() if fts == "no_fts" else nullcontext():
                        for case in spec["cases"][:1 if smoke else None]:
                            for variant in (("ru",) if smoke else ("ru", "exact")):
                                text = case[variant]
                                semantic = None
                                if mode != "lexical":
                                    semantic = SemanticQuery.from_vector(
                                        provider.profile, text, provider.embed_query(text),
                                        mode=mode.split("_")[0], rerank=mode.endswith("_rerank"))
                                view = SearchView(index, client, semantic)
                                row = ref.measure(view, view, spec, case, variant, repeats)
                                row["mode"] = fts
                                ref.require(row["fts"] == (fts == "fts"), "Не тот режим FTS5")
                                if mode == "lexical":
                                    original = baseline[fts, variant, case["id"]]
                                    for field in stable:
                                        ref.require(row[field] == original[field], (fts, variant, case["id"], field))
                                rows.append(row)
                summary = ref.summarize(rows)
                for name, result in summary.items():
                    group = [r for r in rows if r["mode"] + "/" + r["variant"] == name]
                    result["median_tokens"] = median(r["estimated_tokens"] for r in group)
                    for operation in ("search", "preview"):
                        samples = sorted(r[operation]["median_ms"] for r in group)
                        result[operation + "_p95_of_query_medians_ms"] = samples[math.ceil(.95 * len(group)) - 1]
                actual = provider.query_calls - start_calls
                ref.require(actual == (0 if mode == "lexical" else len(rows)), "Лишний вызов провайдера")
                report["runs"][mode] = {"query_calls": actual, "rows": rows}
                report["results"][mode] = summary
                print(mode, json.dumps(summary), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    if opts.output.exists():
        parser.error("Выберите новый файл для результата.")
    with ref.offline():
        report = run(opts.repeats, opts.smoke)
    with opts.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
