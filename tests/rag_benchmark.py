r"""Воспроизводимый локальный эталон 0.7.0; не вызывает LLM.

Запуск из корня: .venv\Scripts\python.exe tests\rag_benchmark.py --repeats 3
Нужен уже загруженный локальный словарь cl100k_base.
"""
from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sqlite3
from statistics import median
import tempfile
from time import perf_counter
from unittest.mock import patch
from rag_fixture import (ACTIVE, CANONICAL, CASE_IDS, INSTRUCTION, KS, PAST, PID,
                         VERIFIER_VERSION, digest, materialize, message_id, offline,
                         read_snapshot, require, validate_spec)
from rag_oracle import audit_plan, meets, placed, verify_hits

FIXTURE = Path(__file__).parent / "fixtures" / "rag_070.json"
ROOT = Path(__file__).resolve().parents[1]
STAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)


def read_fixture():
    return read_snapshot(FIXTURE)[0]


@contextmanager
def no_fts():
    # Имитируем отсутствие модуля SQLite в реальной ветви обработки ошибки,
    # не подменяем функцию ранжирования и не отключаем чтение источников.
    connect = sqlite3.connect
    class NoFTS:
        def __init__(self, connection):
            self.connection = connection

        def execute(self, sql, *args):
            if sql.startswith("CREATE VIRTUAL TABLE search USING fts5"):
                raise sqlite3.OperationalError("no such module: fts5")
            return self.connection.execute(sql, *args)

        def close(self):
            self.connection.close()

    def wrapped(database, *args, **kwargs):
        connection = connect(database, *args, **kwargs)
        return NoFTS(connection) if database == ":memory:" else connection

    with patch.object(sqlite3, "connect", wrapped):
        yield


def gold(spec, case):
    result = []
    for item in case["evidence"]:
        if "path" in item:
            text = spec["files"][item["path"]]
            source = item["path"]
        else:
            text = spec["past_history"][item["history"]][1]
            source = message_id(PAST, item["history"], True)
        anchor = item["anchor"]
        require(text.count(anchor) == 1, "якорь должен встречаться ровно один раз")
        start = text.index(anchor)
        result.append(dict(id=item["id"], source=source, source_sha256=digest(text),
                           start=start, end=start + len(anchor), anchor=anchor, source_text=text))
    require(len({g["id"] for g in result}) == len(result), "повтор идентификатора свидетельства")
    return result


def setup(base, spec):
    root = materialize(base, spec)
    import sqlalchemy as sa
    from alembic import command
    from alembic.config import Config
    from llm_client import SearchIndex
    from llm_client.storage import models as m
    from llm_client.context_manager import estimate_tokens, TOKENIZER
    from llm_client.project_loader import render_materials, build_chunks
    (base / "prompts").mkdir()
    (base / "prompts" / "analyst.md").write_text(INSTRUCTION, encoding="utf-8")
    (base / "config").mkdir()
    set_budget(base, spec, spec["prompt_budget"])
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    cfg.attributes["database_path"] = base / "bench.sqlite3"
    command.upgrade(cfg, "head")

    # Фиксированные UUID исключают изменение оценки токенов заголовков истории.
    # Создаём исключительно искусственные записи, без импорта пользовательской БД.
    with SearchIndex(cfg.attributes["database_path"], base_dir=base) as index:
        with index.factory.begin() as db:
            db.add(m.Project(id=PID, name="Эталон", root_path=str(root),
                             root_key=str(root), created_at=STAMP))
            db.flush()
            for sid, pairs in ((ACTIVE, spec["active_history"]), (PAST, spec["past_history"])):
                db.add(m.ChatSession(id=sid, project_id=PID, title="Эталонный диалог",
                                     created_at=STAMP, updated_at=STAMP))
                db.flush()
                for pair, (q, a) in enumerate(pairs):
                    db.add_all(m.Message(id=message_id(sid, pair, answer), session_id=sid,
                               sequence_number=2*pair+1+int(answer),
                               role="assistant" if answer else "user", content=text,
                               created_at=STAMP) for answer, text in ((False, q), (True, a)))
        start = perf_counter()
        added = index.refresh(PID, session_id=ACTIVE, all_sessions=True).added
        index_ms = (perf_counter()-start)*1000
        with index.factory() as db:
            rows = db.execute(sa.select(m.SearchChunk, m.FileVersion, m.ProjectFile)
                              .outerjoin(m.FileVersion, m.SearchChunk.file_version_id == m.FileVersion.id)
                              .outerjoin(m.ProjectFile, m.FileVersion.file_id == m.ProjectFile.id)).all()
            require(0 < added == len(rows) < 1000, "неполный индекс или слишком большой корпус")
            require({f.relative_path for _, _, f in rows if f} == set(spec["files"]), "не совпадает состав индексированных файлов")
            for case in spec["cases"]:
                for g in gold(spec, case):
                    require(any((f.relative_path == g["source"] and v.sha256 == g["source_sha256"]
                                if f else c.message_id == g["source"])
                               and c.start_char <= g["start"] < g["end"] <= c.end_char
                               for c, v, f in rows), (case["id"], g["id"]))
    paths = [root / name for name in spec["files"]]
    all_manual = estimate_tokens(render_materials(build_chunks(paths, project_root=root,
                                                                log=lambda _: None)), spec["safety"])
    require(TOKENIZER == "cl100k_base", "Эталон использует локальный cl100k_base")
    require(all_manual > spec["prompt_budget"], "весь корпус должен превышать окно")
    return dict(files=len(paths), bytes=sum(len(t.encode("utf-8")) for t in spec["files"].values()),
                indexed_chunks=added, all_manual_material_tokens=all_manual, index_ms=round(index_ms, 2),
                tokenizer=TOKENIZER)


def set_budget(base, spec, budget):
    # Отдельный профиль, без реального адреса и ключа.
    data = {"default": "bench", "profiles": {"bench": {
        "provider": "openai_compat", "model": "offline-benchmark", "base_url": "https://example.invalid/v1",
        "api_key_env": None, "context_window": budget+spec["output_reserve"],
        "usable_context": budget+spec["output_reserve"], "max_output": spec["output_reserve"],
        "tokenizer_safety": spec["safety"]}}}
    # JSON — допустимый YAML; не нужны отдельные шаблоны.
    (base / "config" / "models.yaml").write_text(json.dumps(data), encoding="utf-8")


def forbid_provider(*args, **kwargs):
    raise AssertionError("Предпросмотр не должен создавать провайдер")


def raw(index, query, limit):
    # Тот же доступный корпус, что у автоматического отбора: ответы с вопросом,
    # а не отдельные сообщения user, иначе сравнение рангов некорректно.
    return index.search(PID, query, session_id=ACTIVE, all_sessions=True,
                        assistant_only=True, limit=limit)


def preview(client, query, spec, **kwargs):
    return client.ask(query, project_id=PID, session_id=ACTIVE, dry_run=True, search=True,
                      search_all_sessions=True, search_limit=kwargs.pop("search_limit", spec["limit"]),
                      **kwargs)


def timing(samples):
    ordered = sorted(samples)
    return {"median_ms": round(median(ordered), 2), "min_ms": round(ordered[0], 2),
            "max_ms": round(ordered[-1], 2), "n": len(ordered)}


def measure(index, client, spec, case, variant, repeats):
    validate_spec(spec)
    require(type(repeats) is int and repeats > 0, "число измерений")
    require(case in spec["cases"] and variant in ("ru", "exact"), "неизвестная задача/вариант")
    evidence = gold(spec, case)
    query = case[variant]
    expanded = raw(index, query, 1000)
    verify_hits(index, spec, expanded)
    hits = expanded.hits
    ranks = {g["id"]: next((i for i, h in enumerate(hits, 1) if meets(h, g)), None)
             for g in evidence}
    # Один прогрев уже произошёл при полном локальном ранжировании.
    # Первый preview намеренно включён в измерение; далее повторяется тот же путь.
    search_ms, plan_ms = [], []
    for _ in range(repeats):
        start = perf_counter()
        found = raw(index, query, spec["limit"])
        search_ms.append((perf_counter()-start)*1000)
        verify_hits(index, spec, found)
        require(tuple(h.id for h in found.hits) == tuple(h.id for h in hits[:spec["limit"]]), "нестабильный порядок или отсечение кандидатов")
        start = perf_counter()
        plan = preview(client, query, spec)
        plan_ms.append((perf_counter()-start)*1000)
        actual = audit_plan(plan, found.hits, spec, query)
        require(plan.search.fts_available == found.fts_available == expanded.fts_available
                and plan.search.status == "ready", "режим или состояние поиска")
        by_id = {d.chunk_id: d for d in plan.search.decisions}
        delivered = {}
        for g in evidence:
            matching = [h for h in found.hits if meets(h, g)]
            present = [h for h in matching if by_id[h.id].included]
            require(all(placed(h, plan) for h in present), (case["id"], g["id"]))
            if present:
                reason = "delivered"
            elif not matching:
                reason = "not_ranked" if ranks[g["id"]] is None else "candidate_limit"
            else:
                reason = "+".join(sorted({by_id[h.id].reason for h in matching}))
            delivered[g["id"]] = reason
        signature = (delivered, actual, tuple((d.chunk_id,d.included,d.order,d.reason)
                                            for d in plan.search.decisions))
        if len(search_ms) > 1:
            require(signature == previous, "при повторе изменились ранг, решение или транспорт")
        previous = signature
    return dict(case=case["id"], variant=variant, query=query, fts=expanded.fts_available,
                evidence_total=len(evidence), full_matches=len(hits), evidence_ranks=ranks,
                recall_counts={str(k):sum(r is not None and r <= k for r in ranks.values()) for k in KS},
                relevant_top20=sum(any(meets(h,g) for g in evidence) for h in hits[:KS[-1]]),
                candidates=len(found.hits), delivered=delivered,
                estimated_tokens=actual, remaining_tokens=spec["prompt_budget"]-actual,
                included_fragments=sum(d.included for d in plan.search.decisions),
                search=timing(search_ms), preview=timing(plan_ms))


def controls(index, client, spec, base):
    # Доказательства истории заранее заданы, находим каждое независимо точным именем.
    case = next(c for c in spec["cases"] if c["id"] == "history")
    names = ("select_history_pairs", "trim_history", "build_messages", "prepare_request",
             "ModelProfile.prompt_budget", "test_trim_keeps_recent_pairs_and_question",
             "test_mandatory_sections_fit_and_history_trimmed_in_pairs",
             "test_history_stops_at_first_pair_that_does_not_fit")
    selected = {}
    for g, query in zip(gold(spec, case), names):
        result = raw(index, query, 1000)
        verify_hits(index, spec, result)
        hit = next(h for h in result.hits if meets(h, g))
        selected[g["id"]] = hit
    pins = list(dict.fromkeys(h.id for h in selected.values()))
    plan = preview(client, "Проверка обрезки истории", spec, search_pin=pins, search_limit=1)
    pinned = index.search(PID, "Проверка обрезки истории", session_id=ACTIVE, all_sessions=True,
                          assistant_only=True, pinned=pins, limit=1)
    verify_hits(index,spec,pinned)
    pin_tokens = audit_plan(plan,pinned.hits,spec,"Проверка обрезки истории",pins=pins,limit=1)
    require(all(placed(h, plan) for h in selected.values()), "не доставлены точные закрепления")
    require(all(any(d.chunk_id == h.id and d.pinned and d.included for d in plan.search.decisions)
               for h in selected.values()), "закрепления не подтверждены решениями")

    # B07: текущий контракт лимита до исключения. Не меняем алгоритм.
    query = "select_history_pairs"
    first, second = raw(index, query, 1), raw(index, query, 2)
    verify_hits(index,spec,first)
    verify_hits(index,spec,second)
    hits = second.hits
    require(len(hits) == 2 and first.hits == hits[:1], "выдача B07")
    except_ids = [hits[0].id]
    one = preview(client, query, spec, search_limit=1, search_exclude=except_ids)
    two = preview(client, query, spec, search_limit=2, search_exclude=except_ids)
    audit_plan(one,first.hits,spec,query,limit=1,excluded=except_ids)
    audit_plan(two,hits,spec,query,limit=2,excluded=except_ids)
    first_count = sum(d.included for d in one.search.decisions)
    has_second = any(d.chunk_id == hits[1].id and d.included for d in two.search.decisions)
    require(first_count == 0 and has_second, "действительный результат B07")

    # Точный порог обязательной инструкции, файла, задачи и закрепления.
    file = base / "corpus" / "src/llm_client/context_manager.py"
    query = "Контроль обязательного набора"
    args = dict(files=[file], search_pin=[selected["profile"].id], search_limit=1,
                include_history=False, search_all_sessions=False)
    # Обязательное ядро без автоматических кандидатов, исключаем известный top-1.
    auto = index.search(PID, query, session_id=ACTIVE, assistant_only=True,
                        include_history=False, pinned=[selected["profile"].id], limit=1)
    excluded = [h.id for h in auto.hits if h.id != selected["profile"].id]
    args["search_exclude"] = excluded
    def required():
        return client.ask(query, project_id=PID, session_id=ACTIVE, dry_run=True, search=True, **args)
    verify_hits(index,spec,auto)
    check_args = dict(limit=1, manual=["src/llm_client/context_manager.py"], pins=args["search_pin"],
                      excluded=excluded, include_history=False, all_sessions=False)
    precise = audit_plan(required(),auto.hits,spec,query,**check_args)
    set_budget(base, spec, precise)
    at_limit = required()
    require(audit_plan(at_limit,auto.hits,spec,query,budget=precise,**check_args) == precise
            and at_limit.remaining_tokens == 0, "точное заполнение обязательным набором")
    short_budget = precise-7
    set_budget(base, spec, short_budget)
    try:
        # Не только preview: реальный путь run обязан отказаться до провайдера.
        client.ask(query, project_id=PID, session_id=ACTIVE, search=True, **args)
    except ValueError as exc:
        overflow = precise-short_budget
        require(f"Превышение ≈{overflow:,} токенов." in str(exc)
                and f"≈{precise:,} токенов > бюджета {short_budget:,}." in str(exc), "граница отказа")
    else:
        raise AssertionError("Обязательный набор превысил бюджет")
    finally:
        set_budget(base, spec, spec["prompt_budget"])
    return dict(targeted_pinned_evidence=len(selected), pinned_estimated_tokens=pin_tokens,
                b07_limit1_included=first_count, b07_limit2_second=has_second,
                mandatory_tokens=precise, insufficient_budget=short_budget, overflow=overflow)


def summarize(rows):
    require(bool(rows) and len({(r["mode"], r["case"], r["variant"]) for r in rows}) == len(rows),
            "пустая выборка или повтор комбинации условий")
    for row in rows:
        ranks = row["evidence_ranks"]
        require(row["case"] in CASE_IDS and row["mode"] in ("fts", "no_fts") and
                row["variant"] in ("ru", "exact") and len(ranks) == row["evidence_total"]
                and ranks.keys() == row["delivered"].keys(), "некорректная строка отчёта")
        require(0 <= row["relevant_top20"] <= row["candidates"] == min(row["full_matches"], KS[-1])
                and row["recall_counts"] == {
                    str(k):sum(rank is not None and 1 <= rank <= k for rank in ranks.values()) for k in KS
                }, "несогласованные показатели top20")
    results = {}
    for mode in ("fts", "no_fts"):
        for variant in ("ru", "exact"):
            group = [r for r in rows if r["mode"] == mode and r["variant"] == variant]
            if not group:
                continue
            total = sum(r["evidence_total"] for r in group)
            reasons = {}
            for r in group:
                for reason in r["delivered"].values():
                    reasons[reason] = reasons.get(reason, 0) + 1
            results[f"{mode}/{variant}"] = dict(tasks=len(group), evidence_total=total,
                recall_counts={str(k):sum(r["recall_counts"][str(k)] for r in group) for k in KS},
                complete_top20=sum(r["recall_counts"]["20"] == r["evidence_total"] for r in group),
                delivered=reasons.get("delivered", 0), complete_context=sum(
                    all(v == "delivered" for v in r["delivered"].values()) for r in group),
                reasons=reasons,
                precision_top20=round(sum(r["relevant_top20"] for r in group) / max(1, sum(r["candidates"] for r in group)), 6),
                mean_reciprocal_rank=round(sum(1/min((rank for rank in r["evidence_ranks"].values() if rank is not None and rank <= 20), default=float("inf")) for r in group)/len(group), 6),
                search_median_of_query_medians_ms=round(median(r["search"]["median_ms"] for r in group),2),
                preview_median_of_query_medians_ms=round(median(r["preview"]["median_ms"] for r in group),2))
    return results


def run_benchmark(repeats=3, *, case_ids=None, run_controls=True):
    require(type(repeats) is int and repeats >= 1, "число измерений должно быть положительным целым")
    require(type(run_controls) is bool, "флаг контрольных проверок")
    if case_ids is not None:
        require(isinstance(case_ids,(list,tuple,set,frozenset)) and bool(case_ids)
                and all(type(i) is str and i in CASE_IDS for i in case_ids)
                and len(set(case_ids)) == len(case_ids), "фильтр задач")
    spec, snapshot_hash = read_snapshot(FIXTURE)
    with offline(), tempfile.TemporaryDirectory(prefix="llmc_rag070_") as folder:
        from llm_client import LLMClient, SearchIndex
        base = Path(folder)
        corpus = setup(base, spec)
        rows = []
        checks = {}
        with LLMClient(base, database=base/"bench.sqlite3", provider_factory=forbid_provider) as client, \
             SearchIndex(base/"bench.sqlite3", base_dir=base) as index:
            native = raw(index, "select_history_pairs", 1).fts_available
            for mode in ("fts", "no_fts"):
                if mode == "fts" and not native:
                    continue
                with no_fts() if mode == "no_fts" else nullcontext():
                    for case in spec["cases"]:
                        if case_ids is not None and case["id"] not in case_ids:
                            continue
                        for variant in ("ru", "exact"):
                            row = measure(index, client, spec, case, variant, repeats)
                            require(row["fts"] == (mode == "fts"), "ошибочная ветвь FTS5")
                            row["mode"] = mode
                            rows.append(row)
                    if run_controls:
                        checks[mode] = controls(index, client, spec, base)
            # Предпросмотры и отказ по обязательному бюджету не создают запросов.
            import sqlalchemy as sa
            from llm_client.storage import models as m
            with index.factory() as db:
                require(db.scalar(sa.select(sa.func.count()).select_from(m.LLMRequest)) == 0, "создан запрос к модели")
                require(db.scalar(sa.select(sa.func.count()).select_from(m.Message)) == 2 * (len(spec["active_history"]) + len(spec["past_history"])), "изменена синтетическая история")
        # Отделяем выпадение при отключённом FTS от неранжируемых в обоих режимах.
        full = {(r["case"],r["variant"]):r["evidence_ranks"] for r in rows if r["mode"] == "fts"}
        for row in rows:
            if row["mode"] != "no_fts" or (row["case"],row["variant"]) not in full:
                continue
            for key, reason in row["delivered"].items():
                if reason == "not_ranked" and full[(row["case"],row["variant"])][key] is not None:
                    row["delivered"][key] = "fts_missing"
        from llm_client import preparation, retrieval, search_index
        from llm_client.context import builder
        from llm_client.storage.entities import SearchPlan
        code = {m.__name__: digest(Path(m.__file__).read_text("utf-8"))
                for m in (builder,preparation,retrieval,search_index)}
        return dict(version=spec["version"], fixture_sha256=snapshot_hash,
                    canonical_sha256=CANONICAL, verifier_version=VERIFIER_VERSION,
                    algorithms=dict(split=search_index.SPLIT_VERSION,
                                    selection=SearchPlan.__dataclass_fields__["version"].default,
                                    builder=preparation.BUILDER_VERSION, source_sha256=code),
                    dependencies={n:version(n) for n in ("llm-client","tiktoken","SQLAlchemy","alembic")},
                    python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                    platform=platform.system(), native_fts=native, repeats=repeats,
                    budget=spec["prompt_budget"], reserve=spec["output_reserve"],
                    safety=spec["safety"], limit=spec["limit"], corpus=corpus,
                    summary=summarize(rows), runs=rows, controls=checks)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Сохранить JSON в указанный файл")
    args = parser.parse_args()
    output = json.dumps(run_benchmark(args.repeats), ensure_ascii=False, indent=2)+"\n"
    if args.output:
        # Не перезаписываем существующие результаты.
        with args.output.open("x", encoding="utf-8") as file:
            file.write(output)
    print(output)

