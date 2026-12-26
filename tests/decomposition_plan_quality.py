"""Автономный измеритель формальной полноты ответа локальной модели.

Стенд не вызывает модель, не открывает БД и не читает данные реального проекта.
Полученный отдельно ответ модели можно оценить одной и той же разметкой.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from llm_client.decomposition import DecompositionPlan, PlanError, _json, _read


REQUIREMENTS = {"requirements": [
    {"id": "R1", "text": "Расчёт удваивает допустимое число",
     "conditions": [{"subject": "result.multiplier", "operator": "eq", "value": 2}]},
    {"id": "R2", "text": "Отклонить отрицательный аргумент",
     "conditions": [{"subject": "input.accept_negative", "operator": "eq", "value": False}]},
    {"id": "R3", "text": "Добавить проверки расчёта положительного числа, нуля и отрицательного аргумента"},
]}


def prompt():
    """Один фиксированный публичный запрос, без исходников пользователя."""
    return ("Искусственный проект: calculator.py вызывает validator.py, checks.py проверяет оба. "
            "Разбей задачу по независимым требованиям и зависимостям. Не исполняй код.\n"
            + json.dumps(REQUIREMENTS, ensure_ascii=False)
            + '\nВерни только JSON {"subtasks":[{"id":"S1","task":"описание",'
              '"requirements":["R1"],"depends_on":[],"conditions":[]}]}. '
              "Все требования должны иметь ровно одного владельца, зависимости не образуют циклов; "
              "явные условия не должны противоречить требованиям. Не добавляй посторонние требования.")


def score(text):
    """Точное покрытие ID оценивается отдельно от валидности всего плана."""
    known = {row["id"] for row in REQUIREMENTS["requirements"]}
    report = {"required": len(known), "exactly_once": None, "missing": None,
              "duplicate": None, "unknown_references": None, "valid": False, "validation_code": None}
    try:
        value = _json(text)
    except PlanError as exc:
        return {**report, "validation_code": exc.code}
    if type(value) is dict and type(value.get("subtasks")) is list:
        counts = Counter(ref for step in value["subtasks"]
                         if type(step) is dict and type(step.get("requirements")) is list
                         for ref in step["requirements"] if type(ref) is str)
        report.update(exactly_once=sum(counts[r] == 1 for r in known),
                      missing=sum(counts[r] == 0 for r in known),
                      duplicate=sum(counts[r] > 1 for r in known),
                      unknown_references=sum(n for r, n in counts.items() if r not in known))
    try:
        DecompositionPlan.from_mapping(REQUIREMENTS, value)
    except PlanError as exc:
        report["validation_code"] = exc.code
    else:
        report["valid"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description="Стенд полноты учебного плана (без модели и сети)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt", action="store_true", help="Показать фиксированный учебный запрос")
    group.add_argument("--score", type=Path, help="Оценить сохранённый ответ локальной модели")
    args = parser.parse_args()
    if args.prompt:
        print(prompt())
        return 0
    try:
        result = score(_read(args.score))
    except PlanError as exc:
        print(str(exc))
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
