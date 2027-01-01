"""P02: строгая проверка до открытия файла и повторный разбор без сети."""
import json

import pytest

from provider_harness_081 import DATASET, messages, record, replay, synthetic
from rag_fixture import offline


@pytest.mark.parametrize("case", ["success", "length", "missing", "error"])
def test_roundtrip(tmp_path, case):
    raw, expected = synthetic(case)
    path = tmp_path / "fixture.json"
    calls = []
    with offline():
        record(path, case, raw, allowed=True)
        assert json.loads(path.read_text("ascii")) == {
            "dataset": DATASET, "profile": "free-081", "case": case,
            "response": raw, "expected": expected,
        }
        assert replay(path, calls) == expected
    assert calls == [("free-081", messages())]


@pytest.mark.parametrize("field", [
    "headers", "api_key", "messages", "file", "content", "finish_reason", "usage", "error",
])
def test_reject_non_synthetic_before_write(tmp_path, field):
    path = tmp_path / "fixture.json"
    marker = "private-control-value"
    raw, _ = synthetic("error" if field == "error" else "success")
    if field == "content":
        raw["choices"][0]["message"][field] = marker
    elif field == "finish_reason":
        raw["choices"][0][field] = marker
    elif field == "usage":
        raw["usage"]["total_tokens"] = marker
    else:
        raw[field] = {"Authorization": marker} if field == "headers" else marker
    with pytest.raises(ValueError) as error:
        record(path, "error" if field == "error" else "success", raw, allowed=True)
    assert marker not in str(error.value)
    assert not list(tmp_path.iterdir())


def test_record_consent_and_tampered_expectation(tmp_path):
    path = tmp_path / "fixture.json"
    raw, _ = synthetic("success")
    with pytest.raises(PermissionError):
        record(path, "success", raw)
    assert not path.exists()
    record(path, "success", raw, allowed=True)
    path.write_text(path.read_text("ascii").replace('"OK"', '"ERROR"'), encoding="ascii")
    calls = []
    with pytest.raises(ValueError):
        replay(path, calls)
    assert not calls
