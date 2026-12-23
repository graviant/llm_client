"""Проверки тарифов и стоимости без сетевых вызовов."""
import json
from dataclasses import replace
from datetime import date
from decimal import localcontext
from pathlib import Path

import pytest

from llm_client import Tariff, calculate_cost, format_cost
from llm_client.file_policy import FilePolicy
from llm_client.pricing import load_tariff
from llm_client.providers.base import ChatResult, Usage
from llm_client.settings.profiles import load_profile


RATE = Tariff("test", "test-cloud", "2025-01-01", "https://example.invalid/prices", "0.15", "0.50", "0.03")


@pytest.mark.parametrize("usage, expected", [
    (Usage(19, 46, 65, 45, 0), 25850),
    (Usage(20, 14, 34, 8, 0), 10000),
    (Usage(100, 10, cached=40), 15200),
    (Usage(100, 0, cached=100), 3000),
    (Usage(0, 0, 0), 0),
    (Usage(0, 1), 500),
    (Usage(1, 1), None),
    (Usage(1, 1, cached=2), None),
    (Usage(1, 1, cached=-1), None),
    (Usage(total=12), None),
    (Usage(prompt=3), None),
    (Usage(completion=4), None),
    (Usage(), None),
])
def test_cached_cost(usage, expected):
    assert calculate_cost(usage, RATE) == expected
    assert calculate_cost(usage, None) is None


def test_free_distinct_from_unknown():
    free = replace(RATE, input="0", output="0", cached_input=None)
    assert calculate_cost(Usage(120, 45), free) == 0
    assert calculate_cost(Usage(), free) is None
    assert format_cost(None) == "нет данных"
    assert format_cost(0) == "0.000000000 USD"
    assert format_cost(1000000001) == "1.000000001 USD"


def test_round_once_and_preserve_decimal_precision():
    tiny = replace(RATE, input="0.00025", output="0.00025", cached_input=None)
    with localcontext() as ctx:
        ctx.prec = 3
        assert calculate_cost(Usage(1, 1), tiny) == 1
        assert calculate_cost(Usage(1, 0), tiny) == 0
        assert calculate_cost(Usage(1, 0), replace(tiny, input="0.000499999999999999")) == 0
        assert calculate_cost(Usage(1, 0), replace(tiny, input="0.000500000000000001")) == 1
        assert calculate_cost(Usage(2**62, 1, cached=0), RATE) is None


def test_cached_stream_details():
    usage = Usage.from_api({"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}})
    assert usage.cached == 0
    usage.update_from_api({"prompt_tokens_details": {"cached_tokens": 4}})
    usage.update_from_api({"completion_tokens": 10, "completion_tokens_details": {"reasoning_tokens": 9}})
    assert usage.cached == 4 and calculate_cost(usage, RATE) == 6020


def test_project_pricing(monkeypatch):
    from llm_client.settings import profiles
    monkeypatch.setattr(profiles, "load_dotenv", lambda *args, **kwargs: None)
    path = Path(__file__).resolve().parents[1] / "config/pricing.yaml"
    p = load_profile("pplx-glm")
    tariff = load_tariff(path, p, FilePolicy(), on_date=date(2026, 12, 22))
    assert tariff.provider == "perplexity"
    assert calculate_cost(Usage(100, 10, cached=40), tariff) == 15200
    assert load_tariff(path, replace(p, base_url="https://another.invalid"), FilePolicy()) is None


def entry(day, price):
    return f"""  - provider: example
    base_url: https://example.invalid/v1
    model: test-cloud
    effective_from: {day}
    source: https://example.invalid/prices
    input: {price}
    output: 0.50
"""


def test_versions_and_identity(config):
    path = config.with_name("pricing.yaml")
    profile = load_profile(path=config)
    policy = FilePolicy()
    assert load_tariff(path, profile, policy) is None
    path.write_text("rates:\n" + entry("2025-02-01", "0.123456789012345678")
                    + entry("2025-01-01", "0.15"), encoding="utf-8")
    assert load_tariff(path, profile, policy, on_date=date(2024, 12, 31)) is None
    assert load_tariff(path, profile, policy, on_date=date(2025, 1, 1)).input == "0.15"
    assert load_tariff(path, profile, policy, on_date=date(2025, 2, 1)).input == "0.123456789012345678"
    assert load_tariff(path, replace(profile, model="other"), policy) is None
    assert load_tariff(path, replace(profile, base_url="https://example.invalid/v2"), policy) is None


@pytest.mark.parametrize("bad", [
    entry("2025-01-01", "-1"), entry("2025-01-01", ".nan"), entry("2025-02-30", "1"),
    entry("2025-01-01", "1") * 2, entry("2025-01-01", "1").replace("prices", "prices?key=private-marker"),
    entry("2025-01-01", "1").replace("provider:", "private-marker:"), "  - [private-marker",
    entry("2025-01-01", "1") + "    input: 2\n",
])
def test_invalid_tariff_safe_error(config, run_client, bad):
    config.with_name("pricing.yaml").write_text("rates:\n" + bad, encoding="utf-8")
    with pytest.raises(ValueError, match="pricing.yaml") as caught:
        run_client.client.ask()
    assert "private-marker" not in str(caught.value)
    run_client.factory.assert_not_called()


def test_json_and_cli(config, run_client, capsys):
    config.with_name("pricing.yaml").write_text("rates:\n" + entry("2025-01-01", "0.15"), encoding="utf-8")
    run_client.chat.return_value = ChatResult("Ответ", "stop", Usage(10, 4, 14, 3))
    run_client("--dry-run")
    assert "[cost]" not in capsys.readouterr().out
    run_client()
    assert "[cost] 0.000003500 USD" in capsys.readouterr().out
    saved = json.loads(Path("sessions/session.json").read_text("utf-8"))
    row = saved["messages"][-1]
    assert saved["version"] == 2 and row["cost_usd_nano"] == 3500
    assert row["tariff"]["input"] == "0.15"
    assert row["usage"] == {"prompt": 10, "completion": 4, "total": 14}
    assert "0.000003500 USD" in next(Path("outputs").glob("*.md")).read_text("utf-8")
