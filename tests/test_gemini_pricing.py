from dataclasses import replace
from datetime import date
from pathlib import Path
import pytest
from llm_client import Tariff, calculate_cost
from llm_client.pricing import calculate_cost_details, load_tariff
from llm_client.providers.base import Usage
from llm_client.file_policy import FilePolicy
from llm_client.settings.profiles import load_profile

RATE=Tariff("gemini","gemini-helium","2026-12-24","https://aistudio.google.com/docs/pricing","1.50","7.50")


def test_g09_reasoning_charged_once():
    native=Usage.from_native({"promptTokenCount":100000,"candidatesTokenCount":5000,"thoughtsTokenCount":15000,
                              "toolUsePromptTokenCount":0,"totalTokenCount":120000})
    compat=Usage.from_api({"prompt_tokens":100000,"completion_tokens":20000,"total_tokens":120000,
                           "completion_tokens_details":{"reasoning_tokens":15000}})
    assert calculate_cost(native,RATE)==calculate_cost(compat,RATE)==300000000


def test_g10_unknown_cost_reasons_and_cache_and_tools():
    rate=replace(RATE,cached_input="0.075")
    native=Usage.from_native({"promptTokenCount":100,"candidatesTokenCount":5,"thoughtsTokenCount":15,
                              "cachedContentTokenCount":50,"toolUsePromptTokenCount":0,"totalTokenCount":120})
    assert calculate_cost(native,rate)==228750
    assert calculate_cost(native,replace(rate,input="0",output="0",cached_input="0"))==0
    assert calculate_cost_details(native,None).reason=="unknown_tariff"
    assert calculate_cost_details(Usage.from_api({"prompt_tokens":49,"completion_tokens":3,"total_tokens":128}),RATE).reason=="unattributed_tokens"
    assert calculate_cost_details(Usage.from_native({"promptTokenCount":10,"candidatesTokenCount":5}),RATE).reason=="incomplete_usage"
    assert calculate_cost_details(Usage.from_native({"promptTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":0,
                                                      "totalTokenCount":15}),rate).reason=="unknown_cache"
    tool=Usage.from_native({"promptTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":0,"toolUsePromptTokenCount":3,"totalTokenCount":18})
    assert calculate_cost_details(tool,RATE).reason=="unknown_tool_rate"
    assert calculate_cost(tool,replace(RATE,tool_input="1.50"))==57000
    assert calculate_cost(Usage(1,1),replace(RATE,input="0.00025",output="0.00025"))==1
    assert calculate_cost_details(Usage(5,5,4),RATE).reason=="inconsistent_usage"


def test_explicit_helium_tier_not_inferred(monkeypatch):
    from llm_client.settings import profiles
    monkeypatch.setattr(profiles,"load_dotenv",lambda *a,**kw:None)
    root=Path(__file__).resolve().parents[1]
    path=root/"config/pricing.yaml"
    profile=load_profile("helium-native-small")
    when=date(2026,12,24)
    assert load_tariff(path,profile,FilePolicy(),on_date=when) is None
    paid=load_tariff(path,replace(profile,tariff_tier="standard_paid"),FilePolicy(),on_date=when)
    free=load_tariff(path,replace(profile,tariff_tier="standard_free"),FilePolicy(),on_date=when)
    assert paid.input=="1.50" and paid.output=="7.50" and paid.cached_input=="0.075"
    assert free.input==free.output==free.cached_input=="0"


@pytest.mark.parametrize("provider", ["gemini", "google", "google-alias"])
def test_g10_public_pricing_uses_explicit_gemini_tariff_for_compat_usage(provider):
    usage=Usage.from_api({"prompt_tokens":49,"completion_tokens":3,
                          "prompt_tokens_details":{"cached_tokens":0}})
    rate=replace(RATE,provider=provider)
    assert calculate_cost_details(usage,rate).reason=="incomplete_usage"
    assert calculate_cost(usage,rate) is None
    assert calculate_cost(Usage(1,1),rate)==9000
