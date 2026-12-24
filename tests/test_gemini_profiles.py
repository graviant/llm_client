from pathlib import Path
from dataclasses import replace
from io import BytesIO
import json
import pytest
from typer.testing import CliRunner

from llm_client import cli, run_cli
from llm_client.providers.gemini_native import GeminiProvider, NativeResponse
from llm_client.providers.registry import generation_parameters
from llm_client.settings.profiles import load_profile, list_profiles


@pytest.mark.parametrize("size,usable,reserve",[("small",32768,8192),("medium",131072,16384),
    ("large",262144,32768),("xl",524288,65536),("full",1048576,65536)])
def test_g07_profiles_and_cli(config, run_client, monkeypatch, size, usable, reserve):
    original=Path(__file__).resolve().parents[1]/"config/models.yaml"
    config.write_text(original.read_text(encoding="utf-8"),encoding="utf-8")
    old=load_profile(f"helium-{size}",config)
    name=f"helium-native-{size}"
    native=load_profile(name,config)
    assert list_profiles(config)[0]=="pplx-glm"
    assert old.provider=="openai_compat" and old.base_url.endswith("/openai/")
    assert native.provider=="gemini_native" and native.base_url=="https://generativelanguage.googleapis.com/v1beta"
    assert native.model==old.model=="gemini-helium" and native.api_key_env==old.api_key_env
    assert (native.usable_context,native.max_output,native.context_window)==(usable,reserve,1048576)
    assert native.max_output_limit==65536 and native.prompt_budget==usable-reserve
    plan=run_client.client.ask(model=name,dry_run=True)
    assert plan.model==native.model and plan.base_url==native.base_url and plan.max_output==reserve
    for context,window in (("16k",16384),("32k",32768)):
        plan=run_client.client.ask(model=name,context=context,dry_run=True)
        assert (plan.usable_context,plan.max_output,plan.prompt_budget)==(window,8192,window-8192)
    monkeypatch.setattr(run_cli,"LLMClient",lambda **kw:run_client.client)
    result=CliRunner().invoke(cli.app,["run","--model",name,"--context","16k","--dry-run"])
    assert result.exit_code==0 and name in result.output
    run_client.factory.assert_not_called()
    assert not Path("sessions").exists()
    assert generation_parameters(native,False,{"reasoning_effort":"xhigh","max_tokens":100})=={"reasoning_effort":"xhigh","max_tokens":100}
    for params in ({"reasoning_effort":"none"},{"temperature":0.5},{"thinking_budget":12},{"max_tokens":reserve+1}):
        with pytest.raises(ValueError): generation_parameters(native,False,params)


def test_g08_budget_history_prompt_and_explicit_count(config,run_client,monkeypatch):
    original=Path(__file__).resolve().parents[1]/"config/models.yaml"
    config.write_text(original.read_text(encoding="utf-8"),encoding="utf-8")
    # В фикстуре один символ на токен, коэффициент запаса 1.
    raw=config.read_text(encoding="utf-8").replace("tokenizer_safety: 1.35","tokenizer_safety: 1.0")
    config.write_text(raw,encoding="utf-8")
    p=load_profile("helium-native-small",config,context="16k")
    instruction=Path("prompts/analyst.md").read_text(encoding="utf-8").strip()
    task="x"*(p.prompt_budget-len(instruction))
    plan=run_client.client.ask(model=p.name,context="16k",task=task,dry_run=True)
    assert plan.estimated_tokens==p.prompt_budget
    with pytest.raises(ValueError): run_client.client.ask(model=p.name,context="16k",task=task+"x",dry_run=True)
    Path("prompts/reviewer.md").write_text("reviewer",encoding="utf-8")
    run_client.client.ask(model=p.name,task="first")
    run_client.client.ask(model=p.name,prompt="reviewer",task="second")
    final=run_client.client.ask(model=p.name,prompt="analyst",task=task,context="16k",dry_run=True)
    assert final.history_pairs_included==0 and final.history_pairs_skipped==2
    assert final.messages[0]["content"]==instruction
    assert run_client.factory.call_count==2
    calls=[]
    monkeypatch.setenv("GEMINI_API_KEY","synthetic")
    def transport(req,timeout):
        calls.append(req)
        return NativeResponse(200,BytesIO(b'{"totalTokens":49}'))
    provider=GeminiProvider(p,transport=transport)
    assert provider.count_tokens(final.messages)==49 and len(calls)==1
    assert calls[0].full_url.endswith(":countTokens")
    assert json.loads(calls[0].data)["generateContentRequest"]["systemInstruction"]["parts"][0]["text"]==instruction
