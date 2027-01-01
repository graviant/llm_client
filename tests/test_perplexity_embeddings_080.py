"""Нативный формат Perplexity. Только синтетические векторы, без сети."""
import base64
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import MagicMock, Mock

from alembic import command
from alembic.config import Config
import pytest
from typer.testing import CliRunner
import yaml

from llm_client import LLMClient, SearchIndex, cli, embeddings as e, search_index
from llm_client.settings.profiles import MODELS_YAML

MODEL = "pplx-embed-v2-context-0.6b"
KEY = "LLMC_PPLX_SYNTHETIC"
URL = "https://api.perplexity.ai/v1/embeddings"
RAW = bytes([128, 255, 0, 1, 127]) + bytes(1019)


def row(i=0, raw=RAW):
    return {"index": i, "embedding": base64.b64encode(raw).decode("ascii")}


@pytest.fixture
def profile(monkeypatch):
    monkeypatch.setenv(KEY, "synthetic-value-for-offline-tests")
    return e.EmbeddingProfile("p", "perplexity", MODEL, URL.removesuffix("/embeddings"), 1024,
                              api_key_env=KEY, allow_external_embeddings=True)


def test_bundled_opt_in(tmp_path):
    assert MODEL in e.list_embedding_profiles()
    with pytest.raises(e.EmbeddingError, match="allow_external_embeddings"):
        e.load_embedding_profile(MODEL)
    cfg = yaml.safe_load(MODELS_YAML.read_bytes())
    cfg["embedding_profiles"][MODEL]["allow_external_embeddings"] = True
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf8")
    loaded = e.load_embedding_profile(MODEL, path)
    assert loaded.model == MODEL and loaded.dimension == 1024 and loaded._configured
    assert loaded.api_key_env == "PERPLEXITY_API_KEY"
    assert isinstance(e.create_embedding_provider(loaded), e.PerplexityEmbeddingProvider)


@pytest.mark.parametrize("fields", [
    {"allow_external_embeddings": False}, {"api_key_env": None},
    {"model": "perplexity/glm-5.3-flash"}, {"dimension": 768}, {"send_dimensions": True},
    {"base_url": "https://example.invalid/v1"}, {"base_url": "http://localhost/v1"},
    {"base_url": "https://api.perplexity.ai/orchestrator/v1"}, {"batch_size": 513},
])
def test_refuse_before_send(profile, fields):
    send = Mock()
    with pytest.raises(e.EmbeddingError):
        e.create_embedding_provider(replace(profile, **fields), transport=send).embed_query("поиск")
    send.assert_not_called()


def test_missing_key_and_secret_input(profile, monkeypatch):
    send = Mock()
    provider = e.create_embedding_provider(profile, transport=send)
    with pytest.raises(e.EmbeddingError):
        provider.embed_queries(["запрос", "synthetic-value-for-offline-tests"])
    monkeypatch.delenv(KEY)
    with pytest.raises(e.EmbeddingError):
        provider.embed_query("поиск")
    send.assert_not_called()


def test_batch_roles_order_space(profile):
    calls = []

    def send(url, headers, payload, timeout):
        assert url == URL and timeout == 30
        assert headers["Authorization"] == "Bearer synthetic-value-for-offline-tests"
        assert payload["model"] == MODEL and payload["encoding_format"] == "base64_int8"
        assert set(payload) == {"model", "input", "input_type", "encoding_format"}
        calls.append((payload["input_type"], payload["input"]))
        return {"model": MODEL, "data": [row(i, bytes([int(v)]) + bytes(1023))
                                         for i, v in reversed(list(enumerate(payload["input"])))]}

    provider = e.create_embedding_provider(replace(profile, batch_size=2), transport=send)
    assert [v[0] for v in provider.embed_documents(["1", "2", "3"])] == [1, 2, 3]
    assert [v[0] for v in provider.embed_queries(["4", "5"])] == [4, 5]
    assert provider.embed_query("6")[0] == 6
    assert provider.embed_documents([]) == provider.embed_queries([]) == []
    assert calls == [("document", ["1", "2"]), ("document", ["3"]),
                     ("query", ["4", "5"]), ("query", ["6"])]
    assert profile.space_id == provider.profile.space_id
    assert profile.space_id != replace(profile, provider="openai_compat").space_id


def test_native_http_signed_bytes(profile, monkeypatch):
    conn = MagicMock()
    response = conn.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.read.return_value = json.dumps({"model": MODEL, "data": [row()]}).encode()
    tls = Mock(return_value=conn)
    monkeypatch.setattr(e, "HTTPSConnection", tls)
    vector = e.create_embedding_provider(profile).embed_query("поиск")
    tls.assert_called_once_with("api.perplexity.ai", None, timeout=30)
    method, path, body, headers = conn.request.call_args.args
    assert (method, path) == ("POST", "/v1/embeddings")
    assert json.loads(body)["input_type"] == "query" and "Authorization" in headers
    assert len(vector) == 1024 and vector[:5] == [-128., -1., 0., 1., 127.]
    assert all(type(x) is float for x in vector)
    conn.close.assert_called_once()


@pytest.mark.parametrize("bad", [
    None, [0, 1], "not-base64", "!" * 1368, "ъ" * 1368, row(raw=bytes(1024))["embedding"],
    row(raw=RAW + b"x")["embedding"], row(raw=RAW[:-1])["embedding"],
    row()["embedding"][:-3] + "B==",
])
def test_bad_base64_or_vector(profile, bad):
    send = Mock(return_value={"model": MODEL, "data": [{"index": 0, "embedding": bad}]})
    with pytest.raises(e.EmbeddingError):
        e.create_embedding_provider(profile, transport=send).embed_query("поиск")
    send.assert_called_once()


@pytest.mark.parametrize("result", [
    {}, {"model": "other", "data": [row(), row(1)]}, {"model": MODEL, "data": [row()]},
    {"model": MODEL, "data": [row(), row()]}, {"model": MODEL, "data": [row(), None]},
    {"model": MODEL, "data": [row(), row(True)]}, {"model": MODEL, "data": [row(), row(2)]},
    {"model": MODEL, "data": [row(), row(-1)]}, {"model": MODEL, "error": "private"},
])
def test_reject_incomplete_batch(profile, result):
    send = Mock(return_value=result)
    with pytest.raises(e.EmbeddingError) as exc:
        e.create_embedding_provider(profile, transport=send).embed_documents(["а", "б"])
    assert "private" not in str(exc.value)
    send.assert_called_once()


def test_cli_index_and_search_native_provider(tmp_path, config, context, monkeypatch):
    db = tmp_path / "semantic.sqlite3"
    cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"), ini_section="semantic")
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, "head")
    data = yaml.safe_load(config.read_bytes())
    settings = yaml.safe_load(MODELS_YAML.read_bytes())["embedding_profiles"][MODEL]
    settings.update(allow_external_embeddings=True, api_key_env=KEY)
    data["embedding_profiles"] = {MODEL: settings}
    config.write_text(yaml.safe_dump(data), encoding="utf8")
    monkeypatch.setenv(KEY, "synthetic-value-for-offline-tests")
    folder = tmp_path / "corpus"
    folder.mkdir()
    (folder / "one.md").write_text("резервная копия", encoding="utf8")
    with LLMClient(tmp_path, database=db) as client:
        pid = client.register_project(folder).id

    class TempIndex(SearchIndex):
        def __init__(self, path):
            super().__init__(path, base_dir=tmp_path)

    calls = []

    def send(url, headers, data, timeout):
        assert url == URL and len(data["input"]) == 1
        calls.append(data["input_type"])
        return {"model": MODEL, "data": [row()]}

    monkeypatch.setattr(search_index, "SearchIndex", TempIndex)
    monkeypatch.setattr(e, "_post", send)
    args = ["--database", str(db), "--project-id", str(pid), "--embedding-profile", MODEL]
    runner = CliRunner()
    for _ in range(2):
        result = runner.invoke(cli.app, ["search-index", *args])
        assert result.exit_code == 0, result.output
    result = runner.invoke(cli.app, ["search", "бэкап", "--search-mode", "semantic", *args])
    assert result.exit_code == 0 and "one.md" in result.output, result.output
    assert calls == ["document", "query"]
