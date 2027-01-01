"""Контракты провайдеров на искусственных данных, без подключения к серверам."""
from dataclasses import replace
import json
from unittest.mock import Mock

import pytest

from llm_client import embeddings as e
from llm_client.file_policy import FileBlocked, FilePolicy
from llm_client.settings.profiles import index_key_env, list_profiles


@pytest.fixture
def local():
    return e.EmbeddingProfile("lab", "openai_compat", "mini", "http://localhost:8080/v1", 2)


def test_legacy_and_explicit_profile(tmp_path):
    config = tmp_path / "models.yaml"
    config.write_text("profiles: {test: {}}\n", encoding="utf8")
    assert e.list_embedding_profiles(config) == []
    with pytest.raises(e.EmbeddingError):
        e.load_embedding_profile("test", config)
    config.write_text(json.dumps({"profiles": {"test": {}}, "embedding_profiles": {
        "abc": dict(model="tiny", provider="openai_compat", base_url="http://localhost:11434/v1",
                    dimension=12, revision="r2")}}), encoding="utf8")
    assert list_profiles(config) == (None, ["test"])
    assert e.list_embedding_profiles(config) == ["abc"]
    profile = e.load_embedding_profile("abc", config)
    assert profile.dimension == 12 and profile.revision == "r2"
    assert profile._configured and "_configured" not in repr(profile)
    assert profile.is_local and not profile.allow_external_embeddings


def test_key_policy_includes_embedding_keys(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    config = tmp_path / "config/models.yaml"
    config.write_text("profiles: {}\nembedding_profiles:\n  custom:\n    api_key_env: UNIT_VECTOR_KEY\n",
                      encoding="utf8")
    monkeypatch.setenv("UNIT_VECTOR_KEY", "synthetic-vector-test-value")
    policy = FilePolicy(index_key_env(tmp_path))
    with pytest.raises(FileBlocked):
        policy.check_text("synthetic-vector-test-value", "пример")


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
def test_local(local, host):
    profile = replace(local, base_url=f"http://{host}:9999")
    assert profile.is_local
    assert e.create_embedding_provider(profile).profile == profile


@pytest.mark.parametrize("url", [
    "https://localhost.example.invalid/v1", "https://127.0.0.1.example.invalid",
    "https://api.example.invalid", "http://192.168.1.1/v1", "http://localhost./",
    "https://localhost@api.example.invalid", "http://127.0.0.1:99999/v1",
    "http://localhost/?key=abc", "file:///tmp", "http://[::1]evil",
    "https://example.invalid#localhost", "http://localhost\\@example.invalid/",
    "http://localhost:0", "http://localhost\n", "http://localhost:80/../x",
])
def test_invalid_or_nonlocal_address_closed(local, url):
    with pytest.raises(e.EmbeddingError):
        e.create_embedding_provider(replace(local, base_url=url))


@pytest.mark.parametrize("field,value", [
    ("dimension", 0), ("dimension", True), ("dimension", 1.2), ("model", ""),
    ("provider", "typo"), ("batch_size", -1), ("revision", ""), ("timeout", 0),
    ("allow_external_embeddings", "false"), ("allow_external_embeddings", 1),
    ("api_key_env", "not a variable"), ("name", " "), ("dimension", 100000000),
])
def test_strict_profile(local, field, value):
    with pytest.raises(e.EmbeddingError):
        replace(local, **{field: value}).validate()


def test_space_id(local):
    assert local.space_id == replace(local, name="alias", timeout=45, batch_size=1,
                                     api_key_env="DIFFERENT_KEY").space_id
    variants = [local, replace(local, model="other"), replace(local, revision="2"),
                replace(local, dimension=3), replace(local, base_url="http://127.0.0.1:7777/v1"),
                replace(local, provider="gemini_native")]
    assert len({p.space_id for p in variants}) == len(variants)


def test_openai_preserves_order_and_batches(local):
    calls = []
    def send(url, headers, payload, timeout):
        calls.append((url, headers, payload, timeout))
        return {"data": [{"embedding": [int(t), 1], "index": i}
                         for i, t in reversed(list(enumerate(payload["input"])))]}
    provider = e.OpenAICompatEmbeddingProvider(replace(local, batch_size=2), transport=send)
    assert provider.embed_documents(["1", "2", "3"]) == [[1, 1], [2, 1], [3, 1]]
    assert provider.embed_query("4") == [4, 1]
    assert [c[2]["input"] for c in calls] == [["1", "2"], ["3"], ["4"]]
    assert all(c[0] == "http://localhost:8080/v1/embeddings" and c[2]["model"] == "mini"
               and "Authorization" not in c[1] for c in calls)


def test_cloud_requires_opt_in_and_separate_key(local, monkeypatch):
    cloud = replace(local, base_url="https://example.invalid/v1", api_key_env="UNIT_VECTOR_KEY")
    transport = Mock(return_value={"data": [{"index": 0, "embedding": [1, 2]}]})
    with pytest.raises(e.EmbeddingError):
        e.OpenAICompatEmbeddingProvider(cloud, transport=transport).embed_query("query")
    cloud = replace(cloud, allow_external_embeddings=True)
    monkeypatch.delenv("UNIT_VECTOR_KEY", raising=False)
    provider = e.OpenAICompatEmbeddingProvider(cloud, transport=transport)
    with pytest.raises(e.EmbeddingError):
        provider.embed_query("query")
    transport.assert_not_called()
    monkeypatch.setenv("UNIT_VECTOR_KEY", "unit-test-only")
    assert provider.embed_query("query") == [1, 2]
    assert transport.call_args.args[1]["Authorization"] == "Bearer unit-test-only"
    assert "unit-test-only" not in repr(provider)


def test_gemini_distinct_document_and_query(local, monkeypatch):
    profile = replace(local, provider="gemini_native", base_url="https://example.invalid/v1beta",
                      allow_external_embeddings=True, api_key_env="UNIT_VECTOR_KEY")
    monkeypatch.setenv("UNIT_VECTOR_KEY", "unit-test-only")
    send = Mock(return_value={"embedding": {"values": [0.25, 0.5]}})
    provider = e.GeminiNativeEmbeddingProvider(profile, transport=send)
    assert provider.embed_documents(["doc"]) == [[0.25, 0.5]]
    assert provider.embed_query("q") == [0.25, 0.5]
    assert [call.args[2]["taskType"] for call in send.call_args_list] == [
        "RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
    for call in send.call_args_list:
        url, headers, data, _ = call.args
        assert url == "https://example.invalid/v1beta/models/mini:embedContent"
        assert headers["x-goog-api-key"] == "unit-test-only"
        assert data["model"] == "models/mini" and data["outputDimensionality"] == 2
        assert "unit-test-only" not in json.dumps(data)


@pytest.mark.parametrize("value", [[0, 0], [0], [True, 1], ["1", 2], [float("nan"), 1],
                                    [float("inf"), 1], [1e200, 1], [1, 2, 3], None])
def test_invalid_vectors(local, value):
    send = Mock(return_value={"data": [{"index": 0, "embedding": value}]})
    with pytest.raises(e.EmbeddingError):
        e.OpenAICompatEmbeddingProvider(local, transport=send).embed_query("q")


@pytest.mark.parametrize("indices", [[0, 0], [0], [0, 2], [1, -1], [0, True]])
def test_invalid_result_mapping(local, indices):
    send = Mock(return_value={"data": [{"index": i, "embedding": [1, 2]} for i in indices]})
    with pytest.raises(e.EmbeddingError):
        e.OpenAICompatEmbeddingProvider(local, transport=send).embed_documents(["a", "b"])


def test_no_retry_no_cloud_no_sensitive_message(local):
    send = Mock(side_effect=TimeoutError("do not print request or key"))
    provider = e.OpenAICompatEmbeddingProvider(local, transport=send)
    with pytest.raises(e.EmbeddingError) as failure:
        provider.embed_query("synthetic text")
    assert "do not print" not in str(failure.value)
    assert send.call_count == 1 and send.call_args.args[0].startswith(local.base_url)


def test_input_rejected_before_any_request(local):
    send = Mock()
    provider = e.OpenAICompatEmbeddingProvider(replace(local, batch_size=1), transport=send)
    assert provider.embed_documents([]) == []
    for invalid in (["first", "sk-" + "z" * 36], [""], "not a list", [1], [None]):
        with pytest.raises(e.EmbeddingError):
            provider.embed_documents(invalid)
    send.assert_not_called()


def test_template_cannot_send(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    transport = Mock()
    provider = e.create_embedding_provider(e.load_embedding_profile("local-example"), transport=transport)
    with pytest.raises(e.EmbeddingError, match="вместо примера"):
        provider.embed_query("пример")
    transport.assert_not_called()


def test_unknown_settings_rejected(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text("profiles: {}\nembedding_profiles:\n  a:\n    allow_externel: true\n", encoding="utf8")
    with pytest.raises(e.EmbeddingError):
        e.load_embedding_profile("a", path)
    path.write_text("profiles: {}\nembedding_profiles:\n  a:\n    _configured: false\n", encoding="utf8")
    with pytest.raises(e.EmbeddingError, match="Неизвестное поле"):
        e.load_embedding_profile("a", path)


def test_generation_profile_keeps_public_fields(tmp_path):
    from dataclasses import asdict
    from llm_client.settings.profiles import load_profile

    path = tmp_path / "models.yaml"
    config = ("profiles:\n  test:\n    model: m\n    provider: openai_compat\n"
              "    base_url: http://127.0.0.1/v1\n    api_key_env: null\n"
              "    max_output: 100\n    context_window: 500\n")
    path.write_text(config, encoding="utf8")
    old = load_profile("test", path, env_file=tmp_path / "absent")
    path.write_text(config + "embedding_profiles:\n  local: {}\n", encoding="utf8")
    new = load_profile("test", path, env_file=tmp_path / "absent")
    assert new._has_embedding_profiles and not old._has_embedding_profiles
    assert asdict(new) == asdict(old) and "_has_embedding_profiles" not in asdict(new)
    assert new == old


@pytest.mark.parametrize("status", (301, 302, 307, 308, 400, 401, 402, 403, 429, 500))
def test_default_transport_never_follows_redirects_or_retries(local, monkeypatch, status):
    from unittest.mock import MagicMock
    response = MagicMock()
    response.status = status
    response.getheader.return_value = "https://example.invalid/v1/embeddings"
    connection = MagicMock()
    connection.getresponse.return_value.__enter__.return_value = response
    plain, tls = Mock(return_value=connection), Mock()
    monkeypatch.setattr(e, "HTTPConnection", plain)
    monkeypatch.setattr(e, "HTTPSConnection", tls)
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid")
    with pytest.raises(e.EmbeddingError, match=str(status)):
        e.create_embedding_provider(local).embed_query("проверка")
    plain.assert_called_once_with("127.0.0.1", 8080, timeout=30)
    connection.close.assert_called_once()
    connection.request.assert_called_once()
    response.read.assert_not_called()
    tls.assert_not_called()


@pytest.mark.parametrize("body", (b"not JSON", b"[]", b'{"error":"private"}', b"{}"))
def test_malformed_response_is_safe(local, monkeypatch, body):
    from unittest.mock import MagicMock
    connection = MagicMock()
    response = connection.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.read.return_value = body
    monkeypatch.setattr(e, "HTTPConnection", Mock(return_value=connection))
    with pytest.raises(e.EmbeddingError) as caught:
        e.create_embedding_provider(local).embed_query("synthetic")
    assert "private" not in str(caught.value)
    connection.close.assert_called_once()


def test_configured_dimension_and_utf8(local, monkeypatch):
    from unittest.mock import MagicMock
    connection = MagicMock()
    response = connection.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.read.return_value = b'{"data":[{"index":0,"embedding":[0.1,0.2]}]}'
    monkeypatch.setattr(e, "HTTPSConnection", Mock(return_value=connection))
    profile = replace(local, base_url="https://example.invalid/v1", send_dimensions=True,
                      allow_external_embeddings=True)
    assert e.create_embedding_provider(profile).embed_query("пример") == [0.1, 0.2]
    method, path, body, headers = connection.request.call_args.args
    assert (method, path) == ("POST", "/v1/embeddings")
    assert json.loads(body) == {"model": "mini", "input": ["пример"], "dimensions": 2}
    assert headers == {"Content-Type": "application/json"}
