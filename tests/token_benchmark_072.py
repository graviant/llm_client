"""Автономные замеры общего сборщика предпросмотра и отправки на фиксированных входах."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median
from time import perf_counter
from unittest.mock import Mock, patch
from uuid import UUID

from llm_client import context_manager as cm
from llm_client.context.builder import SearchMaterial, build_messages


def scenario(pairs, lines, candidates):
    return dict(
        instruction="Проверяй код", task="Найди причину ошибки", budget=65536, safety=1.1,
        history=[dict(role=role, content=f"{role} {i} " + "описание функции " * 25)
                 for i in range(pairs) for role in ("user", "assistant")],
        materials="".join(f"def function_{i}(x): return x + {i}\n" for i in range(lines)),
        search_materials=tuple(
            SearchMaterial(UUID(int=i+1), f"часть {i}\n" * 100, (str(i),), pinned=i == 0)
            for i in range(candidates)),
    )


def measure(operation):
    sizes = []
    encode = cm._enc.encode_ordinary

    def counted(text):
        sizes.append(len(text))
        return encode(text)

    with patch.object(cm._enc, "encode_ordinary", counted):
        start = perf_counter()
        plan = operation()
        elapsed = (perf_counter() - start) * 1000
    return plan, (len(sizes), sum(sizes), elapsed)


def client_run(options):
    """Реальный dry_run и подготовка того же запроса с подставным провайдером."""
    from llm_client import LLMClient
    from llm_client.context.history import Session
    from llm_client.providers.base import ChatResult
    from test_decomposition_materials_071 import setup_profile

    with TemporaryDirectory() as folder:
        root = Path(folder)
        setup_profile(root, budget=65536)
        (root / "prompts").mkdir()
        (root / "prompts/analyst.md").write_text(options["instruction"], encoding="utf-8")
        source = root / "example.py"
        source.write_text(options["materials"], encoding="utf-8")
        session = Session.new(root / "sessions/session.json")
        for q, a in zip(options["history"][::2], options["history"][1::2]):
            session.add_turn(q["content"], [], a["content"])
        session.save("initial")
        provider = Mock()
        provider.chat.return_value = ChatResult("Ответ", "stop")
        with LLMClient(root, provider_factory=lambda *a, **kw: provider, log=None) as client:
            def ask(dry):
                return client.ask(options["task"], files=[source], dry_run=dry)

            preview, first = measure(lambda: ask(True))
            provider.chat.assert_not_called()
            result, second = measure(lambda: ask(False))
            provider.chat.assert_called_once()
            assert preview.messages == result.plan.messages == provider.chat.call_args.args[0]
            assert preview.tokens_by_section == result.plan.tokens_by_section
            return (preview.messages, preview.tokens_by_section), first, second


def main():
    print(cm.TOKENIZER, version("tiktoken"))
    cm._enc.encode_ordinary("прогрев")
    for args in [(2, 20, 0), (50, 2500, 0), (50, 2500, 11), "client"]:
        options = scenario(50, 2500, 0) if args == "client" else scenario(*args)
        rows = [[], []]
        for _ in range(5):
            if hasattr(cm, "_token_cache"):
                cm._token_cache.clear()
            if args == "client":
                preview, first, second = client_run(options)
            else:
                preview, first = measure(lambda: build_messages(**options))
                send, second = measure(lambda: build_messages(**options))
                assert preview == send
            rows[0].append(first)
            rows[1].append(second)
        print(args, sha256(repr(preview).encode()).hexdigest())
        for row in rows:
            print(*(round(median(col), 3) for col in zip(*row)))


if __name__ == "__main__":
    main()
