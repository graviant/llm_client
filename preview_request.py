from llm_client import LLMClient


def main():
    client = LLMClient(log=print)

    plan = client.ask(
        model="pplx-glm",
        project="src",
        new_session=True,
        dry_run=True
    )

    print("\nРАСПРЕДЕЛЕНИЕ ТОКЕНОВ")

    for name, tokens in plan.tokens_by_section.items():
        print(f"{name}: {tokens:,}")

    print("\nСОДЕРЖИМОЕ ЗАПРОСА")

    for number, message in enumerate(plan.messages, 1):
        print("=" * 80)
        print(f"Сообщение №{number}")
        print(f"Роль: {message['role']}")
        print("=" * 80)
        print(message["content"])


if __name__ == "__main__":
    main()