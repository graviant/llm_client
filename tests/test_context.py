import pytest


def test_safety_and_exact_limit(context):
    assert context.estimate_tokens("тест", 1.25) == 5
    assert context.check_materials("тест", 5, 1.25) == 5
    with pytest.raises(ValueError, match="бюджета"):
        context.check_materials("тест", 4, 1.25)


@pytest.mark.parametrize(("budget", "expected"), [
    (5, "S1234Q"), (4, "S34Q"), (3, "S34Q"), (2, "SQ"), (1, "SQ"),
])
def test_trim_keeps_recent_pairs_and_question(context, budget, expected):
    roles = ["system", "user", "assistant", "user", "assistant", "user"]
    messages = [dict(role=r, content=c) for r, c in zip(roles, "S1234Q")]
    # Стоимость system уже вычтена в main.py.
    result = context.trim_history(messages, budget, 1.0)
    assert "".join(m["content"] for m in result) == expected
    assert len(messages) == 6
