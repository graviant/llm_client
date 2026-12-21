"""Точка входа: llmc <команда>."""
from __future__ import annotations

from typing import Optional

import typer

from llm_client.providers.registry import create_provider
from llm_client.settings.profiles import list_profiles, load_profile

app = typer.Typer(help="LLM-CLIENT", no_args_is_help=True)


@app.command()
def profiles():
    """Список профилей из config/models.yaml (* — по умолчанию)."""
    default, names = list_profiles()
    for n in names:
        typer.echo(f"{'*' if n == default else ' '} {n}")


@app.command()
def ping(model: Optional[str] = typer.Option(None, "--model", "-m", help="Имя профиля"),
         stream: bool = typer.Option(True, help="Потоковый вывод")):
    """Короткий запрос: проверка ключа, адреса и параметров профиля."""
    profile = load_profile(model)
    typer.echo(f"[profile] {profile.name}: {profile.model} @ {profile.base_url}")
    typer.echo(f"[sampling] {sorted(profile.sampling)}  [extra] {sorted(profile.extra)}")
    provider = create_provider(profile)
    stream = stream and profile.capabilities.stream
    on_token = (lambda t: typer.echo(t, nl=False)) if stream else None
    res = provider.chat([{"role": "user", "content": "Ответь одним словом: работает?"}],
                        on_token=on_token, max_tokens=min(300, profile.max_output))
    if not stream:
        typer.echo(res.content)
    typer.echo(f"\n[finish] {res.finish_reason}  [usage] {res.usage}  [время] {res.elapsed:.1f} c")


if __name__ == "__main__":
    app()
