"""Граница доступа к одному экземпляру приложения на IPv4 loopback."""
from __future__ import annotations

from secrets import compare_digest

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .schemas import error_response


_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self'; font-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
    ),
}


class LocalAccess:
    """Проверяет запрос до разбора параметров и тела, не буферизует ответы."""

    def __init__(self, app: ASGIApp, *, port: int, csrf_token: str):
        self.app = app
        self.host = "127.0.0.1" if port == 80 else f"127.0.0.1:{port}"
        self.origin = f"http://{self.host}"
        self.csrf_token = csrf_token

    def allowed(self, scope: Scope) -> bool:
        peer = scope.get("client")
        if not peer or peer[0] != "127.0.0.1" or scope["scheme"] != "http":
            return False
        headers = Headers(scope=scope)
        if headers.getlist("host") != [self.host]:
            return False
        changes = scope["method"] not in {"GET", "HEAD", "OPTIONS"}
        events = scope["path"].rstrip("/").endswith("/events")
        origins = headers.getlist("origin")
        if (changes or origins) and origins != [self.origin]:
            return False
        if events and not origins:
            # Chromium может не передавать Origin для EventSource на том же
            # источнике. Метаданные Fetch не задаются сценарием чужой страницы.
            return (scope["method"] == "GET"
                    and headers.getlist("sec-fetch-site") == ["same-origin"]
                    and headers.getlist("sec-fetch-mode") == ["cors"]
                    and headers.getlist("accept") == ["text/event-stream"])
        if changes:
            tokens = headers.getlist("x-csrf-token")
            return (len(tokens) == 1 and tokens[0].isascii()
                    and compare_digest(tokens[0], self.csrf_token))
        return True

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def protected_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(_HEADERS)
                started = True
            await send(message)

        try:
            if not self.allowed(scope):
                await error_response(403)(scope, receive, protected_send)
                return
            await self.app(scope, receive, protected_send)
        except Exception:
            # Не передавать исключения SDK, SQL или содержимое полей в журнал Uvicorn.
            if started:
                raise RuntimeError("Ответ прерван.") from None
            await error_response(500)(scope, receive, protected_send)
