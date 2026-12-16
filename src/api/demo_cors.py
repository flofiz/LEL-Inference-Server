"""Allow the emailed demo HTML to read only the public HTML stream."""


def _append_vary_origin(headers):
    for idx, (key, value) in enumerate(headers):
        if key.lower() == b"vary":
            existing = value.decode("latin1")
            parts = [part.strip().lower() for part in existing.split(",") if part.strip()]
            if "origin" not in parts:
                headers[idx] = (key, f"{existing}, Origin".encode("latin1"))
            return
    headers.append((b"vary", b"Origin"))


ALLOWED_PATHS = ("/transcribe/html/stream", "/transcribe/html/postcorrect/stream")


class PortableDemoCors:
    """Pure ASGI CORS middleware for the portable HTML demo (no stream buffering)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in ALLOWED_PATHS
        ):
            await self.app(scope, receive, send)
            return

        req_origin = None
        for key, value in scope.get("headers") or ():
            if key.lower() == b"origin":
                req_origin = value
                break

        async def send_with_cors(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or ())
                _append_vary_origin(headers)
                if req_origin == b"null":
                    headers.append((b"access-control-allow-origin", b"null"))
                headers.append((b"access-control-expose-headers", b"Server-Timing"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_cors)
