"""FastAPI app: POST /api/generate (SSE per contracts/sse-protocol.md), GET /healthz.

SSE is hand-rolled over StreamingResponse (each event is a single JSON object
on a `data:` line, discriminated by `type`), so no sse-starlette dependency is
needed. Event order per the contract:

    prompt_vitals -> (token -> vitals?)* -> done        (error on failure)
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .manifest import load_manifest
from .rate_limit import TokenBucketLimiter
from .types import Intervention, ModelBackend

MAX_TOKENS_LIMIT = 1024


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


def _default_backend() -> ModelBackend:
    if os.environ.get("VITALS_FAKE_MODEL") == "1":
        from .fake_model import FakeVitalsModel

        return FakeVitalsModel(load_manifest())
    from .model import GemmaVitalsModel

    return GemmaVitalsModel(load_manifest())


def create_app(
    backend: ModelBackend | None = None,
    limiter: TokenBucketLimiter | None = None,
) -> FastAPI:
    app = FastAPI(title="vitals-server")
    app.state.backend = backend
    app.state.limiter = limiter or TokenBucketLimiter(
        capacity=float(os.environ.get("VITALS_RATE_CAPACITY", "5")),
        refill_per_sec=float(os.environ.get("VITALS_RATE_REFILL_PER_SEC", "0.2")),
    )

    def get_backend() -> ModelBackend:
        if app.state.backend is None:
            app.state.backend = _default_backend()
        return app.state.backend

    @app.get("/healthz")
    def healthz() -> dict:
        return {
            "status": "ok",
            "fakeModel": os.environ.get("VITALS_FAKE_MODEL") == "1",
        }

    @app.post("/api/generate")
    async def generate(request: Request):  # noqa: ANN202 - FastAPI route
        client_ip = request.client.host if request.client else "unknown"
        if not app.state.limiter.allow(client_ip):
            return JSONResponse(
                status_code=429, content={"error": "rate limited; try replay mode"}
            )

        body = await request.json()
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return JSONResponse(
                status_code=422, content={"error": "messages must be a non-empty list"}
            )

        backend = get_backend()
        try:
            intervention = Intervention.from_request(
                body.get("intervention"), backend.manifest
            )
        except (ValueError, KeyError) as exc:
            return JSONResponse(status_code=422, content={"error": str(exc)})

        max_tokens = min(int(body.get("maxTokens", 512)), MAX_TOKENS_LIMIT)
        temperature = float(body.get("temperature", 0.7))
        layer = backend.manifest.layer

        def event_stream() -> Iterator[str]:
            start = time.monotonic()
            try:
                gen = backend.generate(
                    messages,
                    intervention=intervention,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                yield _sse(
                    {
                        "type": "prompt_vitals",
                        "tokens": [
                            {"t": pt.t, "acts": pt.acts} if pt.acts else {"t": pt.t}
                            for pt in gen.prompt_tokens
                        ],
                    }
                )
                count = 0
                for tok in gen.tokens:
                    yield _sse({"type": "token", "index": tok.index, "t": tok.t})
                    if tok.acts:
                        yield _sse(
                            {"type": "vitals", "index": tok.index, "acts": tok.acts}
                        )
                    count += 1
                yield _sse(
                    {
                        "type": "done",
                        "tokenCount": count,
                        "latencyMs": int((time.monotonic() - start) * 1000),
                        "intervention": (
                            intervention.record(layer) if intervention else None
                        ),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - stream-level error event
                yield _sse({"type": "error", "message": str(exc)})

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
