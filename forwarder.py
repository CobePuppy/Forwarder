from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import random
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger("forwarder")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

RouteStrategy = Literal["random", "round_robin", "prefix_hash"]


class InstanceConfig(BaseModel):
    name: str
    base_url: str
    api_key: str | None = None
    timeout_sec: float | None = None


class RoutingConfig(BaseModel):
    route_strategy: RouteStrategy = "prefix_hash"
    prefix_max_chars: int = 2048
    request_log_size: int = 2000


class ForwarderConfig(BaseModel):
    listen_host: str = "127.0.0.1"
    listen_port: int = 9000
    request_timeout_sec: float = 120.0
    max_attempts_per_request: int = 2
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    instances: list[InstanceConfig]


class RouteDecision(BaseModel):
    strategy: RouteStrategy
    prefix_source: str
    prefix_key_preview: str
    prefix_length: int
    prefix_hash: str
    backend_index: int
    target_backend: InstanceConfig


class PrefixRouter:
    """Lightweight routing layer for vLLM OpenAI-compatible replicas.

    The router itself does not manage KV cache. It only makes requests with the
    same or similar prefix more likely to reach the same vLLM instance, so that
    vLLM Automatic Prefix Caching has more opportunities to reuse cached blocks.
    """

    def __init__(self, config: ForwarderConfig) -> None:
        if not config.instances:
            raise ValueError("At least one backend instance must be configured")
        self.config = config
        self.backends = list(config.instances)
        self._rr_counter = 0
        self._rr_lock = asyncio.Lock()
        self.backend_successes: Counter[str] = Counter()
        self.backend_failures: Counter[str] = Counter()
        self.backend_selected: Counter[str] = Counter()
        self.strategy_counter: Counter[str] = Counter()
        self.prefix_counter: Counter[str] = Counter()

    def _normalize_prefix(self, text: str) -> str:
        normalized = " ".join(text.split())
        return normalized[: self.config.routing.prefix_max_chars]

    def _extract_role_text(self, payload: dict[str, Any], role: str) -> str:
        messages = payload.get("messages")
        if not isinstance(messages, list):
            return ""

        texts: list[str] = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != role:
                continue
            text = extract_text_from_content(message.get("content"))
            if text.strip():
                texts.append(text.strip())
        return "\n".join(texts).strip()

    def extract_prefix_key(self, payload: dict[str, Any]) -> tuple[str, str]:
        """Return (prefix_key, prefix_source).

        Priority is intentionally aligned with the project report:
        1. explicit routing.prefix_key for controllable experiments;
        2. system prompt for shared role/system instructions;
        3. RAG/document field when provided;
        4. user prompt / prompt fallback for legacy requests.
        """
        routing_obj = payload.get("routing")
        if isinstance(routing_obj, dict):
            raw_prefix = routing_obj.get("prefix_key")
            if isinstance(raw_prefix, str) and raw_prefix.strip():
                return self._normalize_prefix(raw_prefix.strip()), "routing.prefix_key"

        system_text = self._extract_role_text(payload, "system")
        if system_text:
            return self._normalize_prefix(system_text), "messages.system"

        rag_obj = payload.get("rag")
        if isinstance(rag_obj, dict):
            raw_doc = rag_obj.get("document") or rag_obj.get("doc") or rag_obj.get("context")
            if isinstance(raw_doc, str) and raw_doc.strip():
                return self._normalize_prefix(raw_doc.strip()), "rag.document"

        user_text = self._extract_role_text(payload, "user")
        if user_text:
            return self._normalize_prefix(user_text), "messages.user"

        prompt = payload.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            return self._normalize_prefix(prompt.strip()), "prompt"
        if isinstance(prompt, list):
            joined = "\n".join(str(x) for x in prompt if isinstance(x, str)).strip()
            if joined:
                return self._normalize_prefix(joined), "prompt[]"

        return "", "empty"

    def extract_strategy(self, payload: dict[str, Any]) -> RouteStrategy:
        routing_obj = payload.get("routing")
        if isinstance(routing_obj, dict):
            route_strategy = routing_obj.get("route_strategy")
            if route_strategy in {"random", "round_robin", "prefix_hash"}:
                return route_strategy
        return self.config.routing.route_strategy

    async def _select_backend_index(self, strategy: RouteStrategy, prefix_key: str) -> int:
        backend_count = len(self.backends)
        if strategy == "random":
            return random.randrange(backend_count)
        if strategy == "round_robin":
            async with self._rr_lock:
                idx = self._rr_counter % backend_count
                self._rr_counter += 1
                return idx

        hashed_input = prefix_key or "__empty_prefix__"
        digest = hashlib.sha256(hashed_input.encode("utf-8")).digest()
        hashed_value = int.from_bytes(digest[:8], byteorder="big", signed=False)
        return hashed_value % backend_count

    async def decide(self, payload: dict[str, Any]) -> RouteDecision:
        strategy = self.extract_strategy(payload)
        prefix_key, prefix_source = self.extract_prefix_key(payload)
        backend_index = await self._select_backend_index(strategy, prefix_key)
        prefix_hash = hashlib.sha256((prefix_key or "__empty_prefix__").encode("utf-8")).hexdigest()[:8]
        target = self.backends[backend_index]

        self.backend_selected[target.name] += 1
        self.strategy_counter[strategy] += 1
        if prefix_key:
            self.prefix_counter[prefix_hash] += 1

        return RouteDecision(
            strategy=strategy,
            prefix_source=prefix_source,
            prefix_key_preview=prefix_key[:120],
            prefix_length=len(prefix_key),
            prefix_hash=prefix_hash,
            backend_index=backend_index,
            target_backend=target,
        )

    def mark_success(self, backend_name: str) -> None:
        self.backend_successes[backend_name] += 1

    def mark_failure(self, backend_name: str) -> None:
        self.backend_failures[backend_name] += 1

    def stats(self) -> dict[str, Any]:
        backends: dict[str, Any] = {}
        selected_total = sum(self.backend_selected.values()) or 1
        for inst in self.backends:
            selected = self.backend_selected[inst.name]
            backends[inst.name] = {
                "base_url": inst.base_url,
                "selected": selected,
                "selected_ratio": round(selected / selected_total, 4),
                "successes": self.backend_successes[inst.name],
                "failures": self.backend_failures[inst.name],
            }

        return {
            "route_strategy_default": self.config.routing.route_strategy,
            "backend_count": len(self.backends),
            "strategy_counter": dict(self.strategy_counter),
            "unique_prefix_hashes": len(self.prefix_counter),
            "top_prefix_hashes": self.prefix_counter.most_common(10),
            "backends": backends,
        }


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(path: str) -> ForwarderConfig:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    try:
        return ForwarderConfig.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Invalid config file: {exc}") from exc


def extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n".join(parts)
    if isinstance(content, dict):
        maybe_text = content.get("text")
        if isinstance(maybe_text, str):
            return maybe_text
    return ""


def build_upstream_headers(request: Request, api_key: str | None) -> dict[str, str]:
    hop_by_hop = {"host", "connection", "content-length"}
    headers = {k: v for k, v in request.headers.items() if k.lower() not in hop_by_hop}
    headers["content-type"] = "application/json"
    if api_key and api_key.upper() != "EMPTY":
        headers["authorization"] = f"Bearer {api_key}"
    return headers


def is_retryable_status(status_code: int) -> bool:
    return status_code >= 500 or status_code in {408, 409, 425, 429, 499}


def strip_routing(payload: dict[str, Any]) -> dict[str, Any]:
    upstream_payload = dict(payload)
    upstream_payload.pop("routing", None)
    upstream_payload.pop("rag", None)
    return upstream_payload


def build_candidate_indices(first_index: int, backend_count: int, max_attempts: int) -> list[int]:
    if backend_count <= 0:
        return []
    attempts = max(1, min(max_attempts, backend_count))
    return [((first_index + i) % backend_count) for i in range(attempts)]


def append_request_log(app: FastAPI, entry: dict[str, Any]) -> None:
    request_logs: deque[dict[str, Any]] = app.state.request_logs
    request_logs.append(entry)
    logger.info("request_log %s", json.dumps(entry, ensure_ascii=False))


def create_app(config: ForwarderConfig) -> FastAPI:
    router = PrefixRouter(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=80)
        )
        app.state.client = client
        app.state.router = router
        app.state.request_logs = deque(maxlen=config.routing.request_log_size)
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(title="vLLM Prefix-Cache-Aware Forwarder", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/router/stats")
    async def router_stats() -> dict[str, Any]:
        return {
            "router": app.state.router.stats(),
            "request_logs_count": len(app.state.request_logs),
        }

    @app.post("/router/debug_route")
    async def debug_route(request: Request) -> dict[str, Any]:
        payload = await parse_json_object(request)
        decision: RouteDecision = await app.state.router.decide(payload)
        return decision.model_dump()

    @app.get("/router/request_logs")
    async def request_logs(limit: int = 50) -> dict[str, Any]:
        logs = list(app.state.request_logs)
        safe_limit = max(1, min(limit, len(logs), 2000)) if logs else 0
        return {"count": len(logs), "logs": logs[-safe_limit:] if safe_limit else []}

    async def route_request(request: Request, upstream_path: str) -> Response:
        payload = await parse_json_object(request)
        router_obj: PrefixRouter = app.state.router
        decision = await router_obj.decide(payload)
        candidate_indices = build_candidate_indices(
            decision.backend_index,
            len(router_obj.backends),
            config.max_attempts_per_request,
        )
        if not candidate_indices:
            raise HTTPException(status_code=503, detail="No available vLLM instances")

        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        started_at = now_iso()
        start_perf = time.perf_counter()
        stream_mode = bool(payload.get("stream", False))
        upstream_payload = strip_routing(payload)
        final_backend_index: int | None = None
        final_target_backend = ""
        upstream_status: int | None = None
        error_message: str | None = None

        try:
            if stream_mode:
                response, final_backend_index, final_target_backend, upstream_status = await handle_streaming_request(
                    app=app,
                    request=request,
                    payload=upstream_payload,
                    candidate_indices=candidate_indices,
                    timeout=config.request_timeout_sec,
                    upstream_path=upstream_path,
                )
                return response

            response, final_backend_index, final_target_backend, upstream_status = await handle_non_stream_request(
                app=app,
                request=request,
                payload=upstream_payload,
                candidate_indices=candidate_indices,
                timeout=config.request_timeout_sec,
                upstream_path=upstream_path,
            )
            return response
        except Exception as exc:
            error_message = str(exc)
            raise
        finally:
            elapsed_ms = (time.perf_counter() - start_perf) * 1000
            append_request_log(
                app,
                {
                    "request_id": request_id,
                    "strategy": decision.strategy,
                    "prefix_source": decision.prefix_source,
                    "prefix_hash": decision.prefix_hash,
                    "prefix_length": decision.prefix_length,
                    "backend_index": decision.backend_index,
                    "target_backend": decision.target_backend.name,
                    "final_backend_index": final_backend_index,
                    "final_target_backend": final_target_backend,
                    "started_at": started_at,
                    "ended_at": now_iso(),
                    "elapsed_ms_until_response_object": round(elapsed_ms, 3),
                    "stream": stream_mode,
                    "upstream_status": upstream_status,
                    "error": error_message,
                },
            )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await route_request(request, "/v1/chat/completions")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await route_request(request, "/v1/completions")

    return app


async def parse_json_object(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    return payload


async def handle_non_stream_request(
    app: FastAPI,
    request: Request,
    payload: dict[str, Any],
    candidate_indices: list[int],
    timeout: float,
    upstream_path: str,
) -> tuple[Response, int | None, str, int | None]:
    client: httpx.AsyncClient = app.state.client
    router: PrefixRouter = app.state.router
    last_error: tuple[int, str] | None = None
    final_index: int | None = None
    final_backend = ""
    final_status: int | None = None

    for idx in candidate_indices:
        inst = router.backends[idx]
        final_index = idx
        final_backend = inst.name
        try:
            response = await client.post(
                f"{inst.base_url.rstrip('/')}{upstream_path}",
                json=payload,
                headers=build_upstream_headers(request, inst.api_key),
                timeout=inst.timeout_sec or timeout,
            )
            final_status = response.status_code
            if 200 <= response.status_code < 300:
                router.mark_success(inst.name)
                return (
                    Response(
                        content=response.content,
                        status_code=response.status_code,
                        media_type=response.headers.get("content-type", "application/json"),
                    ),
                    final_index,
                    final_backend,
                    final_status,
                )

            router.mark_failure(inst.name)
            body = response.text[:1200]
            last_error = (response.status_code, body)
            if not is_retryable_status(response.status_code):
                return (
                    Response(
                        content=response.content,
                        status_code=response.status_code,
                        media_type=response.headers.get("content-type", "application/json"),
                    ),
                    final_index,
                    final_backend,
                    final_status,
                )
        except Exception as exc:
            router.mark_failure(inst.name)
            last_error = (503, f"Instance {inst.name} request failed: {exc}")
            final_status = 503

    if last_error is not None:
        code, message = last_error
        if 400 <= code < 500:
            return JSONResponse(status_code=code, content={"error": message}), final_index, final_backend, code
        return (
            JSONResponse(
                status_code=503,
                content={"error": "All candidate instances failed", "detail": message},
            ),
            final_index,
            final_backend,
            503,
        )

    return JSONResponse(status_code=503, content={"error": "All candidate instances failed"}), final_index, final_backend, 503


async def handle_streaming_request(
    app: FastAPI,
    request: Request,
    payload: dict[str, Any],
    candidate_indices: list[int],
    timeout: float,
    upstream_path: str,
) -> tuple[Response, int | None, str, int | None]:
    client: httpx.AsyncClient = app.state.client
    router: PrefixRouter = app.state.router
    chosen: tuple[int, str, Any, httpx.Response, str] | None = None
    last_error: str | None = None
    final_index: int | None = None
    final_backend = ""
    final_status: int | None = None

    for idx in candidate_indices:
        inst = router.backends[idx]
        final_index = idx
        final_backend = inst.name
        stream_ctx = client.stream(
            "POST",
            f"{inst.base_url.rstrip('/')}{upstream_path}",
            headers=build_upstream_headers(request, inst.api_key),
            json=payload,
            timeout=inst.timeout_sec or timeout,
        )
        try:
            upstream = await stream_ctx.__aenter__()
            final_status = upstream.status_code
            if not (200 <= upstream.status_code < 300):
                raw_body = await upstream.aread()
                body = raw_body.decode("utf-8", errors="ignore")[:1200]
                router.mark_failure(inst.name)
                await stream_ctx.__aexit__(None, None, None)
                last_error = f"{inst.name} -> {upstream.status_code}: {body}"
                if not is_retryable_status(upstream.status_code):
                    return (
                        Response(
                            content=raw_body,
                            status_code=upstream.status_code,
                            media_type=upstream.headers.get("content-type", "application/json"),
                        ),
                        final_index,
                        final_backend,
                        upstream.status_code,
                    )
                continue

            media_type = upstream.headers.get("content-type", "text/event-stream")
            chosen = (idx, inst.name, stream_ctx, upstream, media_type)
            break
        except Exception as exc:
            router.mark_failure(inst.name)
            last_error = f"{inst.name} stream failed: {exc}"
            final_status = 503
            try:
                await stream_ctx.__aexit__(None, None, None)
            except Exception:
                pass

    if chosen is None:
        return (
            JSONResponse(
                status_code=503,
                content={"error": "All candidate instances failed", "detail": last_error},
            ),
            final_index,
            final_backend,
            final_status or 503,
        )

    chosen_index, chosen_backend, stream_ctx, upstream, media_type = chosen

    async def stream_generator() -> AsyncIterator[bytes]:
        success = True
        try:
            async for chunk in upstream.aiter_raw():
                if chunk:
                    yield chunk
        except Exception:
            success = False
            raise
        finally:
            try:
                await stream_ctx.__aexit__(None, None, None)
            finally:
                if success:
                    router.mark_success(chosen_backend)
                else:
                    router.mark_failure(chosen_backend)

    return StreamingResponse(stream_generator(), media_type=media_type), chosen_index, chosen_backend, final_status


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="vLLM prefix-cache-aware forwarder")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    parser.add_argument(
        "--log-level",
        type=str,
        default="info",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="Uvicorn log level",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    app = create_app(config)
    uvicorn.run(app, host=config.listen_host, port=config.listen_port, log_level=args.log_level)


if __name__ == "__main__":
    main()
