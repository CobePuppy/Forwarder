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
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Literal, Optional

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

RouteStrategy = Literal[
    "random",
    "round_robin",
    "prefix_hash",
    "least_inflight",
    "prefix_load_balance",
    "smart_hotspot",
]

ROUTE_STRATEGIES: set[str] = {
    "random",
    "round_robin",
    "prefix_hash",
    "least_inflight",
    "prefix_load_balance",
    "smart_hotspot",
}


class InstanceConfig(BaseModel):
    name: str
    base_url: str
    api_key: Optional[str] = None
    timeout_sec: Optional[float] = None


class RoutingConfig(BaseModel):
    route_strategy: RouteStrategy = "prefix_hash"
    prefix_max_chars: int = 2048
    load_balance_threshold: int = Field(default=1, ge=0)
    hotspot_threshold: int = Field(default=10, ge=1)
    hotspot_window_sec: float = Field(default=60.0, gt=0)
    hotspot_cleanup_interval_sec: float = Field(default=60.0, gt=0)
    hotspot_idle_ttl_sec: float = Field(default=300.0, gt=0)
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
    preferred_backend_index: Optional[int] = None
    backend_index: int
    target_backend: InstanceConfig
    backend_inflight_at_decision: int = 0
    least_inflight_at_decision: int = 0
    load_balance_fallback: bool = False
    hotspot_window_count: int = 0
    hotspot_threshold: int = 0
    hotspot: bool = False
    smart_hotspot_mode: str = ""


@dataclass(frozen=True)
class HotspotState:
    window_count: int
    threshold: int
    is_hotspot: bool
    cleaned_prefixes: int = 0


class SmartHotspotRouter:
    """Tracks hot prefixes and chooses when to break prefix-hash affinity."""

    EMPTY_PREFIX_KEY = "__empty_prefix__"

    def __init__(
        self,
        *,
        threshold: int = 10,
        window_sec: float = 60.0,
        cleanup_interval_sec: float = 60.0,
        idle_ttl_sec: float = 300.0,
    ) -> None:
        self.threshold = max(1, threshold)
        self.window_sec = max(0.001, window_sec)
        self.cleanup_interval_sec = max(0.001, cleanup_interval_sec)
        self.idle_ttl_sec = max(self.window_sec, idle_ttl_sec)
        self._prefix_requests: dict[str, deque[float]] = {}
        self._last_seen: dict[str, float] = {}
        self._lock = asyncio.Lock()
        self._last_cleanup_at = time.monotonic()

    def _counter_key(self, prefix_key: str) -> str:
        return prefix_key or self.EMPTY_PREFIX_KEY

    def _prune_window_locked(self, timestamps: deque[float], now: float) -> None:
        expires_before = now - self.window_sec
        while timestamps and timestamps[0] < expires_before:
            timestamps.popleft()

    def _cleanup_locked(self, now: float) -> int:
        cleaned = 0
        expires_before = now - self.idle_ttl_sec
        for prefix_key in list(self._prefix_requests):
            timestamps = self._prefix_requests[prefix_key]
            self._prune_window_locked(timestamps, now)
            last_seen = self._last_seen.get(prefix_key, 0.0)
            if not timestamps or last_seen < expires_before:
                self._prefix_requests.pop(prefix_key, None)
                self._last_seen.pop(prefix_key, None)
                cleaned += 1
        self._last_cleanup_at = now
        return cleaned

    async def record(self, prefix_key: str) -> HotspotState:
        now = time.monotonic()
        counter_key = self._counter_key(prefix_key)
        async with self._lock:
            timestamps = self._prefix_requests.setdefault(counter_key, deque())
            timestamps.append(now)
            self._last_seen[counter_key] = now
            self._prune_window_locked(timestamps, now)
            cleaned = 0
            if now - self._last_cleanup_at >= self.cleanup_interval_sec:
                cleaned = self._cleanup_locked(now)
            count = len(timestamps)
            return HotspotState(
                window_count=count,
                threshold=self.threshold,
                is_hotspot=count >= self.threshold,
                cleaned_prefixes=cleaned,
            )

    async def cleanup_expired(self) -> int:
        now = time.monotonic()
        async with self._lock:
            return self._cleanup_locked(now)

    async def cleanup_loop(self) -> None:
        while True:
            await asyncio.sleep(self.cleanup_interval_sec)
            await self.cleanup_expired()

    async def stats(self) -> dict[str, Any]:
        now = time.monotonic()
        async with self._lock:
            prefix_rows: list[dict[str, Any]] = []
            for prefix_key, timestamps in self._prefix_requests.items():
                self._prune_window_locked(timestamps, now)
                count = len(timestamps)
                if count <= 0:
                    continue
                prefix_hash = hashlib.sha256(prefix_key.encode("utf-8")).hexdigest()[:8]
                prefix_rows.append(
                    {
                        "prefix_hash": prefix_hash,
                        "window_count": count,
                        "hotspot": count >= self.threshold,
                        "last_seen_age_sec": round(now - self._last_seen.get(prefix_key, now), 3),
                    }
                )

            prefix_rows.sort(key=lambda row: row["window_count"], reverse=True)
            return {
                "threshold": self.threshold,
                "window_sec": self.window_sec,
                "cleanup_interval_sec": self.cleanup_interval_sec,
                "idle_ttl_sec": self.idle_ttl_sec,
                "tracked_prefixes": len(self._prefix_requests),
                "hot_prefixes": sum(1 for row in prefix_rows if row["hotspot"]),
                "top_prefixes": prefix_rows[:10],
            }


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
        self._least_inflight_counter = 0
        self._selection_lock = asyncio.Lock()
        self.backend_successes: Counter[str] = Counter()
        self.backend_failures: Counter[str] = Counter()
        self.backend_selected: Counter[str] = Counter()
        self.backend_inflight: Counter[str] = Counter()
        self.strategy_counter: Counter[str] = Counter()
        self.prefix_counter: Counter[str] = Counter()
        self.smart_hotspot_router = SmartHotspotRouter(
            threshold=config.routing.hotspot_threshold,
            window_sec=config.routing.hotspot_window_sec,
            cleanup_interval_sec=config.routing.hotspot_cleanup_interval_sec,
            idle_ttl_sec=config.routing.hotspot_idle_ttl_sec,
        )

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
            if route_strategy in ROUTE_STRATEGIES:
                return route_strategy
        return self.config.routing.route_strategy

    def _prefix_hash_backend_index(self, prefix_key: str) -> int:
        hashed_input = prefix_key or "__empty_prefix__"
        digest = hashlib.sha256(hashed_input.encode("utf-8")).digest()
        hashed_value = int.from_bytes(digest[:8], byteorder="big", signed=False)
        return hashed_value % len(self.backends)

    def _current_inflight(self, index: int) -> int:
        return self.backend_inflight[self.backends[index].name]

    def _least_inflight_indices(self) -> tuple[list[int], int]:
        loads = [self._current_inflight(i) for i in range(len(self.backends))]
        least = min(loads)
        return [i for i, value in enumerate(loads) if value == least], least

    def _choose_tiebreak_index(self, candidates: list[int]) -> int:
        candidate_set = set(candidates)
        backend_count = len(self.backends)
        for offset in range(backend_count):
            idx = (self._least_inflight_counter + offset) % backend_count
            if idx in candidate_set:
                self._least_inflight_counter = (idx + 1) % backend_count
                return idx
        return candidates[0]

    def _select_backend_index_locked(
        self, strategy: RouteStrategy, prefix_key: str, hotspot_state: Optional[HotspotState] = None
    ) -> tuple[int, int | None, int, bool]:
        backend_count = len(self.backends)
        if strategy == "random":
            idx = random.randrange(backend_count)
            least = min(self._current_inflight(i) for i in range(backend_count))
            return idx, None, least, False
        if strategy == "round_robin":
            idx = self._rr_counter % backend_count
            self._rr_counter = (self._rr_counter + 1) % backend_count
            least = min(self._current_inflight(i) for i in range(backend_count))
            return idx, None, least, False
        if strategy == "least_inflight":
            candidates, least = self._least_inflight_indices()
            return self._choose_tiebreak_index(candidates), None, least, False

        preferred = self._prefix_hash_backend_index(prefix_key)
        if strategy == "smart_hotspot":
            if hotspot_state and hotspot_state.is_hotspot:
                candidates, least = self._least_inflight_indices()
                return self._choose_tiebreak_index(candidates), preferred, least, True
            least = min(self._current_inflight(i) for i in range(backend_count))
            return preferred, preferred, least, False
        if strategy == "prefix_load_balance":
            candidates, least = self._least_inflight_indices()
            preferred_load = self._current_inflight(preferred)
            overloaded = preferred_load > least + self.config.routing.load_balance_threshold
            if overloaded:
                return self._choose_tiebreak_index(candidates), preferred, least, True
            return preferred, preferred, least, False

        least = min(self._current_inflight(i) for i in range(backend_count))
        return preferred, preferred, least, False

    async def decide(self, payload: dict[str, Any], reserve: bool = False) -> RouteDecision:
        strategy = self.extract_strategy(payload)
        prefix_key, prefix_source = self.extract_prefix_key(payload)
        prefix_hash = hashlib.sha256((prefix_key or "__empty_prefix__").encode("utf-8")).hexdigest()[:8]
        hotspot_state: Optional[HotspotState] = None
        if strategy == "smart_hotspot":
            hotspot_state = await self.smart_hotspot_router.record(prefix_key)

        async with self._selection_lock:
            backend_index, preferred_backend_index, least_inflight, fallback = self._select_backend_index_locked(
                strategy, prefix_key, hotspot_state
            )
            target = self.backends[backend_index]
            inflight_at_decision = self.backend_inflight[target.name]

            self.backend_selected[target.name] += 1
            self.strategy_counter[strategy] += 1
            if prefix_key:
                self.prefix_counter[prefix_hash] += 1
            if reserve:
                self.backend_inflight[target.name] += 1

        smart_hotspot_mode = ""
        if strategy == "smart_hotspot":
            smart_hotspot_mode = (
                "least_inflight" if hotspot_state and hotspot_state.is_hotspot else "prefix_hash"
            )

        return RouteDecision(
            strategy=strategy,
            prefix_source=prefix_source,
            prefix_key_preview=prefix_key[:120],
            prefix_length=len(prefix_key),
            prefix_hash=prefix_hash,
            preferred_backend_index=preferred_backend_index,
            backend_index=backend_index,
            target_backend=target,
            backend_inflight_at_decision=inflight_at_decision,
            least_inflight_at_decision=least_inflight,
            load_balance_fallback=fallback,
            hotspot_window_count=hotspot_state.window_count if hotspot_state else 0,
            hotspot_threshold=hotspot_state.threshold if hotspot_state else 0,
            hotspot=hotspot_state.is_hotspot if hotspot_state else False,
            smart_hotspot_mode=smart_hotspot_mode,
        )

    async def release_backend(self, backend_name: str) -> None:
        async with self._selection_lock:
            if self.backend_inflight[backend_name] > 0:
                self.backend_inflight[backend_name] -= 1

    def mark_success(self, backend_name: str) -> None:
        self.backend_successes[backend_name] += 1

    def mark_failure(self, backend_name: str) -> None:
        self.backend_failures[backend_name] += 1

    async def stats(self) -> dict[str, Any]:
        backends: dict[str, Any] = {}
        async with self._selection_lock:
            selected_total = sum(self.backend_selected.values()) or 1
            for inst in self.backends:
                selected = self.backend_selected[inst.name]
                backends[inst.name] = {
                    "base_url": inst.base_url,
                    "selected": selected,
                    "selected_ratio": round(selected / selected_total, 4),
                    "inflight": self.backend_inflight[inst.name],
                    "successes": self.backend_successes[inst.name],
                    "failures": self.backend_failures[inst.name],
                }

            router_stats = {
                "route_strategy_default": self.config.routing.route_strategy,
                "load_balance_threshold": self.config.routing.load_balance_threshold,
                "backend_count": len(self.backends),
                "strategy_counter": dict(self.strategy_counter),
                "unique_prefix_hashes": len(self.prefix_counter),
                "top_prefix_hashes": self.prefix_counter.most_common(10),
                "backends": backends,
            }

        router_stats["smart_hotspot"] = await self.smart_hotspot_router.stats()
        return router_stats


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
        cleanup_task = asyncio.create_task(router.smart_hotspot_router.cleanup_loop())
        app.state.smart_hotspot_cleanup_task = cleanup_task
        try:
            yield
        finally:
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task
            await client.aclose()

    app = FastAPI(title="vLLM Prefix-Cache-Aware Forwarder", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/router/stats")
    async def router_stats() -> dict[str, Any]:
        return {
            "router": await app.state.router.stats(),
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
        decision = await router_obj.decide(payload, reserve=True)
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
        release_reserved_on_return = True

        try:
            if stream_mode:
                response, final_backend_index, final_target_backend, upstream_status = await handle_streaming_request(
                    app=app,
                    request=request,
                    payload=upstream_payload,
                    candidate_indices=candidate_indices,
                    timeout=config.request_timeout_sec,
                    upstream_path=upstream_path,
                    reserved_backend_name=decision.target_backend.name,
                )
                if isinstance(response, StreamingResponse):
                    release_reserved_on_return = False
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
            if release_reserved_on_return:
                await router_obj.release_backend(decision.target_backend.name)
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
                    "preferred_backend_index": decision.preferred_backend_index,
                    "backend_inflight_at_decision": decision.backend_inflight_at_decision,
                    "least_inflight_at_decision": decision.least_inflight_at_decision,
                    "load_balance_fallback": decision.load_balance_fallback,
                    "hotspot": decision.hotspot,
                    "hotspot_window_count": decision.hotspot_window_count,
                    "hotspot_threshold": decision.hotspot_threshold,
                    "smart_hotspot_mode": decision.smart_hotspot_mode,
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
    reserved_backend_name: str,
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
                await router.release_backend(reserved_backend_name)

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
