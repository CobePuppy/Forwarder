from __future__ import annotations

import argparse
import re
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError


RE_CJK_TOKEN = re.compile(r"[\u4e00-\u9fff]{2,}")
RE_EN_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{2,}")

STOPWORDS_EN = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "about",
    "what",
    "when",
    "where",
    "which",
    "why",
    "how",
    "you",
    "your",
    "are",
    "was",
    "were",
    "have",
    "has",
    "had",
    "can",
    "could",
    "will",
    "would",
    "shall",
    "should",
    "please",
}
STOPWORDS_ZH = {
    "\u8fd9\u4e2a",
    "\u90a3\u4e2a",
    "\u6211\u4eec",
    "\u4f60\u4eec",
    "\u4ed6\u4eec",
    "\u5979\u4eec",
    "\u4ee5\u53ca",
    "\u56e0\u4e3a",
    "\u6240\u4ee5",
    "\u5982\u679c",
    "\u7136\u540e",
    "\u73b0\u5728",
    "\u5df2\u7ecf",
    "\u8fd8\u662f",
    "\u600e\u4e48",
    "\u4ec0\u4e48",
    "\u53ef\u4ee5",
    "\u9700\u8981",
    "\u4e00\u4e2a",
    "\u4e00\u4e9b",
}


class InstanceConfig(BaseModel):
    name: str
    base_url: str
    api_key: str | None = None
    timeout_sec: float | None = None


class ExperienceConfig(BaseModel):
    top_k_keywords: int = 12
    max_keywords_per_instance: int = 3000
    decay_per_update: float = 0.995
    success_reward: float = 1.0
    fail_multiplier: float = 0.7
    min_keep_score: float = 0.01


class ForwarderConfig(BaseModel):
    listen_host: str = "0.0.0.0"
    listen_port: int = 8080
    request_timeout_sec: float = 120.0
    max_attempts_per_request: int = 3
    experience: ExperienceConfig = Field(default_factory=ExperienceConfig)
    instances: list[InstanceConfig]


@dataclass
class InstanceRuntime:
    cfg: InstanceConfig
    successes: int = 0
    failures: int = 0
    keyword_scores: dict[str, float] = field(default_factory=dict)


class ExperienceRouter:
    def __init__(self, config: ForwarderConfig) -> None:
        self.exp_cfg = config.experience
        self.instance_order = [inst.name for inst in config.instances]
        self.instances: dict[str, InstanceRuntime] = {
            inst.name: InstanceRuntime(cfg=inst) for inst in config.instances
        }

    def extract_keywords(self, text: str) -> list[str]:
        if not text:
            return []
        tokens: list[str] = []
        for m in RE_CJK_TOKEN.finditer(text):
            token = m.group(0).strip()
            if token and token not in STOPWORDS_ZH:
                tokens.append(token)
        for m in RE_EN_TOKEN.finditer(text):
            token = m.group(0).lower().strip()
            if token and token not in STOPWORDS_EN:
                tokens.append(token)
        counter = Counter(tokens)
        return [k for k, _ in counter.most_common(self.exp_cfg.top_k_keywords)]

    def rank_instances(self, keywords: list[str]) -> list[InstanceRuntime]:
        ordered_instances = [self.instances[name] for name in self.instance_order]
        ranked = sorted(
            ordered_instances,
            key=lambda inst: self._experience_score(inst, keywords),
            reverse=True,
        )
        return ranked

    def mark_success(self, name: str, keywords: list[str]) -> None:
        inst = self.instances[name]
        inst.successes += 1
        self._update_keyword_scores(inst, keywords, is_success=True)

    def mark_failure(self, name: str, keywords: list[str]) -> None:
        inst = self.instances[name]
        inst.failures += 1
        self._update_keyword_scores(inst, keywords, is_success=False)

    def stats(self) -> dict[str, Any]:
        snapshot: dict[str, Any] = {}
        for name in self.instance_order:
            inst = self.instances[name]
            top_keywords = sorted(
                inst.keyword_scores.items(), key=lambda kv: kv[1], reverse=True
            )[:10]
            snapshot[name] = {
                "successes": inst.successes,
                "failures": inst.failures,
                "top_keywords": top_keywords,
            }
        return snapshot

    def _update_keyword_scores(
        self, inst: InstanceRuntime, keywords: list[str], is_success: bool
    ) -> None:
        if not keywords:
            return
        decay = self.exp_cfg.decay_per_update
        for key in keywords:
            old = inst.keyword_scores.get(key, 0.0)
            if is_success:
                new = old * decay + self.exp_cfg.success_reward
            else:
                new = old * self.exp_cfg.fail_multiplier
            if new <= self.exp_cfg.min_keep_score:
                inst.keyword_scores.pop(key, None)
            else:
                inst.keyword_scores[key] = new
        self._trim_keywords(inst.keyword_scores)

    def _trim_keywords(self, keyword_scores: dict[str, float]) -> None:
        limit = self.exp_cfg.max_keywords_per_instance
        if len(keyword_scores) <= limit:
            return
        to_remove = len(keyword_scores) - limit
        for key, _ in sorted(keyword_scores.items(), key=lambda kv: kv[1])[:to_remove]:
            keyword_scores.pop(key, None)

    def _experience_score(self, inst: InstanceRuntime, keywords: list[str]) -> float:
        if not keywords:
            return 0.0
        return sum(inst.keyword_scores.get(k, 0.0) for k in keywords) / len(keywords)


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


def extract_question_text(payload: dict[str, Any]) -> str:
    messages = payload.get("messages")
    if isinstance(messages, list):
        user_texts: list[str] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            if message.get("role") != "user":
                continue
            text = extract_text_from_content(message.get("content"))
            if text.strip():
                user_texts.append(text.strip())
        if user_texts:
            return user_texts[-1]

    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return prompt.strip()
    if isinstance(prompt, list):
        return "\n".join(str(x) for x in prompt if isinstance(x, str))
    return ""


def build_upstream_headers(request: Request, api_key: str | None) -> dict[str, str]:
    hop_by_hop = {"host", "connection", "content-length"}
    headers = {
        k: v for k, v in request.headers.items() if k.lower() not in hop_by_hop
    }
    headers["content-type"] = "application/json"
    if api_key and api_key.upper() != "EMPTY":
        headers["authorization"] = f"Bearer {api_key}"
    return headers


def is_retryable_status(status_code: int) -> bool:
    return status_code >= 500 or status_code in {408, 409, 425, 429, 499}


def create_app(config: ForwarderConfig) -> FastAPI:
    router = ExperienceRouter(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=80)
        )
        app.state.client = client
        app.state.router = router
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(title="vLLM Minimal Experience Forwarder", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/router/stats")
    async def router_stats() -> dict[str, Any]:
        return app.state.router.stats()

    async def route_request(request: Request, upstream_path: str) -> Response:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")

        question_text = extract_question_text(payload)
        keywords = app.state.router.extract_keywords(question_text)
        ranked_instances: list[InstanceRuntime] = app.state.router.rank_instances(keywords)
        if not ranked_instances:
            raise HTTPException(status_code=503, detail="No available vLLM instances")

        max_attempts = max(1, min(config.max_attempts_per_request, len(ranked_instances)))
        candidates = ranked_instances[:max_attempts]
        timeout = config.request_timeout_sec
        stream_mode = bool(payload.get("stream", False))

        if stream_mode:
            return await handle_streaming_request(
                app=app,
                request=request,
                payload=payload,
                keywords=keywords,
                candidates=candidates,
                timeout=timeout,
                upstream_path=upstream_path,
            )
        return await handle_non_stream_request(
            app=app,
            request=request,
            payload=payload,
            keywords=keywords,
            candidates=candidates,
            timeout=timeout,
            upstream_path=upstream_path,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await route_request(request, "/v1/chat/completions")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await route_request(request, "/v1/completions")

    return app


async def handle_non_stream_request(
    app: FastAPI,
    request: Request,
    payload: dict[str, Any],
    keywords: list[str],
    candidates: list[InstanceRuntime],
    timeout: float,
    upstream_path: str,
) -> Response:
    client: httpx.AsyncClient = app.state.client
    router: ExperienceRouter = app.state.router
    last_error: tuple[int, str] | None = None

    for inst in candidates:
        try:
            url = f"{inst.cfg.base_url.rstrip('/')}{upstream_path}"
            headers = build_upstream_headers(request, inst.cfg.api_key)
            response = await client.post(url, json=payload, headers=headers, timeout=timeout)
            if 200 <= response.status_code < 300:
                router.mark_success(inst.cfg.name, keywords)
                return Response(
                    content=response.content,
                    status_code=response.status_code,
                    media_type=response.headers.get("content-type", "application/json"),
                )

            router.mark_failure(inst.cfg.name, keywords)
            body = response.text[:1200]
            last_error = (response.status_code, body)
            if not is_retryable_status(response.status_code):
                return Response(
                    content=response.content,
                    status_code=response.status_code,
                    media_type=response.headers.get("content-type", "application/json"),
                )
        except Exception as exc:
            router.mark_failure(inst.cfg.name, keywords)
            last_error = (503, f"Instance {inst.cfg.name} request failed: {exc}")

    if last_error is not None:
        code, message = last_error
        if 400 <= code < 500:
            return JSONResponse(status_code=code, content={"error": message})
        return JSONResponse(
            status_code=503,
            content={"error": "All candidate instances failed", "detail": message},
        )

    return JSONResponse(
        status_code=503, content={"error": "All candidate instances failed"}
    )


async def handle_streaming_request(
    app: FastAPI,
    request: Request,
    payload: dict[str, Any],
    keywords: list[str],
    candidates: list[InstanceRuntime],
    timeout: float,
    upstream_path: str,
) -> Response:
    client: httpx.AsyncClient = app.state.client
    router: ExperienceRouter = app.state.router
    chosen: tuple[
        InstanceRuntime,
        Any,
        httpx.Response,
        str,
    ] | None = None
    last_error: str | None = None

    for inst in candidates:
        stream_ctx = client.stream(
            "POST",
            f"{inst.cfg.base_url.rstrip('/')}{upstream_path}",
            headers=build_upstream_headers(request, inst.cfg.api_key),
            json=payload,
            timeout=timeout,
        )
        try:
            upstream = await stream_ctx.__aenter__()
            if not (200 <= upstream.status_code < 300):
                raw_body = await upstream.aread()
                body = raw_body.decode("utf-8", errors="ignore")[:1200]
                router.mark_failure(inst.cfg.name, keywords)
                await stream_ctx.__aexit__(None, None, None)
                last_error = f"{inst.cfg.name} -> {upstream.status_code}: {body}"
                if not is_retryable_status(upstream.status_code):
                    return Response(
                        content=raw_body,
                        status_code=upstream.status_code,
                        media_type=upstream.headers.get(
                            "content-type", "application/json"
                        ),
                    )
                continue

            media_type = upstream.headers.get("content-type", "text/event-stream")
            chosen = (inst, stream_ctx, upstream, media_type)
            break
        except Exception as exc:
            router.mark_failure(inst.cfg.name, keywords)
            last_error = f"{inst.cfg.name} stream failed: {exc}"
            try:
                await stream_ctx.__aexit__(None, None, None)
            except Exception:
                pass

    if chosen is None:
        return JSONResponse(
            status_code=503,
            content={"error": "All candidate instances failed", "detail": last_error},
        )

    inst, stream_ctx, upstream, media_type = chosen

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
                    router.mark_success(inst.cfg.name, keywords)
                else:
                    router.mark_failure(inst.cfg.name, keywords)

    return StreamingResponse(stream_generator(), media_type=media_type)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="vLLM minimal experience forwarder")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML config file",
    )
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
    uvicorn.run(
        app,
        host=config.listen_host,
        port=config.listen_port,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
