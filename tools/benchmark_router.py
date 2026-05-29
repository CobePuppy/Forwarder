from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def with_strategy(payload: dict[str, Any], strategy: str) -> dict[str, Any]:
    new_payload = json.loads(json.dumps(payload, ensure_ascii=False))
    routing = new_payload.setdefault("routing", {})
    routing["route_strategy"] = strategy
    new_payload["stream"] = True
    return new_payload


def extract_sse_content(line: str) -> str:
    if not line.startswith("data:"):
        return ""
    data = line[len("data:"):].strip()
    if not data or data == "[DONE]":
        return ""
    try:
        obj = json.loads(data)
    except json.JSONDecodeError:
        return ""
    choices = obj.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    if isinstance(delta.get("content"), str):
        return delta["content"]
    text = choices[0].get("text")
    return text if isinstance(text, str) else ""


async def run_one(
    client: httpx.AsyncClient,
    base_url: str,
    payload: dict[str, Any],
    strategy: str,
    request_no: int,
) -> dict[str, Any]:
    request_id = f"bench-{strategy}-{request_no}-{int(time.time() * 1000)}"
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    started = time.perf_counter()
    first_chunk_at: float | None = None
    output_chars = 0
    status_code = 0
    error = ""

    try:
        async with client.stream(
            "POST",
            url,
            json=with_strategy(payload, strategy),
            headers={"Content-Type": "application/json", "X-Request-Id": request_id},
            timeout=None,
        ) as resp:
            status_code = resp.status_code
            async for line in resp.aiter_lines():
                if not line:
                    continue
                content = extract_sse_content(line)
                if content and first_chunk_at is None:
                    first_chunk_at = time.perf_counter()
                output_chars += len(content)
    except Exception as exc:  # keep the benchmark running even if one request fails
        error = str(exc)

    ended = time.perf_counter()
    e2e_ms = (ended - started) * 1000
    ttft_ms = ((first_chunk_at - started) * 1000) if first_chunk_at is not None else None
    approx_output_tokens = max(1, round(output_chars / 1.8)) if output_chars else 0
    approx_tpot_ms = None
    if ttft_ms is not None and approx_output_tokens > 1:
        approx_tpot_ms = (e2e_ms - ttft_ms) / max(1, approx_output_tokens - 1)

    return {
        "request_id": request_id,
        "strategy": strategy,
        "status_code": status_code,
        "ok": 200 <= status_code < 300 and not error,
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "output_chars": output_chars,
        "approx_output_tokens": approx_output_tokens,
        "approx_tpot_ms": approx_tpot_ms,
        "error": error,
    }


async def run_benchmark(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = load_jsonl(Path(args.workload))
    selected = rows * args.repeat
    results: list[dict[str, Any]] = []
    limits = httpx.Limits(max_connections=max(20, args.concurrency * 2))

    async with httpx.AsyncClient(limits=limits) as client:
        for strategy in args.strategies:
            sem = asyncio.Semaphore(args.concurrency)
            started = time.perf_counter()

            async def guarded(payload: dict[str, Any], i: int) -> dict[str, Any]:
                async with sem:
                    return await run_one(client, args.base_url, payload, strategy, i)

            tasks = [guarded(payload, i) for i, payload in enumerate(selected)]
            strategy_results = await asyncio.gather(*tasks)
            duration_sec = time.perf_counter() - started
            for item in strategy_results:
                item["workload"] = Path(args.workload).stem
                item["concurrency"] = args.concurrency
                item["strategy_duration_sec"] = duration_sec
            results.extend(strategy_results)

    return results


def p50(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def p95(values: list[float]) -> float | None:
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values) - 1, int(len(values) * 0.95))
    return values[idx]


def print_quick_summary(results: list[dict[str, Any]]) -> None:
    strategies = sorted({r["strategy"] for r in results})
    for strategy in strategies:
        subset = [r for r in results if r["strategy"] == strategy]
        ok = [r for r in subset if r["ok"]]
        ttft = [r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]
        e2e = [r["e2e_ms"] for r in ok if r["e2e_ms"] is not None]
        print(
            f"{strategy:12s} count={len(subset):4d} ok={len(ok):4d} "
            f"ttft_p50={p50(ttft)} ttft_p95={p95(ttft)} e2e_p50={p50(e2e)} e2e_p95={p95(e2e)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:9000")
    parser.add_argument("--workload", required=True)
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=[
            "random",
            "round_robin",
            "prefix_hash",
            "least_inflight",
            "prefix_load_balance",
            "smart_hotspot",
        ],
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", default="results/benchmark.jsonl")
    args = parser.parse_args()

    results = asyncio.run(run_benchmark(args))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print_quick_summary(results)
    print(f"Saved raw results to {out.resolve()}")


if __name__ == "__main__":
    main()
