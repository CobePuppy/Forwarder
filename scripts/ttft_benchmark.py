from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any

import httpx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure TTFT for stream=true requests against the forwarder."
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://127.0.0.1:8080/v1/chat/completions",
        help="Forwarder endpoint URL",
    )
    parser.add_argument("--model", type=str, required=True, help="Model name")
    parser.add_argument("--prompt", type=str, required=True, help="User prompt text")
    parser.add_argument(
        "--count", type=int, default=5, help="Number of requests to run (default: 5)"
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=[
            "random",
            "round_robin",
            "prefix_hash",
            "least_inflight",
            "prefix_load_balance",
            "smart_hotspot",
        ],
        default="prefix_hash",
        help="Routing strategy passed to routing.route_strategy",
    )
    parser.add_argument(
        "--prefix-key",
        type=str,
        default="",
        help="Optional explicit routing.prefix_key",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="Request timeout")
    return parser.parse_args()


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": args.model,
        "stream": True,
        "messages": [{"role": "user", "content": args.prompt}],
        "routing": {"route_strategy": args.strategy},
    }
    if args.prefix_key.strip():
        payload["routing"]["prefix_key"] = args.prefix_key.strip()
    return payload


def measure_ttft_ms(client: httpx.Client, url: str, payload: dict[str, Any], timeout: float) -> float:
    start = time.perf_counter()
    first_token_at = None
    with client.stream("POST", url, json=payload, timeout=timeout) as response:
        response.raise_for_status()
        for chunk in response.iter_raw():
            if chunk:
                first_token_at = time.perf_counter()
                break
        # Drain stream to keep connection healthy for keep-alive reuse.
        for _ in response.iter_raw():
            pass
    if first_token_at is None:
        return float("nan")
    return (first_token_at - start) * 1000.0


def main() -> None:
    args = parse_args()
    payload = build_payload(args)
    ttft_list: list[float] = []

    print("TTFT benchmark config:")
    print(json.dumps(payload, ensure_ascii=False))

    with httpx.Client() as client:
        for i in range(args.count):
            ttft_ms = measure_ttft_ms(client, args.url, payload, args.timeout)
            ttft_list.append(ttft_ms)
            print(f"request={i+1} ttft_ms={ttft_ms:.2f}")

    valid = [x for x in ttft_list if x == x]  # filter NaN
    if not valid:
        print("No valid TTFT measured.")
        return

    print("summary:")
    print(f"count={len(valid)}")
    print(f"avg_ms={statistics.mean(valid):.2f}")
    print(f"p50_ms={statistics.median(valid):.2f}")
    if len(valid) >= 2:
        print(f"stdev_ms={statistics.pstdev(valid):.2f}")
    print(f"min_ms={min(valid):.2f}")
    print(f"max_ms={max(valid):.2f}")


if __name__ == "__main__":
    main()
