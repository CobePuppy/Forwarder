from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def percentile(series: pd.Series, q: float) -> float | None:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return None
    return float(s.quantile(q))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="results/summary.csv")
    args = parser.parse_args()

    rows = []
    with Path(args.input).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit("No rows found in input file")

    df = pd.DataFrame(rows)
    group_cols = ["workload", "strategy", "concurrency"]
    summaries = []
    for keys, g in df.groupby(group_cols):
        workload, strategy, concurrency = keys
        ok = g[g["ok"] == True]
        duration = pd.to_numeric(g["strategy_duration_sec"], errors="coerce").max()
        summaries.append(
            {
                "workload": workload,
                "strategy": strategy,
                "concurrency": concurrency,
                "count": len(g),
                "success_count": len(ok),
                "success_rate": round(len(ok) / len(g), 4) if len(g) else 0,
                "throughput_req_per_sec": round(len(ok) / duration, 4) if duration and duration > 0 else None,
                "ttft_p50_ms": percentile(ok["ttft_ms"], 0.50) if not ok.empty else None,
                "ttft_p95_ms": percentile(ok["ttft_ms"], 0.95) if not ok.empty else None,
                "e2e_p50_ms": percentile(ok["e2e_ms"], 0.50) if not ok.empty else None,
                "e2e_p95_ms": percentile(ok["e2e_ms"], 0.95) if not ok.empty else None,
                "approx_tpot_p50_ms": percentile(ok["approx_tpot_ms"], 0.50) if not ok.empty else None,
                "approx_tpot_p95_ms": percentile(ok["approx_tpot_ms"], 0.95) if not ok.empty else None,
                "avg_output_chars": float(pd.to_numeric(ok["output_chars"], errors="coerce").mean()) if not ok.empty else None,
            }
        )

    out_df = pd.DataFrame(summaries).sort_values(group_cols)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out, index=False, encoding="utf-8-sig")
    print(out_df.to_string(index=False))
    print(f"Saved summary to {out.resolve()}")


if __name__ == "__main__":
    main()
