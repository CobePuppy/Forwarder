from __future__ import annotations

import argparse
import json
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def base_payload(model: str, messages: list[dict], prefix_key: str | None = None) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 128,
        "temperature": 0,
    }
    if prefix_key:
        payload["routing"] = {"prefix_key": prefix_key}
    return payload


def build_random_qa(model: str, n: int) -> list[dict]:
    topics = [
        "KV Cache", "PagedAttention", "CUDA kernel", "Transformer", "HTTP API",
        "Python 异步", "吞吐量", "延迟", "显存管理", "模型量化",
    ]
    rows = []
    for i in range(n):
        topic = topics[i % len(topics)]
        rows.append(
            base_payload(
                model,
                [
                    {"role": "system", "content": "你是一个简洁的技术助教。"},
                    {"role": "user", "content": f"请解释 {topic} 的基本概念，并给一个简单例子。"},
                ],
                prefix_key=f"random_{i}",
            )
        )
    return rows


def build_shared_system(model: str, n: int) -> list[dict]:
    system_prompt = (
        "你是一个面向本科生的 vLLM 推理优化讲解助手。"
        "回答时先说明概念，再说明为什么对在线推理性能有影响，最后给出一个简单类比。"
    )
    questions = [
        "为什么 Prefix Caching 主要影响 TTFT？",
        "prefill 阶段和 decode 阶段有什么区别？",
        "Prefix-Hash Routing 为什么可能提升缓存复用？",
        "Round-Robin 的优点和问题是什么？",
        "如何设计共享 system prompt 的实验？",
    ]
    rows = []
    for i in range(n):
        rows.append(
            base_payload(
                model,
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": questions[i % len(questions)]},
                ],
                prefix_key="shared_system_prompt_v1",
            )
        )
    return rows


def build_rag_shared_doc(model: str, n: int) -> list[dict]:
    doc_a = (
        "【文档A：vLLM Prefix Cache 实验说明】"
        "Automatic Prefix Caching 会缓存已经处理过的前缀 KV Cache。"
        "当多个请求共享相同的 system prompt、RAG 文档片段或多轮对话历史时，"
        "后续请求可以减少重复 prefill 计算。本文实验比较 random、round_robin、"
        "prefix_hash、least_inflight、prefix_load_balance 和 smart_hotspot。"
    )
    doc_b = (
        "【文档B：在线推理指标说明】"
        "TTFT 表示从发送请求到收到第一个 token 的时间，E2E latency 表示完整响应时间，"
        "TPOT 表示平均每个输出 token 的生成时间，Throughput 表示单位时间处理请求数量。"
    )
    questions = [
        "根据文档总结实验目标。",
        "根据文档解释 TTFT 为什么重要。",
        "根据文档说明 prefix_hash 和 random 的区别。",
        "根据文档给出一个适合中期汇报的结论。",
    ]
    rows = []
    for i in range(n):
        doc = doc_a if i % 2 == 0 else doc_b
        doc_key = "rag_doc_A" if i % 2 == 0 else "rag_doc_B"
        rows.append(
            base_payload(
                model,
                [
                    {"role": "system", "content": "你是 RAG 问答助手，请只根据给定文档回答。"},
                    {"role": "user", "content": f"文档：{doc}\n\n问题：{questions[i % len(questions)]}"},
                ],
                prefix_key=doc_key,
            )
        )
    return rows


def build_multi_turn(model: str, n: int) -> list[dict]:
    history = [
        {"role": "system", "content": "你是一个 vLLM 项目指导助手。"},
        {"role": "user", "content": "我们要做 vLLM Prefix Cache 感知路由。"},
        {"role": "assistant", "content": "可以，把路由层放在客户端和多个 vLLM 实例之间。"},
        {"role": "user", "content": "先比较 random、round_robin、prefix_hash、least_inflight、prefix_load_balance 和 smart_hotspot。"},
        {"role": "assistant", "content": "这些策略可以分别作为随机基线、静态负载均衡基线、前缀感知策略、动态负载均衡策略和热点前缀自适应策略。"},
    ]
    questions = [
        "下一步应该怎么设计压测？",
        "指标里 TTFT 和 TPOT 各自代表什么？",
        "为什么不能只看平均延迟？",
        "中期汇报怎么解释这个系统结构？",
    ]
    rows = []
    for i in range(n):
        rows.append(
            base_payload(
                model,
                history + [{"role": "user", "content": questions[i % len(questions)]}],
                prefix_key="multi_turn_session_A",
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="workloads")
    parser.add_argument("--model", default="qwen2.5-1.5b")
    parser.add_argument("--n", type=int, default=40)
    args = parser.parse_args()

    out = Path(args.output_dir)
    write_jsonl(out / "random_qa.jsonl", build_random_qa(args.model, args.n))
    write_jsonl(out / "shared_system.jsonl", build_shared_system(args.model, args.n))
    write_jsonl(out / "rag_shared_doc.jsonl", build_rag_shared_doc(args.model, args.n))
    write_jsonl(out / "multi_turn.jsonl", build_multi_turn(args.model, args.n))
    print(f"Generated workloads in {out.resolve()}")


if __name__ == "__main__":
    main()
