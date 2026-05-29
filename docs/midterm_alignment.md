# 与中期报告要求的对应关系

本仓库内容围绕“面向在线 LLM 推理的 vLLM Prefix Cache 感知路由策略设计与性能评估”进行整理，重点体现系统开发类项目在中期阶段应当具备的原型、脚本、实验和文档。

## 1. 研究目标对应

| 中期报告目标 | 仓库对应内容 |
| --- | --- |
| 搭建在线 LLM 推理服务 | `scripts/start_vllm_8000.sh`、`scripts/start_vllm_8001.sh` |
| 设计 Prefix Cache 感知路由层 | `forwarder.py` 中的 `PrefixRouter`、`prefix_hash`、`prefix_load_balance` 和 `smart_hotspot` 策略 |
| 对比不同路由策略 | `random`、`round_robin`、`prefix_hash`、`least_inflight`、`prefix_load_balance`、`smart_hotspot` 均可通过请求参数切换 |
| 构造共享前缀实验负载 | `tools/generate_workload.py` 和 `workloads/*.jsonl` |
| 采集性能指标 | `tools/benchmark_router.py` 记录 TTFT、E2E、TPOT 近似值 |
| 汇总分析实验结果 | `tools/analyze_results.py` 输出 summary csv |
| 支撑中期展示 | `README.md`、`docs/architecture.md`、`docs/experiment_design.md`、`docs/principles.md` |

## 2. 当前已完成内容

1. Forwarder 已具备 OpenAI-compatible 请求转发能力；
2. 支持两个或多个 vLLM 实例作为后端；
3. 支持随机、轮询、前缀哈希、最小活跃请求数、前缀感知负载均衡和智能热点前缀等路由策略；
4. 支持从 `routing.prefix_key`、system prompt、RAG 文档、多轮对话中提取前缀；
5. 支持上游失败后的有限重试；
6. 支持请求日志和路由统计接口；
7. 提供了启动、冒烟测试、压测和结果分析脚本；
8. 提供了用于报告撰写的技术原理和实验设计说明。

## 3. 中期汇报时可以强调的主线

本项目的主线不是“重新实现推理引擎”，而是“在不修改 vLLM 内核的情况下，通过外部请求路由提高 Prefix Cache 复用机会”。这条主线容易展示，也方便压测对比：

```text
相同 vLLM 实例 + 相同模型 + 相同负载
只改变路由策略
观察 TTFT / E2E / Throughput / 负载均衡变化
```

## 4. 后续完善方向

1. 补充更多并发数实验，例如 1、2、4、8；
2. 补充不同共享前缀长度实验，例如短 system prompt、长 RAG 文档、长多轮历史；
3. 增加 Prefix 路由集中率统计图；
4. 增加实例负载均衡图；
5. 在 `smart_hotspot` 基础上进一步完善热点前缀分级、负载阈值回退和可视化统计；
6. 将最终实验结果整理成 `results/` 下的 CSV 和图表，用于结题展示。
