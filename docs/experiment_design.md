# 实验设计与评价指标

本项目实验的核心问题是：在多个 vLLM 实例都开启 Automatic Prefix Caching 的前提下，外部 Prefix Cache 感知路由能否让共享前缀请求更多地落到同一实例，从而降低 TTFT 并提高吞吐表现。

## 1. 对比策略

实验比较五种策略：

| 策略 | 类型 | 预期作用 |
| --- | --- | --- |
| random | 随机基线 | 不考虑负载，也不考虑前缀 |
| round_robin | 负载均衡基线 | 请求均匀分散，但可能拆散同前缀请求 |
| prefix_hash | 本项目策略 | 同前缀请求固定映射到同一实例，提高缓存复用机会 |
| least_inflight | 动态负载均衡策略 | 选择当前活跃请求数最少的实例，观察排队压力和负载分布 |
| prefix_load_balance | 前缀感知负载均衡策略 | 优先保持同前缀集中，热点过载时回退到低负载实例 |
| smart_hotspot | 智能热点前缀策略 | 普通前缀保持 prefix_hash，窗口内达到热点阈值后切到 least_inflight |

## 2. 测试负载

仓库提供四类负载，分别对应中期报告中提到的典型场景：

1. `random_qa.jsonl`：随机问答，请求之间没有明显共享前缀，用于观察普通场景下 prefix_hash 是否有额外损失；
2. `shared_system.jsonl`：固定 system prompt，用户问题不同，用于验证共享系统提示词场景；
3. `rag_shared_doc.jsonl`：共享 RAG 文档片段，问题不同，用于模拟多个用户围绕同一文档提问；
4. `multi_turn.jsonl`：共享多轮对话历史，用于模拟同一会话的连续请求。

## 3. 推荐实验矩阵

| 变量 | 建议取值 |
| --- | --- |
| 模型 | Qwen/Qwen2.5-1.5B-Instruct 或更小模型 |
| vLLM 实例数 | 2 个，端口 8000 / 8001 |
| 路由策略 | random / round_robin / prefix_hash / least_inflight / prefix_load_balance / smart_hotspot |
| 并发数 | 1 / 2 / 4 / 8，根据显存和机器情况选择 |
| 输出长度 | 128 tokens 左右 |
| 请求类型 | 普通问答、共享 system prompt、RAG 共享文档、多轮对话 |

## 4. 指标定义

### TTFT

TTFT 是 Time To First Token，表示从客户端发起请求到收到第一个输出 token 的时间。Prefix Caching 主要减少的是共享前缀的 prefill 计算，因此理论上最直接影响 TTFT。

### E2E Latency

E2E Latency 是端到端总延迟，表示从请求发出到完整响应结束的时间。它同时受到 prefill、decode、排队和网络开销影响。

### TPOT

TPOT 是 Time Per Output Token，表示生成阶段平均每个输出 token 的耗时。Prefix Caching 主要优化 prefill，因此 TPOT 不一定显著下降。如果 TPOT 明显变化，要结合并发排队和输出长度一起解释。

### Throughput

Throughput 表示单位时间完成的请求数量。共享前缀场景下，如果 Prefix-Hash 能减少重复 prefill，理论上可以提升吞吐。

### P50 / P95

P50 表示中位数表现，P95 表示尾部延迟。系统实验不能只看平均值，因为在线推理服务更关心高延迟请求是否变多。

### 路由集中率与负载均衡

可通过 `/router/stats` 和 `/router/request_logs` 观察同一 `prefix_hash` 是否集中到同一后端，以及各实例 `selected_ratio`、`inflight` 是否过于不均衡。`prefix_load_balance` 的请求日志会记录 `preferred_backend_index` 和 `load_balance_fallback`，便于判断是否触发了负载回退。`smart_hotspot` 会额外记录 `hotspot_window_count`、`hotspot_threshold`、`hotspot` 和 `smart_hotspot_mode`，用于判断前缀是否进入热点态以及当前走的是 `prefix_hash` 还是 `least_inflight`。

## 5. 结果解释建议

如果实验中 `prefix_hash` 在 `rag_shared_doc`、`shared_system`、`multi_turn` 场景下 TTFT p50/p95 低于 `random` 和 `round_robin`，说明路由层确实增强了 Prefix Cache 复用机会。如果在 `random_qa` 场景下优势不明显，这是合理的，因为没有共享前缀时 Prefix Caching 本来就难以发挥作用。

同时需要注意，如果某一类前缀请求非常集中，`prefix_hash` 可能造成某个实例负载偏高。此时可以重点对比 `least_inflight`、`prefix_load_balance` 和 `smart_hotspot`：前者更偏向均衡负载，后两者尝试在 Prefix Cache 命中机会和尾延迟之间折中，其中 `smart_hotspot` 还能在热点降温后自动回到哈希路由。
