# 系统架构说明

本项目采用“客户端请求 → Python Forwarder → 多个 vLLM 实例”的三层结构。这样设计的原因是，vLLM 本身已经提供高性能推理和 Automatic Prefix Caching，项目不需要修改 vLLM 内核，而是通过外部路由层影响请求进入不同实例的分布，从系统层面提高共享前缀请求命中同一实例缓存的概率。

## 1. 组件划分

### 客户端 / 压测端

客户端只访问 Forwarder 的 `9000` 端口，使用 OpenAI-compatible API 请求格式。压测脚本也作为客户端存在，负责生成请求、设置并发数、记录 TTFT 和 E2E Latency。

### Forwarder 路由层

Forwarder 是本项目的核心原型，主要职责包括：

1. 接收 `/v1/chat/completions` 和 `/v1/completions` 请求；
2. 从请求中提取可代表共享前缀的 `prefix_key`；
3. 根据 `random`、`round_robin`、`prefix_hash`、`least_inflight`、`prefix_load_balance` 或 `smart_hotspot` 选择后端实例；
4. 删除自定义的 `routing` 字段后，把请求转发给 vLLM；
5. 在上游失败时按候选实例顺序进行有限重试；
6. 记录请求日志，方便后续分析路由集中率和负载均衡情况。

### vLLM 推理实例

每个 vLLM 实例独立运行，并开启 Automatic Prefix Caching。因为不同实例之间默认不共享 KV Cache，所以如果同一类共享前缀请求被随机打散到多个实例，就可能降低缓存复用机会。Prefix-Hash Routing 的作用就是尽量避免这种打散。

## 2. 路由流程

```text
1. Client 发送 OpenAI-compatible 请求
2. Forwarder 解析请求体
3. Forwarder 提取 prefix_key
4. 根据策略选择 backend_index
5. 删除 routing / rag 等本地辅助字段
6. 转发到目标 vLLM 实例
7. 返回 vLLM 响应
8. 记录 request_logs 和 stats
```

## 3. Prefix Key 来源

实验中最推荐显式传入：

```json
"routing": {
  "prefix_key": "rag_doc_A",
  "route_strategy": "prefix_hash"
}
```

如果没有显式传入，Forwarder 会按优先级自动提取：

```text
routing.prefix_key > messages.system > rag.document/context > messages.user > prompt
```

这样既能支持可控实验，也能覆盖真实 Chat Completions 请求中的 system prompt、多轮对话历史和 RAG 文档片段。

## 4. 为什么 prefix_hash 有意义

Automatic Prefix Caching 的收益来自“新请求与已有请求共享相同前缀”。但是在多实例部署中，每个实例通常维护自己的本地 KV Cache。如果请求 A 和请求 B 共享前缀，却被分到不同实例，那么 B 无法复用 A 在另一个实例中留下的缓存。Prefix-Hash Routing 把前缀映射到固定实例，使同前缀请求更集中，因而更容易复用该实例内部的 Prefix Cache。

## 5. 与负载均衡的关系

Prefix-Hash Routing 会提高同前缀请求的集中度，但也可能造成热点前缀集中到某个实例，引发负载不均。因此实验部分不仅要看 TTFT 是否下降，也要看实例选择比例、p95 延迟和失败率。如果某个前缀过热，后续可以在 Prefix-Hash 基础上加入负载阈值或虚拟节点，但中期阶段先实现最小可验证版本即可。

当前实现已经补充了三个负载均衡相关策略：`least_inflight` 会选择活跃请求数最少的实例；`prefix_load_balance` 会先按 Prefix-Hash 选择实例，只有当该实例比最空闲实例多出超过 `load_balance_threshold` 个活跃请求时，才回退到低负载实例；`smart_hotspot` 会统计每个 prefix key 在滑动时间窗口内的请求次数，未达热点阈值时保持 Prefix-Hash，达到阈值后临时切到 Least-In-Flight，窗口滑动降温后自动恢复。这样可以在小样本压测中直接观察“缓存局部性”“负载均衡”和“热点冷却”的权衡。
