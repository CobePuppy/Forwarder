# vLLM Prefix Cache 感知路由转发器

本项目面向在线大语言模型推理服务场景，基于 vLLM 的 OpenAI-compatible API 能力，实现一个轻量级 Python 路由层。路由层位于客户端请求和多个 vLLM 实例之间，通过识别请求中的共享前缀，将相同或相似前缀的请求尽量路由到同一个 vLLM 实例，从而提高 Automatic Prefix Caching 的复用机会，减少重复 prefill 计算，并评估该策略对首 token 延迟、端到端延迟、吞吐量和实例负载均衡的影响。

项目核心思路不是修改 vLLM 内核，也不直接管理 KV Cache，而是在请求进入 vLLM 之前做轻量级路由决策，让 vLLM 实例内部已有的 Prefix Cache 更容易被命中。

## 背景与动机

LLM 在线推理通常包含两个阶段：

1. Prefill：一次性处理完整输入 prompt，并为后续生成建立 KV Cache。输入越长，prefill 成本越高。
2. Decode：模型逐 token 自回归生成回答，主要受输出长度、批处理和排队情况影响。

vLLM 通过 PagedAttention、continuous batching 和 Automatic Prefix Caching 等机制提升推理吞吐和显存利用率。Automatic Prefix Caching 可以在新请求与已有请求共享相同前缀时复用缓存，减少重复 prefill。典型受益场景包括固定 system prompt、RAG 文档问答、多轮对话历史和模板化批处理任务。

在多实例部署中，每个 vLLM 实例通常维护自己的本地 KV Cache。如果具有相同前缀的请求被随机或轮询分散到不同实例，就会降低 Prefix Cache 复用机会。本项目通过外部路由层提升同前缀请求的 cache locality，并观察它与负载均衡之间的权衡。

## 研究目标

1. 搭建基于 vLLM 的在线推理服务环境，跑通 OpenAI-compatible Chat Completions 接口，并开启 Automatic Prefix Caching。
2. 实现轻量级 Python Prefix Cache 感知路由层，支持接收客户端请求、提取 prefix key、选择目标 vLLM 实例并转发请求。
3. 实现并对比 `random`、`round_robin`、`prefix_hash`、`least_inflight`、`prefix_load_balance`、`smart_hotspot` 等路由策略。
4. 构造固定 system prompt、RAG 共享文档、多轮对话、随机问答四类在线请求负载。
5. 采集 TTFT、E2E latency、P50/P95 延迟、吞吐量、TPOT、Prefix 路由集中率和实例负载分布等指标。
6. 形成一套可运行、可压测、可复现、可解释的在线推理优化实验平台。

## 已实现内容

- `forwarder.py`：基于 FastAPI 的路由转发器，兼容 vLLM 常用 OpenAI 风格接口。
- 多实例后端配置：默认支持两个 vLLM 实例，端口为 `8000` 和 `8001`。
- 多种路由策略：随机路由、轮询路由、前缀哈希路由、最小活跃请求数路由、前缀感知负载均衡路由、智能热点前缀路由。
- Prefix key 提取：支持显式 `routing.prefix_key`、system prompt、RAG 文档字段、user prompt 和普通 `prompt`。
- 请求转发：转发前自动移除 `routing`、`rag` 等本地辅助字段，避免影响 vLLM 原生接口。
- 流式与非流式请求：支持 `/v1/chat/completions` 和 `/v1/completions` 的基础转发。
- 故障处理：支持上游实例失败后的有限重试。
- 观测接口：提供健康检查、路由统计、路由预览和请求日志查询。
- 实验工具：提供负载生成、并发压测、结果汇总脚本。
- 单元测试：覆盖核心路由策略和前缀提取逻辑。

## 系统结构

```text
Client / Benchmark
        |
        | OpenAI-compatible request
        v
+------------------------------+
| Forwarder Router :9000       |
| - extract prefix_key         |
| - random / round_robin       |
| - prefix_hash / load balance |
| - retry and request logs     |
+------------------------------+
        |                      |
        v                      v
+---------------+      +---------------+
| vLLM :8000    |      | vLLM :8001    |
| APC enabled   |      | APC enabled   |
+---------------+      +---------------+
```

客户端只访问 Forwarder。Forwarder 根据请求内容和路由策略选择目标后端，再把请求转发到对应的 vLLM 实例。vLLM 的 Prefix Cache 仍然发生在各实例内部，Forwarder 只负责提升同前缀请求进入同一实例的概率。

## 路由策略

| 策略 | 决策方式 | 作用 |
| --- | --- | --- |
| `random` | 随机选择一个 vLLM 实例 | 作为不感知前缀的基线策略 |
| `round_robin` | 按顺序轮询后端实例 | 作为请求数更均匀的负载均衡基线 |
| `prefix_hash` | 对 prefix key 做哈希并固定映射到实例 | 提高同前缀请求落到同实例的概率，增强 Prefix Cache 复用机会 |
| `least_inflight` | 选择当前活跃请求数最少的实例 | 作为动态负载均衡策略，适合观察排队压力和实例负载分布 |
| `prefix_load_balance` | 优先使用 prefix hash 命中的实例，若其负载超过阈值则回退到低负载实例 | 在 Prefix Cache 局部性和负载均衡之间做折中 |
| `smart_hotspot` | 统计 60 秒滑动窗口内各 prefix key 的请求次数，普通前缀走 `prefix_hash`，热点前缀走 `least_inflight` | 自动识别热点前缀，在热点期间打破哈希绑定，冷却后恢复缓存局部性 |

`prefix_hash` 是本项目的核心策略。它能够提升缓存局部性，但如果某个前缀过热，也可能让某个实例承受更多请求。`prefix_load_balance` 会用 `load_balance_threshold` 控制回退：当 prefix hash 命中的实例比最空闲实例多出超过阈值的活跃请求时，转发器会选择当前更空闲的实例。`smart_hotspot` 则按 prefix key 维护内存态滑动窗口计数，默认阈值为每分钟 10 次；未达阈值时保持 `prefix_hash`，达到阈值后临时切到 `least_inflight`，窗口滑动降温后自动恢复。因此实验不仅关注 TTFT 是否下降，也关注 P95 延迟、失败率、热点回退次数和实例负载分布。

## 测试负载

项目不依赖公开问答数据集，而是构造适合 Prefix Caching 评估的在线请求负载。

| 文件 | 场景 | 目的 |
| --- | --- | --- |
| `workloads/random_qa.jsonl` | 随机问答 | 观察低共享前缀场景下路由策略是否带来额外开销 |
| `workloads/shared_system.jsonl` | 固定 system prompt | 模拟客服、教务助手、代码助手等共享角色设定场景 |
| `workloads/rag_shared_doc.jsonl` | RAG 共享文档 | 模拟多个用户围绕同一长文档提问 |
| `workloads/multi_turn.jsonl` | 多轮对话历史 | 模拟连续会话中历史上下文作为公共前缀 |

每条请求可以携带 `routing.prefix_key` 作为路由层使用的前缀标识。Forwarder 在转发前会删除该字段，因此不会改变 vLLM 原生请求格式。

## 评价指标

| 指标 | 含义 |
| --- | --- |
| TTFT | Time To First Token，从请求发出到收到第一个 token 的时间，是 Prefix Caching 最直接影响的指标 |
| E2E Latency | 端到端响应时间，从请求发出到完整响应结束的总耗时 |
| P50 / P95 | 中位数延迟和尾部延迟，用于观察整体体验和高延迟请求 |
| Throughput | 单位时间完成的请求数或生成 token 数 |
| TPOT | Time Per Output Token，近似衡量 decode 阶段平均生成速度 |
| Prefix 路由集中率 | 同一 prefix key 被路由到同一实例的比例 |
| 实例负载分布 | 各 vLLM 实例处理请求数、成功数、失败数和选择比例 |

## 目录说明

```text
.
├── forwarder.py                  # 路由转发器主程序
├── config.example.yaml            # 路由器配置模板
├── requirements.txt               # Python 依赖
├── APPLY_GUIDE.md                 # 使用和提交说明
├── scripts/
│   ├── start_vllm_8000.sh         # 启动第 1 个 vLLM 实例
│   ├── start_vllm_8001.sh         # 启动第 2 个 vLLM 实例
│   ├── start_router.sh            # 启动 Forwarder 路由层
│   └── smoke_test.sh              # 最小接口连通性测试
├── tools/
│   ├── generate_workload.py       # 生成四类测试负载
│   ├── benchmark_router.py        # 并发压测并记录 TTFT/E2E/TPOT 近似值
│   └── analyze_results.py         # 汇总 p50/p95、吞吐量和成功率
├── workloads/                     # 示例负载文件
├── docs/
│   ├── architecture.md            # 系统架构说明
│   ├── experiment_design.md       # 实验设计与指标说明
│   └── principles.md              # KV Cache、Prefix Caching 和路由策略原理
└── tests/
    └── test_prefix_router.py      # 路由策略单元测试
```

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果当前环境还没有安装 vLLM，需要根据 CUDA、PyTorch 和 GPU 条件单独安装 vLLM。显存较小时可以优先使用 `Qwen/Qwen2.5-0.5B-Instruct` 或 `Qwen/Qwen2.5-1.5B-Instruct` 验证流程。

### 2. 准备配置

```bash
cp config.example.yaml config.yaml
```

默认配置中，Forwarder 监听 `9000` 端口，后端两个 vLLM 实例分别监听 `8000` 和 `8001`。

### 3. 启动两个 vLLM 实例

分别打开两个终端运行：

```bash
bash scripts/start_vllm_8000.sh
```

```bash
bash scripts/start_vllm_8001.sh
```

默认模型为：

```bash
Qwen/Qwen2.5-1.5B-Instruct
```

显存紧张时可以切换到更小模型：

```bash
MODEL=Qwen/Qwen2.5-0.5B-Instruct bash scripts/start_vllm_8000.sh
MODEL=Qwen/Qwen2.5-0.5B-Instruct bash scripts/start_vllm_8001.sh
```

### 4. 启动路由层

第三个终端运行：

```bash
bash scripts/start_router.sh
```

### 5. 最小验证

```bash
bash scripts/smoke_test.sh
```

也可以直接查看某条请求会被路由到哪个实例：

```bash
curl -s http://127.0.0.1:9000/router/debug_route \
  -H "Content-Type: application/json" \
  -d '{
    "model":"qwen2.5-1.5b",
    "routing":{"prefix_key":"rag_doc_A","route_strategy":"prefix_hash"},
    "messages":[{"role":"user","content":"请解释什么是 KV Cache。"}]
  }' | python -m json.tool
```

## 运行实验

### 1. 生成测试负载

```bash
python tools/generate_workload.py --output-dir workloads --model qwen2.5-1.5b --n 40
```

生成的负载文件包括：

```text
workloads/random_qa.jsonl
workloads/shared_system.jsonl
workloads/rag_shared_doc.jsonl
workloads/multi_turn.jsonl
```

### 2. 对比多种路由策略

```bash
mkdir -p results

python tools/benchmark_router.py \
  --base-url http://127.0.0.1:9000 \
  --workload workloads/rag_shared_doc.jsonl \
  --strategies random round_robin prefix_hash least_inflight prefix_load_balance smart_hotspot \
  --concurrency 4 \
  --repeat 1 \
  --output results/rag_benchmark.jsonl
```

### 3. 汇总结果

```bash
python tools/analyze_results.py \
  --input results/rag_benchmark.jsonl \
  --output results/rag_summary.csv
```

输出字段包括请求数、成功率、TTFT p50/p95、E2E p50/p95、TPOT 近似值和吞吐量。

## 请求格式

Forwarder 兼容以下接口：

- `POST /v1/chat/completions`
- `POST /v1/completions`
- `GET /healthz`
- `GET /router/stats`
- `POST /router/debug_route`
- `GET /router/request_logs`

为了做可控实验，可以在请求体中增加 `routing` 字段：

```json
{
  "model": "qwen2.5-1.5b",
  "routing": {
    "route_strategy": "prefix_hash",
    "prefix_key": "rag_doc_A"
  },
  "messages": [
    {"role": "system", "content": "你是一个严谨的技术助手。"},
    {"role": "user", "content": "解释 Prefix Caching 的作用。"}
  ],
  "max_tokens": 128,
  "temperature": 0
}
```

`routing` 字段只用于路由决策，Forwarder 转发给 vLLM 前会自动删除它。

## Prefix Key 提取规则

如果请求没有显式提供 `routing.prefix_key`，Forwarder 会按以下优先级自动提取：

1. `routing.prefix_key`
2. `messages` 中的 `system` 内容
3. `rag.document` / `rag.doc` / `rag.context`
4. `messages` 中的 `user` 内容
5. `prompt`

在严格对比实验中，推荐显式使用 `routing.prefix_key`，这样可以更清楚地解释路由集中率和性能变化。

## 实验设计建议

可以从以下维度扩展实验矩阵：

- 路由策略：`random`、`round_robin`、`prefix_hash`、`least_inflight`、`prefix_load_balance`、`smart_hotspot`。
- 共享前缀比例：0%、25%、50%、75%、100%。
- 前缀长度：短前缀、中等前缀、长前缀。
- 并发负载：1、4、8、16，具体根据 GPU 和模型大小调整。
- 输出长度：固定 `max_tokens`，避免输出长度差异干扰 TTFT 和 E2E 统计。

预期现象是：在固定 system prompt、RAG 共享文档和多轮对话场景中，`prefix_hash` 更容易降低 TTFT；在随机问答场景中，由于请求之间几乎没有共享前缀，收益可能不明显。若某类前缀过热，`prefix_hash` 可能牺牲部分负载均衡，需要结合 P95 延迟和实例选择比例共同分析；此时可以观察 `least_inflight`、`prefix_load_balance` 和 `smart_hotspot` 是否能改善尾延迟和实例负载分布。

## 后续优化方向

1. 增加不同共享前缀比例和不同前缀长度的系统化实验。
2. 补充可视化脚本，绘制 TTFT、吞吐量、路由集中率和实例负载分布图。
3. 对接 vLLM metrics，直接记录 Prefix Cache 命中相关指标。
4. 在 `smart_hotspot` 基础上继续加入更细粒度的热点分级、虚拟节点或负载阈值回退机制。
5. 扩展到更多 vLLM 实例和更大模型，观察策略在真实部署规模下的稳定性。

## 参考资料

- vLLM Documentation: https://docs.vllm.ai/en/latest/
- vLLM Automatic Prefix Caching: https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/
- vLLM OpenAI-Compatible Server: https://docs.vllm.ai/en/latest/serving/openai_compatible_server/
- PagedAttention: Efficient Memory Management for Large Language Model Serving with PagedAttention, SOSP 2023.
- Ray Serve Prefix-aware Routing: https://docs.ray.io/en/latest/serve/llm/user-guides/prefix-aware-routing.html
- SGLang: Efficient Execution of Structured Language Model Programs, arXiv:2312.07104.
- Orca: A Distributed Serving System for Transformer-Based Generative Models, OSDI 2022.
