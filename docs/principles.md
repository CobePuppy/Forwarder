# 技术原理说明

## 1. LLM 在线推理流程

LLM 在线推理通常可以拆成两个阶段：Prefill 和 Decode。

Prefill 阶段会一次性处理完整输入 prompt，并为后续生成计算 KV Cache。输入越长，prefill 计算越重。RAG 文档问答、多轮对话、长 system prompt 都会让 prefill 成本变高。

Decode 阶段是自回归生成过程，模型每次生成一个 token，再把这个 token 接到上下文后继续生成。Decode 的耗时和输出长度关系更大。

## 2. KV Cache

Transformer 在生成过程中会反复使用历史 token 的 Key 和 Value。如果每生成一个新 token 都重新计算所有历史 token 的 Key/Value，会造成大量重复计算。因此推理框架会缓存历史 token 的 Key/Value，这就是 KV Cache。

KV Cache 可以显著减少 decode 阶段的重复计算，但它也会占用显存。vLLM 的 PagedAttention 就是围绕 KV Cache 显存管理提出的重要优化。

## 3. Prefix Caching

Prefix Caching 的核心思想是：如果新的请求和之前的请求拥有相同前缀，那么这部分前缀的 KV Cache 可以复用，避免重复 prefill。

典型收益场景包括：

1. 多个问题共享同一个长 system prompt；
2. 多个问题围绕同一个 RAG 文档提问；
3. 多轮对话中，每一轮都包含之前的对话历史；
4. 批量任务中模板前缀相同、变量部分不同。

## 4. 为什么需要路由层

单个 vLLM 实例内部可以复用自己的 Prefix Cache，但多个实例之间默认不共享缓存。如果请求被平均分散到不同实例，同一前缀可能在每个实例都重复 prefill 一遍。路由层的作用是从系统入口处做一个轻量决策，把相同前缀请求尽量导向同一实例。

## 5. 路由策略

### Random Routing

随机选择一个实例。这种策略实现最简单，但完全不考虑前缀，也不保证负载严格均衡。

### Round-Robin Routing

按顺序轮流选择实例。这种策略能让请求数量更均匀，但会把同一前缀请求分散到不同实例，不利于 Prefix Cache 复用。

### Prefix-Hash Routing

先提取请求前缀，再对前缀做哈希，最后用哈希结果选择实例。这样相同前缀通常会进入同一实例，从而提高缓存复用概率。

### Least-In-Flight Routing

选择当前活跃请求数最少的实例。它不关心前缀，目标是降低单个实例排队压力，适合作为动态负载均衡策略。

### Prefix Load Balance Routing

先使用 Prefix-Hash Routing 得到偏好的实例，再检查该实例是否明显比最空闲实例更忙。如果差值超过 `load_balance_threshold`，就回退到当前更空闲的实例。它用于观察 Prefix Cache 局部性和负载均衡之间的折中。

### Smart Hotspot Routing

在内存中为每个 prefix key 维护一个滑动时间窗口，默认统计最近 60 秒内的请求次数。如果窗口计数低于 `hotspot_threshold`，请求继续使用 Prefix-Hash Routing，保证同前缀请求尽量命中同一实例缓存。如果窗口计数达到阈值，该前缀会被视为热点，路由器临时打破哈希绑定，改用 Least-In-Flight Routing 把请求分散到当前负载更低的实例。

旧请求记录会随窗口滑动自动过期，所以热点前缀降温后会恢复普通哈希路由。后台清理任务还会定期删除长期未访问的 prefix key 计数器，避免内存持续增长。

## 6. 本项目不做什么

中期阶段本项目不修改 vLLM 内核，不直接访问 KV Cache，不实现跨实例 KV Cache 迁移，也不做复杂的分布式缓存系统。项目重点是验证一个可实现、可部署、可压测、可解释的轻量级外部路由原型。
