# vLLM Prefix Cache 感知路由转发器

本项目是一个面向 vLLM 的 Python 转发器，实验主线是：
同一类前缀尽量路由到同一实例，从而提高 Prefix Cache 命中。

## 已实现能力

- 支持 3 种路由策略：`random` / `round_robin` / `prefix_hash`
- 优先读取 `body.routing.prefix_key`
- 若无 `prefix_key`，自动从 `system prompt` 或 `user prompt` 提取前缀
- 转发到 vLLM 前自动删除 `body.routing`
- 新增 `POST /router/debug_route`，返回：
  - `strategy`
  - `prefix_key`
  - `backend_index`
  - `target_backend`
- 每次请求记录关键日志字段：
  - `request_id`
  - `strategy`
  - `prefix_key`
  - `backend_index`
  - `start_time`
  - `end_time`

## 配置说明

`config.yaml` 关键字段：

```yaml
routing:
  route_strategy: "prefix_hash" # random | round_robin | prefix_hash
  prefix_max_chars: 120
  request_log_size: 2000
```

## 接口

- `POST /v1/chat/completions`
- `POST /v1/completions`
- `POST /router/debug_route`
- `GET /router/stats`
- `GET /router/request_logs`
- `GET /healthz`

## 快速开始

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 修改 `config.yaml`：
- `instances[*].base_url` 指向你的 vLLM 实例地址
- `routing.route_strategy` 设置实验策略

3. 启动服务：

```bash
python forwarder.py --config config.yaml
```

## 调试路由示例

```bash
curl http://127.0.0.1:8080/router/debug_route \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"Qwen/Qwen2.5-7B-Instruct\",\"routing\":{\"route_strategy\":\"prefix_hash\",\"prefix_key\":\"patient:123|chief:腹痛\"},\"messages\":[{\"role\":\"user\",\"content\":\"请给出处理建议\"}]}"
```

## 说明：Stream 模式 TTFT

`stream=true` 的 TTFT（首 token 时间）建议由客户端压测脚本记录。
转发器会记录请求开始和结束时间，但 TTFT 属于流式客户端侧观测指标，建议在压测脚本中单独采集。

示例脚本：

```bash
python scripts/ttft_benchmark.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --prompt "请解释一下前缀缓存复用机制" \
  --count 10 \
  --strategy prefix_hash \
  --prefix-key "patient:123|chief:腹痛"
```
