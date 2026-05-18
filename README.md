# vLLM 最小经验路由转发器

本项目是一个面向 vLLM 的最小 Python 转发器。
它会把每个请求转发到“对当前问题经验分最高”的实例。

## 功能范围（最小版）

- 仅保留“基于经验分”的路由。
- 保留上游失败后的候选实例重试回退。
- 不包含负载均衡策略。
- 不包含基于延迟的调度策略。
- 不包含基于健康检查结果的路由决策。

## 路由逻辑

1. 从用户问题中提取关键词（支持 `messages` 或 `prompt`）。
2. 对每个实例计算经验分：关键词经验分的平均值。
3. 优先选择经验分最高实例；若遇到可重试错误则切到下一候选实例。
4. 请求完成后在线更新经验：
- 成功：关键词经验分增加。
- 失败：关键词经验分衰减。

## 接口

- `POST /v1/chat/completions`
- `POST /v1/completions`
- `GET /healthz`
- `GET /router/stats`

## 快速开始

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 修改 `config.yaml` 中的 `instances[*].base_url` 为你的 vLLM 实例地址。

3. 启动服务：

```bash
python forwarder.py --config config.yaml
```

## 最小验证

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"Qwen/Qwen2.5-7B-Instruct\",\"messages\":[{\"role\":\"user\",\"content\":\"请解释 Transformer 里的 KV Cache 原理\"}]}"
```
