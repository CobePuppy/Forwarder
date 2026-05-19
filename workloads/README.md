# Workloads

运行下面命令生成实验负载：

```bash
python tools/generate_workload.py --output-dir workloads --model qwen2.5-1.5b --n 40
```

生成文件：

- `random_qa.jsonl`：普通随机问答，没有明显共享前缀；
- `shared_system.jsonl`：固定 system prompt；
- `rag_shared_doc.jsonl`：共享 RAG 文档片段；
- `multi_turn.jsonl`：共享多轮对话历史。
