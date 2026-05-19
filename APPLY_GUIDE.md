# 如何把本更新包合并到你的 Forwarder 仓库

假设你已经把原仓库克隆到本地：

```bash
git clone https://github.com/CobePuppy/Forwarder.git
cd Forwarder
```

把本压缩包解压后，将其中所有文件复制到仓库根目录，覆盖同名文件：

```bash
cp -r /path/to/Forwarder_update/* .
chmod +x scripts/*.sh
```

然后检查改动：

```bash
git status
git diff -- README.md config.example.yaml requirements.txt forwarder.py
```

本更新包不会覆盖你的 `config.yaml`，因为 `.gitignore` 已经建议把真实本地配置排除出版本控制。推荐只提交 `config.example.yaml`。

提交示例：

```bash
git add README.md forwarder.py config.example.yaml requirements.txt .gitignore scripts tools workloads docs tests APPLY_GUIDE.md
git commit -m "Improve prefix-cache-aware router prototype and experiments"
git push
```
