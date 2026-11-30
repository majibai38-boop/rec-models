# 运行编排

一条命令把已有能力串起来，作为 Skill 的执行入口：

```text
解析 workflow → 预检（SSH/容器）→ 按步骤执行 → 写 manifest 阶段 → 取回产物 → 校验发布
```

它不包含环境搭建、模型定义与测量协议本身；这些步骤由调用方以 argv 形式传入（P1-02～P1-04 的脚本后续固定）。

## 用法

```console
python -m benchmark_core.runner run \
  --workflow benchmark_catalog/workflows/dlrm-small-local.json \
  --run-id r1 \
  --steps-file steps.json
```

`steps.json` 与执行层格式一致：

```json
[
  {"name": "prepare", "command": ["python3", "scripts/prepare.py"], "timeout_seconds": 1800},
  {"name": "run", "command": ["python3", "scripts/train_smoke.py"], "cwd": "work", "timeout_seconds": 3600}
]
```

SSH/容器参数来自 workflow 的 `execution`；测试或自定义部署可用 `--ssh-command` / `--scp-command` 覆盖（JSON 数组）。

## 行为

1. **解析**：读取 workflow，得到 archive 根目录、execution（local 或 ssh+container）与 target；
2. **预检**：`transport=ssh` 时先跑 `preflight`，校验容器/挂载/Python，结果写成 `logs/preflight.json`；
3. **执行**：按步骤运行；`transport=ssh` 在远端（或容器内）执行，`local` 在本机执行；每步日志写 `logs/<step>.log`；
4. **manifest**：写入 `manifest.json`，`prepare`（ssh 为 succeeded，local 为 skipped）、`run` 为 succeeded/failed，`measure`/`profile` 暂为 `skipped`；
5. **取回与发布**：ssh 用 `scp` 取回 attempt 到本地 staging，然后走归档 `publish` 校验并原子发布；
6. **结果**：失败实验同样归档（run 阶段 failed、result invalid），不会丢弃证据。

退出码：`0` 通过；`3` 步骤失败（已归档）；`2` 配置/传输错误。

## 边界

- 不实现环境准备、模型短跑与性能采集的具体脚本；`measure`/`profile` 阶段目前是 `skipped`，`result=not_measured`；
- 解析阶段可能因缺少快照而 `admission=blocked`，这是预期：容器由人工提供，`run` 仍会执行并记录；
- 不实现调度、排队、多设备分配；一次针对一个 workflow 的一个 run。

## 测试

```console
python -m unittest benchmark_core.runner.tests.test_orchestrator -v
```

覆盖：ssh 执行 + 容器参数传递后的发布与 manifest、失败步骤归档、local 执行、attempt 自动递增、步骤校验、CLI；使用本地 ssh/scp 替身。
