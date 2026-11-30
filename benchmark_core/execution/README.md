# 远程执行（SSH）

这是设备2 上的 Skill 驱动 119 执行机的最小层：在远端跑声明的步骤、收集日志与退出码，再把整个 attempt 目录取回到设备2 归档。它**不包含**环境准备、模型运行、性能采集的脚本本身（P1-02～P1-04 仍在计划中）。

## 合同

```json
{
  "execution": {
    "transport": "ssh",
    "host": "bench-119",
    "work_root": "/srv/recbench/runs",
    "python": "python3",
    "container": {"name": "torch-npu", "work_root": "/workspace/recbench"}
  }
}
```

`transport=local` 保持原样（执行机就是运行 Skill/CLI 的机器）。`host` 必须是已有 SSH 配置别名；`work_root` 必须是远端绝对 POSIX 路径；`python` 默认 `python3`。

`container` 可选：给出正在运行的容器名与**容器内**工作目录，步骤会以 `docker exec -w <容器内 attempt 目录> <name> <argv>` 执行。宿主的 `work_root` 必须 bind-mount 到容器的 `work_root`，否则产物无法取回；`preflight` 会检查容器在运行、镜像、挂载与容器内 Python。

## 命令

```console
python -m benchmark_core.execution preflight --ssh-host bench-119 --work-root /srv/recbench/runs

cat > steps.json <<'EOF'
[
  {"name": "prepare", "command": ["python3", "scripts/prepare_env.py"], "timeout_seconds": 1800},
  {"name": "run", "command": ["python3", "scripts/train_smoke.py"], "cwd": "work", "timeout_seconds": 3600}
]
EOF

python -m benchmark_core.execution run --ssh-host bench-119 --work-root /srv/recbench/runs \
  --container-name torch-npu --container-work-root /workspace/recbench \
  --run-id r1 --attempt-id attempt-1 --steps-file steps.json
python -m benchmark_core.execution fetch --ssh-host bench-119 --work-root /srv/recbench/runs \
  --run-id r1 --attempt-id attempt-1 --root benchmark-results/archive
python -m benchmark_core.archive publish --root benchmark-results/archive --run-id r1 --attempt-id attempt-1
```

`run` 在远端 `<work_root>/<run_id>/<attempt_id>/` 下按顺序执行步骤：

- 每步是 argv 数组，不经过 shell；`cwd` 必须是 attempt 内的相对目录；
- stdout+stderr 写入 `logs/<step>.log`，结果写入 `steps.json`；
- 非零退出或超时会停止后续步骤，返回 `status=failed`（退出码 3）；
- 传输/参数错误返回退出码 2，`preflight` 检查远端 Python、目录可写与剩余空间。

`fetch` 用 `scp -r` 把该 attempt 目录复制到本地 staging；随后用已有的 `publish` 校验并原子发布，归档协议与本地一致。

## 容器模式（docker exec）

- 自动步骤**不带 `-it`**：`-t` 会引入终端控制字符，`-i` 也没有必要；helper 使用普通的 `docker exec`。
- 步骤在容器内执行，stdout/stderr 由宿主的 `docker exec` 捕获并写入宿主 `logs/<step>.log`。
- 产物写入容器内挂载目录，等同于写宿主 `work_root`，所以 `fetch` 能直接取到；未挂载的路径不会被收集。
- `preflight` 会返回容器名、镜像 digest、镜像名、容器内 Python 版本；容器未运行或挂载不匹配会直接失败。
- 暂不管理容器生命周期：容器需预先启动或复用（与 `docker exec -it <name> bash` 的用法一致）。镜像登记、启动命令与人工检查见[人工容器环境](../../docs/manual-container-environment.md)，P1-02 再自动化。

## 安全边界

- 远端只接收步骤 argv 与固定的 work root，不接受任意 shell 字符串；`cwd` 越界会被拒绝。
- payload 以 base64 JSON 通过 SSH 环境变量传入，helper 从 stdin 读取，不落盘临时脚本。
- 凭据来自本机既有 SSH 配置；不写入配置、日志或归档。
- `fetch` 拒绝覆盖已有内容的 staging，避免把两次运行的证据混在一起。

## 当前边界

- 只用本地 `fake ssh` / `fake scp` 替身测试过，**尚未连接真实 119 执行机**；真实联调归设备2。
- 不实现设备池、排队、并发租约；一次只针对一个 host 与 work root。
- 不含三步脚本、容器镜像与数据准备；这些决定仍属于 P1-02～P1-04。

## 测试

```console
python -m unittest benchmark_core.execution.tests.test_remote -v
```

覆盖：preflight、步骤成功/失败/停止、日志与 `steps.json`、取回后发布并校验、远端目录缺失、非空 staging 拒绝、参数与步骤合同校验、CLI 覆盖；全部使用本地命令替身。
