# 人工容器环境（P1-02 人工优先方案）

首期不实现镜像拉取与容器生命周期。执行机（119）上的容器由人启动或复用，本平台只负责**登记与校验**：容器名、镜像 digest、挂载、容器内 Python 版本，以及后续的 torch/torch_npu 检查。

## 1. 已有容器（推荐）

如果容器已经在运行（例如用 `docker exec -it ly_gr_1016 bash` 的那种），不需要重建，直接登记：

```console
python -m benchmark_core.execution preflight \
  --ssh-host 119 --work-root /home \
  --container-name ly_gr_1016 --container-work-root /home
```

`preflight` 会通过 `docker inspect` 校验并返回：

- 容器是否在运行；
- 镜像名与镜像 digest（`bdcd26…` 这种不可变身份）；
- 宿主 `--work-root` 是否真的 bind-mount 到容器 `--container-work-root`；
- 容器内 Python 版本与剩余空间。

在 workflow 里把同一组值写进 `execution`：

```json
{
  "execution": {
    "transport": "ssh",
    "host": "119",
    "work_root": "/home",
    "python": "python3",
    "container": {"name": "ly_gr_1016", "work_root": "/home", "python": "python3"}
  }
}
```

## 2. 需要新起容器时

按项目镜像与设备条件启动；下面是**模板**，设备、镜像与挂载按实际替换：

```bash
docker run -d --name <容器名> --ipc=host \
  -v <宿主工作目录>:<容器工作目录> \
  --device=/dev/davinci0 --device=/dev/davinci_manager \
  --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  <镜像>@sha256:<digest> sleep infinity
```

要点：

- 工作目录必须 **bind-mount**，否则容器内产物无法被 `fetch` 取回；
- 镜像用 digest 而不是可变 tag；如果只能复用已有镜像，至少记录 `docker inspect` 返回的 digest；
- 设备节点、驱动挂载、`--ipc`/共享内存按 Ascend 或 CUDA 的实际要求设置；
- 启动后同样跑一遍第 1 节的 `preflight` 记录身份。

## 3. 容器内环境检查（人工）

```bash
docker exec <容器名> python3 -V
docker exec <容器名> python3 -c "import torch; print(torch.__version__)"
docker exec <容器名> python3 -c "import torch_npu; print(torch_npu.__version__)"   # Ascend
docker exec <容器名> npu-smi info                                                # Ascend
```

把输出作为环境证据保留；`preflight` 目前只自动记录 Python 版本与镜像 digest，其余版本先人工核对。

## 4. 边界与后续

- 不自动 `docker pull`、不自动 `docker rm`/重建容器；容器故障或需要换镜像时由人工处理；
- 镜像 digest、挂载与版本以 `preflight` 输出为准，人工记录到运行说明或 issue；
- 真正的环境配方自动化（固定 digest、启动、版本核对、smoke）仍属于 P1-02，后续再做。

## 5. 参考：本次真实联调

2026-11-30 在设备2 → 119 上完成的联调（rec-models-fork#5）：

| 项 | 值 |
|---|---|
| 容器 | `ly_gr_1016`（root） |
| 镜像 | `a5_server_test:0902`，digest `bdcd26aa75c00135dd79e6256cfc7cc8f5b955b863d6c7bba1ce755ff6f0bfe4` |
| 挂载 | `/home` → `/home`（bind-mount） |
| 容器内 Python | 3.11.0 |
| 宿主工作目录 | `/home`（独立数据盘，约 6.9 T） |

同一参数在后续命令中复用：

```console
python -m benchmark_core.execution run \
  --ssh-host 119 --work-root /home \
  --container-name ly_gr_1016 --container-work-root /home \
  --run-id <run_id> --attempt-id <attempt_id> --steps-file steps.json
```
