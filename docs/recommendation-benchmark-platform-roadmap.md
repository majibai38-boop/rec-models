# 推荐模型 Benchmark 平台实施计划

更新日期：2026-11-25。以[第一阶段方案](recommendation-benchmark-platform-proposal.md)为准。本版用 P1 任务替代原 M0 → M4 的首期排程，短期只交付 **Skill 驱动的环境搭建 → 模型运行 → 性能采集，以及本机/指定机器归档和只读 Web 浏览**。本次是计划调整，不表示新增能力已经实现。

## 已有基础与仍待验证的事项

| 基础 | 当前状态 | 第一阶段用途 |
|---|---|---|
| 配置化设备盘点 | 已实现；有 Windows 主机采集及合成 GPU/NPU 测试；实际执行节点仍待验收 | 环境准备前探测机器、设备与版本 |
| 环境配方与离线规划 | 已实现严格合同、兼容性规则、矩阵展开和指纹；示例仍为 draft | 复用结构检查与正式测量前准入 |
| Benchmark 分支边界 | 已移除历史分析/估算实现，旧本地内容已备份 | 独立建设三步流程与归档浏览 |
| 当前回归 | 43 项盘点/规划测试已通过（2026-11-25 清理验收） | 后续改动时保护既有协议；不替代真实 GPU/NPU 测试 |

首个模型继续采用小型 DLRM，单卡、FP32、eager、固定步数 train step。一个 target 即可运行；先完成一个可用后端的闭环，再验证另一个后端。CUDA/Ascend 的支持声明逐项随真实硬件验收更新，不把“双端同时可用”作为每次运行的前提。

## 第一阶段任务与验收

| 任务 | 内容 | 依赖 | 完成证据 |
|---|---|---|---|
| P1-01 | Skill 主流程与最小运行/归档合同 | 现有 inventory/planning | 三步输入输出、阶段状态和失败分支明确；合同 round-trip 通过 |
| P1-02 | 环境搭建 | P1-01、可访问执行节点 | 真实设备盘点、已固定配方、环境准备及 smoke 日志 |
| P1-03 | 模型运行 | P1-02 | 小型 DLRM 在指定设备短跑，输入/状态可恢复，数值检查有记录 |
| P1-04 | 性能采集 | P1-03 | 正式测量原始样本、可复算指标及可选独立 trace |
| P1-05 | 本地与指定机器归档 | P1-01；真实端到端依赖 P1-04 | 默认本机和 SSH 归档通过，完整性校验、冲突和失败重试可验证 |
| P1-06 | Web 浏览与演示验收 | P1-05 | 浏览性能、预览日志/JSON、下载 trace；Skill 返回实际可访问链接 |

P1-05 可先用明确标识的测试产物实现归档，P1-06 可用同一合同开发页面；软件测试样例不计为真实性能结果。以交付批次推进，不继续沿用原 6–8 周的大平台首期承诺。

### P1-01：Skill 主流程与合同

- [ ] 新增 `skills/rec-benchmark/`，描述参数收集、三步调用、结构化错误处理、归档与结果返回；具体动作调用统一 Python 脚本。
- [ ] 定义独立 `recbench.workflow/v1`：引用 BenchmarkSpec、节点/环境配置，选择一个 target，配置归档目的地和 profiling 开关；不直接向严格 v1 BenchmarkSpec 添加未知字段。
- [ ] 明确执行默认本机；归档默认启动 Skill/CLI 的宿主机及入口工作区下 `benchmark-results/archive`，远端用 SSH 别名和绝对目录单独配置。
- [ ] 定义最小 `RunManifest / Metric / Artifact`：run/attempt、来源与指纹、阶段状态、指标单位/范围/有效性、文件相对路径/大小/hash。
- [ ] 明确分层校验：先环境准备，再生成数据/初始状态 hash 和 pilot 步数，正式测量前完整准入；原始请求与 resolved spec 分开保存。
- [ ] 确定设备本地互斥锁、超时、退出码和中断记录；重新运行用新 attempt，归档重试复用原 attempt。

验收：缺失/非法参数有明确原因；单目标不要求伪造另一端快照；阶段成功必须由脚本结果和实际产物证明；Skill 不是仅返回手工执行建议。第一阶段不承诺无人值守后台续跑。

**P1-01 实施进度（2026-11-26）：** 已实现 `benchmark_core/workflow/` 合同层：`recbench.workflow/v1` 校验与单目标解析（`check` / `resolve`）、原始请求与 `resolved_spec.json` 分开保存并复用 planning 的离线计划、五段分层准入（structure / environment / workload_state / pilot / measurement）、最小 `RunManifest / Metric / Artifact` 合同、设备本地互斥锁、退出码与中断记录，以及 `skills/rec-benchmark/SKILL.md` 流程骨架。执行合同测试 23 项、既有盘点/规划测试 43 项通过。环境准备、模型短跑、性能采集与归档脚本仍未实现，Skill 目前只能完成校验与解析，因此 P1-01 保持未勾选。

**P1-01 外部验证（2026-11-28）：** caw mode2 在 119 宿主机（device2）验证提交 `9615411`，9 项离线验收全部通过：4 项结构检查（workflow、planning spec、CUDA/Ascend 配方）、4 项单元测试（全量、inventory、planning、workflow）和 `workflow resolve` round-trip；0 文件修改，报告 `local_passed`，证据为 caw issue #37。同一提交在本机实测 66 项单测通过（28 + 15 + 23）。本验证只覆盖离线配置、测试与解析，不含 GPU/NPU 执行，也不改变 P1-01 的未勾选状态；环境搭建、模型运行、性能采集与归档仍待实现。

### P1-02：环境搭建

- [ ] 复用 inventory 采集当前节点；记录真实设备身份、OS、驱动、固件和可见性。
- [ ] 首期采用锁定容器镜像；为 CUDA/Ascend 分别登记目标设备适用的精确版本、兼容性依据、镜像 digest 与启动参数。
- [ ] 实现环境准备脚本：检查宿主机前提、拉取镜像（或受控构建并固定 digest）、设备透传、容器内包版本核对与算子 smoke。
- [ ] Skill 调用脚本并归档配置、版本与日志；已满足配方时复用，配置变更时重新检查。宿主机驱动升级保留为人工前提。

验收：环境可复现、容器内实际版本有证据；缺驱动/容器工具、无设备、配方冲突时停止并给出具体原因；不将采集器 Python 的包版本当作执行容器版本。

**P1-02 人工优先（2026-11-30）：** 首期不实现镜像拉取与容器生命周期。执行机容器由人工启动或复用，平台用 `preflight` 登记容器名、镜像 digest、bind-mount 与容器内 Python（步骤见[人工容器环境](manual-container-environment.md)）；真实联调使用容器 `ly_gr_1016`、镜像 `a5_server_test:0902`（digest `bdcd26…f0bfe4`）、`/home` bind-mount、容器内 Python 3.11.0。torch / torch_npu / CANN 版本与算子 smoke 目前为人工检查，P1-02 保持未勾选。

### P1-03：模型运行

- [ ] 实现小型 DLRM adapter、参数校验、固定输入生成和 checkpoint/optimizer/RNG/数据游标保存与恢复。
- [ ] 实现 CUDA/Ascend 设备选择与短跑；保存源码/数据/状态 hash，验证 forward、loss、backward 与更新。
- [ ] 为模型定义数值检查依据和容差，记录实际目标设备，拒绝静默 CPU fallback。
- [ ] Skill 在环境准备成功后调用短跑，保存 stdout/stderr、时长、退出码及失败证据。

验收：实际目标设备运行成功；相同初始状态和输入可重放；不支持的算子、OOM、数值失败都能保留证据；合成数据不冒充业务质量验收。

### P1-04：性能采集

- [ ] 实现独立 pilot，冻结测量 N 和协议；建议起点 warmup 50、5 次重复，记录各次实际步数/样本数和窗口时长。
- [ ] 每次重复恢复完整训练状态；计时窗口前后正确同步；优先完成明确的 end-to-end scope。
- [ ] 输出吞吐、窗口均摊 step 时间、可用内存峰值和原始样本；中位数/min/max 由同一脚本复算。
- [ ] 提供可选独立 profiling 重放：保存原始 trace、采集配置和元数据，不在正式测量中开启 profiler。
- [ ] 将 measure/profile/正确性状态分别写入 manifest；不支持的指标为 null 加原因，不生成伪造 P95/P99 或成绩。

验收：至少一个真实后端跑出可复算成绩，另一个按硬件可用性独立记录验收；宣称支持的 profiling 后端也要有真实 trace。采集失败不删除正式测量，质量未通过的结果不能显示成有效 benchmark。需要跨设备倍率时另查 workload 条件一致性。

### P1-05：本地与指定机器归档

- [ ] 实现本地暂存 → 完整性清单 → 归档发布，默认落入口机器的 `benchmark-results/archive`。
- [ ] 支持 `archive.transport=ssh`，通过已有 SSH/SFTP 将产物发送到指定机器；远端用轻量 Python helper 校验与原子发布，无常驻 Agent。
- [ ] 预检远端连接/目录权限/空间；临时上传和最终发布隔离，只有校验完成才发布 COMPLETE。
- [ ] 相同 run/attempt 和相同内容重试幂等；不同内容不得覆盖；传输失败保留本地证据并支持单独重试。
- [ ] 失败实验也可归档，manifest 明确缺失项；归档完成与模型/测量成功分别记录。
- [ ] Skill 返回归档位置和传输结果；只有配置了实际部署的 Web 地址时返回该运行的浏览链接。

验收：默认本机可用；指定 SSH 机器可查到同一组已校验文件；断线、损坏、空间不足、同 ID 内容冲突能明确报错；重试归档不重跑 benchmark。SSH 传输成功本身不足以认定归档成功。

**P1-05 本地与 SSH 进度（2026-11-30）：** 已实现 `benchmark_core/archive/`：staging / published 目录协议、`new` / `publish` / `verify` 命令、`artifacts.json` 与 `COMPLETE` 标记、发布前重新校验、相同内容幂等重试与不同内容冲突拒绝、失败实验归档；并实现 `transport=ssh`：`preflight` 检查远端目录与空间、`scp -r` 上传、通过 SSH stdin 运行只含标准库的远端 helper 重新校验后原子发布，本地 staging 保留。归档测试 22 项（13 本机 + 9 SSH）通过。`a5d02ef` 已随仓库在 119 通过 task_manifest 验证（101 项，caw issue #45），但 **SSH 仍未连接真实目标**，Web 索引属于 P1-06，因此 P1-05 保持未勾选。

**P1-05 外部验证（2026-11-30）：** caw mode2 在 119 宿主机（device2）验证 `b2781c0`，11 项验收全部通过：4 项结构检查、4 项单测（全量 / inventory / planning / workflow）、`unittest-archive`、`unittest-benchmark-core-full` 与 `workflow resolve` round-trip；0 文件修改，报告 `local_passed`，证据为 caw issue #40（#38/#39 是当时代理断连造成的环境失败）。本验证仍属离线软件验证，不含 SSH 传输、GPU/NPU 执行或 Web。

### P1-06：只读 Web 与完整演示

- [ ] 新增轻量 `benchmark_web`，直接读取配置的本地归档根目录；列表只索引已完整发布的归档，不依赖数据库。
- [ ] 列表支持模型、设备/后端、时间与状态筛选；详情展示配置、环境、测量范围、质量状态、重复结果和原始值。
- [ ] 按 artifacts 清单提供文件列表、JSON/文本日志预览和 trace/其他文件下载；不提供写入、删除或任务执行接口。
- [ ] 文件读取验证路径边界与实际文件，阻止路径穿越/符号链接越界；预览以文本显示，不执行归档 HTML。
- [ ] 默认本机监听，记录如何在归档机器部署；指定远端归档时，其 Web 服务读取远端本地目录，浏览器通过 HTTP 访问。
- [ ] 完成 Skill 三步 → 默认本机归档 → Web 浏览，以及 Skill 三步 → 指定 SSH 机器归档 → 该机器 Web 浏览的演示。

验收：网页数据与归档 JSON 一致；失败、跳过、缺失和无效结果有明确展示；删除/重建可选索引不会丢原始结果；未启动 Web 时 Skill 返回归档位置而非伪造链接。

**P1-06 本地进度（2026-11-30）：** 已实现 `benchmark_web/`：标准库只读 HTTP 服务，扫描 `runs/` 并复用归档校验；列表支持 `q` / `status` 筛选，详情展示归档状态、阶段、指标与文件；文本/JSON 预览、二进制下载；文件读取限定 `artifacts.json` 清单并阻止路径穿越，预览强制 `text/plain`，响应带 CSP 与 nosniff；`--list` 可只输出索引 JSON。Web 测试 13 项通过。**真实链路已在设备2 上验证**：设备2 启动 Web 读取本机归档，能浏览从 119 容器取回的 `ssh-probe/attempt-1` 并下载文件（rec-models-fork#5）。完整三步演示仍待 P1-02～P1-04，因此 P1-06 保持未勾选。

## 交付批次与下一步

1. **批次 A：Skill + 本机三步。** P1-01 → P1-02 → P1-03 → P1-04，先完成一个真实后端；本地文件随每步落盘。
2. **批次 B：归档闭环。** 完成 P1-05，把本地与 SSH 作为同一产物协议的两种目的地，验证失败保留和重试。
3. **批次 C：浏览与后端覆盖。** 完成 P1-06，并在可用 GPU/NPU 上分别验收已实现能力；记录未验证部分。

当前优先：P1-03 小型 DLRM 短跑与数值检查（先在容器内人工跑通，再固定成脚本），随后 P1-04 测量；运行编排已可把步骤、manifest、取回与发布串起来。

## 验证方式（2026-11-30 起）

验证清单放在业务仓库的 `.caw/validation.toml`，由设备1提交并冻结在 S0；设备2以 `task_manifest` profile 执行，只绑定环境（仓库、超时、设备列表）。

- 入口：`.caw/run_validation.py` 跑 `benchmark_core` 109 项、`benchmark_web` 13 项与 4 个结构检查，共 122 项；输出 `CAW_METRIC tests=122` 并写 `validation-summary.json`。
- 清单声明 `exit_code=0`、`finite_metrics=["tests"]`、`required_artifacts=["validation-summary.json"]`；候选代码不能修改清单，服务器只用 S0 版本。
- 设备1创建 mode2 issue 时不传 `--profile`；报告带 `validation_sha` 与 `validation_digest`，设备1可据此确认验收版本。
- 2026-11-30：S0=`fdbf907` 在 119 上通过 3 项内置验收（`exit-code-zero` / `finite-tests` / `artifact-1`，caw issue #41），本地计算的 digest `51e8c200…` 与报告一致。
- 2026-11-30：`a5d02ef` 在 119 上通过同样的 3 项内置验收（caw issue #45），覆盖 101 项测试（含 SSH 归档的本地替身测试）；`validation_digest` 仍为 `51e8c200…`，与本地一致。
- 2026-11-30：`6edf13c`（远程执行层）在 119 上通过同样的 3 项内置验收（caw issue #46），覆盖 112 项测试；`validation_digest` 仍为 `51e8c200…`，清单未改动。
- 2026-11-30：`e76cf64`（容器执行）在 119 上通过同样的 3 项内置验收（caw issue #47），覆盖 116 项测试；`validation_digest` 仍为 `51e8c200…`。真实容器联调仍由设备2按仓库 issue #5 的任务卡执行。
- 2026-11-30：`35d64bb`（运行编排）在 119 上通过同样的 3 项内置验收（caw issue #48），覆盖 122 项测试；`validation_digest` 仍为 `51e8c200…`。
- 2026-11-30：设备2 → 119 容器真实联调通过（rec-models-fork#5）：容器 `ly_gr_1016`、镜像 `a5_server_test:0902`（digest `bdcd26…f0bfe4`）、`/home` bind-mount、容器内 Python 3.11.0；`preflight` → `run`（容器内 `probe`）→ `fetch` → `publish` → `verify` → 设备2 本地 Web 全部成功。仍无模型训练/测量；`archive.transport=ssh` 的 push 路径与 P1-02 环境脚本未验证。
- 2026-11-30：P1-02 采用人工优先：不自动拉镜像或重建容器，改为文档化启动/复用 + `preflight` 登记（容器名、镜像 digest、挂载、容器内 Python），见[人工容器环境](manual-container-environment.md)；torch/torch_npu 版本与 smoke 仍人工核对。
- 2026-11-30：运行编排实现（`benchmark_core.runner`：resolve → preflight → 容器步骤 → manifest 阶段 → fetch → publish），6 项测试；`measure`/`profile` 仍为 skipped，P1-03/P1-04 的模型与测量脚本未实现。
- 仍属离线软件验证：不含 GPU/NPU 执行、真实 SSH 目标与 Web 端到端演示。

## 旧计划如何处理

| 原计划 | 新位置 |
|---|---|
| M0 设备/环境/配置/协议 | 已完成基础保留；未完成部分进入 P1-01～P1-04 |
| M1 模型与设备 adapter、计时/独立 profiling | 保留为 P1-03/P1-04，但按单目标逐端验收 |
| M2 PostgreSQL、调度、Agent、租约、故障恢复服务 | 延后；首期只保留本机锁、阶段落盘和归档重试 |
| M3 Web/Skill | Skill 提到 P1-01；Web 缩为 P1-06 只读归档浏览，任务提交/编辑延后 |
| M4 三模型 suite、真实数据质量与持续回归 | 延后；首期一个模型、数值检查和原始测量追溯 |
| 后续混合精度、编译、多卡、服务推理等 | 保留为后续方向，不占用第一阶段验收 |

待后续明确需求再加入自动远程模型执行、后台任务恢复、集中资源调度、Web 提交、用户/项目权限、对象存储、多模型 suite、业务质量、深度 trace 分析和持续回归。

## 进度维护

- 第一阶段任务均保持未勾选：P1-01 合同层、P1-05 归档、P1-06 只读 Web、SSH 执行/取回已实现；P1-02 暂以人工容器 + `preflight` 登记替代自动化配方，P1-03/P1-04 的模型运行与测量脚本尚未实现，现有能力还不是完整的“环境搭建 → 运行 → 采集 → 归档 → 浏览”链路。
- 每完成任务记录实现位置、测试、真实设备证据与限制；仅 mock 通过不得标记硬件验收完成。
- 2026-10-28：设备盘点工具实现；2026-10-29：离线规划基础实现；2026-11-25：清理历史工具，43 项回归通过，并按新的短期目标调整本计划；2026-11-26：P1-01 合同层与 Skill 骨架实现，`python -m unittest discover -s benchmark_core` 66 项通过，仍缺执行脚本与真实硬件证据。
- 2026-11-28：P1-01 合同层经 caw mode2 在 119 宿主机（device2）验证 `9615411`，4 项结构检查、4 项单测与 `workflow resolve` round-trip 共 9 项通过（caw issue #37）；同 SHA 本机 66 项单测通过。该证据仍属离线软件验证，不含 GPU/NPU 执行。
- 2026-11-28：P1-05 本地归档实现（staging / publish / verify、`artifacts.json` 与 `COMPLETE`、幂等与冲突检测），归档测试 13 项，`benchmark_core` 全量 79 项通过；SSH 传输与只读 Web 待实现。
- 2026-11-30：P1-05 本机归档经 caw mode2 在 119 宿主机（device2）验证 `b2781c0`，11 项验收通过（含 archive 13 项与全量 79 项单测，caw issue #40）；#38/#39 为代理断连导致的环境失败，已由 #40 覆盖。仍无 SSH 传输、GPU/NPU 与 Web 证据。
- 2026-11-30：P1-06 只读 Web 实现（`benchmark_web/`：列表/详情/预览/下载、路径白名单、CSP、`--list`），Web 测试 13 项，`benchmark_core` 79 项仍通过；完整端到端演示待补。
- 2026-11-30：P1-05 SSH 归档（`preflight`、`scp` 上传、stdin 远端 helper 校验后原子发布）随 `a5d02ef` 在 119 通过 task_manifest 验收（101 项，caw #44/#45）；真实 SSH 目标仍未验证。
- 2026-11-30：远程执行层实现（`execution.transport=ssh`：preflight、步骤 argv、远端日志与 `steps.json`、`scp` 取回），并支持可选 `docker exec` 容器模式（校验运行状态、镜像与挂载）；执行测试 13 项、合同测试 3 项，验证套件扩展到 116 项；真实执行机联调仍留待设备2。
- 2026-11-30：验证入口改为 caw `task_manifest`：仓库新增 `.caw/validation.toml` 与 `.caw/run_validation.py`（109 + 13 项单测、4 个结构检查，共 122 项，声明 `exit_code` / `tests` 指标 / `validation-summary.json` 产物），本地通过。
- 2026-11-30：task_manifest 链路在 119 上打通：S0=`fdbf907` 执行冻结清单并通过 `exit-code-zero` / `finite-tests` / `artifact-1` 三项内置验收（caw issue #41），报告 `validation_digest` 与本地一致；该轮同时覆盖 `benchmark_web` 单测。仍未含 GPU/NPU 执行与端到端演示。
- 当前仍需在实际执行时确定节点、可用容器工具、配方版本和归档路径；远端归档仅在用户显式指定后启用，缺省使用本机。
