# 只读 Web

这是 P1-06 的只读浏览层：直接扫描归档根目录的 `runs/`，展示已发布 attempt 的配置、指标与文件。它不写归档、不执行模型、不提供任务提交接口，也不依赖数据库。

## 启动

```console
python -m benchmark_web --root benchmark-results/archive
python -m benchmark_web --root benchmark-results/archive --port 8765
python -m benchmark_web --root benchmark-results/archive --list   # 只打印索引 JSON，不启动服务
```

默认只监听 `127.0.0.1`；需要局域网访问时显式指定 `--host 0.0.0.0`，并自行加访问控制。

## 页面与路由

| 路由 | 内容 |
|---|---|
| `/` | 运行列表：run / attempt、target · recipe · backend、benchmark 结果、归档状态、发布时间、文件数与大小；支持 `?q=` 与 `?status=published\|invalid` 筛选 |
| `/run/<run_id>/<attempt_id>` | 详情：归档状态、阶段状态、指标（值/单位/范围/聚合/样本数/有效性/原因）、文件列表 |
| `/file/<run_id>/<attempt_id>/<path>` | 文本/JSON 预览；`?download=1` 强制下载；二进制文件直接下载 |
| `/file/.../artifacts.json`、`/file/.../COMPLETE` | 归档自身生成的清单与发布标记 |

## 数据来源与状态

- 只索引 `runs/` 下**已发布**的 attempt；`staging/` 不出现。
- 每次打开列表/详情都会重新执行归档校验（`artifacts.json` + `COMPLETE` + 每个文件的大小/SHA256），校验失败的条目标为 `invalid` 并列出问题。
- `benchmark` 结果（`valid/invalid/not_measured`）与归档状态分开显示：归档完整不代表成绩有效。
- 指标只按 `metrics.json` 原样展示，不重算、不生成 P95/P99，也不补 `null`。

## 安全边界

- 文件路由只允许读取 `artifacts.json` 清单内的文件（外加清单与 `COMPLETE`）；不在清单内、路径穿越、大小写/符号链接越界都返回 404。
- 预览统一用 `text/plain`，不执行归档内的 HTML；响应带 `X-Content-Type-Options: nosniff` 与 `Content-Security-Policy: default-src 'none'`。
- 只处理 `GET`/`HEAD`，其他方法返回 405；服务不持有任何凭据，也不修改文件。

## 当前边界

- 实现的是文件系统直读；没有数据库或可重建索引，归档数量大时需要按需再加缓存。
- 默认只服务运行它的机器；远端归档机器的 Web 需要在**那台机器**上启动，读取其本地归档根目录。
- 不实现 SSH 拉取、归档编辑、任务提交、用户权限。

## 测试

```console
python -m unittest benchmark_web.tests.test_web -v
```

测试用合成归档覆盖：列表过滤、invalid 标记、详情与指标、HTML 转义、文本预览与二进制下载、生成文件、未登记/穿越/缺失文件拒绝、非法 ID、HEAD/POST、安全头与 `--list` 输出。
