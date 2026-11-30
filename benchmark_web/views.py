"""Minimal HTML views; every archive value is escaped before it reaches the page."""
from __future__ import annotations

import html
import json
import re
from urllib.parse import quote

STYLE = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; padding: 32px 24px 48px; font: 15px/1.55 -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
       color: #17202a; background: #f6f7f9; }
main { max-width: 1120px; margin: 0 auto; }
a { color: #0b6bcb; text-decoration: none; }
a:hover { text-decoration: underline; }
h1 { font-size: 26px; margin: 0 0 6px; }
h2 { font-size: 18px; margin: 32px 0 10px; }
p.sub { margin: 0 0 24px; color: #5b6b7c; }
.badge { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
         vertical-align: middle; }
.ok { background: #e3f5e9; color: #1f7a3f; }
.bad { background: #fde8e6; color: #a62c1f; }
.muted { background: #eef1f5; color: #52606d; }
.card { background: #fff; border: 1px solid #e3e7ec; border-radius: 10px; padding: 18px 20px; margin: 16px 0; }
form.filters { display: flex; gap: 10px; flex-wrap: wrap; margin: 0 0 18px; }
input[type=search], select { padding: 7px 10px; border: 1px solid #c8d0d8; border-radius: 7px; font: inherit; background: #fff; }
button { padding: 7px 14px; border: 0; border-radius: 7px; background: #0b6bcb; color: #fff; font: inherit; cursor: pointer; }
table { width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e3e7ec; border-radius: 10px;
        overflow: hidden; }
th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid #eef1f5; vertical-align: top; }
th { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: #5b6b7c; background: #fafbfc; }
tr:last-child td { border-bottom: 0; }
code, pre { font-family: "Cascadia Mono", Consolas, monospace; font-size: 13px; }
pre { background: #f3f5f8; padding: 14px; border-radius: 8px; overflow: auto; }
dl.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px 24px; margin: 0; }
dt { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: #5b6b7c; }
dd { margin: 3px 0 0; }
.empty { padding: 40px; text-align: center; color: #5b6b7c; background: #fff; border: 1px dashed #c8d0d8; border-radius: 10px; }
ul.problems { margin: 0; padding-left: 20px; color: #a62c1f; }
"""


def _h(value):
    return html.escape("" if value is None else str(value))


def _bytes(value):
    if value is None:
        return "—"
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{value} B"


def _time(value):
    if not value:
        return "—"
    return re.sub(r"\.\d+", "", str(value)).replace("T", " ")


def _value(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{value:g}" if isinstance(value, float) else str(value)
    return _h(value)


def _file_url(run_id, attempt_id, path, *, download=False):
    url = f"/file/{quote(run_id)}/{quote(attempt_id)}/{quote(path, safe='/')}"
    return url + "?download=1" if download else url


def page(title, body, *, subtitle=None):
    subtitle_html = f'<p class="sub">{_h(subtitle)}</p>' if subtitle else ""
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_h(title)} · rec-benchmark</title>
<style>{STYLE}</style>
</head>
<body><main>
{body}
</main></body></html>
"""


def status_badge(status):
    if status == "published":
        return '<span class="badge ok">published</span>'
    if status == "invalid":
        return '<span class="badge bad">invalid</span>'
    return f'<span class="badge muted">{_h(status)}</span>'


def result_badge(entry):
    benchmark = entry.get("benchmark") or "unknown"
    css = {"valid": "ok", "invalid": "bad"}.get(benchmark, "muted")
    return f'<span class="badge {css}">{_h(benchmark)}</span>'


def render_list(entries, *, query="", status=""):
    options = "".join(
        f'<option value="{value}"{" selected" if status == value else ""}>{label}</option>'
        for value, label in (("", "全部状态"), ("published", "published"), ("invalid", "invalid")))
    rows = []
    for entry in entries:
        detail = f"/run/{quote(entry['run_id'])}/{quote(entry['attempt_id'])}"
        target = " · ".join(part for part in (
            entry.get("target"), entry.get("recipe"), entry.get("backend")) if part) or "—"
        rows.append(
            "<tr>"
            f'<td><a href="{detail}"><code>{_h(entry["run_id"])}</code> / <code>{_h(entry["attempt_id"])}</code></a></td>'
            f"<td>{_h(target)}</td><td>{result_badge(entry)}</td><td>{status_badge(entry['status'])}</td>"
            f"<td>{_h(_time(entry.get('published_at')))}</td>"
            f"<td>{entry['files']}</td><td>{_h(_bytes(entry['total_bytes']))}</td>"
            "</tr>")
    table = ("<table><thead><tr><th>Run / Attempt</th><th>Target · Recipe</th><th>Benchmark</th>"
             "<th>Archive</th><th>Published</th><th>Files</th><th>Size</th></tr></thead><tbody>"
             + "".join(rows) + "</tbody></table>") if rows else '<div class="empty">没有匹配的归档。</div>'
    body = f"""
<h1>推荐模型 Benchmark 归档</h1>
<p class="sub">只读视图；仅索引已发布且通过完整性校验的 attempt。共 {len(entries)} 条。</p>
<form class="filters" method="get" action="/">
  <input type="search" name="q" value="{_h(query)}" placeholder="搜索 run / attempt / target / backend" size="36">
  <select name="status">{options}</select>
  <button type="submit">筛选</button>
</form>
{table}
<p class="sub" style="margin-top:18px">归档根目录中的 <code>runs/</code> 是唯一事实来源；删除本页面不会影响结果。</p>
"""
    return page("归档列表", body, subtitle=None)


def _problems(entry):
    if not entry.get("problems"):
        return ""
    items = "".join(f"<li><code>{_h(item['path'])}</code>: {_h(item['reason'])}</li>" for item in entry["problems"])
    return f'<section class="card"><h2 style="margin-top:0">归档校验问题</h2><ul class="problems">{items}</ul></section>'


def _phases(entry):
    phases = entry.get("phases") or {}
    if not phases:
        return ""
    rows = "".join(f"<tr><td><code>{_h(name)}</code></td><td>{_h(state)}</td></tr>"
                   for name, state in phases.items())
    return f'<section class="card"><h2 style="margin-top:0">阶段状态</h2><table>{rows}</table></section>'


def _metrics(entry):
    metrics = entry.get("metrics") or []
    if not metrics:
        return '<section class="card"><h2 style="margin-top:0">指标</h2><p class="sub">没有 metrics.json 或指标为空。</p></section>'
    rows = []
    for metric in metrics:
        value = _value(metric.get("value"))
        unit = metric.get("unit") or ""
        rows.append("<tr>"
                    f"<td><code>{_h(metric.get('name'))}</code></td><td>{value}</td><td>{_h(unit)}</td>"
                    f"<td>{_h(metric.get('scope'))}</td><td>{_h(metric.get('aggregation'))}</td>"
                    f"<td>{_value(metric.get('sample_count'))}</td><td>{_h(metric.get('validity'))}</td>"
                    f"<td>{_h(metric.get('reason') or '')}</td></tr>")
    return ('<section class="card"><h2 style="margin-top:0">指标</h2><table><thead><tr><th>名称</th><th>值</th>'
            "<th>单位</th><th>范围</th><th>聚合</th><th>样本</th><th>有效性</th><th>原因</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></section>")


def _files(entry, files):
    rows = []
    for item in files:
        path = item["path"]
        preview = "" if item["generated"] else f'<a href="{_file_url(entry["run_id"], entry["attempt_id"], path)}">预览</a>'
        download = f'<a href="{_file_url(entry["run_id"], entry["attempt_id"], path, download=True)}">下载</a>'
        rows.append("<tr>"
                    f'<td><code>{_h(path)}</code>{" <span class=\'badge muted\'>generated</span>" if item["generated"] else ""}</td>'
                    f"<td>{_h(_bytes(item.get('size_bytes')))}</td><td>{_h(item.get('media_type'))}</td>"
                    f"<td>{preview} {download}</td></tr>")
    return ('<section class="card"><h2 style="margin-top:0">文件</h2><table><thead><tr><th>路径</th>'
            "<th>大小</th><th>类型</th><th></th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></section>")


def render_detail(entry, files):
    target = " · ".join(part for part in (entry.get("target"), entry.get("recipe"), entry.get("backend")) if part)
    overview = [
        ("Target / Recipe", _h(target or "—")),
        ("Backend", _h(entry.get("backend") or "—")),
        ("Device", _h(entry.get("device") or "—")),
        ("Node", _h(entry.get("node") or "—")),
        ("Published", _h(_time(entry.get("published_at")))),
        ("Files", str(entry.get("files", 0))),
        ("Size", _h(_bytes(entry.get("total_bytes")))),
        ("Artifacts SHA256", f'<code>{_h((entry.get("artifacts_sha256") or "—")[:16])}…</code>'),
    ]
    definition = "".join(f"<div><dt>{_h(name)}</dt><dd>{value}</dd></div>" for name, value in overview)
    manifest = entry.get("manifest") or {}
    result_reason = ""
    if isinstance(manifest.get("result"), dict) and manifest["result"].get("reason"):
        result_reason = f'<p class="sub">结果原因：{_h(manifest["result"]["reason"])}</p>'
    body = f"""
<p><a href="/">← 返回列表</a></p>
<h1><code>{_h(entry["run_id"])}</code> / <code>{_h(entry["attempt_id"])}</code></h1>
<p class="sub">{status_badge(entry["status"])} {result_badge(entry)} 归档校验与 benchmark 结果状态分开记录。</p>
{result_reason}
<section class="card"><dl class="grid">{definition}</dl></section>
{_problems(entry)}
{_phases(entry)}
{_metrics(entry)}
{_files(entry, files)}
"""
    return page(f"{entry['run_id']}/{entry['attempt_id']}", body)


def render_error(status, message):
    body = f'<h1>{status}</h1><p class="sub">{_h(message)}</p><p><a href="/">返回列表</a></p>'
    return page(f"{status}", body)


def render_json(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
