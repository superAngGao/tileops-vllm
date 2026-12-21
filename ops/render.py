"""Render the review table and verify joins to the package's scope table."""

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def render():
    rows = json.loads((ROOT / "contracts.json").read_text(encoding="utf-8"))
    ids = [r["id"] for r in rows]
    if ids[:45] != [f"C{i:02}" for i in range(2, 47)] or len(set(ids)) != len(ids):
        raise ValueError("Duplicate ID or missing workbook row")
    with (ROOT / "layout_status.csv").open(encoding="utf-8", newline="") as f:
        status = {r["id"]: r["status"] for r in csv.DictReader(f)}
    if set(status) != set(ids):
        raise ValueError("Missing or unknown adapter status")
    for row in rows:
        if bool(row["group"]) != (status[row["id"]] in {"existing", "opt-in"}):
            raise ValueError(f"Adapter group and status disagree for {row['id']}")
    scope = (ROOT.parent / "README.md").read_text(encoding="utf-8")
    scopes = dict(re.findall(r"^\| `([a-z+]+)` \|.*?\| ([CLDAE0-9, ]+) \|$", scope, re.MULTILINE))
    groups = {row["group"] for row in rows if row["group"]}
    if set(scopes) != groups:
        raise ValueError(f"Scope groups disagree {scopes.keys()} vs {groups}")
    for group in sorted(groups):
        expected = [r["id"] for r in rows if r["group"] in (group, *group.split("+"))]
        if expected != scopes[group].split(", "):
            raise ValueError(f"Wrong row IDs in {group}")
    lines = [
        "# vLLM 0.35.0 与 TileOPs 算子对照",
        "",
        "发布包以覆盖下表全部入口为目标。当前接入状态来自 [插件清单](layout_status.csv)。"
        "本阶段只在 Qwen3.8-27B 纯文本路径上验收性能与接入开销。"
        "见[验证计划](NEXT.md)和[实测结果](PROGRESS.md)。",
        "",
        "`existing` 和 `opt-in` 表示已有接入代码，是否命中及有无收益需单独验证。"
        "`native` 表示插件当前未接管，`kernel-only` 表示已有部分算子能力，"
        "`unmatched` 表示还需补齐算子映射或实现。三者均保留在发布计划中。",
        "",
        "[接入表](../README.md#scope) · [全仓适配问题与改法](BOUNDARIES.md) · [源码索引](layout_sites.csv) · [27B 布局实测](LAYOUT.md) · [实测](../PROFILE.md) · [模型树](native-tree.txt) · [数据源](contracts.json)",
        "",
        (
            "C02 到 C46 对应 `TileOPs-vLLM-0.35.0.xlsx` 的「候选清单」原行号。"
            "单击类名查看 vLLM 定版源码，单击候选算子查看 TileOPs 原始规格。"
            "L、D、A、E 是原表未单列的线性层、GDN、分页注意力与词表查找入口。"
            "短横线表示没有接入实验组。未覆盖项记录接口建议，不能据此认定已实现或有提速。"
        ),
        "",
        (
            "模型为 Qwen3.8-27B 的纯文本路径。48 层 GDN 与 16 层 GQA 共用稠密 MLP。"
            "类名 Qwen3MoeMLP 在这里不涉及专家路由，C15、C28、C39 均无 MoE 性能证据。"
            "C27 是编码器注意力，C38 是静态 sink，均与 A01 分开。"
            "C06 和 C11 的权重语义不同。NVIDIA 实现的 Qwen3_5RMSNorm 是独立模块，不能按通用模型的导入别名判断命中。"
        ),
    ]
    for title, items in [
        (
            "本阶段核对的 27B 入口（含待确认的融合路径）",
            [r for r in rows if r["scope"] != "本次无覆盖"],
        ),
        (
            "发布范围内的其他入口（本阶段不验收性能）",
            [r for r in rows if r["scope"] == "本次无覆盖"],
        ),
    ]:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| ID | 插件现状 | 分组与范围 | vLLM 入口及配置键 | TileOPs | 功能改动或复用方式 | 参数改动或约束 | 验证重点 |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in items:
            key = f"[`{r['hook']}`]({r['source']})"
            if r["config"]:
                key += f"<br>`{r['config']}`"
            ops = r["tileops"].split(" + ")
            for i, url in enumerate(r["specs"]):
                if i < len(ops):
                    ops[i] = f"[{ops[i]}]({url})"
            group = r["group"] or "—"
            route = f"{group}<br>{r['scope']}"
            lines.append(
                "| "
                + " | ".join(
                    [
                        r["id"],
                        status[r["id"]],
                        route,
                        key,
                        "<br>".join(ops),
                        r["function"],
                        r["parameters"],
                        r["check"],
                    ]
                )
                + " |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    table = ROOT / "README.md"
    if "--check" in sys.argv:
        if table.read_text(encoding="utf-8") != render():
            sys.exit("Run python ops/render.py")
    else:
        table.write_bytes(render().encode())
