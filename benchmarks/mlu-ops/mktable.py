"""Merge summary.csv and errors.json into the operator table (markdown + csv)."""
import csv
import json
from pathlib import Path

root = Path(r"C:\Users\liyij\Downloads\opbench")
rows = list(csv.DictReader((root / "summary.csv").open()))
errors = json.loads((root / "errors.json").read_text())

CATEGORY = {"binary": "二元", "scalar": "标量", "unary": "一元", "fused": "融合", "compare": "比较", "broadcast": "广播",
            "reduction": "归约", "memory": "访存", "gemm": "GEMM"}


def shape_of(r):
    return "x".join(str(v) for v in json.loads(r["axes"]).values())


def f(v, nd=3):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "-"


def sci(v):
    try:
        return f"{float(v):.1e}"
    except (TypeError, ValueError):
        return "-"


lines = ["# BANG C 算子 vs torch.mlu（MLU370）", "",
         "正确性：同一输入下与 torch.mlu 输出的最大绝对误差 / 最大相对误差（相对误差以 max(|ref|,1e-3) 为分母）。",
         "性能：稳态 50 次背靠背的每次调用毫秒数（逐元素算子输入 4M/8M 元素，归约 4096x1024）。相对性能 = torch / BANG，>1 表示 BANG 更快。", "",
         "| # | 算子 | 类别 | 精度 | 形状 | 最大绝对误差 | 最大相对误差 | BANG ms | torch.mlu ms | 相对性能 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
table = []
for i, r in enumerate(sorted(rows, key=lambda r: (list(CATEGORY).index(r["category"]), r["dtype"], r["op"])), 1):
    e = errors.get(r["op"], {})
    table.append([i, r["op"], CATEGORY[r["category"]], r["dtype"], shape_of(r), sci(e.get("max_abs")), sci(e.get("max_rel")),
                  f(r.get("bang_ss_ms"), 4), f(r.get("torch_ss_ms"), 4), f(r.get("ss_speedup"))])
    lines.append("| " + " | ".join(str(c) for c in table[-1]) + " |")
(root / "TABLE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
with (root / "table.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["#", "算子", "类别", "精度", "形状", "最大绝对误差", "最大相对误差", "BANG ms", "torch.mlu ms", "相对性能"])
    w.writerows(table)
print(len(table), "rows;", sum(1 for t in table if float(t[9]) > 1), "BANG faster")
