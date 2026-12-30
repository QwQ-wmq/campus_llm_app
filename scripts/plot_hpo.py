"""根据 reports/hpo_*.json 生成超参数搜索的收敛曲线 SVG（仅使用标准库，不依赖 matplotlib）。

用法:
  python scripts/plot_hpo.py
输出:
  reports/hpo_logreg_loss.svg   逻辑回归代表性配置的训练损失曲线（对数纵轴）
  reports/hpo_kmeans_inertia.svg K-Means k=2/4/8 (seed=42) 的 inertia 迭代曲线
"""
import html
import json
import math
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_DIR = os.path.join(BASE, "reports")

WIDTH = 1020
HEIGHT = 520
MARGIN_L = 88
MARGIN_R = 320
MARGIN_T = 64
MARGIN_B = 64
PLOT_W = WIDTH - MARGIN_L - MARGIN_R
PLOT_H = HEIGHT - MARGIN_T - MARGIN_B

COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e")


def _load(name):
    with open(os.path.join(REPORT_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def _esc(s):
    return html.escape(str(s), quote=True)


def _wrap_svg(title, x_label, y_label, plot_elems, legend_items, x_ticks, y_ticks):
    """拼接完整 SVG；x_ticks/y_ticks 为 [(像素坐标, 文本, 网格线 y 或 None)]。"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="Microsoft YaHei, SimHei, Arial, sans-serif">',
        f'<rect x="0" y="0" width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
        f'<text x="{WIDTH / 2:.1f}" y="30" text-anchor="middle" font-size="19" '
        f'font-weight="bold" fill="#222222">{_esc(title)}</text>',
        # 绘图区边框
        f'<rect x="{MARGIN_L}" y="{MARGIN_T}" width="{PLOT_W}" height="{PLOT_H}" '
        f'fill="#fafafa" stroke="#888888" stroke-width="1"/>',
    ]
    # 横向网格与 y 轴刻度
    for py, label in y_ticks:
        parts.append(
            f'<line x1="{MARGIN_L}" y1="{py:.2f}" x2="{MARGIN_L + PLOT_W}" y2="{py:.2f}" '
            f'stroke="#dddddd" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{MARGIN_L - 10}" y="{py + 4:.2f}" text-anchor="end" '
            f'font-size="12" fill="#333333">{_esc(label)}</text>'
        )
    # x 轴刻度
    for px, label in x_ticks:
        parts.append(
            f'<line x1="{px:.2f}" y1="{MARGIN_T + PLOT_H}" x2="{px:.2f}" '
            f'y2="{MARGIN_T + PLOT_H + 5}" stroke="#888888" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{px:.2f}" y="{MARGIN_T + PLOT_H + 22}" text-anchor="middle" '
            f'font-size="12" fill="#333333">{_esc(label)}</text>'
        )
    # 轴标签
    parts.append(
        f'<text x="{MARGIN_L + PLOT_W / 2:.1f}" y="{HEIGHT - 16}" text-anchor="middle" '
        f'font-size="14" fill="#222222">{_esc(x_label)}</text>'
    )
    parts.append(
        f'<text x="22" y="{MARGIN_T + PLOT_H / 2:.1f}" text-anchor="middle" font-size="14" '
        f'fill="#222222" transform="rotate(-90 22 {MARGIN_T + PLOT_H / 2:.1f})">'
        f'{_esc(y_label)}</text>'
    )
    parts.extend(plot_elems)
    # 图例（右侧）
    lx = MARGIN_L + PLOT_W + 20
    ly = MARGIN_T + 12
    box_w = WIDTH - lx - 10
    item_h = 58
    box_h = min(len(legend_items) * item_h + 16, PLOT_H)
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{box_w}" height="{box_h}" fill="#ffffff" '
        f'stroke="#cccccc" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{lx + 10}" y="{ly + 20}" font-size="13" font-weight="bold" '
        f'fill="#222222">图例</text>'
    )
    for i, (color, label, lines) in enumerate(legend_items):
        y = ly + 30 + i * item_h + 12
        parts.append(
            f'<line x1="{lx + 10}" y1="{y}" x2="{lx + 36}" y2="{y}" stroke="{color}" '
            f'stroke-width="2.5"/>'
        )
        parts.append(f'<circle cx="{lx + 23}" cy="{y}" r="3.2" fill="{color}"/>')
        parts.append(
            f'<text x="{lx + 44}" y="{y + 4}" font-size="12" font-weight="bold" '
            f'fill="#222222">{_esc(label)}</text>'
        )
        for j, line in enumerate(lines):
            parts.append(
                f'<text x="{lx + 44}" y="{y + 19 + j * 14}" font-size="11" '
                f'fill="#555555">{_esc(line)}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def plot_logreg_loss():
    data = _load("hpo_logreg.json")
    bv = data["best_by_val"]
    bt = data["best_by_test"]
    wanted = [
        ("best_by_val", bv["lr"], bv["l2"], bv["epochs"], "验证集最优 best_by_val"),
        ("best_by_test", bt["lr"], bt["l2"], bt["epochs"], "测试集最高 best_by_test"),
        ("high_lr", 0.5, 0.001, 100, "高 lr 对照"),
        ("high_l2", 0.2, 1.0, 100, "高 l2 对照"),
    ]
    grid = data["grid"]
    series = []
    for _key, lr, l2, ep, tag in wanted:
        row = next((r for r in grid if r["lr"] == lr and r["l2"] == l2 and r["epochs"] == ep), None)
        if row is None:
            raise KeyError(f"config not found: lr={lr}, l2={l2}, epochs={ep}")
        series.append({
            "tag": tag,
            "lr": lr, "l2": l2, "epochs": ep,
            "loss_curve": [float(v) for v in row["loss_curve"]],
            "final_loss": float(row["final_loss"]),
            "val_f1": row["val_f1"],
            "test_f1": row["test_f1"],
        })

    all_vals = [v for s in series for v in s["loss_curve"] if v > 0]
    y_lo_exp = math.floor(math.log10(min(all_vals)))
    y_hi_exp = math.ceil(math.log10(max(all_vals)))
    if y_hi_exp == y_lo_exp:
        y_hi_exp += 1
    y_lo = 10 ** y_lo_exp
    y_hi = 10 ** y_hi_exp
    log_lo, log_hi = math.log10(y_lo), math.log10(y_hi)

    max_len = max(len(s["loss_curve"]) for s in series)
    x_max = max_len - 1

    def px(i):
        return MARGIN_L + (PLOT_W * i / x_max if x_max else 0)

    def py(v):
        # 对数刻度；非正值截断到下限
        lv = math.log10(v) if v > 0 else log_lo
        lv = min(max(lv, log_lo), log_hi)
        return MARGIN_T + PLOT_H * (1 - (lv - log_lo) / (log_hi - log_lo))

    y_ticks = []
    for e in range(y_lo_exp, y_hi_exp + 1):
        val = 10 ** e
        label = f"{val:g}"
        y_ticks.append((py(val), label))
    y_ticks.sort(key=lambda t: t[0], reverse=True)

    step = 5 if max_len > 20 else 1
    x_ticks = [(px(i), str(i * 10)) for i in range(0, max_len, step)]
    if (max_len - 1) % step != 0:
        x_ticks.append((px(max_len - 1), str((max_len - 1) * 10)))

    plot_elems = []
    legend_items = []
    for idx, s in enumerate(series):
        color = COLORS[idx % len(COLORS)]
        pts = " ".join(f"{px(i):.2f},{py(v):.2f}" for i, v in enumerate(s["loss_curve"]))
        plot_elems.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.2" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{pts}"/>'
        )
        for i, v in enumerate(s["loss_curve"]):
            plot_elems.append(
                f'<circle cx="{px(i):.2f}" cy="{py(v):.2f}" r="2.4" fill="{color}"/>'
            )
        legend_items.append((
            color,
            s["tag"],
            [
                f"lr={s['lr']}, l2={s['l2']}, epochs={s['epochs']}",
                f"final_loss={s['final_loss']:.2f} | val={s['val_f1']} | test={s['test_f1']}",
            ],
        ))

    split = data["split"]
    title = (f"逻辑回归训练损失收敛曲线（train/val/test = "
             f"{split['train']}/{split['val']}/{split['test']}, seed={data['seed_split']}）")
    svg = _wrap_svg(
        title,
        "采样序号 × 10（每 10 个 epoch 采样 1 点）",
        "训练损失 loss（对数刻度）",
        plot_elems,
        legend_items,
        x_ticks,
        y_ticks,
    )
    path = os.path.join(REPORT_DIR, "hpo_logreg_loss.svg")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg)
    return path


def plot_kmeans_inertia():
    data = _load("hpo_kmeans.json")
    wanted = [(2, 42), (4, 42), (8, 42)]
    trials = data["trials"]
    series = []
    for k, seed in wanted:
        t = next((r for r in trials if r["k"] == k and r["seed"] == seed), None)
        if t is None:
            raise KeyError(f"trial not found: k={k}, seed={seed}")
        series.append({
            "k": k, "seed": seed,
            "silhouette": t["silhouette"],
            "inertia": t["inertia"],
            "iters": t["iters"],
            "curve": [float(v) for v in t["inertia_curve"]],
        })

    all_vals = [v for s in series for v in s["curve"]]
    vmin, vmax = min(all_vals), max(all_vals)
    span = vmax - vmin if vmax > vmin else 1.0
    pad = span * 0.12
    y_lo = math.floor((vmin - pad) / 5.0) * 5.0
    y_hi = math.ceil((vmax + pad) / 5.0) * 5.0
    if y_hi <= y_lo:
        y_hi = y_lo + 5.0

    max_len = max(len(s["curve"]) for s in series)
    x_min, x_max = 1, max_len

    def px(i):
        return MARGIN_L + PLOT_W * (i - x_min) / (x_max - x_min)

    def py(v):
        return MARGIN_T + PLOT_H * (1 - (v - y_lo) / (y_hi - y_lo))

    # y 轴刻度：约 5–6 条
    raw_step = (y_hi - y_lo) / 5.0
    mag = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    step = (1 if norm <= 1 else 2 if norm <= 2 else 2.5 if norm <= 2.5 else 5 if norm <= 5 else 10) * mag
    y_ticks = []
    v = y_lo
    while v <= y_hi + 1e-9:
        y_ticks.append((py(v), f"{v:.0f}"))
        v += step
    y_ticks.sort(key=lambda t: t[0], reverse=True)

    x_ticks = [(px(i), str(i)) for i in range(x_min, x_max + 1)]

    plot_elems = []
    for i in range(x_min, x_max + 1):
        plot_elems.append(
            f'<line x1="{px(i):.2f}" y1="{MARGIN_T}" x2="{px(i):.2f}" '
            f'y2="{MARGIN_T + PLOT_H}" stroke="#eeeeee" stroke-width="1"/>'
        )
    legend_items = []
    for idx, s in enumerate(series):
        color = COLORS[idx % len(COLORS)]
        pts = " ".join(f"{px(i + 1):.2f},{py(v):.2f}" for i, v in enumerate(s["curve"]))
        plot_elems.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.4" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{pts}"/>'
        )
        for i, v in enumerate(s["curve"]):
            plot_elems.append(
                f'<circle cx="{px(i + 1):.2f}" cy="{py(v):.2f}" r="3.2" fill="{color}"/>'
            )
        legend_items.append((
            color,
            f"k={s['k']}, seed={s['seed']}",
            [
                f"silhouette={s['silhouette']}",
                f"inertia={s['inertia']:.2f}, iters={s['iters']}",
            ],
        ))

    svg = _wrap_svg(
        "K-Means inertia 迭代收敛曲线（k=2/4/8，seed=42）",
        "迭代轮次（iteration）",
        "簇内平方和 inertia",
        plot_elems,
        legend_items,
        x_ticks,
        y_ticks,
    )
    path = os.path.join(REPORT_DIR, "hpo_kmeans_inertia.svg")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg)
    return path


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    p1 = plot_logreg_loss()
    p2 = plot_kmeans_inertia()
    print("written:", p1)
    print("written:", p2)


if __name__ == "__main__":
    main()
