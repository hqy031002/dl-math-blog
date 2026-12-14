# -*- coding: utf-8 -*-
"""
生成第 13 章专属高清中文动图（全课程第 37 张 GIF）：
37. 13_ai_assisted_workflow.gif —— 超参搜索大比拼：网格搜索（浪费算力）vs 随机搜索 vs 贝叶斯/AI 引导精调
"""

import io
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

BG_DARK = "#0F172A"
PANEL_DARK = "#1E293B"
GRID_COLOR = "#334155"
TEXT_MAIN = "#F8FAFC"
TEXT_SUB = "#94A3B8"
CYAN = "#38BDF8"
ORANGE = "#FB923C"
GREEN = "#34D399"
RED = "#F43F5E"
YELLOW = "#FACC15"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = BG_DARK
plt.rcParams["axes.facecolor"] = PANEL_DARK
plt.rcParams["axes.edgecolor"] = GRID_COLOR
plt.rcParams["axes.labelcolor"] = TEXT_MAIN
plt.rcParams["xtick.color"] = TEXT_SUB
plt.rcParams["ytick.color"] = TEXT_SUB
plt.rcParams["text.color"] = TEXT_MAIN

OUT_GIF = os.path.join("assets", "gifs")
OUT_PNG = os.path.join("assets", "preview_frames")
os.makedirs(OUT_GIF, exist_ok=True)
os.makedirs(OUT_PNG, exist_ok=True)


def fig_to_pil(fig, dpi=110):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    buf.seek(0)
    img = Image.open(buf).convert("RGBA")
    bg = Image.new("RGB", img.size, (15, 23, 42))
    bg.paste(img, mask=img.split()[3])
    buf.close()
    return bg


def make_hpo_search_gif():
    def val_loss(x, y):
        return 0.12 + 1.8 * (x + 2.62) ** 2 + 0.08 * (y - 0.28) ** 2 + 0.05 * np.sin(5 * x)

    gx_v = np.linspace(-4.0, -1.5, 4)
    gy_v = np.linspace(0.05, 0.55, 4)
    grid_pts = np.array([(x, y) for y in gy_v for x in gx_v])

    rng = np.random.default_rng(18)
    rand_pts = np.column_stack([rng.uniform(-4.0, -1.5, 16), rng.uniform(0.05, 0.55, 16)])

    bayes_pts = np.array([
        [-3.8, 0.45], [-1.8, 0.15], [-3.0, 0.25], [-2.2, 0.40],
        [-2.85, 0.30], [-2.50, 0.22], [-2.70, 0.28], [-2.58, 0.32],
        [-2.65, 0.26], [-2.60, 0.29], [-2.63, 0.27], [-2.61, 0.28],
        [-2.62, 0.28], [-2.625, 0.275], [-2.618, 0.282], [-2.621, 0.279],
    ])

    xs = np.linspace(-4.1, -1.4, 120)
    ys = np.linspace(0.0, 0.60, 90)
    X, Y = np.meshgrid(xs, ys)
    Z = val_loss(X, Y)
    levels = np.geomspace(0.11, 3.8, 16)

    frames = []
    for k in range(1, 17):
        fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.4), sharey=True)
        fig.suptitle(f"科学调参策略大比拼（第 {k:02d}/16 次实验）：同样算力预算，谁先找到最低验证误差？",
                     fontsize=12.0, fontweight="bold", y=0.96)

        configs = [
            (axes[0], grid_pts[:k], RED, "网格搜索 Grid Search\n(重复测相同 lr，仅覆盖 4 档)"),
            (axes[1], rand_pts[:k], ORANGE, "随机搜索 Random Search\n(每次都是新 lr，覆盖 16 档)"),
            (axes[2], bayes_pts[:k], GREEN, "贝叶斯 / AI 辅助诊断精调\n(边看日志边聚焦低谷区!)"),
        ]

        for idx, (ax, pts, col, title) in enumerate(configs):
            ax.set_facecolor(PANEL_DARK)
            for s in ax.spines.values():
                s.set_color(GRID_COLOR)
            ax.contourf(X, Y, Z, levels=levels, cmap="viridis_r", alpha=0.45)
            ax.contour(X, Y, Z, levels=levels, colors=CYAN, linewidths=0.55, alpha=0.45)
            ax.scatter([-2.62], [0.28], color=YELLOW, marker="*", s=160, zorder=9)

            losses = np.array([val_loss(p[0], p[1]) for p in pts])
            best_i = int(np.argmin(losses))
            ax.scatter(pts[:, 0], pts[:, 1], color=col, edgecolor="white", s=45, zorder=7)
            ax.scatter([pts[best_i, 0]], [pts[best_i, 1]], color=YELLOW, edgecolor=col, s=110, lw=2.2, zorder=10)
            ax.set_xlim(-4.1, -1.4); ax.set_ylim(0.0, 0.60)
            ax.set_title(title, fontsize=9.8, color=col, fontweight="bold", pad=8)
            ax.set_xlabel("重要超参：$\\log_{10}(\\mathrm{lr})$")
            if idx == 0:
                ax.set_ylabel("弱敏感超参：Dropout 率")
            ax.text(
                -4.0, 0.03,
                f"当前最优 Val Loss = {losses[best_i]:.4f}",
                fontsize=8.8, color=YELLOW, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_DARK, edgecolor=col, alpha=0.92),
            )

        fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.14, wspace=0.12)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    gif_path = os.path.join(OUT_GIF, "13_ai_assisted_workflow.gif")
    png_path = os.path.join(OUT_PNG, "13_ai_assisted_workflow.png")
    frames[-1].save(png_path)
    durations = [240] * len(frames)
    durations[-1] = 2200
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save(gif_path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
    print(f"[OK] {gif_path} ({len(frames)} frames, {os.path.getsize(gif_path)/1024:.1f} KB)")


if __name__ == "__main__":
    make_hpo_search_gif()
