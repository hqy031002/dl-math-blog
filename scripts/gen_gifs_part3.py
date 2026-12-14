# -*- coding: utf-8 -*-
"""
生成进阶深化篇 8 张高清中文深度学习教学 GIF 动图（Part 3，全课程共 24 张）：
17. 00_feature_scaling_contour.gif —— 特征未标准化（刀片狭长等高线）vs 标准化（同心圆）梯度下降对比
18. 02_autograd_dag.gif            —— 微型 Autograd 动态计算图拓扑排序与反向自动求导流
19. 03_lr_schedules.gif            —— 恒定学习率 vs Warmup + 余弦退火（Cosine Annealing）曲线与收敛轨迹
20. 04_vit_patchify.gif            —— Vision Transformer (ViT) 图像切片 Patchify → 线性投影 → +位置编码
21. 05_beam_search_tree.gif        —— 贪心解码掉进局部陷阱 vs Beam Search (K=2) 找到全局最优序列
22. 06_rope_rotation.gif           —— RoPE 旋转位置编码：向量按位置旋转，相对距离不变则内积恒定！
23. 07_moe_routing.gif             —— 稀疏混合专家（MoE）动态路由：Router 选 Top-2 专家并加权融合
24. 08_memory_breakdown.gif        —— 7B 大模型训练显存账本：FP32 vs BF16 混合精度 vs LoRA 对比动画
"""

import io
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Wedge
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
PURPLE = "#A78BFA"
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


def save_gif(frames, name, duration_ms=130, preview_idx=None):
    gif_path = os.path.join(OUT_GIF, f"{name}.gif")
    png_path = os.path.join(OUT_PNG, f"{name}.png")
    if preview_idx is None:
        preview_idx = len(frames) * 2 // 3
    frames[preview_idx].save(png_path)
    durations = [duration_ms] * len(frames)
    durations[-1] = duration_ms * 10
    pal_frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_kb = os.path.getsize(gif_path) / 1024
    print(f"[OK] {gif_path} ({len(frames)} frames, {size_kb:.1f} KB)")


def style_ax(ax, grid=True):
    ax.set_facecolor(PANEL_DARK)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    if grid:
        ax.grid(True, color=GRID_COLOR, alpha=0.45, linestyle="--", linewidth=0.7)


# =====================================================================
# 17. 00_feature_scaling_contour.gif
# =====================================================================
def make_feature_scaling_contour():
    # 未归一化：L(w1, w2) = 0.05*w1^2 + 3.0*w2^2（条件数 60）
    # 标准化后：L(w1, w2) = 1.0*w1^2 + 1.0*w2^2（条件数 1）
    def run(a, b, lr, steps=22):
        p = np.array([-3.2, 1.4])
        pts = [p.copy()]
        for _ in range(steps):
            g = np.array([2 * a * p[0], 2 * b * p[1]])
            p = p - lr * g
            pts.append(p.copy())
        return np.array(pts)

    pts_bad = run(0.05, 3.0, 0.30, 22)
    pts_ok = run(1.0, 1.0, 0.22, 22)

    xs = np.linspace(-3.6, 3.6, 130)
    ys = np.linspace(-2.2, 2.2, 110)
    X, Y = np.meshgrid(xs, ys)
    Z_bad = 0.05 * X**2 + 3.0 * Y**2
    Z_ok = 1.0 * X**2 + 1.0 * Y**2

    frames = []
    for k in range(1, len(pts_bad)):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.5))
        fig.suptitle("为什么要做特征标准化（Z-Score）？看损失函数等高线的天壤之别！", fontsize=12.6, fontweight="bold", y=0.96)

        for ax, Z, pts, title, col in [
            (ax1, Z_bad, pts_bad, "未标准化：尺度悬殊 → 刀片峡谷剧烈震荡", RED),
            (ax2, Z_ok, pts_ok, "标准化后：尺度一致 → 正圆等高线直奔中心", GREEN),
        ]:
            style_ax(ax, grid=False)
            lv = np.geomspace(0.05, 14.0, 14)
            ax.contourf(X, Y, Z, levels=lv, cmap="plasma", alpha=0.38)
            ax.contour(X, Y, Z, levels=lv, colors=CYAN, linewidths=0.7, alpha=0.55)
            ax.scatter([0], [0], color=YELLOW, marker="*", s=180, zorder=8)
            sub = pts[: k + 1]
            ax.plot(sub[:, 0], sub[:, 1], "-o", color=col, lw=2.2, markersize=4.5, zorder=6)
            ax.scatter([sub[-1, 0]], [sub[-1, 1]], color="white", edgecolor=col, s=75, lw=2, zorder=9)
            dist = np.linalg.norm(sub[-1])
            ax.set_title(title, fontsize=10.5, color=col, fontweight="bold", pad=8)
            ax.set_xlabel("参数 $w_1$（对应小尺度特征）")
            ax.set_ylabel("参数 $w_2$（对应大尺度特征）")
            ax.set_xlim(-3.6, 3.6)
            ax.set_ylim(-2.2, 2.2)
            ax.text(
                -3.4, -1.98,
                f"第 {k:02d} 步 | 距最优点距离 = {dist:.3f}",
                fontsize=9.2,
                bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_DARK, edgecolor=col, alpha=0.92),
            )

        fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.13, wspace=0.22)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "00_feature_scaling_contour", duration_ms=130, preview_idx=12)


# =====================================================================
# 18. 02_autograd_dag.gif
# =====================================================================
def make_autograd_dag():
    # 演示 y = (a * b + a)^2, a=2, b=3 -> c=a*b=6, d=c+a=8, y=d^2=64
    # 重点展示分叉汇聚节点 a 的梯度必须“累加”（+=）！
    # dy/dd = 16 -> dc=16, da_branch2=16 -> db=16*2=32, da_branch1=16*3=48 -> da_total = 48 + 16 = 64!
    nodes = {
        "a": (1.0, 2.2, "a = 2.0", "grad = ?"),
        "b": (1.0, 0.8, "b = 3.0", "grad = ?"),
        "c": (3.4, 1.3, "c = a × b\n6.0", "grad = ?"),
        "d": (5.8, 2.2, "d = c + a\n8.0", "grad = ?"),
        "y": (8.1, 2.2, "y = d²\n64.0", "grad = 1.0"),
    }
    topo_order = ["y", "d", "c", "b", "a"]
    grad_states = [
        {"y": "1.0", "d": "?", "c": "?", "b": "?", "a": "?"},
        {"y": "1.0", "d": "2d = 16.0", "c": "?", "b": "?", "a": "?"},
        {"y": "1.0", "d": "16.0", "c": "+16.0", "b": "?", "a": "+16.0 (上支路)"},
        {"y": "1.0", "d": "16.0", "c": "16.0", "b": "16×a = 32.0", "a": "16.0 + 48.0"},
        {"y": "1.0", "d": "16.0", "c": "16.0", "b": "32.0", "a": "累加 = 64.0!"},
    ]
    banners = [
        "第 1 步：逆拓扑序从输出 y 出发，初始化 y.grad = 1.0",
        "第 2 步：节点 y = d² 回传：d.grad += 2·d·y.grad = 16.0",
        "第 3 步：节点 d = c + a 分发梯度：c.grad += 16.0，a.grad += 16.0（第一条支路）",
        "第 4 步：节点 c = a × b 回传：b.grad += 16×2 = 32.0，a.grad += 16×3 = 48.0（第二条支路）",
        "核心铁律：多分支汇入同一变量 a 时，梯度必须累加 (+=)：16.0 + 48.0 = 64.0！",
    ]

    frames = []
    for step in range(5):
        for _ in range(4):
            fig, ax = plt.subplots(figsize=(9.2, 4.7))
            ax.set_facecolor(BG_DARK)
            ax.axis("off")
            ax.set_xlim(0, 9.2)
            ax.set_ylim(0.0, 4.1)

            ax.text(4.6, 3.82, "微型 Autograd 自动微分引擎：逆拓扑排序 + 梯度累加 (+=)", ha="center", fontsize=12.6, fontweight="bold", color=CYAN)
            ax.text(4.6, 3.40, banners[step], ha="center", fontsize=10.3, fontweight="bold", color=YELLOW if step < 4 else GREEN)

            # 前向边
            edges = [("a", "c"), ("b", "c"), ("c", "d"), ("a", "d"), ("d", "y")]
            for u, v in edges:
                x1, y1, _, _ = nodes[u]
                x2, y2, _, _ = nodes[v]
                ax.annotate("", xy=(x2 - 0.62, y2), xytext=(x1 + 0.62, y1),
                            arrowprops=dict(arrowstyle="->", color=GRID_COLOR, lw=2.0), zorder=1)

            # 反向高亮边
            active_rev = []
            if step >= 1: active_rev.append(("y", "d", "× 2d = 16"))
            if step >= 2: active_rev.extend([("d", "c", "× 1"), ("d", "a", "× 1 (支路1: +16)")])
            if step >= 3: active_rev.extend([("c", "b", "× a=2"), ("c", "a", "× b=3 (支路2: +48)")])

            for u, v, lbl in active_rev:
                x1, y1, _, _ = nodes[u]
                x2, y2, _, _ = nodes[v]
                is_hi = (u == "d" and step == 2) or (u == "c" and step == 3) or (u == "y" and step == 1)
                col = YELLOW if is_hi else RED
                dy = 0.25 if (u == "d" and v == "a") else -0.18
                ax.annotate("", xy=(x2 + 0.62, y2 + dy * 0.4), xytext=(x1 - 0.62, y1 + dy * 0.4),
                            arrowprops=dict(arrowstyle="->", color=col, lw=2.6, linestyle="--"), zorder=4)
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + (0.36 if (u == "d" and v == "a") else -0.32)
                ax.text(mx, my, lbl, ha="center", va="center", fontsize=8.8, color=col, fontweight="bold")

            # 画节点
            gs = grad_states[step]
            for k, (nx, ny, val_txt, _) in nodes.items():
                cur_focus = (k == topo_order[step]) or (step == 4 and k == "a")
                ec = GREEN if (step == 4 and k == "a") else (YELLOW if cur_focus else CYAN)
                box = FancyBboxPatch((nx - 0.62, ny - 0.44), 1.24, 0.88,
                                     boxstyle="round,pad=0.05,rounding_size=0.14",
                                     facecolor=PANEL_DARK, edgecolor=ec, lw=2.6 if cur_focus else 1.8, zorder=5)
                ax.add_patch(box)
                ax.text(nx, ny + 0.14, val_txt, ha="center", va="center", fontsize=9.0, fontweight="bold", color=TEXT_MAIN, zorder=6)
                gcol = GREEN if (step == 4 and k == "a") else (RED if gs[k] != "?" else TEXT_SUB)
                ax.text(nx, ny - 0.26, f"g: {gs[k]}", ha="center", va="center", fontsize=8.3, fontweight="bold", color=gcol, zorder=6)

            ax.text(4.6, 0.22, "解析验证：$y = (ab + a)^2 = a^2(b+1)^2 \\Rightarrow \\partial y/\\partial a = 2a(b+1)^2 = 2\\times 2\\times 16 = 64.0$  （完全一致！）",
                    ha="center", fontsize=9.5, color=GREEN,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL_DARK, edgecolor=GREEN))
            fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.02)
            frames.append(fig_to_pil(fig))
            plt.close(fig)

    save_gif(frames, "02_autograd_dag", duration_ms=260, preview_idx=len(frames) - 2)


# =====================================================================
# 19. 03_lr_schedules.gif
# =====================================================================
def make_lr_schedules():
    T = 100
    steps = np.arange(T)
    lr_const = np.full(T, 0.08)
    lr_step = np.where(steps < 40, 0.08, np.where(steps < 75, 0.03, 0.008))
    warmup = 15
    lr_cos = np.array([
        0.10 * (t / warmup) if t < warmup else 0.004 + 0.5 * (0.10 - 0.004) * (1 + np.cos(np.pi * (t - warmup) / (T - warmup)))
        for t in steps
    ])

    # 模拟一个带噪声的损失函数收敛曲线
    rng = np.random.default_rng(99)
    noise = rng.normal(0, 0.03, size=T)

    def sim_loss(lrs):
        w = 3.5
        ls = []
        for t, lr in enumerate(lrs):
            loss = 0.5 * w**2 + 0.08 * np.sin(3 * w) + 0.1
            ls.append(max(0.02, loss))
            g = w + 0.24 * np.cos(3 * w) + noise[t] * 12
            w = w - lr * g
        return np.array(ls)

    loss_const = sim_loss(lr_const)
    loss_step = sim_loss(lr_step)
    loss_cos = sim_loss(lr_cos)

    frames = []
    for cur in range(4, T + 1, 4):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.5))
        fig.suptitle("学习率调度艺术：Warmup 预热防初期爆炸 + 余弦退火精细探底", fontsize=12.6, fontweight="bold", y=0.96)

        style_ax(ax1)
        ax1.axvspan(0, warmup, color=YELLOW, alpha=0.12, label="Warmup 预热阶段")
        ax1.plot(steps[:cur], lr_const[:cur], "--", color=RED, lw=2.0, label="恒定学习率 (Constant)")
        ax1.plot(steps[:cur], lr_step[:cur], color=ORANGE, lw=2.2, label="阶梯衰减 (Step Decay)")
        ax1.plot(steps[:cur], lr_cos[:cur], color=GREEN, lw=2.6, label="Warmup + 余弦退火 (Cosine)")
        ax1.set_xlim(0, T)
        ax1.set_ylim(0, 0.118)
        ax1.set_title("学习率 $\\eta(t)$ 随训练步数变化", fontsize=11, color=CYAN)
        ax1.set_xlabel("训练步数 Step")
        ax1.set_ylabel("学习率 $\\eta$")
        ax1.legend(loc="upper right", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.2)

        style_ax(ax2)
        ax2.plot(steps[:cur], loss_const[:cur], "--", color=RED, lw=2.0, label=f"Constant (Loss={loss_const[cur-1]:.3f})")
        ax2.plot(steps[:cur], loss_step[:cur], color=ORANGE, lw=2.2, label=f"Step Decay (Loss={loss_step[cur-1]:.3f})")
        ax2.plot(steps[:cur], loss_cos[:cur], color=GREEN, lw=2.6, label=f"Warmup+Cosine (Loss={loss_cos[cur-1]:.3f})")
        ax2.set_xlim(0, T)
        ax2.set_ylim(0, 6.6)
        ax2.set_title("对应验证 Loss 收敛曲线（后期退火抖动更小！）", fontsize=10.6, color=GREEN)
        ax2.set_xlabel("训练步数 Step")
        ax2.set_ylabel("Loss")
        ax2.legend(loc="upper right", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.3)

        fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.13, wspace=0.22)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "03_lr_schedules", duration_ms=130, preview_idx=len(frames) - 1)


# =====================================================================
# 20. 04_vit_patchify.gif
# =====================================================================
def make_vit_patchify():
    # 展示一张 3×3 网格图案被切分成 9 个 Patch，逐个飞成序列并加上 [CLS] 和位置编号
    patch_colors = [
        "#38BDF8", "#0EA5E9", "#0284C7",
        "#34D399", "#10B981", "#059669",
        "#FB923C", "#F97316", "#EA580C",
    ]
    frames = []
    for k in range(1, 11):  # 1..9 依次弹出 Patch，10 拼接 [CLS] + Pos
        fig, ax = plt.subplots(figsize=(9.4, 4.6))
        ax.set_facecolor(BG_DARK)
        ax.axis("off")
        ax.set_xlim(0, 10.5)
        ax.set_ylim(0, 4.6)

        ax.text(5.25, 4.30, "Vision Transformer (ViT)：如何把一张二维图片变成 Transformer 读得懂的“词元序列”？",
                ha="center", fontsize=11.6, fontweight="bold", color=CYAN)

        # 左边：原图 3x3 网格
        ax.text(1.55, 3.65, "1. 原始图像切分为 3×3 块 (Patch)", ha="center", fontsize=9.8, color=TEXT_MAIN, fontweight="bold")
        for idx in range(9):
            r, c = divmod(idx, 3)
            x0 = 0.55 + c * 0.68
            y0 = 2.65 - r * 0.68
            ec = YELLOW if idx == k - 1 else BG_DARK
            rect = Rectangle((x0, y0), 0.64, 0.64, facecolor=patch_colors[idx], edgecolor=ec, lw=2.8 if idx == k - 1 else 1.2, alpha=0.9)
            ax.add_patch(rect)
            ax.text(x0 + 0.32, y0 + 0.32, f"P{idx+1}", ha="center", va="center", color="#0F172A", fontweight="bold", fontsize=10)

        # 中间箭头
        ax.annotate("", xy=(3.85, 2.3), xytext=(2.85, 2.3), arrowprops=dict(arrowstyle="->", color=YELLOW, lw=3.0))
        ax.text(3.35, 2.62, "拉平 +\n线性投影", ha="center", fontsize=8.8, color=YELLOW, fontweight="bold")

        # 右边：1D Token 序列
        ax.text(7.1, 3.65, "2. 拼上 [CLS] 分类头 + 位置编码 → 送入 Transformer Encoder", ha="center", fontsize=9.8, color=GREEN, fontweight="bold")
        n_shown = min(k, 9)
        if k >= 10:
            # 画出 [CLS] token
            cls_box = FancyBboxPatch((4.05, 1.85), 0.52, 1.0, boxstyle="round,pad=0.02,rounding_size=0.08",
                                     facecolor=PURPLE, edgecolor="white", lw=2.0)
            ax.add_patch(cls_box)
            ax.text(4.31, 2.35, "CLS", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
            ax.text(4.31, 1.55, "+E0", ha="center", color=YELLOW, fontsize=8.2, fontweight="bold")

        for idx in range(n_shown):
            bx = 4.68 + idx * 0.58
            box = FancyBboxPatch((bx, 1.85), 0.50, 1.0, boxstyle="round,pad=0.02,rounding_size=0.08",
                                 facecolor=patch_colors[idx], edgecolor=YELLOW if idx == k - 1 else "white", lw=1.6)
            ax.add_patch(box)
            ax.text(bx + 0.25, 2.35, f"P{idx+1}", ha="center", va="center", color="#0F172A", fontweight="bold", fontsize=8.8)
            if k >= 10:
                ax.text(bx + 0.25, 1.55, f"+E{idx+1}", ha="center", color=YELLOW, fontsize=8.0, fontweight="bold")

        # 底部 Transformer 方框
        tf_box = FancyBboxPatch((4.05, 0.35), 5.85, 0.85, boxstyle="round,pad=0.04,rounding_size=0.14",
                                facecolor=PANEL_DARK, edgecolor=GREEN if k >= 10 else GRID_COLOR, lw=2.2)
        ax.add_patch(tf_box)
        ax.text(6.98, 0.78, "标准 Transformer Encoder（Self-Attention 全局看全图，打破 CNN 局部感受野限制！）",
                ha="center", va="center", fontsize=9.3, color=GREEN if k >= 10 else TEXT_SUB, fontweight="bold")

        fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.02)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    frames.extend([frames[-1]] * 4)
    save_gif(frames, "04_vit_patchify", duration_ms=260, preview_idx=len(frames) - 1)


# =====================================================================
# 21. 05_beam_search_tree.gif
# =====================================================================
def make_beam_search_tree():
    # 经典例子：<BOS> -> A(0.5) vs B(0.4)
    # 贪心选 A(0.5)，但 A 后面最好只有 C(0.3) -> 联合 0.15
    # Beam(K=2) 保留 A 和 B，B 后面有 D(0.9) -> 联合 0.36 完胜！
    frames = []
    stages = [
        ("步骤 1：起点 <BOS> 预测第 1 个词 —— “小猫”(0.50) 暂时领先 “今天”(0.40)", 1),
        ("步骤 2：贪心搜索（红）扔掉“今天”，只留“小猫”；Beam Search K=2（绿）两者都保留！", 2),
        ("步骤 3：展开第 2 个词 —— “小猫→跳”(0.5×0.3=0.15)，“今天→下雨”(0.4×0.9=0.36) 反超！", 3),
        ("最终结论：Beam Search 以联合概率 0.36 完胜贪心搜索的 0.15，避免短视局部最优！", 4),
    ]
    for title, st in stages:
        for _ in range(4):
            fig, ax = plt.subplots(figsize=(9.2, 4.7))
            ax.set_facecolor(BG_DARK)
            ax.axis("off")
            ax.set_xlim(0, 9.2)
            ax.set_ylim(0, 4.2)

            ax.text(4.6, 3.92, "序列解码算法对决：贪心搜索（Greedy） vs 束搜索（Beam Search, K=2）",
                    ha="center", fontsize=12.4, fontweight="bold", color=CYAN)
            ax.text(4.6, 3.50, title, ha="center", fontsize=10.2, fontweight="bold", color=YELLOW if st < 4 else GREEN)

            # 节点位置
            pos = {
                "bos": (1.1, 2.0),
                "a": (3.9, 2.85),
                "b": (3.9, 1.15),
                "ac": (7.3, 3.05),
                "ad": (7.3, 2.30),
                "bc": (7.3, 1.50),
                "bd": (7.3, 0.75),
            }
            def draw_node(k, txt, ec, bg=PANEL_DARK):
                x, y = pos[k]
                box = FancyBboxPatch((x - 0.78, y - 0.30), 1.56, 0.60,
                                     boxstyle="round,pad=0.04,rounding_size=0.12",
                                     facecolor=bg, edgecolor=ec, lw=2.3, zorder=5)
                ax.add_patch(box)
                ax.text(x, y, txt, ha="center", va="center", fontsize=9.0, fontweight="bold", color=TEXT_MAIN, zorder=6)

            def draw_edge(u, v, lbl, col, lw=2.2):
                x1, y1 = pos[u]; x2, y2 = pos[v]
                ax.annotate("", xy=(x2 - 0.80, y2), xytext=(x1 + 0.80, y1),
                            arrowprops=dict(arrowstyle="->", color=col, lw=lw), zorder=3)
                ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.16, lbl, ha="center", fontsize=8.8, color=col, fontweight="bold")

            draw_node("bos", "<BOS>\nP = 1.00", CYAN)
            if st >= 1:
                draw_edge("bos", "a", "0.50", RED if st >= 2 else CYAN, 2.6)
                draw_edge("bos", "b", "0.40", GREEN if st >= 2 else CYAN, 2.6)
                draw_node("a", "小猫\n0.50", RED if st >= 2 else CYAN)
                draw_node("b", "今天\n0.40 (Beam留)", GREEN if st >= 2 else CYAN)
            if st >= 3:
                draw_edge("a", "ac", "×0.30", RED, 2.5)
                draw_edge("a", "ad", "×0.20", GRID_COLOR, 1.5)
                draw_edge("b", "bc", "×0.10", GRID_COLOR, 1.5)
                draw_edge("b", "bd", "×0.90", GREEN, 3.0)
                draw_node("ac", "小猫 跳\n0.15 (贪心终点)", RED)
                draw_node("ad", "小猫 睡\n0.10", GRID_COLOR)
                draw_node("bc", "今天 吃\n0.04", GRID_COLOR)
                draw_node("bd", "今天 下雨\n0.36 ★全局最优!", GREEN, "#064E3B")

            fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.02)
            frames.append(fig_to_pil(fig))
            plt.close(fig)

    save_gif(frames, "05_beam_search_tree", duration_ms=260, preview_idx=len(frames) - 1)


# =====================================================================
# 22. 06_rope_rotation.gif
# =====================================================================
def make_rope_rotation():
    # 展示两个向量 q 和 k 分别位于 m 和 n=m+2，随着整体在句子中滑动 (m=0 -> 10)，
    # 两个向量都在旋转，但它们之间的夹角 Δθ = 2θ 与点积 q_m · k_n 始终严格恒定！
    q0 = np.array([1.0, 0.2])
    k0 = np.array([0.85, 0.55])
    theta = 0.42  # 每步旋转弧度
    delta = 2     # 相对距离 n - m = 2

    def rot(v, ang):
        c, s = np.cos(ang), np.sin(ang)
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

    ms = np.linspace(0, 10, 31)
    frames = []
    for m in ms:
        n = m + delta
        qm = rot(q0, m * theta)
        kn = rot(k0, n * theta)
        dot_val = float(np.dot(qm, kn))
        ang_q = np.degrees(np.arctan2(qm[1], qm[0]))
        ang_k = np.degrees(np.arctan2(kn[1], kn[0]))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.5), gridspec_kw={"width_ratios": [1.1, 1.0]})
        fig.suptitle("现代大模型标配：RoPE 旋转位置编码 —— 绝对位置在转，相对夹角永恒不变！", fontsize=12.0, fontweight="bold", y=0.96)

        style_ax(ax1)
        circ = Circle((0, 0), 1.05, fill=False, edgecolor=GRID_COLOR, linestyle="--", lw=1.2)
        ax1.add_patch(circ)
        ax1.annotate("", xy=(qm[0], qm[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=CYAN, lw=3.0), zorder=6)
        ax1.annotate("", xy=(kn[0], kn[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=3.0), zorder=6)
        ax1.text(qm[0] * 1.16, qm[1] * 1.16, f"$q_m$\n(pos={m:.1f})", color=CYAN, ha="center", va="center", fontsize=9.2, fontweight="bold")
        ax1.text(kn[0] * 1.16, kn[1] * 1.16, f"$k_n$\n(pos={n:.1f})", color=ORANGE, ha="center", va="center", fontsize=9.2, fontweight="bold")
        ax1.set_xlim(-1.48, 1.48)
        ax1.set_ylim(-1.48, 1.48)
        ax1.set_aspect("equal")
        ax1.set_title(f"同步平移句子位置：m={m:.1f}, n={n:.1f}（相对距离恒为 2）", fontsize=10.2, color=YELLOW)

        # 右：内积随 m 变化的恒定水平线
        style_ax(ax2)
        m_hist = ms[ms <= m + 1e-6]
        d_hist = np.full_like(m_hist, dot_val)
        ax2.plot(m_hist, d_hist, color=GREEN, lw=3.0, label="内积 $q_m^T k_n = R(m\\theta)q_0 \\cdot R(n\\theta)k_0$")
        ax2.scatter([m], [dot_val], color=YELLOW, s=85, zorder=8)
        ax2.set_xlim(0, 10.5)
        ax2.set_ylim(-0.2, 1.2)
        ax2.set_xlabel("词元在句子中的绝对位置 m（保持 n - m = 2）")
        ax2.set_ylabel("注意力点积得分 $q_m^T k_n$")
        ax2.set_title(f"点积得分恒等于 {dot_val:.4f}（完美实现相对位置编码！）", fontsize=10.3, color=GREEN, fontweight="bold")
        ax2.legend(loc="lower right", facecolor=BG_DARK, edgecolor=GREEN, fontsize=8.6)
        ax2.text(
            0.5, 0.72,
            "旋转矩阵正交性魔法：\n$R(m\\theta)^T R(n\\theta) = R((n-m)\\theta)$\n内积只取决于相对距离 $(n - m)$！",
            fontsize=9.3, color=TEXT_MAIN,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=BG_DARK, edgecolor=CYAN),
        )

        fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.13, wspace=0.22)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "06_rope_rotation", duration_ms=105, preview_idx=14)


# =====================================================================
# 23. 07_moe_routing.gif
# =====================================================================
def make_moe_routing():
    tokens = [
        ("代码 token:\n`def fib(n):`", [0.68, 0.04, 0.22, 0.06], [0, 2]),
        ("数学 token:\n`∫ x² dx`", [0.18, 0.72, 0.05, 0.05], [1, 0]),
        ("古诗 token:\n`明月几时有`", [0.05, 0.07, 0.24, 0.64], [3, 2]),
        ("翻译 token:\n`Hello→你好`", [0.08, 0.06, 0.61, 0.25], [2, 3]),
    ]
    exp_names = ["专家 1\n(编程/逻辑)", "专家 2\n(数学/推理)", "专家 3\n(多语/常识)", "专家 4\n(文学/创作)"]

    frames = []
    for tok_txt, probs, top2 in tokens:
        for _ in range(5):
            fig, ax = plt.subplots(figsize=(9.2, 4.7))
            ax.set_facecolor(BG_DARK)
            ax.axis("off")
            ax.set_xlim(0, 9.6)
            ax.set_ylim(0, 4.5)

            ax.text(4.8, 4.20, "稀疏混合专家（MoE）：总参数巨大，但每个词只激活 Top-2 专家，算力极省！",
                    ha="center", fontsize=12.0, fontweight="bold", color=CYAN)

            # 输入 Token
            tbox = FancyBboxPatch((0.35, 1.75), 1.75, 1.0, boxstyle="round,pad=0.05,rounding_size=0.14",
                                  facecolor=PANEL_DARK, edgecolor=YELLOW, lw=2.5)
            ax.add_patch(tbox)
            ax.text(1.22, 2.25, tok_txt, ha="center", va="center", fontsize=9.2, fontweight="bold", color=YELLOW)

            # Router 门控
            rbox = FancyBboxPatch((2.75, 1.80), 1.45, 0.90, boxstyle="round,pad=0.05,rounding_size=0.14",
                                  facecolor="#312E81", edgecolor=PURPLE, lw=2.4)
            ax.add_patch(rbox)
            ax.text(3.47, 2.25, "Router\n门控路由\nTop-2", ha="center", va="center", fontsize=9.0, fontweight="bold", color="white")
            ax.annotate("", xy=(2.72, 2.25), xytext=(2.14, 2.25), arrowprops=dict(arrowstyle="->", color=YELLOW, lw=2.5))

            # 4 个专家
            ys = [3.35, 2.55, 1.75, 0.95]
            for i, ey in enumerate(ys):
                active = i in top2
                ec = GREEN if active else GRID_COLOR
                bg = "#064E3B" if active else PANEL_DARK
                ebox = FancyBboxPatch((5.25, ey - 0.30), 1.80, 0.60, boxstyle="round,pad=0.03,rounding_size=0.12",
                                      facecolor=bg, edgecolor=ec, lw=2.5 if active else 1.2)
                ax.add_patch(ebox)
                ax.text(6.15, ey, exp_names[i], ha="center", va="center", fontsize=8.6,
                        color="white" if active else TEXT_SUB, fontweight="bold" if active else "normal")

                # Router -> Expert 连线
                ax.annotate("", xy=(5.22, ey), xytext=(4.24, 2.25),
                            arrowprops=dict(arrowstyle="->", color=GREEN if active else GRID_COLOR,
                                            lw=2.8 if active else 1.0, linestyle="-" if active else ":"))
                ax.text(4.72, (ey + 2.25) / 2 + 0.08, f"{probs[i]:.2f}", ha="center", fontsize=8.5,
                        color=YELLOW if active else TEXT_SUB, fontweight="bold" if active else "normal")

                # Active Expert -> Output 加权融合
                if active:
                    ax.annotate("", xy=(7.88, 2.25), xytext=(7.08, ey),
                                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.8))

            # 输出融合节点
            obox = FancyBboxPatch((7.92, 1.75), 1.40, 1.0, boxstyle="round,pad=0.05,rounding_size=0.14",
                                  facecolor=PANEL_DARK, edgecolor=ORANGE, lw=2.5)
            ax.add_patch(obox)
            w0, w1 = probs[top2[0]], probs[top2[1]]
            wn0, wn1 = w0 / (w0 + w1), w1 / (w0 + w1)
            ax.text(8.62, 2.25, f"加权融合输出\n{wn0:.2f}·E{top2[0]+1}\n+{wn1:.2f}·E{top2[1]+1}",
                    ha="center", va="center", fontsize=8.8, fontweight="bold", color=ORANGE)

            ax.text(4.8, 0.25, "灰色专家本步完全休眠（0 FLOPs）！这就是 DeepSeek / Mixtral “大参数量、低推理成本”的秘密。",
                    ha="center", fontsize=9.4, color=GREEN,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL_DARK, edgecolor=GREEN))
            fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.02)
            frames.append(fig_to_pil(fig))
            plt.close(fig)

    save_gif(frames, "07_moe_routing", duration_ms=260, preview_idx=6)


# =====================================================================
# 24. 08_memory_breakdown.gif
# =====================================================================
def make_memory_breakdown():
    # 7B 参数模型训练静态显存账本（单位 GB）：
    # 1. FP32 全量训练：参数 28 + 梯度 28 + Adam状态(m,v) 56 = 112 GB
    # 2. BF16 混合精度训练：BF16参数 14 + BF16梯度 14 + FP32主权重与Adam(4+4+4)*7 = 84 -> 共 112 GB? 标准混合精度：权重2B+梯度2B+主权重4B+m4B+v4B = 16B/param -> 112GB (但激活值减半！)
    #    用经典对比：FP32全量(参数28+梯度28+Adam56=112GB) -> BF16+8bit优化器(参数14+梯度14+8bit Adam 14=42GB) -> QLoRA 4bit(底座3.5+LoRA参数梯度优化器0.6=4.1GB!)
    labels = ["FP32 全参数\nAdam 训练", "BF16 + 8-bit\n优化器训练", "4-bit QLoRA\n高效微调"]
    params = np.array([28.0, 14.0, 4.0])
    grads = np.array([28.0, 14.0, 0.4])
    optim = np.array([56.0, 14.0, 0.8])
    totals = params + grads + optim

    ts = np.linspace(0.08, 1.0, 20)
    frames = []
    for t in ts:
        fig, ax = plt.subplots(figsize=(9.0, 4.6))
        style_ax(ax)
        fig.suptitle("7B（70亿参数）大模型训练显存账本：为什么普通显卡以前训不动，现在 QLoRA 轻松跑？",
                     fontsize=11.8, fontweight="bold", y=0.96)

        x = np.arange(3)
        p_t, g_t, o_t = params * t, grads * t, optim * t
        ax.bar(x, p_t, width=0.48, color=CYAN, label="模型权重参数 (Weights)")
        ax.bar(x, g_t, bottom=p_t, width=0.48, color=ORANGE, label="反向梯度 (Gradients)")
        ax.bar(x, o_t, bottom=p_t + g_t, width=0.48, color=PURPLE, label="Adam 优化器状态 (m, v)")

        # 画消费级 24GB 显卡红线
        ax.axhline(24.0, color=GREEN, lw=2.2, linestyle="--", label="单张 RTX 4090 显存红线 (24 GB)")
        ax.axhline(80.0, color=RED, lw=1.6, linestyle=":", label="单张 A100/H100 显存线 (80 GB)")

        for i in range(3):
            tot = totals[i] * t
            ax.text(i, tot + 2.2, f"{tot:.1f} GB", ha="center", fontsize=11, fontweight="bold",
                    color=GREEN if totals[i] < 24 else (YELLOW if totals[i] < 80 else RED))

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, 130)
        ax.set_ylabel("静态显存占用（GB，不含激活值）")
        ax.set_title("显存黄金公式：FP32 全量训练 ≈ 参数量 × 16 字节（其中优化器状态占了一半！）", fontsize=10.5, color=YELLOW)
        ax.legend(loc="upper right", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.6)
        fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.14)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    frames.extend([frames[-1]] * 6)
    save_gif(frames, "08_memory_breakdown", duration_ms=100, preview_idx=len(frames) - 1)


if __name__ == "__main__":
    make_feature_scaling_contour()
    make_autograd_dag()
    make_lr_schedules()
    make_vit_patchify()
    make_beam_search_tree()
    make_rope_rotation()
    make_moe_routing()
    make_memory_breakdown()
    print("=== PART 3 ALL 8 ADVANCED GIFS DONE ===")
