# -*- coding: utf-8 -*-
"""
生成 V3.0 扩展篇 Part 4b（第 11~12 章，共 6 张高清中文算法动图）：
31. 11_mdp_value_iteration.gif   —— 4×4 网格世界贝尔曼价值迭代热力图与最优策略箭头涌现
32. 11_ppo_clip_surrogate.gif    —— PPO Clip 截断护栏函数 [1-ε, 1+ε] 防止策略一步迈崩
33. 11_grpo_group_advantage.gif  —— DeepSeek-R1 GRPO 群体相对优势采样与策略概率更新
34. 12_gnn_message_passing.gif   —— 图神经网络 GCN 1跳/2跳消息传递与邻居特征聚合动画
35. 12_knowledge_distillation.gif —— 知识蒸馏：高温软化教师概率暴露暗知识指导学生模型
36. 12_flash_attention_tiling.gif —— FlashAttention 片上 SRAM 分块流式计算 vs 传统 HBM 内存墙
"""

import io
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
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


def save_gif(frames, name, duration_ms=140, preview_idx=None):
    gif_path = os.path.join(OUT_GIF, f"{name}.gif")
    png_path = os.path.join(OUT_PNG, f"{name}.png")
    if preview_idx is None:
        preview_idx = len(frames) * 2 // 3
    frames[preview_idx].save(png_path)
    durations = [duration_ms] * len(frames)
    durations[-1] = duration_ms * 10
    pal_frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal_frames[0].save(
        gif_path, save_all=True, append_images=pal_frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    print(f"[OK] {gif_path} ({len(frames)} frames, {os.path.getsize(gif_path)/1024:.1f} KB)")


def style_ax(ax, grid=True):
    ax.set_facecolor(PANEL_DARK)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    if grid:
        ax.grid(True, color=GRID_COLOR, alpha=0.45, linestyle="--", linewidth=0.7)


# =====================================================================
# 31. 11_mdp_value_iteration.gif
# =====================================================================
def make_mdp_value_iteration():
    # 4x4 网格：(0,3)宝藏+10，(1,3)陷阱-10，(1,1)墙体，每走一步 -0.2，γ=0.9
    gamma = 0.9
    goal = (0, 3)
    trap = (1, 3)
    wall = (1, 1)
    actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    arrows = ["↑", "↓", "←", "→"]

    V = np.zeros((4, 4))
    V[goal] = 10.0
    V[trap] = -10.0

    history = [(0, V.copy(), np.full((4, 4), "", dtype=object))]
    for it in range(1, 11):
        new_V = V.copy()
        pol = np.full((4, 4), "", dtype=object)
        for r in range(4):
            for c in range(4):
                if (r, c) in (goal, trap, wall):
                    continue
                best_q, best_a = -1e9, 0
                for a_idx, (dr, dc) in enumerate(actions):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < 4 and 0 <= nc < 4) or (nr, nc) == wall:
                        nr, nc = r, c
                    q = -0.2 + gamma * V[nr, nc]
                    if q > best_q:
                        best_q, best_a = q, a_idx
                new_V[r, c] = best_q
                pol[r, c] = arrows[best_a]
        V = new_V
        history.append((it, V.copy(), pol.copy()))

    frames = []
    for it, vmat, pol in history:
        fig, ax = plt.subplots(figsize=(8.6, 4.8))
        fig.suptitle("马尔可夫决策过程（MDP）贝尔曼价值迭代：宝藏价值一步步反向传播全图！", fontsize=12.0, fontweight="bold", y=0.96)
        disp = vmat.copy()
        disp[wall] = np.nan
        im = ax.imshow(disp, cmap="RdYlGn", vmin=-10, vmax=10)
        for r in range(4):
            for c in range(4):
                if (r, c) == wall:
                    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#334155", edgecolor=TEXT_SUB))
                    ax.text(c, r, "墙体", ha="center", va="center", color=TEXT_SUB, fontsize=11, fontweight="bold")
                elif (r, c) == goal:
                    ax.text(c, r, "宝藏\n+10.0", ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
                elif (r, c) == trap:
                    ax.text(c, r, "陷阱\n-10.0", ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
                else:
                    val = vmat[r, c]
                    txt_col = "#0F172A" if abs(val) < 6.5 else "white"
                    arr = pol[r, c]
                    ax.text(c, r, f"{arr}\n{val:.2f}" if arr else f"{val:.2f}",
                            ha="center", va="center", color=txt_col, fontsize=11, fontweight="bold")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_title(f"第 {it:02d} 轮贝尔曼更新：$V(s) \\leftarrow \\max_a [R + 0.9\\, V(s')]$  |  箭头 = 当前最优策略",
                     fontsize=10.6, color=YELLOW, fontweight="bold", pad=10)
        cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cbar.set_label("状态价值 $V(s)$", color=TEXT_MAIN)
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_SUB)
        fig.subplots_adjust(left=0.10, right=0.86, top=0.82, bottom=0.10)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "11_mdp_value_iteration", duration_ms=320, preview_idx=len(frames) - 1)


# =====================================================================
# 32. 11_ppo_clip_surrogate.gif
# =====================================================================
def make_ppo_clip_surrogate():
    r = np.linspace(0.3, 1.8, 200)
    eps = 0.2
    pos_unclipped = r * 1.0
    pos_clipped = np.minimum(r, np.clip(r, 1 - eps, 1 + eps)) * 1.0
    neg_unclipped = r * (-1.0)
    neg_clipped = np.minimum(r * (-1.0), np.clip(r, 1 - eps, 1 + eps) * (-1.0))

    cur_rs = np.linspace(0.45, 1.65, 24)
    frames = []
    for rc in cur_rs:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.5))
        fig.suptitle("PPO 核心防翻车护栏：截断区间 $[1-\\epsilon, 1+\\epsilon] = [0.8, 1.2]$ 限制策略更新步幅",
                     fontsize=12.0, fontweight="bold", y=0.96)

        # 左：A > 0 好动作
        style_ax(ax1)
        ax1.axvspan(1 - eps, 1 + eps, color=GREEN, alpha=0.12, label="安全信任区 [0.8, 1.2]")
        ax1.plot(r, pos_unclipped, "--", color=TEXT_SUB, lw=1.8, label="无截断 $r \\cdot A$")
        ax1.plot(r, pos_clipped, color=GREEN, lw=2.8, label="PPO 截断目标 $L^{\\mathrm{CLIP}}$")
        yc = min(rc, np.clip(rc, 1 - eps, 1 + eps))
        ax1.scatter([rc], [yc], color=YELLOW, s=90, edgecolor="white", zorder=8)
        ax1.set_title("好动作（优势 $A > 0$）：超过 1.2 截平，梯度归零！", fontsize=10.2, color=GREEN, fontweight="bold")
        ax1.set_xlabel("新旧策略概率比 $r(\\theta) = \\pi_\\theta / \\pi_{\\mathrm{old}}$")
        ax1.set_ylabel("目标函数值")
        ax1.set_xlim(0.3, 1.8); ax1.set_ylim(0.2, 1.9)
        ax1.legend(loc="lower right", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.2)
        if rc > 1.2:
            ax1.text(1.12, 1.48, "已触顶护栏!\n停止盲目猛增概率", fontsize=8.8, color=YELLOW,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_DARK, edgecolor=YELLOW))

        # 右：A < 0 坏动作
        style_ax(ax2)
        ax2.axvspan(1 - eps, 1 + eps, color=ORANGE, alpha=0.12, label="安全信任区 [0.8, 1.2]")
        ax2.plot(r, neg_unclipped, "--", color=TEXT_SUB, lw=1.8, label="无截断 $r \\cdot A$")
        ax2.plot(r, neg_clipped, color=RED, lw=2.8, label="PPO 截断目标 $L^{\\mathrm{CLIP}}$")
        yc2 = min(-rc, -np.clip(rc, 1 - eps, 1 + eps))
        ax2.scatter([rc], [yc2], color=YELLOW, s=90, edgecolor="white", zorder=8)
        ax2.set_title("坏动作（优势 $A < 0$）：低于 0.8 截平，不一下删绝！", fontsize=10.2, color=RED, fontweight="bold")
        ax2.set_xlabel("新旧策略概率比 $r(\\theta) = \\pi_\\theta / \\pi_{\\mathrm{old}}$")
        ax2.set_xlim(0.3, 1.8); ax2.set_ylim(-1.9, -0.2)
        ax2.legend(loc="lower left", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.2)
        if rc < 0.8:
            ax2.text(0.36, -0.62, "已触底护栏!\n防止策略坍塌", fontsize=8.8, color=YELLOW,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_DARK, edgecolor=YELLOW))

        fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.13, wspace=0.20)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "11_ppo_clip_surrogate", duration_ms=130, preview_idx=18)


# =====================================================================
# 33. 11_grpo_group_advantage.gif
# =====================================================================
def make_grpo_group_advantage():
    # DeepSeek-R1 GRPO：同一道题采样 6 条推理链，奖励分别为 [1, 0, 1, 0, 1, 0] 或含格式分 [1.0, 0.1, 1.0, 0.0, 0.9, 0.2]
    names = ["回答 o1\n(答对+规范)", "回答 o2\n(算错)", "回答 o3\n(答对+规范)", "回答 o4\n(乱答)", "回答 o5\n(答对略乱)", "回答 o6\n(算错)"]
    rewards = np.array([1.0, 0.1, 1.0, 0.0, 0.9, 0.2])
    mean_r = rewards.mean()
    std_r = rewards.std()
    adv = (rewards - mean_r) / std_r
    p0 = np.full(6, 1 / 6)

    ts = np.linspace(0, 1, 20)
    frames = []
    for t in ts:
        # 策略概率随相对优势平滑演化
        logits = 1.6 * t * adv
        p = np.exp(logits - logits.max())
        p /= p.sum()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.6))
        fig.suptitle("DeepSeek-R1 核心算法 GRPO：无需 Critic 价值网络，用组内相对优势进化推理！",
                     fontsize=11.8, fontweight="bold", y=0.96)

        style_ax(ax1)
        bar_cols = [GREEN if a > 0 else RED for a in adv]
        ax1.bar(range(6), adv, color=bar_cols, edgecolor="white", width=0.55, alpha=0.88)
        ax1.axhline(0, color=YELLOW, lw=1.6)
        for i, a in enumerate(adv):
            ax1.text(i, a + (0.08 if a > 0 else -0.18), f"{a:+.2f}", ha="center", fontsize=9.2, fontweight="bold")
        ax1.set_xticks(range(6)); ax1.set_xticklabels([f"o{i+1}" for i in range(6)], fontsize=9.8)
        ax1.set_ylim(-1.6, 1.55)
        ax1.set_ylabel("群体相对优势 $A_i = (r_i - \\mu) / \\sigma$")
        ax1.set_title(f"同题采样 6 份答案：均值 $\\mu={mean_r:.2f}$，标准差 $\\sigma={std_r:.2f}$", fontsize=10.2, color=CYAN)

        style_ax(ax2)
        ax2.bar(range(6), p, color=bar_cols, edgecolor="white", width=0.55, alpha=0.88)
        for i, pi in enumerate(p):
            ax2.text(i, pi + 0.015, f"{pi*100:.0f}%", ha="center", fontsize=9.2, fontweight="bold")
        ax2.set_xticks(range(6)); ax2.set_xticklabels([f"o{i+1}" for i in range(6)], fontsize=9.8)
        ax2.set_ylim(0, 0.45)
        ax2.set_ylabel("策略生成概率 $\\pi_\\theta(o_i | q)$")
        ax2.set_title(f"策略梯度更新进度 {int(t*100)}%（绿柱推高，红柱压低！）", fontsize=10.3, color=GREEN, fontweight="bold")

        fig.subplots_adjust(left=0.08, right=0.97, top=0.83, bottom=0.13, wspace=0.22)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    frames.extend([frames[-1]] * 4)
    save_gif(frames, "11_grpo_group_advantage", duration_ms=130, preview_idx=len(frames) - 1)


# =====================================================================
# 34. 12_gnn_message_passing.gif
# =====================================================================
def make_gnn_message_passing():
    # 6 节点小图，展示节点 0 如何在 0 跳、1 跳、2 跳中逐步收集全图信息
    pos = {
        0: (4.6, 2.2),
        1: (2.6, 3.0),
        2: (2.6, 1.3),
        3: (6.6, 2.9),
        4: (0.9, 2.2),
        5: (8.2, 1.8),
    }
    edges = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 5)]
    stages = [
        ("第 0 层（初始状态）：中心节点 A 仅知道自己的原始特征 $h_A^{(0)}$", {0}, set()),
        ("第 1 层 GCN（1 跳消息传递）：节点 A 聚合直接邻居 B、C、D 的特征！", {0, 1, 2, 3}, {(0, 1), (0, 2), (0, 3)}),
        ("第 2 层 GCN（2 跳消息传递）：因为 B、D 刚吸收了 E、F，A 间接拥有了 2 跳视野！", {0, 1, 2, 3, 4, 5}, set(edges)),
    ]
    labels = {0: "A\n(目标)", 1: "B", 2: "C", 3: "D", 4: "E\n(2跳)", 5: "F\n(2跳)"}

    frames = []
    for title, active_nodes, active_edges in stages:
        for _ in range(5):
            fig, ax = plt.subplots(figsize=(9.2, 4.6))
            ax.set_facecolor(BG_DARK); ax.axis("off")
            ax.set_xlim(0, 9.2); ax.set_ylim(0.2, 4.3)
            ax.text(4.6, 4.02, "图神经网络（GCN）消息传递机制：$H^{(l+1)} = \\sigma(\\tilde{D}^{-1/2}\\tilde{A}\\tilde{D}^{-1/2} H^{(l)} W^{(l)})$",
                    ha="center", fontsize=11.6, fontweight="bold", color=CYAN)
            ax.text(4.6, 3.60, title, ha="center", fontsize=10.3, fontweight="bold", color=YELLOW)

            for u, v in edges:
                x1, y1 = pos[u]; x2, y2 = pos[v]
                is_act = (u, v) in active_edges
                ax.plot([x1, x2], [y1, y2], color=GREEN if is_act else GRID_COLOR, lw=3.2 if is_act else 1.5, zorder=2)

            for idx, (nx, ny) in pos.items():
                if idx == 0:
                    fc, ec = "#0369A1", YELLOW
                elif idx in active_nodes:
                    fc, ec = "#065F46", GREEN
                else:
                    fc, ec = PANEL_DARK, GRID_COLOR
                ax.add_patch(Circle((nx, ny), 0.44, facecolor=fc, edgecolor=ec, lw=2.8, zorder=5))
                ax.text(nx, ny, labels[idx], ha="center", va="center", color="white", fontsize=9.8, fontweight="bold", zorder=6)

            ax.text(4.6, 0.45, "每叠 1 层 GNN，节点的“感受野”就向外扩散 1 跳；但叠太深（如 10 层）会让所有节点特征趋同（过平滑）！",
                    ha="center", fontsize=9.3, color=ORANGE,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL_DARK, edgecolor=ORANGE))
            fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.02)
            frames.append(fig_to_pil(fig))
            plt.close(fig)

    save_gif(frames, "12_gnn_message_passing", duration_ms=260, preview_idx=len(frames) - 1)


# =====================================================================
# 35. 12_knowledge_distillation.gif
# =====================================================================
def make_knowledge_distillation():
    classes = ["猫", "狗", "狐狸", "汽车", "飞机"]
    logits = np.array([7.5, 4.2, 3.6, -1.5, -2.0])
    temps = [1.0, 1.3, 1.8, 2.4, 3.2, 4.0, 5.0]

    frames = []
    for T in temps:
        z = (logits - logits.max()) / T
        p = np.exp(z); p /= p.sum()
        for _ in range(3):
            fig, ax = plt.subplots(figsize=(8.8, 4.6))
            style_ax(ax)
            fig.suptitle("知识蒸馏（Knowledge Distillation）：提高温度 T，让大模型吐露“暗知识”！",
                         fontsize=12.2, fontweight="bold", y=0.96)
            cols = [CYAN, GREEN, ORANGE, GRID_COLOR, GRID_COLOR]
            bars = ax.bar(classes, p, color=cols, edgecolor="white", width=0.52)
            for b, pi in zip(bars, p):
                ax.text(b.get_x() + b.get_width() / 2, pi + 0.02, f"{pi*100:.1f}%", ha="center", fontsize=10, fontweight="bold")
            ax.set_ylim(0, 1.12)
            ax.set_ylabel("教师软标签概率 $\\mathrm{Softmax}(z / T)$")
            msg = "T=1.0（接近硬标签：只说它是猫，狗和汽车概率几乎都是0%）" if T < 1.5 else (
                f"T={T:.1f}（升温软化：暴露暗知识 —— “猫很像狗和狐狸，但绝不像汽车和飞机！”）"
            )
            ax.set_title(msg, fontsize=10.4, color=YELLOW if T < 2.5 else GREEN, fontweight="bold", pad=8)
            fig.subplots_adjust(left=0.10, right=0.96, top=0.83, bottom=0.12)
            frames.append(fig_to_pil(fig))
            plt.close(fig)

    save_gif(frames, "12_knowledge_distillation", duration_ms=160, preview_idx=len(frames) - 1)


# =====================================================================
# 36. 12_flash_attention_tiling.gif
# =====================================================================
def make_flash_attention_tiling():
    # 对比：左侧标准注意力要在慢速 HBM 写入整个 4x4 (N×N) 大矩阵；右侧 FlashAttention 每次只在高速 SRAM 算一小块
    frames = []
    blocks = [(r, c) for r in range(4) for c in range(4)]
    for step, (br, bc) in enumerate(blocks):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.6))
        fig.suptitle(f"FlashAttention 打破 GPU 内存墙（处理第 {step+1:02d}/16 块）：用高速 SRAM 分块消灭 $O(N^2)$ 显存搬运！",
                     fontsize=11.4, fontweight="bold", y=0.96)

        # 左：标准注意力（整块 N×N 在慢速 HBM 里来回搬运）
        ax1.set_facecolor(PANEL_DARK)
        ax1.imshow(np.ones((4, 4)) * 0.45, cmap="Reds", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax1.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=RED, lw=1.2))
                ax1.text(j, i, "HBM\n读写", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax1.set_title("标准注意力：完整 $N\\times N$ 矩阵落盘慢速 HBM\n显存 $O(N^2)$，长上下文直接 OOM 爆显存！",
                      fontsize=9.8, color=RED, fontweight="bold")
        ax1.set_xticks([]); ax1.set_yticks([])

        # 右：FlashAttention 分块 Online Softmax
        done_mat = np.zeros((4, 4))
        for idx in range(step):
            r0, c0 = blocks[idx]
            done_mat[r0, c0] = 0.55
        done_mat[br, bc] = 1.0
        ax2.imshow(done_mat, cmap="YlGn", vmin=0, vmax=1.2)
        for i in range(4):
            for j in range(4):
                ax2.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=GRID_COLOR, lw=1.2))
                if (i, j) == (br, bc):
                    ax2.text(j, i, "SRAM\n热算!", ha="center", va="center", color="white", fontsize=9.2, fontweight="bold")
                elif done_mat[i, j] > 0:
                    ax2.text(j, i, "已融合", ha="center", va="center", color="#0F172A", fontsize=8.5, fontweight="bold")
        ax2.add_patch(Rectangle((bc - 0.5, br - 0.5), 1, 1, fill=False, edgecolor=YELLOW, lw=3.2))
        ax2.set_title("FlashAttention：分块在极速片上 SRAM 用 Online Softmax 累加\n零 $N\\times N$ 矩阵落盘，显存降至 $O(N)$、提速 3~4 倍！",
                      fontsize=9.8, color=GREEN, fontweight="bold")
        ax2.set_xticks([]); ax2.set_yticks([])

        fig.subplots_adjust(left=0.05, right=0.95, top=0.79, bottom=0.08, wspace=0.16)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "12_flash_attention_tiling", duration_ms=220, preview_idx=10)


if __name__ == "__main__":
    make_mdp_value_iteration()
    make_ppo_clip_surrogate()
    make_grpo_group_advantage()
    make_gnn_message_passing()
    make_knowledge_distillation()
    make_flash_attention_tiling()
    print("=== PART 4B ALL 6 GIFS DONE ===")
