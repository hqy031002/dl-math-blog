# -*- coding: utf-8 -*-
"""
生成 V3.0 扩展篇 Part 4a（第 09~10 章，共 6 张高清中文算法动图）：
25. 09_pca_projection.gif        —— PCA 旋转投影轴寻找最大方差主成分方向与正交投影重建
26. 09_kmeans_em_cluster.gif     —— K-Means 质心交替移动与 Voronoi 区域动态演化
27. 09_vae_latent_space.gif      —— 普通 AE 潜空间空洞 vs VAE KL 散度正则化平滑连续插值
28. 09_clip_contrastive.gif      —— CLIP 图文对比学习 N×N 相似度矩阵对角线拉亮优化
29. 10_gan_minimax_game.gif      —— GAN 极小极大博弈：生成器分布逼近真实分布、判别器趋平至 0.5
30. 10_flow_matching_vs_ddpm.gif —— DDPM 弯曲随机扩散采样 vs Flow Matching 笔直 ODE 流场传输
"""

import io
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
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


def save_gif(frames, name, duration_ms=120, preview_idx=None):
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
# 25. 09_pca_projection.gif
# =====================================================================
def make_pca_projection():
    rng = np.random.default_rng(42)
    cov = np.array([[2.4, 1.5], [1.5, 1.2]])
    X = rng.multivariate_normal([0, 0], cov, size=48)
    X -= X.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov(X.T))
    best_u = eigvecs[:, -1]
    best_ang = np.degrees(np.arctan2(best_u[1], best_u[0])) % 180

    angs = np.linspace(0, 180, 31)
    # 插入精确最优角并在末尾停顿
    angs = np.concatenate([angs, [best_ang, best_ang, best_ang]])
    all_vars = []
    for a in np.linspace(0, 180, 181):
        u = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        all_vars.append(np.var(X @ u))

    frames = []
    for idx, ang in enumerate(angs):
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        proj_s = X @ u
        proj_pts = np.outer(proj_s, u)
        var_val = float(np.var(proj_s))
        err_val = float(np.mean(np.sum((X - proj_pts) ** 2, axis=1)))
        is_best = abs(ang - best_ang) < 3.5

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]})
        fig.suptitle("主成分分析（PCA）几何魔法：最大投影方差 $\\Leftrightarrow$ 最小垂线重建误差", fontsize=12.6, fontweight="bold", y=0.96)

        style_ax(ax1)
        # 投影线
        line_t = np.linspace(-4.2, 4.2, 2)
        ax1.plot(line_t * u[0], line_t * u[1], color=GREEN if is_best else YELLOW, lw=2.6, zorder=4)
        # 垂线误差
        for p, pp in zip(X, proj_pts):
            ax1.plot([p[0], pp[0]], [p[1], pp[1]], color=RED, alpha=0.40, lw=0.9, zorder=2)
        ax1.scatter(X[:, 0], X[:, 1], color=CYAN, s=30, alpha=0.85, zorder=5, label="原始二维样本")
        ax1.scatter(proj_pts[:, 0], proj_pts[:, 1], color=GREEN if is_best else ORANGE, s=26, zorder=6, label="投影到 1D 轴")
        ax1.set_xlim(-4.3, 4.3); ax1.set_ylim(-3.5, 3.5)
        ax1.set_aspect("equal")
        ax1.set_title(f"当前旋转角 $\\theta = {ang:.1f}^\\circ$" + (" ★ 第一主成分 PC1!" if is_best else ""),
                      fontsize=10.6, color=GREEN if is_best else YELLOW, fontweight="bold")
        ax1.legend(loc="upper left", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.3)

        style_ax(ax2)
        a_grid = np.linspace(0, 180, 181)
        ax2.plot(a_grid, all_vars, color=CYAN, lw=2.4, label="投影方差 $\\mathrm{Var}(Xu) = u^T S u$")
        ax2.axvline(best_ang, color=GREEN, linestyle="--", lw=1.6, label=f"最大特征向量角 {best_ang:.1f}°")
        ax2.scatter([ang], [var_val], color=GREEN if is_best else ORANGE, s=90, edgecolor="white", zorder=8)
        ax2.set_xlim(0, 180); ax2.set_ylim(0, max(all_vars) * 1.25)
        ax2.set_xlabel("投影轴角度 $\\theta$ (度)")
        ax2.set_ylabel("投影方差")
        ax2.set_title(f"投影方差 = {var_val:.2f} | 重建误差 = {err_val:.2f}", fontsize=10.6, color=CYAN)
        ax2.legend(loc="upper right", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.3)
        ax2.text(10, 0.25, "方差 + 重建误差 = 总能量恒定！\n所以方差最大就是信息损失最小。",
                 fontsize=9.0, bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_DARK, edgecolor=GREEN))

        fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.13, wspace=0.22)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "09_pca_projection", duration_ms=110, preview_idx=len(frames) - 1)


# =====================================================================
# 26. 09_kmeans_em_cluster.gif
# =====================================================================
def make_kmeans_em_cluster():
    rng = np.random.default_rng(7)
    c1 = rng.normal([-2.0, 1.5], 0.65, (35, 2))
    c2 = rng.normal([2.0, 1.4], 0.65, (35, 2))
    c3 = rng.normal([0.1, -1.8], 0.68, (35, 2))
    X = np.vstack([c1, c2, c3])

    # 故意把初始质心放在较偏的位置展示完整迭代移动
    centers = np.array([[-0.6, 0.2], [0.4, 0.4], [0.2, 0.0]], dtype=float)
    cols = [CYAN, ORANGE, GREEN]
    gx, gy = np.meshgrid(np.linspace(-4.2, 4.2, 120), np.linspace(-3.8, 3.6, 110))
    gpts = np.c_[gx.ravel(), gy.ravel()]

    states = []
    for it in range(1, 9):
        dists = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        inertia = float(np.sum(np.min(dists, axis=1) ** 2))
        states.append((it, "E步：每个样本归属最近质心（划分势力范围）", centers.copy(), labels.copy(), inertia))
        new_centers = np.array([X[labels == k].mean(axis=0) for k in range(3)])
        states.append((it, "M步：把每个质心移动到所属簇的几何中心", new_centers.copy(), labels.copy(), inertia))
        centers = new_centers

    frames = []
    for it, desc, cent, lbls, inertia in states:
        fig, ax = plt.subplots(figsize=(8.8, 4.7))
        style_ax(ax, grid=False)
        fig.suptitle("K-Means 无监督聚类（交替优化）：E 步归类 $\\leftrightarrow$ M 步移动质心", fontsize=12.6, fontweight="bold", y=0.96)

        gd = np.linalg.norm(gpts[:, None, :] - cent[None, :, :], axis=2)
        glbl = np.argmin(gd, axis=1).reshape(gx.shape)
        ax.contourf(gx, gy, glbl, levels=[-0.5, 0.5, 1.5, 2.5], colors=cols, alpha=0.14)
        ax.contour(gx, gy, glbl, levels=[0.5, 1.5], colors=[TEXT_SUB], linewidths=1.2, linestyles="--")

        for k in range(3):
            pts_k = X[lbls == k]
            ax.scatter(pts_k[:, 0], pts_k[:, 1], color=cols[k], s=42, alpha=0.9, edgecolor=BG_DARK, lw=0.6)
            ax.scatter([cent[k, 0]], [cent[k, 1]], color=cols[k], marker="*", s=320, edgecolor="white", lw=1.6, zorder=9)

        ax.set_xlim(-4.2, 4.2); ax.set_ylim(-3.8, 3.6)
        ax.set_title(f"第 {it} 轮 — {desc}  |  簇内平方和 SSE = {inertia:.1f}", fontsize=10.5, color=YELLOW, fontweight="bold", pad=8)
        ax.set_xlabel("特征 $x_1$"); ax.set_ylabel("特征 $x_2$")
        fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.12)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "09_kmeans_em_cluster", duration_ms=340, preview_idx=len(frames) - 1)


# =====================================================================
# 27. 09_vae_latent_space.gif
# =====================================================================
def make_vae_latent_space():
    rng = np.random.default_rng(11)
    # 普通 AE：4 个数字簇被远远甩到角落，中间全是空洞
    ae_centers = [(-3.0, 2.6), (3.1, 2.4), (-2.8, -2.5), (2.9, -2.6)]
    vae_centers = [(-0.85, 0.75), (0.85, 0.75), (-0.85, -0.75), (0.85, -0.75)]
    ae_pts = [rng.normal(c, 0.38, (55, 2)) for c in ae_centers]
    vae_pts = [rng.normal(c, 0.62, (55, 2)) for c in vae_centers]
    cols = [CYAN, ORANGE, GREEN, PURPLE]
    names = ["数字 0", "数字 1", "数字 2", "数字 3"]

    ts = np.concatenate([np.zeros(4), 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, 20))), np.ones(6)])
    frames = []
    for t in ts:
        fig, ax = plt.subplots(figsize=(8.8, 4.7))
        style_ax(ax)
        fig.suptitle("为什么 VAE 要加 KL 散度项？把破碎孤岛般的潜空间拉回连续平滑画布！", fontsize=12.0, fontweight="bold", y=0.96)

        # 标准正态目标参考圆
        for r in [1.0, 2.0]:
            ax.add_patch(Circle((0, 0), r, fill=False, edgecolor=YELLOW, linestyle="--", lw=1.2, alpha=0.45 + 0.4 * t))

        for k in range(4):
            cur = (1 - t) * ae_pts[k] + t * vae_pts[k]
            ax.scatter(cur[:, 0], cur[:, 1], color=cols[k], s=28, alpha=0.82, label=names[k])

        # 随机采样点 (0, 0)
        ax.scatter([0], [0], color=RED if t < 0.5 else GREEN, marker="X", s=160, edgecolor="white", lw=1.5, zorder=9)
        ax.text(0.18, -0.15, "从 $z\\sim\\mathcal{N}(0,I)$ 采样" + ("\n落入空洞→生成乱码!" if t < 0.45 else "\n平滑过渡→生成逼真新样本!"),
                fontsize=9.2, color=RED if t < 0.45 else GREEN, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.32", facecolor=BG_DARK, edgecolor=RED if t < 0.45 else GREEN))

        stage = "普通 AE（无 KL 约束）：只顾重构，潜空间四分五裂" if t < 0.25 else (
            "加入 KL 散度正则项：把各簇向标准正态 $\\mathcal{N}(0,I)$ 柔和聚拢..." if t < 0.85
            else "VAE 完整潜空间：紧密铺满原点周围，任意插值都能平滑变形！"
        )
        ax.set_title(stage, fontsize=10.6, color=YELLOW if t < 0.85 else GREEN, fontweight="bold", pad=8)
        ax.set_xlim(-4.3, 4.3); ax.set_ylim(-3.6, 3.6)
        ax.set_xlabel("潜变量 $z_1$"); ax.set_ylabel("潜变量 $z_2$")
        ax.legend(loc="upper right", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.6)
        fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.12)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "09_vae_latent_space", duration_ms=115, preview_idx=24)


# =====================================================================
# 28. 09_clip_contrastive.gif
# =====================================================================
def make_clip_contrastive():
    imgs = ["图1:小猫", "图2:跑车", "图3:雪山", "图4:咖啡"]
    txts = ["文1:一只橘猫", "文2:红色跑车", "文3:日照金山", "文4:拿铁咖啡"]
    rng = np.random.default_rng(3)
    M0 = rng.uniform(0.15, 0.45, (4, 4))
    M1 = np.array([
        [0.94, 0.04, 0.03, 0.05],
        [0.05, 0.92, 0.04, 0.03],
        [0.03, 0.05, 0.95, 0.04],
        [0.04, 0.03, 0.04, 0.93],
    ])
    ts = np.linspace(0, 1, 18)
    frames = []
    for step, t in enumerate(ts):
        M = (1 - t) * M0 + t * M1
        loss = 1.38 * (1 - t) ** 1.4 + 0.06
        fig, ax = plt.subplots(figsize=(8.8, 4.7))
        fig.suptitle("CLIP 多模态对比学习（InfoNCE）：拉亮对角线匹配图文对，压暗所有错配对！", fontsize=11.8, fontweight="bold", y=0.96)
        im = ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=1.0)
        ax.set_xticks(range(4)); ax.set_xticklabels(txts, fontsize=10, fontweight="bold")
        ax.set_yticks(range(4)); ax.set_yticklabels(imgs, fontsize=10, fontweight="bold")
        ax.set_xlabel("文本编码器输出向量 $T_1 \\dots T_N$")
        ax.set_ylabel("图像编码器输出向量 $I_1 \\dots I_N$")
        for i in range(4):
            for j in range(4):
                v = M[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v >= 0.48 else "#0F172A", fontsize=11.5, fontweight="bold")
                if i == j:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=YELLOW, lw=2.8))
        ax.set_title(f"训练进度 {int(t*100):3d}%  |  对称 InfoNCE 对比损失 = {loss:.3f}  |  黄框=正样本对",
                     fontsize=10.6, color=GREEN if t > 0.75 else YELLOW, fontweight="bold", pad=10)
        cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cbar.set_label("余弦相似度 $\\cos(I_i, T_j)$", color=TEXT_MAIN)
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_SUB)
        fig.subplots_adjust(left=0.14, right=0.86, top=0.82, bottom=0.14)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    frames.extend([frames[-1]] * 4)
    save_gif(frames, "09_clip_contrastive", duration_ms=135, preview_idx=len(frames) - 1)


# =====================================================================
# 29. 10_gan_minimax_game.gif
# =====================================================================
def make_gan_minimax_game():
    x = np.linspace(-5, 5, 250)
    # 真实分布 p_data：以 x=1.5 为中心
    p_data = np.exp(-0.5 * ((x - 1.5) / 0.85) ** 2) / (0.85 * np.sqrt(2 * np.pi))

    ts = np.linspace(0, 1, 24)
    frames = []
    for t in ts:
        mu_g = -2.2 * (1 - t) + 1.5 * t
        sd_g = 1.35 * (1 - t) + 0.85 * t
        p_g = np.exp(-0.5 * ((x - mu_g) / sd_g) ** 2) / (sd_g * np.sqrt(2 * np.pi))
        # 最优判别器 D*(x) = p_data / (p_data + p_g)
        d_star = p_data / (p_data + p_g + 1e-8)

        fig, ax = plt.subplots(figsize=(9.0, 4.6))
        style_ax(ax)
        fig.suptitle("GAN 极小极大博弈动态：当假画分布 $p_g$ 追上真画 $p_{data}$，鉴定师 $D^*(x)$ 彻底猜不透！",
                     fontsize=11.6, fontweight="bold", y=0.96)
        ax.fill_between(x, 0, p_data, color=CYAN, alpha=0.25)
        ax.plot(x, p_data, color=CYAN, lw=2.6, label="真实数据分布 $p_{\\mathrm{data}}(x)$")
        ax.fill_between(x, 0, p_g, color=ORANGE, alpha=0.25)
        ax.plot(x, p_g, color=ORANGE, lw=2.6, label="生成器造假分布 $p_g(x)$")
        ax.plot(x, d_star, "--", color=GREEN, lw=2.5, label="最优判别器 $D^*(x) = p_{\\mathrm{data}}/(p_{\\mathrm{data}}+p_g)$")
        ax.axhline(0.5, color=YELLOW, lw=1.3, linestyle=":", alpha=0.8, label="纳什均衡线 $D^*(x) \\equiv 0.5$（抛硬币乱猜）")

        ax.set_xlim(-5, 5); ax.set_ylim(0, 1.12)
        ax.set_xlabel("样本空间 x"); ax.set_ylabel("概率密度 / 判别真假概率")
        status = "博弈初期：真假分明，判别器一眼识破" if t < 0.35 else (
            "对抗进化中：生成器不断向右挪动逼近真实分布..." if t < 0.88
            else "达到纳什均衡：$p_g = p_{\\mathrm{data}}$，鉴定师 $D^*(x) \\equiv 0.5$ 以假乱真！"
        )
        ax.set_title(status, fontsize=10.6, color=GREEN if t >= 0.88 else YELLOW, fontweight="bold", pad=8)
        ax.legend(loc="upper left", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.4)
        fig.subplots_adjust(left=0.08, right=0.97, top=0.83, bottom=0.13)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    frames.extend([frames[-1]] * 5)
    save_gif(frames, "10_gan_minimax_game", duration_ms=120, preview_idx=len(frames) - 1)


# =====================================================================
# 30. 10_flow_matching_vs_ddpm.gif
# =====================================================================
def make_flow_matching_vs_ddpm():
    rng = np.random.default_rng(2026)
    n_trajs = 14
    starts = rng.normal([-2.8, 0.0], [0.45, 1.2], (n_trajs, 2))
    angles = np.linspace(0, 2 * np.pi, n_trajs, endpoint=False)
    targets = np.column_stack([2.6 + 1.1 * np.cos(angles), 1.1 * np.sin(angles)])

    steps = 24
    ts = np.linspace(0, 1, steps)
    # DDPM 弯曲随机路径
    ddpm_paths = []
    flow_paths = []
    for i in range(n_trajs):
        s, e = starts[i], targets[i]
        # Flow Matching：严格直线插值 x_t = (1-t)x0 + t*x1
        fp = np.outer(1 - ts, s) + np.outer(ts, e)
        flow_paths.append(fp)
        # DDPM：加弯曲与随机微扰
        bend = np.sin(np.pi * ts) * (0.9 * np.sin(i * 1.7))
        jitter = rng.normal(0, 0.14, (steps, 2)) * np.sin(np.pi * ts)[:, None]
        dp = fp + np.column_stack([0.25 * bend, bend]) + jitter
        dp[0], dp[-1] = s, e
        ddpm_paths.append(dp)

    frames = []
    for k in range(1, steps):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.5))
        fig.suptitle(f"新一代生成模型革命（进度 t={ts[k]:.2f}）：DDPM 弯曲随机游走 vs Flow Matching 直线高速传输",
                     fontsize=11.6, fontweight="bold", y=0.96)

        for ax, paths, col, title in [
            (ax1, ddpm_paths, ORANGE, "传统扩散 DDPM：路径弯曲抖动（常需 50~1000 步）"),
            (ax2, flow_paths, GREEN, "Flow Matching（SD3/Flux）：笔直 ODE 流场（10~20 步出图！）"),
        ]:
            style_ax(ax)
            ax.scatter(starts[:, 0], starts[:, 1], color=PURPLE, s=36, alpha=0.8, label="起点：纯高斯噪声 $x_0$")
            ax.scatter(targets[:, 0], targets[:, 1], color=CYAN, s=36, alpha=0.8, label="终点：目标数据分布 $x_1$")
            for p in paths:
                ax.plot(p[: k + 1, 0], p[: k + 1, 1], color=col, lw=1.7, alpha=0.82)
                ax.scatter([p[k, 0]], [p[k, 1]], color="white", edgecolor=col, s=42, lw=1.5, zorder=8)
            ax.set_xlim(-4.2, 4.2); ax.set_ylim(-2.8, 2.8)
            ax.set_title(title, fontsize=10.2, color=col, fontweight="bold", pad=8)
            ax.legend(loc="lower left", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.0)

        fig.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.11, wspace=0.18)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "10_flow_matching_vs_ddpm", duration_ms=115, preview_idx=len(frames) - 1)


if __name__ == "__main__":
    make_pca_projection()
    make_kmeans_em_cluster()
    make_vae_latent_space()
    make_clip_contrastive()
    make_gan_minimax_game()
    make_flow_matching_vs_ddpm()
    print("=== PART 4A ALL 6 GIFS DONE ===")
