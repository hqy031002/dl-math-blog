# -*- coding: utf-8 -*-
"""
生成第 0~3 章 8 张高清中文深度学习教学 GIF 动图：
1. 00_gradient_descent_2d.gif      —— 二维等高线梯度下降与最速下降方向
2. 00_matrix_transform.gif         —— 线性矩阵变换的几何直觉（旋转/拉伸/剪切）
3. 01_linear_regression_gd.gif     —— 线性回归直线动态拟合 + MSE 损失同步下降
4. 01_logistic_boundary.gif        —— 逻辑回归 Sigmoid 概率场与决策边界收敛
5. 01_overfit_regularization.gif   —— 欠拟合→恰当拟合→过拟合 + L2 正则化平滑
6. 02_xor_space_folding.gif        —— 隐藏层把线性不可分 XOR 空间“折叠”为线性可分
7. 02_backprop_flow.gif            —— 神经网络前向数据流与反向链式梯度回传
8. 03_optimizers_race.gif          —— 狭长峡谷地形：SGD / Momentum / RMSProp / Adam 竞速
"""

import io
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from PIL import Image

# ===== 全局高颜值暗色学术主题与中文字体配置 =====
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
    # 转成 RGB 以便高效调色板量化
    bg = Image.new("RGB", img.size, (15, 23, 42))
    bg.paste(img, mask=img.split()[3])
    buf.close()
    return bg


def save_gif(frames, name, duration_ms=110, preview_idx=None):
    gif_path = os.path.join(OUT_GIF, f"{name}.gif")
    png_path = os.path.join(OUT_PNG, f"{name}.png")
    if preview_idx is None:
        preview_idx = len(frames) * 2 // 3
    frames[preview_idx].save(png_path)
    # 末尾多停几帧方便学生看清最终状态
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
# 1. 00_gradient_descent_2d.gif
# =====================================================================
def make_gradient_descent_2d():
    def f(x, y):
        return 0.4 * x**2 + 1.5 * y**2 + 0.35 * x * y

    def grad(x, y):
        return np.array([0.8 * x + 0.35 * y, 3.0 * y + 0.35 * x])

    # 计算两套轨迹：合适学习率 vs 过大学习率
    def run_gd(lr, steps=26):
        pts = [np.array([-2.6, 1.5])]
        for _ in range(steps):
            p = pts[-1]
            g = grad(p[0], p[1])
            pts.append(p - lr * g)
        return np.array(pts)

    pts_good = run_gd(0.28, 28)
    pts_fast = run_gd(0.60, 28)

    xs = np.linspace(-3.2, 3.2, 140)
    ys = np.linspace(-2.2, 2.2, 120)
    X, Y = np.meshgrid(xs, ys)
    Z = f(X, Y)
    levels = np.geomspace(0.05, 8.5, 16)

    frames = []
    for k in range(1, len(pts_good)):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.4))
        fig.suptitle("微积分直觉：沿负梯度方向下山（学习率 η 的决定性作用）", fontsize=13.5, fontweight="bold", y=0.96)

        for ax, pts, title, col, lr_txt in [
            (ax1, pts_good, "合适学习率 η = 0.28（稳步直奔谷底）", GREEN, "η = 0.28"),
            (ax2, pts_fast, "过大学习率 η = 0.60（来回剧烈震荡）", RED, "η = 0.60"),
        ]:
            style_ax(ax, grid=False)
            ax.contourf(X, Y, Z, levels=levels, cmap="viridis", alpha=0.42)
            ax.contour(X, Y, Z, levels=levels, colors=CYAN, linewidths=0.7, alpha=0.55)
            ax.scatter([0], [0], color=YELLOW, marker="*", s=160, zorder=8, label="最低点 (0, 0)")

            sub = pts[: k + 1]
            ax.plot(sub[:, 0], sub[:, 1], "-o", color=col, linewidth=2.2, markersize=4.5, zorder=6)
            cur = sub[-1]
            g = grad(cur[0], cur[1])
            # 画负梯度方向箭头（缩放便于可视化）
            gnorm = np.linalg.norm(g) + 1e-8
            step_vec = -g / gnorm * min(0.75, 0.28 * gnorm)
            ax.annotate(
                "",
                xy=(cur[0] + step_vec[0], cur[1] + step_vec[1]),
                xytext=(cur[0], cur[1]),
                arrowprops=dict(arrowstyle="->", color=YELLOW, lw=2.2),
                zorder=9,
            )
            ax.scatter([cur[0]], [cur[1]], color="white", edgecolor=col, s=75, linewidth=2, zorder=10)
            loss = f(cur[0], cur[1])
            ax.set_title(title, fontsize=11, pad=8, color=col, fontweight="bold")
            ax.set_xlabel("参数 $w_1$")
            ax.set_ylabel("参数 $w_2$")
            ax.set_xlim(-3.2, 3.2)
            ax.set_ylim(-2.2, 2.2)
            ax.text(
                -3.0, -1.98,
                f"第 {k:02d} 步 | Loss = {loss:.4f} | 黄色箭头 = $-\\nabla L$",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_DARK, edgecolor=GRID_COLOR, alpha=0.9),
            )

        fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.13, wspace=0.22)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "00_gradient_descent_2d", duration_ms=130, preview_idx=12)


# =====================================================================
# 2. 00_matrix_transform.gif
# =====================================================================
def make_matrix_transform():
    # 从单位阵平滑插值到目标矩阵 A = [[1.4, -0.7], [0.5, 1.1]]
    I = np.eye(2)
    A = np.array([[1.4, -0.7], [0.5, 1.1]])
    n_frames = 30
    ts = np.concatenate([
        np.zeros(4),
        0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, 20))),
        np.ones(6),
    ])

    grid_vals = np.arange(-3, 4)
    line_t = np.linspace(-3, 3, 60)
    unit_sq = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], dtype=float)

    frames = []
    for idx, t in enumerate(ts):
        M = (1 - t) * I + t * A
        det_val = np.linalg.det(M)

        fig, ax = plt.subplots(figsize=(8.4, 4.8))
        style_ax(ax, grid=False)
        fig.suptitle("线性代数几何本质：矩阵乘法 = 对整个空间网格做线性拉伸与旋转", fontsize=12.8, fontweight="bold", y=0.96)

        # 原始淡色网格
        for g in grid_vals:
            ax.plot([-3, 3], [g, g], color=GRID_COLOR, lw=0.7, alpha=0.45)
            ax.plot([g, g], [-3, 3], color=GRID_COLOR, lw=0.7, alpha=0.45)

        # 变换后网格
        for g in grid_vals:
            pts_h = M @ np.vstack([line_t, np.full_like(line_t, g)])
            pts_v = M @ np.vstack([np.full_like(line_t, g), line_t])
            ax.plot(pts_h[0], pts_h[1], color=CYAN, lw=1.2 if g != 0 else 2.0, alpha=0.75)
            ax.plot(pts_v[0], pts_v[1], color=CYAN, lw=1.2 if g != 0 else 2.0, alpha=0.75)

        # 单位正方形变换（展示行列式面积缩放）
        sq_t = M @ unit_sq
        ax.fill(sq_t[0], sq_t[1], color=YELLOW, alpha=0.22, zorder=4)
        ax.plot(sq_t[0], sq_t[1], color=YELLOW, lw=1.8, linestyle="--", zorder=5)

        # 基向量 i_hat, j_hat
        e1 = M @ np.array([1.0, 0.0])
        e2 = M @ np.array([0.0, 1.0])
        v_orig = np.array([1.2, 0.8])
        v_new = M @ v_orig

        ax.annotate("", xy=(e1[0], e1[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=GREEN, lw=3.0), zorder=8)
        ax.annotate("", xy=(e2[0], e2[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=RED, lw=3.0), zorder=8)
        ax.annotate("", xy=(v_new[0], v_new[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.8), zorder=9)

        ax.text(e1[0] + 0.1, e1[1] - 0.25, f"$\\hat{{i}}$ → ({e1[0]:.2f}, {e1[1]:.2f})", color=GREEN, fontsize=9.5, fontweight="bold")
        ax.text(e2[0] - 0.95, e2[1] + 0.12, f"$\\hat{{j}}$ → ({e2[0]:.2f}, {e2[1]:.2f})", color=RED, fontsize=9.5, fontweight="bold")
        ax.text(v_new[0] + 0.12, v_new[1] + 0.1, "v' = M·v", color=ORANGE, fontsize=10, fontweight="bold")

        info = (
            f"当前变换矩阵 M(t={t:.2f}):\n"
            f"  [ {M[0,0]:5.2f}   {M[0,1]:5.2f} ]\n"
            f"  [ {M[1,0]:5.2f}   {M[1,1]:5.2f} ]\n"
            f"行列式 det(M) = {det_val:.2f}\n"
            f"(黄色单位方块面积缩放倍数)"
        )
        ax.text(
            -4.75, 1.55, info, fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor=BG_DARK, edgecolor=CYAN, alpha=0.92),
            zorder=10,
        )

        ax.set_xlim(-5.0, 5.0)
        ax.set_ylim(-3.1, 3.1)
        ax.set_aspect("equal")
        ax.set_xlabel("X 轴")
        ax.set_ylabel("Y 轴")
        fig.subplots_adjust(left=0.08, right=0.97, top=0.89, bottom=0.11)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "00_matrix_transform", duration_ms=100, preview_idx=22)


# =====================================================================
# 3. 01_linear_regression_gd.gif
# =====================================================================
def make_linear_regression_gd():
    rng = np.random.default_rng(42)
    x = np.linspace(0.5, 5.5, 24)
    y = 2.1 * x + 1.3 + rng.normal(0, 0.85, size=len(x))

    w, b = -0.5, 6.5
    lr = 0.045
    hist = []
    for step in range(36):
        y_pred = w * x + b
        loss = np.mean((y_pred - y) ** 2)
        hist.append((step, w, b, loss))
        dw = 2 * np.mean((y_pred - y) * x)
        db = 2 * np.mean(y_pred - y)
        w -= lr * dw
        b -= lr * db

    x_line = np.linspace(0, 6.0, 100)
    losses_all = [h[3] for h in hist]

    frames = []
    for idx, (step, wc, bc, loss) in enumerate(hist):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.4))
        fig.suptitle("线性回归梯度下降：直线动态拟合数据，同时均方误差 MSE 持续下降", fontsize=13, fontweight="bold", y=0.96)

        style_ax(ax1)
        y_hat = wc * x + bc
        # 画残差竖线
        for xi, yi, yhi in zip(x, y, y_hat):
            ax1.plot([xi, xi], [yi, yhi], color=RED, alpha=0.45, lw=1.0)
        ax1.scatter(x, y, color=CYAN, s=36, zorder=5, label="真实样本 $(x_i, y_i)$")
        ax1.plot(x_line, wc * x_line + bc, color=ORANGE, lw=2.8, zorder=6, label=f"拟合直线 y = {wc:.2f}x + {bc:.2f}")
        ax1.set_xlim(0.2, 5.8)
        ax1.set_ylim(-1.0, 15.0)
        ax1.set_title(f"数据空间拟合（第 {step:02d} 轮迭代）", fontsize=11, color=CYAN)
        ax1.set_xlabel("输入特征 x（例如：学习时长）")
        ax1.set_ylabel("目标值 y（例如：考试分数）")
        ax1.legend(loc="upper left", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=9)

        style_ax(ax2)
        steps_so_far = [h[0] for h in hist[: idx + 1]]
        losses_so_far = losses_all[: idx + 1]
        ax2.plot(steps_so_far, losses_so_far, color=GREEN, lw=2.6)
        ax2.scatter([step], [loss], color=YELLOW, s=65, zorder=6)
        ax2.fill_between(steps_so_far, 0, losses_so_far, color=GREEN, alpha=0.14)
        ax2.set_xlim(0, 36)
        ax2.set_ylim(0, max(losses_all) * 1.1)
        ax2.set_title("均方误差损失曲线 MSE = $(1/N)\\sum(\\hat{y} - y)^2$", fontsize=11, color=GREEN)
        ax2.set_xlabel("梯度下降迭代步数")
        ax2.set_ylabel("MSE Loss")
        ax2.text(
            13, max(losses_all) * 0.72,
            f"当前参数:\n  w = {wc:.3f}\n  b = {bc:.3f}\n  MSE = {loss:.3f}",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.45", facecolor=BG_DARK, edgecolor=GREEN, alpha=0.9),
        )

        fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.13, wspace=0.22)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "01_linear_regression_gd", duration_ms=110, preview_idx=18)


# =====================================================================
# 4. 01_logistic_boundary.gif
# =====================================================================
def make_logistic_boundary():
    rng = np.random.default_rng(7)
    n = 32
    x0 = rng.normal(loc=[-1.3, -1.0], scale=[0.85, 0.85], size=(n, 2))
    x1 = rng.normal(loc=[1.3, 1.1], scale=[0.85, 0.85], size=(n, 2))
    X = np.vstack([x0, x1])
    y = np.array([0] * n + [1] * n, dtype=float)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))

    w = np.array([-1.2, 1.4])
    b = 0.8
    lr = 0.32
    hist = []
    for step in range(32):
        p = sigmoid(X @ w + b)
        bce = -np.mean(y * np.log(p + 1e-8) + (1 - y) * np.log(1 - p + 1e-8))
        acc = np.mean((p >= 0.5) == y) * 100
        hist.append((step, w.copy(), b, bce, acc))
        err = p - y
        w -= lr * (X.T @ err) / len(X)
        b -= lr * np.mean(err)

    gx, gy = np.meshgrid(np.linspace(-3.8, 3.8, 110), np.linspace(-3.5, 3.5, 110))
    grid_pts = np.c_[gx.ravel(), gy.ravel()]

    frames = []
    for step, wc, bc, bce, acc in hist:
        fig, ax = plt.subplots(figsize=(8.4, 4.8))
        style_ax(ax, grid=False)
        fig.suptitle("逻辑回归训练过程：Sigmoid 概率场演化与线性分类决策边界收敛", fontsize=12.8, fontweight="bold", y=0.96)

        probs = sigmoid(grid_pts @ wc + bc).reshape(gx.shape)
        cf = ax.contourf(gx, gy, probs, levels=np.linspace(0, 1, 21), cmap="RdBu_r", alpha=0.55)
        ax.contour(gx, gy, probs, levels=[0.5], colors=[YELLOW], linewidths=2.8, linestyles="-")
        ax.scatter(x0[:, 0], x0[:, 1], color=CYAN, edgecolor="white", s=55, label="负类 y = 0", zorder=6)
        ax.scatter(x1[:, 0], x1[:, 1], color=RED, edgecolor="white", s=55, label="正类 y = 1", zorder=6)

        ax.set_xlim(-3.8, 3.8)
        ax.set_ylim(-3.5, 3.5)
        ax.set_xlabel("特征 $x_1$")
        ax.set_ylabel("特征 $x_2$")
        ax.legend(loc="upper left", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=9.5)
        ax.text(
            1.15, -3.25,
            f"第 {step:02d} 步 | 交叉熵 BCE = {bce:.3f}\n分类准确率 = {acc:.1f}% | 黄线: P(y=1)=0.5",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.45", facecolor=BG_DARK, edgecolor=YELLOW, alpha=0.92),
        )
        cbar = fig.colorbar(cf, ax=ax, fraction=0.04, pad=0.02)
        cbar.set_label("预测概率 σ(w·x + b)", color=TEXT_MAIN)
        cbar.ax.yaxis.set_tick_params(color=TEXT_SUB)
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_SUB)

        fig.subplots_adjust(left=0.09, right=0.88, top=0.89, bottom=0.12)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "01_logistic_boundary", duration_ms=115, preview_idx=20)


# =====================================================================
# 5. 01_overfit_regularization.gif
# =====================================================================
def make_overfit_regularization():
    rng = np.random.default_rng(12)
    x_tr = np.linspace(0, 1, 11)
    y_tr = np.sin(2 * np.pi * x_tr) + rng.normal(0, 0.22, size=len(x_tr))
    x_plot = np.linspace(0, 1, 200)
    y_true = np.sin(2 * np.pi * x_plot)

    def poly_features(xv, deg):
        return np.vstack([xv**k for k in range(deg + 1)]).T

    # 阶段1：阶数从 1 升到 9（无正则化）；阶段2：9阶多项式加入 L2 正则化 λ 逐渐增大
    stages = []
    for deg in [1, 2, 3, 5, 7, 9]:
        for _ in range(4):
            stages.append(("deg", deg, 0.0))
    for lam in [1e-6, 1e-5, 1e-4, 5e-4, 2e-3, 8e-3, 2e-2]:
        for _ in range(3):
            stages.append(("l2", 9, lam))

    frames = []
    for mode, deg, lam in stages:
        Phi = poly_features(x_tr, deg)
        I = np.eye(deg + 1)
        I[0, 0] = 0.0
        w = np.linalg.solve(Phi.T @ Phi + lam * I + 1e-10 * np.eye(deg + 1), Phi.T @ y_tr)
        y_hat_plot = poly_features(x_plot, deg) @ w
        train_mse = np.mean((Phi @ w - y_tr) ** 2)
        test_mse = np.mean((y_hat_plot - y_true) ** 2)

        fig, ax = plt.subplots(figsize=(8.6, 4.7))
        style_ax(ax)

        if mode == "deg":
            if deg <= 2:
                status, col = f"欠拟合（模型太简单，阶数 M={deg}）", YELLOW
            elif deg == 3:
                status, col = f"恰当拟合（泛化最佳，阶数 M={deg}）", GREEN
            else:
                status, col = f"严重过拟合（死记噪声剧烈抖动，阶数 M={deg}）", RED
            title_main = "模型复杂度与过拟合：多项式阶数 M 升高导致曲线剧烈扭曲"
        else:
            status, col = f"9 阶多项式 + L2 正则化 (λ = {lam:.5f})：权重受惩罚，曲线重新平滑！", CYAN
            title_main = "L2 正则化（权重衰减）如何驯服高阶过拟合模型"

        fig.suptitle(title_main, fontsize=12.6, fontweight="bold", y=0.96)
        ax.plot(x_plot, y_true, "--", color=GREEN, lw=2.0, alpha=0.85, label="真实规律 y = sin(2πx)")
        ax.scatter(x_tr, y_tr, color=CYAN, edgecolor="white", s=62, zorder=6, label="含噪声训练样本 (N=11)")
        ax.plot(x_plot, np.clip(y_hat_plot, -2.5, 2.5), color=col, lw=2.8, zorder=5, label=f"拟合曲线 (M={deg}, λ={lam:g})")

        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-1.85, 1.85)
        ax.set_title(status, fontsize=11, color=col, fontweight="bold", pad=8)
        ax.set_xlabel("输入 x")
        ax.set_ylabel("输出 y")
        ax.legend(loc="upper right", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=9)

        norm_w = np.linalg.norm(w[1:])
        ax.text(
            0.02, -1.68,
            f"训练 MSE = {train_mse:.4f}  |  真实泛化 MSE = {test_mse:.4f}  |  权重范数 $||w||_2$ = {norm_w:.1f}",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=BG_DARK, edgecolor=col, alpha=0.92),
        )
        fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.13)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "01_overfit_regularization", duration_ms=170, preview_idx=20)


# =====================================================================
# 6. 02_xor_space_folding.gif
# =====================================================================
def make_xor_space_folding():
    # XOR 四个点：(0,0)->0, (1,1)->0, (0,1)->1, (1,0)->1
    # 隐藏层权重将 (x1, x2) 映射到 (h1, h2) = tanh(W x + b)
    # 使得 (0,0) 和 (1,1) 靠向一侧，(0,1) 和 (1,0) 靠向另一侧
    X_pts = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    y_pts = np.array([0, 0, 1, 1])

    # 精心挑选一组手工可验证的隐藏层权重（ReLU/Tanh 均可折叠空间）
    W = np.array([[3.2, 3.2], [-3.2, -3.2]])
    b = np.array([-1.6, 4.8])

    # 生成背景网格
    gx = np.linspace(-0.2, 1.2, 11)
    gy = np.linspace(-0.2, 1.2, 11)
    line_s = np.linspace(-0.2, 1.2, 50)

    def hidden_map(pts):
        z = pts @ W.T + b
        return 1.0 / (1.0 + np.exp(-z))  # Sigmoid 输出落在 (0,1)^2

    # 动画平滑插值：从原始坐标 (x1, x2) 变形到隐藏层坐标 (h1, h2)
    ts = np.concatenate([
        np.zeros(5),
        0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, 24))),
        np.ones(8),
    ])

    frames = []
    for t in ts:
        fig, ax = plt.subplots(figsize=(8.6, 4.8))
        style_ax(ax)
        fig.suptitle("多层神经网络的魔法：隐藏层把线性不可分的 XOR 平面“折叠”成线性可分！", fontsize=12.4, fontweight="bold", y=0.96)

        # 绘制变形网格
        for v in gx:
            p_h = np.column_stack([line_s, np.full_like(line_s, v)])
            p_v = np.column_stack([np.full_like(line_s, v), line_s])
            m_h = (1 - t) * p_h + t * hidden_map(p_h)
            m_v = (1 - t) * p_v + t * hidden_map(p_v)
            ax.plot(m_h[:, 0], m_h[:, 1], color=CYAN, alpha=0.35, lw=1.0)
            ax.plot(m_v[:, 0], m_v[:, 1], color=PURPLE, alpha=0.35, lw=1.0)

        # 绘制四个 XOR 样本点
        mapped = (1 - t) * X_pts + t * hidden_map(X_pts)
        for i, (pt, lbl) in enumerate(zip(mapped, y_pts)):
            col = CYAN if lbl == 0 else ORANGE
            marker = "o" if lbl == 0 else "^"
            ax.scatter([pt[0]], [pt[1]], color=col, edgecolor="white", s=210, marker=marker, linewidth=2.0, zorder=8)
            if t > 0.78 and i == 3:
                continue  # 重合后合并显示，避免文字叠字
            if t > 0.78 and i == 2:
                orig_lbl = "(0,1)&(1,0)→1"
                dy = 0.06
            else:
                orig_lbl = f"({int(X_pts[i,0])},{int(X_pts[i,1])})→{lbl}"
                dy = 0.05 if i != 3 else -0.09
            ax.text(pt[0] + 0.035, pt[1] + dy, orig_lbl, fontsize=9.5, color=col, fontweight="bold", zorder=9)

        # 在折叠完成后画出一条清晰的绿色线性分割直线！
        if t > 0.72:
            alpha_line = min(1.0, (t - 0.72) / 0.28)
            xs_sep = np.linspace(-0.1, 1.25, 100)
            # 在隐藏空间中，(0,0)->(0.17, 0.99), (1,1)->(0.99, 0.17), (0,1)&(1,0)->(0.83, 0.83)
            # 所以 h1 + h2 = 1.40 可以完美用一条直线切开！
            ys_sep = 1.40 - xs_sep
            ax.plot(xs_sep, ys_sep, "--", color=GREEN, lw=3.0, alpha=alpha_line, zorder=7, label="输出层线性决策边界 $h_1 + h_2 = 1.4$")
            ax.legend(loc="lower left", facecolor=BG_DARK, edgecolor=GREEN, fontsize=9.5)

        stage_txt = (
            "阶段 1：原始输入空间 $(x_1, x_2)$ — 任何一条直线都无法分开橙▲和蓝●！"
            if t < 0.15
            else (
                "阶段 2：隐藏层 $\\sigma(Wx + b)$ 正在非线性扭曲/折叠空间网格..."
                if t < 0.85
                else "阶段 3：隐藏特征空间 $(h_1, h_2)$ — (0,1)与(1,0)重合到右上角，一刀切开！"
            )
        )
        ax.set_title(stage_txt, fontsize=10.8, color=YELLOW if t < 0.85 else GREEN, fontweight="bold", pad=8)
        ax.set_xlim(-0.25, 1.32)
        ax.set_ylim(-0.25, 1.28)
        ax.set_xlabel("坐标轴 1：从 $x_1$ 过渡到 $h_1$")
        ax.set_ylabel("坐标轴 2：从 $x_2$ 过渡到 $h_2$")
        fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.13)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "02_xor_space_folding", duration_ms=110, preview_idx=30)


# =====================================================================
# 7. 02_backprop_flow.gif
# =====================================================================
def make_backprop_flow():
    # 计算图：x=2, w1=0.5, w2=0.8, y_true=1.0
    # 前向：z1 = w1*x = 1.0 -> a1 = σ(z1)=0.731 -> y_hat = w2*a1=0.585 -> L = 0.5*(y_hat-1)^2 = 0.086
    # 反向：dL/dy_hat=-0.415 -> dL/dw2=-0.303, dL/da1=-0.332 -> dL/dz1=-0.065 -> dL/dw1=-0.130
    nodes = {
        "x": (0.8, 2.5, "输入 x\n2.00"),
        "mul1": (2.5, 2.5, "$z_1 = w_1 x$\n1.00"),
        "sig": (4.4, 2.5, "$a_1 = \\sigma(z_1)$\n0.731"),
        "mul2": (6.3, 2.5, "$\\hat{y} = w_2 a_1$\n0.585"),
        "loss": (8.2, 2.5, "$L = \\frac{1}{2}(\\hat{y}-y)^2$\n0.086"),
        "w1": (2.5, 0.9, "权重 $w_1$\n0.50"),
        "w2": (6.3, 0.9, "权重 $w_2$\n0.80"),
    }
    edges_fwd = [
        ("x", "mul1", "x=2.0"),
        ("w1", "mul1", "$w_1=0.5$"),
        ("mul1", "sig", "$z_1=1.0$"),
        ("sig", "mul2", "$a_1=0.731$"),
        ("w2", "mul2", "$w_2=0.8$"),
        ("mul2", "loss", "$\\hat{y}=0.585$"),
    ]
    bwd_steps = [
        ("loss", "mul2", "$\\partial L/\\partial \\hat{y}=-0.415$"),
        ("mul2", "w2", "$\\partial L/\\partial w_2=-0.303$"),
        ("mul2", "sig", "$\\partial L/\\partial a_1=-0.332$"),
        ("sig", "mul1", "$\\partial L/\\partial z_1=-0.065$"),
        ("mul1", "w1", "$\\partial L/\\partial w_1=-0.130$"),
    ]

    # 帧序列：6帧前向 + 2帧停顿 + 5帧反向 + 4帧总览
    timeline = []
    for i in range(1, len(edges_fwd) + 1):
        timeline.append(("fwd", i))
        timeline.append(("fwd", i))
    for i in range(1, len(bwd_steps) + 1):
        timeline.append(("bwd", i))
        timeline.append(("bwd", i))
        timeline.append(("bwd", i))
    for _ in range(4):
        timeline.append(("done", len(bwd_steps)))

    frames = []
    for phase, step in timeline:
        fig, ax = plt.subplots(figsize=(9.2, 4.7))
        ax.set_facecolor(BG_DARK)
        ax.axis("off")
        ax.set_xlim(0, 9.2)
        ax.set_ylim(0.1, 4.1)

        if phase == "fwd":
            banner = "阶段 1：前向传播（Forward Pass）— 从左到右算出预测值与损失，同时缓存中间值"
            bcol = CYAN
        elif phase == "bwd":
            banner = "阶段 2：反向传播（Backward Pass）— 链式法则从右向左逐节点把“锅（梯度）”传给每个权重"
            bcol = RED
        else:
            banner = "完成一次迭代：用 w_new = w - η·(∂L/∂w) 更新全部参数！"
            bcol = GREEN

        ax.text(4.6, 3.82, banner, ha="center", va="center", fontsize=11.5, fontweight="bold", color=bcol)

        # 画基础边
        for idx, (u, v, lbl) in enumerate(edges_fwd):
            x1, y1, _ = nodes[u]
            x2, y2, _ = nodes[v]
            active_fwd = (phase == "fwd" and idx < step) or (phase in ("bwd", "done"))
            col = CYAN if active_fwd else GRID_COLOR
            lw = 2.6 if active_fwd else 1.3
            ax.annotate(
                "", xy=(x2 - (0.58 if x2 > x1 else 0), y2 - (0.42 if y2 > y1 else 0)),
                xytext=(x1 + (0.58 if x2 > x1 else 0), y1 + (0.42 if y2 > y1 else 0)),
                arrowprops=dict(arrowstyle="->", color=col, lw=lw),
                zorder=2,
            )
            if active_fwd:
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + (0.28 if y1 == y2 else 0.0)
                dx = 0.45 if y1 != y2 else 0
                ax.text(mx + dx, my, lbl, ha="center", va="center", fontsize=8.5, color=CYAN)

        # 画反向红色梯度箭头
        if phase in ("bwd", "done"):
            for idx in range(step):
                u, v, glbl = bwd_steps[idx]
                x1, y1, _ = nodes[u]
                x2, y2, _ = nodes[v]
                is_cur = (phase == "bwd" and idx == step - 1)
                col = YELLOW if is_cur else RED
                if y1 == y2:
                    ax.annotate(
                        "", xy=(x2 + 0.58, y2 - 0.18), xytext=(x1 - 0.58, y1 - 0.18),
                        arrowprops=dict(arrowstyle="->", color=col, lw=2.8, linestyle="--"),
                        zorder=5,
                    )
                    ax.text((x1 + x2) / 2, y1 - 0.56, glbl, ha="center", va="center", fontsize=8.4, color=col, fontweight="bold")
                else:
                    ax.annotate(
                        "", xy=(x2 - 0.18, y2 + 0.42), xytext=(x1 - 0.18, y1 - 0.42),
                        arrowprops=dict(arrowstyle="->", color=col, lw=2.8, linestyle="--"),
                        zorder=5,
                    )
                    ax.text(x2 - 0.98, (y1 + y2) / 2, glbl, ha="center", va="center", fontsize=8.6, color=col, fontweight="bold")

        # 画节点
        for k, (nx, ny, text) in nodes.items():
            ec = ORANGE if k in ("w1", "w2") else (GREEN if k == "loss" else CYAN)
            box = FancyBboxPatch(
                (nx - 0.56, ny - 0.36), 1.12, 0.72,
                boxstyle="round,pad=0.06,rounding_size=0.14",
                facecolor=PANEL_DARK, edgecolor=ec, linewidth=2.2, zorder=4,
            )
            ax.add_patch(box)
            ax.text(nx, ny, text, ha="center", va="center", fontsize=8.8, fontweight="bold", color=TEXT_MAIN, zorder=6)

        # 底部链式法则公式提示条
        formula = "链式法则核心：$\\partial L/\\partial w_1 = (\\partial L/\\partial \\hat{y})\\cdot(\\partial \\hat{y}/\\partial a_1)\\cdot(\\partial a_1/\\partial z_1)\\cdot(\\partial z_1/\\partial w_1) = (-0.415)\\times 0.8\\times 0.197\\times 2.0 = -0.130$"
        ax.text(
            4.6, 0.25, formula, ha="center", va="center", fontsize=9.2, color=YELLOW,
            bbox=dict(boxstyle="round,pad=0.38", facecolor=PANEL_DARK, edgecolor=GRID_COLOR),
        )

        fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.02)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "02_backprop_flow", duration_ms=170, preview_idx=len(frames) - 3)


# =====================================================================
# 8. 03_optimizers_race.gif
# =====================================================================
def make_optimizers_race():
    # 狭长峡谷损失面 L(x, y) = 0.08*x^2 + 2.2*y^2（曲率比 27.5:1）
    def f(x, y):
        return 0.08 * x**2 + 2.2 * y**2

    def grad(p):
        return np.array([0.16 * p[0], 4.4 * p[1]])

    start = np.array([-4.4, 1.35])
    steps = 38

    # 1. SGD
    p = start.copy()
    traj_sgd = [p.copy()]
    for _ in range(steps):
        p = p - 0.40 * grad(p)
        traj_sgd.append(p.copy())

    # 2. Momentum
    p = start.copy()
    v = np.zeros(2)
    traj_mom = [p.copy()]
    for _ in range(steps):
        v = 0.82 * v + grad(p)
        p = p - 0.18 * v
        traj_mom.append(p.copy())

    # 3. RMSProp
    p = start.copy()
    s = np.zeros(2)
    traj_rms = [p.copy()]
    for _ in range(steps):
        g = grad(p)
        s = 0.9 * s + 0.1 * g**2
        p = p - 0.28 * g / (np.sqrt(s) + 1e-8)
        traj_rms.append(p.copy())

    # 4. Adam
    p = start.copy()
    m = np.zeros(2)
    v = np.zeros(2)
    traj_adam = [p.copy()]
    for t in range(1, steps + 1):
        g = grad(p)
        m = 0.85 * m + 0.15 * g
        v = 0.95 * v + 0.05 * g**2
        m_hat = m / (1 - 0.85**t)
        v_hat = v / (1 - 0.95**t)
        p = p - 0.34 * m_hat / (np.sqrt(v_hat) + 1e-8)
        traj_adam.append(p.copy())

    trajs = [
        ("SGD（在峡谷两侧剧烈锯齿震荡）", np.array(traj_sgd), RED),
        ("Momentum（动量抵消上下震荡、加速前行）", np.array(traj_mom), ORANGE),
        ("RMSProp（自适应缩放各维度步长）", np.array(traj_rms), PURPLE),
        ("Adam（动量 + 自适应步长，快稳兼备）", np.array(traj_adam), GREEN),
    ]

    xs = np.linspace(-5.0, 2.5, 160)
    ys = np.linspace(-2.0, 2.0, 120)
    X, Y = np.meshgrid(xs, ys)
    Z = f(X, Y)
    levels = np.geomspace(0.02, 8.0, 18)

    frames = []
    for k in range(1, steps + 1):
        fig, ax = plt.subplots(figsize=(9.0, 4.8))
        style_ax(ax, grid=False)
        fig.suptitle(f"优化器峡谷大竞速（第 {k:02d}/{steps} 步）：$L(w_1, w_2) = 0.08w_1^2 + 2.2w_2^2$", fontsize=13, fontweight="bold", y=0.96)

        ax.contourf(X, Y, Z, levels=levels, cmap="magma", alpha=0.35)
        ax.contour(X, Y, Z, levels=levels, colors=CYAN, linewidths=0.7, alpha=0.45)
        ax.scatter([0], [0], color=YELLOW, marker="*", s=220, zorder=10, label="全局最优解 (0, 0)")

        for name, tr, col in trajs:
            sub = tr[: k + 1]
            ax.plot(sub[:, 0], sub[:, 1], "-", color=col, lw=2.3, alpha=0.92, label=name, zorder=6)
            ax.scatter([sub[-1, 0]], [sub[-1, 1]], color=col, edgecolor="white", s=70, zorder=8)

        ax.set_xlim(-5.0, 2.3)
        ax.set_ylim(-1.95, 1.95)
        ax.set_xlabel("平缓方向 $w_1$（梯度小）")
        ax.set_ylabel("陡峭方向 $w_2$（梯度大）")
        ax.legend(loc="lower right", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=9)
        fig.subplots_adjust(left=0.08, right=0.97, top=0.89, bottom=0.12)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "03_optimizers_race", duration_ms=110, preview_idx=22)


if __name__ == "__main__":
    make_gradient_descent_2d()
    make_matrix_transform()
    make_linear_regression_gd()
    make_logistic_boundary()
    make_overfit_regularization()
    make_xor_space_folding()
    make_backprop_flow()
    make_optimizers_race()
    print("=== PART 1 ALL 8 GIFS DONE ===")
