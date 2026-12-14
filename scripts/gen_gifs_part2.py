# -*- coding: utf-8 -*-
"""
生成第 3~7 章另外 8 张高清中文深度学习教学 GIF 动图：
9.  03_bn_distribution_shift.gif    —— BatchNorm 把漂移/饱和的输入拉回高梯度活性区
10. 04_convolution_sliding.gif      —— 3×3 卷积核在图像矩阵上滑动计算特征图
11. 04_resnet_gradient_highway.gif  —— 深层普通网络梯度消失 vs ResNet (+1) 残差高速公路
12. 05_rnn_lstm_memory.gif          —— RNN 记忆指数衰减 vs LSTM 门控细胞状态长期保留
13. 06_self_attention_matrix.gif    —— Self-Attention 句子词元注意力权重动态聚合
14. 06_positional_encoding_wave.gif —— Transformer 正弦/余弦多频位置编码波形图
15. 07_llm_autoregressive_temp.gif  —— LLM 自回归逐词生成 + Temperature 调节概率分布
16. 07_diffusion_noise_denoise.gif  —— 扩散模型前向逐步加噪成高斯白噪 & 反向去噪还原
"""

import io
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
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
# 9. 03_bn_distribution_shift.gif
# =====================================================================
def make_bn_distribution_shift():
    rng = np.random.default_rng(10)
    raw = rng.normal(loc=4.8, scale=2.1, size=600)
    normed = (raw - raw.mean()) / (raw.std() + 1e-8)
    ts = np.concatenate([
        np.zeros(4),
        0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, 20))),
        np.ones(6),
    ])
    x_curve = np.linspace(-6, 10, 300)
    sig = 1 / (1 + np.exp(-x_curve))
    sig_d = sig * (1 - sig)

    frames = []
    for t in ts:
        cur = (1 - t) * raw + t * normed
        mu, sd = cur.mean(), cur.std()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.4))
        fig.suptitle("BatchNorm 的核心威力：把偏移到饱和区的神经元输入拉回零均值单位方差", fontsize=12.4, fontweight="bold", y=0.96)

        style_ax(ax1)
        ax1.axvspan(-2, 2, color=GREEN, alpha=0.14, label="激活函数高梯度活性区 [-2, 2]")
        ax1.hist(cur, bins=26, density=True, color=CYAN if t > 0.5 else ORANGE, alpha=0.78, edgecolor=BG_DARK)
        ax1.axvline(mu, color=YELLOW, lw=2.2, linestyle="--", label=f"当前均值 μ = {mu:.2f}")
        ax1.set_xlim(-5.5, 10.5)
        ax1.set_ylim(0, 0.52)
        ax1.set_title(f"特征分布演变 (μ={mu:.2f}, σ={sd:.2f})", fontsize=11, color=CYAN if t > 0.5 else ORANGE)
        ax1.set_xlabel("激活前线性输出 z")
        ax1.set_ylabel("概率密度")
        ax1.legend(loc="upper right", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.5)

        style_ax(ax2)
        ax2.plot(x_curve, sig_d, color=PURPLE, lw=2.5, label="Sigmoid 导数 σ'(z)")
        # 展示样本落在导数曲线上的平均梯度大小
        sample_grad = (1 / (1 + np.exp(-cur))) * (1 - 1 / (1 + np.exp(-cur)))
        avg_g = np.mean(sample_grad)
        ax2.scatter(cur[::12], sample_grad[::12], color=GREEN if t > 0.5 else RED, s=22, alpha=0.8, label="批次样本对应梯度")
        ax2.set_xlim(-5.5, 10.5)
        ax2.set_ylim(-0.02, 0.30)
        ax2.set_title(f"反向传播平均梯度 = {avg_g:.4f}（越大越容易训练！）", fontsize=11, color=GREEN if avg_g > 0.14 else RED)
        ax2.set_xlabel("输入 z")
        ax2.set_ylabel("局部梯度 σ'(z)")
        ax2.legend(loc="upper right", facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.5)

        fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.13, wspace=0.22)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "03_bn_distribution_shift", duration_ms=110, preview_idx=22)


# =====================================================================
# 10. 04_convolution_sliding.gif
# =====================================================================
def make_convolution_sliding():
    # 6x6 输入矩阵（包含一条清晰的垂直亮边，使用 Sobel 垂直边缘检测核）
    img = np.array([
        [1, 1, 1, 8, 8, 8],
        [1, 1, 1, 8, 8, 8],
        [1, 1, 1, 8, 8, 8],
        [1, 2, 1, 8, 7, 8],
        [1, 1, 1, 8, 8, 8],
        [1, 1, 1, 8, 8, 8],
    ], dtype=float)
    kernel = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ], dtype=float)
    out = np.full((4, 4), np.nan)

    positions = [(r, c) for r in range(4) for c in range(4)]
    frames = []
    for step, (r, c) in enumerate(positions):
        patch = img[r : r + 3, c : c + 3]
        val = float(np.sum(patch * kernel))
        out[r, c] = val

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.6, 4.3), gridspec_kw={"width_ratios": [1.3, 0.9, 1.1]})
        fig.suptitle("二维卷积核滑动演示：3×3 垂直边缘检测核逐格乘加提取特征图", fontsize=12.6, fontweight="bold", y=0.96)

        # 左：输入图
        ax1.imshow(img, cmap="Blues", vmin=0, vmax=10)
        for i in range(6):
            for j in range(6):
                ax1.text(j, i, f"{int(img[i,j])}", ha="center", va="center", color="white" if img[i,j] > 4 else "#0F172A", fontsize=10, fontweight="bold")
        rect = Rectangle((c - 0.5, r - 0.5), 3, 3, fill=False, edgecolor=YELLOW, linewidth=3.2, zorder=8)
        ax1.add_patch(rect)
        ax1.set_title("输入图像 (6×6)", fontsize=11, color=CYAN)
        ax1.set_xticks([]); ax1.set_yticks([])

        # 中：卷积核
        ax2.imshow(kernel, cmap="coolwarm", vmin=-2.5, vmax=2.5)
        for i in range(3):
            for j in range(3):
                ax2.text(j, i, f"{int(kernel[i,j]):+d}" if kernel[i,j] != 0 else "0", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
        ax2.set_title("卷积核 Kernel (3×3)", fontsize=11, color=ORANGE)
        ax2.set_xticks([]); ax2.set_yticks([])
        ax2.set_xlabel(f"当前位置 ({r},{c})\n逐元素乘积之和 = {int(val)}", color=YELLOW, fontsize=9.5, fontweight="bold")

        # 右：输出特征图
        disp = np.where(np.isnan(out), 0, out)
        ax3.imshow(disp, cmap="inferno", vmin=-5, vmax=32)
        for i in range(4):
            for j in range(4):
                if not np.isnan(out[i, j]):
                    ax3.text(j, i, f"{int(out[i,j])}", ha="center", va="center", color="white" if out[i,j] < 18 else "#0F172A", fontsize=10.5, fontweight="bold")
        rect2 = Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=GREEN, linewidth=3.2, zorder=8)
        ax3.add_patch(rect2)
        ax3.set_title("输出特征图 (4×4)\n中间两列高亮=检测到竖边！", fontsize=10.5, color=GREEN)
        ax3.set_xticks([]); ax3.set_yticks([])

        fig.subplots_adjust(left=0.04, right=0.96, top=0.82, bottom=0.14, wspace=0.18)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "04_convolution_sliding", duration_ms=260, preview_idx=10)


# =====================================================================
# 11. 04_resnet_gradient_highway.gif
# =====================================================================
def make_resnet_gradient_highway():
    layers = np.arange(1, 21)  # 20层深度网络，反向从第20层传回第1层
    # 普通网络每层梯度衰减系数 0.72；ResNet 每层 (1 + 0.15) 或保留 "+1" 通道
    plain_grad = 0.72 ** (20 - layers)
    res_grad = 1.0 + 0.08 * np.sin(layers * 0.4)  # 稳定保持在 ~1.0 附近

    frames = []
    # 从第 20 层一步步往回传到第 1 层
    for back_step in range(1, 21):
        reached = 20 - back_step + 1  # 当前回传到达的最浅层编号
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 4.9), sharex=True)
        fig.suptitle(f"深度网络反向传播对比：梯度从第 20 层回传至第 {reached:02d} 层", fontsize=13, fontweight="bold", y=0.96)

        style_ax(ax1)
        vals1 = np.where(layers >= reached, plain_grad, 0.0)
        bars1 = ax1.bar(layers, vals1, color=RED, alpha=0.85, edgecolor=BG_DARK)
        ax1.set_ylim(0, 1.35)
        ax1.set_ylabel("梯度幅值")
        ax1.set_title("普通 20 层网络（链式连乘 0.72^k → 传到浅层几乎归零，梯度消失！）", fontsize=10.8, color=RED, fontweight="bold")
        ax1.text(1.5, 1.02, f"第 {reached:02d} 层收到梯度 ≈ {plain_grad[reached-1]:.4f}", fontsize=9.8,
                 bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_DARK, edgecolor=RED))

        style_ax(ax2)
        vals2 = np.where(layers >= reached, res_grad, 0.0)
        ax2.bar(layers, vals2, color=GREEN, alpha=0.88, edgecolor=BG_DARK)
        ax2.axhline(1.0, color=YELLOW, lw=1.4, linestyle="--", alpha=0.8)
        ax2.set_ylim(0, 1.35)
        ax2.set_ylabel("梯度幅值")
        ax2.set_xlabel("网络层编号（输入层 1 → 输出层 20）")
        ax2.set_xticks(layers)
        ax2.set_title("ResNet 残差网络 y = F(x) + x（求导多出恒等项 '+1' → 梯度直达第 1 层！）", fontsize=10.8, color=GREEN, fontweight="bold")
        ax2.text(1.5, 1.06, f"第 {reached:02d} 层收到梯度 ≈ {res_grad[reached-1]:.2f}（畅通无阻！）", fontsize=9.8,
                 bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_DARK, edgecolor=GREEN))

        fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.11, hspace=0.36)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "04_resnet_gradient_highway", duration_ms=160, preview_idx=17)


# =====================================================================
# 12. 05_rnn_lstm_memory.gif
# =====================================================================
def make_rnn_lstm_memory():
    tokens = ["我", "在", "法国", "生活", "了", "十年", "所以", "精通", "___"]
    T = len(tokens)
    # 词元“法国”(t=2) 的信息记忆保留度
    rnn_mem = [0.0, 0.0, 1.0, 0.62, 0.38, 0.23, 0.14, 0.08, 0.04]
    lstm_mem = [0.0, 0.0, 1.0, 0.96, 0.94, 0.91, 0.89, 0.88, 0.86]

    frames = []
    for cur in range(T):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 4.9), sharex=True)
        fig.suptitle("长距离依赖记忆对比：预测“精通 [法语]”时，还记得开头的“法国”吗？", fontsize=12.6, fontweight="bold", y=0.96)

        xs = np.arange(T)
        # RNN
        style_ax(ax1)
        ax1.bar(xs[: cur + 1], rnn_mem[: cur + 1], color=RED, alpha=0.82, width=0.55)
        ax1.plot(xs[: cur + 1], rnn_mem[: cur + 1], "-o", color=YELLOW, lw=2.0)
        ax1.set_ylim(0, 1.2)
        ax1.set_ylabel("“法国”记忆留存")
        ax1.set_title("普通 RNN：每步反复乘 W_hh + tanh 压缩 → 走到结尾几乎忘光了！", fontsize=10.8, color=RED, fontweight="bold")
        if cur >= 2:
            ax1.text(cur, rnn_mem[cur] + 0.08, f"{rnn_mem[cur]*100:.0f}%", ha="center", color=YELLOW, fontweight="bold", fontsize=9.5)

        # LSTM
        style_ax(ax2)
        ax2.bar(xs[: cur + 1], lstm_mem[: cur + 1], color=GREEN, alpha=0.82, width=0.55)
        ax2.plot(xs[: cur + 1], lstm_mem[: cur + 1], "-o", color=CYAN, lw=2.2)
        ax2.set_ylim(0, 1.2)
        ax2.set_ylabel("“法国”记忆留存")
        ax2.set_title("LSTM：遗忘门 f_t ≈ 1 让细胞状态 C_t 像传送带一样把“法国”直送句尾！", fontsize=10.8, color=GREEN, fontweight="bold")
        ax2.set_xticks(xs)
        ax2.set_xticklabels([f"t={i}\n{w}" for i, w in enumerate(tokens)], fontsize=9.8)
        if cur >= 2:
            ax2.text(cur, lstm_mem[cur] + 0.08, f"{lstm_mem[cur]*100:.0f}%", ha="center", color=CYAN, fontweight="bold", fontsize=9.5)

        fig.subplots_adjust(left=0.10, right=0.97, top=0.86, bottom=0.13, hspace=0.35)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    # 停顿一下
    frames.extend([frames[-1]] * 4)
    save_gif(frames, "05_rnn_lstm_memory", duration_ms=340, preview_idx=8)


# =====================================================================
# 13. 06_self_attention_matrix.gif
# =====================================================================
def make_self_attention_matrix():
    words = ["动物", "没有", "过", "马路", "因为", "它", "太累了"]
    n = len(words)
    # 构造符合语义直觉的注意力权重矩阵（每行和为1）
    attn = np.array([
        [0.45, 0.10, 0.10, 0.10, 0.05, 0.12, 0.08],  # 动物
        [0.15, 0.35, 0.28, 0.10, 0.05, 0.04, 0.03],  # 没有
        [0.18, 0.22, 0.25, 0.27, 0.03, 0.03, 0.02],  # 过
        [0.12, 0.08, 0.30, 0.40, 0.04, 0.04, 0.02],  # 马路
        [0.10, 0.14, 0.10, 0.08, 0.24, 0.14, 0.20],  # 因为
        [0.54, 0.04, 0.04, 0.06, 0.06, 0.12, 0.14],  # 它 -> 强烈关注“动物”和“太累了”！
        [0.32, 0.06, 0.04, 0.04, 0.10, 0.26, 0.18],  # 太累了 -> 关注“动物”和“它”
    ])

    frames = []
    # 依次高亮每个 Query 词（尤其在“它”停顿久一点）
    order = [0, 1, 2, 3, 4, 5, 5, 5, 6, 6]
    for q_idx in order:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
        fig.suptitle("Self-Attention 自注意力机制：每个词向全句发 Query，按相似度加权收集 Value", fontsize=12.2, fontweight="bold", y=0.96)

        # 左：完整热力图 + 当前 Query 行高亮框
        ax1.imshow(attn, cmap="YlGnBu", vmin=0, vmax=0.6)
        ax1.set_xticks(range(n)); ax1.set_xticklabels(words, fontsize=9.5)
        ax1.set_yticks(range(n)); ax1.set_yticklabels(words, fontsize=9.5)
        ax1.set_xlabel("被查询的 Key 词")
        ax1.set_ylabel("发起查询的 Query 词")
        ax1.set_title("注意力权重矩阵 $\\mathrm{Softmax}(QK^T / \\sqrt{d_k})$", fontsize=10.5, color=CYAN)
        for i in range(n):
            for j in range(n):
                val = attn[i, j]
                ax1.text(j, i, f"{val:.2f}", ha="center", va="center",
                         color="white" if val >= 0.25 else "#0F172A", fontsize=8.3, fontweight="bold" if i == q_idx else "normal")
        rect = Rectangle((-0.5, q_idx - 0.5), n, 1, fill=False, edgecolor=YELLOW, linewidth=3.0, zorder=8)
        ax1.add_patch(rect)

        # 右：当前 Query 词的注意力条形图
        style_ax(ax2)
        weights = attn[q_idx]
        colors = [ORANGE if w == weights.max() else CYAN for w in weights]
        bars = ax2.barh(range(n)[::-1], weights, color=colors, edgecolor=BG_DARK, height=0.6)
        ax2.set_yticks(range(n)[::-1]); ax2.set_yticklabels(words, fontsize=10)
        ax2.set_xlim(0, 0.65)
        ax2.set_xlabel("注意力分配权重（总和 = 1.00）")
        ax2.set_title(f"当前 Query = “{words[q_idx]}” 正在关注谁？", fontsize=11, color=YELLOW, fontweight="bold")
        for idx, w in enumerate(weights):
            ax2.text(w + 0.015, n - 1 - idx, f"{w*100:.0f}%", va="center", fontsize=9.2, color=TEXT_MAIN, fontweight="bold")
        if q_idx == 5:
            ax2.text(0.24, 2.2, "关键指代消歧！\n“它”把 54% 注意力\n投给了“动物”！", fontsize=9.5, color=YELLOW,
                     bbox=dict(boxstyle="round,pad=0.4", facecolor=BG_DARK, edgecolor=ORANGE, lw=1.6))

        fig.subplots_adjust(left=0.08, right=0.96, top=0.83, bottom=0.14, wspace=0.25)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "06_self_attention_matrix", duration_ms=480, preview_idx=6)


# =====================================================================
# 14. 06_positional_encoding_wave.gif
# =====================================================================
def make_positional_encoding_wave():
    pos = np.arange(0, 50)
    dims = [0, 4, 12, 24]
    d_model = 64
    colors = [CYAN, GREEN, ORANGE, PURPLE]

    frames = []
    for cur_p in range(0, 50, 2):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 4.9), gridspec_kw={"height_ratios": [1.3, 1.0]})
        fig.suptitle("Transformer 正弦/余弦位置编码：像不同转速的指针，为每个位置生成唯一坐标", fontsize=12.2, fontweight="bold", y=0.96)

        # 上：多频率正弦波
        style_ax(ax1)
        for d, col in zip(dims, colors):
            freq = 1.0 / (10000 ** (d / d_model))
            y = np.sin(pos * freq)
            ax1.plot(pos, y, color=col, lw=2.0, label=f"维度 i={d}（{'高频快转' if d==0 else ('中频' if d<15 else '低频慢转')}）")
            ax1.scatter([cur_p], [np.sin(cur_p * freq)], color=col, edgecolor="white", s=70, zorder=8)
        ax1.axvline(cur_p, color=YELLOW, lw=1.8, linestyle="--")
        ax1.set_xlim(0, 49)
        ax1.set_ylim(-1.25, 1.25)
        ax1.set_ylabel("PE(pos, 2i)")
        ax1.set_title(f"当前位置 pos = {cur_p:02d}：各维度正弦波采样值组成该位置的唯一“指纹向量”", fontsize=10.5, color=YELLOW)
        ax1.legend(loc="upper right", ncol=2, facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.3)

        # 下：完整 PE 热力图
        P = np.zeros((50, 32))
        for i in range(16):
            freq = 1.0 / (10000 ** (2 * i / d_model))
            P[:, 2 * i] = np.sin(pos * freq)
            P[:, 2 * i + 1] = np.cos(pos * freq)
        ax2.imshow(P.T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        ax2.axvline(cur_p, color=YELLOW, lw=2.5)
        ax2.set_xlabel("句子中的词元位置 pos (0 → 49)")
        ax2.set_ylabel("编码维度 d")
        ax2.set_title("位置编码全景热力图（纵切片 = 该位置的 32 维位置向量）", fontsize=10.2, color=CYAN)

        fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.11, hspace=0.42)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "06_positional_encoding_wave", duration_ms=140, preview_idx=12)


# =====================================================================
# 15. 07_llm_autoregressive_temp.gif
# =====================================================================
def make_llm_autoregressive_temp():
    # 两段演示：先展示温度 T 变化对 Softmax 分布的影响，再展示 GPT 逐词接龙生成
    cands = ["猫", "狗", "鸟", "风", "书", "梦"]
    logits = np.array([3.6, 2.7, 1.9, 1.1, 0.5, 0.2])

    def softmax_t(z, T):
        zs = (z - np.max(z)) / T
        e = np.exp(zs)
        return e / np.sum(e)

    temps = [0.25, 0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 2.8]
    seq_steps = [
        ("深度", "学习", [0.78, 0.12, 0.06, 0.04], ["学习", "网络", "思考", "进化"]),
        ("深度 学习", "的", [0.65, 0.18, 0.10, 0.07], ["的", "核心", "能够", "已经"]),
        ("深度 学习 的", "核心", [0.58, 0.22, 0.12, 0.08], ["核心", "本质", "魅力", "基础"]),
        ("深度 学习 的 核心", "是", [0.82, 0.09, 0.05, 0.04], ["是", "在于", "依赖", "由"]),
        ("深度 学习 的 核心 是", "反向传播", [0.52, 0.28, 0.13, 0.07], ["反向传播", "神经网络", "梯度下降", "数据"]),
    ]

    frames = []
    # Part A: Temperature 动态调节
    for T in temps:
        probs = softmax_t(logits, T)
        for _ in range(2):
            fig, ax = plt.subplots(figsize=(8.8, 4.6))
            style_ax(ax)
            fig.suptitle("大语言模型采样解码：温度参数 Temperature (T) 如何控制“严谨 vs 创意”", fontsize=12.4, fontweight="bold", y=0.96)
            col = CYAN if T < 0.8 else (GREEN if T <= 1.2 else ORANGE)
            bars = ax.bar(cands, probs, color=col, edgecolor="white", width=0.55, alpha=0.88)
            for b, p in zip(bars, probs):
                ax.text(b.get_x() + b.get_width() / 2, p + 0.02, f"{p*100:.1f}%", ha="center", fontsize=10, fontweight="bold")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("下一个词概率 P = Softmax(logits / T)")
            ax.set_xlabel("提示词：“屋顶上坐着一只 ___” 的候选 Token")
            desc = "低温（保守确定，几乎必选第一名）" if T < 0.7 else ("标准温度 T≈1.0（均衡自然）" if T <= 1.3 else "高温（分布拉平，充满随机创意）")
            ax.set_title(f"当前温度 T = {T:.2f} —— {desc}", fontsize=11.2, color=YELLOW, fontweight="bold", pad=8)
            fig.subplots_adjust(left=0.10, right=0.96, top=0.83, bottom=0.14)
            frames.append(fig_to_pil(fig))
            plt.close(fig)

    # Part B: 自回归接龙生成
    for prefix, chosen, ps, opts in seq_steps:
        for _ in range(3):
            fig, ax = plt.subplots(figsize=(8.8, 4.6))
            style_ax(ax)
            fig.suptitle("GPT 自回归生成本质（Next-Token Prediction）：把刚猜出的词拼回去继续猜下一个！", fontsize=12.0, fontweight="bold", y=0.96)
            colors = [GREEN if o == chosen else PURPLE for o in opts]
            bars = ax.bar(opts, ps, color=colors, edgecolor="white", width=0.48, alpha=0.88)
            for b, p in zip(bars, ps):
                ax.text(b.get_x() + b.get_width() / 2, p + 0.025, f"{p*100:.0f}%", ha="center", fontsize=10.5, fontweight="bold")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("模型预测概率")
            ax.set_xlabel("Top-4 候选下一个词（绿色为本步采样选中）")
            ax.set_title(f"当前输入上下文：[ {prefix} ]  →  采样输出：【{chosen}】", fontsize=11.5, color=GREEN, fontweight="bold", pad=8)
            fig.subplots_adjust(left=0.10, right=0.96, top=0.83, bottom=0.14)
            frames.append(fig_to_pil(fig))
            plt.close(fig)

    save_gif(frames, "07_llm_autoregressive_temp", duration_ms=170, preview_idx=8)


# =====================================================================
# 16. 07_diffusion_noise_denoise.gif
# =====================================================================
def make_diffusion_noise_denoise():
    rng = np.random.default_rng(2026)
    # 生成一个漂亮的二维“笑脸/双螺旋星云”点云，方便肉眼看到结构被噪声淹没再被精准还原！
    n_pts = 450
    t_a = np.linspace(0, 3.2 * np.pi, n_pts // 2)
    r_a = 0.25 + 0.18 * t_a
    x1 = np.column_stack([r_a * np.cos(t_a), r_a * np.sin(t_a)])
    x2 = np.column_stack([-r_a * np.cos(t_a), -r_a * np.sin(t_a)])
    x0 = np.vstack([x1, x2])
    x0 = x0 / np.std(x0)  # 归一化
    colors = np.array([CYAN] * (n_pts // 2) + [ORANGE] * (n_pts // 2))
    eps = rng.normal(0, 1, size=x0.shape)

    # DDPM 闭式加噪公式：x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps
    T_steps = 16
    betas = np.linspace(0.02, 0.28, T_steps)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)

    # 前向：t=0 -> T_steps-1；反向去噪：T_steps-1 -> 0
    seq = [("fwd", i) for i in range(T_steps)] + [("mid", T_steps - 1)] * 3 + [("rev", i) for i in range(T_steps - 1, -1, -1)]

    frames = []
    for phase, idx in seq:
        ab = alpha_bars[idx]
        if idx == 0 and phase == "rev":
            xt = x0
        elif idx == 0 and phase == "fwd":
            xt = x0
        else:
            # 反向阶段加微小随机抖动体现采样感
            jitter = rng.normal(0, 0.03 * (1 - ab), size=x0.shape) if phase == "rev" else 0.0
            xt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps + jitter

        fig, ax = plt.subplots(figsize=(8.6, 4.8))
        style_ax(ax)
        if phase == "fwd":
            title = f"前向扩散加噪过程（Forward）：t = {idx:02d}/{T_steps-1}  — 逐步注入高斯噪声，结构瓦解"
            col = RED
        elif phase == "mid":
            title = "纯标准高斯白噪声 N(0, I)：所有原始信息已彻底隐去，现在开始从纯噪声创造！"
            col = YELLOW
        else:
            title = f"反向去噪生成过程（Reverse）：t = {idx:02d} → 0  — 神经网络每步预测并减去噪声 $\\epsilon_\\theta$！"
            col = GREEN

        fig.suptitle("扩散生成模型（Diffusion / DDPM）核心直觉：先学会破坏，再逆转时间创造", fontsize=12.2, fontweight="bold", y=0.96)
        ax.scatter(xt[:, 0], xt[:, 1], c=colors, s=16, alpha=0.85, edgecolors="none")
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10.6, color=col, fontweight="bold", pad=8)
        ax.set_xlabel("数据维度 $x_1$")
        ax.set_ylabel("数据维度 $x_2$")
        ax.text(
            -3.05, -2.95,
            f"$x_t = \\sqrt{{\\bar{{\\alpha}}_t}}x_0 + \\sqrt{{1-\\bar{{\\alpha}}_t}}\\epsilon$   |   保留信号比例 $\\sqrt{{\\bar{{\\alpha}}_t}}$ = {np.sqrt(ab):.2f}",
            fontsize=9.3,
            bbox=dict(boxstyle="round,pad=0.38", facecolor=BG_DARK, edgecolor=col, alpha=0.92),
        )
        fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.12)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    save_gif(frames, "07_diffusion_noise_denoise", duration_ms=130, preview_idx=len(frames) - 4)


if __name__ == "__main__":
    make_bn_distribution_shift()
    make_convolution_sliding()
    make_resnet_gradient_highway()
    make_rnn_lstm_memory()
    make_self_attention_matrix()
    make_positional_encoding_wave()
    make_llm_autoregressive_temp()
    make_diffusion_noise_denoise()
    print("=== PART 2 ALL 8 GIFS DONE ===")
