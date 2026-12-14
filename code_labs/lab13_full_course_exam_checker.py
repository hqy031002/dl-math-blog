# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 13：全课程 13 章 15 条黄金定理一键自检器
文件名：code_labs/lab13_full_course_exam_checker.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本脚本在 2 秒内使用纯 NumPy 自动逐条数值检验从第 00 章到第 12 章的
15 条深度学习核心数学黄金定理，并输出一份精美的 [PASS 15/15] 毕业成绩单！
"""

import sys
import time
import unicodedata
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def disp_width(text: str) -> int:
    """计算字符串在等宽终端中的精确视觉宽度（中文/全角占 2 列，ASCII 占 1 列）。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def pad_right(text: str, width: int) -> str:
    return text + " " * max(0, width - disp_width(text))


def pad_center(text: str, width: int) -> str:
    gap = max(0, width - disp_width(text))
    left = gap // 2
    return " " * left + text + " " * (gap - left)


# ====================================================================
# 15 条全课程黄金定理独立数值检验函数（返回 (passed, metric_str)）
# ====================================================================
def check_01_directional_derivative() -> tuple[bool, str]:
    """Ch00 微积分：方向导数最大值严格在单位梯度方向取得，且等于 ||∇f||。"""
    rng = np.random.default_rng(1)
    # 二次型 f(x) = x^T A x + b^T x
    A = np.array([[2.0, 0.5, -0.3], [0.5, 1.5, 0.4], [-0.3, 0.4, 3.0]])
    b = np.array([1.2, -0.8, 0.6])
    x = np.array([0.7, -1.1, 0.9])
    grad = (A + A.T) @ x + b
    grad_norm = float(np.linalg.norm(grad))
    u_opt = grad / grad_norm

    # 在 10,000 个随机单位方向上检查方向导数 D_u f = ∇f · u
    dirs = rng.normal(size=(10_000, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    d_rand = dirs @ grad
    d_opt = float(grad @ u_opt)

    err = abs(d_opt - grad_norm)
    ok = (err < 1e-12) and bool(np.all(d_rand <= d_opt + 1e-12))
    return ok, f"max D_u={d_opt:.4f}, err={err:.1e}"


def check_02_cross_entropy_kl_identity() -> tuple[bool, str]:
    """Ch00 信息论：H(p, q) == H(p) + D_KL(p || q) 且吉布斯不等式 D_KL >= 0。"""
    p = np.array([0.50, 0.25, 0.15, 0.10])
    q = np.array([0.35, 0.30, 0.20, 0.15])
    h_p = float(-np.sum(p * np.log(p)))
    h_pq = float(-np.sum(p * np.log(q)))
    kl = float(np.sum(p * np.log(p / q)))
    err = abs(h_pq - (h_p + kl))
    ok = (err < 1e-12) and (kl >= 0.0)
    return ok, f"KL={kl:.4f}>=0, err={err:.1e}"


def check_03_sigmoid_derivative_and_bce() -> tuple[bool, str]:
    """Ch01 分类模型：σ'(z) = σ(z)(1-σ(z)) 与交叉熵梯度消元 dL/dz = ŷ - y。"""
    z = np.array([-2.3, -0.4, 0.8, 1.9])
    y = np.array([0.0, 1.0, 0.0, 1.0])
    sig = lambda t: 1.0 / (1.0 + np.exp(-t))
    h = 1e-6

    # 检验 Sigmoid 导数
    dsig_ana = sig(z) * (1.0 - sig(z))
    dsig_num = (sig(z + h) - sig(z - h)) / (2.0 * h)
    err_sig = float(np.max(np.abs(dsig_ana - dsig_num)))

    # 检验二元交叉熵对 logit 的神奇消元梯度 dL/dz = sig(z) - y
    bce = lambda t: -(y * np.log(sig(t)) + (1.0 - y) * np.log(1.0 - sig(t)))
    dbce_ana = sig(z) - y
    dbce_num = (bce(z + h) - bce(z - h)) / (2.0 * h)
    err_bce = float(np.max(np.abs(dbce_ana - dbce_num)))

    err = max(err_sig, err_bce)
    return err < 1e-8, f"max_err={err:.1e}"


def check_04_xor_space_folding() -> tuple[bool, str]:
    """Ch02 多层感知机：2 隐元 ReLU 空间折叠使 XOR 完美线性可分（100% 准确）。"""
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    # 经典解析构造（Goodfellow《深度学习》第 6 章同款）：
    # h1 = ReLU(x1 + x2), h2 = ReLU(x1 + x2 - 1) -> 将 (0,1)/(1,0) 叠到 (1,0)，将 (1,1) 折到 (2,1)
    W1 = np.array([[1.0, 1.0], [1.0, 1.0]])
    b1 = np.array([0.0, -1.0])
    H = np.maximum(0.0, X @ W1 + b1)
    # 在折叠后的隐空间中线性分类：w2 = [1, -2], b2 = -0.5 -> 输出 [-0.5, +0.5, +0.5, -0.5]
    logits = H @ np.array([1.0, -2.0]) - 0.5
    preds = (logits > 0.0).astype(int)
    acc = float(np.mean(preds == y))
    return acc == 1.0, f"XOR 折叠后 Acc={acc * 100:.0f}%"


def check_05_kaiming_relu_variance() -> tuple[bool, str]:
    """Ch03 深度优化：Kaiming 初始化 Var(W)=2/n_in 使 10 层 ReLU 方差稳定保持 ≈ 1。"""
    rng = np.random.default_rng(2026)
    dim = 256
    x = rng.normal(0.0, 1.0, size=(800, dim))
    for _ in range(10):
        W = rng.normal(0.0, np.sqrt(2.0 / dim), size=(dim, dim))
        x = np.maximum(0.0, x @ W)
    # 10 层 ReLU 后前向二阶矩 E[x^2] 仍稳定维持在 1.0 附近（无爆炸、无归零）
    second_moment = float(np.mean(x**2))
    ok = 0.65 < second_moment < 1.45
    return ok, f"10层后 E[x²]={second_moment:.3f}≈1"


def check_06_resnet_identity_gradient() -> tuple[bool, str]:
    """Ch04 残差网络：+1 恒等捷径让 50 层梯度稳定 ~1.0，无跳连则彻底消失。"""
    depth = 50
    w_small = 0.5  # 单层主干导数 0.5
    # 无跳连：50 层链式连乘 0.5^50
    grad_plain = w_small**depth
    # ResNet 残差块 y = x + F(x)，设小残差分支导数 dF/dx = -0.005，则每层导数 = 1 + (-0.005)
    grad_resnet = (1.0 - 0.005) ** depth
    ok = (grad_plain < 1e-12) and (grad_resnet > 0.70)
    return ok, f"Plain={grad_plain:.1e} vs Res={grad_resnet:.3f}"


def check_07_rnn_vs_lstm_gradient() -> tuple[bool, str]:
    """Ch05 序列模型：RNN 隐态连乘指数衰减 vs LSTM 细胞状态加法门控贯通梯度。"""
    T = 40
    w_h = 0.7
    # 普通 RNN：连乘 T 步导数 (w_h)^T
    grad_rnn = w_h**T
    # LSTM 细胞状态 C_t = f_t * C_{t-1} + i_t * g_t，当遗忘门 f_t = 0.99 时 ∂C_T/∂C_0 = ∏ f_t
    grad_lstm = 0.99**T
    ok = (grad_rnn < 1e-6) and (grad_lstm > 0.65)
    return ok, f"RNN={grad_rnn:.1e} vs LSTM={grad_lstm:.3f}"


def check_08_scaled_dot_product_variance() -> tuple[bool, str]:
    """Ch06 注意力机制：q,k ~ N(0,I_d) 时 Var(q·k / sqrt(d)) == 1。"""
    rng = np.random.default_rng(6)
    d = 128
    N = 20_000
    q = rng.normal(0.0, 1.0, size=(N, d))
    k = rng.normal(0.0, 1.0, size=(N, d))
    raw_dots = np.sum(q * k, axis=1)
    scaled_dots = raw_dots / np.sqrt(d)
    var_raw = float(np.var(raw_dots))
    var_scaled = float(np.var(scaled_dots))
    ok = (abs(var_raw - d) / d < 0.05) and (abs(var_scaled - 1.0) < 0.03)
    return ok, f"Var缩放前={var_raw:.1f} -> 后={var_scaled:.3f}"


def check_09_rope_relative_invariance() -> tuple[bool, str]:
    """Ch06b 现代架构：RoPE 旋转位置编码内积严格仅依赖相对距离 (n - m)。"""
    rng = np.random.default_rng(66)
    d = 16
    q = rng.normal(size=d)
    k = rng.normal(size=d)
    freqs = 1.0 / (10000.0 ** (np.arange(0, d, 2) / d))

    def apply_rope(v: np.ndarray, pos: int) -> np.ndarray:
        angles = pos * freqs
        cos_a, sin_a = np.cos(angles), np.sin(angles)
        v0, v1 = v[0::2], v[1::2]
        out = np.empty_like(v)
        out[0::2] = v0 * cos_a - v1 * sin_a
        out[1::2] = v0 * sin_a + v1 * cos_a
        return out

    m, n, shift = 5, 19, 137
    dot_orig = float(apply_rope(q, m) @ apply_rope(k, n))
    dot_shifted = float(apply_rope(q, m + shift) @ apply_rope(k, n + shift))
    dot_rel = float(q @ apply_rope(k, n - m))
    err = max(abs(dot_orig - dot_shifted), abs(dot_orig - dot_rel))
    return err < 1e-12, f"平移不变误差={err:.1e}"


def check_10_logsumexp_stability() -> tuple[bool, str]:
    """Ch07 数值稳定：LogSumExp 平移恒等式 ln Σ e^{z_i} = M + ln Σ e^{z_i - M} 防溢出。"""
    base = np.array([1.2, -0.5, 2.7, 0.3])
    shift = 1000.0  # 直接 exp(1000) 在 float64 中必定上溢为 inf
    z_huge = base + shift

    lse_base = float(np.log(np.sum(np.exp(base))))
    M = float(np.max(z_huge))
    lse_stable = M + float(np.log(np.sum(np.exp(z_huge - M))))
    err = abs(lse_stable - (lse_base + shift))
    ok = np.isfinite(lse_stable) and (err < 1e-12)
    return ok, f"z≈1000 无溢出, err={err:.1e}"


def check_11_pca_pythagorean() -> tuple[bool, str]:
    """Ch09 无监督降维：PCA 投影方差 + 重建均方误差 == 原始总方差。"""
    rng = np.random.default_rng(9)
    X = rng.normal(size=(300, 6))
    X -= X.mean(axis=0, keepdims=True)
    Sigma = (X.T @ X) / len(X)
    vals, vecs = np.linalg.eigh(Sigma)
    U_k = vecs[:, np.argsort(vals)[::-1][:3]]
    Z = X @ U_k
    X_hat = Z @ U_k.T
    v_tot = float(np.mean(np.sum(X**2, axis=1)))
    v_proj = float(np.mean(np.sum(Z**2, axis=1)))
    v_mse = float(np.mean(np.sum((X - X_hat) ** 2, axis=1)))
    err = abs((v_proj + v_mse) - v_tot)
    return err < 1e-12, f"勾股误差={err:.1e}"


def check_12_gan_jsd_theorem() -> tuple[bool, str]:
    """Ch10 生成对抗：GAN 最优判别器 D*=p/(p+q) 给出 V(G,D*) = 2·JSD(p||q) - ln 4。"""
    xs = np.linspace(-6.0, 6.0, 1001)
    p = np.exp(-0.5 * (xs + 0.9) ** 2)
    q = np.exp(-0.5 * ((xs - 1.1) / 1.3) ** 2)
    p /= np.sum(p)
    q /= np.sum(q)
    d_star = p / (p + q)
    v_star = float(np.sum(p * np.log(d_star)) + np.sum(q * np.log(1.0 - d_star)))
    m = 0.5 * (p + q)
    jsd = 0.5 * float(np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m)))
    err = abs(v_star - (2.0 * jsd - np.log(4.0)))
    return err < 1e-12, f"V-理论值误差={err:.1e}"


def check_13_bellman_contraction() -> tuple[bool, str]:
    """Ch11 强化学习：贝尔曼最优算子 T* 为 γ-压缩映射，保证唯一不动点 V*。"""
    rng = np.random.default_rng(11)
    S, A, gamma = 6, 3, 0.85
    # 构造随机合法转移概率 P[s, a, s'] 与奖励 R[s, a]
    P = rng.dirichlet(np.ones(S), size=(S, A))
    R = rng.uniform(-1.0, 5.0, size=(S, A))

    def bellman_opt(V: np.ndarray) -> np.ndarray:
        return np.max(R + gamma * (P @ V), axis=1)

    V1 = rng.uniform(-10.0, 10.0, size=S)
    V2 = rng.uniform(-10.0, 10.0, size=S)
    d0 = float(np.max(np.abs(V1 - V2)))
    d1 = float(np.max(np.abs(bellman_opt(V1) - bellman_opt(V2))))

    # 迭代 60 次检验两者收敛到同一唯一不动点
    for _ in range(60):
        V1 = bellman_opt(V1)
        V2 = bellman_opt(V2)
    d_final = float(np.max(np.abs(V1 - V2)))
    ok = (d1 <= gamma * d0 + 1e-12) and (d_final < 1e-3)
    return ok, f"单步压缩比={d1 / d0:.3f}<=γ={gamma}"


def check_14_gcn_spectral_bound() -> tuple[bool, str]:
    """Ch12 图神经网络：对称归一化 GCN 矩阵 Â 最大特征值恒为 1，平稳方向 ∝ √D̃·1。"""
    A = np.array([
        [0, 1, 1, 0, 0],
        [1, 0, 1, 1, 0],
        [1, 1, 0, 0, 1],
        [0, 1, 0, 0, 1],
        [0, 0, 1, 1, 0],
    ], dtype=float)
    At = A + np.eye(5)
    d_vec = np.sum(At, axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(d_vec))
    A_hat = D_inv_sqrt @ At @ D_inv_sqrt

    vals, vecs = np.linalg.eigh(A_hat)
    lam_max = float(vals[-1])
    v_top = vecs[:, -1]
    v_theory = np.sqrt(d_vec) / np.linalg.norm(np.sqrt(d_vec))
    # 特征向量允许差一个正负号
    vec_err = min(float(np.linalg.norm(v_top - v_theory)), float(np.linalg.norm(v_top + v_theory)))
    ok = (abs(lam_max - 1.0) < 1e-12) and (vec_err < 1e-12)
    return ok, f"λ_max={lam_max:.6f}, err={vec_err:.1e}"


def check_15_flashattention_online_softmax() -> tuple[bool, str]:
    """Ch12 系统优化：FlashAttention 分块 Online Softmax 与全局注意力无损等价。"""
    rng = np.random.default_rng(12)
    N, d, B = 64, 16, 16
    Q = rng.normal(size=(N, d))
    K = rng.normal(size=(N, d))
    V = rng.normal(size=(N, d))
    scale = 1.0 / np.sqrt(d)

    # 全局标准解
    S = (Q @ K.T) * scale
    S -= np.max(S, axis=1, keepdims=True)
    O_std = (np.exp(S) / np.sum(np.exp(S), axis=1, keepdims=True)) @ V

    # 4 块 Online Softmax
    O_flash = np.zeros_like(O_std)
    for i in range(N // B):
        Qi = Q[i * B : (i + 1) * B]
        m = np.full((B, 1), -np.inf)
        l = np.zeros((B, 1))
        o = np.zeros((B, d))
        for j in range(N // B):
            Kj = K[j * B : (j + 1) * B]
            Vj = V[j * B : (j + 1) * B]
            Sij = (Qi @ Kj.T) * scale
            m_new = np.maximum(m, np.max(Sij, axis=1, keepdims=True))
            alpha = np.exp(m - m_new)
            p_tilde = np.exp(Sij - m_new)
            l = alpha * l + np.sum(p_tilde, axis=1, keepdims=True)
            o = alpha * o + p_tilde @ Vj
            m = m_new
        O_flash[i * B : (i + 1) * B] = o / l

    err = float(np.max(np.abs(O_flash - O_std)))
    return err < 1e-12, f"最大误差={err:.1e}"


# ====================================================================
# 主程序：运行全课程 15 条黄金定理并打印毕业成绩单
# ====================================================================
def main() -> None:
    t0 = time.perf_counter()

    exam_items = [
        ("Ch00", "方向导数最大值位于梯度方向", check_01_directional_derivative),
        ("Ch00", "信息论恒等式 H(p,q)=H(p)+D_KL", check_02_cross_entropy_kl_identity),
        ("Ch01", "Sigmoid 导数与交叉熵梯度消元", check_03_sigmoid_derivative_and_bce),
        ("Ch02", "XOR 非线性空间折叠线性可分", check_04_xor_space_folding),
        ("Ch03", "Kaiming 初始化 ReLU 方差保持", check_05_kaiming_relu_variance),
        ("Ch04", "ResNet +1 捷径梯度高速公路", check_06_resnet_identity_gradient),
        ("Ch05", "RNN 梯度消失 vs LSTM 加法贯通", check_07_rnn_vs_lstm_gradient),
        ("Ch06", "缩放点积注意力方差稳定 = 1", check_08_scaled_dot_product_variance),
        ("Ch06b", "RoPE 旋转编码相对位置不变性", check_09_rope_relative_invariance),
        ("Ch07", "LogSumExp 平移不变与防溢出", check_10_logsumexp_stability),
        ("Ch09", "PCA 投影方差+重建MSE 勾股恒等", check_11_pca_pythagorean),
        ("Ch10", "GAN 最优判别器 2·JSD - ln 4", check_12_gan_jsd_theorem),
        ("Ch11", "贝尔曼最优算子 γ-压缩映射", check_13_bellman_contraction),
        ("Ch12", "GCN 对称归一化最大特征值 = 1", check_14_gcn_spectral_bound),
        ("Ch12", "FlashAttention 分块无损等价", check_15_flashattention_online_softmax),
    ]

    box_w = 82
    header = "《深度学习从直觉到数学推导》V3.0 全课程 13 章 · 15 条黄金定理毕业成绩单"
    print("\n" + "╔" + "═" * box_w + "╗")
    print("║" + pad_center(header, box_w) + "║")
    print("╠" + "═" * box_w + "╣")

    passed_count = 0
    for idx, (chap, title, fn) in enumerate(exam_items, start=1):
        ok, detail = fn()
        if ok:
            passed_count += 1
        badge = "[PASS]" if ok else "[FAIL]"
        row = f" {idx:02d}. [{chap:<5s}] {pad_right(title, 30)} | {pad_right(detail, 28)} {badge} "
        print("║" + pad_right(row, box_w) + "║")
        assert ok, f"第 {idx} 条黄金定理验证失败：{title} ({detail})"

    elapsed = time.perf_counter() - t0
    print("╠" + "═" * box_w + "╣")
    summary = f"总计结果：[PASS {passed_count}/{len(exam_items)}]  |  纯 NumPy 实测总耗时：{elapsed:.3f} 秒  |  准予毕业！"
    print("║" + pad_center(summary, box_w) + "║")
    print("╚" + "═" * box_w + "╝\n")

    assert passed_count == 15, f"未全部通过：{passed_count}/15"
    assert elapsed < 5.0, f"运行耗时超出 5 秒上限：{elapsed:.3f}s"


if __name__ == "__main__":
    main()
