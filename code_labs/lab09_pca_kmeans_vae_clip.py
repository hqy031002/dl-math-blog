# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 09：PCA、K-Means、VAE 与 CLIP 对比学习
文件名：code_labs/lab09_pca_kmeans_vae_clip.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本实验包含 4 个核心验证模块：
  1. Part 1：PCA 纯 NumPy 协方差特征分解 + 勾股恒等式验证
     （投影方差 + 重建均方误差 == 原始总方差，误差 < 1e-12）
  2. Part 2：K-Means 纯 NumPy 聚类，验证每轮簇内平方和 SSE 严格单调不增
  3. Part 3：VAE 高斯 KL 散度闭式公式 vs 50,000 次蒙特卡洛积分对比
     + 重参数化技巧（Reparameterization Trick）梯度无偏性与低方差验证
  4. Part 4：CLIP 对称 InfoNCE 对比学习 Loss 纯 NumPy 实现
     （4×4 图文相似度矩阵演示对角线拉高时 Loss 暴跌）
"""

import sys
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def print_banner(title: str) -> None:
    print("\n" + "=" * 74)
    print(f"  {title}")
    print("=" * 74)


# ====================================================================
# Part 1：PCA 协方差特征分解 + 勾股恒等式精确验证
# ====================================================================
def part1_pca_pythagorean_identity() -> None:
    print_banner("Part 1：PCA 协方差特征分解 —— 勾股恒等式验证（误差 < 1e-12）")

    rng = np.random.default_rng(42)
    N, D = 500, 5

    # 构造强相关的 5 维数据：由 2 个主导潜在因子 + 3 个微小噪声方向线性混合
    latent = rng.normal(0.0, 1.0, size=(N, 2))
    mixing = np.array([
        [2.5, -1.2, 1.8,  0.9, -2.1],
        [0.8,  2.2, 0.5, -1.7,  1.1],
    ])
    X_raw = latent @ mixing + rng.normal(0.0, 0.35, size=(N, D)) + np.array([3.0, -2.0, 1.5, 0.5, -1.0])

    # 步骤 1：零均值中心化
    mean = X_raw.mean(axis=0, keepdims=True)
    X = X_raw - mean

    # 步骤 2：计算样本协方差矩阵 Sigma = (1/N) X^T X（与均方误差分母 N 保持严格一致）
    Sigma = (X.T @ X) / N

    # 步骤 3：对称矩阵特征分解，并按特征值从大到小排序
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    U = eigvecs[:, order]  # 每一列是一个单位主成分方向 u_j

    # 原始数据总方差 = (1/N) sum ||x_i||^2 = tr(Sigma) = sum(lambda_j)
    total_var = float(np.mean(np.sum(X**2, axis=1)))
    trace_sigma = float(np.trace(Sigma))
    assert abs(total_var - trace_sigma) < 1e-12

    print(f"  样本规模：N = {N}, 维度 D = {D}")
    print(f"  特征值（各主成分方差）：{np.round(eigvals, 6)}")
    print(f"  原始总方差 tr(Σ)       = {total_var:.10f}\n")
    print(f"  {'保留维度 k':^10s} | {'投影方差':^14s} | {'重建 MSE':^14s} | {'累计解释率':^10s} | {'勾股误差':^12s}")
    print("  " + "-" * 70)

    for k in range(1, D + 1):
        U_k = U[:, :k]                  # (D, k)
        Z_k = X @ U_k                   # (N, k) 降维投影坐标
        X_hat = Z_k @ U_k.T             # (N, D) 投影重建向量

        proj_var = float(np.mean(np.sum(Z_k**2, axis=1)))
        recon_mse = float(np.mean(np.sum((X - X_hat) ** 2, axis=1)))
        explained_ratio = proj_var / total_var * 100.0

        # 验证勾股恒等式：||x||^2 = ||x_hat||^2 + ||x - x_hat||^2
        pythagorean_err = abs((proj_var + recon_mse) - total_var)
        eig_proj_err = abs(proj_var - float(np.sum(eigvals[:k])))
        eig_recon_err = abs(recon_mse - float(np.sum(eigvals[k:])))

        print(
            f"  k = {k:<6d} | {proj_var:14.8f} | {recon_mse:14.8f} | "
            f"{explained_ratio:8.2f}%  | {pythagorean_err:12.3e}"
        )

        assert pythagorean_err < 1e-12, f"PCA 勾股恒等式失败：err={pythagorean_err}"
        assert eig_proj_err < 1e-12, f"投影方差与特征值之和不符：err={eig_proj_err}"
        assert eig_recon_err < 1e-12, f"重建误差与舍弃特征值之和不符：err={eig_recon_err}"

    print("\n  [验证通过] 最大化投影方差 <=> 最小化重建均方误差（勾股恒等式误差全线 < 1e-12）！")


# ====================================================================
# Part 2：K-Means 纯 NumPy 实现与 SSE 单调不增验证
# ====================================================================
def part2_kmeans_monotonic_sse() -> None:
    print_banner("Part 2：K-Means 纯 NumPy 聚类 —— 每轮 SSE 严格单调不增验证")

    rng = np.random.default_rng(7)
    K = 4
    true_centers = np.array([
        [-3.0, -2.5],
        [-2.8,  2.8],
        [ 3.0, -2.2],
        [ 2.6,  2.9],
    ])
    pts_per_cluster = 80
    X = np.vstack([
        rng.normal(loc=c, scale=0.75, size=(pts_per_cluster, 2))
        for c in true_centers
    ])

    # 随机选取 K 个样本作为初始质心
    init_idx = rng.choice(len(X), size=K, replace=False)
    centroids = X[init_idx].copy()

    def compute_sse(points: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
        diffs = points - centers[labels]
        return float(np.sum(diffs**2))

    sse_history = []
    max_iters = 20
    print(f"  数据集：{len(X)} 个二维点，聚类数 K = {K}\n")
    print(f"  {'迭代轮次':^8s} | {'分配后 SSE':^14s} | {'更新质心后 SSE':^16s} | {'本轮降幅 ΔSSE':^14s}")
    print("  " + "-" * 62)

    prev_labels = None
    for it in range(1, max_iters + 1):
        # E 步（分配步）：每个样本归入欧氏距离最近的质心
        dist_sq = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dist_sq, axis=1)
        sse_after_assign = compute_sse(X, labels, centroids)

        # M 步（更新步）：每个簇的新质心 = 簇内样本算术平均（二次型极小点）
        new_centroids = np.array([
            X[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
            for k in range(K)
        ])
        sse_after_update = compute_sse(X, labels, new_centroids)

        # 每步之内：更新质心后必不大于分配后
        assert sse_after_update <= sse_after_assign + 1e-12, "M 步 SSE 意外上升！"
        if sse_history:
            assert sse_after_assign <= sse_history[-1] + 1e-12, "E 步 SSE 意外上升！"
            delta = sse_history[-1] - sse_after_update
        else:
            delta = sse_after_assign - sse_after_update

        sse_history.append(sse_after_update)
        print(f"  Iter {it:2d}  | {sse_after_assign:14.4f} | {sse_after_update:16.4f} | {delta:14.4f}")

        centroids = new_centroids
        if prev_labels is not None and np.array_equal(labels, prev_labels):
            print(f"\n  -> 第 {it} 轮簇分配不再变化，K-Means 精确收敛！")
            break
        prev_labels = labels.copy()

    # 严格验证全序列单调不增
    for t in range(1, len(sse_history)):
        assert sse_history[t] <= sse_history[t - 1] + 1e-12, (
            f"第 {t} 轮 SSE 未单调下降：{sse_history[t-1]} -> {sse_history[t]}"
        )

    drop_pct = (1.0 - sse_history[-1] / sse_history[0]) * 100.0
    print(f"  初始 SSE = {sse_history[0]:.4f} -> 最终 SSE = {sse_history[-1]:.4f}（下降 {drop_pct:.1f}%）")
    print("  [验证通过] E 步与 M 步交替坐标下降，SSE 全程严格单调不增！")


# ====================================================================
# Part 3：VAE 高斯 KL 闭式公式 vs 蒙特卡洛积分 + 重参数化梯度无偏性
# ====================================================================
def part3_vae_kl_and_reparameterization() -> None:
    print_banner("Part 3：VAE 数学心脏 —— 高斯 KL 闭式验证 + 重参数化梯度无偏性")

    rng = np.random.default_rng(2026)

    # --- 3.1 高斯 KL 散度闭式公式 vs 50,000 次蒙特卡洛数值积分 ---
    mu = np.array([1.2, -0.8, 0.5], dtype=float)
    logvar = np.array([0.6, -0.5, 0.2], dtype=float)
    var = np.exp(logvar)
    std = np.sqrt(var)

    # VAE 闭式 KL(N(mu, diag(var)) || N(0, I))
    kl_closed = float(-0.5 * np.sum(1.0 + logvar - mu**2 - var))

    # 蒙特卡洛 50,000 次采样：E_{z~q}[log q(z) - log p(z)]
    n_mc = 50_000
    eps = rng.normal(0.0, 1.0, size=(n_mc, len(mu)))
    z = mu + std * eps  # 顺便直接使用了重参数化采样

    log_q = -0.5 * np.sum(np.log(2.0 * np.pi) + logvar + ((z - mu) ** 2) / var, axis=1)
    log_p = -0.5 * np.sum(np.log(2.0 * np.pi) + z**2, axis=1)
    kl_samples = log_q - log_p
    kl_mc = float(np.mean(kl_samples))
    kl_se = float(np.std(kl_samples, ddof=1) / np.sqrt(n_mc))
    abs_err = abs(kl_closed - kl_mc)

    print("【3.1 高斯 KL 散度闭式解 vs 50,000 次蒙特卡洛采样】")
    print(f"  编码器参数 μ       = {mu}")
    print(f"  编码器参数 log σ²  = {logvar}")
    print(f"  闭式公式 KL        = {kl_closed:.8f}")
    print(f"  MC (50,000次) KL   = {kl_mc:.8f}  (标准误 SE = {kl_se:.6f})")
    print(f"  绝对误差           = {abs_err:.6f}  ({abs_err / kl_se:.2f} 倍标准误)")
    assert abs_err < 4.0 * kl_se and abs_err < 0.05, f"KL 闭式与 MC 偏差过大：{abs_err}"

    # --- 3.2 重参数化梯度无偏性验证（顺带对比 REINFORCE 方差） ---
    # 设定期望目标 J(mu, sigma) = E_{z ~ N(mu, sigma^2)}[ f(z) ]
    # 取非线性测试函数 f(z) = 0.5*(z - c)^2 + 0.1*z^3，其解析期望与梯度可精确写出：
    #   E[(z-c)^2] = (mu - c)^2 + sigma^2
    #   E[z^3]     = mu^3 + 3*mu*sigma^2
    #   dJ/dmu     = (mu - c) + 0.3*(mu^2 + sigma^2)
    #   dJ/dsigma  = sigma + 0.6*mu*sigma
    mu_s, sigma_s, c = 1.4, 0.9, 0.5
    true_grad_mu = (mu_s - c) + 0.3 * (mu_s**2 + sigma_s**2)
    true_grad_sigma = sigma_s + 0.6 * mu_s * sigma_s

    n_grad_mc = 100_000
    eps_g = rng.normal(0.0, 1.0, size=n_grad_mc)
    z_g = mu_s + sigma_s * eps_g

    f_val = 0.5 * (z_g - c) ** 2 + 0.1 * (z_g**3)
    df_dz = (z_g - c) + 0.3 * (z_g**2)

    # 方法 A：重参数化技巧梯度（dz/dmu = 1, dz/dsigma = eps）
    reparam_g_mu_samples = df_dz * 1.0
    reparam_g_sigma_samples = df_dz * eps_g
    reparam_g_mu = float(np.mean(reparam_g_mu_samples))
    reparam_g_sigma = float(np.mean(reparam_g_sigma_samples))

    # 方法 B：Score Function / REINFORCE 梯度（无重参数化：f(z) * d log q(z) / d theta）
    score_mu = (z_g - mu_s) / (sigma_s**2)
    score_sigma = ((z_g - mu_s) ** 2 - sigma_s**2) / (sigma_s**3)
    reinforce_g_mu_samples = f_val * score_mu
    reinforce_g_sigma_samples = f_val * score_sigma
    reinforce_g_mu = float(np.mean(reinforce_g_mu_samples))
    reinforce_g_sigma = float(np.mean(reinforce_g_sigma_samples))

    err_mu = abs(reparam_g_mu - true_grad_mu)
    err_sigma = abs(reparam_g_sigma - true_grad_sigma)
    var_ratio_mu = float(np.var(reinforce_g_mu_samples) / np.var(reparam_g_mu_samples))
    var_ratio_sigma = float(np.var(reinforce_g_sigma_samples) / np.var(reparam_g_sigma_samples))

    print("\n【3.2 重参数化梯度无偏性验证（100,000 样本，对比 REINFORCE 方差）】")
    print(f"  解析精确梯度       ：dJ/dμ = {true_grad_mu:.6f},  dJ/dσ = {true_grad_sigma:.6f}")
    print(f"  重参数化估计梯度   ：dJ/dμ = {reparam_g_mu:.6f},  dJ/dσ = {reparam_g_sigma:.6f}")
    print(f"  REINFORCE 估计梯度 ：dJ/dμ = {reinforce_g_mu:.6f},  dJ/dσ = {reinforce_g_sigma:.6f}")
    print(f"  重参数化绝对误差   ：err_μ = {err_mu:.6f},  err_σ = {err_sigma:.6f}")
    print(f"  单样本方差对比     ：REINFORCE 方差是重参数化的 {var_ratio_mu:.1f}x (μ) / {var_ratio_sigma:.1f}x (σ)！")

    assert err_mu < 0.02 and err_sigma < 0.025, f"重参数化梯度误差过大：{err_mu}, {err_sigma}"
    assert var_ratio_mu > 5.0 and var_ratio_sigma > 5.0, "未观察到重参数化低方差优势！"
    print("\n  [验证通过] VAE 高斯 KL 闭式解精确吻合 MC 积分，且重参数化梯度严格无偏、方差大幅更低！")


# ====================================================================
# Part 4：CLIP 对称 InfoNCE 对比学习 Loss 纯 NumPy 实现
# ====================================================================
def part4_clip_symmetric_infonce() -> None:
    print_banner("Part 4：CLIP 多模态对齐 —— 对称 InfoNCE 对比损失演示")

    def row_softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def clip_symmetric_infonce(
        img_emb: np.ndarray, txt_emb: np.ndarray, tau: float = 0.07
    ) -> tuple[float, np.ndarray]:
        # 1. L2 单位球面归一化
        img_norm = img_emb / np.linalg.norm(img_emb, axis=1, keepdims=True)
        txt_norm = txt_emb / np.linalg.norm(txt_emb, axis=1, keepdims=True)
        # 2. 计算 B×B 余弦相似度矩阵 S，并除以温度 tau
        sim = img_norm @ txt_norm.T
        logits = sim / tau
        B = sim.shape[0]
        idx = np.arange(B)
        # 3. 图找文（按行 Softmax）与 文找图（按列 Softmax）的对称交叉熵
        p_i2t = row_softmax(logits)
        p_t2i = row_softmax(logits.T)
        loss_i2t = float(-np.mean(np.log(p_i2t[idx, idx] + 1e-15)))
        loss_t2i = float(-np.mean(np.log(p_t2i[idx, idx] + 1e-15)))
        return 0.5 * (loss_i2t + loss_t2i), sim

    # 构造 4 组图文对（批次大小 B=4，嵌入维度 d=8），通过控制对齐度 alpha ∈ [0, 1] 演示训练演化
    rng = np.random.default_rng(123)
    B, d = 4, 8
    # 生成一组 4×8 的标准正交基，作为“完美对齐的语义锚点”
    Q, _ = np.linalg.qr(rng.normal(size=(d, B)))
    anchor = Q.T  # (4, 8) 两两严格正交

    noise_img = rng.normal(size=(B, d))
    noise_txt = rng.normal(size=(B, d))

    tau = 0.10
    stages = [
        ("阶段 0：随机未训练（零对齐）", 0.00),
        ("阶段 1：训练初期（弱对齐）  ", 0.45),
        ("阶段 2：训练中期（较强对齐）", 0.78),
        ("阶段 3：训练收敛（完美对齐）", 1.00),
    ]

    losses = []
    print(f"  批次大小 B = {B}（4×4 图文矩阵），温度 τ = {tau}，随机盲猜理论下界 ln(4) = {np.log(B):.4f}\n")
    for name, alpha in stages:
        img_e = alpha * anchor + (1.0 - alpha) * noise_img
        txt_e = alpha * anchor + (1.0 - alpha) * noise_txt
        loss, sim = clip_symmetric_infonce(img_e, txt_e, tau=tau)
        losses.append(loss)
        diag_mean = float(np.mean(np.diag(sim)))
        off_mask = ~np.eye(B, dtype=bool)
        off_mean = float(np.mean(sim[off_mask]))
        print(f"  {name} | 对角均值={diag_mean:+.3f}, 非对角均值={off_mean:+.3f} | CLIP Loss = {loss:.6f}")

    # 展示最终完美对齐时的 4×4 余弦相似度矩阵
    _, sim_final = clip_symmetric_infonce(anchor, anchor, tau=tau)
    print("\n  【收敛后的 4×4 余弦相似度矩阵（对角线亮起 1.0，非对角线正交归零）】")
    for row in sim_final:
        print("    " + "  ".join(f"{v:+6.3f}" for v in row))

    assert losses[0] > 1.0, f"随机未训练 CLIP Loss 应接近 ln(4)≈1.39，实测 {losses[0]}"
    assert losses[-1] < 0.001, f"完美对齐后 CLIP Loss 应暴跌至 <0.001，实测 {losses[-1]}"
    assert all(losses[i] > losses[i + 1] for i in range(len(losses) - 1)), "Loss 未随对齐度严格下降！"
    print(f"\n  [验证通过] 对角线拉高后，CLIP 对称 InfoNCE Loss 从 {losses[0]:.4f} 暴跌至 {losses[-1]:.6f}！")


if __name__ == "__main__":
    print("==========================================================================")
    print("  《深度学习从直觉到数学推导》Lab 09：PCA / K-Means / VAE / CLIP 全验证")
    print("==========================================================================")
    part1_pca_pythagorean_identity()
    part2_kmeans_monotonic_sse()
    part3_vae_kl_and_reparameterization()
    part4_clip_symmetric_infonce()
    print("\n" + "=" * 74)
    print("  Lab 09 全部 4 个模块数值验证通过！无监督与对比学习底层数学彻底贯通。")
    print("=" * 74)
