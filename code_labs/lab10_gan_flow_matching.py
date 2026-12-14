# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 10：GAN 博弈论定理 与 Flow Matching 流匹配
文件名：code_labs/lab10_gan_flow_matching.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本实验包含 2 个核心验证模块：
  1. Part 1：GAN 最优判别器 D*(x) = p(x)/(p(x)+q(x)) 与定理
     V(G, D*) = 2 * JSD(p||q) - ln(4) 精确数值验证（误差 < 1e-12）
     + 不重叠分布实验：JSD 恒等于 ln(2)≈0.6931（梯度消失）vs
       Wasserstein-1 推土机距离随分布间距严格线性增长！
  2. Part 2：纯 NumPy 训练 2D Flow Matching 速度场 MLP（直线插值路径
     x_t = (1-t)x_0 + t x_1，目标速度 x_1 - x_0，2 秒内极速收敛），
     并用 10 步欧拉法 ODE 把纯高斯噪声传输到 2D 四簇目标分布！
"""

import sys
import time
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def print_banner(title: str) -> None:
    print("\n" + "=" * 74)
    print(f"  {title}")
    print("=" * 74)


# ====================================================================
# Part 1：GAN 最优判别器定理 + JSD 梯度消失 vs Wasserstein 线性距离
# ====================================================================
def part1_gan_jsd_and_wasserstein() -> None:
    print_banner("Part 1：GAN 最优判别器定理（误差 < 1e-12）与 JSD vs Wasserstein 对比")

    def kl_div(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0.0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    def js_div(p: np.ndarray, q: np.ndarray) -> float:
        m = 0.5 * (p + q)
        return 0.5 * kl_div(p, m) + 0.5 * kl_div(q, m)

    # --- 1.1 验证 V(G, D*) == 2*JSD(p||q) - ln(4) ---
    xs = np.linspace(-8.0, 8.0, 2001)
    p_raw = np.exp(-0.5 * ((xs + 1.0) / 1.1) ** 2)
    q_raw = np.exp(-0.5 * ((xs - 1.3) / 1.4) ** 2)
    p = p_raw / np.sum(p_raw)
    q = q_raw / np.sum(q_raw)

    # 最优判别器解析解 D*(x) = p(x) / (p(x) + q(x))
    d_star = p / (p + q)
    v_star = float(np.sum(p * np.log(d_star)) + np.sum(q * np.log(1.0 - d_star)))
    jsd_val = js_div(p, q)
    theory_val = 2.0 * jsd_val - np.log(4.0)
    err = abs(v_star - theory_val)

    print("【1.1 GAN 最优判别器 D*(x) = p/(p+q) 与 2·JSD(p||q) - ln 4 精确验证】")
    print(f"  直接计算 V(G, D*)       = {v_star:.14f}")
    print(f"  理论公式 2·JSD - ln 4   = {theory_val:.14f}")
    print(f"  两者绝对误差            = {err:.3e}")
    assert err < 1e-12, f"GAN 定理数值误差过大：{err}"

    # 抽样扰动判别器，验证 D* 确实是全局极大值点
    rng = np.random.default_rng(42)
    for trial in range(1, 4):
        d_subopt = np.clip(d_star + rng.normal(0.0, 0.08 * trial, size=d_star.shape), 1e-6, 1.0 - 1e-6)
        v_subopt = float(np.sum(p * np.log(d_subopt)) + np.sum(q * np.log(1.0 - d_subopt)))
        assert v_subopt < v_star, f"次优判别器值不应高于 D*：{v_subopt} >= {v_star}"
    print("  次优判别器对比验证      ：全部满足 V(G, D_subopt) < V(G, D*)，确证 D* 全局最优！")

    # --- 1.2 不重叠分布：JSD 恒为 ln(2) vs Wasserstein-1 严格随间距线性增长 ---
    print("\n【1.2 互不重叠分布：JSD 恒为 ln(2)（梯度归零）vs Wasserstein-1 线性增长】")
    print(f"  {'分布间距 θ':^10s} | {'JSD(p||q)':^14s} | {'|JSD - ln2|':^12s} | {'Wasserstein-1':^14s} | {'|W1 - θ|':^12s}")
    print("  " + "-" * 72)

    # 在高分辨率网格上放置两个互不重叠的窄矩形分布：
    # p = Uniform[-0.2, 0.2]，q_theta = Uniform[theta - 0.2, theta + 0.2]，间距 theta >= 0.8 时严格零重叠
    grid = np.linspace(-1.0, 10.0, 22001)
    dx = grid[1] - grid[0]
    p_disj = ((grid >= -0.2) & (grid <= 0.2)).astype(float)
    p_disj /= np.sum(p_disj)
    cdf_p = np.cumsum(p_disj)

    ln2 = float(np.log(2.0))
    for theta in [0.8, 1.5, 3.0, 5.0, 8.0]:
        q_disj = ((grid >= theta - 0.2) & (grid <= theta + 0.2)).astype(float)
        q_disj /= np.sum(q_disj)
        cdf_q = np.cumsum(q_disj)

        jsd_d = js_div(p_disj, q_disj)
        # 1D 精确推土机距离 W_1(p, q) = ∫ |F_p(x) - F_q(x)| dx
        w1_dist = float(np.sum(np.abs(cdf_p - cdf_q)) * dx)

        jsd_err = abs(jsd_d - ln2)
        w1_err = abs(w1_dist - theta)
        print(f"  θ = {theta:4.1f}   | {jsd_d:14.10f} | {jsd_err:12.3e} | {w1_dist:14.6f} | {w1_err:12.3e}")

        assert jsd_err < 1e-12, f"不重叠分布 JSD 应恒为 ln 2，误差={jsd_err}"
        assert w1_err < 1e-3, f"不重叠平移分布 W1 应等于 θ={theta}，实测={w1_dist}"

    print("\n  [验证通过] 不重叠时 JSD 恒卡死在 ln(2)≈0.693147（dJSD/dθ=0），")
    print("             而 Wasserstein-1 精确等于间距 θ（dW1/dθ=1），彻底拯救梯度消失！")


# ====================================================================
# Part 2：纯 NumPy 训练 2D Flow Matching 速度场 MLP + 10 步欧拉法 ODE 传输
# ====================================================================
def part2_flow_matching_2d_mlp() -> None:
    print_banner("Part 2：纯 NumPy 2D Flow Matching 速度场训练 + 10 步欧拉 ODE 生成")

    t_start = time.perf_counter()
    rng = np.random.default_rng(2026)

    # 目标分布：2D 对称四簇高斯混合（位于菱形四个顶点，半径 R = 3.0）
    cluster_centers = np.array([
        [ 3.0,  0.0],
        [-3.0,  0.0],
        [ 0.0,  3.0],
        [ 0.0, -3.0],
    ], dtype=float)
    cluster_std = 0.25

    def sample_target(n: int) -> np.ndarray:
        idx = rng.integers(0, len(cluster_centers), size=n)
        return cluster_centers[idx] + rng.normal(0.0, cluster_std, size=(n, 2))

    # 纯 NumPy 3 层速度场网络 v_theta(x_t, t): R^3 -> R^64 -> R^64 -> R^2（使用 tanh 平滑激活）
    in_dim, h1, h2, out_dim = 3, 64, 64, 2
    params = {
        "W1": rng.normal(0.0, np.sqrt(2.0 / (in_dim + h1)), size=(in_dim, h1)),
        "b1": np.zeros((1, h1)),
        "W2": rng.normal(0.0, np.sqrt(2.0 / (h1 + h2)), size=(h1, h2)),
        "b2": np.zeros((1, h2)),
        "W3": rng.normal(0.0, np.sqrt(2.0 / (h2 + out_dim)), size=(h2, out_dim)),
        "b3": np.zeros((1, out_dim)),
    }

    # 手写 Adam 状态
    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}
    lr = 8e-3
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(inp: np.ndarray):
        z1 = inp @ params["W1"] + params["b1"]
        a1 = np.tanh(z1)
        z2 = a1 @ params["W2"] + params["b2"]
        a2 = np.tanh(z2)
        out = a2 @ params["W3"] + params["b3"]
        return out, (inp, a1, a2)

    # Conditional Flow Matching 训练循环：
    # 直线插值路径：x_t = (1 - t) * x_0 + t * x_1，真实条件速度：u_t = x_1 - x_0
    steps = 700
    batch_size = 256
    loss_log = []

    for step in range(1, steps + 1):
        x0 = rng.normal(0.0, 1.0, size=(batch_size, 2))
        x1 = sample_target(batch_size)
        t = rng.uniform(0.0, 1.0, size=(batch_size, 1))

        xt = (1.0 - t) * x0 + t * x1
        target_v = x1 - x0
        inp = np.hstack([xt, t])

        pred_v, (inp_c, a1, a2) = forward(inp)
        diff = pred_v - target_v
        loss = float(np.mean(np.sum(diff**2, axis=1)))
        loss_log.append(loss)

        # 手写反向传播（MSE 损失对 pred_v 的梯度 = 2 * diff / B）
        d_out = (2.0 / batch_size) * diff
        grads = {}
        grads["W3"] = a2.T @ d_out
        grads["b3"] = np.sum(d_out, axis=0, keepdims=True)

        d_a2 = d_out @ params["W3"].T
        d_z2 = d_a2 * (1.0 - a2**2)
        grads["W2"] = a1.T @ d_z2
        grads["b2"] = np.sum(d_z2, axis=0, keepdims=True)

        d_a1 = d_z2 @ params["W2"].T
        d_z1 = d_a1 * (1.0 - a1**2)
        grads["W1"] = inp_c.T @ d_z1
        grads["b1"] = np.sum(d_z1, axis=0, keepdims=True)

        # Adam 参数更新
        for k in params:
            m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * grads[k]
            v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (grads[k] ** 2)
            m_hat = m_adam[k] / (1.0 - beta1**step)
            v_hat = v_adam[k] / (1.0 - beta2**step)
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if step in (1, 100, 300, 500, 700):
            print(f"  训练步 {step:3d}/{steps} | CFM 速度匹配 MSE Loss = {loss:.4f}")

    elapsed = time.perf_counter() - t_start
    print(f"\n  速度场 MLP 训练完成，仅耗时 {elapsed:.3f} 秒！")

    # 使用仅 10 步欧拉法求解 ODE: dx/dt = v_theta(x, t), t ∈ [0 -> 1]
    n_eval = 600
    x_init = rng.normal(0.0, 1.0, size=(n_eval, 2))
    x_curr = x_init.copy()
    n_euler_steps = 10
    dt = 1.0 / n_euler_steps

    def mean_dist_to_nearest_cluster(pts: np.ndarray) -> tuple[float, np.ndarray]:
        dists = np.linalg.norm(pts[:, None, :] - cluster_centers[None, :, :], axis=2)
        nearest_d = np.min(dists, axis=1)
        nearest_id = np.argmin(dists, axis=1)
        return float(np.mean(nearest_d)), nearest_id

    d_start, _ = mean_dist_to_nearest_cluster(x_init)

    print(f"\n  开始 10 步欧拉法 ODE 轨迹积分（dt = {dt:.1f}）：")
    for k in range(n_euler_steps):
        t_val = np.full((n_eval, 1), k * dt)
        v_pred, _ = forward(np.hstack([x_curr, t_val]))
        x_curr = x_curr + dt * v_pred
        if k in (0, 4, 9):
            dk, _ = mean_dist_to_nearest_cluster(x_curr)
            print(f"    欧拉第 {k + 1:2d} 步 (t = {(k + 1) * dt:.1f}) | 样本到最近目标簇中心平均距离 = {dk:.4f}")

    d_end, final_ids = mean_dist_to_nearest_cluster(x_curr)
    counts = np.bincount(final_ids, minlength=len(cluster_centers))
    in_radius_ratio = float(
        np.mean(np.min(np.linalg.norm(x_curr[:, None, :] - cluster_centers[None, :, :], axis=2), axis=1) < 1.0)
    )

    print("\n  【传输前后量化对比】")
    print(f"    起点 (t=0 纯高斯噪声) 到最近目标簇平均距离 = {d_start:.4f}")
    print(f"    终点 (t=1 10步欧拉后) 到最近目标簇平均距离 = {d_end:.4f}  （缩减 {(1 - d_end / d_start) * 100:.1f}%！）")
    print(f"    落入目标簇半径 1.0 内的有效样本比例        = {in_radius_ratio * 100:.1f}%")
    print(f"    四个目标簇命中样本数分布（总计 {n_eval}）    = {counts.tolist()}（无模式坍塌！）")

    assert d_end < 0.65, f"Flow Matching 传输终点距离过大：{d_end}"
    assert d_end < d_start * 0.35, f"传输距离缩减不足：{d_start} -> {d_end}"
    assert in_radius_ratio > 0.85, f"落入目标簇比例偏低：{in_radius_ratio}"
    assert np.all(counts > n_eval * 0.15), f"出现模式坍塌，各簇分布={counts.tolist()}"
    print("\n  [验证通过] 纯 NumPy 速度场 2 秒内收敛，10 步欧拉直线流即可高质量精准生成四簇分布！")


if __name__ == "__main__":
    print("==========================================================================")
    print("  《深度学习从直觉到数学推导》Lab 10：GAN 定理 与 Flow Matching 实战")
    print("==========================================================================")
    part1_gan_jsd_and_wasserstein()
    part2_flow_matching_2d_mlp()
    print("\n" + "=" * 74)
    print("  Lab 10 全部 2 个模块数值验证通过！从博弈论 JS 散度直通现代直线流生成。")
    print("=" * 74)
