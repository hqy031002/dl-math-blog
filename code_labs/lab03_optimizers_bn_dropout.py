# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 03：优化器竞速、BatchNorm 与 Dropout
文件名：code_labs/lab03_optimizers_bn_dropout.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本实验包含 3 个核心模块：
  1. 优化器狭长地形竞速：在 L(w1, w2) = 0.08*w1^2 + 2.2*w2^2（曲率比 27.5:1）上
     对比 SGD、Momentum、RMSProp、Adam（带偏差修正）40 步收敛轨迹与最终 Loss
  2. BatchNorm 前向手写：验证输出均值 ≈ 0、方差 ≈ 1，并量化 Sigmoid 梯度拯救效果
  3. Inverted Dropout 手写：蒙特卡洛 10000 次实验验证期望值无偏 E[h_drop] ≈ h
"""

import numpy as np


def print_banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


# ====================================================================
# Part 1：四大优化器在狭长病态峡谷中的 40 步竞速
# ====================================================================
def part1_optimizers_race() -> None:
    print_banner("Part 1：优化器狭长病态地形 40 步竞速 —— SGD / Momentum / RMSProp / Adam")

    # 与第 3 章动图 03_optimizers_race.gif 完全一致的峡谷损失函数
    def loss_fn(w: np.ndarray) -> float:
        return float(0.08 * w[0] ** 2 + 2.2 * w[1] ** 2)

    def grad_fn(w: np.ndarray) -> np.ndarray:
        return np.array([0.16 * w[0], 4.4 * w[1]], dtype=float)

    start = np.array([-4.4, 1.35], dtype=float)
    steps = 40
    init_loss = loss_fn(start)
    print(f"  地形函数：L(w1, w2) = 0.08*w1^2 + 2.2*w2^2（两方向曲率比 27.5 : 1）")
    print(f"  统一起点：w0 = ({start[0]:.2f}, {start[1]:.2f})，初始 Loss = {init_loss:.4f}，全局最优 = (0, 0)\n")

    # 1. 纯 SGD（在陡峭方向 w2 必须控制学习率防止发散，导致在平缓方向 w1 爬行极慢！）
    w = start.copy()
    hist_sgd = [loss_fn(w)]
    for _ in range(steps):
        w = w - 0.20 * grad_fn(w)
        hist_sgd.append(loss_fn(w))
    end_sgd = w.copy()

    # 2. Momentum（动量法：抑制上下锯齿、沿平缓谷底加速）
    w = start.copy()
    v = np.zeros(2)
    hist_mom = [loss_fn(w)]
    for _ in range(steps):
        v = 0.82 * v + grad_fn(w)
        w = w - 0.18 * v
        hist_mom.append(loss_fn(w))
    end_mom = w.copy()

    # 3. RMSProp（按各维度历史梯度平方根自适应缩放步长）
    w = start.copy()
    s = np.zeros(2)
    hist_rms = [loss_fn(w)]
    for _ in range(steps):
        g = grad_fn(w)
        s = 0.90 * s + 0.10 * (g**2)
        w = w - 0.25 * g / (np.sqrt(s) + 1e-8)
        hist_rms.append(loss_fn(w))
    end_rms = w.copy()

    # 4. Adam（标准超参 beta1=0.9, beta2=0.999，动量 + 自适应步长 + 初期偏差修正 m_hat, v_hat）
    w = start.copy()
    m = np.zeros(2)
    v = np.zeros(2)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    hist_adam = [loss_fn(w)]
    for t in range(1, steps + 1):
        g = grad_fn(w)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g**2)
        m_hat = m / (1.0 - beta1**t)  # 一阶矩偏差修正
        v_hat = v / (1.0 - beta2**t)  # 二阶矩偏差修正
        w = w - 0.30 * m_hat / (np.sqrt(v_hat) + eps)
        hist_adam.append(loss_fn(w))
    end_adam = w.copy()

    print("  优化器名称  | Step 10 Loss | Step 20 Loss | Step 40 Loss | 最终坐标 (w1, w2)")
    print("  " + "-" * 74)
    summary = [
        ("SGD      ", hist_sgd, end_sgd),
        ("Momentum ", hist_mom, end_mom),
        ("RMSProp  ", hist_rms, end_rms),
        ("Adam     ", hist_adam, end_adam),
    ]
    for name, hist, end_w in summary:
        print(
            f"  {name}   |   {hist[10]:9.5f}  |   {hist[20]:9.5f}  |"
            f"   {hist[40]:9.6f}  | ({end_w[0]:+.4f}, {end_w[1]:+.4f})"
        )

    assert hist_adam[-1] < hist_sgd[-1] * 0.05
    assert hist_mom[-1] < hist_sgd[-1] * 0.05
    assert hist_rms[-1] < hist_sgd[-1] * 0.05
    print("\n[验证通过] SGD 在峡谷壁锯齿慢爬，而 Momentum/RMSProp/Adam 40 步内精准抵达谷底！")


# ====================================================================
# Part 2：纯 NumPy 实现 BatchNorm 前向与统计性质验证
# ====================================================================
def part2_batchnorm_forward() -> None:
    print_banner("Part 2：BatchNorm 前向实现 —— 零均值单位方差 & 激活梯度拯救验证")

    rng = np.random.default_rng(10)
    # 模拟一个已经发生“内部协变量偏移”的批次特征：(Batch=256, Features=4)
    # 均值偏离到 [4.8, -5.2, 7.5, 3.1]，标准差大小不一
    shifts = np.array([4.8, -5.2, 7.5, 3.1])
    scales = np.array([2.1, 1.8, 3.0, 0.4])
    Z = rng.normal(loc=shifts, scale=scales, size=(256, 4))

    class BatchNorm1d:
        def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
            self.eps = eps
            self.momentum = momentum
            # 可学习仿射恢复参数（初始 gamma=1, beta=0 保持标准正态分布）
            self.gamma = np.ones(num_features)
            self.beta = np.zeros(num_features)
            # 推理阶段使用的滑动统计量
            self.running_mean = np.zeros(num_features)
            self.running_var = np.ones(num_features)

        def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
            if training:
                mu = np.mean(x, axis=0)
                var = np.var(x, axis=0)
                x_hat = (x - mu) / np.sqrt(var + self.eps)
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mu
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
            else:
                x_hat = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)
            return self.gamma * x_hat + self.beta

    bn = BatchNorm1d(num_features=4)
    Z_bn = bn.forward(Z, training=True)

    mean_before, var_before = np.mean(Z, axis=0), np.var(Z, axis=0)
    mean_after, var_after = np.mean(Z_bn, axis=0), np.var(Z_bn, axis=0)

    print("  BN 处理前各特征均值 :", np.round(mean_before, 4))
    print("  BN 处理前各特征方差 :", np.round(var_before, 4))
    print("  BN 处理后各特征均值 :", np.round(mean_after, 6), " (理论值 = 0.0)")
    print("  BN 处理后各特征方差 :", np.round(var_after, 6), " (理论值 = 1.0)")

    # 量化对比：经过 Sigmoid 激活函数后的局部平均梯度 sigma'(z)
    def sigmoid_grad(x: np.ndarray) -> np.ndarray:
        s = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
        return s * (1.0 - s)

    avg_grad_before = float(np.mean(sigmoid_grad(Z)))
    avg_grad_after = float(np.mean(sigmoid_grad(Z_bn)))

    print(f"\n  【梯度拯救效应】Sigmoid 局部平均导数：")
    print(f"    无 BN（深陷饱和死区）: avg σ'(z) = {avg_grad_before:.5f}")
    print(f"    有 BN（拉回高活性区）: avg σ'(z) = {avg_grad_after:.5f}（梯度提升 {avg_grad_after / avg_grad_before:.1f} 倍！）")

    assert np.max(np.abs(mean_after)) < 1e-6
    assert np.max(np.abs(var_after - 1.0)) < 1e-4
    assert avg_grad_after > avg_grad_before * 4.0
    print("[验证通过] BatchNorm 精确实现零均值单位方差，并把神经元从饱和区救回！")


# ====================================================================
# Part 3：Inverted Dropout + 10000 次蒙特卡洛期望无偏验证
# ====================================================================
def part3_inverted_dropout_monte_carlo() -> None:
    print_banner("Part 3：Inverted Dropout 实现 —— 10000 次蒙特卡洛无偏期望验证")

    rng = np.random.default_rng(2026)
    h = np.array([1.2, -2.5, 3.8, 0.7, 5.0])  # 某一层隐藏神经元的真实输出向量
    drop_prob = 0.4                           # 随机丢弃 40% 的神经元
    keep_prob = 1.0 - drop_prob               # 保留率 60%

    def inverted_dropout(x: np.ndarray, p_drop: float, rng_obj: np.random.Generator) -> np.ndarray:
        """训练期随机置零并除以 (1 - p_drop)，使推理期无需任何缩放！"""
        keep = 1.0 - p_drop
        mask = (rng_obj.random(x.shape) < keep).astype(float)
        return (x * mask) / keep

    def naive_dropout(x: np.ndarray, p_drop: float, rng_obj: np.random.Generator) -> np.ndarray:
        """反例：不除以 keep_prob 的朴素丢弃，会导致训练期与推理期期望尺度错位！"""
        keep = 1.0 - p_drop
        mask = (rng_obj.random(x.shape) < keep).astype(float)
        return x * mask

    n_trials = 10000
    # 批量运行 10000 次蒙特卡洛实验
    H_batch = np.tile(h, (n_trials, 1))
    H_inv = inverted_dropout(H_batch, drop_prob, rng)
    H_naive = naive_dropout(H_batch, drop_prob, rng)

    E_inv = np.mean(H_inv, axis=0)
    E_naive = np.mean(H_naive, axis=0)
    max_err_inv = float(np.max(np.abs(E_inv - h)))
    max_err_naive = float(np.max(np.abs(E_naive - h)))

    print(f"  原始激活向量 h             = {h}")
    print(f"  丢弃率 p = {drop_prob:.1f} (保留率 1-p = {keep_prob:.1f})，蒙特卡洛重复 {n_trials} 次：")
    print(f"  Inverted Dropout 均值 E[h] = {np.round(E_inv, 4)}  (最大误差 = {max_err_inv:.4f} -> 无偏！)")
    print(f"  朴素 Dropout 均值    E[h]  = {np.round(E_naive, 4)}  (最大误差 = {max_err_naive:.4f} -> 缩水了 40%！)")
    print(f"  单次随机掩码示例           = {np.round(H_inv[0], 3)} (活下来的神经元放大 1/{keep_prob:.1f} 倍顶替缺席者)")

    assert max_err_inv < 0.08, f"Inverted Dropout 期望偏差过大: {max_err_inv}"
    assert max_err_naive > 1.5
    print("\n[验证通过] Inverted Dropout 严格满足 E[h_drop] ≈ h，训练与测试无缝衔接！")


if __name__ == "__main__":
    print("开始运行 Lab 03：四大优化器、BatchNorm 与 Inverted Dropout...")
    part1_optimizers_race()
    part2_batchnorm_forward()
    part3_inverted_dropout_monte_carlo()
    print("\n" + "=" * 72)
    print("  [ALL PASSED] Lab 03 全部 3 项验证 100% 通过！")
    print("=" * 72)
