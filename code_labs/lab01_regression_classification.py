# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 01：回归、分类与泛化正则化基石
文件名：code_labs/lab01_regression_classification.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本实验包含 3 个核心模块：
  1. 线性回归：
     - 3 点 (1,3),(2,5),(3,7) 演示 2 步手工梯度下降（逐步打印，完全对齐手算！）
     - 对比正规方程解析解 w* = (X^T X)^{-1} X^T y 与梯度下降迭代解
  2. 逻辑回归：纯 NumPy 实现 Sigmoid + 二元交叉熵（BCE）梯度下降训练
  3. L2 正则化（Ridge 岭回归）：对比 9 阶高次多项式无正则 vs L2 正则的权重范数与泛化误差
"""

import numpy as np


def print_banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


# ====================================================================
# Part 1：线性回归 —— 3 点手算 2 步 GD + 正规方程 vs 梯度下降对比
# ====================================================================
def part1_linear_regression() -> None:
    print_banner("Part 1：线性回归 —— 3 点 2 步手算梯度下降 & 正规方程对比")

    # 1A) 3 点 (1,3), (2,5), (3,7)，真实规律 y = 2x + 1
    x3 = np.array([1.0, 2.0, 3.0])
    y3 = np.array([3.0, 5.0, 7.0])
    N = len(x3)

    w, b = 0.0, 0.0
    lr = 0.1
    print("【1A】3 点微型手算核对：样本 (1,3), (2,5), (3,7)，初始 w=0, b=0, lr=0.1")
    print("      损失函数 MSE: L(w, b) = (1/N) * sum( (w*x_i + b - y_i)^2 )")
    print("      梯度公式: dL/dw = (2/N) * sum((y_hat - y)*x),  dL/db = (2/N) * sum(y_hat - y)")

    for step in range(1, 3):
        y_hat = w * x3 + b
        err = y_hat - y3
        loss = float(np.mean(err**2))
        dw = float((2.0 / N) * np.sum(err * x3))
        db = float((2.0 / N) * np.sum(err))
        w_new = w - lr * dw
        b_new = b - lr * db
        print(f"\n  --- 第 {step} 步手工梯度下降 ---")
        print(f"    当前参数: w = {w:.4f}, b = {b:.4f}")
        print(f"    预测值 y_hat = {np.round(y_hat, 4)} | 残差 (y_hat - y) = {np.round(err, 4)}")
        print(f"    当前 MSE Loss = {loss:.6f}")
        print(f"    梯度: dL/dw = {dw:.6f},  dL/db = {db:.6f}")
        print(f"    参数更新: w <- {w:.4f} - {lr}*({dw:.4f}) = {w_new:.4f}")
        print(f"              b <- {b:.4f} - {lr}*({db:.4f}) = {b_new:.4f}")
        w, b = w_new, b_new

    # 核对第 1 步手算解析结果：w=0, b=0 时 y_hat=[0,0,0], err=[-3,-5,-7]
    # dw = (2/3)*(-3*1 - 5*2 - 7*3) = (2/3)*(-34) = -22.6667 -> w1 = 2.2667
    # db = (2/3)*(-3 - 5 - 7) = -10.0 -> b1 = 1.0000
    # 继续多跑 500 步看它精准收敛到 (w=2.0, b=1.0)
    for _ in range(500):
        err = (w * x3 + b) - y3
        w -= lr * (2.0 / N) * np.sum(err * x3)
        b -= lr * (2.0 / N) * np.sum(err)
    final_loss_3 = float(np.mean((w * x3 + b - y3) ** 2))
    print(f"\n  继续迭代 500 步后收敛结果: w = {w:.6f} (真值 2.0), b = {b:.6f} (真值 1.0), MSE = {final_loss_3:.2e}")
    assert abs(w - 2.0) < 1e-4 and abs(b - 1.0) < 1e-4

    # 1B) 含噪数据：正规方程解析解 vs 梯度下降
    rng = np.random.default_rng(42)
    x = np.linspace(0.5, 5.5, 40)
    y = 2.1 * x + 1.3 + rng.normal(0.0, 0.85, size=len(x))

    # 构造增广设计矩阵 X = [x, 1]
    X_aug = np.column_stack([x, np.ones_like(x)])
    # 正规方程解析解：theta* = (X^T X)^{-1} X^T y
    theta_normal = np.linalg.solve(X_aug.T @ X_aug, X_aug.T @ y)
    w_ne, b_ne = float(theta_normal[0]), float(theta_normal[1])
    mse_ne = float(np.mean((X_aug @ theta_normal - y) ** 2))

    # 梯度下降求解同一问题
    w_gd, b_gd = -0.5, 6.5
    lr_gd = 0.04
    for _ in range(2000):
        err = (w_gd * x + b_gd) - y
        w_gd -= lr_gd * (2.0 / len(x)) * np.sum(err * x)
        b_gd -= lr_gd * (2.0 / len(x)) * np.sum(err)
    mse_gd = float(np.mean((w_gd * x + b_gd - y) ** 2))

    print("\n【1B】正规方程解析解 vs 梯度下降对比（含噪声数据集 N=40）：")
    print(f"  正规方程解析解 : w = {w_ne:.6f}, b = {b_ne:.6f}, MSE = {mse_ne:.6f}")
    print(f"  梯度下降迭代解 : w = {w_gd:.6f}, b = {b_gd:.6f}, MSE = {mse_gd:.6f}")
    print(f"  参数最大差异   : {max(abs(w_ne - w_gd), abs(b_ne - b_gd)):.3e}")
    assert abs(w_ne - w_gd) < 1e-4 and abs(b_ne - b_gd) < 1e-4
    print("[验证通过] 凸二次损失下，梯度下降与正规方程殊途同归！")


# ====================================================================
# Part 2：逻辑回归 —— 纯 NumPy 实现 Sigmoid + 二元交叉熵训练
# ====================================================================
def part2_logistic_regression() -> None:
    print_banner("Part 2：逻辑回归 —— 纯 NumPy 实现 Sigmoid + 二元交叉熵（BCE）")

    rng = np.random.default_rng(7)
    n_per_class = 60
    x0 = rng.normal(loc=[-1.3, -1.0], scale=[0.85, 0.85], size=(n_per_class, 2))
    x1 = rng.normal(loc=[1.3, 1.1], scale=[0.85, 0.85], size=(n_per_class, 2))
    X = np.vstack([x0, x1])
    y = np.array([0.0] * n_per_class + [1.0] * n_per_class)

    def sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    def bce_loss(p: np.ndarray, target: np.ndarray) -> float:
        eps = 1e-12
        p_clip = np.clip(p, eps, 1.0 - eps)
        return float(-np.mean(target * np.log(p_clip) + (1.0 - target) * np.log(1.0 - p_clip)))

    # 故意给一个“方向相反”的坏初始权重，看梯度下降如何扭转乾坤
    w = np.array([-1.2, 1.4], dtype=float)
    b = 0.8
    lr = 0.30
    epochs = 200

    print("  训练日志（观察 BCE 损失持续下降、准确率快速攀升）：")
    for ep in range(epochs + 1):
        z = X @ w + b
        p = sigmoid(z)
        loss = bce_loss(p, y)
        acc = float(np.mean((p >= 0.5) == y)) * 100.0
        if ep in (0, 5, 20, 50, 100, 200):
            print(f"    Epoch {ep:3d} | BCE Loss = {loss:.4f} | 分类准确率 = {acc:5.1f}% | w = [{w[0]:+.3f}, {w[1]:+.3f}], b = {b:+.3f}")
        # 优雅的 BCE + Sigmoid 联合梯度：dL/dz = (p - y) / N
        err = (p - y) / len(X)
        w -= lr * (X.T @ err)
        b -= lr * float(np.sum(err))

    final_p = sigmoid(X @ w + b)
    final_loss = bce_loss(final_p, y)
    final_acc = float(np.mean((final_p >= 0.5) == y)) * 100.0
    assert final_acc >= 95.0 and final_loss < 0.20
    print(f"\n[验证通过] 逻辑回归最终准确率 = {final_acc:.1f}%，收敛 BCE Loss = {final_loss:.4f}！")


# ====================================================================
# Part 3：L2 正则化演示 —— 驯服 9 阶高次多项式过拟合
# ====================================================================
def part3_l2_regularization() -> None:
    print_banner("Part 3：L2 正则化演示 —— 对比 9 阶多项式无正则 vs L2 正则化")

    rng = np.random.default_rng(12)
    # 11 个含噪声训练点（与第 1 章动图 01_overfit_regularization.gif 完全一致）
    x_tr = np.linspace(0.0, 1.0, 11)
    y_tr = np.sin(2.0 * np.pi * x_tr) + rng.normal(0.0, 0.22, size=len(x_tr))

    # 200 个干净测试点用于衡量真实泛化能力
    x_te = np.linspace(0.0, 1.0, 200)
    y_te = np.sin(2.0 * np.pi * x_te)

    def poly_features(x: np.ndarray, degree: int) -> np.ndarray:
        return np.vstack([x**k for k in range(degree + 1)]).T

    deg = 9
    Phi_tr = poly_features(x_tr, deg)
    Phi_te = poly_features(x_te, deg)

    # 单位矩阵 I，注意工程规范：通常不对偏置项 w0 (截距) 施加 L2 惩罚
    I_reg = np.eye(deg + 1)
    I_reg[0, 0] = 0.0

    lambdas = [0.0, 1e-5, 1e-3, 1e-2, 1.0]
    results = {}

    print(f"  模型：9 阶多项式（10 个参数去拟合仅 N=11 个含噪样本，极易过拟合！）")
    print("  正则强度 λ  |  训练 MSE  |  测试 MSE (泛化) |  权重范数 ||w||_2  |  状态解读")
    print("  " + "-" * 78)

    for lam in lambdas:
        # 岭回归解析解：w = (Phi^T Phi + lam * I_reg)^{-1} Phi^T y
        A = Phi_tr.T @ Phi_tr + lam * I_reg + 1e-12 * np.eye(deg + 1)
        w = np.linalg.solve(A, Phi_tr.T @ y_tr)
        train_mse = float(np.mean((Phi_tr @ w - y_tr) ** 2))
        test_mse = float(np.mean((Phi_te @ w - y_te) ** 2))
        w_norm = float(np.linalg.norm(w[1:]))
        results[lam] = (train_mse, test_mse, w_norm)

        if lam == 0.0:
            tag = "严重过拟合（权重爆炸，死记噪声）"
        elif lam < 1e-4:
            tag = "轻度缓解"
        elif lam <= 1e-2:
            tag = "最佳泛化（权重温和，曲线平滑！）"
        else:
            tag = "正则过强（开始欠拟合）"
        print(f"  λ = {lam:<7g} |   {train_mse:7.4f}  |      {test_mse:7.4f}     |     {w_norm:11.2f}    |  {tag}")

    _, test_no_reg, norm_no_reg = results[0.0]
    _, test_l2, norm_l2 = results[1e-3]
    print(f"\n  对比总结：加入 λ=1e-3 的 L2 正则后：")
    print(f"    权重范数 ||w||_2 从 {norm_no_reg:.1f} 骤降至 {norm_l2:.2f}（缩小 {norm_no_reg / norm_l2:.1f} 倍！）")
    print(f"    测试集 MSE       从 {test_no_reg:.4f} 降至 {test_l2:.4f}（泛化误差大幅降低！）")
    assert norm_l2 < norm_no_reg * 0.05 and test_l2 < test_no_reg * 0.5
    print("[验证通过] L2 正则化有效抑制了极端大权重，显著提升了模型泛化能力！")


if __name__ == "__main__":
    print("开始运行 Lab 01：线性回归、逻辑回归与 L2 正则化...")
    part1_linear_regression()
    part2_logistic_regression()
    part3_l2_regularization()
    print("\n" + "=" * 72)
    print("  [ALL PASSED] Lab 01 全部 3 项验证 100% 通过！")
    print("=" * 72)
