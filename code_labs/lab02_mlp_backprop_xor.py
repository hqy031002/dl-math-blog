# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 02：多层感知机、反向传播与 XOR 破局
文件名：code_labs/lab02_mlp_backprop_xor.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本实验包含 2 个核心模块：
  1. Part 1：1-1-1 极简网络链式法则逐节点手算复现（与动图 02_backprop_flow.gif 完全对应！）
     - 输入 x=2.0, w1=0.5, w2=0.8, y=1.0
     - 前向输出 z1, a1, y_hat, L，反向输出 5 个链式梯度，并与中心差分数值梯度交叉核验！
  2. Part 2：纯 NumPy 手写 2-4-1 多层感知机（前向 + 反向传播），训练 5000 轮
     完美攻克单层感知机无法解决的 XOR 异或问题（4 样本误差 < 0.05，准确率 100%）！
"""

import numpy as np


def print_banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


# ====================================================================
# Part 1：1-1-1 链式法则手算全过程精确复现
# ====================================================================
def part1_chain_rule_hand_trace() -> None:
    print_banner("Part 1：1-1-1 链式法则逐节点数字手算复现（对齐动图 02_backprop_flow）")

    x = 2.0
    w1 = 0.5
    w2 = 0.8
    y = 1.0

    # --- 阶段 1：前向传播 (Forward Pass) ---
    z1 = w1 * x
    a1 = float(sigmoid(np.array(z1)))
    y_hat = w2 * a1
    L = 0.5 * (y_hat - y) ** 2

    print("【阶段 1：前向传播 Forward】")
    print(f"  已知：x = {x:.1f},  w1 = {w1:.1f},  w2 = {w2:.1f},  真实标签 y = {y:.1f}")
    print(f"  1) z1    = w1 * x            = {z1:.6f}  (讲义三位小数: 1.000)")
    print(f"  2) a1    = sigmoid(z1)       = {a1:.6f}  (讲义三位小数: 0.731)")
    print(f"  3) y_hat = w2 * a1           = {y_hat:.6f}  (讲义三位小数: 0.585)")
    print(f"  4) L     = 0.5*(y_hat - y)^2 = {L:.6f}  (讲义三位小数: 0.086)")

    # --- 阶段 2：反向传播 (Backward Pass) ---
    dL_dyhat = y_hat - y                # dL/dy_hat
    dL_dw2 = dL_dyhat * a1              # dL/dw2 = (dL/dy_hat) * (dy_hat/dw2)
    dL_da1 = dL_dyhat * w2              # dL/da1 = (dL/dy_hat) * (dy_hat/da1)
    da1_dz1 = a1 * (1.0 - a1)           # sigmoid'(z1) = a1*(1 - a1) ≈ 0.1966
    dL_dz1 = dL_da1 * da1_dz1           # dL/dz1 = (dL/da1) * (da1/dz1)
    dL_dw1 = dL_dz1 * x                 # dL/dw1 = (dL/dz1) * (dz1/dw1)

    # 同步演示按三位小数手算的结果（与讲义/动图数字完全吻合）
    a1_r = round(a1, 3)                 # 0.731
    yhat_r = round(w2 * a1_r, 3)        # 0.585
    dL_dyhat_r = round(yhat_r - y, 3)   # -0.415
    dL_dw2_r = round(dL_dyhat_r * a1_r, 3)      # -0.303
    dL_da1_r = round(dL_dyhat_r * w2, 3)        # -0.332
    sig_d_r = round(a1_r * (1.0 - a1_r), 3)     # 0.197
    dL_dz1_r = round(dL_da1_r * sig_d_r, 3)     # -0.065
    dL_dw1_r = round(dL_dz1_r * x, 3)           # -0.130

    print("\n【阶段 2：反向传播 Backward（链式法则从右向左传“锅”）】")
    print(f"  1) dL/dy_hat = y_hat - y            = {dL_dyhat:+.6f}  | 三位手算: {dL_dyhat_r:+.3f}")
    print(f"  2) dL/dw2    = (dL/dy_hat) * a1     = {dL_dw2:+.6f}  | 三位手算: {dL_dw2_r:+.3f}")
    print(f"  3) dL/da1    = (dL/dy_hat) * w2     = {dL_da1:+.6f}  | 三位手算: {dL_da1_r:+.3f}")
    print(f"     (局部导数 sigmoid'(z1)=a1(1-a1)  = {da1_dz1:+.6f}  | 三位手算: {sig_d_r:+.3f})")
    print(f"  4) dL/dz1    = (dL/da1) * sig'(z1)  = {dL_dz1:+.6f}  | 三位手算: {dL_dz1_r:+.3f}")
    print(f"  5) dL/dw1    = (dL/dz1) * x         = {dL_dw1:+.6f}  | 三位手算: {dL_dw1_r:+.3f}")

    # 验证与讲义数字吻合
    assert abs(dL_dyhat_r - (-0.415)) < 1e-9
    assert abs(dL_dw2_r - (-0.303)) < 1e-9
    assert abs(dL_da1_r - (-0.332)) < 1e-9
    assert abs(dL_dz1_r - (-0.065)) < 1e-9
    assert abs(dL_dw1_r - (-0.130)) < 1e-9

    # 中心差分数值梯度校验高精度解析梯度
    def loss_fn(w1_v: float, w2_v: float) -> float:
        yh = w2_v * float(sigmoid(np.array(w1_v * x)))
        return 0.5 * (yh - y) ** 2

    eps = 1e-6
    num_dw1 = (loss_fn(w1 + eps, w2) - loss_fn(w1 - eps, w2)) / (2 * eps)
    num_dw2 = (loss_fn(w1, w2 + eps) - loss_fn(w1, w2 - eps)) / (2 * eps)
    err_w1 = abs(dL_dw1 - num_dw1)
    err_w2 = abs(dL_dw2 - num_dw2)
    print("\n【数值梯度交叉核验】")
    print(f"  dL/dw1 解析={dL_dw1:.8f} vs 数值={num_dw1:.8f} (误差={err_w1:.2e})")
    print(f"  dL/dw2 解析={dL_dw2:.8f} vs 数值={num_dw2:.8f} (误差={err_w2:.2e})")
    assert err_w1 < 1e-8 and err_w2 < 1e-8
    print("[验证通过] 链式法则手算全链路与数值梯度 100% 吻合！")


# ====================================================================
# Part 2：纯 NumPy 手写 2-4-1 多层感知机，5000 轮完美攻克 XOR
# ====================================================================
def part2_mlp_xor_from_scratch() -> None:
    print_banner("Part 2：纯 NumPy 手写 2-4-1 MLP 反向传播，5000 轮解决 XOR 异或问题")

    # XOR 真值表（线性不可分经典难题）
    X = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])  # 形状 (4, 1)

    # 固定随机种子，确保每个学生运行都能稳定 100% 复现
    rng = np.random.default_rng(42)
    in_dim, hidden_dim, out_dim = 2, 4, 1

    # Xavier 风格初始化，避免激活函数一开始就进入饱和死区
    W1 = rng.normal(0.0, np.sqrt(2.0 / (in_dim + hidden_dim)), size=(in_dim, hidden_dim))
    b1 = np.zeros((1, hidden_dim))
    W2 = rng.normal(0.0, np.sqrt(2.0 / (hidden_dim + out_dim)), size=(hidden_dim, out_dim))
    b2 = np.zeros((1, out_dim))

    lr = 0.5
    epochs = 5000
    N = X.shape[0]

    print("  网络结构：Input(2) -> Hidden(4, Tanh) -> Output(1, Sigmoid) | 损失：二元交叉熵 BCE")
    for ep in range(1, epochs + 1):
        # 1) 前向传播
        Z1 = X @ W1 + b1              # (4, 4)
        A1 = np.tanh(Z1)              # (4, 4)
        Z2 = A1 @ W2 + b2             # (4, 1)
        A2 = sigmoid(Z2)              # (4, 1) 预测概率 y_hat

        # 计算 BCE 损失
        eps = 1e-12
        loss = float(-np.mean(y * np.log(A2 + eps) + (1.0 - y) * np.log(1.0 - A2 + eps)))

        # 2) 反向传播（矩阵化链式法则，无任何黑盒！）
        dZ2 = (A2 - y) / N            # BCE + Sigmoid 联合梯度：(4, 1)
        dW2 = A1.T @ dZ2              # (4, 1)
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ W2.T              # 梯度回传至隐藏层：(4, 4)
        dZ1 = dA1 * (1.0 - A1**2)     # tanh'(Z1) = 1 - tanh(Z1)^2
        dW1 = X.T @ dZ1               # (2, 4)
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # 3) 梯度下降更新参数
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

        if ep in (1, 100, 500, 1500, 3000, 5000):
            acc = float(np.mean((A2 >= 0.5) == y)) * 100.0
            print(f"    Epoch {ep:4d} | BCE Loss = {loss:.6f} | 准确率 = {acc:5.1f}%")

    # 最终预测评估
    A1_final = np.tanh(X @ W1 + b1)
    preds = sigmoid(A1_final @ W2 + b2)
    abs_errors = np.abs(preds - y)
    acc_final = float(np.mean((preds >= 0.5) == y)) * 100.0

    print("\n【训练完成！XOR 全部 4 个样本预测明细】")
    print("  输入 (x1, x2) | 真实标签 y | 模型预测概率 y_hat | 预测类别 | 绝对误差")
    print("  " + "-" * 68)
    for i in range(N):
        cls = int(preds[i, 0] >= 0.5)
        print(
            f"   ({int(X[i,0])}, {int(X[i,1])})      |     {int(y[i,0])}      |"
            f"      {preds[i,0]:.6f}      |    {cls}     |  {abs_errors[i,0]:.6f}"
        )

    max_err = float(np.max(abs_errors))
    print(f"\n  最大单样本误差 = {max_err:.6f}（目标 < 0.05），总体准确率 = {acc_final:.1f}%")
    assert max_err < 0.05 and acc_final == 100.0
    print("[验证通过] 2-4-1 MLP 通过隐藏层非线性空间折叠，100% 完美攻克 XOR 难题！")


if __name__ == "__main__":
    print("开始运行 Lab 02：多层感知机、链式法则反向传播与 XOR 实验...")
    part1_chain_rule_hand_trace()
    part2_mlp_xor_from_scratch()
    print("\n" + "=" * 72)
    print("  [ALL PASSED] Lab 02 全部 2 项核心验证 100% 通过！")
    print("=" * 72)
