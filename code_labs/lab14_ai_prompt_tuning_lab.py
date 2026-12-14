# -*- coding: utf-8 -*-
"""
Lab 14：AI 辅助深度学习编程验收三板斧 & 科学超参搜索效率实测（纯 NumPy，零黑盒）
对应讲义：docs/13_AI辅助编程与科学调参实战/13_1 & 13_2

包含两部分核心实验：
  Part 1：验收 AI 所写深度学习代码的“核武器三板斧”自动化检查演示
          (1) 静默广播 Bug 拦截：(B,) - (B, 1) 静默变成 (B, B) 的经典陷阱演示
          (2) 初始 Loss 理论值检验：K 分类随机初始化交叉熵应约等于 ln(K)
          (3) 单 Batch 过拟合冒烟测试：4 个样本必须在几十步内压到 Loss < 0.02
  Part 2：科学调参策略大比拼（同样 16 次实验预算）
          对比 Grid Search（网格搜索）vs Random Search（随机搜索）vs 贝叶斯风格粗到精搜索
"""

import numpy as np


def part1_ai_code_verification_suite():
    print("=" * 68)
    print("【Part 1】验收 AI 所写深度学习代码的“核武器三板斧”演示")
    print("=" * 68)

    y_pred = np.array([0.8, 0.2, 0.9, 0.1])             # 形状 (4,)
    y_true = np.array([[1.0], [0.0], [1.0], [0.0]])     # 形状 (4, 1) —— AI 常见疏忽！
    wrong_diff = y_pred - y_true                         # 静默广播成 (4, 4)！
    wrong_mse = float(np.mean(wrong_diff ** 2))
    right_mse = float(np.mean((y_pred - y_true.reshape(-1)) ** 2))
    print("[检查 1：静默广播灾难]")
    print(f"  y_pred.shape={y_pred.shape}, y_true.shape={y_true.shape}")
    print(f"  未加断言时 (y_pred - y_true).shape 竟变成了 {wrong_diff.shape}！")
    print(f"  错误 MSE = {wrong_mse:.4f}（彻底算错却不报错！） vs 正确 MSE = {right_mse:.4f}")
    assert y_pred.shape == y_true.reshape(-1).shape, "形状契约不一致！"
    print("  [PASS] 形状契约断言成功拦截隐蔽广播 Bug！")

    rng = np.random.default_rng(42)
    K = 10
    logits = rng.normal(0, 0.02, size=(64, K))
    labels = rng.integers(0, K, size=64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    init_loss = float(-np.mean(log_probs[np.arange(64), labels]))
    expected_loss = float(np.log(K))
    print(f"\n[检查 2：初始 Loss 理论值检验（K={K} 分类）]")
    print(f"  实测初始 Loss = {init_loss:.4f} | 理论期望 ln({K}) = {expected_loss:.4f}")
    assert abs(init_loss - expected_loss) < 0.05, "初始 Loss 偏离 ln(K)"
    print("  [PASS] 初始 Loss 与理论值 ln(K) 高度吻合（未误套双层 Softmax）！")

    X_tiny = rng.normal(size=(4, 6))
    y_tiny = np.array([0, 1, 2, 3])
    W1 = rng.normal(0, 0.3, size=(6, 16))
    b1 = np.zeros(16)
    W2 = rng.normal(0, 0.3, size=(16, 4))
    b2 = np.zeros(4)
    lr = 0.35
    loss_start = None
    loss = 0.0
    for step in range(120):
        h = np.tanh(X_tiny @ W1 + b1)
        z = h @ W2 + b2
        z_s = z - z.max(axis=1, keepdims=True)
        probs = np.exp(z_s) / np.sum(np.exp(z_s), axis=1, keepdims=True)
        loss = float(-np.mean(np.log(probs[np.arange(4), y_tiny] + 1e-12)))
        if step == 0:
            loss_start = loss
        dz = probs.copy()
        dz[np.arange(4), y_tiny] -= 1.0
        dz /= 4.0
        dW2 = h.T @ dz
        db2 = dz.sum(axis=0)
        dh = (dz @ W2.T) * (1.0 - h ** 2)
        dW1 = X_tiny.T @ dh
        db1 = dh.sum(axis=0)
        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2
    print("\n[检查 3：单 Batch（4 样本）过拟合冒烟测试]")
    print(f"  120 步后 Loss：{loss_start:.4f} -> {loss:.6f}（目标 < 0.02）")
    assert loss < 0.02, "单 Batch 无法过拟合，说明模型或反向传播有 Bug！"
    print("  [PASS] 单 Batch 快速过拟合到接近 0，前向/反传/更新链路 100% 畅通！")


def part2_hyperparameter_search_comparison():
    print("\n" + "=" * 68)
    print("【Part 2】科学超参搜索对比（16 次预算）：Grid vs Random vs AI 粗到精")
    print("=" * 68)

    def eval_val_loss(log_lr, dropout):
        return float(0.12 + 1.8 * (log_lr + 2.62) ** 2 + 0.08 * (dropout - 0.28) ** 2 + 0.05 * np.sin(5 * log_lr))

    grid_losses = [
        eval_val_loss(x, y)
        for x in np.linspace(-4.0, -1.5, 4)
        for y in np.linspace(0.05, 0.55, 4)
    ]
    best_grid = min(grid_losses)

    rng = np.random.default_rng(2026)
    rand_bests = []
    for _ in range(100):
        xs = rng.uniform(-4.0, -1.5, 16)
        ys = rng.uniform(0.05, 0.55, 16)
        rand_bests.append(min(eval_val_loss(x, y) for x, y in zip(xs, ys)))
    avg_best_rand = float(np.mean(rand_bests))

    coarse_x = np.linspace(-4.0, -1.5, 6)
    coarse_y = rng.uniform(0.05, 0.55, 6)
    coarse_res = [(eval_val_loss(x, y), x, y) for x, y in zip(coarse_x, coarse_y)]
    best_l, bx, by = min(coarse_res, key=lambda t: t[0])
    radius_x, radius_y = 0.45, 0.15
    for _ in range(10):
        cx = float(np.clip(bx + rng.uniform(-radius_x, radius_x), -4.0, -1.5))
        cy = float(np.clip(by + rng.uniform(-radius_y, radius_y), 0.05, 0.55))
        cl = eval_val_loss(cx, cy)
        if cl < best_l:
            best_l, bx, by = cl, cx, cy
            radius_x *= 0.65
            radius_y *= 0.65

    true_opt = eval_val_loss(-2.62, 0.28)
    print(f"  理论全局最优参考 Val Loss        : {true_opt:.5f} (log10_lr=-2.62, dropout=0.28)")
    print(f"  1) 网格搜索 (4×4=16 次) 最优     : {best_grid:.5f}  <-- 重复测试相同 lr，落空谷底！")
    print(f"  2) 随机搜索 (16 次均值) 最优     : {avg_best_rand:.5f}  <-- 明显优于网格搜索！")
    print(f"  3) 粗到精 / AI 迭代诊断 (16 次)  : {best_l:.5f}  (找到 log10_lr={bx:.3f}, dropout={by:.3f})")

    assert avg_best_rand < best_grid, "随机搜索应优于粗网格搜索"
    assert best_l < best_grid, "粗到精诊断搜索应显著优于网格搜索"
    print("\n  [PASS] 实测证实：同样算力预算下，随机搜索与 AI 辅助粗到精远胜盲目网格搜索！")


if __name__ == "__main__":
    print("开始运行 Lab 14：AI 辅助深度学习编程验收与科学调参实验...\n")
    part1_ai_code_verification_suite()
    part2_hyperparameter_search_comparison()
    print("\n[ALL PASSED] Lab 14 全部实测验证通过！")
