# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 00：数学直觉与前置准备验证
文件名：code_labs/lab00_math_verify.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本实验包含 3 个核心验证模块：
  1. 微积分：数值差分梯度 vs 解析梯度精确对比验证（误差 < 1e-7）
  2. 线性代数：2×2 矩阵空间变换（面积缩放=行列式）与点积/余弦相似度
  3. 概率与信息论：抛硬币极大似然估计（MLE）曲线 + 恒等式 H(p,q)=H(p)+D_KL(p||q)
"""

import numpy as np


def print_banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


# ====================================================================
# Part 1：数值差分梯度 vs 解析梯度精确对比验证
# ====================================================================
def part1_numerical_vs_analytical_gradient() -> None:
    print_banner("Part 1：微积分验证 —— 数值差分梯度 vs 解析梯度（误差 < 1e-7）")

    # 选用第 0 章动图同款二维二次型：f(w1, w2) = 0.4*w1^2 + 1.5*w2^2 + 0.35*w1*w2
    def f_quad(w: np.ndarray) -> float:
        w1, w2 = w[0], w[1]
        return float(0.4 * w1**2 + 1.5 * w2**2 + 0.35 * w1 * w2)

    def grad_quad_analytical(w: np.ndarray) -> np.ndarray:
        w1, w2 = w[0], w[1]
        return np.array([0.8 * w1 + 0.35 * w2, 3.0 * w2 + 0.35 * w1], dtype=float)

    # 再测试一个非线性复合函数：g(x) = sum(sin(x^2) + exp(-0.5 * x))
    def g_nonlinear(x: np.ndarray) -> float:
        return float(np.sum(np.sin(x**2) + np.exp(-0.5 * x)))

    def grad_nonlinear_analytical(x: np.ndarray) -> np.ndarray:
        return 2.0 * x * np.cos(x**2) - 0.5 * np.exp(-0.5 * x)

    def numerical_gradient(func, x: np.ndarray, h: float = 1e-6) -> np.ndarray:
        """
        中心差分公式：df/dx_i ≈ [f(x + h*e_i) - f(x - h*e_i)] / (2h)
        相比前向差分 O(h)，中心差分截断误差为 O(h^2)，极其精确！
        """
        grad = np.zeros_like(x, dtype=float)
        for i in range(len(x)):
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[i] += h
            x_minus[i] -= h
            grad[i] = (func(x_plus) - func(x_minus)) / (2.0 * h)
        return grad

    # 1) 测试二次型函数
    w0 = np.array([-2.6, 1.5], dtype=float)
    g_ana_1 = grad_quad_analytical(w0)
    g_num_1 = numerical_gradient(f_quad, w0)
    err_1 = float(np.max(np.abs(g_ana_1 - g_num_1)))

    print("【测试 1】二维山谷函数 f(w1, w2) = 0.4*w1^2 + 1.5*w2^2 + 0.35*w1*w2")
    print(f"  测试点 w        = {w0}")
    print(f"  函数值 f(w)     = {f_quad(w0):.6f}")
    print(f"  解析梯度        = {np.round(g_ana_1, 10)}")
    print(f"  中心差分梯度    = {np.round(g_num_1, 10)}")
    print(f"  最大绝对误差    = {err_1:.3e}")
    assert err_1 < 1e-7, f"二次型梯度校验失败！误差={err_1}"

    # 2) 测试非线性复合函数
    x0 = np.array([0.7, -1.2, 2.1], dtype=float)
    g_ana_2 = grad_nonlinear_analytical(x0)
    g_num_2 = numerical_gradient(g_nonlinear, x0)
    err_2 = float(np.max(np.abs(g_ana_2 - g_num_2)))

    print("\n【测试 2】非线性函数 g(x) = sum(sin(x^2) + exp(-0.5*x))")
    print(f"  测试点 x        = {x0}")
    print(f"  解析梯度        = {np.round(g_ana_2, 10)}")
    print(f"  中心差分梯度    = {np.round(g_num_2, 10)}")
    print(f"  最大绝对误差    = {err_2:.3e}")
    assert err_2 < 1e-7, f"非线性函数梯度校验失败！误差={err_2}"

    print("\n[验证通过] 数值差分与解析求导完全吻合（误差均远小于 1e-7）！")
    print("  -> 提示：今后手写任何神经网络反向传播，都可用这 6 行中心差分代码做梯度检查！")


# ====================================================================
# Part 2：2×2 矩阵变换几何直觉 + 点积与余弦相似度
# ====================================================================
def part2_matrix_transform_and_cosine() -> None:
    print_banner("Part 2：线性代数 —— 2×2 矩阵空间变换与点积余弦相似度")

    # 与第 0 章动图 00_matrix_transform.gif 完全一致的矩阵
    A = np.array([
        [1.4, -0.7],
        [0.5,  1.1],
    ], dtype=float)

    e1 = np.array([1.0, 0.0])  # 原 X 轴基向量 i_hat
    e2 = np.array([0.0, 1.0])  # 原 Y 轴基向量 j_hat
    v = np.array([1.2, 0.8])   # 任意向量 v = 1.2*i_hat + 0.8*j_hat

    Ae1 = A @ e1
    Ae2 = A @ e2
    Av = A @ v
    Av_lincomb = 1.2 * Ae1 + 0.8 * Ae2
    det_A = float(np.linalg.det(A))
    # 平行四边形面积 = |Ae1_x * Ae2_y - Ae1_y * Ae2_x|
    area_parallelogram = abs(Ae1[0] * Ae2[1] - Ae1[1] * Ae2[0])

    print("【2×2 矩阵变换】A =")
    print(A)
    print(f"  基向量 i_hat=(1,0) 变换后 -> A @ i_hat = {Ae1}  (正是矩阵的第 1 列！)")
    print(f"  基向量 j_hat=(0,1) 变换后 -> A @ j_hat = {Ae2}  (正是矩阵的第 2 列！)")
    print(f"  向量 v=(1.2, 0.8)  直接相乘 A @ v      = {np.round(Av, 6)}")
    print(f"  线性组合 1.2*(A@i) + 0.8*(A@j)         = {np.round(Av_lincomb, 6)}")
    assert np.allclose(Av, Av_lincomb, atol=1e-12)

    print(f"  行列式 det(A) = {det_A:.4f}，变换后单位正方形面积 = {area_parallelogram:.4f}")
    assert abs(abs(det_A) - area_parallelogram) < 1e-12
    print("  -> 直觉结论：矩阵乘法 = 把网格按列向量拉伸旋转，|det(A)| 就是空间面积缩放倍数！")

    # 点积与余弦相似度：模拟 4 维简易“词向量”
    # 维度直觉：[动物性, 宠物性, 科技性, 机械性]
    embeddings = {
        "小猫": np.array([0.95, 0.90, 0.05, 0.02]),
        "小狗": np.array([0.92, 0.95, 0.04, 0.03]),
        "火箭": np.array([0.02, 0.01, 0.96, 0.94]),
        "石头": np.array([-0.10, -0.20, 0.00, 0.10]),
    }

    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    print("\n【点积与余弦相似度】衡量高维空间中两个向量的方向一致度：")
    pairs = [("小猫", "小狗"), ("小猫", "火箭"), ("小猫", "石头")]
    for w1, w2 in pairs:
        v1, v2 = embeddings[w1], embeddings[w2]
        dot_val = float(np.dot(v1, v2))
        cos_val = cosine_similarity(v1, v2)
        angle_deg = float(np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))))
        print(f"  <{w1}, {w2}> : 点积 = {dot_val:+.4f} | 余弦相似度 = {cos_val:+.4f} | 夹角 = {angle_deg:5.1f}°")

    sim_cat_dog = cosine_similarity(embeddings["小猫"], embeddings["小狗"])
    sim_cat_rocket = cosine_similarity(embeddings["小猫"], embeddings["火箭"])
    assert sim_cat_dog > 0.99 and sim_cat_rocket < 0.15
    print("[验证通过] 语义相近的“小猫/小狗”余弦相似度接近 1，无关词接近 0（正交）！")


# ====================================================================
# Part 3：抛硬币极大似然估计（MLE）+ 信息熵 / 交叉熵 / KL 散度恒等式
# ====================================================================
def part3_mle_and_information_theory() -> None:
    print_banner("Part 3：概率与信息论 —— 抛硬币 MLE 与交叉熵恒等式验证")

    # 1) 抛硬币 10 次，观察到 7 次正面（k=7, n=10）
    n, k = 10, 7
    p_grid = np.linspace(0.05, 0.95, 19)  # 步长 0.05
    # 对数似然（忽略常数组合项 C(n,k)）：ell(p) = k*ln(p) + (n-k)*ln(1-p)
    log_lik = k * np.log(p_grid) + (n - k) * np.log(1.0 - p_grid)
    best_idx = int(np.argmax(log_lik))
    p_mle_grid = float(p_grid[best_idx])
    p_mle_analytic = k / n

    print(f"【极大似然估计 MLE】抛硬币 n={n} 次，观测到 k={k} 次正面：")
    print("  候选概率 p  |  对数似然 log L(p)  |  ASCII 曲线")
    print("  " + "-" * 56)
    min_ll, max_ll = float(np.min(log_lik)), float(np.max(log_lik))
    for p_val, ll in zip(p_grid, log_lik):
        bar_len = int(round(28 * (ll - min_ll) / (max_ll - min_ll + 1e-12)))
        mark = "  <-- 最高峰 (MLE!)" if abs(p_val - p_mle_grid) < 1e-9 else ""
        print(f"    p = {p_val:4.2f}  |     {ll:8.4f}      | {'#' * bar_len}{mark}")

    print(f"\n  网格搜索最优 p_MLE = {p_mle_grid:.2f}，解析求导最优 k/n = {p_mle_analytic:.2f}")
    assert abs(p_mle_grid - p_mle_analytic) < 1e-12

    # 2) 信息熵 H(p)、交叉熵 H(p, q)、KL 散度 D_KL(p || q)
    # 使用自然对数（单位：nat），同时展示以 2 为底（单位：bit）
    def entropy(p: np.ndarray, base: float = np.e) -> float:
        return float(-np.sum(p * np.log(p)) / np.log(base))

    def cross_entropy(p: np.ndarray, q: np.ndarray, base: float = np.e) -> float:
        return float(-np.sum(p * np.log(q)) / np.log(base))

    def kl_divergence(p: np.ndarray, q: np.ndarray, base: float = np.e) -> float:
        return float(np.sum(p * np.log(p / q)) / np.log(base))

    # 真实分布 p（比如 3 分类天气：晴/阴/雨）与两个预测分布 q_good, q_bad
    p = np.array([0.70, 0.20, 0.10])
    q_good = np.array([0.65, 0.25, 0.10])
    q_bad = np.array([0.20, 0.30, 0.50])

    print("\n【信息论核心恒等式】验证 H(p, q) = H(p) + D_KL(p || q)（自然对数 nat）：")
    for name, q in [("较准预测 q_good", q_good), ("离谱预测 q_bad ", q_bad), ("完美预测 q == p", p)]:
        H_p = entropy(p)
        H_pq = cross_entropy(p, q)
        D_kl = kl_divergence(p, q)
        diff = abs(H_pq - (H_p + D_kl))
        print(
            f"  {name} {q} -> "
            f"H(p)={H_p:.6f}, D_KL={D_kl:.6f}, H(p)+D_KL={H_p + D_kl:.6f}, H(p,q)={H_pq:.6f} (误差={diff:.1e})"
        )
        assert diff < 1e-12, "交叉熵恒等式验证失败！"
        assert D_kl >= -1e-15, "KL 散度必须非负！"

    # 额外验证 KL 散度的不对称性：D_KL(p || q) != D_KL(q || p)
    kl_pq = kl_divergence(p, q_bad)
    kl_qp = kl_divergence(q_bad, p)
    print(f"\n【KL 散度不对称性】D_KL(p || q_bad) = {kl_pq:.6f}  !=  D_KL(q_bad || p) = {kl_qp:.6f}")
    assert abs(kl_pq - kl_qp) > 1e-3
    print("[验证通过] 因为真实分布的熵 H(p) 是常数，最小化交叉熵 Loss 等价于最小化 KL 散度！")


if __name__ == "__main__":
    print("开始运行 Lab 00：深度学习数学直觉与前置准备验证...")
    part1_numerical_vs_analytical_gradient()
    part2_matrix_transform_and_cosine()
    part3_mle_and_information_theory()
    print("\n" + "=" * 72)
    print("  [ALL PASSED] Lab 00 全部 3 项数学验证 100% 通过！")
    print("=" * 72)
