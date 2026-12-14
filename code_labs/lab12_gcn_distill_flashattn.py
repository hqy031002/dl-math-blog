# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 12：GCN 过平滑、知识蒸馏与 FlashAttention
文件名：code_labs/lab12_gcn_distill_flashattn.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本实验包含 3 个核心验证模块：
  1. Part 1：对称归一化 GCN（D̃^{-1/2} Ã D̃^{-1/2} X W）纯 NumPy 前向
     + 6 节点图 20 层连乘“过平滑（Over-smoothing）”震撼实验
     （平均两两节点余弦相似度从 < 0.5 坍缩至 > 0.999！）
  2. Part 2：知识蒸馏软标签 KL 损失与 T² 梯度量级补偿验证
     （高温下未补偿梯度按 1/T² 塌陷，乘以 T² 后精确稳定在同一数量级）
  3. Part 3：FlashAttention 核心机制 —— 分块 Online Softmax 纯 NumPy 实现
     （N=64 切分为 4 块×16，在线维护 (m_i, l_i, O_i)，与全局标准注意力
     对比最大绝对误差 < 1e-12！）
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
# Part 1：对称归一化 GCN 前向 + 20 层过平滑（Over-smoothing）实验
# ====================================================================
def part1_gcn_and_oversmoothing() -> None:
    print_banner("Part 1：对称归一化 GCN 前向 + 6 节点 20 层过平滑坍缩实验")

    # 构造 6 节点连通无向图：社区 A={0,1,2}、社区 B={3,4,5}，由两座桥边 (2,3) 与 (1,4) 相连
    num_nodes = 6
    edges = [
        (0, 1), (1, 2), (0, 2),  # 社区 A 三角形
        (3, 4), (4, 5), (3, 5),  # 社区 B 三角形
        (2, 3), (1, 4),          # 跨社区桥边
    ]
    A = np.zeros((num_nodes, num_nodes), dtype=float)
    for u, v in edges:
        A[u, v] = 1.0
        A[v, u] = 1.0

    # 步骤 1：加自环 Ã = A + I，计算度矩阵 D̃ 与对称归一化传播矩阵 Â = D̃^{-1/2} Ã D̃^{-1/2}
    A_tilde = A + np.eye(num_nodes)
    deg_tilde = np.sum(A_tilde, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(deg_tilde))
    A_hat = d_inv_sqrt @ A_tilde @ d_inv_sqrt

    # 检验对称归一化矩阵的谱性质：最大特征值严格为 1.0，对应特征向量 ∝ sqrt(D̃)·1
    eigvals = np.sort(np.linalg.eigvalsh(A_hat))[::-1]
    assert abs(eigvals[0] - 1.0) < 1e-12, f"最大特征值应为 1.0，实测 {eigvals[0]}"

    # 单层 GCN 前向演示：H^(1) = ReLU(Â X W)
    rng = np.random.default_rng(42)
    X0 = rng.normal(0.0, 1.0, size=(num_nodes, 8))
    # 确保各节点初始特征方向彼此差异明显（平均两两余弦相似度 < 0.5）
    X0 = X0 - X0.mean(axis=0, keepdims=True)
    # 加入轻微全局正分量确保传播极限非零（真实图特征一般非严格与 sqrt(D̃)·1 正交）
    X0 += np.array([0.4, -0.3, 0.25, 0.35, -0.2, 0.3, -0.25, 0.2])

    W_demo = rng.normal(0.0, np.sqrt(2.0 / 8.0), size=(8, 4))
    H_gcn_1 = np.maximum(0.0, A_hat @ X0 @ W_demo)

    print("【1.1 对称归一化 GCN 单层前向传播】")
    print(f"  节点数 N = {num_nodes}，含自环度数 D̃ = {deg_tilde.astype(int).tolist()}")
    print(f"  传播矩阵 Â 特征值谱   = {np.round(eigvals, 4)}  (最大特征值精确 = 1.0000)")
    print(f"  单层 GCN 输出形状     = {H_gcn_1.shape}（ReLU(D̃^-1/2 Ã D̃^-1/2 X W) 完成）")

    # 辅助函数：计算全部 C(N,2) 对不同节点之间的平均余弦相似度
    def mean_pairwise_cosine(H: np.ndarray) -> float:
        norms = np.linalg.norm(H, axis=1, keepdims=True) + 1e-15
        Hn = H / norms
        cos_mat = Hn @ Hn.T
        triu_idx = np.triu_indices(H.shape[0], k=1)
        return float(np.mean(cos_mat[triu_idx]))

    print("\n【1.2 过平滑（Over-smoothing）震撼实验：20 层图卷积重复平滑】")
    print(f"  {'传播层数 L':^10s} | {'平均两两节点余弦相似度':^22s} | {'节点区分度直观状态':^24s}")
    print("  " + "-" * 64)

    H = X0.copy()
    cos_init = mean_pairwise_cosine(H)
    for layer in range(0, 21):
        cos_val = mean_pairwise_cosine(H)
        if layer in (0, 1, 2, 4, 6, 10, 15, 20):
            if cos_val < 0.5:
                tag = "各节点个性鲜明"
            elif cos_val < 0.95:
                tag = "社区内部开始同质化"
            elif cos_val < 0.999:
                tag = "全图严重趋同"
            else:
                tag = "彻底坍缩为同一方向！"
            print(f"  Layer {layer:2d}   | {cos_val:22.8f} | {tag}")
        if layer < 20:
            H = A_hat @ H

    cos_final = mean_pairwise_cosine(H)
    assert cos_init < 0.5, f"初始节点余弦相似度应 < 0.5，实测 {cos_init}"
    assert cos_final > 0.999, f"20 层后未出现过平滑坍缩（需 > 0.999），实测 {cos_final}"
    print(f"\n  [验证通过] 平均两两节点余弦相似度从初始 {cos_init:.4f} (< 0.5) 暴涨坍缩至 {cos_final:.8f} (> 0.999)！")
    print("             这就是为什么经典 GCN 通常只叠 2~3 层，否则必须引入残差连接或 DropEdge。")


# ====================================================================
# Part 2：知识蒸馏软标签 KL 损失与 T² 梯度量级补偿验证
# ====================================================================
def part2_knowledge_distillation_t2() -> None:
    print_banner("Part 2：知识蒸馏 —— 软标签 KL 损失与 T² 梯度量级补偿验证")

    def softmax_temp(logits: np.ndarray, T: float) -> np.ndarray:
        z = logits / T
        z = z - np.max(z)
        e = np.exp(z)
        return e / np.sum(e)

    def kd_kl_loss(z_s: np.ndarray, z_t: np.ndarray, T: float) -> float:
        p_t = softmax_temp(z_t, T)
        q_s = softmax_temp(z_s, T)
        return float(np.sum(p_t * np.log((p_t + 1e-15) / (q_s + 1e-15))))

    z_teacher = np.array([4.2, 1.8, -0.5, -1.9, -2.6], dtype=float)
    z_student = np.array([1.1, 2.4,  0.3, -0.8, -1.5], dtype=float)
    K = len(z_teacher)

    # 理论高温极限（T -> ∞）：T² · ∇_{z_S} KL(p_T || q_T) -> (1/K) * [(z_S - mean(z_S)) - (z_T - mean(z_T))]
    zs_c = z_student - np.mean(z_student)
    zt_c = z_teacher - np.mean(z_teacher)
    high_t_limit_grad = (zs_c - zt_c) / K
    high_t_limit_norm = float(np.linalg.norm(high_t_limit_grad))

    # 先用数值中心差分检验解析梯度公式 d(KL)/dz_S = (1/T) * (q_T - p_T) 的绝对正确性
    h = 1e-6
    T_check = 4.0
    grad_ana_check = (softmax_temp(z_student, T_check) - softmax_temp(z_teacher, T_check)) / T_check
    grad_num_check = np.zeros_like(z_student)
    for i in range(K):
        zp, zm = z_student.copy(), z_student.copy()
        zp[i] += h
        zm[i] -= h
        grad_num_check[i] = (kd_kl_loss(zp, z_teacher, T_check) - kd_kl_loss(zm, z_teacher, T_check)) / (2.0 * h)
    diff_err = float(np.max(np.abs(grad_ana_check - grad_num_check)))
    assert diff_err < 1e-7, f"蒸馏梯度公式与中心差分不符：{diff_err}"

    print(f"  解析梯度 dKL/dz_S = (q_T - p_T)/T 与数值中心差分最大误差 = {diff_err:.3e}")
    print(f"  高温理论极限梯度范数 ||(z_S° - z_T°)/K||₂               = {high_t_limit_norm:.6f}\n")
    print(f"  {'温度 T':^8s} | {'软标签 KL 损失':^14s} | {'未补偿 ||∇KL||₂':^16s} | {'T² 补偿 ||∇(T²·KL)||₂':^22s} | {'与高温极限比值':^14s}")
    print("  " + "-" * 84)

    raw_norms = {}
    comp_norms = {}
    for T in [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]:
        loss_kl = kd_kl_loss(z_student, z_teacher, T)
        p_t = softmax_temp(z_teacher, T)
        q_s = softmax_temp(z_student, T)
        g_raw = (q_s - p_t) / T
        g_comp = (T**2) * g_raw  # 等价于 T * (q_s - p_t)

        n_raw = float(np.linalg.norm(g_raw))
        n_comp = float(np.linalg.norm(g_comp))
        raw_norms[T] = n_raw
        comp_norms[T] = n_comp
        ratio = n_comp / high_t_limit_norm

        print(f"  T = {T:4.1f} | {loss_kl:14.8f} | {n_raw:16.8f} | {n_comp:22.8f} | {ratio:13.4f}x")

    # 断言：未补偿梯度从 T=1 到 T=64 萎缩超过 2000 倍；而 T² 补偿后稳定收敛到高温极限
    shrink_factor = raw_norms[1.0] / raw_norms[64.0]
    rel_err_t64 = abs(comp_norms[64.0] - high_t_limit_norm) / high_t_limit_norm
    assert shrink_factor > 2000.0, f"未补偿梯度衰减幅度不足：{shrink_factor}"
    assert rel_err_t64 < 0.03, f"T=64 时补偿后梯度未收敛到高温极限：rel_err={rel_err_t64}"
    print(f"\n  [验证通过] T=1 -> T=64 时未补偿梯度暴跌 {shrink_factor:.1f} 倍；")
    print(f"             乘以 T² 后梯度范数稳稳收敛到高温极限（相对误差仅 {rel_err_t64 * 100:.2f}%）！")


# ====================================================================
# Part 3：FlashAttention 核心机制 —— 分块 Online Softmax 纯 NumPy 实现
# ====================================================================
def part3_flashattention_online_softmax() -> None:
    print_banner("Part 3：FlashAttention 核心 —— 分块 Online Softmax 无损等价（误差 < 1e-12）")

    rng = np.random.default_rng(2026)
    N = 64         # 序列长度
    d = 16         # 每个注意力头的特征维度
    num_blocks = 4
    B = N // num_blocks  # 块大小 = 16

    Q = rng.normal(0.0, 1.0, size=(N, d))
    K = rng.normal(0.0, 1.0, size=(N, d))
    V = rng.normal(0.0, 1.0, size=(N, d))
    scale = 1.0 / np.sqrt(d)

    # --- 基准方法：标准一次性全局注意力（需在 HBM 物化完整 N×N 矩阵） ---
    S_full = (Q @ K.T) * scale
    S_shift = S_full - np.max(S_full, axis=1, keepdims=True)
    P_full = np.exp(S_shift)
    P_full /= np.sum(P_full, axis=1, keepdims=True)
    O_standard = P_full @ V

    # --- FlashAttention 分块算法：将 N=64 切成 4 块×16，绝不构造 64×64 全局矩阵 ---
    O_flash = np.zeros((N, d), dtype=float)
    max_sram_tile_elems = 0

    for i in range(num_blocks):
        q_start, q_end = i * B, (i + 1) * B
        Q_i = Q[q_start:q_end]  # (B, d)

        # 片上 SRAM 在线维护三元组状态 (m_i, l_i, O_i)
        m_i = np.full((B, 1), -np.inf, dtype=float)
        l_i = np.zeros((B, 1), dtype=float)
        O_i = np.zeros((B, d), dtype=float)

        for j in range(num_blocks):
            k_start, k_end = j * B, (j + 1) * B
            K_j = K[k_start:k_end]  # (B, d)
            V_j = V[k_start:k_end]  # (B, d)

            # 仅在 SRAM 中计算当前 16×16 小块的注意力打分
            S_ij = (Q_i @ K_j.T) * scale
            max_sram_tile_elems = max(max_sram_tile_elems, S_ij.size)

            # Online Softmax 核心递推：动态发现新的行最大值并重标定旧统计量
            m_ij = np.max(S_ij, axis=1, keepdims=True)
            m_new = np.maximum(m_i, m_ij)

            alpha = np.exp(m_i - m_new)     # 旧累积值的修正缩放因子（第 0 块自动为 0）
            P_tilde = np.exp(S_ij - m_new)  # 当前块的未归一化指数权重

            l_new = alpha * l_i + np.sum(P_tilde, axis=1, keepdims=True)
            O_new = alpha * O_i + P_tilde @ V_j

            m_i, l_i, O_i = m_new, l_new, O_new

        # 全部 4 个 K/V 块扫描完毕后，统一除以精确的全局归一化分母 l_i
        O_flash[q_start:q_end] = O_i / l_i

    max_abs_err = float(np.max(np.abs(O_flash - O_standard)))
    mean_abs_err = float(np.mean(np.abs(O_flash - O_standard)))

    print(f"  序列长度 N = {N}, 头维度 d = {d}, 切分为 {num_blocks} 块（块大小 B = {B}）")
    print(f"  标准全局注意力需物化权重矩阵大小 ：{N}×{N} = {N * N} 个浮点数（O(N²) HBM 峰值）")
    print(f"  FlashAttention 单次 SRAM 块大小  ：{B}×{B} = {max_sram_tile_elems} 个浮点数（显存峰值降低 {(N * N) // max_sram_tile_elems} 倍！）")
    print(f"  与标准全局注意力最大绝对误差     = {max_abs_err:.3e}")
    print(f"  与标准全局注意力平均绝对误差     = {mean_abs_err:.3e}")

    assert max_abs_err < 1e-12, f"FlashAttention 分块结果与标准注意力偏差过大：{max_abs_err}"
    print("\n  [验证通过] 分块 Online Softmax 绝非近似，而是与全局注意力在数学上 100% 精确等价（误差 < 1e-12）！")


if __name__ == "__main__":
    print("==========================================================================")
    print("  《深度学习从直觉到数学推导》Lab 12：GCN / 知识蒸馏 / FlashAttention")
    print("==========================================================================")
    part1_gcn_and_oversmoothing()
    part2_knowledge_distillation_t2()
    part3_flashattention_online_softmax()
    print("\n" + "=" * 74)
    print("  Lab 12 全部 3 个模块数值验证通过！从图谱理论、蒸馏压缩到系统级算子融合。")
    print("=" * 74)
