# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 06：Transformer 核心 —— 注意力、多头与位置编码
文件名：code_labs/lab06_transformer_attention.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本实验包含 3 个核心模块：
  1. Part 1：蒙特卡洛实验（d_k = 4, 64, 512）严格数值验证为什么必须除以 sqrt(d_k)：
     点积方差 = d_k -> 不缩放会导致 Softmax 严重饱和；除以 sqrt(d_k) 后方差恢复为 1！
  2. Part 2：纯 NumPy 手写缩放点积自注意力（带 3 词 × 2 维微型手算核对）+ 因果掩码
     （上三角填 -1e9，严格验证未来位置注意力权重 = 0.0000）
  3. Part 3：纯 NumPy 手写 Multi-Head Attention 与正弦/余弦位置编码 PE(pos, i)
"""

import numpy as np


def print_banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """数值稳定版 Softmax（减去最大值防止 exp 溢出）"""
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


# ====================================================================
# Part 1：蒙特卡洛严格验证点积方差 = d_k 与 1/sqrt(d_k) 缩放奇迹
# ====================================================================
def part1_verify_sqrt_dk_scaling() -> None:
    print_banner("Part 1：蒙特卡洛验证 —— 点积方差 = d_k，除以 sqrt(d_k) 防止 Softmax 饱和")

    rng = np.random.default_rng(2026)
    n_samples = 30000
    n_keys = 8  # 每个 Query 对 8 个 Key 做 Softmax 观察饱和程度

    print("  理论推导：若 q_i, k_i 独立 ~ N(0, 1)，则 Var(q·k) = sum_{i=1}^{d_k} 1 = d_k，")
    print("            故 Var(q·k / sqrt(d_k)) = d_k / d_k = 1.0！\n")
    print("  维度 d_k | 未缩放 Var(q·k) | 缩放后 Var | 未缩放 Softmax 最大权重 | 缩放后最大权重")
    print("  " + "-" * 80)

    for d_k in [4, 64, 512]:
        Q = rng.normal(0.0, 1.0, size=(n_samples, d_k))
        K = rng.normal(0.0, 1.0, size=(n_samples, d_k))
        dots = np.sum(Q * K, axis=-1)
        scaled_dots = dots / np.sqrt(d_k)

        var_raw = float(np.var(dots))
        var_scaled = float(np.var(scaled_dots))

        # 再模拟 2000 组 (1 Query vs 8 Keys) 看 Softmax 的最大概率（越接近 1 说明越饱和、梯度越消失！）
        q_s = rng.normal(0.0, 1.0, size=(2000, 1, d_k))
        k_s = rng.normal(0.0, 1.0, size=(2000, n_keys, d_k))
        scores_raw = np.sum(q_s * k_s, axis=-1)          # (2000, 8)
        scores_scl = scores_raw / np.sqrt(d_k)

        max_prob_raw = float(np.mean(np.max(softmax(scores_raw, axis=-1), axis=-1)))
        max_prob_scl = float(np.mean(np.max(softmax(scores_scl, axis=-1), axis=-1)))

        print(
            f"   d_k={d_k:3d} |   {var_raw:10.3f}    |   {var_scaled:6.4f}   |"
            f"        {max_prob_raw:8.4f}         |     {max_prob_scl:8.4f}"
        )

        # 严格校验经验方差与理论值误差 < 5%
        assert abs(var_raw - d_k) / d_k < 0.05, f"未缩放方差偏离 d_k: {var_raw} vs {d_k}"
        assert abs(var_scaled - 1.0) < 0.05, f"缩放后方差偏离 1.0: {var_scaled}"
        if d_k == 512:
            assert max_prob_raw > 0.95, "d_k=512 未缩放时 Softmax 应高度饱和接近 1"
            assert max_prob_scl < 0.50, "缩放后 Softmax 分布应保持温和健康"

    print("\n[验证通过] d_k=512 不缩放时 Softmax 几乎变成 one-hot（最大权重>0.95，梯度归零），")
    print("           除以 sqrt(d_k) 后无论维度多大，方差始终稳如泰山 = 1.0！")


# ====================================================================
# Part 2：纯 NumPy 手写缩放点积自注意力（3 词×2 维核对）+ 因果掩码
# ====================================================================
def scaled_dot_product_attention(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray | None = None
):
    """
    核心公式：Attention(Q, K, V) = Softmax( (Q @ K^T) / sqrt(d_k) + mask ) @ V
    """
    d_k = Q.shape[-1]
    scores = (Q @ np.swapaxes(K, -1, -2)) / np.sqrt(d_k)
    if mask is not None:
        scores = scores + mask
    weights = softmax(scores, axis=-1)
    output = weights @ V
    return output, weights, scores


def part2_self_attention_and_causal_mask() -> None:
    print_banner("Part 2：缩放点积自注意力（3 词×2 维手算核对）+ 因果掩码验证")

    # 3 个词（例如：“猫”、“追”、“鼠”），每个词用简洁的 2 维向量表示
    Q = np.array([
        [1.0, 0.0],   # 词 0
        [0.0, 1.0],   # 词 1
        [1.0, 1.0],   # 词 2
    ])
    K = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])
    V = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ])

    out_bi, w_bi, scores_bi = scaled_dot_product_attention(Q, K, V, mask=None)

    print("【双向自注意力（Encoder 模式，无掩码）】3 词 × 2 维手算核对：")
    print("  1) 原始点积 Q @ K^T =")
    print(np.round(Q @ K.T, 4))
    print(f"  2) 缩放分数 (Q @ K^T) / sqrt(2) =")
    print(np.round(scores_bi, 4))
    print("  3) 注意力权重矩阵 Softmax(scores)（每行和必须为 1.0）：")
    print(np.round(w_bi, 4))
    print("  4) 加权聚合输出 Output = Weights @ V =")
    print(np.round(out_bi, 4))

    # 校验词 0 行的精确手算结果：scores[0] = [1, 0, 1]/sqrt(2)
    expected_row0 = softmax(np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0))
    assert np.allclose(w_bi[0], expected_row0, atol=1e-12)
    assert np.allclose(np.sum(w_bi, axis=-1), np.ones(3), atol=1e-12)

    # --- 加入因果掩码（GPT Decoder 模式：上三角 j > i 填 -1e9，禁止偷看未来词！）---
    seq_len = Q.shape[0]
    causal_mask = np.triu(np.full((seq_len, seq_len), -1e9), k=1)
    out_causal, w_causal, _ = scaled_dot_product_attention(Q, K, V, mask=causal_mask)

    print("\n【因果自注意力（GPT Decoder 模式，上三角填 -1e9 遮蔽未来词）】")
    print("  因果掩码矩阵 Mask =")
    print(causal_mask)
    print("  掩码后注意力权重矩阵（严格下三角，未来位置全为 0.0000！）：")
    for r in range(seq_len):
        row_str = "  ".join(f"{val:6.4f}" for val in w_causal[r])
        print(f"    词 {r} 关注分布: [ {row_str} ]  (行和 = {np.sum(w_causal[r]):.4f})")
    print("  掩码后输出 Output =")
    print(np.round(out_causal, 4))

    # 严格验证上三角未来位置权重全为 0（< 1e-8）且词 0 只能 100% 关注自己
    upper_vals = w_causal[np.triu_indices(seq_len, k=1)]
    assert np.all(upper_vals < 1e-8), f"因果掩码泄露了未来信息！上三角值={upper_vals}"
    assert abs(w_causal[0, 0] - 1.0) < 1e-12
    assert np.allclose(np.sum(w_causal, axis=-1), np.ones(seq_len), atol=1e-12)
    print("\n[验证通过] 因果掩码 100% 阻断了未来词元信息泄露！")


# ====================================================================
# Part 3：纯 NumPy 手写 Multi-Head Attention 与正弦/余弦位置编码
# ====================================================================
def part3_multihead_and_positional_encoding() -> None:
    print_banner("Part 3：手写 Multi-Head Attention 与正弦余弦位置编码 PE(pos, i)")

    rng = np.random.default_rng(42)

    # --- 3A) Multi-Head Attention ---
    class MultiHeadAttention:
        def __init__(self, d_model: int, num_heads: int, rng_obj: np.random.Generator):
            assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
            self.d_model = d_model
            self.num_heads = num_heads
            self.d_k = d_model // num_heads
            scale = 1.0 / np.sqrt(d_model)
            self.W_Q = rng_obj.normal(0.0, scale, size=(d_model, d_model))
            self.W_K = rng_obj.normal(0.0, scale, size=(d_model, d_model))
            self.W_V = rng_obj.normal(0.0, scale, size=(d_model, d_model))
            self.W_O = rng_obj.normal(0.0, scale, size=(d_model, d_model))

        def split_heads(self, x: np.ndarray) -> np.ndarray:
            # (seq_len, d_model) -> (num_heads, seq_len, d_k)
            seq_len = x.shape[0]
            return x.reshape(seq_len, self.num_heads, self.d_k).transpose(1, 0, 2)

        def forward(self, X: np.ndarray, mask: np.ndarray | None = None):
            Q = self.split_heads(X @ self.W_Q)
            K = self.split_heads(X @ self.W_K)
            V = self.split_heads(X @ self.W_V)
            # 并行在所有头上计算缩放点积注意力
            head_out, head_weights, _ = scaled_dot_product_attention(Q, K, V, mask=mask)
            # 拼接多头：(num_heads, seq_len, d_k) -> (seq_len, d_model)
            seq_len = X.shape[0]
            concat = head_out.transpose(1, 0, 2).reshape(seq_len, self.d_model)
            return concat @ self.W_O, head_weights

    seq_len, d_model, num_heads = 4, 8, 2
    X = rng.normal(0.0, 1.0, size=(seq_len, d_model))
    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads, rng_obj=rng)
    mha_out, mha_weights = mha.forward(X)

    print(f"【Multi-Head Attention】配置：seq_len={seq_len}, d_model={d_model}, num_heads={num_heads} (每头 d_k={d_model//num_heads})")
    print(f"  输入 X 形状         : {X.shape}")
    print(f"  多头注意力权重形状  : {mha_weights.shape}  (每个头独立学到不同的语法/语义关注模式！)")
    print(f"  拼接投影后输出形状  : {mha_out.shape}")
    print("  第 0 头注意力权重矩阵 (4×4):")
    print(np.round(mha_weights[0], 3))
    print("  第 1 头注意力权重矩阵 (4×4):")
    print(np.round(mha_weights[1], 3))
    assert mha_out.shape == (seq_len, d_model)
    assert mha_weights.shape == (num_heads, seq_len, seq_len)
    assert np.allclose(np.sum(mha_weights, axis=-1), np.ones((num_heads, seq_len)), atol=1e-12)

    # --- 3B) 正弦/余弦位置编码 PE(pos, 2i) & PE(pos, 2i+1) ---
    def positional_encoding(max_len: int, d_mod: int) -> np.ndarray:
        pe = np.zeros((max_len, d_mod), dtype=float)
        pos = np.arange(max_len)[:, np.newaxis]                         # (max_len, 1)
        div_term = np.power(10000.0, np.arange(0, d_mod, 2) / d_mod)    # (d_mod/2,)
        pe[:, 0::2] = np.sin(pos / div_term)
        pe[:, 1::2] = np.cos(pos / div_term)
        return pe

    PE = positional_encoding(max_len=20, d_mod=8)
    print("\n【正弦/余弦位置编码 PE(pos, i)】前 5 个位置的 8 维编码向量：")
    for p in range(5):
        print(f"  pos={p:2d} : {np.round(PE[p], 4)}")

    # 验证核心数学奇迹：任意相隔固定偏移 k 的两个位置，其位置编码点积只依赖相对距离 k！
    # （因为 cos(a)*cos(b) + sin(a)*sin(b) = cos(a - b)！）
    k = 3
    dot_0_3 = float(np.dot(PE[0], PE[0 + k]))
    dot_5_8 = float(np.dot(PE[5], PE[5 + k]))
    dot_12_15 = float(np.dot(PE[12], PE[12 + k]))
    print(f"\n  【相对位置平移不变性奇迹（偏移 k={k}）】")
    print(f"    PE[0] · PE[3]   = {dot_0_3:.8f}")
    print(f"    PE[5] · PE[8]   = {dot_5_8:.8f}")
    print(f"    PE[12] · PE[15] = {dot_12_15:.8f}")
    assert abs(dot_0_3 - dot_5_8) < 1e-12 and abs(dot_5_8 - dot_12_15) < 1e-12
    print("[验证通过] Multi-Head Attention 与正弦位置编码（含相对位置不变性）100% 验证通过！")


if __name__ == "__main__":
    print("开始运行 Lab 06：Transformer 缩放点积、因果掩码、多头注意力与位置编码...")
    part1_verify_sqrt_dk_scaling()
    part2_self_attention_and_causal_mask()
    part3_multihead_and_positional_encoding()
    print("\n" + "=" * 72)
    print("  [ALL PASSED] Lab 06 全部 3 项验证 100% 通过！")
    print("=" * 72)
