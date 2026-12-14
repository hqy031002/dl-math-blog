# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》进阶实验 06b：现代大模型（LLaMA/Qwen/DeepSeek）核心组件
文件名：code_labs/lab06b_modern_transformer_rope_gqa.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
为什么 2023~2026 的现代大语言模型不再沿用 2017 原始 Transformer 的默认组件？
本实验用纯 NumPy 手写并严格数值验证现代 LLM 的“四大进化引擎”：
  1. Part 1：RoPE 旋转位置编码 —— 验证绝对位置 (m=2, n=5) 与 (m=17, n=20)
             旋转后点积严格相等（误差 < 1e-12），且旋转严格保 L2 范数！
  2. Part 2：RMSNorm vs LayerNorm —— 4 维向量逐步手算核对，直观展示省去均值
             中心化与偏置项后的计算精简与尺度不变性！
  3. Part 3：SwiGLU 门控前馈网络 —— 纯 NumPy 实现 (SiLU(x W_gate) ⊙ (x W_up)) W_down，
             对比标准 FFN 验证维度变换与 8/3 隐藏维参数量守恒！
  4. Part 4：MHA vs GQA（分组查询注意力）—— 8 个 Q heads + 2 个 KV heads（4:1 共享），
             完整跑通因果 GQA 前向传播，并精确量化验证 KV Cache 显存直降 75%（压缩 4 倍）！
"""

import numpy as np


def print_banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """数值稳定版 Softmax"""
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """数值稳定版 Sigmoid"""
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


# ====================================================================
# Part 1：RoPE（Rotary Position Embedding）旋转位置编码
# ====================================================================
def apply_rope(x: np.ndarray, pos: int, base: float = 10000.0) -> np.ndarray:
    """
    对单个偶数维向量 x ∈ R^d 在绝对位置 pos 上施加二维成对平面旋转：
      theta_i = base^(-2i / d),  i = 0, 1, ..., d/2 - 1
      x'_{2i}   = x_{2i} * cos(pos * theta_i) - x_{2i+1} * sin(pos * theta_i)
      x'_{2i+1} = x_{2i} * sin(pos * theta_i) + x_{2i+1} * cos(pos * theta_i)
    """
    d = x.shape[-1]
    assert d % 2 == 0, f"RoPE 要求特征维度 d 为偶数，当前 d={d}"

    pair_idx = np.arange(0, d, 2, dtype=np.float64)
    freqs = base ** (-pair_idx / d)  # (d/2,)
    angles = pos * freqs             # (d/2,)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]

    out = np.empty_like(x, dtype=np.float64)
    out[..., 0::2] = x_even * cos_a - x_odd * sin_a
    out[..., 1::2] = x_even * sin_a + x_odd * cos_a
    return out


def part1_rope_relative_invariance() -> None:
    print_banner("Part 1：RoPE 旋转位置编码 —— 绝对旋转如何神奇地导出相对位置内积")

    rng = np.random.default_rng(2026)
    d_head = 64
    q = rng.normal(0.0, 1.0, size=(d_head,))
    k = rng.normal(0.0, 1.0, size=(d_head,))

    # 1) 验证三组相对距离同为 Δ = n - m = 3 的绝对位置对
    pairs = [(2, 5), (17, 20), (100, 103)]
    dots = []
    print(f"  向量维度 d_head = {d_head}，检验相对距离 Δ = n - m = +3 的不同绝对位置对：")
    print("  绝对位置 (m, n) | 相对距离 (n-m) | dot(RoPE(q, m), RoPE(k, n)) | ||RoPE(q,m)||_2")
    print("  " + "-" * 78)

    q_norm_orig = float(np.linalg.norm(q))
    for m, n in pairs:
        q_rot = apply_rope(q, pos=m)
        k_rot = apply_rope(k, pos=n)
        dot_val = float(np.dot(q_rot, k_rot))
        q_norm_rot = float(np.linalg.norm(q_rot))
        dots.append(dot_val)
        print(f"    ({m:3d}, {n:3d})     |       {n - m:+2d}       |       {dot_val:+16.12f}      |   {q_norm_rot:.12f}")
        # 旋转矩阵是正交矩阵 R^T R = I，必须严格保持向量 L2 范数不变！
        assert abs(q_norm_rot - q_norm_orig) < 1e-12, "RoPE 旋转破坏了向量范数！"

    err_2_5_vs_17_20 = abs(dots[0] - dots[1])
    err_2_5_vs_100_103 = abs(dots[0] - dots[2])

    # 再对比相对距离为 (0, 3) 的直接结果，直观展示 R_m^T R_n = R_{n-m}
    dot_zero_three = float(np.dot(apply_rope(q, 0), apply_rope(k, 3)))
    err_vs_zero_three = abs(dots[0] - dot_zero_three)

    # 反例对比：如果相对距离不同 (m=2, n=6, Δ=4)，点积应当明显不同
    dot_diff_dist = float(np.dot(apply_rope(q, 2), apply_rope(k, 6)))

    print(f"\n  [绝对位置平移误差]")
    print(f"    |dot(2, 5) - dot(17, 20)|   = {err_2_5_vs_17_20:.3e}  (< 1e-12 严格通过!)")
    print(f"    |dot(2, 5) - dot(100, 103)| = {err_2_5_vs_100_103:.3e}  (< 1e-12 严格通过!)")
    print(f"    |dot(2, 5) - dot(0, 3)|     = {err_vs_zero_three:.3e}  (验证 R_m^T R_n = R_{{n-m}})")
    print(f"    原始 ||q||_2                = {q_norm_orig:.12f}  (旋转严格保范数)")
    print(f"    对照：不同距离 dot(2, 6)    = {dot_diff_dist:+16.12f}  (Δ=4 时点积随之变化)")

    assert err_2_5_vs_17_20 < 1e-12, f"RoPE 相对位置不变性失败: {err_2_5_vs_17_20}"
    assert err_2_5_vs_100_103 < 1e-12, f"RoPE 长距离相对不变性失败: {err_2_5_vs_100_103}"
    assert err_vs_zero_three < 1e-12, f"R_m^T R_n = R_(n-m) 验证失败: {err_vs_zero_three}"
    print("\n[验证通过] RoPE 仅对 Q、K 各自做绝对位置旋转，点积自动只依赖相对距离 (n-m)！")


# ====================================================================
# Part 2：RMSNorm vs LayerNorm（4 维向量逐步手算核对）
# ====================================================================
def layer_norm(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """经典 LayerNorm：y = gamma * (x - mean) / sqrt(var + eps) + beta"""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


def rms_norm(
    x: np.ndarray,
    gamma: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """现代 RMSNorm（LLaMA/Qwen/DeepSeek 标配）：省去减均值与 beta，仅按均方根缩放"""
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return gamma * (x / rms)


def part2_rmsnorm_vs_layernorm() -> None:
    print_banner("Part 2：RMSNorm vs LayerNorm —— 4 维向量逐步手算对比")

    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    gamma = np.ones(4, dtype=np.float64)
    beta = np.zeros(4, dtype=np.float64)
    eps = 1e-6

    ln_out = layer_norm(x, gamma, beta, eps=eps)
    rms_out = rms_norm(x, gamma, eps=eps)

    # 逐步手算解析值：
    # LayerNorm:
    #   mean = (1+2+3+4)/4 = 2.5
    #   x - mean = [-1.5, -0.5, +0.5, +1.5]
    #   var = (2.25 + 0.25 + 0.25 + 2.25) / 4 = 1.25
    #   std = sqrt(1.25 + 1e-6) ≈ 1.11803444
    # RMSNorm:
    #   mean(x^2) = (1 + 4 + 9 + 16) / 4 = 7.5
    #   RMS = sqrt(7.5 + 1e-6) ≈ 2.73861297
    manual_mean = 2.5
    manual_var = 1.25
    manual_ln = (x - manual_mean) / np.sqrt(manual_var + eps)

    manual_ms = 7.5
    manual_rms_val = np.sqrt(manual_ms + eps)
    manual_rms = x / manual_rms_val

    print(f"  输入 4 维向量 x = {x.tolist()}（设 gamma=[1,1,1,1], beta=[0,0,0,0], eps=1e-6）\n")
    print("  [1] LayerNorm 手算分解（需计算 均值 + 方差 两次规约，含 gamma & beta 两组参数）：")
    print(f"      均值 μ = (1+2+3+4)/4 = {manual_mean:.4f}")
    print(f"      去均值 x - μ = {(x - manual_mean).tolist()}")
    print(f"      方差 σ^2 = (2.25+0.25+0.25+2.25)/4 = {manual_var:.4f},  sqrt(σ^2+ε) = {np.sqrt(manual_var + eps):.6f}")
    print(f"      LayerNorm(x) = {np.round(ln_out, 6).tolist()}")
    print(f"      输出特性：均值 = {np.mean(ln_out):+.2e}, 标准差 = {np.std(ln_out):.6f}")

    print("\n  [2] RMSNorm 手算分解（砍掉减均值与 beta 偏置，仅 1 次均方根规约，GPU 带宽省 15%+）：")
    print(f"      均方 mean(x^2) = (1+4+9+16)/4 = {manual_ms:.4f},  RMS = sqrt(7.5+ε) = {manual_rms_val:.6f}")
    print(f"      RMSNorm(x) = x / RMS = {np.round(rms_out, 6).tolist()}")
    print(f"      输出特性：输出均方根 RMS(y) = {np.sqrt(np.mean(rms_out ** 2)):.6f} (严格归一到 ~1.0)")

    # 严格核对手算一致性
    assert np.max(np.abs(ln_out - manual_ln)) < 1e-12
    assert np.max(np.abs(rms_out - manual_rms)) < 1e-12

    # 额外验证 RMSNorm 的核心数学性质：正尺度不变性 RMSNorm(c * x) == RMSNorm(x) (c > 0, eps=0)
    scale_c = 7.5
    rms_no_eps_orig = rms_norm(x, gamma, eps=0.0)
    rms_no_eps_scaled = rms_norm(scale_c * x, gamma, eps=0.0)
    scale_inv_err = float(np.max(np.abs(rms_no_eps_orig - rms_no_eps_scaled)))
    assert scale_inv_err < 1e-12
    print(f"\n  [尺度不变性检验] max|RMSNorm(7.5*x) - RMSNorm(x)| = {scale_inv_err:.3e} (< 1e-12)")
    print("[验证通过] RMSNorm 与手算完全一致，在保留梯度稳定性的同时大幅减少访存与计算！")


# ====================================================================
# Part 3：SwiGLU 门控前馈网络（LLaMA / Qwen / DeepSeek 标配 FFN）
# ====================================================================
def silu(x: np.ndarray) -> np.ndarray:
    """Swish / SiLU 激活函数：SiLU(x) = x * sigmoid(x)"""
    return x * sigmoid(x)


class SwiGLUFFN:
    """
    SwiGLU(x) = (SiLU(x @ W_gate) ⊙ (x @ W_up)) @ W_down
    相比经典 2 矩阵 FFN (W1, W2)，SwiGLU 使用 3 个线性矩阵，
    因此把隐藏维从 4*d 缩放为 ~(8/3)*d（常对齐到 64/256 的倍数），
    在保持总参数量几乎不变的前提下，显著提升表达能力与收敛质量！
    """

    def __init__(self, d_model: int, d_ff: int, rng: np.random.Generator) -> None:
        scale_in = 1.0 / np.sqrt(d_model)
        scale_out = 1.0 / np.sqrt(d_ff)
        self.W_gate = rng.normal(0.0, scale_in, size=(d_model, d_ff))
        self.W_up = rng.normal(0.0, scale_in, size=(d_model, d_ff))
        self.W_down = rng.normal(0.0, scale_out, size=(d_ff, d_model))

    def forward(self, x: np.ndarray) -> np.ndarray:
        gate = silu(x @ self.W_gate)  # (..., d_ff) 门控阀门
        up = x @ self.W_up            # (..., d_ff) 信息主路
        hidden = gate * up            # 逐元素哈达玛积门控筛选
        return hidden @ self.W_down   # (..., d_model)

    @property
    def num_params(self) -> int:
        return self.W_gate.size + self.W_up.size + self.W_down.size


def part3_swiglu_ffn() -> None:
    print_banner("Part 3：SwiGLU 门控 FFN —— 纯 NumPy 实现与参数量守恒验证")

    rng = np.random.default_rng(2026)
    batch_size, seq_len, d_model = 2, 10, 768

    # 经典 2017 Transformer FFN：2 个矩阵 (d_model -> 4*d_model -> d_model)
    d_ff_classic = 4 * d_model  # 3072
    params_classic = 2 * d_model * d_ff_classic

    # 现代 SwiGLU FFN：3 个矩阵，令 d_ff = (8/3) * d_model = 2048，总参数严格相等！
    d_ff_swiglu = int(round((8.0 / 3.0) * d_model))  # 2048
    ffn = SwiGLUFFN(d_model=d_model, d_ff=d_ff_swiglu, rng=rng)

    x = rng.normal(0.0, 1.0, size=(batch_size, seq_len, d_model))
    out = ffn.forward(x)

    print(f"  输入张量形状：x.shape      = {x.shape}  (B={batch_size}, T={seq_len}, d_model={d_model})")
    print(f"  权重矩阵形状：W_gate       = {ffn.W_gate.shape}")
    print(f"                W_up         = {ffn.W_up.shape}")
    print(f"                W_down       = {ffn.W_down.shape}")
    print(f"  输出张量形状：out.shape    = {out.shape}")
    print(f"  输出数值统计：mean = {np.mean(out):+.6f}, std = {np.std(out):.6f}, finite = {np.all(np.isfinite(out))}")

    print("\n  [参数量守恒对比（为什么 LLaMA 把 d_ff 从 4d 改为 8/3·d）]")
    print(f"    - 传统 2 矩阵 FFN (d_ff = 4d   = {d_ff_classic:4d}) 参数量 = 2 * d * 4d      = {params_classic:,}")
    print(f"    - 现代 3 矩阵 SwiGLU (d_ff = 8/3d = {d_ff_swiglu:4d}) 参数量 = 3 * d * (8/3)d = {ffn.num_params:,}")

    assert out.shape == (batch_size, seq_len, d_model), f"SwiGLU 输出维度错误: {out.shape}"
    assert np.all(np.isfinite(out)), "SwiGLU 输出出现 NaN/Inf！"
    assert ffn.num_params == params_classic, "8/3 比例下 SwiGLU 参数量应与 4d 经典 FFN 严格持平"
    print("\n[验证通过] SwiGLU 输出维度与数值完全正常，3 矩阵 + 8/3·d 隐藏维实现零额外参数开销！")


# ====================================================================
# Part 4：MHA vs GQA（Grouped-Query Attention）与 KV Cache 显存直降 75%
# ====================================================================
class MultiOrGroupedQueryAttention:
    """
    统一实现 MHA / GQA / MQA：
      - MHA：n_kv_heads == n_q_heads  （每个 Q 头独享 1 组 K, V）
      - GQA：1 < n_kv_heads < n_q_heads（每 group_size = n_q_heads // n_kv_heads 个 Q 头共享 1 组 K, V）
      - MQA：n_kv_heads == 1          （所有 Q 头共享同 1 组 K, V）
    """

    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        rng: np.random.Generator,
    ) -> None:
        assert d_model % n_q_heads == 0
        assert n_q_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_q_heads
        self.group_size = n_q_heads // n_kv_heads

        scale = 1.0 / np.sqrt(d_model)
        self.W_q = rng.normal(0.0, scale, size=(d_model, n_q_heads * self.d_head))
        self.W_k = rng.normal(0.0, scale, size=(d_model, n_kv_heads * self.d_head))
        self.W_v = rng.normal(0.0, scale, size=(d_model, n_kv_heads * self.d_head))
        self.W_o = rng.normal(0.0, scale, size=(d_model, d_model))

    def forward(self, x: np.ndarray, causal: bool = True):
        """
        输入 x: (B, T, d_model)
        返回：
          out:      (B, T, d_model)
          attn:     (B, n_q_heads, T, T)
          kv_cache: (K_cache, V_cache)，形状均为 (B, n_kv_heads, T, d_head)
        """
        B, T, _ = x.shape

        # 1. 线性投影并拆分头
        Q = (x @ self.W_q).reshape(B, T, self.n_q_heads, self.d_head).transpose(0, 2, 1, 3)
        K_cache = (x @ self.W_k).reshape(B, T, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)
        V_cache = (x @ self.W_v).reshape(B, T, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)

        # 2. 显存只存紧凑的 K_cache / V_cache（仅 n_kv_heads 个头！），
        #    计算注意力分数时再沿 head 维按 group_size 逻辑广播/重复对齐 Q
        K_expanded = np.repeat(K_cache, repeats=self.group_size, axis=1)  # (B, n_q_heads, T, d_head)
        V_expanded = np.repeat(V_cache, repeats=self.group_size, axis=1)

        # 3. 缩放点积注意力 + 因果掩码
        scores = (Q @ K_expanded.transpose(0, 1, 3, 2)) / np.sqrt(self.d_head)
        if causal:
            mask = np.triu(np.ones((T, T), dtype=bool), k=1)
            scores = np.where(mask, -1e9, scores)

        attn = softmax(scores, axis=-1)
        context = attn @ V_expanded  # (B, n_q_heads, T, d_head)

        # 4. 拼接多头并经过输出投影 W_o
        merged = context.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
        out = merged @ self.W_o
        return out, attn, (K_cache, V_cache)


def part4_mha_vs_gqa() -> None:
    print_banner("Part 4：MHA vs GQA（分组查询注意力）—— KV Cache 显存直降 75% 实证")

    rng = np.random.default_rng(2026)
    B, T, d_model = 2, 16, 256
    n_q_heads = 8
    n_kv_gqa = 2  # 每 4 个 Q head 共享 1 个 KV head（4:1 分组，与 LLaMA-3 8B 的 32Q:8KV 比例完全一致！）
    x = rng.normal(0.0, 1.0, size=(B, T, d_model))

    mha = MultiOrGroupedQueryAttention(d_model=d_model, n_q_heads=n_q_heads, n_kv_heads=n_q_heads, rng=rng)
    gqa = MultiOrGroupedQueryAttention(d_model=d_model, n_q_heads=n_q_heads, n_kv_heads=n_kv_gqa, rng=rng)
    mqa = MultiOrGroupedQueryAttention(d_model=d_model, n_q_heads=n_q_heads, n_kv_heads=1, rng=rng)

    out_mha, attn_mha, (k_mha, v_mha) = mha.forward(x, causal=True)
    out_gqa, attn_gqa, (k_gqa, v_gqa) = gqa.forward(x, causal=True)
    out_mqa, _, (k_mqa, v_mqa) = mqa.forward(x, causal=True)

    # 校验输出形状与因果掩码严格性（上三角未来位置权重必须 < 1e-8）
    assert out_mha.shape == (B, T, d_model)
    assert out_gqa.shape == (B, T, d_model)
    assert out_mqa.shape == (B, T, d_model)
    upper_mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    assert np.max(attn_gqa[:, :, upper_mask]) < 1e-8, "GQA 因果掩码泄露了未来信息！"
    assert np.allclose(np.sum(attn_gqa, axis=-1), 1.0, atol=1e-12), "GQA 注意力权重每行和必须为 1！"

    # 精确计算本次实验单层 KV Cache 元素个数与字节数（按推理标配 FP16 = 2 bytes 计）
    elems_mha = k_mha.size + v_mha.size
    elems_gqa = k_gqa.size + v_gqa.size
    elems_mqa = k_mqa.size + v_mqa.size

    reduction_ratio = 1.0 - (elems_gqa / elems_mha)
    compression_factor = elems_mha / elems_gqa

    print(f"  微型实测配置：B={B}, T={T}, d_model={d_model}, d_head={d_model // n_q_heads}")
    print("  架构模式 | Q Heads | KV Heads | 共享组大小 | K_cache 形状      | KV 元素总量 | 相对 MHA 显存")
    print("  " + "-" * 92)
    print(
        f"  MHA      |    {n_q_heads:2d}   |    {n_q_heads:2d}    |     1:1    |"
        f" {str(k_mha.shape):17s} |  {elems_mha:9,d}  |   100.0%"
    )
    print(
        f"  GQA (4:1)|    {n_q_heads:2d}   |    {n_kv_gqa:2d}    |     4:1    |"
        f" {str(k_gqa.shape):17s} |  {elems_gqa:9,d}  |    {100.0 * elems_gqa / elems_mha:5.1f}%  (直降 75%!)"
    )
    print(
        f"  MQA (8:1)|    {n_q_heads:2d}   |     1    |     8:1    |"
        f" {str(k_mqa.shape):17s} |  {elems_mqa:9,d}  |    {100.0 * elems_mqa / elems_mha:5.1f}%"
    )

    # 真实大模型长上下文推演（模拟 LLaMA-3 8B 尺度：32层, d_head=128, 32 Q heads, 8 KV heads (4:1), Batch=8, Seq=8192, FP16）
    n_layers_llm = 32
    d_head_llm = 128
    seq_llm = 8192
    batch_llm = 8
    bytes_fp16 = 2
    gb = 1024 ** 3

    kv_mha_gb = (2 * n_layers_llm * batch_llm * 32 * seq_llm * d_head_llm * bytes_fp16) / gb
    kv_gqa_gb = (2 * n_layers_llm * batch_llm * 8 * seq_llm * d_head_llm * bytes_fp16) / gb

    print("\n  [真实工业级 8B 模型推理推演（32层, Batch=8, 上下文 8K, d_head=128, FP16）]")
    print(f"    - 传统 MHA (32Q / 32KV) KV Cache = {kv_mha_gb:6.2f} GB  (一张 24GB 4090 直接 OOM 爆显存!)")
    print(f"    - 现代 GQA (32Q /  8KV) KV Cache = {kv_gqa_gb:6.2f} GB  (直省 {kv_mha_gb - kv_gqa_gb:.2f} GB，压缩 {kv_mha_gb / kv_gqa_gb:.1f}x!)")

    assert abs(reduction_ratio - 0.75) < 1e-12, f"KV Cache 显存减少比例应严格为 75%，实测 {reduction_ratio}"
    assert abs(compression_factor - 4.0) < 1e-12, f"压缩倍数应严格为 4 倍，实测 {compression_factor}"
    print("\n[验证通过] GQA (8Q / 2KV) 完整因果前向正确，KV Cache 显存严格减少 75.0%（压缩 4.0 倍）！")


if __name__ == "__main__":
    print("=" * 72)
    print("  《深度学习从直觉到数学推导》Lab 06b：现代 LLM 核心架构四件套")
    print("  (RoPE 旋转位置编码 + RMSNorm + SwiGLU + GQA 分组查询注意力)")
    print("=" * 72)
    part1_rope_relative_invariance()
    part2_rmsnorm_vs_layernorm()
    part3_swiglu_ffn()
    part4_mha_vs_gqa()
    print("\n[全部完成] Lab 06b 四大现代 Transformer 组件数值验证 100% 通过！")
