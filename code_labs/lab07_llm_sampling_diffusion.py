# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 07：大模型 BPE/采样解码 与 DDPM 扩散生成
文件名：code_labs/lab07_llm_sampling_diffusion.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本实验包含 3 个核心模块：
  1. Part 1：纯 Python/NumPy 手写极简 BPE（字节对编码）逐轮合并演示
  2. Part 2：手写 Temperature 缩放、Top-K 与 Top-P（Nucleus）核采样函数
     对 logits = [3.6, 2.7, 1.9, 1.1, 0.5, 0.2] 打印 T=0.5 / 1.0 / 2.0 概率分布与 Top-P 截断
  3. Part 3：验证 DDPM 闭式一步加噪公式 x_t = sqrt(alpha_bar_t)*x0 + sqrt(1-alpha_bar_t)*eps
     与逐步马尔可夫加噪的分布均值/方差等价性，并训练纯 NumPy 去噪器演示反向还原！
"""

from collections import Counter
import numpy as np


def print_banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


# ====================================================================
# Part 1：极简 BPE（Byte Pair Encoding）字节对编码合并演练
# ====================================================================
def part1_bpe_tokenizer_demo() -> None:
    print_banner("Part 1：大模型分词基石 —— 极简 BPE 字节对编码逐步合并演练")

    # 经典教学小语料（带词频统计，词尾加 '</w>' 标记单词边界）
    vocab = {
        "l o w </w>": 5,
        "l o w e r </w>": 2,
        "n e w e s t </w>": 6,
        "w i d e s t </w>": 3,
    }

    def get_pair_stats(v: dict[str, int]) -> Counter:
        pairs = Counter()
        for word, freq in v.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs

    def merge_pair(pair: tuple[str, str], v: dict[str, int]) -> dict[str, int]:
        a, b = pair
        merged_token = a + b
        new_v = {}
        for word, freq in v.items():
            symbols = word.split()
            new_syms = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_syms.append(merged_token)
                    i += 2
                else:
                    new_syms.append(symbols[i])
                    i += 1
            new_v[" ".join(new_syms)] = freq
        return new_v

    print("  初始字符级词表（每个单词拆成单个字符）：")
    for w, f in vocab.items():
        print(f"    {w:<22s} (词频={f})")

    merges = []
    num_merges = 8
    print(f"\n  开始执行 {num_merges} 轮 BPE 最高频相邻符号对合并：")
    for step in range(1, num_merges + 1):
        stats = get_pair_stats(vocab)
        if not stats:
            break
        best_pair, best_freq = stats.most_common(1)[0]
        vocab = merge_pair(best_pair, vocab)
        merges.append(best_pair)
        print(f"    第 {step} 轮：最高频相邻对 {best_pair}（出现 {best_freq:2d} 次） -> 合并为新子词 '{best_pair[0] + best_pair[1]}'")

    print("\n  合并完成后的子词拆分结果（常见词根 'low'、后缀 'est</w>' 自动浮现！）：")
    for w, f in vocab.items():
        print(f"    {w:<22s} (词频={f})")

    # 用学到的 BPE 合并规则对一个未见过的新词 "lowest" 进行分词
    def bpe_encode(word: str, merge_rules: list[tuple[str, str]]) -> list[str]:
        tokens = list(word) + ["</w>"]
        for a, b in merge_rules:
            i = 0
            new_tokens = []
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
                    new_tokens.append(a + b)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        return tokens

    encoded = bpe_encode("lowest", merges)
    print(f"\n  【泛化测试】用学到的合并规则给新词 'lowest' 分词 -> {encoded}")
    assert "est</w>" in encoded and "low" in encoded
    print("[验证通过] BPE 无需人工语言学词典，自动统计出高频词根与词缀，彻底解决未登录词(OOV)！")


# ====================================================================
# Part 2：Temperature 缩放、Top-K 与 Top-P（Nucleus）核采样
# ====================================================================
def softmax_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = (logits - np.max(logits)) / temperature
    exp_s = np.exp(scaled)
    return exp_s / np.sum(exp_s)


def top_k_filter(probs: np.ndarray, k: int) -> np.ndarray:
    """仅保留概率最大的前 k 个 Token，其余置 0 后重新归一化"""
    idx_sorted = np.argsort(probs)[::-1]
    filtered = np.zeros_like(probs)
    keep_idx = idx_sorted[:k]
    filtered[keep_idx] = probs[keep_idx]
    return filtered / np.sum(filtered)


def top_p_nucleus_filter(probs: np.ndarray, p: float) -> np.ndarray:
    """按概率从高到低累加，保留刚好达到累积概率 >= p 的最小核心集合，其余置 0 再归一化"""
    idx_sorted = np.argsort(probs)[::-1]
    sorted_probs = probs[idx_sorted]
    cum_probs = np.cumsum(sorted_probs)
    # 找到第一个使累积和 >= p 的位置（至少保留 1 个）
    cutoff = int(np.searchsorted(cum_probs, p)) + 1
    cutoff = min(cutoff, len(probs))
    keep_idx = idx_sorted[:cutoff]
    filtered = np.zeros_like(probs)
    filtered[keep_idx] = probs[keep_idx]
    return filtered / np.sum(filtered)


def part2_sampling_decoding() -> None:
    print_banner("Part 2：LLM 解码采样 —— Temperature 缩放、Top-K 与 Top-P 核采样")

    # 与第 7 章动图 07_llm_autoregressive_temp.gif 完全一致的候选词与 logits
    tokens = ["猫", "狗", "鸟", "风", "书", "梦"]
    logits = np.array([3.6, 2.7, 1.9, 1.1, 0.5, 0.2], dtype=float)

    print("  提示词：“屋顶上坐着一只 ___”")
    print(f"  候选词 : {tokens}")
    print(f"  Logits : {logits.tolist()}\n")

    print("【Temperature 温度对比】观察分布从“尖锐保守”变为“平缓随机”：")
    header = "  温度 T  | " + " | ".join(f"  {tok}  " for tok in tokens) + " | 信息熵 H(nat)"
    print(header)
    print("  " + "-" * (len(header) - 2))

    entropies = {}
    probs_by_t = {}
    for T in [0.5, 1.0, 2.0]:
        probs = softmax_temperature(logits, temperature=T)
        probs_by_t[T] = probs
        H = float(-np.sum(probs * np.log(probs + 1e-12)))
        entropies[T] = H
        p_str = " | ".join(f"{p*100:5.1f}%" for p in probs)
        print(f"  T = {T:<3.1f} | {p_str} |    {H:.4f}")
        assert abs(np.sum(probs) - 1.0) < 1e-12

    # 温度越高，熵必须严格越大，且第 1 名“猫”的概率越低
    assert entropies[0.5] < entropies[1.0] < entropies[2.0]
    assert probs_by_t[0.5][0] > probs_by_t[1.0][0] > probs_by_t[2.0][0]

    # Top-K 与 Top-P 演示（基于标准温度 T=1.0 的概率分布）
    base_p = probs_by_t[1.0]
    p_topk = top_k_filter(base_p, k=3)
    p_topp_80 = top_p_nucleus_filter(base_p, p=0.80)
    p_topp_90 = top_p_nucleus_filter(base_p, p=0.90)

    print("\n【Top-K 与 Top-P (Nucleus) 截断效果对比（基于 T = 1.0 分布）】")
    print("  策略        | " + " | ".join(f"  {tok}  " for tok in tokens) + " | 保留词数")
    print("  " + "-" * 72)
    for label, dist in [
        ("原始 T=1.0 ", base_p),
        ("Top-K (K=3)", p_topk),
        ("Top-P (.80)", p_topp_80),
        ("Top-P (.90)", p_topp_90),
    ]:
        p_str = " | ".join(f"{p*100:5.1f}%" for p in dist)
        kept = int(np.sum(dist > 0))
        print(f"  {label} | {p_str} |   {kept} 个")
        assert abs(np.sum(dist) - 1.0) < 1e-12

    # 检验 Top-K=3 恰好保留 3 个，且 Top-P=0.80 自动砍掉尾部不合理词“风/书/梦”
    assert int(np.sum(p_topk > 0)) == 3
    assert int(np.sum(p_topp_80 > 0)) == 2  # 猫(58.4%) + 狗(23.7%) = 82.1% >= 80%！
    assert int(np.sum(p_topp_90 > 0)) == 3  # 猫+狗+鸟 = 92.8% >= 90%！
    print("\n[验证通过] Temperature 控制随机性，Top-K / Top-P 精准砍掉离谱长尾词并重归一化！")


# ====================================================================
# Part 3：DDPM 闭式加噪等价性验证 + 纯 NumPy 极简去噪还原演示
# ====================================================================
def part3_ddpm_forward_and_denoise() -> None:
    print_banner("Part 3：DDPM 扩散模型 —— 闭式加噪分布等价性验证 & 极简去噪还原")

    rng = np.random.default_rng(2026)

    # --- 3A) 验证闭式一步加噪 vs 逐步马尔可夫加噪的统计等价性 ---
    T_steps = 20
    betas = np.linspace(0.01, 0.15, T_steps)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)

    # 选一个非零初始点 x0 = 3.0，用 60,000 条独立轨迹做大样本统计验证
    n_mc = 60000
    x0_val = 3.0
    t_check = 14  # 第 15 步（0-based index=14）

    # 方法 1：老老实实一步步加噪 x_k = sqrt(1 - beta_k)*x_{k-1} + sqrt(beta_k)*z_k
    x_step = np.full(n_mc, x0_val, dtype=float)
    for k in range(t_check + 1):
        z = rng.normal(0.0, 1.0, size=n_mc)
        x_step = np.sqrt(1.0 - betas[k]) * x_step + np.sqrt(betas[k]) * z

    # 方法 2：DDPM 闭式公式一步直达 x_t = sqrt(alpha_bar_t)*x0 + sqrt(1 - alpha_bar_t)*eps
    ab_t = alpha_bars[t_check]
    eps = rng.normal(0.0, 1.0, size=n_mc)
    x_closed = np.sqrt(ab_t) * x0_val + np.sqrt(1.0 - ab_t) * eps

    # 理论解析均值与方差
    theo_mean = float(np.sqrt(ab_t) * x0_val)
    theo_var = float(1.0 - ab_t)

    print(f"【3A】验证 t={t_check+1}/{T_steps} 步（alpha_bar={ab_t:.4f}，样本量 N={n_mc}）分布等价性：")
    print(f"  理论解析值      : 均值 = {theo_mean:.4f},  方差 = {theo_var:.4f}")
    print(f"  逐步马尔可夫加噪: 均值 = {np.mean(x_step):.4f},  方差 = {np.var(x_step):.4f}")
    print(f"  闭式一步公式加噪: 均值 = {np.mean(x_closed):.4f},  方差 = {np.var(x_closed):.4f}")

    assert abs(np.mean(x_step) - theo_mean) < 0.03
    assert abs(np.mean(x_closed) - theo_mean) < 0.03
    assert abs(np.var(x_step) - theo_var) < 0.03
    assert abs(np.var(x_closed) - theo_var) < 0.03
    print("  [通过] 闭式公式与逐步加噪均值/方差完全一致！训练时无需循环 T 步，一步直达任意 t！\n")

    # --- 3B) 纯 NumPy 训练极简 MLP 去噪器，把被噪声淹没的二维数据还原回原貌 ---
    print("【3B】纯 NumPy 训练极简 2D 扩散去噪网络（预测注入噪声 ε_θ），演示反向去噪还原：")
    # 构造清晰的 2D 目标数据分布：两个高斯簇中心 (-2, -2) 和 (+2, +2)
    centers = np.array([[-2.0, -2.0], [2.0, 2.0]])
    n_train = 600
    labels = rng.integers(0, 2, size=n_train)
    X0_data = centers[labels] + rng.normal(0.0, 0.25, size=(n_train, 2))

    # 极简 2 层 MLP 去噪器：输入 [x_t (2维), t_norm (1维)] -> 隐藏 32 维 (Tanh) -> 预测噪声 eps_hat (2维)
    W1 = rng.normal(0.0, 0.4, size=(3, 32))
    b1 = np.zeros((1, 32))
    W2 = rng.normal(0.0, 0.2, size=(32, 2))
    b2 = np.zeros((1, 2))

    # 扩散噪声表（12 步，方便快速收敛展示）
    T_den = 12
    betas_d = np.linspace(0.02, 0.25, T_den)
    alphas_d = 1.0 - betas_d
    ab_d = np.cumprod(alphas_d)

    # Adam 参数状态
    params = [W1, b1, W2, b2]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    lr = 0.015

    # 训练 600 步：最小化 DDPM 经典简化损失 E[ ||eps - eps_theta(x_t, t)||^2 ]
    for step in range(1, 601):
        t_idx = rng.integers(0, T_den, size=n_train)
        ab_batch = ab_d[t_idx][:, None]                    # (N, 1)
        eps_true = rng.normal(0.0, 1.0, size=X0_data.shape)
        X_t = np.sqrt(ab_batch) * X0_data + np.sqrt(1.0 - ab_batch) * eps_true
        t_feat = (t_idx[:, None] / float(T_den - 1))       # 归一化时间步 [0, 1]
        inp = np.hstack([X_t, t_feat])                     # (N, 3)

        # 前向
        Z1 = inp @ W1 + b1
        A1 = np.tanh(Z1)
        eps_pred = A1 @ W2 + b2

        diff = eps_pred - eps_true
        loss = float(np.mean(diff**2))

        # 反向
        d_out = (2.0 / (n_train * 2)) * diff
        dW2 = A1.T @ d_out
        db2 = np.sum(d_out, axis=0, keepdims=True)
        dA1 = d_out @ W2.T
        dZ1 = dA1 * (1.0 - A1**2)
        dW1 = inp.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # Adam 更新
        grads = [dW1, db1, dW2, db2]
        for idx_p, (p, g) in enumerate(zip(params, grads)):
            m_adam[idx_p] = 0.9 * m_adam[idx_p] + 0.1 * g
            v_adam[idx_p] = 0.999 * v_adam[idx_p] + 0.001 * (g**2)
            mh = m_adam[idx_p] / (1.0 - 0.9**step)
            vh = v_adam[idx_p] / (1.0 - 0.999**step)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)

        if step in (1, 100, 300, 600):
            print(f"    去噪训练 Step {step:3d} | 噪声预测 MSE Loss = {loss:.4f}")

    # 测试反向去噪还原：取一批新点加噪到 t=T_den-1，再用学到的去噪器逆向还原回 t=0！
    n_test = 200
    test_lbl = rng.integers(0, 2, size=n_test)
    X0_test = centers[test_lbl] + rng.normal(0.0, 0.25, size=(n_test, 2))
    eps_test = rng.normal(0.0, 1.0, size=X0_test.shape)
    X_cur = np.sqrt(ab_d[-1]) * X0_test + np.sqrt(1.0 - ab_d[-1]) * eps_test

    def dist_to_nearest_center(pts: np.ndarray) -> float:
        d0 = np.linalg.norm(pts - centers[0], axis=1)
        d1 = np.linalg.norm(pts - centers[1], axis=1)
        return float(np.mean(np.minimum(d0, d1)))

    err_noisy = dist_to_nearest_center(X_cur)

    # DDPM 反向去噪循环（t = T-1 -> 0，采用确定性均值步以便稳定观测还原效果）
    for t in range(T_den - 1, -1, -1):
        t_feat = np.full((n_test, 1), t / float(T_den - 1))
        inp = np.hstack([X_cur, t_feat])
        eps_hat = np.tanh(inp @ W1 + b1) @ W2 + b2

        beta_t = betas_d[t]
        alpha_t = alphas_d[t]
        ab_t = ab_d[t]
        # DDPM 反向去噪核心公式：x_{t-1} = 1/sqrt(alpha_t) * (x_t - (beta_t / sqrt(1 - ab_t)) * eps_hat)
        X_cur = (1.0 / np.sqrt(alpha_t)) * (X_cur - (beta_t / np.sqrt(1.0 - ab_t)) * eps_hat)
        if t > 0:
            # 加入适量反向采样小噪声（保留一点扩散随机性，幅度缩小使结构清晰可见）
            X_cur += 0.35 * np.sqrt(beta_t) * rng.normal(0.0, 1.0, size=X_cur.shape)

    err_denoised = dist_to_nearest_center(X_cur)
    err_clean = dist_to_nearest_center(X0_test)

    print(f"\n  【反向去噪还原效果量化（各点到真实双簇中心的平均距离）】")
    print(f"    原始干净数据参考距离 : {err_clean:.4f}")
    print(f"    加噪后混乱点云距离   : {err_noisy:.4f}")
    print(f"    MLP 反向去噪后距离   : {err_denoised:.4f} （噪声大幅褪去，点云重新聚回目标簇！）")

    assert err_denoised < err_noisy * 0.55, f"去噪效果不足: noisy={err_noisy}, denoised={err_denoised}"
    print("[验证通过] 极简纯 NumPy 扩散去噪器成功从噪声中恢复出原始二维结构！")


if __name__ == "__main__":
    print("开始运行 Lab 07：BPE 分词、LLM 采样解码与 DDPM 扩散生成模型...")
    part1_bpe_tokenizer_demo()
    part2_sampling_decoding()
    part3_ddpm_forward_and_denoise()
    print("\n" + "=" * 72)
    print("  [ALL PASSED] Lab 07 全部 3 项验证 100% 通过！")
    print("=" * 72)
