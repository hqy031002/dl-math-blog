> **导航**：[← 上一章：06.3 现代 Transformer 架构演进](../06_注意力机制与Transformer/06_3_现代Transformer架构演进_RMSNorm_SwiGLU_RoPE旋转位置编码与GQA.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab07_llm_sampling_diffusion.py`](../../code_labs/lab07_llm_sampling_diffusion.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：07.2 大模型对齐之路：从 SFT 指令微调到 RLHF 与 DPO →](./07_2_大模型对齐之路_从SFT指令微调到RLHF与DPO直觉.md)

# 07.1 大语言模型原理：BPE 分词、自回归预训练、采样温度与 KV Cache

大语言模型（LLM）从原始文本输入到流畅生成输出，核心包含四个环节：**子词分词（Tokenization）**、**因果自回归预训练（Autoregressive Pretraining）**、**概率分布解码采样（Sampling）**以及**增量缓存加速（KV Cache）**。

本文按这条工程流水线依次展开：先手动推演 BPE 子词合并规则并解决未登录词切分问题，随后给出自回归条件概率分解、交叉熵损失与困惑度（PPL）的数学意义，再用具体 Logits 数值手算 Temperature、Top-K 与 Top-P 的概率变化，最后推导 KV Cache 如何将生成计算复杂度从 $O(T^3 d)$ 降至 $O(T^2 d)$ 并分析解码期的显存带宽瓶颈。

---

## 一、分词机制与自回归预训练基础

### 1.1 BPE 子词分词：在词表大小与序列长度间取折中

神经网络无法直接处理原始字符串，必须先将文本映射为整数索引序列（Token ID）。构建词表时，两种极端粒度各有缺陷：
- **整词级（Word-level）**：将每个完整单词作为一个 Token。由于时态、词缀与专有名词众多，词表规模轻易突破百万级，导致 Embedding 矩阵过于庞大；且遇到词表外的新词（Out-of-Vocabulary）只能退化为 `<UNK>`，造成语义丢失。
- **单字符/字节级（Character/Byte-level）**：英文仅需 26 个字母或 256 个字节，完全没有 `<UNK>` 问题。但一句话会被拆分成过长的序列，不仅使自注意力的 $O(T^2)$ 计算和显存开销急剧膨胀，也增加了模型从离散字节重新组合词义的难度。

**BPE（Byte Pair Encoding，字节对编码）**采用基于统计频率的子词折中策略：高频完整词（如 `the`、`apple`）直接保留为单个 Token；低频派生词（如 `unbelievable`）拆分为有构词意义的词素组合（`un` + `believ` + `able`）；最坏情况下也可退回 UTF-8 基础字节表示，从而做到零 `<UNK>` 且兼顾序列压缩率。

### 1.2 Decoder-Only 架构与自回归预测

GPT、Llama、DeepSeek、Qwen 等主流大语言模型普遍采用 **Decoder-Only（仅解码器）**结构，而不是 2017 年原版 Transformer 的 Encoder-Decoder 双模块。这是因为翻译、摘要、代码生成和逻辑推理等任务均可统一形式化为“给定前文条件，预测下一个 Token”（Next-Token Prediction）。

从建模与训练效率来看，Decoder-Only 具备两项显著优势：
1. **单样本监督密度高**：长度为 $T$ 的文本配合因果掩码（Causal Mask），一次前向传播即可在所有 $T$ 个位置上同时计算下一个词的预测损失，数据利用率达 $100\%$；而以 BERT 为代表的掩码语言模型每次仅遮盖约 $15\%$ 的位置计算损失。
2. **结构同构易于扩展**：去除 Encoder-Decoder 交叉注意力后，整体网络仅由同类解码器块堆叠而成，便于配合 Scale-up 规律扩展层数，并在推理阶段无缝支持增量缓存。

---

## 二、自回归生成与 KV Cache 流程可视化

### 2.1 自回归生成与温度采样动态过程

自回归生成每次预测一个新 Token 后，会将其拼接回序列末尾作为下一步的条件输入；采样阶段的温度超参数 $T$ 则直接控制候选词概率分布的平滑或尖锐程度。

![LLM自回归生成与温度采样](../../assets/gifs/07_llm_autoregressive_temp.gif)

### 2.2 无缓存重算与开启 KV Cache 增量解码对比

```mermaid
flowchart LR
    subgraph NO_CACHE["无 KV Cache (每步重复计算历史)"]
        direction TB
        N1["第 1 步: 输入 [猫]<br/>算 K1, V1"] --> N2["第 2 步: 输入 [猫, 追]<br/>重算 K1,V1 + 新算 K2,V2"]
        N2 --> N3["第 3 步: 输入 [猫, 追, 鼠]<br/>重算 K1,V1,K2,V2 + 新算 K3,V3"]
    end

    subgraph WITH_CACHE["开启 KV Cache (增量只算最新词)"]
        direction TB
        C1["Prefill 阶段: 输入 Prompt [猫, 追]<br/>一次并行算出 K1..2, V1..2 并存入显存缓存"] --> C2["Decode 第 1 步: 只输入新词 [鼠]<br/>只算 q3, k3, v3 -> 拼入缓存 K1..3, V1..3"]
        C2 --> C3["Decode 第 2 步: 只输入新词 [。]<br/>只算 q4, k4, v4 -> 拼入缓存 K1..4, V1..4"]
    end
```

---

## 三、核心算法推导与数值手算

### 3.1 BPE 子词合并算法手工演练

设微型训练语料包含 4 个带词尾结束符 `</w>` 的单词及其频次：

| 原始词 | 频次 | 初始字符拆分 |
| :--- | :---: | :--- |
| `low` | 5 | `l o w </w>` |
| `lower` | 2 | `l o w e r </w>` |
| `newest` | 6 | `n e w e s t </w>` |
| `widest` | 3 | `w i d e s t </w>` |

**BPE 训练规则**：每轮统计语料中所有相邻符号对（Pair）的总频次，将频次最高的一对合并为新符号，并将合并规则按顺序记录，直至达到预定合并次数。

- **第 1 轮**：`(e, s)` 在 `newest`(6) 与 `widest`(3) 中共出现 $6 + 3 = 9$ 次（与 `(s, t)`、`(t, </w>)` 并列最高，按字典序先合并 `e + s -> es`）。
  语料更新为：`l o w </w>` (5), `l o w e r </w>` (2), `n e w es t </w>` (6), `w i d es t </w>` (3)。
- **第 2 轮**：`(es, t)` 出现 $6 + 3 = 9$ 次最高，合并 `es + t -> est`。
  语料更新为：`l o w </w>` (5), `l o w e r </w>` (2), `n e w est </w>` (6), `w i d est </w>` (3)。
- **第 3 轮**：`(est, </w>)` 出现 $6 + 3 = 9$ 次最高，合并 `est + </w> -> est</w>`（自动提取出常见后缀）。
- **第 4 轮**：`(l, o)` 在 `low`(5) 与 `lower`(2) 中出现 $5 + 2 = 7$ 次，合并 `l + o -> lo`。
- **第 5 轮**：`(lo, w)` 出现 $5 + 2 = 7$ 次，合并 `lo + w -> low`。

**推理阶段验证（切分未见词 `lowest`）**：
将 `lowest` 初始化为字符序列 `l o w e s t </w>`，严格按上述 5 条合并规则的先后顺序依次应用：
1. `e + s` $\to$ `l o w es t </w>`
2. `es + t` $\to$ `l o w est </w>`
3. `est + </w>` $\to$ `l o w est</w>`
4. `l + o` $\to$ `lo w est</w>`
5. `lo + w` $\to$ `low` + `est</w>`

即使训练语料从未出现过 `lowest`，BPE 仍能将其正确拆分为词根 `low` 与后缀 `est</w>`。

### 3.2 自回归预训练目标、交叉熵与困惑度（PPL）

对于长度为 $T$ 的 Token 序列 $x = (x_1, x_2, \dots, x_T)$，根据条件概率链式法则，整段序列的联合概率可精确分解为逐词条件概率的连乘：

$$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P_\theta(x_t \mid x_{<t})$$

其中 $x_{<t} = (x_1, \dots, x_{t-1})$ 表示前文上下文，$\theta$ 为模型参数。为防止连乘引发浮点下溢，取负对数并按序列长度 $T$ 求平均，即得到最小化平均交叉熵损失（极大似然估计）：

$$\mathcal{L}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \ln P_\theta(x_t \mid x_{<t})$$

语言模型常用的评估指标**困惑度（Perplexity, PPL）**定义为交叉熵损失的自然指数：

$$\mathrm{PPL} = \exp\!\big(\mathcal{L}(\theta)\big) = \exp\!\left(-\frac{1}{T}\sum_{t=1}^{T} \ln P_\theta(x_t \mid x_{<t})\right) = \left(\prod_{t=1}^{T} \frac{1}{P_\theta(x_t \mid x_{<t})}\right)^{\!1/T}$$

从信息论角度来看，若模型在每一步预测时均等价于从 $K$ 个等概率候选词中随机选择（每个词概率为 $1/K$），代入可得：

$$\mathcal{L} = -\frac{1}{T}\sum_{t=1}^T \ln\!\left(\frac{1}{K}\right) = \ln K \implies \mathrm{PPL} = e^{\ln K} = K$$

因此，$\mathrm{PPL}$ 的直觉含义是**模型在预测下一个词时的平均等效分支因子（有效候选词数量）**：随机猜测词表（$V=50{,}000$）时 $\mathrm{PPL} = 50{,}000$；若 $\mathcal{L} = 1.61$，则 $\mathrm{PPL} \approx 5.0$，表示平均等价于在 5 个合理候选中做选择；当预测完全确定时 $\mathcal{L} = 0$，对应 $\mathrm{PPL} = 1$。

### 3.3 采样策略推导与手算：Temperature、Top-K 与 Top-P

设模型读取上下文后，输出 3 个候选词 `["猫", "狗", "鸟"]` 的未归一化打分（Logits）为 $z = [3.6,\; 2.7,\; 1.9]$。

#### （1）Temperature（温度缩放）手算
引入温度参数 $T > 0$ 对 Logits 进行缩放：

$$p_i(T) = \frac{\exp(z_i / T)}{\sum_{j} \exp(z_j / T)}$$

为保证手算时的数值稳定性，先减去该组缩放后的最大值再求指数：
- **常温 $T = 1.0$（原始分布）**：
  1. 减去最大值 $3.6$：$[0.0,\; -0.9,\; -1.7]$；
  2. 求指数：$[e^{0},\; e^{-0.9},\; e^{-1.7}] \approx [1.0000,\; 0.4066,\; 0.1827]$，求和为 $1.5893$；
  3. 归一化概率：$p(1.0) \approx [62.92\%,\; 25.58\%,\; 11.49\%]$。
- **低温 $T = 0.5$（集中于高概率词）**：
  1. 除以 $0.5$：$[7.2,\; 5.4,\; 3.8]$，减最大值 $7.2$ 得 $[0.0,\; -1.8,\; -3.4]$；
  2. 求指数：$[1.0000,\; 0.1653,\; 0.0334]$，求和为 $1.1987$；
  3. 归一化概率：$p(0.5) \approx [83.43\%,\; 13.79\%,\; 2.78\%]$。首选项概率明显上升。
- **高温 $T = 2.0$（分布平缓、增强随机性）**：
  1. 除以 $2.0$：$[1.80,\; 1.35,\; 0.95]$，减最大值 $1.80$ 得 $[0.00,\; -0.45,\; -0.85]$；
  2. 求指数：$[1.0000,\; 0.6376,\; 0.4274]$，求和为 $2.0650$；
  3. 归一化概率：$p(2.0) \approx [48.43\%,\; 30.88\%,\; 20.70\%]$。低分候选的采样概率显著提高。

#### （2）Top-K 与 Top-P（Nucleus 核采样）
单纯调高温度容易采样到大量低概率尾部噪声词（单个词概率极低，但数万个长尾词累加概率不可忽视），因此工程上常结合截断采样：
- **Top-K 采样**：将词表按概率降序排列，仅保留前 $K$ 个词并将剩余词概率置零，随后对前 $K$ 个词重新归一化采样。缺点是阈值 $K$ 固定，无法自适应不同语境的熵大小（确定语境下候选过多，开放语境下候选过少）。
- **Top-P（Nucleus 核采样，Holtzman et al., 2020）**：按概率从高到低累加，寻找使累计概率首次达到或超过阈值 $p$（常见取 $0.9$ 或 $0.95$）的最小前缀集合 $V^{(p)}$，截断集合外的所有长尾词后重归一化。
  - **手算示例**：对上述 $T=1.0$ 分布 `[猫: 62.92%, 狗: 25.58%, 鸟: 11.49%]`，取 `Top-P = 0.85`：
    1. 仅选 `猫`：累计概率 $62.92\% < 85\%$，继续纳入；
    2. 选入 `猫 + 狗`：累计概率 $62.92\% + 25.58\% = 88.50\% \ge 85\%$，停止截断；
    3. 丢弃 `鸟`，除以 $0.8850$ 重归一化：`猫` 更新为 $71.10\%$，`狗` 更新为 $28.90\%$。

Top-P 能根据当前预测分布的陡峭程度自适应调整候选集大小，是目前工业推理 API 的标准配置。

### 3.4 KV Cache 原理与时间复杂度分析（$O(T^3) \to O(T^2)$）

在因果自回归解码的第 $t$ 步，输入为 $[x_1, \dots, x_t]$。由于因果掩码限制历史词 $x_1, \dots, x_{t-1}$ 无法关注后续词 $x_t$，历史步计算出的键向量 $k_1, \dots, k_{t-1}$ 与值向量 $v_1, \dots, v_{t-1}$ 在后续每一步均保持严格不变。此外，第 $t$ 步预测下一个词 $x_{t+1}$ 仅需使用最后一个位置 $t$ 的注意力输出 $z_t$：

$$z_t = \mathrm{Softmax}\!\left(\frac{q_t \cdot K_{1:t}^T}{\sqrt{d_k}}\right) V_{1:t}$$

其中 $K_{1:t} = [k_1; \dots; k_t]$、$V_{1:t} = [v_1; \dots; v_t]$。计算过程只需当前新词的 $q_t$，与缓存的历史键值矩阵相乘即可。

**总计算量对比（设隐层维度 $d$ 为常数，生成总长度为 $T$）**：
- **无 KV Cache**：第 $t$ 步对长度 $t$ 的完整序列重算 $QK^T$，单步复杂度为 $O(t^2 d)$。从 $t=1$ 到 $T$ 累加：
  $$\sum_{t=1}^{T} O(t^2 d) = O\!\left(\frac{T(T+1)(2T+1)}{6} d\right) = O(T^3 d)$$
- **开启 KV Cache**：第 $t$ 步仅计算新词的 $q_t, k_t, v_t$（耗时 $O(d^2)$），并将 $k_t, v_t$ 追加至显存缓存，随后单向量 $q_t \in \mathbb{R}^{1 \times d}$ 乘以 $K_{1:t}^T \in \mathbb{R}^{d \times t}$，单步注意力耗时降为 $O(t d)$。累加得：
  $$\sum_{t=1}^{T} O(t d) = O\!\left(\frac{T(T+1)}{2} d\right) = O(T^2 d)$$

KV Cache 以空间换时间，将自回归生成总复杂度降低了一个量级。但相应代价是显存占用与带宽压力：对于层数 $L=80$、隐藏维 $d=8192$、采用传统 MHA 与 FP16（2 字节）的 70B 模型，在序列长 $T=4096$ 下，单条请求的 KV 缓存即占：

$$\text{单条请求 KV 显存} = 2 \times 80 \times 4096 \times 8192 \times 2\text{ Bytes} \approx 10.7\text{ GB}$$

$B=16$ 并发时仅缓存就需约 $171\text{ GB}$ 显存。且在 Decode 阶段每步仅做向量-矩阵乘（GEMV），却须把模型权重与整个 KV Cache 从显存（HBM）搬运至片上缓存（SRAM），导致推理速度受限于显存带宽（Memory-Bound），这也是业界引入 GQA、MLA 与 vLLM PagedAttention 的核心原因。

---

## 四、NumPy 实现与工程注意点

以下代码完整实现 Temperature 缩放、Top-K/Top-P 过滤，以及全量重算与 KV Cache 增量解码的数值等价性校验；完整交互实验脚本见 [`lab07_llm_sampling_diffusion.py`](../../code_labs/lab07_llm_sampling_diffusion.py)。

```python
import numpy as np


def softmax_with_temp(logits, temperature=1.0):
    """带温度缩放的数值稳定 Softmax"""
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    scaled = scaled - np.max(scaled)
    exp_s = np.exp(scaled)
    return exp_s / np.sum(exp_s)


def sample_top_k_top_p(logits, temperature=1.0, top_k=0, top_p=1.0):
    """完整解码采样概率处理器: Temperature -> Top-K -> Top-P -> 重归一化"""
    probs = softmax_with_temp(logits, temperature=temperature)

    # 1. Top-K 过滤: 仅保留概率最高的 K 个词
    if top_k > 0 and top_k < len(probs):
        top_k_idx = np.argsort(probs)[::-1][:top_k]
        mask = np.zeros_like(probs, dtype=bool)
        mask[top_k_idx] = True
        probs = np.where(mask, probs, 0.0)

    # 2. Top-P (Nucleus) 过滤: 按降序保留累计概率刚好 >= top_p 的最小集合
    if 0.0 < top_p < 1.0:
        sorted_idx = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_idx]
        cum_probs = np.cumsum(sorted_probs)
        # 保留所有在首次超过 top_p 之前的词 (包含刚好跨过阈值的那个词)
        keep_sorted = np.ones_like(sorted_probs, dtype=bool)
        keep_sorted[1:] = cum_probs[:-1] < top_p
        mask = np.zeros_like(probs, dtype=bool)
        mask[sorted_idx[keep_sorted]] = True
        probs = np.where(mask, probs, 0.0)

    # 3. 重新归一化使概率和严格为 1
    return probs / np.sum(probs)


def verify_kv_cache_equivalence():
    """验证开启 KV Cache 增量解码与全量因果注意力重算的结果精确一致"""
    np.random.seed(0)
    T, d = 5, 4
    X = np.random.randn(T, d)
    W_Q, W_K, W_V = [np.random.randn(d, d) * 0.5 for _ in range(3)]

    # 方法 A: 无缓存, 第 T 步把全部 T 个词从头算一遍因果注意力
    Q_all, K_all, V_all = X @ W_Q, X @ W_K, X @ W_V
    scores = (Q_all @ K_all.T) / np.sqrt(d)
    scores = np.where(np.triu(np.ones((T, T), dtype=bool), k=1), -np.inf, scores)
    e_s = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    Z_full = (e_s / np.sum(e_s, axis=-1, keepdims=True)) @ V_all

    # 方法 B: KV Cache 逐步增量生成
    K_cache, V_cache = [], []
    Z_cached_steps = []
    for t in range(T):
        x_t = X[t : t + 1]                                  # 每次只输入 1 个新词: (1, d)
        q_t, k_t, v_t = x_t @ W_Q, x_t @ W_K, x_t @ W_V
        K_cache.append(k_t)
        V_cache.append(v_t)
        K_cat = np.vstack(K_cache)                          # (t+1, d)
        V_cat = np.vstack(V_cache)                          # (t+1, d)
        s_t = (q_t @ K_cat.T) / np.sqrt(d)                  # (1, t+1), 无需掩码
        w_t = softmax_with_temp(s_t[0], temperature=1.0)
        Z_cached_steps.append(w_t @ V_cat)

    Z_cached = np.vstack(Z_cached_steps)
    max_diff = np.max(np.abs(Z_full - Z_cached))
    print(f"全量重算 vs KV Cache 最大数值误差: {max_diff:.2e}")


if __name__ == "__main__":
    logits = [3.6, 2.7, 1.9]
    for T in [0.5, 1.0, 2.0]:
        p = softmax_with_temp(logits, temperature=T)
        print(f"T={T:<3} -> probs = {np.round(p * 100, 2)}%")
    p_topp = sample_top_k_top_p(logits, temperature=1.0, top_p=0.85)
    print(f"T=1.0, Top-P=0.85 -> probs = {np.round(p_topp * 100, 2)}%")
    verify_kv_cache_equivalence()
```

**工程注意点**：
1. **BPE 子词切分与字符级任务**：由于 BPE 将常见词根整体映射为单个整数 ID（如 `strawberry` 常被切为 `["str", "aw", "berry"]`），模型无法直接感知单词内部的单字符计数或倒序拼写，此类任务通常需要借助代码工具或显式字符拆解提示词。
2. **KV Cache 的适用阶段**：训练阶段已知完整目标序列，可通过单次大矩阵并行计算全部位置的因果注意力，不存在增量循环，因此 KV Cache 仅在推理阶段启用。
3. **不缓存 $Q$ 的原因**：根据 $z_t = \mathrm{Softmax}(q_t K_{1:t}^T / \sqrt{d_k}) V_{1:t}$，历史的查询向量 $q_1, \dots, q_{t-1}$ 在第 $t$ 步及之后不再参与任何计算，缓存 $Q$ 会造成不必要的显存浪费。

---

## 五、课后练习与延伸阅读

### 练习 1：温度参数极限定理（数学分析）
假设词表中存在唯一最大打分 $z_{i^*} > z_j$（对所有 $j \ne i^*$ 成立）。当 $T \to 0^+$ 和 $T \to +\infty$ 时，温度缩放后的概率分布 $p_i(T) = \frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}$ 分别收敛于什么分布？

<details>
<summary>查看解答</summary>

- 将分子分母同除以 $\exp(z_{i^*}/T)$，整理为：
  $$p_i(T) = \frac{\exp\big((z_i - z_{i^*})/T\big)}{1 + \sum_{j \ne i^*} \exp\big((z_j - z_{i^*})/T\big)}$$
- **当 $T \to 0^+$ 时**：对所有 $j \ne i^*$，因为 $z_j - z_{i^*} < 0$，$(z_j - z_{i^*})/T \to -\infty$，对应指数项趋近于 $0$。因此 $p_{i^*} \to 1$，其余 $p_j \to 0$，收敛为确定性的 One-Hot 分布（贪心解码）。
- **当 $T \to +\infty$ 时**：对所有 $i$，$(z_i - z_{i^*})/T \to 0$，对应 $\exp(0) = 1$。因此 $p_i(T) \to \frac{1}{V}$，收敛为词表上的均匀分布。

</details>

### 练习 2：Prefill 与 Decode 阶段的性能瓶颈（推理系统）
在对话推理服务中，用户提交一段 $2000$ Token 的背景文档（Prompt），模型生成 $50$ Token 的回答。系统将其分为 **Prefill（预填充）** 和 **Decode（逐词解码）** 两个阶段。请判断这两个阶段分别属于计算受限（Compute-Bound）还是显存带宽受限（Memory-Bound），并说明原因。

<details>
<summary>查看解答</summary>

- **Prefill 阶段（处理 2000 个 Prompt Token）属于计算受限（Compute-Bound）**：2000 个 Token 一次性并行输入网络，构成大规模矩阵乘矩阵（GEMM）运算；每次从显存读取模型权重后可被 2000 个 Token 共享复用，算术强度高，GPU 计算单元接近满载。
- **Decode 阶段（逐个生成 50 个 Token）属于显存带宽受限（Memory-Bound）**：每步仅输入 1 个新 Token，退化为向量乘矩阵（GEMV）运算；每生成一个 Token 仍需从 HBM 完整读取一遍模型权重与全部历史 KV Cache，访存时间远超算力计算时间。

</details>

### 练习 3：交叉熵与困惑度计算（基础计算）
某语言模型在包含 3 个词的测试句上，对真实词的预测概率依次为 $0.5,\; 0.25,\; 0.125$。请计算该句的平均交叉熵损失（自然对数）和困惑度 $\mathrm{PPL}$。

<details>
<summary>查看解答</summary>

- 直接由几何平均倒数公式求解困惑度：
  $$\mathrm{PPL} = \left(\frac{1}{0.5} \times \frac{1}{0.25} \times \frac{1}{0.125}\right)^{1/3} = (2 \times 4 \times 8)^{1/3} = 64^{1/3} = 4.0$$
- 平均交叉熵损失为：
  $$\mathcal{L} = \ln(\mathrm{PPL}) = \ln(4) = 2\ln(2) \approx 1.3863$$
  物理含义为该模型在该句上的平均等效分支因子为 4 个等概率候选词。

</details>

### 延伸阅读
- Jay Alammar 图解 GPT-2：[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- 3Blue1Brown 视觉解析大语言模型：[3Blue1Brown: Neural Networks Playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- 《动手学深度学习》在线中文教材：[Dive into Deep Learning (zh.d2l.ai)](https://zh.d2l.ai/)

---

> **导航**：[← 上一章：06.3 现代 Transformer 架构演进](../06_注意力机制与Transformer/06_3_现代Transformer架构演进_RMSNorm_SwiGLU_RoPE旋转位置编码与GQA.md) | [返回专栏总目录](../../README.md) | [在线练习中心](../../docs_html/exercises.html) | [下一节：07.2 大模型对齐之路：从 SFT 指令微调到 RLHF 与 DPO →](./07_2_大模型对齐之路_从SFT指令微调到RLHF与DPO直觉.md)
