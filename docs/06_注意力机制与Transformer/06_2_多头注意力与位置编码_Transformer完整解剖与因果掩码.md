> **导航**：[← 上一节：06.1 自注意力机制](./06_1_自注意力机制_QKV直觉与除以根号dk的概率方差证明.md) | [返回专栏总目录](../../README.md) | **当前：第 06 章 · 第 2 节** | [配套源码：`lab06_transformer_attention.py`](../../code_labs/lab06_transformer_attention.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：06.3 现代 Transformer 架构演进 →](./06_3_现代Transformer架构演进_RMSNorm_SwiGLU_RoPE旋转位置编码与GQA.md)

# 06.2 多头注意力与位置编码：Transformer 架构解剖与因果掩码

上一节推导了单头缩放点积自注意力机制的检索公式与方差缩放定理。要将其组装为完整的序列建模架构（Transformer），还需要解决三个关键设计问题：单一注意力分布无法同时表达多种语义依赖、纯点积运算对词元位置排列置换等变（无语序感知），以及自回归训练中的未来信息泄露。

本文按以下主线展开：
1. 推导多头注意力（Multi-Head Attention）的多子空间并行检索机制，完整追踪 `(B, T, d_model)` 到 `(B, h, T, d_k)` 再回归 `(B, T, d_model)` 的张量形状变换；
2. 证明自注意力的置换等变性，分析绝对整数/归一化位置编码缺陷，用三角函数和角公式零跳步证明正弦余弦位置编码的相对位移线性旋转性质，并衔接 RoPE 思想；
3. 手算因果掩码（Causal Masking）在 Softmax 前置 $-\infty$ 的三词算例，对比 Pre-LN 与 Post-LN 梯度通路及 FFN 键值记忆机制；
4. 给出纯 NumPy 多头因果注意力与位置编码实现及边界条件分析。

---

## 一、多头子空间投影与位置编码设计

### 1.1 单头分布约束与多头子空间并行检索

在单头自注意力中，输入 $X \in \mathbb{R}^{B \times T \times d_{\text{model}}}$ 仅通过一套投影矩阵 $(W^Q, W^K, W^V)$ 生成唯一的一组 $n \times n$ 注意力权重矩阵 $A$。由于 Softmax 约束每行权重之和为 $1$，当序列中存在多重结构关系时（例如代词对先行词的指代消解、主谓一致关系、局部修饰词依附），不同特征关系不得不在同一个注意力分布中相互竞争，且所有匹配共享同一投影度量空间。

**多头注意力（Multi-Head Attention）**将 $d_{\text{model}}$ 维空间均匀拆分为 $h$ 个独立的 $d_k = d_{\text{model}} / h$ 维子空间（例如 $d_{\text{model}} = 512,\; h = 8,\; d_k = 64$）。每个注意力头拥有独立的 $(W_i^Q, W_i^K, W_i^V)$ 投影矩阵，并行执行 $h$ 组检索后将结果沿特征维拼接并经过线性融合矩阵 $W^O$ 输出。总计算量与单头全维计算基本持平，却使模型能够在不同子空间并行捕获多类依赖关系。

### 1.2 自注意力的置换等变性与位置编码约束

观察单头自注意力公式 $\mathrm{Attention}(X) = \mathrm{Softmax}\!\left(\frac{(XW^Q)(XW^K)^T}{\sqrt{d_k}}\right) (XW^V)$，表达式中未包含任何与位置索引 $i, j$ 相关的显式项。设 $P \in \{0, 1\}^{T \times T}$ 为任意行置换矩阵（重排输入序列词元顺序），由于置换矩阵正交（$P^T P = I$）且可穿透逐行 Softmax，恒有：

$$\mathrm{SelfAttention}(P X) = P \cdot \mathrm{SelfAttention}(X)$$

即纯自注意力是一个**集合（Set）算子**，严格满足**置换等变性（Permutation Equivariance）**：若将“猫 追 鼠”重排为“鼠 追 猫”，输出张量中对应各词元的表示向量数值保持完全一致，仅按相同置换重新排列。

为注入位置信息，需在进入注意力层之前引入**位置编码（Positional Encoding）**。构造编码方案需规避两类常见朴素设计的缺陷：
1. **直接叠加整数索引（$0, 1, 2, \dots, T-1$）**：位置值无界，长序列下大索引值会淹没值域处于 $[-1, 1]$ 附近的词嵌入信号；同时在推理阶段面对超出训练最大长度的位置索引时泛化能力崩溃。
2. **归一化至区间 $[0, 1]$（$pos / T$）**：随序列总长度 $T$ 变化，相邻两词的位置差 $\Delta = 1/T$ 不断漂移（5 词句间距 $0.2$，100 词句间距 $0.01$），模型无法从中稳定提取相对间距特征。

因此，理想的位置编码需要满足：数值有界、对任意位置编码唯一、能表达固定的相对位移线性关系，并具备一定长度外推能力。

---

## 二、位置编码波形与 Transformer 架构全景

### 2.1 正弦余弦位置编码的多频结构

下图展示了不同位置 $pos$（横轴）在不同特征维度 $i$（纵轴）上的正弦余弦编码取值分布：

![正弦余弦位置编码波形动画](../../assets/gifs/06_positional_encoding_wave.gif)

低维分量对应高频波（波长短至 $2\pi \approx 6.28$），用于高分辨率区分相邻位置；高维分量对应低频波（波长延展至 $2\pi \times 10000 \approx 62831$），随位置缓慢变化，两者组合形成近似正交、无碰撞的位置指纹。

### 2.2 Transformer Encoder-Decoder 完整数据流

原论文 *Attention Is All You Need*（2017）的编解码器协同结构如下：

```mermaid
flowchart TB
    subgraph ENC["编码器 Encoder (堆叠 N=6 层)"]
        direction TB
        E_IN["输入词嵌入 + 位置编码 PE"] --> E_MHA["多头自注意力<br/>Multi-Head Self-Attention<br/>(双向可见: 无掩码)"]
        E_IN -.->|残差连接| E_AN1["Add & LayerNorm"]
        E_MHA --> E_AN1
        E_AN1 --> E_FFN["前馈网络 FFN<br/>d_model -> 4*d_model -> d_model"]
        E_AN1 -.->|残差连接| E_AN2["Add & LayerNorm"]
        E_FFN --> E_AN2
    end

    subgraph DEC["解码器 Decoder (堆叠 N=6 层)"]
        direction TB
        D_IN["目标词嵌入(右移一位) + 位置编码 PE"] --> D_MMHA["带因果掩码的多头自注意力<br/>Masked Multi-Head Self-Attention<br/>(上三角置 -inf, 屏蔽未来位置)"]
        D_IN -.->|残差连接| D_AN1["Add & LayerNorm"]
        D_MMHA --> D_AN1
        D_AN1 --> D_CA["交叉注意力 Cross-Attention<br/>Q 来自解码器, K/V 来自编码器"]
        D_AN1 -.->|残差连接| D_AN2["Add & LayerNorm"]
        D_CA --> D_AN2
        D_AN2 --> D_FFN["前馈网络 FFN<br/>d_model -> 4*d_model -> d_model"]
        D_AN2 -.->|残差连接| D_AN3["Add & LayerNorm"]
        D_FFN --> D_AN3
    end

    E_AN2 ==>|"编码输出作为 K 和 V"| D_CA
    D_AN3 --> OUT["线性层 Linear + Softmax -> 词表概率分布"]
```

---

## 三、数学推导、维度追踪与数值手算

### 3.1 多头注意力公式与 `(B, T, d)` 维度追踪

设输入张量维度为 $(B, T, d_{\text{model}})$，头数为 $h$，每头维度 $d_k = d_v = d_{\text{model}} / h$（经典配置 $d_{\text{model}} = 512,\; h = 8,\; d_k = 64$）。第 $i$ 个头的计算定义为：

$$\mathrm{head}_i = \mathrm{Attention}\!\left(X W_i^Q,\; X W_i^K,\; X W_i^V\right) = \mathrm{Softmax}\!\left(\frac{(X W_i^Q)(X W_i^K)^T}{\sqrt{d_k}}\right)(X W_i^V)$$

将 $h$ 个头的结果沿最后一维拼接，并乘以跨头输出融合矩阵 $W^O \in \mathbb{R}^{(h \cdot d_v) \times d_{\text{model}}}$：

$$\mathrm{MultiHead}(X) = \mathrm{Concat}(\mathrm{head}_1, \mathrm{head}_2, \dots, \mathrm{head}_h)\, W^O$$

工程实现中，不通过 `for` 循环逐头计算，而是将所有头权重合并为整块投影矩阵 $W^Q, W^K, W^V \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$，配合 `reshape` 与维度转置实现单次批量矩阵乘法并行计算：

| 计算阶段 | 操作说明 | 张量形状（符号） | 张量形状（$B=2, T=10, d_{\text{model}}=512, h=8$） |
| :--- | :--- | :--- | :--- |
| 1. 输入张量 | 词嵌入叠加位置编码 | $(B, T, d_{\text{model}})$ | $(2, 10, 512)$ |
| 2. 合并投影 | 乘以大矩阵 $W^Q, W^K, W^V$ | $(B, T, d_{\text{model}})$ | $(2, 10, 512)$ |
| 3. 切分多头 | `reshape` + `transpose(1, 2)` | $(B, h, T, d_k)$ | $(2, 8, 10, 64)$ |
| 4. 注意力打分 | $(Q K^T) / \sqrt{d_k}$ | $(B, h, T, T)$ | $(2, 8, 10, 10)$ |
| 5. 概率归一化 | 沿最后一维 Softmax | $(B, h, T, T)$ | $(2, 8, 10, 10)$ |
| 6. 加权聚合 | $\mathrm{Weights} \cdot V$ | $(B, h, T, d_v)$ | $(2, 8, 10, 64)$ |
| 7. 还原拼接 | `transpose(1, 2)` + `reshape` | $(B, T, h \cdot d_v)$ | $(2, 10, 512)$ |
| 8. 跨头融合 | 乘以 $W^O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ | $(B, T, d_{\text{model}})$ | $(2, 10, 512)$ |

拼接后需再乘 $W^O$ 的原因在于：仅拼接时第 $i$ 个头的特征被严格隔离在索引 `[i*d_v : (i+1)*d_v]` 切片内；乘以 $W^O$ 使输出的每个维度均可线性融合全部 $h$ 个头提取的信息。

### 3.2 正弦余弦位置编码与相对位移线性旋转证明

原论文定义位置 $pos \in \{0, 1, 2, \dots\}$ 在偶数维 $2i$ 与奇数维 $2i+1$ 上的编码值为（$i = 0, \dots, d_{\text{model}}/2 - 1$）：

$$PE_{(pos,\; 2i)} = \sin\!\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right), \qquad PE_{(pos,\; 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)$$

记第 $i$ 组二维子空间的角频率常数 $\omega_i = \frac{1}{10000^{2i / d_{\text{model}}}}$，则该组二维编码向量为：

$$PE^{(i)}_{pos} = \begin{bmatrix} \sin(\omega_i \cdot pos) \\ \cos(\omega_i \cdot pos) \end{bmatrix}$$

**定理：对于任意固定偏移量 $k$，位置 $pos + k$ 的编码 $PE_{pos+k}$ 可表示为 $PE_{pos}$ 的一个仅依赖 $k$ 而与绝对位置 $pos$ 无关的线性正交变换。**

**证明**：应用三角函数和角公式 $\sin(\alpha+\beta)=\sin\alpha\cos\beta+\cos\alpha\sin\beta$ 与 $\cos(\alpha+\beta)=\cos\alpha\cos\beta-\sin\alpha\sin\beta$，令 $\alpha = \omega_i \cdot pos$、$\beta = \omega_i k$：

$$\begin{aligned}
\sin\!\big(\omega_i(pos + k)\big) &= \cos(\omega_i k)\cdot \sin(\omega_i \cdot pos) + \sin(\omega_i k)\cdot \cos(\omega_i \cdot pos) \\
\cos\!\big(\omega_i(pos + k)\big) &= -\sin(\omega_i k)\cdot \sin(\omega_i \cdot pos) + \cos(\omega_i k)\cdot \cos(\omega_i \cdot pos)
\end{aligned}$$

写成 $2 \times 2$ 矩阵乘法形式：

$$\begin{bmatrix} \sin(\omega_i(pos+k)) \\ \cos(\omega_i(pos+k)) \end{bmatrix} = \underbrace{\begin{bmatrix} \cos(\omega_i k) & \sin(\omega_i k) \\ -\sin(\omega_i k) & \cos(\omega_i k) \end{bmatrix}}_{R_i(k)} \begin{bmatrix} \sin(\omega_i \cdot pos) \\ \cos(\omega_i \cdot pos) \end{bmatrix}$$

矩阵 $R_i(k)$ 为标准的二维正交旋转矩阵（$\det R_i(k) = 1$），且其元素完全独立于绝对位置 $pos$。将各组子空间拼成块对角矩阵 $M_k$，即得全局线性关系 $PE_{pos+k} = M_k \cdot PE_{pos}$，从而便于线性投影层直接捕获相对偏移量 $k$。

> **现代大模型演进衔接——RoPE（Rotary Position Embedding）**：
> 原始 Transformer 将 $PE$ 加在输入向量 $x$ 上，点积展开 $(x_m + PE_m)^T W_Q^T W_K (x_n + PE_n)$ 包含四项耦合交叉项且随层数加深而衰减。LLaMA、Qwen、DeepSeek 等现代模型采用的 RoPE 直接在每层注意力计算 $q_m, k_n$ 后分别施加位置旋转变换 $\tilde{q}_m = R(m\theta)\, q_m$ 与 $\tilde{k}_n = R(n\theta)\, k_n$，利用正交旋转群性质 $R(\alpha)^T R(\beta) = R(\beta - \alpha)$，使点积结果严格仅依赖相对距离 $(n - m)$：
> $$\tilde{q}_m^T \tilde{k}_n = q_m^T R(m\theta)^T R(n\theta)\, k_n = q_m^T R\big((n - m)\theta\big)\, k_n$$

### 3.3 位置编码与旋转变换数值手算

设 $d_{\text{model}} = 4$（对应两组二维子空间 $i=0, 1$），计算 $pos = 0, 1, 2$ 的位置编码：
1. **角频率**：$\omega_0 = 10000^{0} = 1.0$，$\omega_1 = 10000^{-2/4} = 0.01$。
2. **位置编码向量（弧度制，保留 4 位小数）**：
   - $PE_0 = [\sin 0,\; \cos 0,\; \sin 0,\; \cos 0] = [0.0000,\; 1.0000,\; 0.0000,\; 1.0000]$
   - $PE_1 = [\sin 1,\; \cos 1,\; \sin 0.01,\; \cos 0.01] = [0.8415,\; 0.5403,\; 0.0100,\; 1.0000]$
   - $PE_2 = [\sin 2,\; \cos 2,\; \sin 0.02,\; \cos 0.02] = [0.9093,\; -0.4161,\; 0.0200,\; 0.9998]$
3. **验证线性旋转（检验 $k=1$ 时 $R_0(1)\cdot PE_1^{(0)} = PE_2^{(0)}$）**：
   $$R_0(1) \cdot PE_1^{(0)} = \begin{bmatrix} 0.5403 & 0.8415 \\ -0.8415 & 0.5403 \end{bmatrix} \begin{bmatrix} 0.8415 \\ 0.5403 \end{bmatrix} = \begin{bmatrix} 0.45466 + 0.45466 \\ -0.70812 + 0.29192 \end{bmatrix} = \begin{bmatrix} 0.9093 \\ -0.4162 \end{bmatrix}$$
   与 $PE_2^{(0)} = [0.9093,\; -0.4161]^T$ 在四舍五入精度内吻合。

### 3.4 因果掩码（Causal Masking）与三词矩阵手算

在自回归解码器训练阶段，为了并行计算全句所有位置的下一词预测损失，需在注意力打分中严格屏蔽未来词元位置（禁止 $i$ 位置看到 $j > i$ 的位置）。定义上三角因果掩码矩阵 $M \in \mathbb{R}^{T \times T}$：

$$M_{ij} = \begin{cases} 0, & j \le i \quad (\text{允许访问当前及历史位置}) \\ -\infty, & j > i \quad (\text{屏蔽未来位置}) \end{cases}$$

接续 06.1 节的 3 词算例缩放分数矩阵 $S_{\text{scaled}}$，叠加掩码 $M$ 后得到：

$$S_{\text{masked}} = S_{\text{scaled}} + M = \begin{bmatrix} 0.7071 & 0.0000 & 0.7071 \\ 1.4142 & 0.7071 & 2.1213 \\ 2.1213 & 0.7071 & 2.8284 \end{bmatrix} + \begin{bmatrix} 0 & -\infty & -\infty \\ 0 & 0 & -\infty \\ 0 & 0 & 0 \end{bmatrix} = \begin{bmatrix} 0.7071 & -\infty & -\infty \\ 1.4142 & 0.7071 & -\infty \\ 2.1213 & 0.7071 & 2.8284 \end{bmatrix}$$

利用 $\lim_{x \to -\infty} e^x = 0$，逐行计算 Softmax 得到因果注意力权重：
- **第 1 行（“猫”）**：分子 $[2.0281,\; 0,\; 0]$，归一化为 $[1.0000,\; 0.0000,\; 0.0000]$。
- **第 2 行（“追”）**：分子 $[4.1133,\; 2.0281,\; 0]$，分母 $4.1133 + 2.0281 = 6.1414$，得 $a_{21} = 4.1133 / 6.1414 \approx 0.6698$，$a_{22} = 2.0281 / 6.1414 \approx 0.3302$，$a_{23} = 0.0000$，可见位置概率之和仍严格为 $1.0000$。
- **第 3 行（“鼠”）**：保持 $[0.3057,\; 0.0743,\; 0.6200]$。

**不能用 $0$ 替代 $-\infty$，也不应在 Softmax 后直接置零**：
1. 若在 Softmax 前将上三角分数置为 $0$，则 $e^0 = 1 \neq 0$，未来词元仍会分配到非零概率，导致信息泄露；
2. 若在 Softmax 之后直接对上三角权重清零，剩余可见权重之和不再等于 $1$（如第 2 行和变为 $0.2840 + 0.1400 = 0.4240$），破坏概率归一化且需要额外重归一；在 Softmax 前加 $-\infty$ 可在一次运算内自动完成清零、剩余项重归一化与对应梯度阻断。

### 3.5 Pre-LN 残差结构与 FFN 参数机理

1. **Post-LN vs Pre-LN**：
   - **Post-LN（2017 原版）**：$x_{l+1} = \mathrm{LayerNorm}\big(x_l + \mathrm{SubLayer}(x_l)\big)$，残差主干被归一化层截断重缩放，深层模型在训练初期梯度方差大，高度依赖学习率预热（Warmup）；
   - **Pre-LN（现代主流）**：$x_{l+1} = x_l + \mathrm{SubLayer}\big(\mathrm{LayerNorm}(x_l)\big)$，主干路径 $x_l \to x_{l+1}$ 保持无阻断的恒等加法捷径，显著提升了深层网络的训练稳定性。
2. **逐位置前馈网络（FFN）**：
   $$\mathrm{FFN}(x) = \mathrm{GELU}(x W_1 + b_1)\, W_2 + b_2$$
   其中 $W_1 \in \mathbb{R}^{d_{\text{model}} \times 4 d_{\text{model}}}$ 先将特征升维 4 倍，再由 $W_2 \in \mathbb{R}^{4 d_{\text{model}} \times d_{\text{model}}}$ 投影回原维度。FFN 占据标准 Transformer 约三分之二的参数量：自注意力层负责在不同词元位置间进行条件权重聚合，而逐位置 FFN 则在每个位置内部作为键值记忆网络（$W_1$ 对应特征模式检测键，$W_2$ 对应向输出空间写入的特征记忆值）补充静态事实知识。

---

## 四、NumPy 实现与工程注意点

下面用纯 NumPy 实现正弦余弦位置编码与支持批处理 `(B, T, d_model)` 的多头因果自注意力模块；完整实验见 [`lab06_transformer_attention.py`](../../code_labs/lab06_transformer_attention.py)。

```python
import numpy as np


def softmax(x, axis=-1):
    # 减去每行最大值防止 exp 溢出，且兼容含 -np.inf 的元素
    x_max = np.max(x, axis=axis, keepdims=True)
    e_x = np.exp(x - x_max)
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


def positional_encoding(seq_len, d_model):
    """生成正弦余弦位置编码矩阵, 形状 (seq_len, d_model)"""
    pos = np.arange(seq_len)[:, np.newaxis]              # (seq_len, 1)
    i = np.arange(0, d_model, 2)[np.newaxis, :]          # 偶数维索引 2i: (1, d_model/2)
    # 数学等价写法: 1 / 10000^(2i/d_model) = exp(-2i/d_model * ln(10000))
    angle_rates = np.exp(-i * np.log(10000.0) / d_model)
    angles = pos * angle_rates                           # 广播为 (seq_len, d_model/2)

    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angles)                         # 偶数维填 sin
    pe[:, 1::2] = np.cos(angles)                         # 奇数维填 cos
    return pe


def multi_head_causal_attention(X, W_Q, W_K, W_V, W_O, num_heads, causal=True):
    """
    X: (B, n, d_model)
    W_Q, W_K, W_V, W_O: (d_model, d_model)
    """
    B, n, d_model = X.shape
    assert d_model % num_heads == 0
    d_k = d_model // num_heads

    # 1. 线性投影: (B, n, d_model)
    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V

    # 2. 切分多头: (B, n, h, d_k) -> 转置为 (B, h, n, d_k)
    Q = Q.reshape(B, n, num_heads, d_k).transpose(0, 2, 1, 3)
    K = K.reshape(B, n, num_heads, d_k).transpose(0, 2, 1, 3)
    V = V.reshape(B, n, num_heads, d_k).transpose(0, 2, 1, 3)

    # 3. 缩放点积打分: (B, h, n, n)
    scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(d_k)

    # 4. 因果掩码: 在 Softmax 前给严格上三角加上 -inf
    if causal:
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)

    # 5. Softmax 权重与加权求和: (B, h, n, d_k)
    attn_weights = softmax(scores, axis=-1)
    out = attn_weights @ V

    # 6. 拼接多头: (B, h, n, d_k) -> (B, n, h, d_k) -> (B, n, d_model)
    out = out.transpose(0, 2, 1, 3).reshape(B, n, d_model)

    # 7. 乘以输出融合矩阵 W_O
    return out @ W_O, attn_weights


if __name__ == "__main__":
    # 验证手算位置编码数值 (seq_len=3, d_model=4)
    pe = positional_encoding(seq_len=3, d_model=4)
    print("Positional Encoding (pos=0,1,2; d_model=4):\n", np.round(pe, 4))

    # 验证多头因果注意力张量维度与掩码清零效果
    np.random.seed(42)
    B, n, d_model, h = 1, 4, 8, 2
    X = np.random.randn(B, n, d_model) + positional_encoding(n, d_model)
    W_Q, W_K, W_V, W_O = [np.random.randn(d_model, d_model) * 0.2 for _ in range(4)]
    Y, weights = multi_head_causal_attention(X, W_Q, W_K, W_V, W_O, num_heads=h, causal=True)
    print("Output shape:", Y.shape)
    print("Head 0 causal attention weights:\n", np.round(weights[0, 0], 4))
```

**工程注意点**：
1. **多头数量不改变总参数量**：只要保持 $h \cdot d_{\text{head}} = d_{\text{model}}$，多头注意力层总参数量恒定为 $4 d_{\text{model}}^2$（对应 $W^Q, W^K, W^V, W^O$，不含偏置），与头数 $h$ 无关。但单头维度 $d_{\text{head}}$ 过小会限制每个子空间的度量表达能力，实践中常保持 $d_{\text{head}} = 64$ 或 $128$。
2. **位置编码相加而非拼接**：原版位置编码与词嵌入向量直接逐元素相加而非拼接。在高维向量空间中，随机方向近似正交，模型可将部分正交子空间分配给语义表征、另一部分分配给位置表征，从而避免拼接操作引入的维度翻倍与额外投影参数开销。
3. **训练与 Prefill 阶段依赖因果掩码**：在并行训练（Teacher Forcing）与推理首字预填充（Prefill）阶段，由于整段序列同时输入，必须通过因果掩码防止历史位置读取未来词元；而在逐词增量解码（Decode）阶段，单步仅传入最新一个词元的 Query 与历史 KV Cache 计算点积，所有缓存键值均位于当前时刻之前，无需上三角掩码屏蔽。

---

## 五、课后练习与延伸阅读

### 练习 1：有无因果掩码下的置换等变性差异
若在 Transformer Encoder 输入端移除位置编码（$PE = 0$），将序列 `["I", "love", "deep", "learning"]` 重排为 `["learning", "I", "deep", "love"]`，Encoder 输出会如何变化？若在带因果掩码的 Decoder 中移除位置编码，输出是否仍满足完全置换等变？

<details>
<summary>查看解答</summary>

1. **Encoder（无因果掩码）**：严格满足置换等变性。输出向量集合数值完全不变，仅按照新排列顺序 `["learning", "I", "deep", "love"]` 重新排列位置。
2. **Decoder（带因果掩码）**：不再满足置换等变性。由于掩码矩阵下三角非对称，第 1 个位置仅能注意自身（1 个词元），第 4 个位置可注意全部 4 个词元，导致不同位置的上下文窗口大小存在固有不对称性。不过显式注入位置编码（如 RoPE）仍对精确相对距离建模与长程泛化十分关键。

</details>

### 练习 2：正弦余弦成对出现对线性旋转性质的必要性
在正弦余弦位置编码中，若删除奇数维的 $\cos(\omega_i \cdot pos)$ 分量、仅保留偶数维的 $\sin(\omega_i \cdot pos)$，是否仍能将 $PE_{pos+k}$ 表示为 $PE_{pos}$ 的纯线性变换？说明理由。

<details>
<summary>查看解答</summary>

不能。由三角和角公式 $\sin(\omega_i \cdot pos + \omega_i k) = \sin(\omega_i \cdot pos)\cos(\omega_i k) + \cos(\omega_i \cdot pos)\sin(\omega_i k)$ 可知，表示位移 $k$ 后的正弦项同时依赖原位置的 $\sin(\omega_i \cdot pos)$ 与 $\cos(\omega_i \cdot pos)$。若仅保留 $\sin$，由于 $\cos(\theta) = \pm\sqrt{1 - \sin^2(\theta)}$ 是非线性且符号不确定的函数，无法通过线性乘法从单一正弦值推导出位移后的取值。正弦与余弦成对出现构成了二维旋转群 $SO(2)$ 的闭合线性表示。

</details>

### 练习 3：全掩码行导致的 Softmax 数值 `NaN` 规避
在计算 $\mathrm{Softmax}(S + M)$ 时，若因 Padding 掩码配置将某一行全部元素置为 $-\infty$，执行数值稳定实现 `exp(x - max(x))` 会产生什么数值异常？工程上如何规避？

<details>
<summary>查看解答</summary>

1. **异常原因**：当整行元素均为 `-np.inf` 时，`max(x) = -np.inf`，计算 `x - max(x)` 会产生 `(-np.inf) - (-np.inf) = NaN`，随后在反向传播中污染所有梯度和参数。
2. **规避方案**：
   - 在因果掩码下主对角线（自身位置）为 $0$，不会出现全行被屏蔽的情况；
   - 处理 Padding Mask 时，可使用极大的有限负数（如 FP32 下 `-1e9`，FP16 下使用 `-1e4` 或 `torch.finfo(dtype).min`）替代 $-\infty$，或在计算后将对应 Padding 行输出显式置零。

</details>

### 延伸阅读
- Jay Alammar 图解 Transformer：The Illustrated Transformer：[https://jalammar.github.io/illustrated-transformer/](https://jalammar.github.io/illustrated-transformer/)
- 3Blue1Brown 深度学习视觉系列（Multi-Head Attention 与 FFN 可视化）：[https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- 《动手学深度学习（D2L 中文版）》第 10 章 注意力机制与 Transformer 实现：[https://zh.d2l.ai/](https://zh.d2l.ai/)
- Stanford CS231n 课程讲义：[https://cs231n.github.io/](https://cs231n.github.io/)

---

> **章节导航**：[← 上一节：06.1 自注意力机制](./06_1_自注意力机制_QKV直觉与除以根号dk的概率方差证明.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab06_transformer_attention.py`](../../code_labs/lab06_transformer_attention.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：06.3 现代 Transformer 架构演进 →](./06_3_现代Transformer架构演进_RMSNorm_SwiGLU_RoPE旋转位置编码与GQA.md)
