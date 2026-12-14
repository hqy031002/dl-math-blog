> **导航**：[← 上一章：05.3 Seq2Seq 与注意力机制](../05_循环神经网络RNN与LSTM/05_3_Seq2Seq编码器解码器与注意力诞生_从机器翻译到束搜索BeamSearch.md) | [返回专栏总目录](../../README.md) | **当前：第 06 章 · 第 1 节** | [配套源码：`lab06_transformer_attention.py`](../../code_labs/lab06_transformer_attention.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：06.2 多头注意力与位置编码 →](./06_2_多头注意力与位置编码_Transformer完整解剖与因果掩码.md)

# 06.1 自注意力机制：QKV 检索接口与除以 $\sqrt{d_k}$ 的概率方差证明

在上一章分析 Seq2Seq 架构时可以看到，尽管外挂注意力机制消除了固定长度上下文向量的瓶颈，编码器与解码器内部依然依赖按时间步串行执行的 LSTM。2017 年论文 *Attention Is All You Need* 彻底移除了循环结构，完全基于**自注意力机制（Self-Attention）**构建序列模型，实现了任意两位置间 $O(1)$ 步长的直接交互与全序列并行矩阵计算。

本文按以下主线展开：
1. 对比 RNN 与 Self-Attention 的复杂度与信息路径长度，建立 **Query / Key / Value 连续键值对软检索接口**与三组独立线性投影的代数必要性；
2. 全程追踪 `(B, T, d)` 矩阵运算维度与计算流；
3. 零跳步证明 $\mathrm{Var}(q^T k) = d_k$，并结合 Softmax 雅可比矩阵量化未缩放点积引发的梯度饱和问题；
4. 用 3 词 $\times$ 2 维矩阵算例逐行手算全流程，并附上纯 NumPy 实现与蒙特卡洛方差验证。

---

## 一、从循环递推到键值对软检索接口

### 1.1 序列建模范式对比：RNN vs Self-Attention

在长度为 $n$、隐层维度为 $d$ 的序列上，循环网络与自注意力机制的结构差异如下：

| 对比维度 | 循环神经网络 (RNN / LSTM) | 自注意力机制 (Self-Attention) |
| :--- | :--- | :--- |
| **任意两位置最大路径长度** | $O(n)$（需经 $n$ 步递推传递） | $O(1)$（任意两位置直接计算点积关联） |
| **时间维并行度** | 顺序串行（$t$ 步依赖 $t-1$ 步输出） | 全序列并行（可归约为高算术密度 GEMM） |
| **每层理论计算量** | $O(n \cdot d^2)$ | $O(n^2 \cdot d)$（当 $n < d$ 时计算量低于 RNN） |
| **长距依赖捕获** | 受限于固定容量状态压缩与步长衰减 | 直接建立全局加权关联，无递推衰减 |

### 1.2 Query / Key / Value 键值对软检索接口

自注意力层可形式化为一个**可微的连续键值对检索接口（Soft Key-Value Retrieval）**。

在离散字典检索 `table.get(query)` 中，输入一个查询键 `query`，程序比对索引键 `key` 是否精确相等，命中后返回唯一的 `value`。由于精确匹配不可导，自注意力将其推广为连续空间上的加权检索：
- **Query（$Q$，查询矩阵）**：每个词元发出的检索特征向量，用于表达当前位置需要从上下文提取何种信息；
- **Key（$K$，键矩阵）**：每个词元对外暴露的索引特征向量，用于与传入的 Query 计算点积匹配度；
- **Value（$V$，值矩阵）**：每个词元实际承载并被聚合输出的语义内容向量。

对于第 $i$ 个位置，先计算 $q_i$ 与序列中所有位置 $k_j$ 的内积兼容度分数，经 Softmax 归一化为和为 $1$ 的概率分布 $\alpha_{ij}$，再对所有 $v_j$ 求期望加权和作为输出 $z_i = \sum_{j=1}^n \alpha_{ij} v_j$。

### 1.3 为何需要三个独立投影矩阵 $W^Q, W^K, W^V$

在“自”注意力中，$Q, K, V$ 均由同一输入矩阵 $X \in \mathbb{R}^{n \times d_{\text{model}}}$ 线性投影得到。若省略投影矩阵直接令 $Q = K = V = X$，会导致三项代数与表达缺陷：

1. **强制对称的注意力分数**：直接内积 $x_i^T x_j = x_j^T x_i$ 满足交换律，使得打分矩阵必然对称。而自然语言与序列依赖本质上是非对称的（例如代词“它”对先行词“猫”的依赖权重，与“猫”对“它”的权重通常不同）。引入 $W^Q \neq W^K$ 使 $(X W^Q)(X W^K)^T$ 成为一般非对称矩阵，从而具备刻画有向句法与语义依赖的能力。
2. **自内积占优倾向**：若 $Q = K = X$，当输入向量模长相近时，由 Cauchy-Schwarz 不等式，自身与自身的内积 $\|x_i\|_2^2 \ge x_i^T x_j$ 往往在整行中占据主导，使 Softmax 权重过度集中于主对角线，抑制对其他上下文位置的信息聚合。
3. **解耦匹配空间与内容空间**：$W^Q, W^K$ 将输入特征映射到专用于相似度匹配的 $d_k$ 维度量空间，而 $W^V$ 则独立投影出适合向上层传递的 $d_v$ 维内容表征，避免匹配需求干扰输出特征的语义结构。

---

## 二、矩阵维度追踪与计算流全景

### 2.1 注意力权重矩阵动态演化

下图展示序列中各个位置的 Query 与全部 Key 计算相似度得分，经缩放与 Softmax 生成注意力权重矩阵，再加权汇聚 Value 向量的计算过程：

![自注意力机制热力图动态过程](../../assets/gifs/06_self_attention_matrix.gif)

### 2.2 缩放点积计算流与 `(B, T, d)` 维度追踪

```mermaid
flowchart LR
    X["输入张量 X<br/>(B, T, d_model)"] --> WQ["乘 W^Q -> Q<br/>(B, T, d_k)"]
    X --> WK["乘 W^K -> K<br/>(B, T, d_k)"]
    X --> WV["乘 W^V -> V<br/>(B, T, d_v)"]

    WQ --> MAT1["批量点积 Q K^T<br/>(B, T, T)"]
    WK --> MAT1
    MAT1 --> SCALE["除以 sqrt(d_k)<br/>保持打分方差为 1"]
    SCALE --> SM["沿最后一维 Softmax<br/>权重矩阵 A (B, T, T)"]
    SM --> MAT2["批量矩阵乘 A V<br/>(B, T, d_v)"]
    WV --> MAT2
    MAT2 --> Z["输出张量 Z<br/>(B, T, d_v)"]
```

在批处理张量（批大小 $B$、序列长度 $T$、模型维度 $d_{\text{model}}$）下，每步矩阵乘法维度变化汇总如下：

| 计算步骤 | 运算表达式 | 输入张量维度 | 输出张量维度 |
| :--- | :--- | :--- | :--- |
| 1. 线性投影 | $Q = XW^Q,\; K = XW^K,\; V = XW^V$ | $X:(B, T, d_{\text{model}})$ | $Q,K:(B, T, d_k)$，$V:(B, T, d_v)$ |
| 2. 相似度打分 | $S = Q K^\top$（对 $K$ 转置最后两维） | $(B, T, d_k) \times (B, d_k, T)$ | $S:(B, T, T)$ |
| 3. 方差缩放 | $S_{\text{scaled}} = S / \sqrt{d_k}$ | $(B, T, T)$ | $S_{\text{scaled}}:(B, T, T)$ |
| 4. 概率归一化 | $A = \mathrm{Softmax}(S_{\text{scaled}}, \text{axis}=-1)$ | $(B, T, T)$ | $A:(B, T, T)$，每行和为 $1$ |
| 5. 加权汇聚 | $Z = A V$ | $(B, T, T) \times (B, T, d_v)$ | $Z:(B, T, d_v)$ |

---

## 三、数学推导：方差证明与三词矩阵手算

### 3.1 缩放点积自注意力公式

对于单样本序列矩阵 $X \in \mathbb{R}^{n \times d_{\text{model}}}$，经可学习投影矩阵 $W^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$、$W^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$、$W^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$ 映射后：

$$Q = X W^Q \in \mathbb{R}^{n \times d_k}, \qquad K = X W^K \in \mathbb{R}^{n \times d_k}, \qquad V = X W^V \in \mathbb{R}^{n \times d_v}$$

**缩放点积注意力（Scaled Dot-Product Attention）**定义为：

$$\mathrm{Attention}(Q, K, V) = \mathrm{Softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

其中 $\mathrm{Softmax}$ 沿矩阵最后一维（逐行）独立执行，保证第 $i$ 个位置对全序列的注意力权重非负且总和为 $1$：

$$a_{ij} = \frac{\exp\!\left(\frac{q_i \cdot k_j}{\sqrt{d_k}}\right)}{\sum_{m=1}^{n} \exp\!\left(\frac{q_i \cdot k_m}{\sqrt{d_k}}\right)}, \qquad z_i = \sum_{j=1}^{n} a_{ij} v_j$$

### 3.2 概率方差证明：为什么必须除以 $\sqrt{d_k}$

当特征维度 $d_k$ 增大时，未经缩放的点积幅度随之膨胀，从而将 Softmax 推向梯度饱和区。下面仅利用概率论基本性质给出完整推导。

**第一步：建立分量独立同分布假设**
假设经过合理初始化与归一化后，查询向量 $q = (q_1, \dots, q_{d_k})^T$ 与键向量 $k = (k_1, \dots, k_{d_k})^T$ 的各个分量均为相互独立的随机变量，且满足零均值与单位方差：

$$\mathbb{E}[q_i] = 0,\quad \mathrm{Var}(q_i) = 1; \qquad \mathbb{E}[k_i] = 0,\quad \mathrm{Var}(k_i) = 1 \qquad (i = 1, 2, \dots, d_k)$$

定义内积随机变量为：

$$S = q^T k = \sum_{i=1}^{d_k} q_i k_i$$

**第二步：求点积期望 $\mathbb{E}[S]$**
由于 $q_i$ 与 $k_i$ 相互独立，乘积的期望等于期望的乘积；再由期望线性性：

$$\mathbb{E}[q_i k_i] = \mathbb{E}[q_i]\cdot \mathbb{E}[k_i] = 0 \implies \mathbb{E}[S] = \sum_{i=1}^{d_k} \mathbb{E}[q_i k_i] = 0$$

**第三步：求单项乘积方差 $\mathrm{Var}(q_i k_i)$**
由方差定义 $\mathrm{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$ 及 $q_i^2$ 与 $k_i^2$ 的独立性：

$$\mathrm{Var}(q_i k_i) = \mathbb{E}\!\left[q_i^2 k_i^2\right] - \Big(\mathbb{E}[q_i k_i]\Big)^2 = \mathbb{E}[q_i^2]\cdot \mathbb{E}[k_i^2] - 0$$

由 $\mathbb{E}[X^2] = \mathrm{Var}(X) + (\mathbb{E}[X])^2$，得 $\mathbb{E}[q_i^2] = 1$、$\mathbb{E}[k_i^2] = 1$，故：

$$\mathrm{Var}(q_i k_i) = 1 \times 1 = 1$$

**第四步：求总点积方差 $\mathrm{Var}(S)$ 与标准差**
各维度乘积项 $q_i k_i$ 之间相互独立（协方差为 $0$），故和的方差等于方差之和：

$$\mathrm{Var}(S) = \mathrm{Var}\!\left(\sum_{i=1}^{d_k} q_i k_i\right) = \sum_{i=1}^{d_k} \mathrm{Var}(q_i k_i) = d_k, \qquad \sigma(S) = \sqrt{d_k}$$

**第五步：缩放因子的确定**
由方差的数乘性质 $\mathrm{Var}(c \cdot S) = c^2 \mathrm{Var}(S)$，令 $\tilde{S} = \frac{S}{\sqrt{d_k}}$：

$$\mathbb{E}[\tilde{S}] = 0, \qquad \mathrm{Var}(\tilde{S}) = \left(\frac{1}{\sqrt{d_k}}\right)^{\!2} \mathrm{Var}(S) = \frac{1}{d_k} \cdot d_k = \mathbf{1}$$

- 若不除以 $\sqrt{d_k}$：当 $d_k = 512$ 时，点积标准差达 $\sqrt{512} \approx 22.63$，打分极易落入 $[-30, +30]$ 范围；
- 若误除以 $d_k$：方差缩小至 $1/d_k \approx 0.002$，打分集中在 $0$ 附近，Softmax 退化为近似均匀平均；
- 除以 $\sqrt{d_k}$ 使输入 Softmax 的打分方差在任意维度下均严格稳定为 $1$。

**第六步：Softmax 雅可比梯度饱和定量对比**
对于向量 $z = (z_1, \dots, z_n)$ 经 Softmax 输出概率 $p_i = \frac{e^{z_i}}{\sum_m e^{z_m}}$，其雅可比矩阵元素为：

$$\frac{\partial p_i}{\partial z_j} = \begin{cases} p_i(1 - p_i), & i = j \\ -p_i p_j, & i \ne j \end{cases}$$

对比二元打分 $[1, 0]$ 与放大 $\sqrt{512} \approx 22.6$ 倍后的未缩放打分 $[22.6, 0]$：
- **缩放后 $[1, 0]$**：$p_1 = \frac{e^1}{e^1+1} \approx 0.731$，$p_2 \approx 0.269$，对角偏导 $p_1(1 - p_1) \approx \mathbf{0.197}$，梯度处于有效更新区间；
- **未缩放 $[22.6, 0]$**：$e^{22.6} \approx 6.53 \times 10^9$，$p_1 \approx 0.99999999985$，$p_2 \approx 1.53 \times 10^{-10}$，对角偏导 $p_1(1 - p_1) \approx \mathbf{1.53 \times 10^{-10}}$，梯度衰减了约 9 个数量级，使 $W^Q, W^K$ 几乎停止参数更新。

### 3.3 三词矩阵全流程数值手算

取 3 个词元组成的短句 `["猫", "追", "鼠"]`（$T = 3$），设定特征维度 $d_{\text{model}} = d_k = d_v = 2$。给定输入矩阵 $X \in \mathbb{R}^{3 \times 2}$ 与权重矩阵：

$$X = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}\begin{array}{l} \leftarrow \text{猫} \\ \leftarrow \text{追} \\ \leftarrow \text{鼠} \end{array}, \qquad W^Q = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}, \qquad W^K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \qquad W^V = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}$$

**第 1 步：线性投影计算 $Q = X W^Q$、$K = X W^K$、$V = X W^V$**

$$Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 2 & 1 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \\ 1 & 2 \end{bmatrix}, \qquad V = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 1 & 2 \end{bmatrix}$$

**第 2 步：计算点积得分矩阵 $S = Q K^T \in \mathbb{R}^{3 \times 3}$**

$$S = Q K^T = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 2 & 1 \end{bmatrix}\begin{bmatrix} 1 & 0 & 1 \\ 1 & 1 & 2 \end{bmatrix} = \begin{bmatrix} 1\cdot 1 + 0\cdot 1 & 1\cdot 0 + 0\cdot 1 & 1\cdot 1 + 0\cdot 2 \\ 1\cdot 1 + 1\cdot 1 & 1\cdot 0 + 1\cdot 1 & 1\cdot 1 + 1\cdot 2 \\ 2\cdot 1 + 1\cdot 1 & 2\cdot 0 + 1\cdot 1 & 2\cdot 1 + 1\cdot 2 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 1 \\ 2 & 1 & 3 \\ 3 & 1 & 4 \end{bmatrix}$$

观察可知，$S_{13} = 1$（“猫”对“鼠”的打分）与 $S_{31} = 3$（“鼠”对“猫”的打分）并不相等，验证了 $W^Q \neq W^K$ 带来的非对称性。

**第 3 步：除以缩放因子 $\sqrt{d_k} = \sqrt{2} \approx 1.4142$**

$$S_{\text{scaled}} = \frac{Q K^T}{\sqrt{2}} \approx \begin{bmatrix} 0.7071 & 0.0000 & 0.7071 \\ 1.4142 & 0.7071 & 2.1213 \\ 2.1213 & 0.7071 & 2.8284 \end{bmatrix}$$

**第 4 步：逐行执行 $\mathrm{Softmax}$，求注意力权重矩阵 $A$**

取指数值（保留 4 位小数）：$e^{0.0000} = 1.0000$，$e^{0.7071} \approx 2.0281$，$e^{1.4142} \approx 4.1133$，$e^{2.1213} \approx 8.3421$，$e^{2.8284} \approx 16.9188$。

- **第 1 行（“猫”）**：
  分子 $[2.0281,\; 1.0000,\; 2.0281]$，分母 $5.0562$；
  归一化得 $a_{11} \approx \mathbf{0.4011},\; a_{12} \approx \mathbf{0.1978},\; a_{13} \approx \mathbf{0.4011}$（行和 $1.0000$）。
- **第 2 行（“追”）**：
  分子 $[4.1133,\; 2.0281,\; 8.3421]$，分母 $14.4835$；
  归一化得 $a_{21} \approx \mathbf{0.2840},\; a_{22} \approx \mathbf{0.1400},\; a_{23} \approx \mathbf{0.5760}$（行和 $1.0000$）。
- **第 3 行（“鼠”）**：
  分子 $[8.3421,\; 2.0281,\; 16.9188]$，分母 $27.2891$；
  归一化得 $a_{31} \approx \mathbf{0.3057},\; a_{32} \approx \mathbf{0.0743},\; a_{33} \approx \mathbf{0.6200}$（行和 $1.0000$）。

合并得注意力权重矩阵 $A$：

$$A = \begin{bmatrix} 0.4011 & 0.1978 & 0.4011 \\ 0.2840 & 0.1400 & 0.5760 \\ 0.3057 & 0.0743 & 0.6200 \end{bmatrix}$$

**第 5 步：对值矩阵 $V$ 加权求和，得到上下文融合矩阵 $Z = A V$**

由 $v_1 = [1, 0]$、$v_2 = [0, 2]$、$v_3 = [1, 2]$ 逐行计算：

- $z_1 = 0.4011[1, 0] + 0.1978[0, 2] + 0.4011[1, 2] = [\mathbf{0.8022},\; \mathbf{1.1978}]$
- $z_2 = 0.2840[1, 0] + 0.1400[0, 2] + 0.5760[1, 2] = [\mathbf{0.8600},\; \mathbf{1.4320}]$
- $z_3 = 0.3057[1, 0] + 0.0743[0, 2] + 0.6200[1, 2] = [\mathbf{0.9257},\; \mathbf{1.3886}]$

$$Z = A V = \begin{bmatrix} 0.8022 & 1.1978 \\ 0.8600 & 1.4320 \\ 0.9257 & 1.3886 \end{bmatrix}$$

静态词向量经自注意力层后，依据句内其他位置的上下文权重重新组合，转化为动态上下文表征，这也是同一词汇在不同语境（如多义词消歧）中呈现不同特征表示的机理。

---

## 四、NumPy 实现与工程注意点

下面用纯 NumPy 复现上述 3 词算例的全流程，并运行 $d_k = 512$ 的蒙特卡洛方差实验验证定理结论；完整实验见 [`lab06_transformer_attention.py`](../../code_labs/lab06_transformer_attention.py)。

```python
import numpy as np


def softmax(x, axis=-1):
    """数值稳定 Softmax: 减去每行最大值防止 exp 上溢"""
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V):
    """映射公式 Attention(Q, K, V) = Softmax(QK^T / sqrt(d_k)) V"""
    d_k = Q.shape[-1]
    scores = (Q @ K.T) / np.sqrt(d_k)          # (n, n)
    attn_weights = softmax(scores, axis=-1)    # (n, n), 每行和为 1
    output = attn_weights @ V                  # (n, d_v)
    return output, attn_weights, scores


def verify_variance_scaling_theorem(d_k=512, num_samples=100000):
    """蒙特卡洛实验验证: Var(q·k) = d_k, Var(q·k / sqrt(d_k)) = 1"""
    rng = np.random.default_rng(42)
    q = rng.standard_normal((num_samples, d_k))  # 均值 0, 方差 1
    k = rng.standard_normal((num_samples, d_k))  # 均值 0, 方差 1
    dot_raw = np.sum(q * k, axis=-1)             # 逐样本点积
    dot_scaled = dot_raw / np.sqrt(d_k)

    print(f"=== 概率方差定理验证 (d_k = {d_k}) ===")
    print(f"未缩放点积: 均值 = {dot_raw.mean():.3f}, 方差 = {dot_raw.var():.2f} (理论值: {d_k})")
    print(f"缩放后点积: 均值 = {dot_scaled.mean():.3f}, 方差 = {dot_scaled.var():.4f} (理论值: 1.0000)")


if __name__ == "__main__":
    # 1. 验证 3 词 ("猫", "追", "鼠") 手算矩阵全流程
    X = np.array([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])
    W_Q = np.array([[1.0, 0.0], [1.0, 1.0]])
    W_K = np.array([[1.0, 1.0], [0.0, 1.0]])
    W_V = np.array([[1.0, 0.0], [0.0, 2.0]])

    Q, K, V = X @ W_Q, X @ W_K, X @ W_V
    Z, A, S_scaled = scaled_dot_product_attention(Q, K, V)

    print("缩放分数 S_scaled:\n", np.round(S_scaled, 4))
    print("注意力权重矩阵 A:\n", np.round(A, 4))
    print("最终上下文输出 Z:\n", np.round(Z, 4))
    print()

    # 2. 验证除以 sqrt(d_k) 的方差定理
    verify_variance_scaling_theorem(d_k=512)
```

**工程注意点**：
1. **二次方复杂度与显存瓶颈**：RNN 每层计算量为 $O(n d^2)$，标准自注意力为 $O(n^2 d)$。当上下文长度 $n$ 达到十万级时，$n \times n$ 注意力矩阵的 HBM 显存读写成为主要瓶颈。工程中广泛使用 **FlashAttention**（分块 Online Softmax 计算，避免在显存中物化完整的 $n \times n$ 矩阵，将显存开销降至 $O(n)$）。
2. **注意力矩阵的非对称性与非对角占优**：如 3.3 节算例第 1、2 行所示，由于 $W^Q \neq W^K$，注意力权重矩阵 $A$ 通常非对称，且对角线元素（自己关注自己）不一定是该行最大值。
3. **缩放因子防饱和而非防浮点上溢**：FP32 上界约为 $3.4 \times 10^{38}$，点积均值方差量级远不至于溢出 FP32。除以 $\sqrt{d_k}$ 的真实目的是防止大打分经指数函数 $\exp(\cdot)$ 后使 Softmax 分布塌缩为极端的 One-Hot 形态，进而造成反向传播梯度消失。

---

## 五、课后练习与延伸阅读

### 练习 1：非单位方差输入下的缩放因子推导
假设 $q_i, k_i$ 仍相互独立且均值为 $0$，但方差改为 $\mathrm{Var}(q_i) = \mathrm{Var}(k_i) = \sigma^2$。求点积 $S = \sum_{i=1}^{d_k} q_i k_i$ 的方差，以及将方差归一化回 $1$ 所需的缩放分母。

<details>
<summary>查看解答</summary>

1. 单乘积项方差：$\mathrm{Var}(q_i k_i) = \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] = \sigma^2 \cdot \sigma^2 = \sigma^4$。
2. 总点积方差：$\mathrm{Var}(S) = \sum_{i=1}^{d_k} \sigma^4 = d_k \sigma^4$，标准差为 $\sigma^2 \sqrt{d_k}$。
3. 需除以 $\sigma^2 \sqrt{d_k}$ 才能使缩放后点积方差等于 $1$。这也说明为何 Transformer 层内必须配合 LayerNorm（或 RMSNorm）将输入特征的尺度稳定在 $1$ 附近，否则固定的 $1/\sqrt{d_k}$ 缩放因子仍无法保证方差恒定。

</details>

### 练习 2：交叉注意力（Cross-Attention）中的张量维度约束
在公式 $\mathrm{Attention}(Q, K, V) = \mathrm{Softmax}(QK^T / \sqrt{d_k}) V$ 中：（1）特征维度 $d_q, d_k, d_v$ 哪些必须相等，哪些可独立设定？（2）在交叉注意力场景（如源句长度 $n_{\text{zh}} = 12$，目标句长度 $n_{\text{en}} = 15$）中，$Q, K, V$ 各自的序列长度是多少？

<details>
<summary>查看解答</summary>

1. **特征维度约束**：$Q$ 与 $K$ 需执行点积运算，故必须满足 $d_q = d_k$；$V$ 的特征维度 $d_v$ 可与 $d_k$ 不同，输出矩阵 $Z$ 的特征维度等于 $d_v$。
2. **序列长度约束（Cross-Attention）**：解码端序列作为 $Q$，长度为 $n_{\text{en}} = 15$；编码端序列作为 $K$ 与 $V$，两者的序列长度必须相等（均为 $n_{\text{zh}} = 12$）。此时权重矩阵 $A$ 形状为 $(15, 12)$，乘以 $V \in \mathbb{R}^{12 \times d_v}$ 后输出形状为 $(15, d_v)$，与目标端长度对齐。

</details>

### 练习 3：Value 缩放对权重矩阵 $A$ 与输出 $Z$ 的影响
在 3.3 节的三词算例中，若仅将第 3 个词“鼠”的值向量 $v_3$ 乘以 $10$（$W^Q, W^K$ 与其余输入均不变），注意力权重矩阵 $A$ 与输出矩阵 $Z$ 分别如何变化？

<details>
<summary>查看解答</summary>

1. **注意力权重矩阵 $A$ 不变**：因为 $A = \mathrm{Softmax}(QK^T / \sqrt{d_k})$ 仅由 $Q$ 和 $K$ 决定，与 $V$ 无关。
2. **输出矩阵 $Z$ 的每一行均发生变化**：由 $z_i = a_{i1} v_1 + a_{i2} v_2 + a_{i3} v_3$，每行中加权自 $v_3$ 的贡献项均放大为原来的 $10$ 倍（因为各行对第 3 列的权重 $a_{i3} > 0$），其余来自 $v_1, v_2$ 的分量保持不变。

</details>

### 延伸阅读
- Lilian Weng 注意力机制综述：Attention? Attention!：[https://lilianweng.github.io/posts/2018-06-24-attention/](https://lilianweng.github.io/posts/2018-06-24-attention/)
- Stanford CS224N 自然语言处理公开课主页：[https://web.stanford.edu/class/cs224n/](https://web.stanford.edu/class/cs224n/)
- Jay Alammar 图解 Transformer：The Illustrated Transformer：[https://jalammar.github.io/illustrated-transformer/](https://jalammar.github.io/illustrated-transformer/)
- 3Blue1Brown 深度学习视觉系列（Attention 可视化）：[https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- 《动手学深度学习（D2L 中文版）》第 10 章 注意力机制：[https://zh.d2l.ai/](https://zh.d2l.ai/)
- Stanford CS231n 课程讲义：[https://cs231n.github.io/](https://cs231n.github.io/)

---

> **章节导航**：[← 上一章：05.3 Seq2Seq 与注意力机制](../05_循环神经网络RNN与LSTM/05_3_Seq2Seq编码器解码器与注意力诞生_从机器翻译到束搜索BeamSearch.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab06_transformer_attention.py`](../../code_labs/lab06_transformer_attention.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：06.2 多头注意力与位置编码 →](./06_2_多头注意力与位置编码_Transformer完整解剖与因果掩码.md)
