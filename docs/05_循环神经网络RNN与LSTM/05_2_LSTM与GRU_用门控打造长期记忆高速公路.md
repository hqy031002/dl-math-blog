> **导航**：[← 上一节：05.1 词向量与 RNN](./05_1_词向量与RNN_让神经网络拥有时间记忆与BPTT瓶颈.md) | [返回专栏总目录](../../README.md) | **当前：第 05 章 · 第 2 节** | [配套源码：`lab05_rnn_lstm_from_scratch.py`](../../code_labs/lab05_rnn_lstm_from_scratch.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：05.3 Seq2Seq 与注意力机制 →](./05_3_Seq2Seq编码器解码器与注意力诞生_从机器翻译到束搜索BeamSearch.md)

# 05.2 LSTM 与 GRU：门控机制与长程梯度保持

上一节通过 BPTT 推导证明了标准 RNN 梯度消失的数学根源：隐藏状态每跨越一个时间步，梯度就必须乘以一次时间雅可比 $\operatorname{diag}(1 - h_j^2) W_{hh}$，在长序列上呈指数衰减。为了缓解这一瓶颈，**长短期记忆网络（Long Short-Term Memory, LSTM）**将单一隐藏状态拆分为两条路径，引入基于 Sigmoid 的乘法门控与基于加法的细胞状态更新通道。

本文按以下主线展开：
1. 解析 LSTM 的双状态接口（细胞状态 $C_t$ 与隐藏状态 $h_t$）及三道乘法门控的功能划分；
2. 零跳步推导 LSTM 四大方程，并与 ResNet 残差加法通道对比跨步梯度传播机制；
3. 手算一步标量 LSTM 的全部 6 个数值状态，核对参数量账单；
4. 对比精简版门控单元 GRU，并分析 RNN 家族在并行计算与信息容量上的固有局限。

---

## 一、双状态分离与乘法门控接口

标准 RNN 仅维护单个状态 $h_t$，每个时间步都强制执行矩阵乘法 $W_{hh} h_{t-1}$ 与非线性压缩 $\tanh$，导致历史信号在多次覆盖中迅速衰减。LSTM（Hochreiter & Schmidhuber, 1997）将状态划分为两个分工明确的向量：

1. **细胞状态（Cell State, $C_t \in \mathbb{R}^{d_h}$）**：承担长期跨步信息传递的加法通道。状态更新仅采用**逐元素加权与加法叠加**，主干路径上不施加权重矩阵乘法与 $\tanh$ 压扁。
2. **隐藏状态（Hidden State, $h_t \in \mathbb{R}^{d_h}$）**：承担当前时间步的局部表征输出，并作为下一时间步门控计算的输入条件。

围绕细胞状态 $C_t$ 的读写与清理，LSTM 设计了三个由 Sigmoid 函数 $\sigma(z) \in (0, 1)^{d_h}$ 驱动的**乘法门控（Multiplicative Gate）**。每个门控输出一根与 $C_t$ 同维的连续掩码向量（趋近 $0$ 表示阻断，趋近 $1$ 表示全通）：
- **遗忘门（Forget Gate, $f_t$）**：决定上一时刻细胞状态 $C_{t-1}$ 中各分量保留的比例；
- **输入门（Input Gate, $i_t$）**：控制当前候选状态 $\tilde{C}_t$ 写入细胞状态 $C_t$ 的比例；
- **输出门（Output Gate, $o_t$）**：控制当前细胞状态 $\tanh(C_t)$ 中有多少比例输出到短期隐藏状态 $h_t$。

---

## 二、记忆留存对比与 LSTM 数据流

对比标准 RNN 与 LSTM 在同一长句测试中的信号留存表现，重点观察下图下方的绿色柱状图（LSTM）：

![RNN与LSTM记忆对比](../../assets/gifs/05_rnn_lstm_memory.gif)

在 $t=2$ 读取关键词“法国”并由输入门写入 $C_2$ 后，在随后 6 个无关词步中，若遗忘门保持在 $f_t \approx 0.96 \sim 0.98$ 高位，该信息的留存率平稳保持为：**$100\% \to 96\% \to 94\% \to 91\% \to 89\% \to 88\% \to 86\%$**，显著高于同步衰减至 $4\%$ 的标准 RNN。

单个 LSTM 单元内部的数据流与算子连接关系如下：

```mermaid
flowchart LR
    Cprev["上一刻细胞状态 C_{t-1}"] --> MulF(("逐元素乘 ⊙<br>遗忘过滤"))
    MulF --> AddC(("逐元素加 +<br>线性加法通道"))
    AddC --> Ccur["当前细胞状态 C_t"]

    In["拼接输入 [h_{t-1}, x_t]"] --> FG["遗忘门 f_t = σ(...)"]
    In --> IG["输入门 i_t = σ(...)"]
    In --> CG["候选态 C̃_t = tanh(...)"]
    In --> OG["输出门 o_t = σ(...)"]

    FG --> MulF
    IG --> MulI(("逐元素乘 ⊙<br>写入筛选"))
    CG --> MulI
    MulI --> AddC

    Ccur --> TanhC["tanh(C_t)"]
    TanhC --> MulO(("逐元素乘 ⊙<br>输出筛选"))
    OG --> MulO
    MulO --> Hcur["当前隐藏状态 h_t"]
```

沿图上方主干观察状态路径：$C_{t-1} \xrightarrow{\odot f_t} \xrightarrow{+\; i_t \odot \tilde{C}_t} C_t$。主干路径全程仅存在逐元素乘法和加法，避免了跨时间步的矩阵连乘。

---

## 三、数学推导、单步手算与 GRU 对比

### 3.1 LSTM 四大核心方程与维度追踪

设当前步输入 $x_t \in \mathbb{R}^{d_x}$（批处理张量为 `(B, d_x)`），上一刻状态 $h_{t-1}, C_{t-1} \in \mathbb{R}^{d_h}$（批处理张量为 `(B, d_h)`）。将 $h_{t-1}$ 与 $x_t$ 沿特征维拼接为联合向量（工程中可合并为单次大矩阵乘法以提高并行效率）：

$$v_t := \begin{bmatrix} h_{t-1} \\ x_t \end{bmatrix} \in \mathbb{R}^{d_h + d_x}$$

批处理下对应形状为 `(B, d_h + d_x)`，四个权重矩阵 $W_f, W_i, W_c, W_o$ 形状均为 `(d_h, d_h + d_x)`。

1. **遗忘门（Forget Gate）**：
   $$f_t = \sigma\big(W_f v_t + b_f\big) = \sigma\big(W_{hf} h_{t-1} + W_{xf} x_t + b_f\big) \in (0, 1)^{d_h}$$
2. **输入门与候选记忆（Input Gate & Candidate Memory）**：
   $$i_t = \sigma\big(W_i v_t + b_i\big) \in (0, 1)^{d_h}, \qquad \tilde{C}_t = \tanh\big(W_c v_t + b_c\big) \in (-1, 1)^{d_h}$$
   其中 $\tilde{C}_t$ 采用 $\tanh$ 生成对称于零点、包含正负增减语义的新内容，$i_t$ 采用 Sigmoid 控制写入门控比例。
3. **细胞状态加法更新**：
   $$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$
   其中 $\odot$ 表示逐元素乘法（Hadamard Product）。
4. **输出门与隐藏状态更新**：
   $$o_t = \sigma\big(W_o v_t + b_o\big) \in (0, 1)^{d_h}, \qquad h_t = o_t \odot \tanh(C_t) \in (-1, 1)^{d_h}$$
   由于 $C_t$ 经过多步加法累加后数值可能超出 $(-1, 1)$，输出前需经 $\tanh(C_t)$ 归一化幅度，再由输出门 $o_t$ 过滤出当前步的短期输出 $h_t$。

### 3.2 细胞状态梯度传导分析：与 ResNet 的结构同构性

考察细胞状态更新方程 $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$ 关于 $C_{t-1}$ 的偏导数。严格而言，$C_{t-1}$ 也通过 $h_{t-1}$ 间接影响各门控项，但主导长程梯度流通的是顶部的直接加法路径：

$$\left.\frac{\partial C_t}{\partial C_{t-1}}\right|_{\text{direct}} = \operatorname{diag}(f_t)$$

因此，时刻 $t$ 的损失梯度沿着细胞状态回传至时刻 $k$（跨越 $t - k$ 步）时，主干梯度通道表示为：

$$\frac{\partial \mathcal{L}_t}{\partial C_k} \approx \frac{\partial \mathcal{L}_t}{\partial C_t} \odot \prod_{j=k+1}^{t} f_j$$

将其与标准 RNN 和 ResNet 对比：

| 模型架构 | 核心跨层/跨步状态方程 | 反向传播主导连乘项 | 梯度流通特性 |
| :--- | :--- | :--- | :--- |
| **标准 RNN** | $h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b)$ | $\prod_{j=k+1}^{t} \operatorname{diag}(1-h_j^2) W_{hh}$ | 矩阵 $W_{hh}$ 强制连乘且经 $\tanh'$ 压缩，长程梯度易指数消失或爆炸 |
| **ResNet（空间深度）** | $x_{l+1} = x_l + F(x_l)$ | $I + \frac{\partial}{\partial x_l}\sum F$ | 恒等加法通道提供常数为 $1$ 的梯度旁路，支撑极深网络 |
| **LSTM（时间序列）** | $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$ | $\prod_{j=k+1}^{t} f_j$ | 带可学习门控的加法通道，无 $W_{hh}$ 连乘与 $\tanh'$ 挤压；当 $f_j \approx 1$ 时梯度近似无损回传 |

> **工程初始化技巧（正偏置初始化遗忘门）**：
> 若训练初期将所有权重偏置初始化为 $0$，则初始 $f_t = \sigma(0) = 0.5$，跨越 20 步后主干梯度因子为 $0.5^{20} \approx 9.5 \times 10^{-7}$，训练启动即面临梯度衰减。实践中常将遗忘门偏置 $b_f$ 初始化为正数（如 $+1.0$ 或 $+2.0$，使 $\sigma(2) \approx 0.88$），让模型在训练初期默认保留历史状态，再通过梯度下降逐步学习需要遗忘的位置。

### 3.3 单步标量 LSTM 数值手算与参数量统计

设定 $d_x = 1,\; d_h = 1$，已知当前输入与上一时刻状态：
- $h_{t-1} = 0.5,\; C_{t-1} = 2.0,\; x_t = 1.0$

给定四组门控参数：
- 遗忘门：$w_{hf} = 1.5,\; w_{xf} = 1.0,\; b_f = 0.5$
- 输入门：$w_{hi} = 0.4,\; w_{xi} = 0.8,\; b_i = -0.2$
- 候选态：$w_{hc} = 0.2,\; w_{xc} = 0.9,\; b_c = 0.0$
- 输出门：$w_{ho} = 0.6,\; w_{xo} = 0.5,\; b_o = 0.2$

逐项代入计算（保留 4 位小数）：

1. **遗忘门 $f_t$**：
   $$z_f = 1.5(0.5) + 1.0(1.0) + 0.5 = 2.25 \implies f_t = \sigma(2.25) = \frac{1}{1 + e^{-2.25}} \approx \mathbf{0.9047}$$
2. **输入门 $i_t$ 与候选记忆 $\tilde{C}_t$**：
   $$z_i = 0.4(0.5) + 0.8(1.0) - 0.2 = 0.80 \implies i_t = \sigma(0.80) \approx \mathbf{0.6900}$$
   $$z_c = 0.2(0.5) + 0.9(1.0) + 0.0 = 1.00 \implies \tilde{C}_t = \tanh(1.00) \approx \mathbf{0.7616}$$
3. **细胞状态更新 $C_t$**：
   $$C_t = f_t \cdot C_{t-1} + i_t \cdot \tilde{C}_t = 0.9047 \times 2.0 + 0.6900 \times 0.7616 = 1.8093 + 0.5255 = \mathbf{2.3348}$$
4. **输出门 $o_t$ 与隐藏状态 $h_t$**：
   $$z_o = 0.6(0.5) + 0.5(1.0) + 0.2 = 1.00 \implies o_t = \sigma(1.00) \approx \mathbf{0.7311}$$
   $$\tanh(C_t) = \tanh(2.3348) \approx 0.9814 \implies h_t = 0.7311 \times 0.9814 \approx \mathbf{0.7175}$$

**参数量核算**：标准 RNN 含 1 组线性变换，参数量为 $d_h(d_h + d_x) + d_h$；LSTM 包含 $f_t, i_t, \tilde{C}_t, o_t$ 共 4 组同结构线性变换，总参数量为同维度标准 RNN 的 **4 倍**：

$$\text{Params}_{\text{LSTM}} = \mathbf{4} \times \Big( d_h(d_h + d_x) + d_h \Big)$$

### 3.4 GRU（门控循环单元）与架构对比

Cho 等人（2014）提出的 **GRU（Gated Recurrent Unit）**对 LSTM 做了两项结构简化：
1. 将细胞状态 $C_t$ 与隐藏状态 $h_t$ 合并为单一状态 $h_t$；
2. 将遗忘门与输入门合并为单个**更新门 $z_t$**，采用互补权重 $(1 - z_t)$ 与 $z_t$ 做凸组合插值，同时引入**重置门 $r_t$**控制候选状态对历史隐状态的依赖程度。

GRU 的四个递推方程为：

$$\begin{aligned}
r_t &= \sigma\big(W_r [h_{t-1},\, x_t] + b_r\big) && \text{（重置门）} \\
z_t &= \sigma\big(W_z [h_{t-1},\, x_t] + b_z\big) && \text{（更新门）} \\
\tilde{h}_t &= \tanh\big(W_h [r_t \odot h_{t-1},\, x_t] + b_h\big) && \text{（候选隐藏态）} \\
h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t && \text{（凸组合加法更新）}
\end{aligned}$$

| 对比维度 | 标准 RNN | LSTM | GRU |
| :--- | :---: | :---: | :---: |
| **状态结构** | 单一状态 $h_t$ | 双状态：$C_t$（长期）与 $h_t$（输出） | 单一状态 $h_t$ |
| **门控数量** | 0 个 | 3 个（$f_t, i_t, o_t$） | 2 个（$z_t, r_t$） |
| **相对参数量** | $1\times$ | $4\times$ | $3\times$（比 LSTM 少 $25\%$） |
| **长程梯度保持** | 弱（连乘指数衰减） | 强（$f_t \approx 1$ 加法直通） | 强（$z_t \approx 0$ 加法直通） |
| **适用场景** | 教学原理或极短序列 | 大规模数据或复杂长程依赖 | 中小数据集或对训练推理延迟敏感 |

### 3.5 RNN 家族的固有瓶颈：为何转向 Transformer

尽管 LSTM 与 GRU 有效缓解了循环网络的梯度消失问题，但整个循环神经网络家族仍受限于两项根本缺陷：
1. **时间串行依赖阻碍并行加速**：$h_t$ 与 $C_t$ 的计算严格依赖 $t-1$ 步的输出。对于长度为 $T$ 的序列，前向与反向传播必须串行执行 $O(T)$ 次顺序步，无法在训练阶段发挥 GPU 大规模矩阵并行算力。
2. **固定容量压缩瓶颈**：无论细胞状态维度设为多少（如 $d_h = 512$），所有历史信息均需被压缩进固定长度的单一向量中；即使保留率高达 $0.98$，经过 $1000$ 步后的留存比例也衰减至 $0.98^{1000} \approx 1.7 \times 10^{-9}$。

打破串行依赖与固定向量压缩瓶颈的方案，是在注意力机制中直接建立序列任意两位置间的 $O(1)$ 并行连接（见第 05.3 节与第 06 章）。

---

## 四、NumPy 实现与工程注意点

下面用纯 NumPy 实现 `LSTMCell` 与 `GRUCell`，并直接复现 3.3 节的标量算例数值。完整序列训练与梯度对照实验见 [`code_labs/lab05_rnn_lstm_from_scratch.py`](../../code_labs/lab05_rnn_lstm_from_scratch.py)。

```python
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """数值稳定的 Sigmoid 门控激活函数，输出落在 (0, 1)"""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class LSTMCell:
    """纯 NumPy 实现单步 LSTM 单元（基于拼接输入 [h_{t-1}, x_t]）"""

    def __init__(self, W_f, b_f, W_i, b_i, W_c, b_c, W_o, b_o):
        # 权重矩阵形状均为 (d_h, d_h + d_x)
        self.W_f, self.b_f = W_f, b_f
        self.W_i, self.b_i = W_i, b_i
        self.W_c, self.b_c = W_c, b_c
        self.W_o, self.b_o = W_o, b_o

    def step(self, x_t: np.ndarray, h_prev: np.ndarray, C_prev: np.ndarray):
        # 拼接上一刻隐藏态 h_{t-1} 与当前输入 x_t -> 向量 v_t
        v_t = np.concatenate([h_prev, x_t], axis=0)

        # 方程 1：遗忘门 f_t
        f_t = sigmoid(self.W_f @ v_t + self.b_f)
        # 方程 2：输入门 i_t 与候选状态 C_tilde
        i_t = sigmoid(self.W_i @ v_t + self.b_i)
        C_tilde = np.tanh(self.W_c @ v_t + self.b_c)
        # 方程 3：细胞状态加法更新
        C_t = f_t * C_prev + i_t * C_tilde
        # 方程 4：输出门 o_t 与当前隐藏状态 h_t
        o_t = sigmoid(self.W_o @ v_t + self.b_o)
        h_t = o_t * np.tanh(C_t)

        return h_t, C_t, {"f_t": f_t, "i_t": i_t, "C_tilde": C_tilde, "o_t": o_t}


class GRUCell:
    """纯 NumPy 实现单步 GRU 单元（双门控、单状态）"""

    def __init__(self, d_x: int, d_h: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        scale = 0.2
        self.W_r = rng.normal(0, scale, (d_h, d_h + d_x))
        self.b_r = np.zeros(d_h)
        self.W_z = rng.normal(0, scale, (d_h, d_h + d_x))
        self.b_z = np.zeros(d_h)
        self.W_h = rng.normal(0, scale, (d_h, d_h + d_x))
        self.b_h = np.zeros(d_h)

    def step(self, x_t: np.ndarray, h_prev: np.ndarray) -> np.ndarray:
        v_t = np.concatenate([h_prev, x_t], axis=0)
        r_t = sigmoid(self.W_r @ v_t + self.b_r)                # 重置门
        z_t = sigmoid(self.W_z @ v_t + self.b_z)                # 更新门
        v_reset = np.concatenate([r_t * h_prev, x_t], axis=0)   # 重置后拼接当前输入
        h_tilde = np.tanh(self.W_h @ v_reset + self.b_h)        # 候选新状态
        h_t = (1.0 - z_t) * h_prev + z_t * h_tilde              # 凸组合加法更新
        return h_t


# === 验证 3.3 节的一步标量 LSTM 手算数值 ===
lstm = LSTMCell(
    W_f=np.array([[1.5, 1.0]]), b_f=np.array([0.5]),
    W_i=np.array([[0.4, 0.8]]), b_i=np.array([-0.2]),
    W_c=np.array([[0.2, 0.9]]), b_c=np.array([0.0]),
    W_o=np.array([[0.6, 0.5]]), b_o=np.array([0.2]),
)
h_t, C_t, gates = lstm.step(
    x_t=np.array([1.0]), h_prev=np.array([0.5]), C_prev=np.array([2.0])
)
print(f"f_t={gates['f_t'][0]:.4f}, i_t={gates['i_t'][0]:.4f}, C_tilde={gates['C_tilde'][0]:.4f}")
print(f"C_t={C_t[0]:.4f}, o_t={gates['o_t'][0]:.4f}, h_t={h_t[0]:.4f}")
# 预期输出：
# f_t=0.9047, i_t=0.6900, C_tilde=0.7616
# C_t=2.3348, o_t=0.7311, h_t=0.7175
```

**工程注意点**：
1. **门控作用算子为逐元素乘而非矩阵乘**：门控预激活阶段 $W_f v_t$ 是矩阵乘法，但门控作用于状态向量时的 $f_t \odot C_{t-1}$、$i_t \odot \tilde{C}_t$ 与 $o_t \odot \tanh(C_t)$ 均为逐元素乘法（Hadamard 积），从而保证细胞状态各通道相互独立、不发生跨维度耦合衰减。
2. **LSTM 仍需配合梯度裁剪**：LSTM 缓解了梯度消失，但门控支路与未饱和权重在长序列反向传播中仍可能累计出较大的梯度范数。训练 LSTM/GRU 时仍应常规配置梯度裁剪。
3. **四门合并矩阵运算优化**：在实际框架（如 PyTorch `nn.LSTM`）底层，常将 $(W_f, W_i, W_c, W_o)$ 纵向拼接为单个 `(4*d_h, d_h + d_x)` 矩阵，单次 GEMM 算出全部预激活后切分 4 块再施加激活函数，从而提升 GPU 算术密度。

---

## 五、课后练习与延伸阅读

### 练习 1：LSTM / GRU / RNN 参数量对比计算
搭建单层单向循环网络，输入词向量维度 $d_x = 128$，隐藏层（及细胞状态）维度 $d_h = 256$。分别计算标准 RNN、GRU、LSTM 的可学习参数总量（含偏置）。

<details>
<summary>查看解答</summary>

单组仿射变换（输入拼接向量维度 $d_h + d_x = 256 + 128 = 384$，输出维度 $d_h = 256$，含偏置）的参数量为：

$$P_1 = 256 \times (256 + 128) + 256 = 256 \times 384 + 256 = 98{,}304 + 256 = \mathbf{98{,}560}$$

三者参数量呈 $1 : 3 : 4$ 比例：
1. **标准 RNN（1 组）**：$1 \times 98{,}560 = \mathbf{98{,}560}$
2. **GRU（3 组：$r_t, z_t, \tilde{h}_t$）**：$3 \times 98{,}560 = \mathbf{295{,}680}$
3. **LSTM（4 组：$f_t, i_t, \tilde{C}_t, o_t$）**：$4 \times 98{,}560 = \mathbf{394{,}240}$

</details>

### 练习 2：GRU 极端门控行为分析
在 GRU 更新方程 $h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$ 中，分析以下两种极端状态下的记忆转移行为：
1. 当更新门 $z_t \to \mathbf{0}$（重置门 $r_t$ 任意）时；
2. 当更新门 $z_t \to \mathbf{1}$ 且重置门 $r_t \to \mathbf{0}$ 时。

<details>
<summary>查看解答</summary>

1. **当 $z_t \to \mathbf{0}$**：$h_t \approx h_{t-1}$。当前输入完全被忽略，上一时刻隐藏状态几乎无损地透传到下一时刻，此时 $\frac{\partial h_t}{\partial h_{t-1}} \approx I$，用于保持远期关键特征。
2. **当 $z_t \to \mathbf{1}$ 且 $r_t \to \mathbf{0}$**：首先 $r_t \to \mathbf{0}$ 屏蔽候选态计算中的历史输入，使 $\tilde{h}_t \approx \tanh(W_{xh} x_t + b_h)$；随后 $z_t \to \mathbf{1}$ 用 $\tilde{h}_t$ 完全覆盖旧状态 $h_{t-1}$，对应在句段切换或新主题开始时清空既往记忆并重新编码。

</details>

### 练习 3：从序列并行度与路径长度看大模型为何弃用 LSTM
既然 LSTM 借助细胞状态缓解了梯度消失，为何现代大语言模型（如 GPT、Llama 等）普遍转向 Transformer 而不再采用 LSTM？从**训练并行度**与**长距交互路径长度**两方面作答。

<details>
<summary>查看解答</summary>

1. **训练并行度（$O(T)$ 串行 vs $O(1)$ 并行）**：LSTM 中第 $t$ 步状态依赖 $t-1$ 步结果，长度为 $T$ 的训练序列必须按时间步顺序执行 $O(T)$ 次递推，无法在时间维度并行；而 Transformer 在训练期配合因果掩码可对整句 $T$ 个位置一次性并行执行矩阵运算，显著提高 GPU 利用率。
2. **长距交互路径长度（$O(T)$ vs $O(1)$）**：在 LSTM 中，第 1 个词的信息到达第 $T$ 个词需要经过 $T$ 次顺序门控传递并压缩进固定维度的状态向量；而在 Transformer 自注意力中，任意两个距离为 $T$ 的词之间仅隔一步点积交互，路径长度为 $O(1)$，不存在逐步递推导致的压缩损失。

</details>

### 延伸阅读
- Christopher Olah 图文解析：Understanding LSTM Networks：[https://colah.github.io/posts/2015-08-Understanding-LSTMs/](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- 《动手学深度学习（D2L 中文版）》第 9 章 现代循环神经网络：[https://zh.d2l.ai/](https://zh.d2l.ai/)

---

> **章节导航**：[← 上一节：05.1 词向量与 RNN](./05_1_词向量与RNN_让神经网络拥有时间记忆与BPTT瓶颈.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab05_rnn_lstm_from_scratch.py`](../../code_labs/lab05_rnn_lstm_from_scratch.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：05.3 Seq2Seq 与注意力机制 →](./05_3_Seq2Seq编码器解码器与注意力诞生_从机器翻译到束搜索BeamSearch.md)
