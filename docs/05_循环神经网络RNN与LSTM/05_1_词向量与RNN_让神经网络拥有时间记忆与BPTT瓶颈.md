> **导航**：[← 上一章：04.3 卷积反向传播与现代视觉](../04_卷积神经网络CNN/04_3_卷积反向传播与现代视觉_转置卷积_深度可分离卷积与ViT初探.md) | [返回专栏总目录](../../README.md) | **当前：第 05 章 · 第 1 节** | [配套源码：`lab05_rnn_lstm_from_scratch.py`](../../code_labs/lab05_rnn_lstm_from_scratch.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：05.2 LSTM 与 GRU →](./05_2_LSTM与GRU_用门控打造长期记忆高速公路.md)

# 05.1 词向量与 RNN：时间记忆递推与 BPTT 梯度瓶颈

图像可以表示为固定尺寸的二维像素网格，而自然语言、语音波形与时序信号则表现为长度可变的有序序列 $(x_1, x_2, \dots, x_T)$。要让神经网络处理序列数据，需要解决两个基本问题：**如何将离散词汇映射为保留语义关系的稠密向量**，以及**如何设计随时间步共享参数的递推状态转移结构**。

本文按以下主线展开：
1. 分析 One-Hot 编码的维数与正交缺陷，说明词嵌入（Word Embedding）的分布式表征原理；
2. 建立标准循环神经网络（RNN）的时间展开计算图，明确时间维度上的参数共享机制与张量维度；
3. 手算一个 3 步微型 RNN 的前向递推过程；
4. 推导随时间反向传播（BPTT）的雅可比连乘上界，证明梯度消失与爆炸的成因，并给出 $L_2$ 范数梯度裁剪的几何解释与 NumPy 验证。

---

## 一、离散词表示与序列建模需求

### 1.1 One-Hot 编码的局限与词嵌入表示

神经网络只能接收数值向量作为输入。对于词表大小为 $V = 50{,}000$ 的离散符号集合，最直接的表示方式是 **One-Hot 编码**：为每个词分配一个唯一索引 $k \in \{0, \dots, V-1\}$，构造第 $k$ 位为 $1$、其余 $V-1$ 位为 $0$ 的列向量：

$$\text{猫} = [1, 0, 0, \dots, 0]^\top, \quad \text{狗} = [0, 1, 0, \dots, 0]^\top, \quad \text{微波炉} = [0, 0, 1, \dots, 0]^\top$$

这种稀疏表示存在两个固有缺陷：
1. **高维稀疏性**：每个词占用 $V$ 维存储空间，其中有效非零分量占比仅 $1/V$，直接输入全连接层会引入极高的参数冗余。
2. **正交语义隔离**：任意两个不同词向量之间的内积恒为 $0$，欧氏距离恒为 $\sqrt{2}$：
   $$\langle \text{猫}, \text{狗} \rangle = 0, \quad \|\text{猫} - \text{狗}\|_2 = \sqrt{2}$$
   $$\langle \text{猫}, \text{微波炉} \rangle = 0, \quad \|\text{猫} - \text{微波炉}\|_2 = \sqrt{2}$$
   在这种几何结构中，所有词彼此等距正交，模型无法通过输入向量本身的几何接近性将“猫”的上下文规律迁移到“狗”上。

**词嵌入（Word Embedding）**依据语言学中的**分布假说（Distributional Hypothesis）**——语义相近的词往往出现在相似的上下文窗口中——将高维稀疏的离散编号映射为低维稠密实数向量（如 $d = 300$ 维）。代表性的无监督自回归学习算法 Word2Vec 包含两种训练范式：
- **Skip-gram**：给定中心词向量，预测其左右邻域窗口内的上下文词；
- **CBOW**：对窗口内上下文词向量求均值，预测中心词。

经过大量语料训练后，语义关系在嵌入空间中常表现为近似的线性向量平移：

$$\vec{v}_{\text{King}} - \vec{v}_{\text{Man}} + \vec{v}_{\text{Woman}} \approx \vec{v}_{\text{Queen}}$$

工程实现中，词嵌入层对应一个查找表矩阵 $E \in \mathbb{R}^{V \times d}$，索引为 $k$ 的词直接通过行索引 `E[k]` 取出对应 $d$ 维向量，无需构造实际的 One-Hot 矩阵乘法。

### 1.2 序列递推接口：为何需要隐藏状态 $h_t$

将句子表示为词向量序列 $(x_1, x_2, \dots, x_T)$ 后，多层感知机（MLP）或定长一维卷积无法直接胜任通用序列建模，原因有三点：
1. **变长输入**：序列长度 $T$ 随样本动态变化，固定输入维度的 MLP 无法直接适配；
2. **语序敏感性**：“武松打虎”与“虎打武松”包含完全相同的词集合，但顺序变化会彻底改变语义；
3. **长距离上下文依赖**：一维卷积的感受野受限于卷积核宽度。例如在句子：
   > “我在**法国**生活了十年，每天在塞纳河边散步，所以精通 **______**。”
   
   目标位置依赖距离十余个词之前的“法国”，局部滑动窗口无法覆盖这一跨度。

**循环神经网络（Recurrent Neural Network, RNN）**通过引入**跨时间步的状态递推接口**解决上述问题：网络在每个时间步 $t$ 维护一个固定维度的隐藏状态向量 $h_t \in \mathbb{R}^{d_h}$，该状态作为截至时刻 $t$ 的历史压缩表征，同时接收当前时刻输入 $x_t$ 与上一时刻状态 $h_{t-1}$，按统一的状态转移函数更新：

$$h_t = f_\theta(h_{t-1}, x_t)$$

---

## 二、序列记忆衰减现象与时间展开计算图

下方的动态对比展示了标准 RNN（上方红色柱）在处理长句“我在法国生活了十年所以精通___”时，关键词“法国”信号在隐藏状态中的留存情况：

![RNN与LSTM记忆对比](../../assets/gifs/05_rnn_lstm_memory.gif)

观察图中红色柱状图变化：当 $t=2$ 输入“法国”时，隐藏状态中携带该词的信号强度为 $100\%$；随着后续无关时间步（“生活” $\to$ “了” $\to$ “十年” $\to$ “所以” $\to$ “精通”）不断执行状态覆写与 $\tanh$ 压缩，初始关键词信号呈指数级衰减：**$100\% \to 62\% \to 38\% \to 23\% \to 14\% \to 8\% \to 4\%$**。到达句末预测位置时，早期上下文信息已基本丢失。

为了定位这一衰减现象的数学根源，需将循环箭头沿时间轴展开，构建等价的前馈计算图（Unrolled Computational Graph）：

```mermaid
flowchart LR
    subgraph Folded["折叠视图（参数循环复用）"]
        direction TB
        FX["输入 x_t"] --> FH["隐藏状态 h_t"]
        FH -- "时间延迟一步 (共享 W_hh)" --> FH
        FH --> FY["输出 y_t"]
    end

    subgraph Unrolled["按时间步展开计算图（所有时刻共享同一套 W_xh, W_hh, b_h）"]
        direction LR
        H0["初始状态 h_0 = 0"] --> H1["h_1 = tanh(W_xh x_1 + W_hh h_0 + b_h)"]
        X1["词元 x_1"] --> H1
        H1 --> Y1["输出 y_1 / 损失 L_1"]

        H1 -- "共享 W_hh" --> H2["h_2 = tanh(W_xh x_2 + W_hh h_1 + b_h)"]
        X2["词元 x_2"] --> H2
        H2 --> Y2["输出 y_2 / 损失 L_2"]

        H2 -- "共享 W_hh" --> H3["h_3 = tanh(W_xh x_3 + W_hh h_2 + b_h)"]
        X3["词元 x_3"] --> H3
        H3 --> Y3["输出 y_3 / 损失 L_3"]
    end

    Folded -. "沿时间 t=1,2,3 展开" .-> Unrolled
```

由展开图可见，长度为 $T$ 的 RNN 在数学上等价于一个**深度为 $T$、且每一层强制共享同一组权重参数 $(W_{xh}, W_{hh}, b_h)$ 的前馈神经网络**。

---

## 三、数学推导与三步数值手算

### 3.1 RNN 核心递推方程与维度追踪

设批量输入序列张量形状为 `(B, T, d_x)`（其中 $B$ 为批大小，$T$ 为序列长度，$d_x$ 为输入特征维度），隐藏状态维度为 $d_h$，输出类别数为 $d_y$。以单样本（即每步取 $x_t \in \mathbb{R}^{d_x}$）为例，时间步 $t \in \{1, 2, \dots, T\}$ 的前向计算分为三步：

1. **线性仿射融合**：
   $$a_t = W_{xh} x_t + W_{hh} h_{t-1} + b_h$$
   其中 $h_{t-1} \in \mathbb{R}^{d_h}$（通常令 $h_0 = \mathbf{0}$），$W_{xh} \in \mathbb{R}^{d_h \times d_x}$，$W_{hh} \in \mathbb{R}^{d_h \times d_h}$，$b_h \in \mathbb{R}^{d_h}$。在批处理实现中，对应张量形状变化为 `(B, d_x) @ (d_x, d_h) + (B, d_h) @ (d_h, d_h) -> (B, d_h)`。
2. **非线性激活**：
   $$h_t = \tanh(a_t) \in (-1, 1)^{d_h}$$
   经典 RNN 采用 $\tanh$ 而非 Sigmoid 或 ReLU 的原因在于：相比 Sigmoid（值域 $(0, 1)$，最大导数 $0.25$），$\tanh$ 输出关于零点对称且原点处导数为 $1$；相比无上界的 ReLU，$\tanh$ 将状态值域有界约束在 $(-1, 1)$ 内，避免同一矩阵 $W_{hh}$ 多次迭代导致前向激活值数值溢出。
3. **输出预测**：
   $$\hat{y}_t = \operatorname{Softmax}(W_{hy} h_t + b_y)$$
   其中 $W_{hy} \in \mathbb{R}^{d_y \times d_h},\; b_y \in \mathbb{R}^{d_y}$。

### 3.2 三步微型 RNN 前向手算

设定 $d_x = 2,\; d_h = 2,\; T = 3$，给定共享权重与初始状态：

$$W_{xh} = \begin{bmatrix} 0.5 & -0.2 \\ 0.3 & 0.8 \end{bmatrix}, \quad W_{hh} = \begin{bmatrix} 0.4 & 0.1 \\ -0.2 & 0.5 \end{bmatrix}, \quad b_h = \begin{bmatrix} 0.0 \\ 0.1 \end{bmatrix}, \quad h_0 = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$$

输入序列为：

$$x_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \quad x_2 = \begin{bmatrix} 0 \\ 1 \end{bmatrix}, \quad x_3 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$$

按时间步递推计算（保留 4 位小数）：

**第 1 步（$t = 1$）**：读取 $x_1 = [1, 0]^\top$，结合 $h_0 = [0, 0]^\top$：
$$a_1 = W_{xh} x_1 + W_{hh} h_0 + b_h = \begin{bmatrix} 0.5(1) - 0.2(0) \\ 0.3(1) + 0.8(0) \end{bmatrix} + \begin{bmatrix} 0 \\ 0 \end{bmatrix} + \begin{bmatrix} 0.0 \\ 0.1 \end{bmatrix} = \begin{bmatrix} 0.5000 \\ 0.4000 \end{bmatrix}$$
$$h_1 = \begin{bmatrix} \tanh(0.5000) \\ \tanh(0.4000) \end{bmatrix} = \begin{bmatrix} \mathbf{0.4621} \\ \mathbf{0.3799} \end{bmatrix}$$

**第 2 步（$t = 2$）**：读取 $x_2 = [0, 1]^\top$，结合 $h_1 = [0.4621, 0.3799]^\top$：
$$W_{xh} x_2 = \begin{bmatrix} -0.2 \\ 0.8 \end{bmatrix}, \qquad W_{hh} h_1 = \begin{bmatrix} 0.4(0.4621) + 0.1(0.3799) \\ -0.2(0.4621) + 0.5(0.3799) \end{bmatrix} = \begin{bmatrix} 0.1848 + 0.0380 \\ -0.0924 + 0.1900 \end{bmatrix} = \begin{bmatrix} 0.2228 \\ 0.0976 \end{bmatrix}$$
$$a_2 = \begin{bmatrix} -0.2 + 0.2228 + 0.0 \\ 0.8 + 0.0976 + 0.1 \end{bmatrix} = \begin{bmatrix} 0.0228 \\ 0.9976 \end{bmatrix} \implies h_2 = \begin{bmatrix} \tanh(0.0228) \\ \tanh(0.9976) \end{bmatrix} = \begin{bmatrix} \mathbf{0.0228} \\ \mathbf{0.7606} \end{bmatrix}$$

**第 3 步（$t = 3$）**：读取 $x_3 = [1, 1]^\top$，结合 $h_2 = [0.0228, 0.7606]^\top$：
$$W_{xh} x_3 = \begin{bmatrix} 0.5 - 0.2 \\ 0.3 + 0.8 \end{bmatrix} = \begin{bmatrix} 0.3 \\ 1.1 \end{bmatrix}, \qquad W_{hh} h_2 = \begin{bmatrix} 0.4(0.0228) + 0.1(0.7606) \\ -0.2(0.0228) + 0.5(0.7606) \end{bmatrix} = \begin{bmatrix} 0.0091 + 0.0761 \\ -0.0046 + 0.3803 \end{bmatrix} = \begin{bmatrix} 0.0852 \\ 0.3757 \end{bmatrix}$$
$$a_3 = \begin{bmatrix} 0.3 + 0.0852 + 0.0 \\ 1.1 + 0.3757 + 0.1 \end{bmatrix} = \begin{bmatrix} 0.3852 \\ 1.5757 \end{bmatrix} \implies h_3 = \begin{bmatrix} \tanh(0.3852) \\ \tanh(1.5757) \end{bmatrix} = \begin{bmatrix} \mathbf{0.3672} \\ \mathbf{0.9179} \end{bmatrix}$$

最终状态 $h_3$ 同时编码了 $x_1, x_2, x_3$ 的信息；若交换 $x_1$ 与 $x_2$ 的输入顺序，由于状态转移具有不可交换的递推结构，$h_3$ 的数值将随之改变。

### 3.3 随时间反向传播（BPTT）求导与梯度病态证明

由于参数 $(W_{xh}, W_{hh}, b_h)$ 在所有时间步共享，RNN 反向传播需沿时间展开图将各步对共享权重的梯度贡献相加，即**随时间反向传播（Backpropagation Through Time, BPTT）**。

设总损失为 $\mathcal{L} = \sum_{t=1}^{T} \mathcal{L}_t$。考察第 $t$ 步的损失 $\mathcal{L}_t$ 对循环权重矩阵 $W_{hh}$ 的偏导：

**第一步：写出全导数展开式**
由于 $W_{hh}$ 在时刻 $1, 2, \dots, t$ 均有参与，$h_t$ 对所有历史步的 $W_{hh}$ 均存在路径依赖。由多元链式法则：

$$\frac{\partial \mathcal{L}_t}{\partial W_{hh}} = \sum_{k=1}^{t} \frac{\partial \mathcal{L}_t}{\partial h_t} \cdot \frac{\partial h_t}{\partial h_k} \cdot \frac{\partial^+ h_k}{\partial W_{hh}}$$

其中 $\frac{\partial^+ h_k}{\partial W_{hh}}$ 表示将 $h_{k-1}$ 视为常数，仅对第 $k$ 步显式出现的 $W_{hh}$ 求直接偏导。

**第二步：拆解跨时间步状态雅可比 $\frac{\partial h_t}{\partial h_k}$**
从时刻 $t$ 反向追溯至时刻 $k$，跨越 $t - k$ 个时间步的导数为相邻步雅可比矩阵的连乘：

$$\frac{\partial h_t}{\partial h_k} = \frac{\partial h_t}{\partial h_{t-1}} \cdot \frac{\partial h_{t-1}}{\partial h_{t-2}} \cdots \frac{\partial h_{k+1}}{\partial h_k} = \prod_{j=k+1}^{t} \frac{\partial h_j}{\partial h_{j-1}}$$

**第三步：求解单步时间雅可比矩阵 $\frac{\partial h_j}{\partial h_{j-1}}$**
由 $h_j = \tanh(a_j)$、$a_j = W_{xh} x_j + W_{hh} h_{j-1} + b_h$ 以及 $\frac{d}{dz}\tanh(z) = 1 - \tanh^2(z)$：
1. $\frac{\partial h_j}{\partial a_j} = \operatorname{diag}\big(1 - \tanh^2(a_j)\big) = \operatorname{diag}\big(1 - h_j^2\big)$（对角元均位于 $(0, 1]$）；
2. $\frac{\partial a_j}{\partial h_{j-1}} = W_{hh}$。

两者相乘得单步雅可比矩阵：

$$\frac{\partial h_j}{\partial h_{j-1}} = \operatorname{diag}\big(1 - h_j^2\big) \, W_{hh}$$

**第四步：谱范数上界与指数级衰减/膨胀**
代回连乘式：

$$\frac{\partial h_t}{\partial h_k} = \prod_{j=k+1}^{t} \Big( \operatorname{diag}\big(1 - h_j^2\big) \, W_{hh} \Big)$$

设矩阵 $W_{hh}$ 的谱范数（最大奇异值）为 $\sigma_{\max} = \|W_{hh}\|_2$，由矩阵范数的次可乘性及 $\big\|\operatorname{diag}(1 - h_j^2)\big\|_2 \le 1$：

$$\left\| \frac{\partial h_t}{\partial h_k} \right\|_2 \le \prod_{j=k+1}^{t} \big\|\operatorname{diag}(1 - h_j^2)\big\|_2 \cdot \|W_{hh}\|_2 \le \big(\sigma_{\max}\big)^{t - k}$$

由此得出标准 RNN 的两类数值病态：
1. **梯度消失（Vanishing Gradient）**：当 $\sigma_{\max} < 1$（或即使 $\sigma_{\max} \approx 1$，但 $\tanh$ 饱和使得 $1 - h_j^2 < 1$）时，跨度 $m = t - k$ 越大，远期梯度呈指数级衰减。例如单步有效缩放系数为 $0.62$ 时，跨越 10 步后梯度缩水为 $0.62^{10} \approx \mathbf{0.0084}$；跨越 30 步后降至 $0.62^{30} \approx \mathbf{6.0 \times 10^{-7}}$。句尾误差信号无法回传至句首，模型难以学习长程依赖。
2. **梯度爆炸（Exploding Gradient）**：当 $\sigma_{\max} > 1$ 且激活未进入饱和区时，例如单步有效缩放系数为 $1.3$，跨越 30 步后梯度将放大为 $1.3^{30} \approx \mathbf{2{,}620}$ 倍，导致参数更新步长过大甚至出现数值 `NaN`。

### 3.4 全局 $L_2$ 范数梯度裁剪（Gradient Clipping）

针对梯度爆炸问题，工程上广泛采用**全局 $L_2$ 范数梯度裁剪**：将模型所有参数梯度拼接为向量 $\mathbf{g}$，计算其欧氏范数 $\|\mathbf{g}\|_2$，设定安全阈值 $\theta$（如 $\theta = 1.0$ 或 $5.0$）：

$$\mathbf{g} \leftarrow \begin{cases}
\mathbf{g}, & \text{若 } \|\mathbf{g}\|_2 \le \theta \\[6pt]
\dfrac{\theta}{\|\mathbf{g}\|_2} \, \mathbf{g}, & \text{若 } \|\mathbf{g}\|_2 > \theta
\end{cases}
\qquad \Longleftrightarrow \qquad
\mathbf{g} \leftarrow \min\!\left(1,\, \frac{\theta}{\|\mathbf{g}\|_2}\right) \mathbf{g}$$

**几何含义**：该操作相当于以原点为中心构建半径为 $\theta$ 的超球体边界。当梯度范数超过 $\theta$ 时，将其沿原向量方向等比例缩回球面上。由于是全局统一标量缩放，裁剪后向量仍严格保持原负梯度的最速下降方向不变，仅限制单步更新的步长上限。

需要明确的是，**梯度裁剪无法解决梯度消失**：当远期梯度因连乘衰减至 $10^{-7}$ 量级时，总范数通常小于阈值 $\theta$，裁剪机制不会被触发；即便强制放大，微弱的远期梯度信号也早已被近期时间步的大梯度与浮点舍入误差掩盖。解决梯度消失必须重构内部状态转移方程（见下一节 LSTM/GRU）。

---

## 四、NumPy 实现与工程注意点

下面用纯 NumPy 实现包含前向缓存、BPTT 完整反向传播与全局范数梯度裁剪的 `SimpleRNN`，并核对 3.2 节的手算数值。完整实验代码见 [`code_labs/lab05_rnn_lstm_from_scratch.py`](../../code_labs/lab05_rnn_lstm_from_scratch.py)。

```python
import numpy as np


class SimpleRNN:
    """纯 NumPy 实现标准 RNN：前向递推 + 完整 BPTT 反向传播 + 梯度裁剪"""

    def __init__(self, W_xh: np.ndarray, W_hh: np.ndarray, b_h: np.ndarray):
        self.W_xh = W_xh.astype(np.float64)     # 形状 (d_h, d_x)
        self.W_hh = W_hh.astype(np.float64)     # 形状 (d_h, d_h)
        self.b_h = b_h.astype(np.float64)       # 形状 (d_h,)

    def forward(self, xs: list[np.ndarray], h0: np.ndarray = None) -> list[np.ndarray]:
        """按时间步 t=1..T 展开前向计算：h_t = tanh(W_xh x_t + W_hh h_{t-1} + b_h)"""
        d_h = self.W_hh.shape[0]
        h_prev = np.zeros(d_h) if h0 is None else h0.copy()
        self.xs = xs
        self.hs = {0: h_prev}                   # 缓存各时刻隐藏状态供 BPTT 使用

        outputs = []
        for t, x_t in enumerate(xs, start=1):
            a_t = self.W_xh @ x_t + self.W_hh @ h_prev + self.b_h
            h_t = np.tanh(a_t)
            self.hs[t] = h_t
            outputs.append(h_t)
            h_prev = h_t
        return outputs

    def bptt(self, dh_list: list[np.ndarray], clip_theta: float = 5.0):
        """
        随时间反向传播 (BPTT)：
        dh_list[t-1] 是外部损失 L_t 直接传给 h_t 的梯度 dL_t / dh_t
        """
        T = len(self.xs)
        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        db_h = np.zeros_like(self.b_h)
        dh_next = np.zeros_like(self.b_h)       # 来自未来时刻 (t+1) 回传的梯度

        # 从最后一个时间步 T 逆序回传至 t=1
        for t in range(T, 0, -1):
            # 当前 h_t 接收的总梯度 = 当前步直接梯度 + 未来步时间链回传梯度
            dh = dh_list[t - 1] + dh_next
            # 穿过 tanh 局部导数：da_t = (1 - h_t^2) * dh
            da = (1.0 - self.hs[t] ** 2) * dh

            # 累加各时间步对共享参数的梯度贡献
            dW_xh += np.outer(da, self.xs[t - 1])
            dW_hh += np.outer(da, self.hs[t - 1])
            db_h += da

            # 穿过 W_hh^T 继续向更早时刻 (t-1) 回传
            dh_next = self.W_hh.T @ da

        # 全局 L2 范数梯度裁剪：g <- min(1, theta / ||g||_2) * g
        grads = [dW_xh, dW_hh, db_h]
        total_norm = np.sqrt(sum(np.sum(g ** 2) for g in grads))
        scale = min(1.0, clip_theta / (total_norm + 1e-12))
        dW_xh, dW_hh, db_h = [g * scale for g in grads]
        return dW_xh, dW_hh, db_h, total_norm


# === 验证 3.2 节的 3 步微型 RNN 手算结果 ===
W_xh = np.array([[0.5, -0.2], [0.3, 0.8]])
W_hh = np.array([[0.4, 0.1], [-0.2, 0.5]])
b_h = np.array([0.0, 0.1])
xs = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])]

rnn = SimpleRNN(W_xh, W_hh, b_h)
hs = rnn.forward(xs)
for t, h_t in enumerate(hs, 1):
    print(f"t={t} -> h_{t} = {np.round(h_t, 4)}")
# 预期输出：
# t=1 -> h_1 = [0.4621 0.3799]
# t=2 -> h_2 = [0.0228 0.7606]
# t=3 -> h_3 = [0.3672 0.9179]
```

**工程注意点**：
1. **时间维度的权值共享**：无论序列长度 $T$ 是 10 还是 1000，RNN 在所有时间步均复用同一套权重 $(W_{xh}, W_{hh}, b_h)$，参数量仅由 $d_x, d_h$ 决定，不随序列长度增加。
2. **用 ReLU 替换 $\tanh$ 不能根治梯度消失**：即使 ReLU 在正区间导数为 $1$，BPTT 仍包含矩阵连乘 $(W_{hh})^{t-k}$；当 $\|W_{hh}\|_2 < 1$ 时梯度照样指数衰减，而当 $\|W_{hh}\|_2 > 1$ 时，由于 ReLU 缺乏上界约束，前向激活值和反向梯度极易双双发散。
3. **长序列上的截断反向传播（Truncated BPTT）**：实际训练超长序列时，将所有时刻的中间状态缓存在显存中开销过大，通常每隔固定步长 $K$ 截断一次梯度图（保留前向隐藏状态值，调用 `detach()` 截断反向计算图），在显存开销与长程依赖之间折中。

---

## 五、课后练习与延伸阅读

### 练习 1：词嵌入查找表的矩阵等价性
已知词表大小 $V = 10{,}000$，词嵌入维度 $d = 256$。（1）嵌入层权重矩阵 $E$ 的形状与总参数量是多少？（2）为什么代码中通常使用数组索引查表而非构造 One-Hot 向量做矩阵乘法？

<details>
<summary>查看解答</summary>

1. 嵌入矩阵 $E$ 形状为 $(10{,}000,\; 256)$，总参数量为 $10{,}000 \times 256 = \mathbf{2{,}560{,}000}$。
2. 当 One-Hot 向量 $x \in \mathbb{R}^{10000}$ 仅第 $k$ 位为 $1$、其余 $9{,}999$ 位为 $0$ 时，向量-矩阵乘法 $x^\top E$ 的代数结果严格等于取出矩阵 $E$ 的第 $k$ 行。直接按整数 ID 查表 `E[k]` 只需 $O(d)$ 的内存读取开销，避免了 $O(V \cdot d)$ 中绝大多数零元素乘加的无效计算。

</details>

### 练习 2：BPTT 梯度衰减定量估算
假设一个标量 RNN（$d_h = 1$），循环权重 $w_{hh} = 0.8$，每个时间步的 $\tanh$ 导数均值约为 $0.75$。计算第 $t = 21$ 步的误差反向传回第 $k = 1$ 步（跨越 20 个时间步）时，梯度衰减倍数。

<details>
<summary>查看解答</summary>

单步时间偏导约为 $\frac{\partial h_j}{\partial h_{j-1}} \approx 0.75 \times 0.8 = \mathbf{0.60}$。
跨越 $21 - 1 = 20$ 个时间步的连乘缩放因子为：

$$0.60^{20} \approx \mathbf{3.66 \times 10^{-5}}$$

梯度信号衰减至原来的约 $1 / 27{,}300$，导致第 1 步参数几乎无法从第 21 步的损失中获得有效更新。

</details>

### 练习 3：梯度裁剪的方向保持性
某步计算得到两参数梯度为 $g_1 = 6.0,\; g_2 = 8.0$，设置全局 $L_2$ 范数裁剪阈值 $\theta = 5.0$。（1）求裁剪后的梯度 $(g_1', g_2')$；（2）说明为何不采用对每个分量单独截断到 $[-5, 5]$ 的逐元素裁剪。

<details>
<summary>查看解答</summary>

1. 全局 $L_2$ 范数为 $\|\mathbf{g}\|_2 = \sqrt{6^2 + 8^2} = 10.0 > 5.0$。缩放系数为 $\frac{\theta}{\|\mathbf{g}\|_2} = \frac{5.0}{10.0} = 0.5$，因此裁剪后梯度为：
   $$(g_1', g_2') = (0.5 \times 6.0,\; 0.5 \times 8.0) = \mathbf{(3.0,\; 4.0)}$$
2. 若采用逐元素截断到 $[-5, 5]$，梯度向量将变为 $(5.0, 5.0)$，方向角从 $\arctan(4/3) \approx 53.1^\circ$ 偏转为 $45^\circ$，不再指向真实的最速下降反方向。全局范数缩放能够保持裁剪前后向量方向完全一致。

</details>

### 延伸阅读
- 《动手学深度学习（D2L 中文版）》第 8 章 循环神经网络：[https://zh.d2l.ai/](https://zh.d2l.ai/)
- Christopher Olah 图解循环网络：Understanding LSTM Networks：[https://colah.github.io/posts/2015-08-Understanding-LSTMs/](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)

---

> **章节导航**：[← 上一章：04.3 卷积反向传播与现代视觉](../04_卷积神经网络CNN/04_3_卷积反向传播与现代视觉_转置卷积_深度可分离卷积与ViT初探.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab05_rnn_lstm_from_scratch.py`](../../code_labs/lab05_rnn_lstm_from_scratch.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：05.2 LSTM 与 GRU →](./05_2_LSTM与GRU_用门控打造长期记忆高速公路.md)
