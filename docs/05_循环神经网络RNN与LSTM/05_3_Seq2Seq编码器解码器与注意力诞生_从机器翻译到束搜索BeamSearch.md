> **导航**：[← 上一节：05.2 LSTM 与 GRU](./05_2_LSTM与GRU_用门控打造长期记忆高速公路.md) | [返回专栏总目录](../../README.md) | **当前：第 05 章 · 第 3 节** | [配套源码：`lab05_rnn_lstm_from_scratch.py`](../../code_labs/lab05_rnn_lstm_from_scratch.py) | [在线练习中心](../../docs_html/exercises.html) | [下一章：06.1 自注意力机制 →](../06_注意力机制与Transformer/06_1_自注意力机制_QKV直觉与除以根号dk的概率方差证明.md)

# 05.3 Seq2Seq 编码器-解码器与注意力机制：从机器翻译到 Beam Search

标准 RNN 与 LSTM 擅长处理“多对一”序列分类或“等长多对多”序列标注任务。然而机器翻译、文本摘要与问答生成属于**异步变长序列映射（Sequence-to-Sequence）**任务：输入序列长度 $T_x$ 与输出序列长度 $T_y$ 通常不等，且词序可能发生大幅重排。

本文按以下主线展开：
1. 分析 Seq2Seq（Encoder-Decoder）架构对输入输出长度的解耦机制，以及 Teacher Forcing 与曝光偏差（Exposure Bias）；
2. 剖析固定上下文向量 $c$ 的信息瓶颈，引入作为动态键值对检索接口的注意力机制；
3. 推导并手算 Bahdanau 加性注意力与 Luong 点积注意力的打分、Softmax 与上下文向量合成；
4. 推导束搜索（Beam Search）的对数空间求和与长度归一化惩罚公式，并完成 2 步手工展开与 NumPy 验证。

---

## 一、Seq2Seq 架构、训练偏差与信息瓶颈

### 1.1 异步变长映射与编码器-解码器结构

在机器翻译等任务中，源句与目标句不仅长度不同（如中文 2 字成语对应英文 7 词短语），主谓宾语序也经常倒置。强迫 RNN 在每读入一个源词时同步输出目标词会导致语法结构无法对齐。

**Seq2Seq（Sutskever et al., 2014; Cho et al., 2014）**将映射拆分为两个独立循环网络模块：
1. **编码器（Encoder）**：使用单向或双向 LSTM 顺序读取源序列 $(x_1, x_2, \dots, x_{T_x})$，得到隐藏状态序列 $h_1, \dots, h_{T_x} \in \mathbb{R}^{d_h}$。在朴素 Seq2Seq 中，仅取末步状态作为固定长度的**上下文向量（Context Vector）** $c = h_{T_x}$。
2. **解码器（Decoder）**：以 $s_0 = c$ 初始化隐藏状态，输入起始标记 `<BOS>` 后进入自回归生成循环：第 $t$ 步基于 $s_{t-1}$ 与上一步输出 $y_{t-1}$ 计算当前状态 $s_t$ 并预测分布 $P(y_t \mid y_{<t}, c)$，直至输出终止符 `<EOS>` 结束。

```mermaid
flowchart LR
    subgraph ENC["编码器 Encoder (读取源序列)"]
        direction LR
        X1["我"] --> H1["LSTM h1"]
        X2["爱"] --> H2["LSTM h2"]
        X3["深度"] --> H3["LSTM h3"]
        X4["学习"] --> H4["LSTM h4"]
        H1 --> H2 --> H3 --> H4
    end

    H4 ==>|"固定上下文向量 c = h4<br/>(长序列信息瓶颈)"| S0["Decoder 初始状态 s0"]

    subgraph DEC["解码器 Decoder (自回归生成)"]
        direction LR
        BOS["&lt;BOS&gt;"] --> S1["LSTM s1"]
        S0 --> S1
        S1 --> Y1["输出: I"]
        Y1 -.->|"推理期自回归输入"| S2["LSTM s2"]
        S1 --> S2
        S2 --> Y2["输出: love"]
        Y2 -.-> S3["LSTM s3"]
        S2 --> S3
        S3 --> Y3["输出: deep"]
        Y3 -.-> S4["LSTM s4"]
        S3 --> S4
        S4 --> Y4["输出: learning &lt;EOS&gt;"]
    end
```

### 1.2 Teacher Forcing 与曝光偏差（Exposure Bias）

Decoder 在第 $t$ 步需要前一步的词元作为输入，由此产生训练与推理阶段的输入分布差异：
- **训练阶段（Teacher Forcing）**：若直接将随机初始化模型在 $t-1$ 步的错误预测喂给第 $t$ 步，误差会在时间轴上迅速累积，导致梯度更新混乱且难以收敛。因此训练时始终计算当前步交叉熵损失，同时**强制将数据集中的真实目标词 $y_{t-1}^*$ 作为第 $t$ 步输入**。
- **推理阶段（Autoregressive Inference）**：真实标签不可见，Decoder 只能将自身上一步采样/解码出的词 $\hat{y}_{t-1}$ 喂回下一步。

这种训练与推理之间的条件分布错位称为**曝光偏差（Exposure Bias）**：模型在训练期间只接触过完全正确的历史前缀，一旦推理阶段某步出现预测误差，后续所有步骤都将基于偏移的上下文分布继续预测，形成误差级联放大。经典缓解方式包括 **Scheduled Sampling**（随训练推进逐步按一定概率将输入替换为模型自身预测词），而现代大语言模型则通过大规模预训练结合基于序列级奖励的强化学习（如 RLHF）进一步对齐生成轨迹分布。

### 1.3 固定上下文向量 $c$ 的信息瓶颈

朴素 Seq2Seq 在短句上表现良好，但在源句长度超过 30 个词后翻译质量（如 BLEU 分数）明显下滑。原因在于：**无论源序列是 4 个词还是 100 个词，编码器都必须将全部语义信息压缩进单一固定维度向量 $c \in \mathbb{R}^{d_h}$**。对于长序列，早期词元的信息在多步状态覆写后被稀释，解码器在生成第 1 个目标词时无法直接索引源句对应位置的状态。

---

## 二、注意力机制推导与数值手算

### 2.1 动态上下文向量：从单一向量到软检索接口

为消除固定向量 $c$ 的压缩瓶颈，Bahdanau 等人（ICLR 2015）保留编码器所有时间步的隐藏状态矩阵 $H = [h_1, h_2, \dots, h_{T_x}] \in \mathbb{R}^{T_x \times d_h}$ 作为记忆库。解码器在生成第 $t$ 个目标词时，以当前（或前一）解码状态作为查询信号，计算与每个源状态 $h_j$ 的相关性得分，并生成动态上下文向量 $c_t$：

1. **相关性打分（Alignment Score）**：$e_{tj} = \mathrm{score}(s, h_j)$；
2. **Softmax 概率归一化**：
   $$\alpha_{tj} = \frac{\exp(e_{tj})}{\sum_{k=1}^{T_x} \exp(e_{tk})}, \qquad \sum_{j=1}^{T_x} \alpha_{tj} = 1$$
3. **动态加权求和**：
   $$c_t = \sum_{j=1}^{T_x} \alpha_{tj} h_j$$

该计算过程本质上构成一个可微的**键值对软检索接口**：解码器状态 $s$ 作为查询，编码器状态序列 $H$ 同时充当可供匹配的键与聚合内容的值，按归一化相关性权重 $\alpha_{tj}$ 提取当前步所需的源句语义子集。

### 2.2 Bahdanau 加性注意力与 Luong 点积注意力

两种经典打分函数的数学形式与张量维度如下：

**1. Bahdanau 加性注意力（Additive Attention, 2015）**

使用解码器**上一时刻**状态 $s_{t-1} \in \mathbb{R}^{d_s}$ 与编码器第 $j$ 步状态 $h_j \in \mathbb{R}^{d_h}$（允许 $d_s \neq d_h$），通过单隐层前馈网络投影至公共空间 $d_a$ 后求内积：

$$e_{tj} = v_a^T \tanh\big(W_s s_{t-1} + W_h h_j\big)$$

其中参数维度满足：$W_s \in \mathbb{R}^{d_a \times d_s}$，$W_h \in \mathbb{R}^{d_a \times d_h}$，$v_a \in \mathbb{R}^{d_a}$，输出标量 $e_{tj} \in \mathbb{R}$。计算得到 $c_t$ 后，再将 $[y_{t-1}; c_t]$ 输入 Decoder LSTM 更新得到 $s_t$。

**2. Luong 乘性/点积注意力（Multiplicative / Dot-Product Attention, 2015）**

Luong 等人先执行 Decoder 更新得到当前步状态 $s_t$，再采用矩阵乘法计算打分，给出三种变体：
- **Dot（纯点积，需 $d_s = d_h$）**：$e_{tj} = s_t^T h_j$
- **General（双线性点积，允许 $d_s \neq d_h$）**：$e_{tj} = s_t^T W_a h_j$
- **Concat**：$e_{tj} = v_a^T \tanh(W_a [s_t; h_j])$

将 Luong 纯点积中的 $s_t$ 抽象为查询 $q$、$h_j$ 抽象为键 $k_j$ 与值 $v_j$，并引入缩放因子 $1/\sqrt{d_k}$，即直接演化为第 06 章 Transformer 的缩放点积注意力：

$$\alpha_{tj} = \mathrm{Softmax}\left(\frac{q^T k_j}{\sqrt{d_k}}\right), \qquad c_t = \sum_j \alpha_{tj} v_j$$

### 2.3 Bahdanau 与 Luong 完整二维数值手算

设定编码器输出 $T_x = 3$ 个状态向量（$d_h = 2$）与当前解码器状态（$d_s = 2$）：

$$h_1 = \begin{bmatrix} 1.0 \\ 0.0 \end{bmatrix}, \quad h_2 = \begin{bmatrix} 0.0 \\ 1.0 \end{bmatrix}, \quad h_3 = \begin{bmatrix} 1.0 \\ 1.0 \end{bmatrix}, \qquad s = \begin{bmatrix} 0.6 \\ 0.8 \end{bmatrix}$$

#### (A) Bahdanau 加性注意力手算

取 $W_s = I_2 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$，$W_h = \begin{bmatrix} 0.5 & 0 \\ 0 & 0.5 \end{bmatrix}$，$v_a = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$。

1. **计算对齐分数 $e_j = v_a^T \tanh(W_s s + W_h h_j)$**：
   - 对 $h_1 = [1.0, 0.0]^T$：
     $$W_s s + W_h h_1 = \begin{bmatrix} 0.6 \\ 0.8 \end{bmatrix} + \begin{bmatrix} 0.5 \\ 0.0 \end{bmatrix} = \begin{bmatrix} 1.1 \\ 0.8 \end{bmatrix} \implies e_1 = \tanh(1.1) + \tanh(0.8) \approx 0.8005 + 0.6640 = \mathbf{1.4645}$$
   - 对 $h_2 = [0.0, 1.0]^T$：
     $$W_s s + W_h h_2 = \begin{bmatrix} 0.6 \\ 0.8 \end{bmatrix} + \begin{bmatrix} 0.0 \\ 0.5 \end{bmatrix} = \begin{bmatrix} 0.6 \\ 1.3 \end{bmatrix} \implies e_2 = \tanh(0.6) + \tanh(1.3) \approx 0.5370 + 0.8617 = \mathbf{1.3988}$$
   - 对 $h_3 = [1.0, 1.0]^T$：
     $$W_s s + W_h h_3 = \begin{bmatrix} 0.6 \\ 0.8 \end{bmatrix} + \begin{bmatrix} 0.5 \\ 0.5 \end{bmatrix} = \begin{bmatrix} 1.1 \\ 1.3 \end{bmatrix} \implies e_3 = \tanh(1.1) + \tanh(1.3) \approx 0.8005 + 0.8617 = \mathbf{1.6622}$$

2. **Softmax 归一化（平移最大值 $1.6622$ 保证数值稳定）**：
   - $e^{1.4645 - 1.6622} = e^{-0.1977} \approx 0.8206$
   - $e^{1.3988 - 1.6622} = e^{-0.2634} \approx 0.7684$
   - $e^{1.6622 - 1.6622} = e^{0} = 1.0000$
   - 归一化分母：$Z = 0.8206 + 0.7684 + 1.0000 = 2.5890$
   $$\alpha_1 = \frac{0.8206}{2.5890} \approx \mathbf{0.3170}, \quad \alpha_2 = \frac{0.7684}{2.5890} \approx \mathbf{0.2968}, \quad \alpha_3 = \frac{1.0000}{2.5890} \approx \mathbf{0.3862}$$

3. **加权合成上下文向量 $c_{\text{Bah}}$**：
   $$c_{\text{Bah}} = 0.3170 \begin{bmatrix} 1 \\ 0 \end{bmatrix} + 0.2968 \begin{bmatrix} 0 \\ 1 \end{bmatrix} + 0.3862 \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} \mathbf{0.7032} \\ \mathbf{0.6830} \end{bmatrix}$$

#### (B) Luong 点积注意力手算

1. **计算点积分数 $e_j = s^T h_j$**：
   - $e_1 = 0.6 \times 1.0 + 0.8 \times 0.0 = \mathbf{0.6000}$
   - $e_2 = 0.6 \times 0.0 + 0.8 \times 1.0 = \mathbf{0.8000}$
   - $e_3 = 0.6 \times 1.0 + 0.8 \times 1.0 = \mathbf{1.4000}$

2. **Softmax 归一化（平移最大值 $1.4$）**：
   - $e^{0.6 - 1.4} = e^{-0.8} \approx 0.4493$，$e^{0.8 - 1.4} = e^{-0.6} \approx 0.5488$，$e^{0} = 1.0000$
   - 分母：$Z = 0.4493 + 0.5488 + 1.0000 = 1.9981$
   $$\alpha_1 = \frac{0.4493}{1.9981} \approx \mathbf{0.2249}, \quad \alpha_2 = \frac{0.5488}{1.9981} \approx \mathbf{0.2747}, \quad \alpha_3 = \frac{1.0000}{1.9981} \approx \mathbf{0.5005}$$

3. **加权合成上下文向量 $c_{\text{Luong}}$**：
   $$c_{\text{Luong}} = 0.2249 \begin{bmatrix} 1 \\ 0 \end{bmatrix} + 0.2747 \begin{bmatrix} 0 \\ 1 \end{bmatrix} + 0.5005 \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} \mathbf{0.7253} \\ \mathbf{0.7751} \end{bmatrix}$$

| 对比维度 | Bahdanau 加性注意力 | Luong 点积注意力 |
| :--- | :--- | :--- |
| **核心打分公式** | $v_a^T \tanh(W_s s_{t-1} + W_h h_j)$ | $s_t^T h_j$（或 $s_t^T W_a h_j$） |
| **维度兼容性** | 原生支持 $d_s \neq d_h$ | 纯点积要求 $d_s = d_h$；General 支持不等 |
| **硬件并行特性** | 需广播相加并执行逐元素 $\tanh$，显存访问多 | 直接对应矩阵乘法 GEMM（$S H^T$），吞吐率高 |
| **历史演进位置** | 首次系统验证可微软对齐有效性 | 缩放点积注意力的直接前身 |

---

## 三、自回归解码与束搜索（Beam Search）

给定输入 $x$，自回归解码器生成目标序列 $y = (y_1, y_2, \dots, y_L)$ 的目标是寻找联合条件概率最大的输出序列：

$$y^* = \arg\max_{y_1, \dots, y_L} P(y_1, y_2, \dots, y_L \mid x) = \arg\max_{y_1, \dots, y_L} \prod_{t=1}^{L} P(y_t \mid y_{<t}, x)$$

若词表大小为 $V = 50{,}000$、序列长度为 $L = 20$，全空间路径数量为 $50{,}000^{20} \approx 10^{94}$，精确穷举搜索不可行，工程上需借助近似搜索策略。

### 3.1 贪心搜索与束搜索（Beam Search）

- **贪心搜索（Greedy Decoding）**：每步仅保留条件概率最高的单个词 $\hat{y}_t = \arg\max_w P(w \mid \hat{y}_{<t}, x)$。该方法复杂度最低，但容易陷入局部次优：第 1 步选出的最高概率词可能使后续路径条件概率骤降，错过联合概率更高的整体序列。
- **束搜索（Beam Search）**：在每一步全局维护累计得分最高的前 $k$ 条候选前缀（称为束宽 Beam Width）。在下一步中，将这 $k$ 条前缀各自向词表展开得到 $k \times V$ 条候选路径，经全局排序后重新剪枝保留前 $k$ 名。当 $k = 1$ 时退化为贪心搜索。

![贪心搜索与BeamSearch对比](../../assets/gifs/05_beam_search_tree.gif)

### 3.2 对数概率求和与长度归一化惩罚

1. **对数空间求和防止浮点下溢**：
   连乘多步小数概率（如 50 个 $0.05$ 相乘得到 $0.05^{50} \approx 8.88 \times 10^{-66}$）极易跌破 FP32 最小正规浮点下界（约 $1.18 \times 10^{-38}$）而下溢为 `0.0`。利用对数的单调递增性与乘法转加法性质，等价优化目标为：
   $$\arg\max_y \prod_{t=1}^{L} P(y_t \mid y_{<t}, x) \iff \arg\max_y \sum_{t=1}^{L} \ln P(y_t \mid y_{<t}, x)$$
   由于 $P \in (0, 1]$，每项 $\ln P \le 0$，累加对数概率既保持排序等价性又消除下溢风险。

2. **两步 Beam Search（$k=2$）手工推演**：
   结合上方动画案例，追踪 2 步扩展过程（保留 4 位小数）：
   - **第 1 步（$t = 1$，从 `<BOS>` 出发）**：条件概率为 `小猫`（$0.50 \implies \ln 0.50 = -0.6931$）、`今天`（$0.40 \implies \ln 0.40 = -0.9163$）、`太阳`（$0.10 \implies -2.3026$）。
     - 贪心（$k=1$）仅留 `小猫`；Beam Search（$k=2$）保留 `小猫` 与 `今天`，剪枝 `太阳`。
   - **第 2 步（$t = 2$，对两条分支分别扩展）**：
     - 前缀 `小猫`：$P(\text{跳}\mid \text{小猫}) = 0.30$，$P(\text{跑}\mid \text{小猫}) = 0.20$
       - `小猫 跳`：联合概率 $0.50 \times 0.30 = \mathbf{0.1500}$，对数分 $-0.6931 + (-1.2040) = \mathbf{-1.8971}$
       - `小猫 跑`：联合概率 $0.50 \times 0.20 = \mathbf{0.1000}$，对数分 $-0.6931 + (-1.6094) = \mathbf{-2.3026}$
     - 前缀 `今天`：$P(\text{下雨}\mid \text{今天}) = 0.90$，$P(\text{放晴}\mid \text{今天}) = 0.10$
       - `今天 下雨`：联合概率 $0.40 \times 0.90 = \mathbf{0.3600}$，对数分 $-0.9163 + (-0.1054) = \mathbf{-1.0217}$
       - `今天 放晴`：联合概率 $0.40 \times 0.10 = \mathbf{0.0400}$，对数分 $-0.9163 + (-2.3026) = \mathbf{-3.2189}$

| 候选序列 | 条件概率拆解 | 联合概率 $\prod P$ | 对数和 $\sum \ln P$ | 贪心搜索 ($k=1$) | Beam Search ($k=2$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`今天 下雨`** | $0.40 \times 0.90$ | **0.3600** | **-1.0217** | 第 1 步已被剪枝 | **保留（第 1 名）** |
| **`小猫 跳`** | $0.50 \times 0.30$ | 0.1500 | -1.8971 | 唯一保留路径 | 保留（第 2 名） |
| `小猫 跑` | $0.50 \times 0.20$ | 0.1000 | -2.3026 | 淘汰 | 淘汰 |
| `今天 放晴` | $0.40 \times 0.10$ | 0.0400 | -3.2189 | 未展开 | 淘汰 |

3. **长度归一化惩罚（Length Penalty）**：
   由于每步对数概率 $\ln P \le 0$，序列越长累加的负项越多，直接比较 $\sum \ln P$ 会系统性地偏向过早结束的短序列。GNMT 架构引入长度惩罚超参数 $\alpha \in [0, 1]$（常用 $\alpha \approx 0.6 \sim 0.7$）：
   $$\mathrm{Score}(y) = \frac{1}{L^{\alpha}} \sum_{t=1}^{L} \ln P(y_t \mid y_{<t}, x)$$
   - 当 $\alpha = 0$ 时无长度惩罚；当 $\alpha = 1$ 时等价于对数几何平均。
   - **算例验证**：比较短句 A（$L=2,\; \sum \ln P = -1.20$）与长句 B（$L=5,\; \sum \ln P = -2.20$）：
     - $\alpha = 0$ 时：$-1.20 > -2.20$，短句 A 得分更高；
     - $\alpha = 0.7$ 时：$2^{0.7} \approx 1.6245$，$5^{0.7} \approx 3.0852$，得 $\mathrm{Score}(A) = -1.20 / 1.6245 \approx \mathbf{-0.7387}$，$\mathrm{Score}(B) = -2.20 / 3.0852 \approx \mathbf{-0.7131}$，长句 B 胜出。

工程选型上，机器翻译、语音识别（ASR）等追求唯一高确定性映射的任务常使用 Beam Search；开放式文本生成则倾向结合 Temperature、Top-K 与 Top-P 采样（见第 07 章）以避免高概率模式导致的文本重复。

---

## 四、NumPy 实现与工程注意点

以下纯 NumPy 代码复现了 Bahdanau 加性注意力、Luong 点积注意力及带对数评分与长度惩罚的 Beam Search。完整实验见 [lab05_rnn_lstm_from_scratch.py](../../code_labs/lab05_rnn_lstm_from_scratch.py)。

```python
import numpy as np


def softmax(x):
    """数值稳定 Softmax（减去最大值防止 exp 溢出）"""
    x_shift = x - np.max(x)
    exp_x = np.exp(x_shift)
    return exp_x / np.sum(exp_x)


def bahdanau_attention(s_prev, H, W_s, W_h, v_a):
    """
    Bahdanau 加性注意力
    s_prev: (d_s,)      解码器上一时刻隐藏状态
    H:      (T_x, d_h)  编码器全部时刻隐藏状态矩阵
    W_s:    (d_a, d_s)
    W_h:    (d_a, d_h)
    v_a:    (d_a,)
    """
    # 对应公式: e_tj = v_a^T tanh(W_s s_{t-1} + W_h h_j)
    proj_s = W_s @ s_prev               # (d_a,)
    proj_H = H @ W_h.T                  # (T_x, d_a)
    energy = np.tanh(proj_H + proj_s)   # 广播相加: (T_x, d_a)
    scores = energy @ v_a               # (T_x,)
    alpha = softmax(scores)             # (T_x,)
    context = alpha @ H                 # (d_h,)
    return context, alpha, scores


def luong_dot_attention(s_curr, H):
    """
    Luong 点积注意力 (Dot)
    s_curr: (d,)        解码器当前隐藏状态
    H:      (T_x, d)    编码器全部隐藏状态矩阵
    """
    # 对应公式: e_tj = s_t^T h_j
    scores = H @ s_curr                 # (T_x,)
    alpha = softmax(scores)             # (T_x,)
    context = alpha @ H                 # (d,)
    return context, alpha, scores


def beam_search_demo(transition_probs, beam_width=2, alpha=0.7):
    """
    极简 Beam Search 演示（基于给定的条件概率字典）
    transition_probs: dict[tuple[str, ...], dict[str, float]]
    返回按长度归一化分数排序的 Top-k 候选序列
    """
    # 每条 beam 存为 (累计对数概率, 词元组)
    beams = [(0.0, ("<BOS>",))]

    for step in range(2):
        candidates = []
        for log_p, seq in beams:
            next_dist = transition_probs.get(seq, {})
            for token, prob in next_dist.items():
                new_log_p = log_p + np.log(prob)
                candidates.append((new_log_p, seq + (token,)))
        # 按累计对数概率降序排序，保留前 beam_width 名
        candidates.sort(key=lambda item: item[0], reverse=True)
        beams = candidates[:beam_width]

    # 计算最终长度归一化得分（去掉 <BOS> 计实际生成长度 L）
    results = []
    for log_p, seq in beams:
        gen_tokens = seq[1:]
        L = len(gen_tokens)
        norm_score = log_p / (L ** alpha)
        results.append((gen_tokens, np.exp(log_p), log_p, norm_score))
    results.sort(key=lambda r: r[3], reverse=True)
    return results


if __name__ == "__main__":
    # 1. 验证 Bahdanau vs Luong 手算结果
    H = np.array([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])
    s = np.array([0.6, 0.8])
    W_s = np.eye(2)
    W_h = 0.5 * np.eye(2)
    v_a = np.array([1.0, 1.0])

    c_bah, a_bah, e_bah = bahdanau_attention(s, H, W_s, W_h, v_a)
    c_luo, a_luo, e_luo = luong_dot_attention(s, H)
    print("Bahdanau scores:", np.round(e_bah, 4), "alpha:", np.round(a_bah, 4), "c:", np.round(c_bah, 4))
    print("Luong    scores:", np.round(e_luo, 4), "alpha:", np.round(a_luo, 4), "c:", np.round(c_luo, 4))

    # 2. 验证 2 步 Beam Search 案例
    probs = {
        ("<BOS>",): {"小猫": 0.50, "今天": 0.40, "太阳": 0.10},
        ("<BOS>", "小猫"): {"跳": 0.30, "跑": 0.20},
        ("<BOS>", "今天"): {"下雨": 0.90, "放晴": 0.10},
    }
    print("\nGreedy (k=1):", beam_search_demo(probs, beam_width=1))
    print("Beam   (k=2):", beam_search_demo(probs, beam_width=2))
```

**工程注意点**：
1. **Attention 在 Seq2Seq 中仍是外挂模块**：2015 年的 Bahdanau/Luong 注意力仅作为连接 Encoder 与 Decoder 的交叉对齐桥梁，两者内部仍为串行执行的 LSTM/GRU。直到 Transformer 用自注意力替代循环结构，才彻底消除内部时间步串行依赖。
2. **束搜索诅咒（Beam Search Curse）**：实验表明增大束宽 $k$ 并不单调提升翻译质量。当 $k$ 过大（如 $50 \sim 500$）时，在概率校准不完善的模型上更容易搜出过早结束或高频重复的病态序列。机器翻译实践中常取 $k = 4 \sim 8$。
3. **Teacher Forcing 在现代大模型中同样通用**：Decoder-only 自回归大语言模型在预训练和监督微调（SFT）阶段均使用 Teacher Forcing，配合因果掩码在单次前向中并行计算整句所有位置的交叉熵损失。

---

## 五、课后练习与延伸阅读

### 练习 1：源序列倒序输入对朴素 Seq2Seq 的影响
在无注意力机制的朴素 Seq2Seq 模型中，Sutskever 等人（2014）发现将源句序列倒序输入编码器（如将 `A B C` 改为 `C B A`，目标序列保持 `X Y Z`）能显著提升翻译质量。结合 RNN 梯度衰减特性说明原因。

<details>
<summary>查看解答</summary>

正序输入时，源句开头 `A` 与译文开头 `X` 在计算图上的时间跨度为 $T_x$，长序列下 `A` 的信息与梯度衰减严重；一旦起始词 `X` 预测出错，受曝光偏差影响后续输出极易级联偏离。将源句倒序为 `C -> B -> A` 后，`A` 成为编码器最后读取的词元，与解码器首个预测位置 `X` 之间的时间跨度缩短至 $1$，显著提高了起始翻译准确率。引入 Attention 后任意源词均可一步直达，不再依赖倒序技巧。

</details>

### 练习 2：Bahdanau 注意力的计算复杂度与预计算缓存
设源句长度为 $T_x$，目标句长度为 $T_y$，隐藏层维度为 $d$。对比 Luong 点积与 Bahdanau 加性注意力在解码整句话时的复杂度；在 Bahdanau 公式 $e_{tj} = v_a^T \tanh(W_s s_{t-1} + W_h h_j)$ 中，若每步解码都重复计算 $W_h h_j$，应如何优化？

<details>
<summary>查看解答</summary>

解码 $T_y$ 步、每步对 $T_x$ 个 $d$ 维状态打分，两者理论时间复杂度均为 $O(T_x T_y d)$；但 Luong 点积可直接归约为矩阵乘，硬件 FLOPS 利用率显著高于逐对广播相加与 $\tanh$ 非线性运算。

在 Bahdanau 计算中，$W_h h_j$ 仅依赖编码器输出 $h_j$ 而与解码时间步 $t$ 无关，因此可在进入解码循环前**一次性预计算全部 $K_j = W_h h_j$ 并缓存**，每步解码仅计算当前 $W_s s_{t-1}$ 后广播相加即可。这一设计也是 Transformer 中交叉注意力键值缓存的思想原型。

</details>

### 练习 3：Beam Search 长度归一化手算
在 Beam Search 中，两条候选路径分别在第 3 步与第 5 步结束，原始对数概率和分别为 $-1.8$（$L=3$）与 $-2.6$（$L=5$）。计算长度归一化系数 $\alpha = 0$ 与 $\alpha = 0.8$ 时各自得分并判断胜出路径（已知 $3^{0.8} \approx 2.4082$，$5^{0.8} \approx 3.6239$）。

<details>
<summary>查看解答</summary>

- **当 $\alpha = 0$（无长度惩罚）**：
  - 路径 1（$L=3$）：$-1.8000$
  - 路径 2（$L=5$）：$-2.6000$
  - 由于 $-1.8 > -2.6$，路径 1（$L=3$）胜出。
- **当 $\alpha = 0.8$（启用长度归一化）**：
  - 路径 1（$L=3$）：$\frac{-1.8}{3^{0.8}} \approx \frac{-1.8}{2.4082} \approx \mathbf{-0.7474}$
  - 路径 2（$L=5$）：$\frac{-2.6}{5^{0.8}} \approx \frac{-2.6}{3.6239} \approx \mathbf{-0.7175}$
  - 由于 $-0.7175 > -0.7474$，路径 2（$L=5$）胜出。

</details>

### 延伸阅读
- 《动手学深度学习（D2L 中文版）》第 9.7 节 序列到序列学习（Seq2Seq）、第 9.8 节 束搜索与第 10.4 节 Bahdanau 注意力：[https://zh.d2l.ai/](https://zh.d2l.ai/)
- Christopher Olah 图解循环网络：Understanding LSTM Networks：[https://colah.github.io/posts/2015-08-Understanding-LSTMs/](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- Jay Alammar 图解 Transformer：The Illustrated Transformer：[https://jalammar.github.io/illustrated-transformer/](https://jalammar.github.io/illustrated-transformer/)
- Stanford CS231n 课程讲义（Encoder-Decoder + Attention 视觉应用）：[https://cs231n.github.io/](https://cs231n.github.io/)

---

> **章节导航**：[← 上一节：05.2 LSTM 与 GRU](./05_2_LSTM与GRU_用门控打造长期记忆高速公路.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab05_rnn_lstm_from_scratch.py`](../../code_labs/lab05_rnn_lstm_from_scratch.py) | [在线练习中心](../../docs_html/exercises.html) | [下一章：06.1 自注意力机制 →](../06_注意力机制与Transformer/06_1_自注意力机制_QKV直觉与除以根号dk的概率方差证明.md)
