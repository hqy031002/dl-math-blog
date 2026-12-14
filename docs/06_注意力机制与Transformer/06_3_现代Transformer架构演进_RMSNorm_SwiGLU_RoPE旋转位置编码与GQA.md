> **导航**：[← 上一节：06.2 多头注意力与位置编码：Transformer 完整解剖与因果掩码](./06_2_多头注意力与位置编码_Transformer完整解剖与因果掩码.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab06b_modern_transformer_rope_gqa.py`](../../code_labs/lab06b_modern_transformer_rope_gqa.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：07.1 大语言模型原理：BPE 分词、自回归预训练、采样温度与 KV Cache →](../07_大模型LLM与扩散生成模型/07_1_大语言模型原理_BPE分词_自回归预训练_采样温度与KVCache.md)

# 06.3 现代 Transformer 架构演进：RMSNorm、SwiGLU、RoPE 旋转位置编码与 GQA

对比 2017 年原版 Transformer（*Attention Is All You Need*）与 Llama 3、Qwen 2.5/3、DeepSeek、Mistral 等现代主流开源大语言模型的源码，可以发现解码器模块在四个关键组件上发生了结构性演进：
1. **归一化算法与位置**：由 Post-LayerNorm 变为 **Pre-RMSNorm**；
2. **前馈网络（FFN）**：由两层线性加 ReLU/GELU（$4d$）变为 **SwiGLU**（$\frac{8}{3}d$）；
3. **位置编码（PE）**：由输入层相加的绝对正弦位置编码，变为注意力内部对 $Q, K$ 施加的 **RoPE 旋转位置编码**；
4. **注意力头组织形式**：由标准多头注意力 **MHA**（$H_q = H_{kv}$）变为分组查询注意力 **GQA**（$H_q > H_{kv}$）。

本文逐一梳理这四项改进的设计动机，给出 RoPE 二维旋转相对不变性的代数证明与具体数值验算，并核算 Llama-3-8B 在 GQA 下的 KV Cache 显存明细。

---

## 一、现代 Decoder Block 架构全景与组件演进

下表对比了 2017 年原版 Transformer 与现代主流 LLM 在核心结构上的差异：

| 组件 | 2017 原版 Transformer | 现代主流 LLM（Llama 3 / Qwen / DeepSeek） | 核心工程动机 |
| :--- | :--- | :--- | :--- |
| **归一化位置与算法** | Post-LayerNorm（残差之后） | **Pre-RMSNorm**（子层之前） | 保持残差主干恒等通路以稳定深层梯度；省去均值归约与偏置项，降低访存同步开销 |
| **前馈网络（FFN）** | 两层线性 + ReLU/GELU（$4d$） | **SwiGLU 门控网络**（$\frac{8}{3}d$） | 引入乘法门控提升特征选择能力，同等参数预算下降低困惑度（PPL） |
| **位置编码（PE）** | 输入层**相加**绝对正弦位置编码 | 注意力内对 $Q, K$ 施加 **RoPE 旋转** | 用绝对位置编码的形式实现相对距离 $n-m$ 的内积不变性，增强长上下文外推能力 |
| **注意力头结构** | 标准多头注意力 **MHA**（$H_q = H_{kv}$） | 分组查询注意力 **GQA**（$H_q > H_{kv}$） | 在几乎不损失精度的前提下，按组共享 KV 头以成倍压缩推理期 KV Cache 显存与带宽 |

现代 Llama 风格 Decoder Block 的数据流如下：

```mermaid
flowchart TB
    X["输入隐状态 x  (shape: T × d)"] --> RN1["进化 1: Pre-RMSNorm"]
    X -.->|"纯净残差主干 (无 Norm 阻挡)"| ADD1(("+"))

    RN1 --> QKV["线性投影 Q(32头), K(8头), V(8头)<br/>进化 4: GQA 分组查询"]
    QKV --> ROPE["进化 3: 对 Q 和 K 施加 RoPE 旋转<br/>(仅依赖相对位置 n - m)"]
    ROPE --> ATTN["因果缩放点积注意力 + 投影 W_O"]
    ATTN --> ADD1

    ADD1 --> H["中间状态 h"]
    H --> RN2["Pre-RMSNorm"]
    H -.->|"纯净残差主干"| ADD2(("+"))

    RN2 --> GATE["x W_gate → SiLU 门控分支"]
    RN2 --> UP["x W_up (升维至 8/3 d)"]
    GATE --> MUL(("⊙ 逐元素相乘<br/>进化 2: SwiGLU"))
    UP --> MUL
    MUL --> DOWN["W_down (降维回 d)"]
    DOWN --> ADD2

    ADD2 --> OUT["输出隐状态 y  (shape: T × d)"]
```

注意图中的左侧虚线：残差连接主干从输入直通输出，全程不再穿过归一化层。这使得反向传播时的恒等梯度路径保持畅通，深层网络无需依赖复杂的 Learning Rate Warmup 即可稳定收敛。

---

## 二、Pre-RMSNorm 与 SwiGLU：公式推导与向量手算

### 2.1 Pre-RMSNorm：省略均值中心化的归一化算子

对单个 Token 的 $d$ 维特征向量 $x = [x_1, x_2, \dots, x_d]^T$，标准 **LayerNorm** 需要两项统计量（均值 $\mu$ 与方差 $\sigma^2$）以及两组可学习参数 $(\gamma, \beta)$：

$$\mu = \frac{1}{d}\sum_{i=1}^d x_i, \qquad \sigma^2 = \frac{1}{d}\sum_{i=1}^d (x_i - \mu)^2$$

$$\mathrm{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta$$

2019 年 Zhang 与 Sennrich 在 *Root Mean Square Layer Normalization* 中通过消融实验指出，LayerNorm 稳定训练的主要作用来自**尺度重缩放不变性（Re-scaling Invariance）**，而减去均值带来的平移中心化（Re-centering）收益极小。**RMSNorm** 据此移除均值计算与偏置项 $\beta$，仅利用向量的**均方根（Root Mean Square, RMS）**进行归一化：

$$\mathrm{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}$$

$$\mathrm{RMSNorm}(x) = \frac{x}{\mathrm{RMS}(x)} \odot \gamma = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$

**四维向量手算对比**：设 $x = [1.0, 2.0, 3.0, 4.0]^T$（$d = 4$），$\gamma = [1, 1, 1, 1]^T$，$\beta = [0, 0, 0, 0]^T$，忽略极小值 $\epsilon = 10^{-6}$：

- **LayerNorm 计算**：
  1. 均值 $\mu = \frac{1 + 2 + 3 + 4}{4} = 2.5$；
  2. 去均值 $x - \mu = [-1.5, -0.5, 0.5, 1.5]^T$；
  3. 方差与标准差：$\sigma^2 = \frac{(-1.5)^2 + (-0.5)^2 + 0.5^2 + 1.5^2}{4} = \frac{5.0}{4} = 1.25$，$\sigma = \sqrt{1.25} \approx 1.1180$；
  4. 输出：$\mathrm{LayerNorm}(x) \approx [-1.3416,\ -0.4472,\ 0.4472,\ 1.3416]^T$。

- **RMSNorm 计算**：
  1. 均方根：$\mathrm{RMS}(x) = \sqrt{\frac{1^2 + 2^2 + 3^2 + 4^2}{4}} = \sqrt{7.5} \approx 2.7386$；
  2. 直接缩放输出：
     $$\mathrm{RMSNorm}(x) = \frac{[1.0, 2.0, 3.0, 4.0]^T}{2.7386} \approx [0.3651,\ 0.7303,\ 1.0954,\ 1.4606]^T$$

从几何上看，由于 $\mathrm{RMS}(x) = \|x\|_2 / \sqrt{d}$，RMSNorm 等价于将向量 $x$ 沿原方向投影到半径为 $\sqrt{d}$ 的超球面上（本例输出模长为 $\sqrt{4} = 2$），从而在约束激活值幅度的同时完整保留向量方向。

在硬件执行层面，归一化属于典型的**显存带宽受限（Memory-Bound）**算子。RMSNorm 只需执行一次平方和跨线程归约（$\sum x_i^2$），且无需读写偏置参数 $\beta$，在大规模模型中通常比标准 LayerNorm 减少 $15\% \sim 40\%$ 的归一化算子耗时。

### 2.2 SwiGLU 门控网络与 $\frac{8}{3}d$ 维度推导

2017 年原版 FFN 包含两层线性变换（通常省略现代 LLM 中的偏置项）：

$$\mathrm{FFN}_{\text{ReLU}}(x) = \mathrm{ReLU}(x W_1) W_2, \qquad W_1 \in \mathbb{R}^{d \times 4d},\; W_2 \in \mathbb{R}^{4d \times d}$$

2020 年 Noam Shazeer 在 *GLU Variants Improve Transformer* 中验证了门控线性单元（GLU）对语言模型的增益。现代架构普遍采用 **SwiGLU**，由两条并行线性支路构成：

$$\mathrm{SwiGLU}(x) = \Big(\mathrm{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\Big) W_{\text{down}}$$

其中平滑激活函数 $\mathrm{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}$。信息支路 $x W_{\text{up}}$ 负责特征展开，门控支路 $\mathrm{SiLU}(x W_{\text{gate}})$ 根据输入动态调节各通道的放行比例，两者逐元素相乘后再经 $W_{\text{down}}$ 投影回 $d$ 维。

**为什么中间维度从 $4d$ 调整为 $\frac{8}{3}d$？**
由于 SwiGLU 包含三个大矩阵，若中间维度 $d_{\text{ff}}$ 仍保持 $4d$，总参数量会增加 $50\%$。为保证在**总参数量与计算量严格相等**的前提下与原版 FFN 对比，列参数等式：
1. 原版 FFN 参数量：$P_{\text{FFN}} = d \cdot (4d) + (4d) \cdot d = 8d^2$；
2. SwiGLU 参数量：$P_{\text{SwiGLU}} = d \cdot d_{\text{ff}} + d \cdot d_{\text{ff}} + d_{\text{ff}} \cdot d = 3 d \cdot d_{\text{ff}}$；
3. 令 $P_{\text{SwiGLU}} = P_{\text{FFN}}$：
   $$3 d \cdot d_{\text{ff}} = 8 d^2 \implies d_{\text{ff}} = \frac{8}{3} d \approx 2.667 d$$

工程实现中，为了契合 GPU Tensor Core 的分块对齐要求，通常将 $\frac{8}{3}d$ 向上取整至 128 或 256 的倍数。例如 Llama-2-7B 的 $d = 4096$，$\frac{8}{3} \times 4096 = 10922.67$，对齐 256 的倍数后取 $d_{\text{ff}} = 11008$；Llama-3-8B 则进一步扩大为 $14336$ 以增强前馈层的知识容量。

**二维向量手算 SwiGLU**：设 $x = [1.0, -1.0]$，取 $d = d_{\text{ff}} = 2$，权重矩阵为：

$$W_{\text{gate}} = \begin{bmatrix} 1.0 & 0.5 \\ -0.5 & 1.0 \end{bmatrix}, \quad W_{\text{up}} = \begin{bmatrix} 0.5 & -1.0 \\ 1.0 & 0.5 \end{bmatrix}, \quad W_{\text{down}} = \begin{bmatrix} 1.0 & 0.5 \\ -0.5 & 1.0 \end{bmatrix}$$

1. **门控支路**：$g = x W_{\text{gate}} = [1.5,\ -0.5]$，代入 $\mathrm{SiLU}(z)$：
   - $\mathrm{SiLU}(1.5) = \frac{1.5}{1 + e^{-1.5}} = \frac{1.5}{1 + 0.2231} \approx 1.2264$
   - $\mathrm{SiLU}(-0.5) = \frac{-0.5}{1 + e^{0.5}} = \frac{-0.5}{1 + 1.6487} \approx -0.1888$
2. **信息支路**：$u = x W_{\text{up}} = [-0.5,\ -1.5]$；
3. **逐元素相乘**：$h = \mathrm{SiLU}(g) \odot u = [1.2264 \times (-0.5),\ (-0.1888) \times (-1.5)] = [-0.6132,\ 0.2832]$；
4. **降维输出**：$y = h W_{\text{down}} = [-0.6132\times 1.0 + 0.2832\times(-0.5),\ -0.6132\times 0.5 + 0.2832\times 1.0] = [-0.7548,\ -0.0234]$。

---

## 三、RoPE 旋转位置编码的线性代数证明与验算

原版 Transformer 将绝对位置编码加在输入嵌入上：$x_m' = x_m + PE_m$。展开注意力内积 $(x_m + PE_m)^T W_Q^T W_K (x_n + PE_n)$ 会产生四项交叉项，语义与位置信息相互耦合，且在推理长度超出训练窗口时难以泛化。

2021 年苏剑林等人在 *RoFormer* 中提出 **RoPE（Rotary Position Embedding，旋转位置编码）**：不再对输入向量做加法偏置，而是在每一层注意力计算中，对位置 $m$ 的 Query 向量与位置 $n$ 的 Key 向量分别施加角度为 $m\theta$ 和 $n\theta$ 的二维旋转变换。由于内积仅取决于向量模长和相对夹角，两者的绝对位置在点积后相互抵消，仅保留相对距离 $n - m$。

![RoPE旋转位置编码相对不变性](../../assets/gifs/06_rope_rotation.gif)

### 3.1 二维旋转矩阵与相对位置不变性证明

定义位置索引 $m \in \{0, 1, 2, \dots\}$ 与角频率 $\theta > 0$ 对应的二维逆时针旋转矩阵：

$$R(m\theta) = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix}$$

**引理（正交旋转矩阵乘积恒等式）**：$R(m\theta)^T R(n\theta) = R\big((n-m)\theta\big)$。

**证明**：写出转置矩阵 $R(m\theta)^T$ 并按 $2 \times 2$ 矩阵乘法展开：

$$R(m\theta)^T R(n\theta) = \begin{pmatrix} \cos m\theta & \sin m\theta \\ -\sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} \cos n\theta & -\sin n\theta \\ \sin n\theta & \cos n\theta \end{pmatrix}$$

利用三角函数的和差化积恒等式，逐项计算矩阵元素：
- $(1, 1)$ 项：$\cos m\theta \cos n\theta + \sin m\theta \sin n\theta = \cos(n\theta - m\theta) = \cos\big((n-m)\theta\big)$
- $(1, 2)$ 项：$-\cos m\theta \sin n\theta + \sin m\theta \cos n\theta = -\sin(n\theta - m\theta) = -\sin\big((n-m)\theta\big)$
- $(2, 1)$ 项：$-\sin m\theta \cos n\theta + \cos m\theta \sin n\theta = \sin(n\theta - m\theta) = \sin\big((n-m)\theta\big)$
- $(2, 2)$ 项：$\sin m\theta \sin n\theta + \cos m\theta \cos n\theta = \cos(n\theta - m\theta) = \cos\big((n-m)\theta\big)$

整理即得：

$$R(m\theta)^T R(n\theta) = \begin{pmatrix} \cos(n-m)\theta & -\sin(n-m)\theta \\ \sin(n-m)\theta & \cos(n-m)\theta \end{pmatrix} = R\big((n-m)\theta\big) \qquad \blacksquare$$

**定理（RoPE 内积相对位置不变性）**：对原始二维查询向量 $q \in \mathbb{R}^2$ 和键向量 $k \in \mathbb{R}^2$ 分别施加绝对位置旋转 $q_m = R(m\theta) q$ 与 $k_n = R(n\theta) k$，则两者内积为：

$$\begin{aligned}
q_m^T k_n &= \big(R(m\theta)\, q\big)^T \big(R(n\theta)\, k\big) \\
&= q^T \, R(m\theta)^T R(n\theta) \, k \\
&= q^T \, R\big((n - m)\theta\big) \, k
\end{aligned}$$

这表明 RoPE 在实施阶段只需已知各自绝对位置 $m$ 和 $n$（可完全并行计算，且无需修改已存入 KV Cache 的历史 Key 向量），而在注意力点积阶段则严格等价于只依赖相对位移 $(n - m)$ 的双线性形式。

### 3.2 具体数值验算

设未旋转的原始向量 $q = [1,\ 0]^T$，$k = [0.8,\ 0.6]^T$，基础角频率 $\theta = 30^\circ = \frac{\pi}{6}$。对比两组绝对位置不同、但相对距离均为 $n - m = 2$ 的情景：

**场景 A：$m = 2, n = 4$（相对距离 $n - m = 2$）**
- 旋转 $q$（转角 $2\theta = 60^\circ$，$\cos 60^\circ = 0.5,\; \sin 60^\circ \approx 0.866025$）：
  $$q_2 = R(60^\circ) \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{pmatrix} 0.5 & -0.866025 \\ 0.866025 & 0.5 \end{pmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 0.500000 \\ 0.866025 \end{bmatrix}$$
- 旋转 $k$（转角 $4\theta = 120^\circ$，$\cos 120^\circ = -0.5,\; \sin 120^\circ \approx 0.866025$）：
  $$k_4 = R(120^\circ) \begin{bmatrix} 0.8 \\ 0.6 \end{bmatrix} = \begin{pmatrix} -0.5 & -0.866025 \\ 0.866025 & -0.5 \end{pmatrix} \begin{bmatrix} 0.8 \\ 0.6 \end{bmatrix} = \begin{bmatrix} -0.919615 \\ 0.392820 \end{bmatrix}$$
- 计算点积：$q_2^T k_4 = 0.500000 \times (-0.919615) + 0.866025 \times 0.392820 = -0.459808 + 0.340192 = -0.119615$。

**场景 B：$m = 7, n = 9$（整体右移 5 位，相对距离仍为 $n - m = 2$）**
- 旋转 $q$（转角 $7\theta = 210^\circ$）：$q_7 = [-0.866025,\ -0.500000]^T$
- 旋转 $k$（转角 $9\theta = 270^\circ$）：$k_9 = [0.600000,\ -0.800000]^T$
- 计算点积：$q_7^T k_9 = (-0.866025) \times 0.600000 + (-0.500000) \times (-0.800000) = -0.519615 + 0.400000 = -0.119615$。

**直接按相对距离公式验算**：

$$q^T R(2\theta) k = \begin{bmatrix} 1 & 0 \end{bmatrix} \begin{pmatrix} 0.5 & -0.866025 \\ 0.866025 & 0.5 \end{pmatrix} \begin{bmatrix} 0.8 \\ 0.6 \end{bmatrix} = 0.400000 - 0.519615 = -0.119615$$

两组完全不同的绝对位置，最终计算出的注意力点积在六位小数精度内完全一致。

### 3.3 推广到高维 $d_{\text{head}}$

对于真实模型中 $d_{\text{head}} = 128$ 的偶数维度向量，RoPE 将特征两两配对，划分为 $d/2 = 64$ 个独立的二维子平面，各平面分配几何递减的角频率：

$$\theta_i = \text{base}^{-2i / d}$$

Llama-1/2 采用 $\text{base} = 10{,}000$；Llama-3 为支持 128K 长上下文，将 $\text{base}$ 提高至 $500{,}000$ 以减缓低频分量的旋转周期。工程实现不构造稀疏的分块对角旋转矩阵，而是化简为两次逐元素乘法与一次加减：

$$R_{\Theta, m}^d x = \begin{bmatrix} x_0 \\ x_1 \\ x_2 \\ x_3 \\ \vdots \end{bmatrix} \odot \begin{bmatrix} \cos m\theta_0 \\ \cos m\theta_0 \\ \cos m\theta_1 \\ \cos m\theta_1 \\ \vdots \end{bmatrix} + \begin{bmatrix} -x_1 \\ x_0 \\ -x_3 \\ x_2 \\ \vdots \end{bmatrix} \odot \begin{bmatrix} \sin m\theta_0 \\ \sin m\theta_0 \\ \sin m\theta_1 \\ \sin m\theta_1 \\ \vdots \end{bmatrix}$$

此外，RoPE 仅作用于 $Q$ 和 $K$ 以确定注意力权重分布，不作用于承载语义内容的 $V$。

---

## 四、MHA 到 MQA 与 GQA：注意力头共享与 KV Cache 显存账本

自回归推理的解码阶段（Decode）每生成一个 Token，都需要从显存读取所有历史 Token 在每一层的 $K$ 和 $V$ 张量（即 KV Cache）。该阶段受限于 GPU 显存容量与 HBM 访存带宽，减少 KV 头的数量成为提升长上下文吞吐率的关键。

```mermaid
flowchart LR
    subgraph MHA["1. MHA 多头注意力 (2017原版)"]
        direction TB
        MQ["Q1  Q2  Q3  Q4  Q5  Q6  Q7  Q8"]
        MKV["K1V1 K2V2 K3V3 K4V4 K5V5 K6V6 K7V7 K8V8"]
        MQ --> MKV
        MNOTE["1 对 1 专属 KV<br/>表达力完整, KV Cache 最大 (100%)"]
    end

    subgraph GQA["2. GQA 分组查询注意力 (Llama 3 / Qwen)"]
        direction TB
        GQ["组1:(Q1..Q4)      组2:(Q5..Q8)"]
        GKV["共享 K1V1          共享 K2V2"]
        GQ --> GKV
        GNOTE["每 4 个 Q 共享 1 组 KV<br/>精度接近 MHA, KV Cache 降至 1/4 (25%)"]
    end

    subgraph MQA["3. MQA 多查询注意力 (极简版)"]
        direction TB
        QQ["Q1  Q2  Q3  Q4  Q5  Q6  Q7  Q8"]
        QKV["全部共享唯一一份 K1V1"]
        QQ --> QKV
        QNOTE["KV Cache 极小 (12.5%)<br/>但复杂任务质量易出现退化"]
    end

    MHA ==> GQA ==> MQA
```

- **MHA（Multi-Head Attention）**：$H_{kv} = H_q$，每个 Query 头对应独立的 Key/Value 头，显存开销最大；
- **MQA（Multi-Query Attention，2019）**：$H_{kv} = 1$，所有 Query 头共享同一组 Key/Value，显存最省，但训练稳定性与长文推理精度有损失；
- **GQA（Grouped-Query Attention，2023）**：将 $H_q$ 个 Query 头均分为 $H_{kv}$ 组（每组 $g = H_q / H_{kv}$ 个 Query 头共享同一组 Key/Value），在精度与显存占用间取得折中。

### Llama-3-8B 的 KV Cache 显存账本明细

以公开的 **Llama-3-8B** 超参数为例进行精确计算：
- 网络层数：$L = 32$；
- 隐藏维度：$d_{\text{model}} = 4096$；
- Query 头数：$H_q = 32$，单头维度 $d_{\text{head}} = 4096 / 32 = 128$；
- Key/Value 头数：GQA 下 $H_{kv} = 8$（每 4 个 Q 头共享 1 个 KV 头）；
- 数据精度：BF16，每元素占 $2\text{ Bytes}$；
- 每层缓存 K 和 V 两个张量（系数 $2$）。

单条请求、序列长度为 $S$ 个 Token 的 KV Cache 显存公式为：

$$\mathrm{Mem}_{\text{KV}} = 2 \times L \times H_{kv} \times d_{\text{head}} \times 2\text{ B} \times S$$

1. **单 Token 显存开销**：
   - 若采用传统 MHA（$H_{kv} = 32$）：
     $$2 \times 32 \times 32 \times 128 \times 2\text{ B} = 524{,}288\text{ Bytes} = 0.5\text{ MiB / Token}$$
   - 实际采用 GQA（$H_{kv} = 8$）：
     $$2 \times 32 \times 8 \times 128 \times 2\text{ B} = 131{,}072\text{ Bytes} = 0.125\text{ MiB / Token}$$

2. **不同上下文长度 $S$ 下的显存明细对比**：

| 上下文长度 $S$ | 传统 MHA（$H_{kv}=32$） | 现代 GQA（$H_{kv}=8$） | 显存节省比例 |
| :--- | :---: | :---: | :---: |
| **8K 上下文** ($S = 8{,}192$) | $4.0\text{ GiB}$ | **$1.0\text{ GiB}$** | 降为 $1/4$（节省 $3.0\text{ GiB}$） |
| **32K 长文档** ($S = 32{,}768$) | $16.0\text{ GiB}$ | **$4.0\text{ GiB}$** | 降为 $1/4$（节省 $12.0\text{ GiB}$） |
| **128K 长文本** ($S = 131{,}072$) | $64.0\text{ GiB}$（单卡 80GB 濒临上限） | **$16.0\text{ GiB}$** | 降为 $1/4$（单卡可承载多并发） |

后续的 DeepSeek-V2/V3 提出了 **MLA（Multi-Head Latent Attention，多头潜在注意力）**，通过低秩投影联合压缩 KV 表示，进一步将 KV Cache 压缩至 GQA 的数分之一，但设计目标与 GQA 一致，都是为了缓解解码期的显存容量与带宽瓶颈。

---

## 五、NumPy 实现与工程注意点

以下纯 NumPy 代码实现了 RMSNorm、SwiGLU、RoPE 与 GQA 四个核心算子，并验证了正文中的数值手算结果。完整端到端实验见 [`lab06b_modern_transformer_rope_gqa.py`](../../code_labs/lab06b_modern_transformer_rope_gqa.py)。

```python
import numpy as np


def rms_norm(x, gamma, eps=1e-6):
    """RMSNorm: 沿最后一维计算均方根"""
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return (x / rms) * gamma


def silu(z):
    """SiLU / Swish 激活函数: z * sigmoid(z)"""
    return z / (1.0 + np.exp(-z))


def swiglu(x, W_gate, W_up, W_down):
    """SwiGLU 门控前馈网络"""
    return (silu(x @ W_gate) * (x @ W_up)) @ W_down


def apply_rope(x, positions, base=10000.0, custom_theta=None):
    """
    RoPE 旋转位置编码
    x: (..., seq_len, head_dim)，要求 head_dim 为偶数
    positions: (seq_len,) 绝对位置索引
    """
    head_dim = x.shape[-1]
    assert head_dim % 2 == 0, "head_dim 必须为偶数"
    half = head_dim // 2

    if custom_theta is not None:
        freqs = np.full((half,), custom_theta, dtype=np.float64)
    else:
        freqs = base ** (-2.0 * np.arange(half) / head_dim)

    angles = np.outer(positions, freqs)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]

    out = np.empty_like(x)
    out[..., 0::2] = x_even * cos_a - x_odd * sin_a
    out[..., 1::2] = x_even * sin_a + x_odd * cos_a
    return out


def gqa_attention(Q, K, V):
    """
    分组查询注意力 (GQA)
    Q: (H_q,  T, d_head)
    K: (H_kv, T, d_head)
    V: (H_kv, T, d_head)
    要求 H_q 能被 H_kv 整除
    """
    H_q, T, d_head = Q.shape
    H_kv = K.shape[0]
    assert H_q % H_kv == 0, "H_q 必须是 H_kv 的整数倍"
    group_size = H_q // H_kv

    K_rep = np.repeat(K, repeats=group_size, axis=0)
    V_rep = np.repeat(V, repeats=group_size, axis=0)

    scores = np.matmul(Q, K_rep.transpose(0, 2, 1)) / np.sqrt(d_head)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(mask, -1e9, scores)

    scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
    weights = np.exp(scores_shift) / np.sum(np.exp(scores_shift), axis=-1, keepdims=True)
    return np.matmul(weights, V_rep), weights


if __name__ == "__main__":
    # 1. 验证 RMSNorm 手算
    x4 = np.array([1.0, 2.0, 3.0, 4.0])
    print("RMSNorm([1,2,3,4]):", np.round(rms_norm(x4, np.ones(4), eps=0.0), 4))

    # 2. 验证 RoPE 相对位置不变性手算 (m=2,n=4 vs m=7,n=9)
    q = np.array([[1.0, 0.0]])
    k = np.array([[0.8, 0.6]])
    theta = np.pi / 6
    q2 = apply_rope(q, np.array([2]), custom_theta=theta)[0]
    k4 = apply_rope(k, np.array([4]), custom_theta=theta)[0]
    q7 = apply_rope(q, np.array([7]), custom_theta=theta)[0]
    k9 = apply_rope(k, np.array([9]), custom_theta=theta)[0]
    print(f"RoPE (m=2,n=4) dot = {np.dot(q2, k4):.6f}")
    print(f"RoPE (m=7,n=9) dot = {np.dot(q7, k9):.6f}")

    # 3. 验证 GQA 形状 (32 Q heads, 8 KV heads -> 4x KV Cache 压缩)
    np.random.seed(0)
    Q = np.random.randn(32, 6, 128)
    K = np.random.randn(8, 6, 128)
    V = np.random.randn(8, 6, 128)
    out, _ = gqa_attention(Q, K, V)
    print("GQA output shape:", out.shape)
```

**工程注意点**：
1. **RoPE 的注入时机**：正弦位置编码仅在首层输入相加一次，而 RoPE 是在**每一层自注意力计算内部**作用于 $Q$ 和 $K$，从而确保各层都能稳定感知相对位置，不会随网络深度衰减。
2. **GQA 减少的是 KV 访存与缓存而非 $Q K^T$ 乘加量**：GQA 确实减少了 $W^K, W^V$ 的参数量和 KV Cache 占用，但在计算 $Q K^T$ 和 $A V$ 时，所有 $H_q$ 个 Query 头仍需各自执行注意力计算（CUDA 内核通常通过索引广播避免物理复制 `np.repeat`）。然而由于解码期主要受限于显存带宽而非算力，GQA 仍能带来接近 $H_q / H_{kv}$ 倍的吞吐提升。
3. **RMSNorm 的不变性边界**：LayerNorm 同时具备平移不变性（$\mathrm{LN}(x + c) = \mathrm{LN}(x)$）和正数缩放不变性（$\mathrm{LN}(\lambda x) = \mathrm{LN}(x),\; \lambda > 0$）；RMSNorm 主动舍弃了平移不变性，仅保留正数缩放不变性。

---

## 六、课后练习与延伸阅读

### 练习 1：RoPE 的正交保长性质（线性代数证明）
RoPE 旋转矩阵 $R(m\theta)$ 是一个正交矩阵，其行列式 $\det\big(R(m\theta)\big) = 1$。请说明对 $q$ 和 $k$ 施加 RoPE 旋转后，向量的 $L_2$ 范数 $\|q\|_2$ 与 $\|k\|_2$ 是否会发生变化，以及该性质对长序列训练稳定性的意义。

<details>
<summary>查看解答</summary>

- **范数保持不变**：由正交矩阵性质 $R(m\theta)^T R(m\theta) = I$，可得 $\|R(m\theta) q\|_2^2 = q^T R(m\theta)^T R(m\theta) q = q^T I q = \|q\|_2^2$。旋转变换只改变向量方向，不缩放模长。
- **对稳定性的意义**：无论序列位置索引 $m$ 增大到多少（例如从数百扩展至数十万），旋转后的 $Q_m$ 与 $K_n$ 范数始终与原向量一致，不会因为位置编号增大引起点积方差漂移或数值爆炸。

</details>

### 练习 2：SwiGLU 中间维度对齐计算（架构设计）
假设需要设计一个隐藏维度 $d = 3072$ 的现代语言模型。如果要求 SwiGLU 前馈网络的参数量与传统 $4d$ FFN 严格持平，并且中间维度 $d_{\text{ff}}$ 对齐到 $256$ 的整数倍以匹配 Tensor Core 分块，则 $d_{\text{ff}}$ 应设为多少？

<details>
<summary>查看解答</summary>

- 根据参数量相等条件：$d_{\text{ff}} = \frac{8}{3} d = \frac{8}{3} \times 3072 = 8 \times 1024 = 8192$。
- 检验对齐条件：$8192 \div 256 = 32$，恰好为 $256$ 的整数倍，因此直接取 $d_{\text{ff}} = 8192$。此时 SwiGLU 三个矩阵总参数为 $3 \times 3072 \times 8192 = 75{,}497{,}472$，与传统两层 FFN 参数量（$2 \times 3072 \times 12288 = 75{,}497{,}472$）完全相等。

</details>

### 练习 3：70B 模型的 GQA 显存核算（系统设计）
某 70B 大模型共有 $L = 80$ 层，$H_q = 64$ 个 Query 头，每头维度 $d_{\text{head}} = 128$，采用 GQA 且 $H_{kv} = 8$（每 8 个 Q 头共享 1 组 KV），精度为 BF16（2 字节）。请问单条请求在上下文长度 $S = 4096$ 时的 KV Cache 显存占用是多少 GiB？若改回标准 MHA（$H_{kv} = 64$），显存占用是多少 GiB？

<details>
<summary>查看解答</summary>

- **GQA（$H_{kv} = 8$）**：
  $$\mathrm{Mem}_{\text{GQA}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} \times 4096 = 1{,}342{,}177{,}280\text{ Bytes} = 1.25\text{ GiB}$$
  （单 Token 开销为 $2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ B} = 320\text{ KiB}$，乘以 $4096$ 得 $1{,}310{,}720\text{ KiB} = 1280\text{ MiB} = 1.25\text{ GiB}$。）
- **标准 MHA（$H_{kv} = 64$）**：
  由于 $H_{kv}$ 扩大 $64 / 8 = 8$ 倍，显存占用同步增至 $8 \times 1.25 = 10.0\text{ GiB}$。在 70B 量级模型上，GQA 将单并发 KV Cache 缩减至原来的 $1/8$，显著降低了高并发部署门槛。

</details>

### 延伸阅读
- Jay Alammar 图解 Transformer：[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- 3Blue1Brown 神经网络与深度学习系列：[3Blue1Brown: Neural Networks Playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- 《动手学深度学习》在线中文教材：[Dive into Deep Learning (zh.d2l.ai)](https://zh.d2l.ai/)
- 斯坦福 CS231n 课程讲义：[CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/)

---

> **导航**：[← 上一节：06.2 多头注意力与位置编码：Transformer 完整解剖与因果掩码](./06_2_多头注意力与位置编码_Transformer完整解剖与因果掩码.md) | [返回专栏总目录](../../README.md) | [在线练习中心](../../docs_html/exercises.html) | [下一节：07.1 大语言模型原理：BPE 分词、自回归预训练、采样温度与 KV Cache →](../07_大模型LLM与扩散生成模型/07_1_大语言模型原理_BPE分词_自回归预训练_采样温度与KVCache.md)
