> **导航**：[← 上一节：09.3 变分自编码器 VAE 与重参数化技巧](./09_3_变分自编码器VAE与重参数化技巧_把潜空间变成连续画布.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab09_pca_kmeans_vae_clip.py`](../../code_labs/lab09_pca_kmeans_vae_clip.py) | [在线练习中心](../../docs_html/exercises.html) | [下一章：10.1 生成对抗网络 GAN →](../10_生成对抗网络GAN与流匹配/10_1_生成对抗网络GAN_极小极大博弈与JS散度等价证明.md)

# 09.4 对比学习与 CLIP 多模态：让图像和文字在同一个向量空间相遇

在 [09.3 节 VAE](./09_3_变分自编码器VAE与重参数化技巧_把潜空间变成连续画布.md) 中，模型通过在像素空间最小化重构损失学习低维特征，这会迫使编码器将大量与语义无关的局部纹理、光照背景等高频像素细节编码进潜向量。**自监督对比学习（Contrastive Learning）**去掉了像素级解码器，转而在低维表征空间中直接构建实例级判别目标：拉近互为正样本的表征向量，推远互为负样本的表征向量。当该范式推广到图像—文本配对数据时，即形成了跨模态对齐模型 **CLIP**。

本文按以下主线展开：
1. 阐明对比学习的对称双塔结构与单位超球面几何约束（L2 归一化消除模长自由度）；
2. 推导 **InfoNCE** 损失作为温度缩放 $N$ 分类交叉熵的本质，并通过温度 $\tau \in \{1.0, 0.5, 0.07\}$ 数值算例量化其对困难负样本梯度权重的影响；
3. 对比单模态 SimCLR 与多模态 CLIP 的对称交叉熵矩阵形式，说明 **Zero-Shot（零样本）**分类的向量投影原理；
4. 全程手算 $3 \times 3$ 相似度矩阵的对称 InfoNCE Loss，并与 NumPy 实现核对。

---

## 一、问题引入与双塔对称对齐架构

相较于逐像素重建，识别或检索任务只需要表征保留判别性语义特征。对比学习依靠数据自身伴随的配对关系构造监督信号：
- **单模态自监督（如 SimCLR）**：对同一图像施加两次独立随机增强（裁剪、色彩抖动等）形成正样本对，同批次其余图像视作负样本；
- **多模态图文对齐（如 OpenAI CLIP）**：利用大规模图文配对数据 $(I_i, T_i)$，分别通过图像编码器与文本编码器映射至同一 $d$ 维向量空间，拉近成对图文特征的余弦相似度，推远批次内所有非配对组合 $(I_i, T_j)_{j\ne i}$。

| 符号 | 名称 | 含义 |
| :--- | :--- | :--- |
| $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ | 原始特征向量 | 编码器直接输出的 $d$ 维表征（例如 $d=512$）。 |
| $\hat{\mathbf{u}}, \hat{\mathbf{v}}$ | L2 归一化单位向量 | 除以自身 L2 范数后的向量，位于半径为 $1$ 的单位超球面 $S^{d-1}$ 上。 |
| $\mathrm{sim}(\mathbf{u}, \mathbf{v})$ | 余弦相似度 | 两个特征向量夹角的余弦值 $\cos\theta \in [-1, 1]$。 |
| $\mathbf{q}, \mathbf{k}_+, \mathbf{k}_j$ | 查询 / 正样本 / 负样本向量 | 当前锚点表征 $\mathbf{q}$、配对正样本 $\mathbf{k}_+$ 与第 $j$ 个负样本 $\mathbf{k}_j$。 |
| $\tau$ | 温度系数（Temperature） | 正标量超参数，控制 Softmax 概率分布的陡峭程度。 |
| $I_i, T_i$ | 第 $i$ 组图像与文本 | 同一训练批次中天然成对的第 $i$ 张图像与第 $i$ 条描述文本。 |
| $S, L$ | 相似度矩阵与缩放 Logits | $N \times N$ 余弦相似度矩阵 $S$ 与温度缩放后的矩阵 $L = S/\tau$。 |

![CLIP图文对比学习矩阵](../../assets/gifs/09_clip_contrastive.gif)

```mermaid
flowchart TB
    IMG["Batch 图像 I_1 ... I_N"] --> IE["Image Encoder<br/>(ViT / ResNet) + L2 归一化"]
    TXT["Batch 文本 T_1 ... T_N"] --> TE["Text Encoder<br/>(Transformer) + L2 归一化"]
    IE -->|"I_hat: (N, d)"| MAT["缩放相似度矩阵 S = I_hat · T_hat^T / τ<br/>形状: (N, N)"]
    TE -->|"T_hat: (N, d)"| MAT
    MAT -->|"按行 Softmax（图找文）"| L1["L_i2t = CE(S, [0,1,...,N-1])"]
    MAT -->|"按列 Softmax（文找图）"| L2["L_t2i = CE(S^T, [0,1,...,N-1])"]
    L1 --> AVG["对称 CLIP Loss = (L_i2t + L_t2i) / 2"]
    L2 --> AVG
```

上图与流程图展示了 CLIP 的矩阵计算结构：主对角线元素对应真实的配对图文 $(I_i, T_i)$，非对角线元素对应 $N^2 - N$ 个错配负样本对。

> [!WARNING]
> **概念辨析**：
> 1. **自监督并非无监督信号**：对比学习无需人工逐类打标，其监督信号来自样本自身的数据增强不变性或网页图文共现配对关系；
> 2. **CLIP 属于判别式跨模态表征模型**：它负责将图像与文本对齐至统一语义空间以支持检索与分类，生成图像通常需结合扩散模型（如 Stable Diffusion）以 CLIP 文本嵌入作为条件。

---

## 二、核心几何约束：L2 归一化与余弦相似度

在计算相似度之前，对比学习强制对输出特征执行 **L2 归一化**，将其投影至单位超球面 $S^{d-1} = \{\mathbf{z}\in\mathbb{R}^d : \|\mathbf{z}\|_2 = 1\}$。

### 2.1 消除模长自由度导致的尺度发散

若直接以未归一化的向量内积 $\mathbf{u}^T \mathbf{v} = \|\mathbf{u}\|_2\|\mathbf{v}\|_2\cos\theta$ 作为相似度打分进入交叉熵，编码器可通过不断放大特征向量的欧氏范数来拉大正确对与错误对之间的绝对差值（即使方向角 $\theta$ 几乎没有改善）。特征模长持续膨胀会导致 $\exp(\mathbf{u}^T\mathbf{v})$ 迅速数值溢出为 `Inf` 或 `NaN`，且破坏角度层面的语义度量。

强制所有特征向量满足 $\|\hat{\mathbf{u}}\|_2 = \|\hat{\mathbf{v}}\|_2 = 1$ 后，模长自由度被彻底锁定，优化器只能通过旋转向量方向来增大正样本相似度并推开负样本。

| 符号 | 几何意义 | 计算公式 |
| :--- | :--- | :--- |
| $\|\mathbf{u}\|_2$ | 向量 $\mathbf{u}$ 的 L2 范数 | $\sqrt{u_1^2 + u_2^2 + \dots + u_d^2}$ |
| $\hat{\mathbf{u}}$ | 单位化特征向量 | $\mathbf{u} / \|\mathbf{u}\|_2$，满足 $\|\hat{\mathbf{u}}\|_2 = 1$ |
| $\theta$ | 两向量在 $\mathbb{R}^d$ 中的夹角 | $\theta \in [0, \pi]$（$0$ 为完全同向，$\pi/2$ 正交，$\pi$ 反向） |

### 2.2 矩阵化批量计算

给定未归一化向量 $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$：

$$\hat{\mathbf{u}} = \frac{\mathbf{u}}{\|\mathbf{u}\|_2}, \qquad \hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$$

单位向量内积即为夹角余弦值：

$$\mathrm{sim}(\mathbf{u}, \mathbf{v}) = \hat{\mathbf{u}}^T \hat{\mathbf{v}} = \frac{\mathbf{u}^T \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = \cos\theta \in [-1, 1]$$

当批大小为 $N$ 时，将单位化图像特征矩阵 $\hat{\mathbf{I}} \in \mathbb{R}^{N \times d}$ 与文本特征矩阵 $\hat{\mathbf{T}} \in \mathbb{R}^{N \times d}$ 直接相乘 $\hat{\mathbf{I}}\hat{\mathbf{T}}^T$，一次矩阵乘法即可得到全部 $N \times N$ 对图文的余弦相似度矩阵。

> [!WARNING]
> **实现细节**：
> 1. 对形状 `(N, d)` 的批量特征做归一化时，必须指定 `axis=1, keepdims=True`，使每个样本除以自身的模长；
> 2. 工程代码中常写作 `u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-12)`，防止零向量触发除零产生 `NaN`。

---

## 三、InfoNCE 损失与温度系数 $\tau$ 的梯度分析

### 3.1 InfoNCE 与 $N$ 分类交叉熵的等价性

给定锚点向量 $\mathbf{q}$、其配对正样本 $\mathbf{k}_+$ 以及同批次中的 $N-1$ 个负样本 $\{\mathbf{k}_j\}_{j \ne +}$，**InfoNCE（Information Noise-Contrastive Estimation）**损失定义为：

$$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp\!\left(\mathrm{sim}(\mathbf{q}, \mathbf{k}_+) / \tau\right)}{\exp\!\left(\mathrm{sim}(\mathbf{q}, \mathbf{k}_+) / \tau\right) + \sum_{j \ne +} \exp\!\left(\mathrm{sim}(\mathbf{q}, \mathbf{k}_j) / \tau\right)}$$

令缩放后的候选项打分为 $z_k = \mathrm{sim}(\mathbf{q}, \mathbf{k}_k)/\tau$（正样本下标记作 $y$），由 [01.2 逻辑回归与交叉熵](../01_回归分类与泛化基石/01_2_逻辑回归与交叉熵_从概率到分类边界.md) 可知，Softmax 选出正样本的概率为：

$$P(y \mid \mathbf{q}) = \frac{e^{z_y}}{\sum_{k=1}^N e^{z_k}}$$

取负对数 $-\log P(y \mid \mathbf{q})$ 即与 InfoNCE 公式完全一致。因此，InfoNCE 在优化形式上等价于在缩放因子 $1/\tau$ 作用下的 **$N$ 分类交叉熵损失**。

| 符号 | 含义 | 在 $N$ 分类交叉熵中的角色 |
| :--- | :--- | :--- |
| $\mathbf{q}$ | 查询样本嵌入 | 待分类输入表征。 |
| $\mathbf{k}_+$ | 配对正样本嵌入 | 真实目标类别对应的原型向量。 |
| $\{\mathbf{k}_j\}_{j \ne +}$ | 同批次其余样本嵌入 | 其余 $N-1$ 个干扰类别原型。 |
| $z_k = \mathrm{sim}(\mathbf{q}, \mathbf{k}_k) / \tau$ | Logit | 缩放后的未归一化对数几率。 |
| $\tau > 0$ | 温度系数 | 调节 Logit 动态范围的尺度因子。 |

### 3.2 温度系数 $\tau$ 对困难负样本梯度的调控（数值算例）

由于单位向量的余弦相似度受限于 $[-1, 1]$ 区间，若取 $\tau = 1$，即使在 $N=1000$ 类的均匀非相关对比中，正样本最大概率上限仅为 $\frac{e^1}{e^1 + 999e^0} \approx 0.27\%$，概率信号过于平坦。

更关键的是，对任意负样本打分 $z_j$（$j \ne y$）求交叉熵损失偏导，由 Softmax 求导性质可得：

$$\frac{\partial \mathcal{L}_{\text{InfoNCE}}}{\partial z_j} = p_j = \frac{e^{z_j}}{\sum_{k=1}^N e^{z_k}}$$

即**每个负样本分摊到的反向推离梯度严格正比于其 Softmax 概率 $p_j$**。下面以一组具体余弦相似度算例观察 $\tau$ 的调节效应：
设锚点与 3 个候选文本的余弦相似度分别为：
- 正样本：$\mathrm{sim}_+ = 0.80$；
- 困难负样本（语义接近）：$\mathrm{sim}_{\text{hard}} = 0.70$；
- 简单负样本（语义无关）：$\mathrm{sim}_{\text{easy}} = 0.10$。

分别代入 $\tau = 1.0$、$\tau = 0.5$ 与 $\tau = 0.07$（CLIP 初始温度），计算缩放后 Logits 与 Softmax 分布：

| 温度 $\tau$ | 缩放后 Logits $(S / \tau)$ | 正样本概率 $p_+$ | 困难负样本概率 $p_{\text{hard}}$ | 简单负样本概率 $p_{\text{easy}}$ | 概率分布与负样本梯度分配 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **$\tau = 1.0$** | $[0.80,\; 0.70,\; 0.10]$ | $42.4\%$ | $38.4\%$ | $19.2\%$ | 简单负样本仍占近 $20\%$ 梯度权重，困难样本区分度不足 |
| **$\tau = 0.5$** | $[1.60,\; 1.40,\; 0.20]$ | $48.8\%$ | $39.9\%$ | $11.3\%$ | 分布开始集中，简单样本权重下降 |
| **$\tau = 0.07$** | $[11.43,\; 10.00,\; 1.43]$ | **$80.7\%$** | **$19.3\%$** | **$0.0036\%$** | 简单负样本权重趋近于 $0$，几乎全部负样本推斥梯度集中到困难负样本 |

从数值对比可见：
- **$\tau$ 减小**：Softmax 分布变陡峭，负样本梯度向相似度较高的**困难负样本（Hard Negatives）**集中，迫使模型学习细粒度判别特征；
- **$\tau$ 过小**：梯度集中在极少数高相似负样本上，易造成梯度方差过大与训练震荡。CLIP 将对数放大倍率参数化为可学习标量 $1/\tau = \exp(t)$（初始化为 $1/0.07 \approx 14.3$），并在每次梯度更新后截断其上限不超过 $100$（即 $\tau \ge 0.01$）以维持数值稳定。

> [!WARNING]
> **参数定义区分**：标准数学公式中写作**除以** $\tau$（`logits = sim / tau`）；在 PyTorch/NumPy 工程实现中常直接学习倍率 `logit_scale = exp(t)` 并写作 `logits = sim * logit_scale`，即 `logit_scale` 对应 $1/\tau$。同时计算 Softmax 前应沿归一化轴减去最大值，利用 Log-Sum-Exp 技巧防止指数溢出。

---

## 四、SimCLR 到 CLIP：对称 InfoNCE 与零样本推理

先对照单模态自监督 SimCLR 与多模态 CLIP 的关键差异：

| 算法 | 正样本构造方式 | 负样本来源 | 损失函数形式 |
| :--- | :--- | :--- | :--- |
| **SimCLR**（单模态视觉） | 同一图像经两次随机数据增强得到视图对 $(x_i, \tilde{x}_i)$ | 同批次其余 $2(N-1)$ 张增强视图 | 单塔对称 InfoNCE（NT-Xent，依赖大 Batch 提供负样本） |
| **CLIP**（多模态图文） | 天然成对的（第 $i$ 张图 $I_i$，配文 $T_i$） | 同批次其余 $N-1$ 个非配对组合 $(I_i, T_j)_{j\ne i}$ | **图文双塔对称 InfoNCE**（按行“图找文” + 按列“文找图”取均值） |

对于包含 $N$ 组图文对的批次，构建缩放相似度矩阵 $L_{ij} = \frac{\hat{\mathbf{I}}_i^T \hat{\mathbf{T}}_j}{\tau}$。若仅单向按行计算“图像检索文本”损失，部分边缘文本样本可能缺少约束而游离于语义流形之外；因此 CLIP 采用**双向对称交叉熵**：

$$\mathcal{L}_{\text{i2t}} = -\frac{1}{N}\sum_{i=1}^N \log \frac{e^{L_{ii}}}{\sum_{j=1}^N e^{L_{ij}}}, \qquad \mathcal{L}_{\text{t2i}} = -\frac{1}{N}\sum_{j=1}^N \log \frac{e^{L_{jj}}}{\sum_{i=1}^N e^{L_{ij}}}, \qquad \mathcal{L}_{\text{CLIP}} = \frac{1}{2}\left(\mathcal{L}_{\text{i2t}} + \mathcal{L}_{\text{t2i}}\right)$$

其中 $\mathcal{L}_{\text{i2t}}$ 固定行索引 $i$ 对列索引 $j$ 求和（**按行 Softmax**）；$\mathcal{L}_{\text{t2i}}$ 固定列索引 $j$ 对行索引 $i$ 求和（**按列 Softmax**，等价于对转置矩阵 $L^T$ 按行计算交叉熵）。

### Zero-Shot（零样本）分类原理

传统监督分类网络（如 ImageNet 训练的 ResNet）将分类头权重矩阵 $W \in \mathbb{R}^{C \times d}$ 固定在闭集 $C$ 个类别上，面对训练集未定义的新类别必须重新标注并微调。CLIP 借助对齐后的跨模态文本空间，无需额外样本微调即可动态生成任意开放词表的分类器：
1. **构造文本提示（Prompt Template）**：将候选类别名称填入自然语言模板（例如 `"a photo of a cat"`、`"a photo of a capybara"`、`"a photo of a plane"`）；
2. **合成动态分类权重矩阵**：将 $C$ 条提示文本送入冻结的文本编码器并执行 L2 归一化，得到单位向量 $\hat{\mathbf{T}}_1, \dots, \hat{\mathbf{T}}_C \in \mathbb{R}^d$，即构成一个动态生成的 $C \times d$ 线性分类头；
3. **球面内积推理**：对测试图像计算归一化特征 $\hat{\mathbf{I}}$，取与文本原型向量余弦相似度最大的类别作为预测结果：
   $$\hat{y} = \arg\max_{c \in \{1,\dots,C\}} (\hat{\mathbf{I}}^T \hat{\mathbf{T}}_c)$$

> [!WARNING]
> **工程提示**：计算 $\mathcal{L}_{\text{t2i}}$ 时切勿忘记对打分矩阵转置 `logits.T`；零样本推理时使用接近预训练网页文本分布的完整句式（如 `"a photo of a {label}"`）通常显著优于单独输入单词标签。

---

## 五、$3 \times 3$ 相似度矩阵对称 InfoNCE 完整手算

设一个微型 Batch 包含 $N = 3$ 组图文对，经 L2 归一化后算得余弦相似度矩阵 $S$，取温度 $\tau = 0.5$（等价于将元素乘以 $2$）：

$$S = \begin{bmatrix} 0.8 & 0.2 & -0.1 \\ 0.1 & 0.9 & 0.3 \\ 0.0 & 0.2 & 0.7 \end{bmatrix} \implies L = \frac{S}{0.5} = \begin{bmatrix} \mathbf{1.6} & 0.4 & -0.2 \\ 0.2 & \mathbf{1.8} & 0.6 \\ 0.0 & 0.4 & \mathbf{1.4} \end{bmatrix}$$

逐元素取自然指数 $E_{ij} = e^{L_{ij}}$（保留 4 位小数）：

$$E = \begin{bmatrix} \mathbf{4.9530} & 1.4918 & 0.8187 \\ 1.2214 & \mathbf{6.0496} & 1.8221 \\ 1.0000 & 1.4918 & \mathbf{4.0552} \end{bmatrix}$$

### 5.1 按行计算“图找文”交叉熵 $\mathcal{L}_{\text{i2t}}$

- **第 1 行（图 1 匹配文 1）**：行和 $= 4.9530 + 1.4918 + 0.8187 = 7.2635$
  $$P_{1\to 1} = \frac{4.9530}{7.2635} = 0.6819 \implies -\ln(0.6819) = \mathbf{0.3829}$$
- **第 2 行（图 2 匹配文 2）**：行和 $= 1.2214 + 6.0496 + 1.8221 = 9.0931$
  $$P_{2\to 2} = \frac{6.0496}{9.0931} = 0.6653 \implies -\ln(0.6653) = \mathbf{0.4075}$$
- **第 3 行（图 3 匹配文 3）**：行和 $= 1.0000 + 1.4918 + 4.0552 = 6.5470$
  $$P_{3\to 3} = \frac{4.0552}{6.5470} = 0.6194 \implies -\ln(0.6194) = \mathbf{0.4790}$$
- **行向平均损失**：
  $$\mathcal{L}_{\text{i2t}} = \frac{0.3829 + 0.4075 + 0.4790}{3} = \mathbf{0.4231}$$

### 5.2 按列计算“文找图”交叉熵 $\mathcal{L}_{\text{t2i}}$

注意：尽管分子同为主对角线元素，但分母的负样本集合切换为同一文本与其余图像的相似度，因此列向概率与行向概率不同：

- **第 1 列（文 1 匹配图 1）**：列和 $= 4.9530 + 1.2214 + 1.0000 = 7.1744$
  $$Q_{1\to 1} = \frac{4.9530}{7.1744} = 0.6904 \implies -\ln(0.6904) = \mathbf{0.3705}$$
- **第 2 列（文 2 匹配图 2）**：列和 $= 1.4918 + 6.0496 + 1.4918 = 9.0332$
  $$Q_{2\to 2} = \frac{6.0496}{9.0332} = 0.6697 \implies -\ln(0.6697) = \mathbf{0.4009}$$
- **第 3 列（文 3 匹配图 3）**：列和 $= 0.8187 + 1.8221 + 4.0552 = 6.6960$
  $$Q_{3\to 3} = \frac{4.0552}{6.6960} = 0.6056 \implies -\ln(0.6056) = \mathbf{0.5015}$$
- **列向平均损失**：
  $$\mathcal{L}_{\text{t2i}} = \frac{0.3705 + 0.4009 + 0.5015}{3} = \mathbf{0.4243}$$

### 5.3 合成对称 CLIP 损失并对照随机基线

$$\mathcal{L}_{\text{CLIP}} = \frac{0.4231 + 0.4243}{2} = \mathbf{0.4237}$$

在 $N=3$ 的均匀随机初始化基线下，猜测概率为 $1/3$，对应损失为 $-\ln(1/3) = \ln 3 \approx 1.0986$。当前损失 `0.4237` 明显低于随机基线 `1.0986`；随着训练继续将对角线推向 $+1.0$、非对角线推离，$L$ 趋向极小。

---

## 六、NumPy 实现与工程注意点

对应 [code_labs/lab09_pca_kmeans_vae_clip.py](../../code_labs/lab09_pca_kmeans_vae_clip.py) 中的 `part4_clip_symmetric_infonce`（第 263～329 行），核心矩阵实现如下：

```python
# 1. L2 单位球面归一化（第 275-276 行）
img_norm = img_emb / np.linalg.norm(img_emb, axis=1, keepdims=True)
txt_norm = txt_emb / np.linalg.norm(txt_emb, axis=1, keepdims=True)

# 2. B×B 余弦相似度矩阵除以温度 tau（第 278-279 行）
sim = img_norm @ txt_norm.T
logits = sim / tau

# 3. 数值稳定行/列 Softmax 与对称交叉熵（第 283-287 行）
idx = np.arange(sim.shape[0])
loss_i2t = -np.mean(np.log(row_softmax(logits)[idx, idx] + 1e-15))
loss_t2i = -np.mean(np.log(row_softmax(logits.T)[idx, idx] + 1e-15))
clip_loss = 0.5 * (loss_i2t + loss_t2i)
```

**代码与工程注意点**：
1. `img_norm @ txt_norm.T` 形状变化为 `(B, d) @ (d, B) -> (B, B)`，一次性得出全批次成对余弦相似度。
2. `idx = np.arange(sim.shape[0])` 结合 `[idx, idx]` 利用花式索引抽取矩阵主对角线上的 $B$ 个正样本概率。
3. `+ 1e-15` 防止极端概率下 `np.log(0)` 产生 `-inf` 或 `NaN`。
4. `row_softmax(logits.T)` 通过转置矩阵复用行 Softmax 函数完成列向交叉熵计算。
5. **工程自查清单**：① 必须先 L2 归一化再算内积；② Softmax 计算前减最大值保证数值稳定；③ 训练第 0 步损失应接近 $\ln B$；④ 勿遗漏 `.T` 转置计算对称项。

在 $B=4,\; \tau=0.10$ 的实测脚本中，随着模拟对齐程度 $\alpha$ 从 $0$ 演进到 $1$，对角线余弦相似度均值从 `-0.169` 上升至 `+1.000`，CLIP Loss 从 `4.2531` 下降至 `0.000136`。

---

## 七、课后练习与延伸阅读

### 练习 1：大 Batch Size 的作用机制（概念题）
SimCLR 与 CLIP（训练 Batch Size 可达 $32{,}768$）为什么高度依赖大 Batch Size？若设置 $B = 2$ 会带来什么局限？

<details>
<summary>查看解答</summary>

InfoNCE 将同一 Batch 内其余 $B-1$ 个样本全部作为负样本构成 $B$ 分类任务：
- 当 $B=2$ 时，每次仅需将正样本与单个随机负样本区分开，模型容易依赖浅层统计特征（如整体色调、背景分布）完成任务，无法学到细粒度语义；
- 当 $B=32{,}768$ 时，同批次内极大概率包含语义相近的**困难负样本**（如不同犬种或相似场景的不同描述），从而迫使双塔编码器提取具有高区分度的细粒度语义表征。

</details>

### 练习 2：表征坍塌（Representation Collapse）与负样本的作用（概念题）
若在对比损失中删除所有负样本分母项，仅最大化正样本对余弦相似度 $\hat{\mathbf{I}}_i^T \hat{\mathbf{T}}_i$，网络会收敛到什么退化解？

<details>
<summary>查看解答</summary>

会出现**表征坍塌（Representation Collapse）**：图像与文本编码器只需忽略所有输入特征，将全部图像和全部文本映射为同一个常数单位向量 $\mathbf{c} = (1, 0, \dots, 0)^T$。此时所有正样本对的余弦相似度均达到理论上限 $+1.0$，但表征空间丧失任何语义区分能力。InfoNCE 分母中的负样本排斥项提供了对抗坍塌的均匀化约束。

</details>

### 练习 3：随机初始化第 0 步损失验算（计算题）
假设某 CLIP 模型训练的 Batch Size 为 $B = 1024$，在训练第 0 步（参数随机初始化，相似度矩阵元素近似为 $0$）时，预期的初始 CLIP Loss 应接近多少？

<details>
<summary>查看解答</summary>

当缩放相似度矩阵各元素均近似为 $0$ 时，每行与每列的 Softmax 概率退化为均匀分布 $1/B = 1/1024$，因此按行和按列交叉熵均等于：

$$\mathcal{L}_0 \approx -\ln\!\left(\frac{1}{1024}\right) = \ln(1024) = 10\ln 2 \approx \mathbf{6.9315}$$

故初始 CLIP Loss 应接近 `6.9315`。若第 0 步观测值明显偏离 $\ln B$，需排查特征归一化、温度系数方向或矩阵对齐逻辑。

</details>

### 延伸阅读
- Stanford CS231n 课程笔记（Self-Supervised Learning 章节）：[https://cs231n.github.io/](https://cs231n.github.io/)
- Lilian Weng 技术博客（表征学习与生成模型对比）：[From Autoencoder to Beta-VAE](https://lilianweng.github.io/posts/2018-08-12-vae/)
- 《动手学深度学习》在线中文教材（Transformer 与多模态实践）：[https://zh.d2l.ai/](https://zh.d2l.ai/)
- 3Blue1Brown 线性代数的本质（点积与高维投影空间）：[YouTube 播放列表](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)

---

> **导航**：[← 上一节：09.3 变分自编码器 VAE 与重参数化技巧](./09_3_变分自编码器VAE与重参数化技巧_把潜空间变成连续画布.md) | [返回专栏总目录](../../README.md) | [在线练习中心](../../docs_html/exercises.html) | [下一章：10.1 生成对抗网络 GAN →](../10_生成对抗网络GAN与流匹配/10_1_生成对抗网络GAN_极小极大博弈与JS散度等价证明.md)
