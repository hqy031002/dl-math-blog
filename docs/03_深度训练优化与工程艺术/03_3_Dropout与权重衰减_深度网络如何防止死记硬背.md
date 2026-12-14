> **导航**：[← 上一节：03.2 梯度消失与归一化](./03_2_梯度消失与归一化_Xavier_Kaiming初始化与BN_LN对比.md) | [返回专栏总目录](../../README.md) | **当前：第 03 章 · 第 03 节** | [配套源码：`lab03_optimizers_bn_dropout.py`](../../code_labs/lab03_optimizers_bn_dropout.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：03.4 学习率调度与训练诊断 →](./03_4_学习率调度与训练诊断_Warmup_余弦退火与看Loss曲线排错指南.md)

# 03.3 Dropout 与权重衰减：深度网络如何防止过拟合

深度神经网络具有极高的参数自由度。当模型容量远大于有效训练样本的信息量时，优化器容易将训练集中的局部噪点、采集伪影甚至错误标注一并拟合下来，导致训练集准确率接近 $100\%$，而测试集泛化性能明显下降。

本文系统梳理深度网络中最常用的正则化机制：
1. 分析神经元共适应（Co-adaptation）的成因以及 Dropout 的去共适应与隐式集成原理；
2. 利用文本结构图对比训练期与推理期的数据流差异，说明 Inverted Dropout 的设计动机；
3. 基于伯努利分布推导 Inverted Dropout 的期望无偏性与乘性噪声方差，并完整手算前向与反向传播中的掩码复用；
4. 整理权重衰减、早停法、数据增强与标签平滑的数学形式与工程参数；
5. 提供纯 NumPy 实现及 Dropout 与 BatchNorm 共存时的方差偏移注意事项。

---

## 一、问题引入：神经元共适应与过拟合

深度网络过拟合的一个重要微观成因是**神经元共适应（Co-adaptation）**。在普通全连接层训练中，同一层的多个神经元总是同时参与前向预测和反向更新，容易形成高度耦合的局部依赖关系：某些神经元依赖另一些神经元输出特定数值后进行“误差补偿”。在训练集上，这种精细耦合可以使经验损失降到极低；但一旦输入分布发生轻微变化或出现未见样本，脆弱的协同链条就会失效，泛化误差迅速上升。

2012 年 Hinton 等人提出的 **Dropout（随机失活 / 暂退法）** 在每次训练前向传播时，以概率 $p$ 独立将隐藏层中的每个神经元输出置为 $0$。这一机制从两个层面抑制过拟合：
1. **打破共适应**：由于任何神经元都无法保证相邻神经元在当前步处于激活状态，每个神经元被迫学习具有独立判别力的鲁棒特征；
2. **近似模型集成（Model Ensemble）**：若隐藏层有 $d$ 个神经元，每次采样一个二值掩码等价于训练一个不同的稀疏子网络，共有 $2^d$ 种拓扑结构并共享同一套权重参数。在测试推理阶段同时启用所有神经元（按比例保持期望一致），在效果上近似于对指数级数量的子网络预测结果做几何/算术集成。

---

## 二、结构可视化：Inverted Dropout 训练态与推理态对比

现代深度学习框架普遍采用 **Inverted Dropout（反向缩放随机失活）**。下面的结构图对比了在丢弃概率 $p = 0.5$ 时，训练阶段与测试阶段前向计算的差异：

```text
  【训练阶段 (Training Mode, p = 0.5)】            【测试/推理阶段 (Eval Mode)】
   每次前向独立采样掩码置零部分神经元，               全部神经元保持激活，直接按原值透传，
   并对存活神经元乘以 1/(1-p) = 2.0                   无需额外缩放操作

    输入 x1     输入 x2     输入 x3                  输入 x1     输入 x2     输入 x3
       │           │           │                       │           │           │
       ▼           ▼           ▼                       ▼           ▼           ▼
    ┌─────┐     ┌─────┐     ┌─────┐                 ┌─────┐     ┌─────┐     ┌─────┐
    │ h1  │     │ [X] │     │ h3  │   (随机置零     │ h1  │     │ h2  │     │ h3  │
    │× 2.0│     │ = 0 │     │× 2.0│    h2)          │× 1.0│     │× 1.0│     │× 1.0│
    └─────┘     └─────┘     └─────┘                 └─────┘     └─────┘     └─────┘
       │           ┆           │                       │           │           │
       │     ┌─────┴─────┐     │                       │     ┌─────┴─────┐     │
       ▼     ┆  连接断开  ┆     ▼                       ▼     ▼           ▼     ▼
    ┌─────────────────────────────┐                 ┌─────────────────────────────┐
    │      下一层线性组合 W·h      │                 │      下一层线性组合 W·h      │
    │ 存活信号乘 1/(1-p)=2.0 补齐期望│                │ 期望与训练期对齐，零额外开销  │
    └─────────────────────────────┘                 └─────────────────────────────┘
```

其核心设计动机在于：若训练期置零 $p$ 比例神经元而不做幅度补偿，下一层接收到的期望输入强度会缩小为原来的 $(1 - p)$ 倍，导致推理期全员启用时输入尺度发生跳变。Inverted Dropout 将 $\frac{1}{1-p}$ 的尺度补偿提前到训练阶段完成，使推理阶段可以直接透传激活值，不引入任何推理代码修改或计算开销。

---

## 三、数学推导与具体数值手算

### 3.1 Inverted Dropout 的期望无偏性与方差分析

设某隐藏层激活后的输出向量为 $\mathbf{h} = [h_1, h_2, \dots, h_d]^\top$，丢弃概率为 $p \in [0, 1)$（对应保留概率 $q = 1 - p$）。

为每个神经元 $i$ 独立抽取伯努利随机掩码 $m_i \sim \text{Bernoulli}(1 - p)$：

$$m_i = \begin{cases} 1, & \text{以概率 } 1 - p \\ 0, & \text{以概率 } p \end{cases}$$

由两点分布的数学期望与方差公式：

$$\mathbb{E}[m_i] = 1 - p, \qquad \mathrm{Var}(m_i) = p(1 - p)$$

#### 对比一：早期原始 Dropout
若训练时直接计算 $\tilde{h}_i = m_i \cdot h_i$，给定本步输入时 $h_i$ 为确定值，其期望为：

$$\mathbb{E}[\tilde{h}_i] = h_i \cdot \mathbb{E}[m_i] = (1 - p)\, h_i \neq h_i$$

因此测试时必须把激活输出或权重显式乘以 $(1 - p)$ 才能匹配训练期期望，容易在部署代码中遗漏。

#### 对比二：Inverted Dropout（现代标准实现）
在**训练阶段**定义为：

$$h_{\text{drop},\,i} = \frac{m_i}{1 - p} \cdot h_i$$

对其求数学期望：

$$\begin{aligned}
\mathbb{E}\big[h_{\text{drop},\,i}\big] &= \mathbb{E}\!\left[\frac{m_i}{1 - p} \cdot h_i\right] \\
                                        &= \frac{h_i}{1 - p} \cdot \mathbb{E}[m_i] \\
                                        &= \frac{h_i}{1 - p} \cdot (1 - p) \\
                                        &= h_i
\end{aligned}$$

可见，训练期输出的期望严格等于原始激活值 $h_i$；进入推理期（`model.eval()`）后直接输出 $h_{\text{test},\,i} = h_i$，两阶段期望完全一致。

进一步计算其方差以理解正则化强度：

$$\mathrm{Var}(h_{\text{drop},i}) = \frac{h_i^2}{(1-p)^2}\mathrm{Var}(m_i) = \frac{h_i^2}{(1-p)^2}\cdot p(1-p) = \frac{p}{1-p}\, h_i^2$$

这表明 Inverted Dropout 在保持均值不变的条件下，向隐藏特征注入了零均值、标准差正比于 $\sqrt{\frac{p}{1-p}}|h_i|$ 的乘性随机噪声；丢弃率 $p$ 越大，注入噪声越强，正则化约束越强。

---

### 3.2 数值手算：Inverted Dropout 的前向传播与反向掩码复用

实现 Dropout 反向传播时，必须注意两条规则：（1）反向传播必须**复用前向传播缓存的同一掩码 $\mathbf{m}$**，不能重新随机采样；（2）反向梯度同样需要除以保留概率 $(1 - p)$。

#### 初始设定
- 隐藏层激活输出向量：$\mathbf{h} = [0.8,\; 1.2,\; 0.4,\; 2.0]$
- 丢弃概率 $p = 0.5$，则保留概率 $1 - p = 0.5$，缩放因子 $\frac{1}{1 - p} = 2.0$
- 本次前向传播采样到的二值掩码：$\mathbf{m} = [1,\; 0,\; 1,\; 0]$（保留第 1、3 号神经元，关闭第 2、4 号神经元）

#### 第一步：前向传播
按公式 $\mathbf{h}_{\text{drop}} = \frac{\mathbf{h} \odot \mathbf{m}}{1 - p} = 2.0 \times (\mathbf{h} \odot \mathbf{m})$ 逐元素计算：
- 神经元 1：$0.8 \times 1 \times 2.0 = 1.6$
- 神经元 2：$1.2 \times 0 \times 2.0 = 0.0$
- 神经元 3：$0.4 \times 1 \times 2.0 = 0.8$
- 神经元 4：$2.0 \times 0 \times 2.0 = 0.0$

输出 $\mathbf{h}_{\text{drop}} = [1.6,\; 0.0,\; 0.8,\; 0.0]$，同时在计算图上下文中缓存 $\mathbf{m} = [1, 0, 1, 0]$。

#### 第二步：反向传播
设下游传回的损失梯度为：

$$\frac{\partial L}{\partial \mathbf{h}_{\text{drop}}} = [0.3,\; -0.5,\; 0.2,\; 0.7]$$

在给定掩码 $\mathbf{m}$ 下，前向操作 $h_{\text{drop},i} = \left(\frac{m_i}{1 - p}\right) h_i$ 是线性缩放，局部导数为 $\frac{\partial h_{\text{drop},i}}{\partial h_i} = \frac{m_i}{1 - p}$。由链式法则：

$$\frac{\partial L}{\partial h_i} = \frac{\partial L}{\partial h_{\text{drop},i}} \cdot \frac{m_i}{1 - p}$$

逐元素计算结果：
- 神经元 1：$0.3 \times 1 \times 2.0 = 0.6$
- 神经元 2：$(-0.5) \times 0 \times 2.0 = 0.0$
- 神经元 3：$0.2 \times 1 \times 2.0 = 0.4$
- 神经元 4：$0.7 \times 0 \times 2.0 = 0.0$

传向前一层的梯度向量为：

$$\frac{\partial L}{\partial \mathbf{h}} = [0.6,\; 0.0,\; 0.4,\; 0.0]$$

被关闭的神经元（第 2、4 号）梯度严格为 $0$，不产生参数更新；存活的神经元（第 1、3 号）因前向输出被放大了 $2$ 倍，其承担的梯度同样按 $2$ 倍回传。

---

### 3.3 深度防过拟合常用正则化方法综述

在实际工程中，Dropout 通常与以下四种正则化技术配合使用：

#### 1. 权重衰减（Weight Decay / L2 正则化）
如 03.1 节所述，在 AdamW 中通过解耦更新式 $\theta \leftarrow (1 - \eta\lambda)\theta - \eta \cdot \text{update}$ 约束参数范数，防止个别权重过大导致决策函数局部剧烈弯曲。
- **常见设置**：CNN（SGD）通常取 `1e-4` ~ `5e-4`；Transformer（AdamW）通常取 `0.01` ~ `0.1`。工程中通常不对偏置参数 `bias` 与归一化层缩放参数 `gamma` 施加权重衰减。

#### 2. 早停法（Early Stopping）
随着迭代次数增加，训练集损失一般持续下降，而验证集损失在达到某一极小值点后会重新上升。在训练过程中持续监控验证集指标，每次刷新最佳成绩时保存权重检查点；当验证集指标连续 `patience` 轮（如 10 轮）不再改善时停止训练并恢复最佳检查点，无需修改网络结构即可抑制过拟合。

#### 3. 数据增强（Data Augmentation）
通过保持语义标签不变的变换扩充有效训练分布，等价于向模型注入先验不变性：
- **计算机视觉**：随机水平翻转、随机裁剪缩放（RandomResizedCrop）、色彩抖动（ColorJitter）、随机擦除（Cutout），以及在样本与标签空间同步线性插值的 **Mixup**（$\tilde{x} = \lambda x_1 + (1-\lambda) x_2,\; \tilde{y} = \lambda y_1 + (1-\lambda) y_2$）与 **CutMix**。

#### 4. 标签平滑（Label Smoothing）
在 $K$ 分类任务中，标准 One-hot 硬标签 $\mathbf{y}_{\text{one-hot}}$ 要求正确类别预测概率逼近 $1$、其余类别逼近 $0$。在 Softmax + 交叉熵下，这会驱使网络把正确类的 logit 推向 $+\infty$，导致权重幅度膨胀、概率估计过度自信且对标注噪声敏感。

标签平滑（Szegedy 等，2016）从正确类分配出比例为 $\varepsilon$（通常取 $\varepsilon = 0.1$）的概率质量，均匀分摊到全部 $K$ 个类别上：

$$\mathbf{y}_{\text{smooth}} = (1 - \varepsilon)\,\mathbf{y}_{\text{one-hot}} + \frac{\varepsilon}{K}\,\mathbf{1}$$

**手算示例（$K = 4,\; \varepsilon = 0.1$）**：
- 原硬标签：$[0,\; 1,\; 0,\; 0]$
- 正确类目标值：$(1 - 0.1)\times 1 + \frac{0.1}{4} = 0.900 + 0.025 = 0.925$
- 其余每个错误类目标值：$0 + \frac{0.1}{4} = 0.025$
- 平滑后目标分布：$[0.025,\; 0.925,\; 0.025,\; 0.025]$（各分量之和仍严格等于 $1$）。

该处理限制了最大与最小 logit 之间的差值增长，降低了模型过度自信倾向，并改善预测概率校准度。

---

## 四、NumPy 实现与工程注意点

下面的纯 NumPy 实现包含支持掩码缓存的 `InvertedDropout` 类与 `label_smoothing` 函数，并复现 3.2 节手算数值及 10 万次蒙特卡洛期望验证。完整实验见 [lab03_optimizers_bn_dropout.py](../../code_labs/lab03_optimizers_bn_dropout.py)。

```python
import numpy as np

class InvertedDropout:
    """对照 3.1 与 3.2 节公式实现的 Inverted Dropout 层"""
    def __init__(self, p=0.5):
        assert 0.0 <= p < 1.0, "丢弃率 p 必须在 [0, 1) 区间内"
        self.p = p
        self.mask = None  # 缓存前向掩码，供反向传播原样复用

    def forward(self, h, training=True, custom_mask=None):
        if (not training) or self.p == 0.0:
            # 推理阶段直接透传，无额外缩放开销
            return h
        keep_prob = 1.0 - self.p
        if custom_mask is not None:
            self.mask = custom_mask.astype(float)
        else:
            # 伯努利采样：以 1-p 概率取 1，以 p 概率取 0
            self.mask = (np.random.rand(*h.shape) >= self.p).astype(float)
        # 训练阶段除以 (1 - p) 保持期望无偏
        return (h * self.mask) / keep_prob

    def backward(self, dL_dh_drop):
        # 反向传播必须复用前向缓存的同一个 self.mask，并同样除以 (1 - p)
        keep_prob = 1.0 - self.p
        return (dL_dh_drop * self.mask) / keep_prob

def label_smoothing(y_onehot, eps=0.1):
    """对应公式：y_smooth = (1 - eps) * y_onehot + eps / K"""
    K = y_onehot.shape[-1]
    return (1.0 - eps) * y_onehot + eps / K

# 1. 复现 3.2 节前向与反向手算
h = np.array([0.8, 1.2, 0.4, 2.0])
mask_demo = np.array([1, 0, 1, 0])
dL_dh_drop = np.array([0.3, -0.5, 0.2, 0.7])

drop = InvertedDropout(p=0.5)
h_drop = drop.forward(h, training=True, custom_mask=mask_demo)
dL_dh = drop.backward(dL_dh_drop)
print("手算前向 h_drop =", h_drop)    # [1.6, 0.0, 0.8, 0.0]
print("手算反向 dL_dh  =", dL_dh)     # [0.6, 0.0, 0.4, 0.0]

# 2. 蒙特卡洛实验验证：10 万次随机采样的期望收敛至原始向量 h
np.random.seed(0)
trials = np.array([drop.forward(h, training=True) for _ in range(100_000)])
print("原始向量 h          =", h)
print("10万次 Dropout 均值 =", np.round(trials.mean(axis=0), 4))

# 3. 标签平滑示例
y_hard = np.array([[0.0, 1.0, 0.0, 0.0]])
print("Label Smoothing 结果 =", label_smoothing(y_hard, eps=0.1))
```

**常见误区与工程注意点**：
1. **评估时忘记切换 `model.eval()`**：若在验证或推理阶段保持训练模式，Dropout 仍会随机置零部分神经元（导致同一样本两次推理结果不一致），同时 BatchNorm 也会继续使用小批统计量，引发明显掉点。
2. **Dropout 的适用位置**：绝对不能加在最后输出层之后；在卷积层内部也很少使用普通逐像素 Dropout（因为特征图邻域像素高度空间相关，随机置零单个像素可被周围像素轻易插值恢复，通常改用 BatchNorm、Spatial Dropout 或 DropPath）。Dropout 主要部署在全连接层（MLP）以及 Transformer 的注意力/FFN 投影层中；在大规模预训练语言模型中，由于数据量充足、单轮训练极少重复样本，Dropout 常设得很小（`0.0` ~ `0.1`）。
3. **避免将 Dropout 紧邻放在 BatchNorm 之前**：Li 等人（CVPR 2019, *Understanding the Disharmony between Dropout and Batch Normalization by Variance Shift*）指出，Dropout 在训练期会将输入方差放大为原来的 $\frac{1}{1-p}$ 倍（含零均值注入噪声），而在测试期关闭后方差恢复原尺度；若其后紧接 BatchNorm，BN 在训练期累积的 `running_var` 会受到放大偏差，造成推理期统计失配。若需同时使用两者，通常将 Dropout 置于所有 BN 层之后的全连接分类头前。

---

## 五、课后练习与延伸阅读

### 练习 1：Inverted Dropout 数值计算（计算题）
某隐藏层设定丢弃概率 $p = 0.2$，神经元 $i$ 原始激活值为 $h_i = 4.0$。若在训练阶段本轮神经元 $i$ 被保留（$m_i = 1$），求经过 Inverted Dropout 后的输出值及该神经元输出的数学期望。

<details>
<summary>查看解答</summary>

保留概率为 $1 - p = 0.8$，缩放系数为 $\frac{1}{0.8} = 1.25$。
- 当 $m_i = 1$ 时输出值：$h_{\text{drop},i} = \frac{4.0}{0.8} = 5.0$；
- 数学期望验证：以 $0.8$ 的概率输出 $5.0$，以 $0.2$ 的概率输出 $0.0$，期望为 $0.8 \times 5.0 + 0.2 \times 0.0 = 4.0 = h_i$。

</details>

### 练习 2：训练损失高于验证损失现象分析（概念题）
在带有 `Dropout(0.5)` 的模型训练过程中，第 10 轮结束时观察到训练集准确率为 $85\%$、验证集准确率反而达到 $89\%$。请解释产生这一现象的两条原因。

<details>
<summary>查看解答</summary>

这一现象在开启强正则化时属于正常情况，主要由两方面因素导致：
1. **模型工作状态差异**：训练期间每个前向批次均有 $50\%$ 神经元被随机置零，模型在有损子网络下完成预测；而在验证阶段（`model.eval()`），所有神经元全部启用，相当于对子网络进行了集成，预测准确率通常高于单次训练采样。
2. **统计时间窗口差异**：训练准确率一般是一个 epoch 内各个 batch 边更新边累积的平均值（前半轮权重尚未收敛到当前水平），而验证准确率是在该 epoch 全部参数更新完成后测得的最终成绩。

</details>

### 练习 3：权重衰减排除 `bias` 与 `Norm.weight` 的原因（概念题）
在 PyTorch 中使用 AdamW 训练大模型时，工程上常将网络中的 `bias` 参数和归一化层的缩放参数 `gamma` 分组并设置 `weight_decay = 0.0`。请从数学含义解释原因。

<details>
<summary>查看解答</summary>

- **偏置参数 $b$**：偏置仅决定仿射变换超平面的整体平移位置，不影响输入特征维度的斜率、曲率与决策边界复杂度；对偏置施加趋零惩罚对抑制过拟合作用甚微，反而可能引入欠拟合偏差。
- **归一化层缩放参数 $\gamma$**：$\gamma$ 的合理初始化和工作尺度集中在 $1.0$ 附近，而非 $0$ 附近。若对 $\gamma$ 施加权重衰减，会强迫其向 $0$ 收缩，直接压缩整层特征幅值并破坏归一化层维持信号方差的作用。

</details>

### 延伸阅读
- 《动手学深度学习》权重衰减与暂退法（Dropout）：[https://zh.d2l.ai/](https://zh.d2l.ai/)
- Stanford CS231n 神经网络训练 Part 2（正则化、Dropout 与数据增强）：[https://cs231n.github.io/](https://cs231n.github.io/)
- 3Blue1Brown 深度学习系列：[https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)

---

> **导航**：[← 上一节：03.2 梯度消失与归一化](./03_2_梯度消失与归一化_Xavier_Kaiming初始化与BN_LN对比.md) | [返回专栏总目录](../../README.md) | [下一节：03.4 学习率调度与训练诊断 →](./03_4_学习率调度与训练诊断_Warmup_余弦退火与看Loss曲线排错指南.md) | [在线练习中心](../../docs_html/exercises.html)
