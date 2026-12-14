> **导航**：[← 上一章：02.4 自动微分引擎原理](../02_神经网络与反向传播/02_4_自动微分引擎原理_像PyTorch一样手写微型Autograd.md) | [返回专栏总目录](../../README.md) | **当前：第 03 章 · 第 01 节** | [配套源码：`lab03_optimizers_bn_dropout.py`](../../code_labs/lab03_optimizers_bn_dropout.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：03.2 梯度消失与归一化 →](./03_2_梯度消失与归一化_Xavier_Kaiming初始化与BN_LN对比.md)

# 03.1 优化器进化史：从 SGD、Momentum、RMSProp 到 Adam 偏差修正

通过反向传播算法，我们可以计算出损失函数对网络中每一个参数的梯度 $\mathbf{g}_t = \nabla_\theta L(\theta_t)$。梯度指明了函数值在当前局部上升最快的方向，但工程中还需要回答两个更具体的问题：**如何抑制高曲率方向上的来回震荡**，以及**如何为不同灵敏度的参数维度分配合适的更新步长**。这正是**优化器（Optimizer）**的核心职责。

本文按照技术演进主线展开：
1. 分析病态曲率地形对朴素梯度下降的制约，并区分 Batch GD、纯 SGD 与 Mini-Batch SGD；
2. 推导 Momentum 的指数加权移动平均（EWMA）展开式，量化其在震荡方向与平缓方向上的滤波和放大效应；
3. 对比 AdaGrad 的单调衰减瓶颈与 RMSProp 的滑动平均改进；
4. 完整拆解 Adam 的五步更新流程，证明冷启动偏差修正项 $(1 - \beta^t)$ 的无偏性，并用具体数值手算对比修正前后的步长差异；
5. 说明 AdamW 解耦权重衰减的动机，并给出纯 NumPy 实现与工程调参要点。

---

## 一、问题引入：病态曲率地形与批量策略

### 1.1 为什么朴素 SGD 在狭长地形中收敛缓慢

若损失函数是各向同性的正圆等高线，负梯度 $-\mathbf{g}_t$ 直接指向极小值点。然而在深度神经网络的高维参数空间中，不同参数对损失函数的敏感度差异极大，损失曲面沿不同特征向量方向的二阶曲率（Hessian 矩阵特征值）往往相差数个数量级，形成典型的**病态曲率地形（Ill-conditioned Ravine）**——沿某一方向截面极陡，而沿另一方向极为平缓。

在固定标量学习率 $\eta$ 下，朴素梯度下降 $\theta_t = \theta_{t-1} - \eta \mathbf{g}_t$ 会遇到两难困境：
- 若为了保证平缓方向能够推进而增大 $\eta$，在陡峭方向上单步更新会跨越谷底到达另一侧高坡，引发剧烈震荡甚至发散（在二次型中要求 $\eta < \frac{2}{\lambda_{\max}}$）；
- 若为了抑制陡峭方向震荡而把 $\eta$ 压到 $\frac{2}{\lambda_{\max}}$ 以下，在曲率很小的平缓方向上每次更新幅值极小，整体收敛极慢。

解决这一矛盾有两条互补的技术路线：
1. **对历史梯度做时间平滑（Momentum）**：利用指数加权移动平均抵消正负交替的震荡分量，同时在方向一致的平缓维度上累积推进速度；
2. **对各参数维度做步长自适应缩放（AdaGrad / RMSProp）**：根据历史梯度平方的大小自动缩小陡峭维度的有效学习率、放大平缓维度的有效学习率；
3. **两者结合并修正冷启动偏差（Adam / AdamW）**：同时维护梯度的一阶矩和二阶矩估计，并在早期迭代中消除零初始化带来的缩水偏置。

### 1.2 前置概念：Batch GD、纯 SGD 与 Mini-Batch SGD

在讨论具体更新规则前，先区分计算梯度 $\mathbf{g}_t$ 的三种样本采样方式：

1. **Batch GD（全量梯度下降）**：每步遍历全部 $N$ 个训练样本计算精确均值梯度。方向无采样噪声，但单步计算和显存开销随数据集线性增长，难以扩展到百万级数据，且在确定性路径下容易停滞在局部平缓鞍点。
2. **纯 SGD（单样本随机梯度下降，Batch Size = 1）**：每次仅随机抽取 1 个样本计算梯度并更新。单步开销极低，但梯度估计方差极大，损失值剧烈抖动，且无法利用 GPU 张量并行计算能力。
3. **Mini-Batch SGD（小批量随机梯度下降）**：每次随机抽取一小批样本（如 $B = 32, 64, 256$）计算平均梯度。既能充分利用硬件矩阵并行加速，又保留了适度的随机梯度噪声（方差为单样本的 $1/B$），有助于参数逃离鞍点并偏向更平坦的极小值区域。工程中日常所说的“使用 SGD 训练”，通常均指 Mini-Batch SGD。

---

## 二、几何可视化：四大优化器在病态曲率面上的轨迹对比

考虑一个具有代表性的二维病态二次型损失函数：

$$L(w_1, w_2) = 0.08\, w_1^2 + 2.2\, w_2^2$$

其 Hessian 矩阵为对角阵 $H = \mathrm{diag}(0.16,\; 4.4)$，纵轴 $w_2$ 方向的曲率是横轴 $w_1$ 方向的 $4.4 / 0.16 = 27.5$ 倍（条件数 $\kappa = 27.5$）。四种优化器统一从初始点 $(-4.4,\; 1.35)$ 出发，目标为全局极小值点 $(0, 0)$：

![四大优化器峡谷竞速](../../assets/gifs/03_optimizers_race.gif)

结合几何轨迹与初始点的梯度分量进行分析：
- 在起点 $(-4.4, 1.35)$ 处，真实梯度为
  $$\nabla L = \begin{bmatrix} 0.16 \times (-4.4) \\ 4.4 \times 1.35 \end{bmatrix} = \begin{bmatrix} -0.704 \\ +5.940 \end{bmatrix}$$
  纵轴梯度幅值是横轴的 $8.44$ 倍。
- **红色（SGD）**：取固定步长 $\eta = 0.40$ 时，$w_2$ 方向的迭代因子为 $1 - 0.40 \times 4.4 = -0.76$，每步都在 $w_2 = 0$ 两侧正负翻转并缓慢衰减；而 $w_1$ 方向的迭代因子为 $1 - 0.40 \times 0.16 = 0.936$，每次仅推进 $6.4\%$，运行 38 步后仍远离原点。
- **橙色（Momentum）**：在 $w_2$ 方向，正负交替的梯度在指数平均后相互抵消，纵轴振幅快速收敛；在 $w_1$ 方向，同号负梯度持续累积加速，使轨迹沿中线快速逼近最优解（早期因惯性存在轻微过冲后再回拉）。
- **紫色（RMSProp）**：通过除以各分量近期梯度平方的均方根，将纵轴较大的梯度缩放变小、横轴较小的梯度相对放大，使各维度有效步长趋于均衡，轨迹几乎沿短路径单调逼近原点。
- **绿色（Adam）**：结合一阶动量加速与二阶矩自适应缩放，并配合前几步的偏差修正，兼具低震荡与高推进速度。

---

## 三、数学推导与具体数值手算

### 3.1 Momentum：指数加权移动平均（EWMA）展开与滤波性质

动量法引入一个与参数同维度的状态向量，常见有两种等价形式：
- **物理惯性写法（PyTorch `SGD(momentum=β)` 采用）**：
  $$v_t = \beta v_{t-1} + g_t, \qquad \theta_t = \theta_{t-1} - \eta v_t$$
- **指数加权移动平均写法（Adam 一阶矩采用）**：
  $$m_t = \beta m_{t-1} + (1 - \beta) g_t, \qquad \theta_t = \theta_{t-1} - \eta m_t$$

以 $m_0 = 0$ 为初始值，将 EWMA 写法按时间步递归展开：
- $t = 1$：$m_1 = (1 - \beta) g_1$
- $t = 2$：$m_2 = \beta m_1 + (1 - \beta) g_2 = (1 - \beta)(g_2 + \beta g_1)$
- $t = 3$：$m_3 = \beta m_2 + (1 - \beta) g_3 = (1 - \beta)(g_3 + \beta g_2 + \beta^2 g_1)$
- 一般第 $t$ 步：
  $$m_t = (1 - \beta) \sum_{k=0}^{t-1} \beta^k g_{t-k}$$

该展开式揭示了动量的两条定量性质：
1. **有效时间窗口长度**：历史第 $k$ 步梯度的权重按 $\beta^k$ 指数衰减。利用极限 $\lim_{n\to\infty}(1 - \frac{1}{n})^n = \frac{1}{e} \approx 0.368$，令 $n = \frac{1}{1-\beta}$，经过约 $\frac{1}{1-\beta}$ 步后权重衰减至初始权重的 $1/e$。当 $\beta = 0.9$ 时，$m_t$ 近似于最近 $\frac{1}{1-0.9} = 10$ 步梯度的平滑加权平均。
2. **各向异性滤波效应**：
   - 在正负震荡的陡峭方向（如 $g$ 在 $+5, -4, +3, -2$ 间交替），加权求和中正负项相互抵消，显著降低有效步幅；
   - 在梯度符号稳定的平缓方向（如 $g_t \equiv g$ 恒定），EWMA 稳态值趋近 $g$；而在物理惯性写法 $v_t = \beta v_{t-1} + g_t$ 中，稳态速度达到 $\sum_{k=0}^{\infty} \beta^k g = \frac{1}{1-\beta}g$，当 $\beta = 0.9$ 时有效推进速度放大为单步梯度的 $10$ 倍。

---

### 3.2 AdaGrad 与 RMSProp：从平方累积到滑动均方根

#### AdaGrad（2011）
AdaGrad 为每个参数维度维护一个从训练开始至今的历史梯度平方累积和 $G_t$（初始 $G_0 = \mathbf{0}$）：

$$G_t = G_{t-1} + g_t \odot g_t = \sum_{\tau=1}^{t} g_\tau^2, \qquad \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{G_t} + \varepsilon} \odot g_t$$

其中 $\odot$ 表示逐元素运算，$\varepsilon = 10^{-8}$ 用于防止分母为 $0$。

**核心缺陷**：由于 $g_\tau^2 \ge 0$ 恒成立，$G_t$ 随迭代步数单调递增、永不衰减。在深度网络非凸优化后期，早期累积的较大梯度平方和始终留在分母中，导致有效学习率 $\frac{\eta}{\sqrt{G_t}}$ 过早衰减至接近 $0$，参数更新停滞。

#### RMSProp（2012）
RMSProp 将无限累加替换为指数加权移动平均 $s_t$（常取 $\rho = 0.9$ 或 $0.99$）：

$$s_t = \rho\, s_{t-1} + (1 - \rho)\, g_t^2, \qquad \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{s_t} + \varepsilon} \odot g_t$$

此时 $\sqrt{s_t}$ 度量的是**近期**梯度平方的均方根（Root Mean Square）：
- 当参数处于陡峭区间时，$s_t$ 增大，分母变大，自动缩小单步幅度以防止震荡；
- 当参数穿过陡壁进入平缓区域后，远期大梯度以 $\rho^k$ 衰减被遗忘，$s_t$ 随之回落，有效学习率自动恢复，避免了 AdaGrad 过早停止更新的问题。

---

### 3.3 Adam 公式拆解与偏差修正的期望证明

2014 年 Kingma 与 Ba 提出的 **Adam（Adaptive Moment Estimation）** 同时维护梯度的一阶矩（均值 / 动量）$m_t$ 与二阶矩（未中心化方差）$v_t$。初始化 $m_0 = \mathbf{0},\; v_0 = \mathbf{0}$，默认超参数为 $\beta_1 = 0.9,\; \beta_2 = 0.999,\; \varepsilon = 10^{-8}$。在第 $t = 1, 2, 3, \dots$ 步计算梯度 $g_t$ 后依次执行：

1. **更新一阶矩估计**：
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
2. **更新二阶矩估计**：
   $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
3. **一阶矩偏差修正**：
   $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}$$
4. **二阶矩偏差修正**：
   $$\hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
5. **参数更新**：
   $$\theta_t = \theta_{t-1} - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$$

#### 偏差修正项 $(1 - \beta^t)$ 的数学推导

由于算法初始化设定 $m_0 = 0$、$v_0 = 0$，在训练最初几步中，$m_t$ 与 $v_t$ 的取值会被初始的 $0$ 严重向零点拉偏。下面利用期望的线性性与等比数列求和验证这一偏差量。

将第 $t$ 步的一阶矩展开为历史梯度之和：

$$m_t = (1 - \beta_1) \sum_{i=1}^{t} \beta_1^{t-i} g_i$$

假设在平稳局部区间内每步梯度的真实期望为 $\mathbb{E}[g_i] = \mu$，对等式两边取期望：

$$\begin{aligned}
\mathbb{E}[m_t] &= (1 - \beta_1) \sum_{i=1}^{t} \beta_1^{t-i} \mathbb{E}[g_i] \\
                &= (1 - \beta_1)\mu \sum_{k=0}^{t-1} \beta_1^k \\
                &= (1 - \beta_1)\mu \cdot \frac{1 - \beta_1^t}{1 - \beta_1} \\
                &= (1 - \beta_1^t)\, \mu
\end{aligned}$$

可见，冷启动导致 $\mathbb{E}[m_t]$ 仅等于真实期望 $\mu$ 的 $(1 - \beta_1^t)$ 倍；同理，对于二阶矩有 $\mathbb{E}[v_t] = (1 - \beta_2^t)\mathbb{E}[g^2]$（实际梯度分布略有漂移时该近似依然给出主体缩水因子）。

将 $m_t$ 与 $v_t$ 分别除以 $(1 - \beta_1^t)$ 和 $(1 - \beta_2^t)$：

$$\mathbb{E}[\hat{m}_t] = \frac{\mathbb{E}[m_t]}{1 - \beta_1^t} = \mu, \qquad \mathbb{E}[\hat{v}_t] = \frac{\mathbb{E}[v_t]}{1 - \beta_2^t} = \mathbb{E}[g^2]$$

即可得到期望无偏的矩估计。随着训练步数 $t$ 增大（如 $t > 2000$），$\beta_1^t \to 0,\; \beta_2^t \to 0$，修正因子 $(1 - \beta^t) \to 1$，偏差修正项自动失效。

#### 数值手算对比：有无偏差修正的步长差异

设 $\beta_1 = 0.9,\; \beta_2 = 0.999,\; \eta = 0.1,\; \varepsilon = 10^{-8}$，初始 $m_0 = 0,\; v_0 = 0$。假设前两步收到恒定梯度 $g_1 = 2.0,\; g_2 = 2.0$（对应 $g^2 = 4.0$）。当梯度恒定时，理想单步更新幅值应等于设定的学习率 $\eta = 0.1000$。

**第 $t = 1$ 步（$g_1 = 2.0,\; g_1^2 = 4.0$）**：
1. 未修正矩估计：
   - $m_1 = 0.9 \times 0 + 0.1 \times 2.0 = 0.2000$（仅为真实值 $2.0$ 的 $1/10$）
   - $v_1 = 0.999 \times 0 + 0.001 \times 4.0 = 0.0040$（仅为真实值 $4.0$ 的 $1/1000$）
2. 不做偏差修正的更新步长：
   $$\Delta \theta_{\text{无修正}} = 0.1 \times \frac{0.2000}{\sqrt{0.0040}} = 0.1 \times \frac{0.2000}{0.06325} = 0.3162$$
   由于分子缩水 $10$ 倍而分母开方后缩水 $\sqrt{1000} \approx 31.62$ 倍，实际步长凭空放大了 $3.162$ 倍。
3. 执行偏差修正后的更新步长：
   $$\hat{m}_1 = \frac{0.2000}{1 - 0.9^1} = 2.0000, \qquad \hat{v}_1 = \frac{0.0040}{1 - 0.999^1} = 4.0000$$
   $$\Delta \theta_{\text{已修正}} = 0.1 \times \frac{2.0000}{\sqrt{4.0000}} = 0.1000$$

**第 $t = 2$ 步（$g_2 = 2.0,\; g_2^2 = 4.0$）**：
- $m_2 = 0.9 \times 0.2 + 0.1 \times 2.0 = 0.3800$，$v_2 = 0.999 \times 0.004 + 0.001 \times 4.0 = 0.007996$。
- **无修正步长**：$0.1 \times \frac{0.3800}{\sqrt{0.007996}} = 0.4250$（放大至设定学习率的 $4.25$ 倍）。
- **偏差修正步长**：$\hat{m}_2 = \frac{0.3800}{1 - 0.81} = 2.0000$，$\hat{v}_2 = \frac{0.007996}{1 - 0.998001} = 4.0000$，因此 $\Delta \theta = 0.1000$，与设定学习率精确一致。

---

### 3.4 AdamW：为什么要把权重衰减从自适应分母中解耦

在标准 SGD 中，对损失函数添加 L2 正则项 $L_{\text{reg}}(\theta) = L(\theta) + \frac{\lambda}{2}\|\theta\|_2^2$ 与直接对权重做比例衰减（Weight Decay）在代数上完全等价：

$$\theta_t = \theta_{t-1} - \eta(g_t + \lambda \theta_{t-1}) = (1 - \eta\lambda)\theta_{t-1} - \eta g_t$$

然而在 Adam 中，若直接把正则梯度 $\lambda \theta_{t-1}$ 混入 $g'_t = g_t + \lambda \theta_{t-1}$，该惩罚项会进入 $m_t$ 和 $v_t$ 的计算并被除以 $\sqrt{\hat{v}_t}$：
- 历史梯度较大的参数（对应 $\sqrt{\hat{v}_t}$ 较大），其分担到的权重衰减比例 $\frac{\eta \lambda}{\sqrt{\hat{v}_t}}$ 反而被大幅削弱；
- 权重衰减力度受梯度尺度干扰，导致正则化效果失真。

2017 年 Loshchilov 与 Hutter 提出 **AdamW（Decoupled Weight Decay）**，将权重衰减项从自适应梯度缩放中分离出来，仅使用纯损失梯度 $g_t$ 计算矩估计，更新式改为：

$$\theta_t = \theta_{t-1} - \eta \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon} + \lambda \theta_{t-1}\right)$$

这一解耦使得所有参数按统一比例 $\eta \lambda$ 接受权重约束，成为目前训练 Transformer 与大语言模型（如 GPT、LLaMA 等）的标准优化器配置。

---

## 四、NumPy 实现与工程注意点

下面给出纯 NumPy 实现的 `AdamW` 类，并在第 2 节同一病态曲率二次型 $L(w_1, w_2) = 0.08w_1^2 + 2.2w_2^2$ 上对比 SGD 与 AdamW 的 38 步收敛结果。完整对比实验（含 SGD、Momentum、RMSProp 与 Adam 40 步对照）见 [lab03_optimizers_bn_dropout.py](../../code_labs/lab03_optimizers_bn_dropout.py)。

```python
import numpy as np

class AdamW:
    """对照 3.3 与 3.4 节公式实现的纯 NumPy AdamW 优化器"""
    def __init__(self, shape, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = np.zeros(shape, dtype=float)   # 一阶矩（动量）
        self.v = np.zeros(shape, dtype=float)   # 二阶矩（平方滑动平均）
        self.t = 0                              # 时间步计数器

    def step(self, params, grads):
        self.t += 1
        # 1. 更新一阶矩 m_t 与二阶矩 v_t（仅使用纯损失梯度 grads）
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grads
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (grads ** 2)

        # 2. 偏差修正：除以 (1 - beta^t) 消除零初始化冷启动偏置
        m_hat = self.m / (1.0 - self.beta1 ** self.t)
        v_hat = self.v / (1.0 - self.beta2 ** self.t)

        # 3. 解耦权重衰减：直接按比例收缩参数，不除以 sqrt(v_hat)
        if self.weight_decay > 0.0:
            params = params * (1.0 - self.lr * self.weight_decay)

        # 4. 自适应步长更新
        params = params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return params

# 在同一峡谷地形 L(w1, w2) = 0.08*w1^2 + 2.2*w2^2 上对比 SGD 与 AdamW
def canyon_loss(w):
    return 0.08 * w[0] ** 2 + 2.2 * w[1] ** 2

def canyon_grad(w):
    return np.array([0.16 * w[0], 4.4 * w[1]])

start = np.array([-4.4, 1.35])
w_sgd = start.copy()
w_adam = start.copy()
opt_adam = AdamW(shape=(2,), lr=0.34, beta1=0.85, beta2=0.95)

for step in range(1, 39):
    w_sgd = w_sgd - 0.40 * canyon_grad(w_sgd)
    w_adam = opt_adam.step(w_adam, canyon_grad(w_adam))

print(f"38 步后 SGD  位置: {np.round(w_sgd, 4)} | Loss = {canyon_loss(w_sgd):.6f}")
print(f"38 步后 Adam 位置: {np.round(w_adam, 4)} | Loss = {canyon_loss(w_adam):.6f}")
```

**常见误区与工程注意点**：
1. **学习率量级不可直接混用**：在 Adam / AdamW 中，由于分子分母同量纲约去（$\frac{\hat{m}_t}{\sqrt{\hat{v}_t}} \sim \pm 1$），$\eta$ 直接决定了单步参数更新的绝对幅度。SGD 常设 `lr=0.1` 或 `0.01`，而 Adam / AdamW 的常用初始峰值学习率为 `1e-3`（视觉或 MLP）或 `3e-4`、`1e-4`（Transformer 与大语言模型）。若给 Adam 设置 `lr=0.1` 往往会因步幅过大而发散。
2. **SGD + Momentum 并未过时**：在经典计算机视觉 CNN（如 ResNet 在 ImageNet 上的训练）中，配合余弦学习率衰减，SGD + Momentum 的测试集泛化准确率常略高于 Adam（约 0.5%~1%）；而在 Transformer、NLP、多模态与梯度尺度差异极大的架构中，AdamW 则是更稳定、收敛更快的首选。
3. **AdamW 仍需配合学习率调度器**：偏差修正仅消除了期望的冷启动缩放偏置，并不能降低早期极少样本下二阶矩估计的高方差，也不能在后期自动把全局学习率降为零。实际训练中仍需配合线性 Warmup 与余弦退火（见 03.4 节）。

---

## 五、课后练习与延伸阅读

### 练习 1：优化器显存账单计算（计算题）
一个拥有 $10$ 亿（$10^9$）参数的模型，全部采用 32 位浮点数（FP32，每个标量占 4 字节）存储。相比无状态的纯 SGD，改用 **AdamW** 优化器仅**优化器状态**本身会额外多占用多少 GB 显存？

<details>
<summary>查看解答</summary>

AdamW 需要为每一个参数额外维护两个同维度的历史状态张量：一阶矩 $m$ 和二阶矩 $v$。
- 模型参数本身占：$10^9 \times 4\text{ B} = 4 \times 10^9\text{ B} \approx 4\text{ GB}$（按十进制 GB 计；若按 GiB 计约为 $3.73\text{ GiB}$）；
- 状态 $m$ 占 $4\text{ GB}$，状态 $v$ 占 $4\text{ GB}$；
- 因此仅优化器状态就额外多占用 **$8\text{ GB}$ 显存**，是参数本身存储空间的 $2$ 倍。在大模型分布式训练中，显存瓶颈往往出现在优化器状态上，这也是混合精度训练、8-bit 优化器以及 ZeRO 状态分片技术的重要动机。

</details>

### 练习 2：梯度尺度不变性验证（推导题）
若将损失函数整体乘以常数 $100$（变为 $100 L(\theta)$），导致每步梯度 $g_t$ 放大 $100$ 倍。忽略极小常数 $\varepsilon = 10^{-8}$，请分析 **SGD** 和 **Adam** 的单步更新量 $\Delta \theta$ 会分别发生什么变化？

<details>
<summary>查看解答</summary>

- **SGD**：$\Delta \theta = -\eta (100 g_t)$，单步更新幅值直接放大 $100$ 倍，在原学习率下极易越过稳定边界导致发散；
- **Adam**：分子 $\hat{m}_t$ 随梯度线性放大 $100$ 倍；分母中 $\hat{v}_t$ 随梯度平方放大 $100^2 = 10{,}000$ 倍，开方后 $\sqrt{\hat{v}_t}$ 正好放大 $100$ 倍。分子与分母中的系数 $100$ 相互约去，因此 **Adam 的单步更新幅值基本保持不变**。这一性质称为对梯度全局缩放的尺度不变性。

</details>

### 练习 3：Adam 的特殊参数退化（概念题）
观察 Adam 的更新公式，若将超参数 $\beta_1$ 设为 $0$，Adam 会退化为哪一个经典优化器？

<details>
<summary>查看解答</summary>

当 $\beta_1 = 0$ 时，一阶矩满足 $m_t = 0\cdot m_{t-1} + 1\cdot g_t = g_t$，且修正项 $\hat{m}_t = g_t / (1 - 0^t) = g_t$（动量机制关闭）。此时更新公式变为 $\theta_t = \theta_{t-1} - \eta \frac{g_t}{\sqrt{\hat{v}_t} + \varepsilon}$，精确退化为**带二阶矩偏差修正的 RMSProp**。

</details>

### 延伸阅读
- Distill 互动式动量解析：[Why Momentum Really Works](https://distill.pub/2017/momentum/)
- 《动手学深度学习》优化算法章节（SGD / Momentum / AdaGrad / RMSProp / Adam）：[https://zh.d2l.ai/](https://zh.d2l.ai/)
- Stanford CS231n 神经网络训练 Part 3（参数更新与优化器剖析）：[https://cs231n.github.io/](https://cs231n.github.io/)
- 3Blue1Brown 梯度下降与学习过程可视化：[https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)

---

> **导航**：[← 上一章：02.4 自动微分引擎原理](../02_神经网络与反向传播/02_4_自动微分引擎原理_像PyTorch一样手写微型Autograd.md) | [返回专栏总目录](../../README.md) | [下一节：03.2 梯度消失与归一化 →](./03_2_梯度消失与归一化_Xavier_Kaiming初始化与BN_LN对比.md) | [在线练习中心](../../docs_html/exercises.html)
