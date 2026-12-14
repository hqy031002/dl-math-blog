> **导航**：[← 上一章：09.4 对比学习与 CLIP 多模态](../09_无监督学习与表征学习/09_4_对比学习与CLIP多模态_让图像和文字在同一个向量空间相遇.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab10_gan_flow_matching.py`](../../code_labs/lab10_gan_flow_matching.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：10.2 GAN 训练病灶与 WGAN →](./10_2_GAN训练病灶与WGAN_梯度消失_模式坍塌与推土机距离直觉.md)

# 10.1 生成对抗网络 GAN：极小极大博弈与 JS 散度等价证明

在 [09.3 变分自编码器 VAE](../09_无监督学习与表征学习/09_3_变分自编码器VAE与重参数化技巧_把潜空间变成连续画布.md) 中，逐像素均方误差（MSE）在面对多模态条件分布时会将多个合理局部细节平均为模糊轮廓，而显式编写能够全面刻画自然图像真实性的数学准则又难以实现。2014 年 Goodfellow 等人提出了**生成对抗网络（Generative Adversarial Networks, GAN）**：不再人工指定固定相似度度量，而是引入一个可微分的二分类神经网络作为判别器，与生成器在零和博弈中交替优化。

本文按以下主线展开：
1. 阐明隐式生成模型 $G$ 与判别器 $D$ 的二人零和博弈框架及交替冻结训练计算图；
2. 拆解极小极大价值函数 $V(D,G)$，说明泛函极值问题因不含导数项 $D'(x)$ 如何退化为逐点标量优化，并用一阶/二阶导数零跳步证明最优判别器 $D^*_G(x) = \frac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x)+p_g(x)}$；
3. 将 $D^*_G(x)$ 代回原目标，零跳步证明虚拟目标 $C(G) = 2\,\mathrm{JSD}(p_{\mathrm{data}}\|p_g) - \ln 4$ 及全局唯一最优解；
4. 推导支撑集不重合时 $\mathrm{JSD} \equiv \ln 2$ 引发梯度消失的数学根因，并通过离散 3 状态算例与 NumPy 代码完成精度校验。

---

## 一、博弈框架与交替冻结训练计算图

### 1.1 生成器 $G$ 与判别器 $D$ 的对抗结构

GAN 包含两个可微神经网络，构成**二人零和博弈（Two-Player Zero-Sum Game）**：
- **生成器 $G$（Generator）**：将先验噪声 $z \sim p_z(z)$（如 $\mathcal{N}(0, I)$）映射为样本 $G(z)$。该过程不显式定义样本概率密度函数 $p_g(x)$，仅提供采样映射机制，属于**隐式生成模型（Implicit Generative Model）**。$G$ 的目标是使诱导分布 $p_g$ 逼近真实数据分布 $p_{\mathrm{data}}$。
- **判别器 $D$（Discriminator）**：末端输出经 Sigmoid 激活的二分类器（见 [01.2 逻辑回归与交叉熵](../01_回归分类与泛化基石/01_2_逻辑回归与交叉熵_从概率到分类边界.md)），对输入样本 $x$ 输出属于真实分布的概率估计 $D(x) \in (0, 1)$。$D$ 的目标是对真实样本输出接近 $1$ 的高概率，对生成样本输出接近 $0$ 的低概率。

由于判别器 $D$ 处处可微，判别误差可以通过链式法则经由 $D$ 内部反向传播至生成器参数 $\theta_G$，为 $G$ 提供修改输出分布的方向信号。随着两者交替更新，理想收敛状态达到**纳什均衡（Nash Equilibrium）**：此时 $p_g \equiv p_{\mathrm{data}}$，真假样本在统计意义上完全不可区分，最优判别器对任意输入均输出 $D^*(x) \equiv 0.5$。

| 符号 | 名称 | 含义 |
| :--- | :--- | :--- |
| $p_{\mathrm{data}}(x)$ | 真实数据分布 | 训练集样本所服从的真实概率密度或质量分布。 |
| $p_z(z)$ | 先验噪声分布 | 输入生成器 $G$ 的标准分布（如 $\mathcal{N}(0, I)$ 或均匀分布）。 |
| $G(z)$ | 生成样本 | 生成器将随机噪声映射至数据空间的输出。 |
| $p_g(x)$ | 生成分布 | $G(z)$ 在数据空间诱导出的概率分布。 |
| $D(x) \in (0, 1)$ | 判别器输出概率 | 判别器判定样本 $x$ 源自真实分布的后验概率估计。 |
| $V(D, G)$ | 极小极大价值函数 | 博弈收益目标函数，$D$ 最大化 $V$，$G$ 最小化 $V$。 |
| $D^*_G(x)$ | 给定 $G$ 时的最优判别器 | 固定生成器分布 $p_g$ 下最大化 $V(D, G)$ 的理论最优函数。 |
| $C(G)$ | 生成器虚拟训练目标 | 将 $D^*_G$ 代回后仅关于 $G$ 的目标函数 $V(D^*_G, G)$。 |
| $\mathrm{JSD}(P \| Q)$ | Jensen-Shannon 散度 | 基于平均分布的对称概率分布散度，自然对数下取值范围 $[0, \ln 2]$。 |

> [!WARNING]
> **博弈顺序与收敛判据**：
> 1. $\min_G \max_D V(D, G)$ 中内层为 $\max_D$、外层为 $\min_G$，语义为：对任意生成器状态 $G$，判别器先达到当前最强判别能力，生成器再优化自身以压低最强判别器的收益上限；
> 2. GAN 训练理想收敛时，判别器准确率应趋近 $50\%$（$D(x) \approx 0.5$），而非 $100\%$。若 $D$ 长期保持接近 $100\%$ 的判别准确率，往往意味着生成器无法获得有效梯度。

### 1.2 动力学演化与交替冻结训练计算图

![GAN极小极大博弈动态](../../assets/gifs/10_gan_minimax_game.gif)

上图展示了 1D 分布上的迭代动态：蓝色虚线为真实分布 $p_{\mathrm{data}}$，绿色实线为生成分布 $p_g$，黑色点划线为判别器输出 $D(x)$。初始时 $D(x)$ 在真实峰附近趋近 $1$、生成峰附近趋近 $0$，其间的斜坡为 $G$ 提供梯度推力；随着 $p_g$ 逐步重合 $p_{\mathrm{data}}$，$D(x)$ 逐渐水平收平至常数 $0.5$。

实际训练中无法在每次更新 $G$ 前将 $D$ 训练至无穷步最优解，而是采用**交替冻结更新（Alternating Updates）**：

```mermaid
flowchart LR
    X["真样本 x~p_data"] --> D1["D(x)→1"] --> V["V(D,G)"]
    Z["噪声 z~N(0,I)"] --> G["G(z)~p_g"] --> D2["D(G(z)): D压0/G推1"] --> V
    V -->|"1.冻G, D梯度上升"| UD["更新 θ_D"]
    V -->|"2.冻D, 梯度穿透回G"| UG["更新 θ_G"]
```

1. **更新判别器 $D$**：冻结生成器参数 $\theta_G$，采样真样本 $x$ 与生成样本 $G(z)$，沿增大 $V(D, G)$ 的方向做梯度上升（等价于最小化标准二元交叉熵），更新 $\theta_D$；
2. **更新生成器 $G$**：冻结判别器参数 $\theta_D$，采样噪声 $z$ 经前向图 $G \to D$ 计算 $V(D, G)$，梯度经由冻结的 $D$ 反向传播至 $\theta_G$，沿减小 $V(D, G)$ 的方向更新 $\theta_G$。

---

## 二、零跳步数学推导：最优判别器与 JS 散度等价性

### 2.1 价值函数 $V(D,G)$ 拆解与期望空间转换

Goodfellow (2014) 定义极小极大价值函数如下（下文均采用自然对数 $\ln$）：

$$\min_{G}\max_{D} V(D,G) = \mathbb{E}_{x\sim p_{\mathrm{data}}}[\ln D(x)] + \mathbb{E}_{z\sim p_z}[\ln(1 - D(G(z)))]$$

对照二元交叉熵损失（见 [00.3 概率统计与信息论](../00_数学直觉与前置准备/00_3_概率统计与信息论_似然与交叉熵的本质.md)）：由于 $D(x) \in (0, 1)$，两项对数均为负值。$-V(D,G)$ 恰好对应真实样本标签 $y=1$、生成样本标签 $y=0$ 的标准二分类交叉熵损失。因此最大化 $V$ 驱使 $D(x) \to 1$ 且 $D(G(z)) \to 0$；最小化 $V$ 仅作用于第二项，驱使 $D(G(z)) \to 1$。

为将两项期望合并至同一个数据空间 $\mathcal{X}$ 下的积分中，应用概率论中的**无意识统计学家法则（LOTUS, 变量代换公式）**：对先按 $p_z$ 采样再经过映射 $x = G(z)$ 诱导出的分布 $p_g(x)$，期望满足：

$$\mathbb{E}_{z\sim p_z}\!\left[\ln(1 - D(G(z)))\right] = \mathbb{E}_{x\sim p_g}\!\left[\ln(1 - D(x))\right]$$

由此价值函数可统一写为数据空间 $\mathcal{X}$ 上的积分：

$$V(D,G) = \int_{\mathcal{X}} \Big[ p_{\mathrm{data}}(x)\ln D(x) + p_g(x)\ln(1 - D(x)) \Big]\,dx$$

### 2.2 泛函极值向逐点标量求导的退化依据

求解 $\max_D V(D, G)$ 本质上是求泛函 $V[D]$ 的极大值。假设判别器 $D$ 具有充分的非参数表达能力（不同点 $x$ 处的函数值可独立调整），观察被积函数：

$$F(x, D(x)) = p_{\mathrm{data}}(x)\ln D(x) + p_g(x)\ln(1 - D(x))$$

由于 $F$ 中**不包含导数项 $D'(x)$**，变分法中的欧拉-拉格朗日方程（Euler-Lagrange Equation）：

$$\frac{\partial F}{\partial D} - \frac{d}{dx}\left(\frac{\partial F}{\partial D'}\right) = 0$$

因 $\frac{\partial F}{\partial D'} \equiv 0$ 而退化为逐点一阶偏导置零条件 $\frac{\partial F}{\partial D(x)} = 0$。直观上，各位置 $x$ 上的被积函数取值互不耦合，使整个积分最大等价于在每一个点 $x$ 处独立最大化标量函数 $F(x, D(x))$。

### 2.3 第一步：证明最优判别器 $D^*_G(x)$

**定理 1**：固定任意生成器 $G$（即固定诱导分布 $p_g$），最大化 $V(D,G)$ 的最优判别器为：

$$D^*_G(x) = \frac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x) + p_g(x)}$$

**证明**：
1. 在任意满足 $p_{\mathrm{data}}(x) + p_g(x) > 0$ 的点 $x$ 处，记非负常数 $a = p_{\mathrm{data}}(x) \ge 0$、$b = p_g(x) \ge 0$（$a+b>0$），待优化变量 $y = D(x) \in (0, 1)$，构造标量函数：
   $$f(y) = a\ln y + b\ln(1 - y)$$
2. 求一阶导数并令其为零：
   $$f'(y) = \frac{a}{y} - \frac{b}{1 - y} = 0 \implies a(1 - y) = by \implies y^* = \frac{a}{a + b}$$
   检查边界退化情形：若 $a=0, b>0$，函数退化为 $b\ln(1-y)$，最大值在 $y^*=0=\frac{0}{0+b}$ 取得；若 $b=0, a>0$，函数退化为 $a\ln y$，最大值在 $y^*=1=\frac{a}{a+0}$ 取得。公式在边界同样成立。
3. 求二阶导数验证极大值唯一性：
   $$f''(y) = -\frac{a}{y^2} - \frac{b}{(1 - y)^2}$$
   因 $a, b \ge 0$ 且不同时为零，在区间 $y \in (0, 1)$ 内恒有 $f''(y) < 0$，函数 $f(y)$ 严格上凸（凹向下），故驻点 $y^*$ 为唯一全局极大值点。代回 $a, b$ 即得：
   $$D^*_G(x) = \frac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x) + p_g(x)} \qquad \blacksquare$$

从贝叶斯视角看，假设以等先验概率 $0.5$ 分别从 $p_{\mathrm{data}}$ 与 $p_g$ 中抽取样本 $x$，给定 $x$ 来自真实分布的后验概率恰好为 $\frac{0.5\,p_{\mathrm{data}}(x)}{0.5\,p_{\mathrm{data}}(x) + 0.5\,p_g(x)} = D^*_G(x)$。

### 2.4 第二步：证明 $C(G) = 2\,\mathrm{JSD}(p_{\mathrm{data}}\|p_g) - \ln 4$

将最优判别器 $D^*_G(x)$ 与补概率 $1 - D^*_G(x) = \frac{p_g(x)}{p_{\mathrm{data}}(x)+p_g(x)}$ 代回价值函数 $V(D, G)$，得到生成器优化的虚拟目标 $C(G) \triangleq \max_D V(D, G) = V(D^*_G, G)$：

$$C(G) = \mathbb{E}_{x\sim p_{\mathrm{data}}}\!\left[\ln\frac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x)+p_g(x)}\right] + \mathbb{E}_{x\sim p_g}\!\left[\ln\frac{p_g(x)}{p_{\mathrm{data}}(x)+p_g(x)}\right]$$

**定理 2**：记平均混合分布为 $M(x) = \frac{p_{\mathrm{data}}(x) + p_g(x)}{2}$，**Jensen-Shannon 散度（JSD）**定义为对称化的 KL 散度均值（KL 散度定义参见 [00.3 概率统计与信息论](../00_数学直觉与前置准备/00_3_概率统计与信息论_似然与交叉熵的本质.md)）：

$$\mathrm{JSD}(p_{\mathrm{data}} \| p_g) \triangleq \frac{1}{2} D_{\mathrm{KL}}\!\left(p_{\mathrm{data}} \,\|\, M\right) + \frac{1}{2} D_{\mathrm{KL}}\!\left(p_g \,\|\, M\right)$$

则虚拟目标函数严格满足：

$$C(G) = 2\,\mathrm{JSD}(p_{\mathrm{data}}\|p_g) - \ln 4$$

且全局最小值 $-\ln 4 \approx -1.3863$ 当且仅当 $p_g \equiv p_{\mathrm{data}}$ 时唯一取到。

**证明**：
1. 利用关系 $p_{\mathrm{data}} + p_g = 2M$ 及对数运算法则 $\ln\frac{u}{2v} = -\ln 2 + \ln\frac{u}{v}$ 改写两项被积表达式：
   $$\ln\frac{p_{\mathrm{data}}}{p_{\mathrm{data}}+p_g} = -\ln 2 + \ln\frac{p_{\mathrm{data}}}{M}, \qquad \ln\frac{p_g}{p_{\mathrm{data}}+p_g} = -\ln 2 + \ln\frac{p_g}{M}$$
2. 代回 $C(G)$ 并利用常数期望性质 $\mathbb{E}[-\ln 2] = -\ln 2$ 合并常数项：
   $$\begin{aligned}
   C(G) &= \mathbb{E}_{p_{\mathrm{data}}}\!\left[-\ln 2 + \ln\frac{p_{\mathrm{data}}}{M}\right] + \mathbb{E}_{p_g}\!\left[-\ln 2 + \ln\frac{p_g}{M}\right] \\
   &= -2\ln 2 + \mathbb{E}_{p_{\mathrm{data}}}\!\left[\ln\frac{p_{\mathrm{data}}}{M}\right] + \mathbb{E}_{p_g}\!\left[\ln\frac{p_g}{M}\right] \\
   &= -\ln 4 + D_{\mathrm{KL}}(p_{\mathrm{data}}\|M) + D_{\mathrm{KL}}(p_g\|M)
   \end{aligned}$$
3. 对照 $\mathrm{JSD}(p_{\mathrm{data}}\|p_g)$ 定义，后面两项 KL 散度之和恰好为 $2\,\mathrm{JSD}(p_{\mathrm{data}}\|p_g)$，故得证：
   $$C(G) = 2\,\mathrm{JSD}(p_{\mathrm{data}}\|p_g) - \ln 4 \qquad \blacksquare$$
4. 由 Gibbs 不等式，KL 散度非负且等号成立当且仅当两分布几乎处处相等，故 $\mathrm{JSD}(p_{\mathrm{data}}\|p_g) \ge 0$，最小值为 $0$（当且仅当 $p_g \equiv M \equiv p_{\mathrm{data}}$）。此时 $C(G^*) = -\ln 4 \approx -1.3863$，最优判别器退化为 $D^*(x) \equiv 0.5$。

### 2.5 支撑集不重合时的 $\mathrm{JSD} \equiv \ln 2$ 与梯度消失机制

尽管理论全局最优解等价于分布重合，在高维空间中（例如像素维度达数万维，而真实图像分布 $p_{\mathrm{data}}$ 与低维噪声映射出的生成分布 $p_g$ 均位于低维流形上），两个分布的**支撑集（Support，即密度严格大于零的区域）几乎必然互不相交**（交集测度为零）。

当 $p_{\mathrm{data}}$ 与 $p_g$ 支撑集完全分离时：
1. 在 $p_{\mathrm{data}}(x) > 0$ 的区域内必有 $p_g(x) = 0$，故 $D^*_G(x) = 1$，$M(x) = \frac{1}{2}p_{\mathrm{data}}(x)$；
2. 在 $p_g(x) > 0$ 的区域内必有 $p_{\mathrm{data}}(x) = 0$，故 $D^*_G(x) = 0$，$M(x) = \frac{1}{2}p_g(x)$。

代入 KL 与 JS 散度定义计算：

$$\begin{aligned}
D_{\mathrm{KL}}(p_{\mathrm{data}} \| M) &= \int_{p_{\mathrm{data}}>0} p_{\mathrm{data}}(x)\ln\frac{p_{\mathrm{data}}(x)}{\frac{1}{2}p_{\mathrm{data}}(x)}\,dx = \int p_{\mathrm{data}}(x)\ln 2\,dx = \ln 2 \\
D_{\mathrm{KL}}(p_g \| M) &= \int_{p_g>0} p_g(x)\ln\frac{p_g(x)}{\frac{1}{2}p_g(x)}\,dx = \int p_g(x)\ln 2\,dx = \ln 2
\end{aligned}$$

因此：

$$\mathrm{JSD}(p_{\mathrm{data}} \| p_g) = \frac{1}{2}(\ln 2 + \ln 2) = \mathbf{\ln 2 \approx 0.6931}, \qquad C(G) = 2\ln 2 - \ln 4 = \mathbf{0}$$

只要两个分布没有发生重叠，无论其欧氏距离相隔多远，JS 散度始终等于常数 $\ln 2$，其关于生成分布参数的偏导数恒为 $0$。从判别器角度看，训练得越充分的 $D$ 越接近 $D^*_G$，在假样本支撑集附近的输出斜率趋于水平（恒等于 $0$），导致生成器无法通过 $\nabla_{\theta_G} D(G(z))$ 获取有效更新方向，引发**梯度消失**。这一核心病灶将在 [10.2 节](./10_2_GAN训练病灶与WGAN_梯度消失_模式坍塌与推土机距离直觉.md) 中通过 Wasserstein 推土机距离解决。

> [!WARNING]
> **公式校验提醒**：
> 1. $D^*_G(x)$ 反映的是真假分布的**密度比值**而非单纯的样本视觉质量，若生成器在某区域过采样导致 $p_g(x) \gg p_{\mathrm{data}}(x)$，最优判别器仍会给出接近 $0$ 的概率；
> 2. 计算 $C(G)$ 时勿遗漏常数偏移 $-\ln 4$：分布完全重合（最优解）对应 $C(G) = -\ln 4 \approx -1.3863$，分布完全不重合对应 $C(G) = 0$。

---

## 三、离散 3 状态分布全数字手算验证

构造离散状态空间 $\mathcal{X}=\{A,B,C\}$，设真实分布为 $p_{\mathrm{data}}=[0.60,\,0.30,\,0.10]$，用两种独立计算路线验证定理 1 与定理 2。

### 3.1 算例 1：未收敛生成分布 $p_g=[0.20,\,0.50,\,0.30]$

1. **计算最优判别器 $D^*$ 与平均分布 $M = \frac{p_{\mathrm{data}}+p_g}{2}$**：
   - 状态 $A$：$D^*=\frac{0.60}{0.60+0.20}=\mathbf{0.750}$，$1-D^*=0.250$，$M=\frac{0.60+0.20}{2}=0.40$；
   - 状态 $B$：$D^*=\frac{0.30}{0.30+0.50}=\mathbf{0.375}$，$1-D^*=0.625$，$M=\frac{0.30+0.50}{2}=0.40$；
   - 状态 $C$：$D^*=\frac{0.10}{0.10+0.30}=\mathbf{0.250}$，$1-D^*=0.750$，$M=\frac{0.10+0.30}{2}=0.20$。

2. **路线一（直接按定义计算 $C(G) = V(D^*_G, G)$）**：
   $$\begin{aligned}
   C(G) &= [0.60\ln 0.750 + 0.20\ln 0.250] + [0.30\ln 0.375 + 0.50\ln 0.625] + [0.10\ln 0.250 + 0.30\ln 0.750] \\
   &= -0.449868 - 0.529251 - 0.224934 = \mathbf{-1.204053}
   \end{aligned}$$

3. **路线二（经 KL 散度与 $2\,\mathrm{JSD}-\ln 4$ 验证）**：
   - $D_{\mathrm{KL}}(p_{\mathrm{data}}\|M)=0.60\ln\frac{0.60}{0.40}+0.30\ln\frac{0.30}{0.40}+0.10\ln\frac{0.10}{0.20} = \mathbf{0.087660}$；
   - $D_{\mathrm{KL}}(p_g\|M)=0.20\ln\frac{0.20}{0.40}+0.50\ln\frac{0.50}{0.40}+0.30\ln\frac{0.30}{0.20} = \mathbf{0.094582}$；
   - $\mathrm{JSD}=\frac{0.087660+0.094582}{2}=\mathbf{0.091121}$；
   - $2\,\mathrm{JSD}-\ln 4 = 2(0.091121)-1.386294 = \mathbf{-1.204053}$，两种算法精确一致。

### 3.2 算例 2：纳什均衡 $p_g=p_{\mathrm{data}}=[0.60,\,0.30,\,0.10]$

此时三点处均有 $D^*=\mathbf{0.500}$、$M=p_{\mathrm{data}}$：
- 路线一：$C(G)=\sum_x p_{\mathrm{data}}(x)[\ln 0.5 + \ln 0.5] = 2\ln 0.5 = -\ln 4\approx \mathbf{-1.386294}$；
- 路线二：两项 KL 均为 $0$，$\mathrm{JSD}=0$，$2(0)-\ln 4 = \mathbf{-1.386294}$。

| 情境 | $D^*_G(A,B,C)$ | $\mathrm{JSD}$ | 直接求 $C(G)$ | $2\,\mathrm{JSD}-\ln 4$ | 结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **算例 1（未重合）** | $[0.750, 0.375, 0.250]$ | $0.091121$ | $-1.204053$ | $-1.204053$ | 高于全局下界 |
| **算例 2（纳什均衡）** | $[0.500, 0.500, 0.500]$ | $0.000000$ | $-1.386294$ | $-1.386294$ | 达到全局最小值 $-\ln 4$ |

---

## 四、NumPy 实现与工程注意点

在纯 NumPy 实验 [`code_labs/lab10_gan_flow_matching.py`](../../code_labs/lab10_gan_flow_matching.py) 的 `part1_gan_jsd_and_wasserstein()`（1.1 节）中，在 2001 点离散高斯分布网格上验证上述定理，实测误差为 `0.000e+00`（$<10^{-12}$），并对 $D^*$ 添加扰动构造多组次优判别器，均满足 $V(G,D_{\mathrm{subopt}})<V(G,D^*)$：

```python
d_star = p / (p + q)                                      # 定理 1：最优判别器
v_star = float(np.sum(p * np.log(d_star)) + np.sum(q * np.log(1.0 - d_star)))
jsd_val = js_div(p, q)
theory_val = 2.0 * jsd_val - np.log(4.0)                  # 定理 2：2*JSD - ln 4
assert abs(v_star - theory_val) < 1e-12
```

**工程注意点**：
1. **收敛判据为 $0.5$**：训练平衡时判别器输出趋近 $0.5$ 而非准确率 $100\%$。
2. **隐式优化机制**：实战中无需显式估计密度 $p_{\mathrm{data}}$ 与 $p_g$，交替优化二分类判别器在理论极限上等价于最小化 JS 散度。
3. **控制判别器强度**：高维流形下若判别器过强导致支撑集快速分离，将触发生成器梯度消失。
4. **非饱和替代损失（Non-saturating Loss）**：原始目标中生成器最小化 $\ln(1 - D(G(z)))$，在训练初期 $D(G(z)) \approx 0$ 时梯度平缓；Goodfellow 在同一篇论文中提出改让生成器最小化 $-\ln D(G(z))$，以维持纳什均衡点不变的同时在训练初期提供更强梯度（详见 [10.2 节](./10_2_GAN训练病灶与WGAN_梯度消失_模式坍塌与推土机距离直觉.md)）。

---

## 五、课后练习与延伸阅读

### 练习 1：二状态分布手算（计算题）
设 $p_{\mathrm{data}}=[0.40,\,0.60]$，$p_g=[0.60,\,0.40]$。计算 $D^*_G$、$M$、$\mathrm{JSD}$ 并核对 $C(G)=2\,\mathrm{JSD}-\ln 4$。

<details>
<summary>查看解答</summary>

1. $D^*_G=\left[\frac{0.40}{0.40+0.60},\, \frac{0.60}{0.60+0.40}\right]=[0.40,\,0.60]$，$M=[0.50,\,0.50]$；
2. $D_{\mathrm{KL}}(p_{\mathrm{data}}\|M)=0.40\ln 0.8+0.60\ln 1.2\approx 0.020136$，由对称性 $\mathrm{JSD}=\mathbf{0.020136}$；
3. 直接算 $C(G)=(0.40\ln 0.40 + 0.60\ln 0.60) + (0.60\ln 0.60 + 0.40\ln 0.40) = 0.80\ln 0.40+1.20\ln 0.60\approx \mathbf{-1.346023}$；
4. 验证 $2(0.020136)-1.386294=\mathbf{-1.346023}$，两者吻合。

</details>

### 练习 2：JS 散度的对称性与上下界（证明题）
证明 JS 散度具有对称性，且在自然对数下严格满足 $0\le \mathrm{JSD}(P\|Q)\le \ln 2$。

<details>
<summary>查看解答</summary>

1. **对称性**：交换 $P$ 与 $Q$ 不改变平均分布 $M=\frac{P+Q}{2}$ 以及两项 KL 散度之和，故 $\mathrm{JSD}(P\|Q)=\mathrm{JSD}(Q\|P)$。
2. **下界**：由 Gibbs 不等式知两项 KL 散度均 $\ge 0$，故 $\mathrm{JSD} \ge 0$。
3. **上界**：对任意满足 $P(x)>0$ 的点，因 $Q(x) \ge 0$，有 $M(x)=\frac{P(x)+Q(x)}{2} \ge \frac{1}{2}P(x)$，从而 $\frac{P(x)}{M(x)}\le 2$，取对数得 $\ln\frac{P(x)}{M(x)}\le \ln 2$。对 $P(x)$ 积分即得 $D_{\mathrm{KL}}(P\|M)\le \ln 2$，同理 $D_{\mathrm{KL}}(Q\|M)\le \ln 2$，因此 $\mathrm{JSD}(P\|Q)\le \frac{1}{2}(\ln 2+\ln 2)=\ln 2$。

</details>

### 练习 3：博弈方向写反的退化后果（概念题）
若误将极小极大目标 $\min_G\max_D V(D,G)$ 写成联合最大化 $\max_G\max_D V(D,G)$，训练动力学将产生什么结果？

<details>
<summary>查看解答</summary>

零和对抗退化为非对抗合作优化：$D$ 与 $G$ 共同最大化 $V(D,G)$，而 $\ln D(x)$ 与 $\ln(1 - D(G(z)))$ 的上界均为 $0$。$G$ 只需持续输出易于被判别器识别的虚假样本，使 $D(G(z))\to 0$ 且 $D(x)\to 1$，双方即可同时将 $V(D,G)$ 推至上限 $0$，生成器完全无法学到真实数据分布。

</details>

### 延伸阅读
- Lilian Weng 关于 GAN 与散度演进的推导梳理：[From GAN to WGAN](https://lilianweng.github.io/posts/2017-08-20-gan/)
- 《动手学深度学习》在线中文教材（GAN 与 DCGAN 章节）：[Dive into Deep Learning (zh.d2l.ai)](https://zh.d2l.ai/)
- Stanford CS231n 课程讲义（生成模型专题）：[CS231n Course Notes](https://cs231n.github.io/)

---

> **导航**：[← 上一章：09.4 对比学习与 CLIP 多模态](../09_无监督学习与表征学习/09_4_对比学习与CLIP多模态_让图像和文字在同一个向量空间相遇.md) | [返回专栏总目录](../../README.md) | [在线练习中心](../../docs_html/exercises.html) | [下一节：10.2 GAN 训练病灶与 WGAN →](./10_2_GAN训练病灶与WGAN_梯度消失_模式坍塌与推土机距离直觉.md)
