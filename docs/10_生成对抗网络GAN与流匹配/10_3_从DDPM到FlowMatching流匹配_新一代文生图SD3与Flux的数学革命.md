> **导航**：[← 上一节：10.2 GAN 训练病灶与 WGAN](./10_2_GAN训练病灶与WGAN_梯度消失_模式坍塌与推土机距离直觉.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab10_gan_flow_matching.py`](../../code_labs/lab10_gan_flow_matching.py) | [在线练习中心](../../docs_html/exercises.html) | [下一章：11.1 MDP 与贝尔曼方程 →](../11_强化学习与推理模型/11_1_马尔可夫决策过程MDP与贝尔曼方程_用递归思想规划未来.md)

# 10.3 从 DDPM 到 Flow Matching：直线速度场与流匹配推导

在 [07.3 扩散生成模型入门](../07_大模型LLM与扩散生成模型/07_3_扩散生成模型入门_从加噪破坏到一步步去噪创造图像.md) 中，DDPM 通过多步加噪与去噪在图像生成质量与分布覆盖度上超越了传统 GAN，但推理阶段的采样步数长期偏高。其背后存在两重数值计算原因：一是随机微分方程（SDE）采样在每一步注入高斯噪声，轨迹存在随机扰动，原始 DDPM 需要数百至上千步才能收敛；二是即便采用确定性的 DDIM 采样，由于加噪系数满足 $(\sqrt{\bar{\alpha}_t})^2 + (\sqrt{1 - \bar{\alpha}_t})^2 = 1$，样本在状态空间中沿弧线轨迹演化，曲率非零导致大步长数值积分截断误差较大，仍需约 $30 \sim 100$ 步。

**Flow Matching（流匹配 / Rectified Flow）**（Lipman et al., 2023；Liu et al., 2023）直接从连续时间常微分方程（ODE）与最优传输视角重构生成过程：在噪声分布与真实数据分布的配对样本间构造线性插值路径，训练神经网络拟合对应的条件速度场，使采样轨迹接近匀速直线，从而将推理步数压缩至 $10 \sim 20$ 步（经蒸馏后可达 $1 \sim 4$ 步）。该框架已成为 Stable Diffusion 3（SD3）、Flux.1 与 Sora 等现代生成模型的核心动力学组件。

本文按以下主线展开：
1. 从向量场、概率路径与连续性方程的物理含义出发，建立 Flow Matching 与连续规范化流（CNF）的统一框架；
2. 零跳步完成条件流匹配（CFM）目标函数推导及 $\nabla_\theta \mathcal{L}_{\mathrm{CFM}}(\theta) = \nabla_\theta \mathcal{L}_{\mathrm{FM}}(\theta)$ 期望等价性证明；
3. 从泰勒截断误差分析直线流在少步欧拉积分下的数值优势，并完成 2D 点对训练与 4 步采样手算；
4. 对照 VAE、GAN、DDPM 与 Flow Matching 四代生成范式，并结合纯 NumPy 实验代码验证结论。

> **时间方向约定**：本文与配套实验代码统一采用正向传输约定——$t=0$ 对应起点纯高斯噪声 $x_0 \sim \mathcal{N}(0, I)$，$t=1$ 对应终点真实数据 $x_1 \sim p_{\mathrm{data}}$。部分文献（如 DDPM 与 SD3 原论文）将 $t=0$ 记为真实图像、$t=1$ 记为纯噪声，二者仅相差参数替换 $t \mapsto 1 - t$ 与速度场符号取反，数学性质完全一致。

---

## 一、物理机制：向量场、概率路径与连续性方程

### 1.1 概率路径 $p_t(x)$ 与向量场 $v_t(x)$

设生成样本所在的数据空间为 $\mathbb{R}^d$。考虑一个随时间 $t \in [0, 1]$ 演化的粒子系统，其中每个粒子的位置表示一个样本状态 $x_t \in \mathbb{R}^d$：
- **初始分布 $p_0(x)$ 与目标分布 $p_1(x)$**：在 $t=0$ 时，粒子群服从易于采样的先验分布 $p_0(x) = \mathcal{N}(0, I)$；在 $t=1$ 时，要求粒子群的分布匹配真实数据分布 $p_1(x) = p_{\mathrm{data}}(x)$。
- **时变向量场（Vector Field）$v_t(x)$**：在空间任意位置 $x \in \mathbb{R}^d$ 与任意时刻 $t \in [0, 1]$，定义一个速度向量 $v_t(x) \in \mathbb{R}^d$（也可记作 $v(x, t)$）。
- **流映射与常微分方程（ODE）**：粒子从初始状态 $x_0$ 出发，其轨迹 $\phi_t(x_0)$ 完全由速度场通过一阶常微分方程确定：
  $$\frac{dx_t}{dt} = v_t(x_t), \qquad x_0 \sim p_0$$
- **概率路径（Probability Path）$p_t(x)$**：随着所有粒子沿 ODE 轨迹迁移，时刻 $t$ 粒子群在空间中的概率密度函数形成一族随时间连续演化的分布序列 $\{p_t(x)\}_{t \in [0, 1]}$，称为概率路径。

### 1.2 连续性方程 $\partial_t p_t + \nabla \cdot (p_t v_t) = 0$ 的物理含义

粒子在向量场推动下迁移时，既不会在空间中凭空产生，也不会无故消失，因此任一时刻总概率质量守恒（$\int_{\mathbb{R}^d} p_t(x)\,dx \equiv 1$）。连接速度场 $v_t(x)$ 与概率密度 $p_t(x)$ 的偏微分方程正是流体力学与统计物理中的**连续性方程（Continuity Equation）**：

$$\frac{\partial p_t(x)}{\partial t} + \nabla \cdot \big(p_t(x) v_t(x)\big) = 0$$

在任意微小空间控制体 $\Omega \subset \mathbb{R}^d$ 上，该方程的每一项都有明确的守恒含义：
1. **局部密度时间变化率 $\frac{\partial p_t}{\partial t}$**：表示固定位置 $x$ 处概率密度随时间增大或减小的速率。
2. **概率通量密度（Probability Flux）$\mathbf{J}_t(x) = p_t(x) v_t(x)$**：密度乘以流速，表示单位时间穿过单位截面积的概率质量流量，方向与局部速度场一致。
3. **通量散度 $\nabla \cdot (p_t v_t)$**：度量通过控制体边界的净流出率（单位时间流出量减去流入量）：
   - 当 $\nabla \cdot (p_t v_t) > 0$ 时，净流出为正，控制体内部粒子密度必然下降（$\partial_t p_t < 0$）；
   - 当 $\nabla \cdot (p_t v_t) < 0$ 时，粒子向控制体内部汇聚，局部密度随之升高（$\partial_t p_t > 0$）。

二者之和为零，说明空间任意微元内部概率质量的增加量严格等于通过其边界净流入的概率通量。

**与连续规范化流（CNF）的统一关系**：若沿一条具体粒子轨迹 $x_t$ 追踪其局部对数概率密度 $\log p_t(x_t)$ 的全导数，由多元链式法则展开，并将向量恒等式 $\nabla \cdot (p_t v_t) = \nabla p_t \cdot v_t + p_t (\nabla \cdot v_t)$ 代入连续性方程：

$$\frac{d}{dt}\log p_t(x_t) = \frac{1}{p_t}\left(\frac{\partial p_t}{\partial t} + \nabla p_t \cdot \frac{dx_t}{dt}\right) = \frac{1}{p_t}\Big(-\nabla \cdot (p_t v_t) + \nabla p_t \cdot v_t\Big) = -\nabla \cdot v_t(x_t)$$

这就是 **连续规范化流（Continuous Normalizing Flows, CNF）** 的瞬时变量代换公式。传统 CNF（如 Neural ODE）在训练阶段必须对网络 $v_\theta$ 反复执行 ODE 数值积分并沿途计算散度项 $\mathrm{tr}(\nabla v_\theta)$ 以最大化对数似然，计算开销极大，难以扩展至高分辨率图像。**Flow Matching 的核心思路是逆向构造**：先解析地设定简单的目标概率路径 $p_t$ 与条件速度场 $u_t$，再直接以回归均方误差（MSE）训练神经网络 $v_\theta(x_t, t)$，从而彻底避开训练阶段的 ODE 模拟与雅可比迹计算，同时保留推理阶段确定性、可逆与少步采样的性质。

### 1.3 轨迹对比与训练/采样计算图

下图对比了 DDPM 与 Flow Matching 在二维分布传输中的轨迹形态：左侧 DDPM 路径受噪声扰动与弯曲调度表影响呈现多步折线震荡，右侧 Flow Matching 沿近似直线的速度场快速收敛至目标区域。

![DDPM与FlowMatching路径对比](../../assets/gifs/10_flow_matching_vs_ddpm.gif)

训练阶段与推理阶段的完整计算流如下：

```mermaid
flowchart LR
    subgraph T["训练阶段：条件直线速度场回归"]
        X0["噪声 x_0 ~ N(0, I)"] --> XT["x_t = (1-t)x_0 + t x_1"]
        X1["真实样本 x_1 ~ p_data"] --> XT
        TT["t ~ U[0, 1]"] --> XT --> NET["v_θ(x_t, t)"] --> L["MSE ||v_θ - (x_1 - x_0)||²"]
        X0 & X1 --> UT["目标速度 u_t = x_1 - x_0"] --> L
    end
    subgraph I["推理阶段：N 步显式欧拉 ODE 积分"]
        Z0["x_0, t=0"] --> EU["x_{t+Δt} = x_t + Δt · v_θ(x_t, t)"]
        EU -->|"重复 N 步, Δt = 1/N"| EU -->|"t = 1"| OUT["生成样本 x_1"]
    end
```

---

## 二、数学推导：从边缘速度场到 CFM 梯度等价定理

### 2.1 边缘速度场 $u_t(x)$ 的构造困难

根据连续性方程，假设存在一个能将 $p_0$ 精确输运至 $p_1$ 的全局向量场 $u_t(x)$（称为**边缘速度场，Marginal Vector Field**）。若已知 $u_t(x)$，训练神经网络 $v_\theta(x, t)$ 最直接的目标函数为 **Flow Matching 损失**：

$$\mathcal{L}_{\mathrm{FM}}(\theta) = \mathbb{E}_{t \sim U[0,1],\, x \sim p_t(x)}\Big[\big\|v_\theta(x, t) - u_t(x)\big\|_2^2\Big]$$

但在高维数据空间中，$p_t(x)$ 与边缘速度场 $u_t(x)$ 均无法直接写出解析形式。原因在于：任意中间状态 $(x, t)$ 都可能同时被大量连接不同 $(x_0, x_1)$ 配对的轨迹穿过，全局边缘速度场 $u_t(x)$ 实际上是所有经过 $(x, t)$ 点的轨迹速度的条件期望，求解它需要积分遍历整个高维联合数据分布，在计算上不可行。

### 2.2 条件直线插值与恒定速度目标

为绕过边缘分布积分，Flow Matching 将问题分解为单个样本对的条件路径构造：从先验分布抽取 $x_0 \sim p_0$，从真实数据集抽取 $x_1 \sim p_1$，在二者之间构造**线性插值路径（Straight Interpolation / OT-CFM）**：

$$x_t = (1 - t)x_0 + t x_1, \qquad t \in [0, 1]$$

端点核对：$t = 0$ 时 $x_0$ 为起始噪声；$t = 1$ 时 $x_1$ 为目标样本。对时间 $t$ 求导，得到该单条配对路径上的**条件速度场（Conditional Vector Field）**：

$$u_t(x_t \mid x_0, x_1) = \frac{dx_t}{dt} = \frac{d}{dt}\big[(1 - t)x_0 + t x_1\big] = x_1 - x_0$$

该速度向量完全不随时间 $t$ 变化，是一个从起点指向终点的常向量。由此定义**条件流匹配损失（Conditional Flow Matching, CFM）**：

$$\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t \sim U[0,1],\, x_0 \sim p_0,\, x_1 \sim p_1}\Big[\big\|v_\theta(x_t, t) - (x_1 - x_0)\big\|_2^2\Big]$$

其中 $x_t = (1 - t)x_0 + t x_1$。训练时的每一步只需独立采样 $(x_0, x_1, t)$，构造线性插值点并拟合位移差 $x_1 - x_0$，无需任何显式分布积分。

### 2.3 零跳步证明：$\nabla_\theta\mathcal{L}_{\mathrm{CFM}}(\theta) \equiv \nabla_\theta\mathcal{L}_{\mathrm{FM}}(\theta)$

一个自然的疑问是：不同样本对 $(x_0, x_1)$ 的直线轨迹在空间中可能相交于同一点 $(x, t)$，此时不同配对给出的目标方向 $x_1 - x_0$ 各不相同，直接以单一配对的 $x_1 - x_0$ 作为监督目标，优化出的梯度为何能与拟合唯一全局边缘速度场 $u_t(x)$ 的梯度一致？

以一个交叉口标量示例说明均方误差的条件期望特性：假设在位置 $x = (2, 2)$ 处，半数经过的样本对速度为 $(4, 0)$，半数为 $(0, 4)$，其平均速度为 $u = (2, 2)$。最小化分别到两者的平均平方误差 $\frac{1}{2}\|v - (4, 0)\|_2^2 + \frac{1}{2}\|v - (0, 4)\|_2^2$，对 $v$ 求梯度并置零得 $(v - (4,0)) + (v - (0,4)) = 2v - (4,4) = 0$，唯一驻点恰好为 $v = (2, 2) = u$。

下面给出严谨的期望展开证明。边缘速度场 $u_t(x)$ 定义为所有经过 $(x, t)$ 的条件速度的条件期望：

$$u_t(x) \triangleq \mathbb{E}_{(x_0, x_1)}\big[x_1 - x_0 \;\big|\; x_t = x\big]$$

为简化记号，记 $v_\theta = v_\theta(x_t, t)$、$u_t = u_t(x_t)$、$\Delta = x_1 - x_0$。在 $\mathcal{L}_{\mathrm{CFM}}(\theta)$ 的平方范数内部加减 $u_t$，并利用向量恒等式 $\|a - c\|_2^2 = \|a - b\|_2^2 + 2(a - b)^\top(b - c) + \|b - c\|_2^2$ 展开：

$$\begin{aligned}
\mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}_{t, x_0, x_1}\Big[\big\|v_\theta - \Delta\big\|_2^2\Big] \\
&= \mathbb{E}_{t, x_0, x_1}\Big[\big\|(v_\theta - u_t) + (u_t - \Delta)\big\|_2^2\Big] \\
&= \underbrace{\mathbb{E}_{t, x_0, x_1}\Big[\big\|v_\theta(x_t, t) - u_t(x_t)\big\|_2^2\Big]}_{\text{第一项：仅依赖 } x_t \sim p_t\text{，等价于 } \mathcal{L}_{\mathrm{FM}}(\theta)} \\
&\quad + \underbrace{2\,\mathbb{E}_{t, x_0, x_1}\Big[\big(v_\theta(x_t, t) - u_t(x_t)\big)^\top \big(u_t(x_t) - (x_1 - x_0)\big)\Big]}_{\text{第二项：交叉项}} \\
&\quad + \underbrace{\mathbb{E}_{t, x_0, x_1}\Big[\big\|u_t(x_t) - (x_1 - x_0)\big\|_2^2\Big]}_{\text{第三项：不含参数 } \theta \text{ 的常数 } C}
\end{aligned}$$

对第二项应用**全期望公式（Law of Total Expectation）**，将联合期望拆解为外层对边际点 $x_t \sim p_t$ 求期望、内层在固定 $x_t$ 条件下对所有经过该点的配对 $(x_0, x_1)$ 求条件期望：

$$\text{交叉项} = 2\,\mathbb{E}_{t,\, x_t \sim p_t}\Bigg[\mathbb{E}_{(x_0, x_1) \mid x_t}\Big[\big(v_\theta(x_t, t) - u_t(x_t)\big)^\top \big(u_t(x_t) - (x_1 - x_0)\big) \;\Big|\; x_t\Big]\Bigg]$$

在内层条件期望中，$x_t$ 已给定，因此只依赖于 $(x_t, t)$ 的因子 $(v_\theta(x_t, t) - u_t(x_t))^\top$ 为确定量，可移出内层期望符号：

$$\begin{aligned}
\text{交叉项} &= 2\,\mathbb{E}_{t,\, x_t \sim p_t}\Bigg[\big(v_\theta(x_t, t) - u_t(x_t)\big)^\top \underbrace{\mathbb{E}_{(x_0, x_1) \mid x_t}\big[u_t(x_t) - (x_1 - x_0) \mid x_t\big]}_{= u_t(x_t) - \mathbb{E}[x_1 - x_0 \mid x_t] = u_t(x_t) - u_t(x_t) = \mathbf{0}}\Bigg] \\
&= 0
\end{aligned}$$

交叉项严格为零。由于第三项 $C$ 与模型参数 $\theta$ 无关（$\nabla_\theta C = 0$），两边同时对 $\theta$ 求梯度得：

$$\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathcal{L}_{\mathrm{FM}}(\theta) + C \quad \Longrightarrow \quad \boxed{\nabla_\theta \mathcal{L}_{\mathrm{CFM}}(\theta) \equiv \nabla_\theta \mathcal{L}_{\mathrm{FM}}(\theta)} \qquad \blacksquare$$

该定理表明：使用极易采样的条件速度差 $x_1 - x_0$ 作为回归目标，在参数梯度的期望意义上与直接拟合全局边缘速度场 $u_t(x)$ 完全等价。此外，在两条随机配对直线可能相交的位置，边缘速度场 $u_t(x)$ 自动取交汇速度的期望均值，使得由 ODE 积分生成的实际流线在空间中保持互不相交且光滑演化。

### 2.4 欧拉法采样与泰勒截断误差

训练结束后，模型 $v_\theta(x_t, t)$ 近似学得了边缘速度场。推理时只需抽取 $x_0 \sim \mathcal{N}(0, I)$，将区间 $[0, 1]$ 等分为 $N$ 步（步长 $\Delta t = 1/N$），执行**显式欧拉法（Explicit Euler Method）**迭代：

$$x_{t+\Delta t} = x_t + \Delta t\cdot v_\theta(x_t, t), \qquad t = 0,\,\Delta t,\,2\Delta t,\,\dots,\,(N-1)\Delta t$$

从泰勒展开定理可以看出路径平直度对步数的决定性影响：

$$x(t+\Delta t) = x(t) + \Delta t \cdot x'(t) + \frac{1}{2}(\Delta t)^2 x''(t) + \mathcal{O}\big((\Delta t)^3\big)$$

显式欧拉法仅保留一阶线性项，忽略了局部截断误差 $\frac{1}{2}(\Delta t)^2 x''(t)$：
- **高曲率路径（DDPM / DDIM）**：轨迹二阶导数 $x''(t)$ 较大，为了抑制 $(\Delta t)^2 x''(t)$ 累积的偏离误差，必须采用较小的步长 $\Delta t$（需要 $30 \sim 100$ 步以上）。
- **近似直线匀速流（Flow Matching / Rectified Flow）**：当轨迹接近匀速直线运动时，速度近似恒定，二阶导数 $x''(t) \approx 0$，高阶导数同时趋于零，单步截断误差大幅降低，从而能够使用较大步长 $\Delta t$ 在 $10 \sim 20$ 步内稳定到达目标分布。

---

## 三、2D 具体点对完整手算：训练更新与 4 步欧拉法对比

### 3.1 演练 A：单次训练步手算

设采样噪声点 $x_0 = (-1.0,\, 2.0)$，目标数据点 $x_1 = (3.0,\, 0.0)$，随机时刻 $t = 0.25$：
1. **构造直线插值点**：
   $$x_{0.25} = (1 - 0.25)(-1.0, 2.0) + 0.25(3.0, 0.0) = 0.75(-1.0, 2.0) + 0.25(3.0, 0.0) = (0.0,\, 1.5)$$
2. **计算条件目标速度**：
   $$u_t = x_1 - x_0 = (3.0 - (-1.0),\, 0.0 - 2.0) = (4.0,\, -2.0)$$
3. **计算 MSE 损失**：假设网络当前预测输出为 $v_\theta = (3.2,\, -1.4)$，误差向量 $e = v_\theta - u_t = (-0.8,\, 0.6)$，则：
   $$\mathcal{L}_{\mathrm{CFM}} = (-0.8)^2 + 0.6^2 = 0.64 + 0.36 = 1.0000$$
4. **验证一步下降效果**（对预测向量 $v_\theta$ 取步长 $\eta = 0.25$）：
   $$\frac{\partial \mathcal{L}_{\mathrm{CFM}}}{\partial v_\theta} = 2e = (-1.6,\, 1.2) \implies v_\theta^{\text{new}} = (3.2, -1.4) - 0.25(-1.6, 1.2) = (3.6,\, -1.7)$$
   更新后误差向量为 $(-0.4,\, 0.3)$，新损失为 $(-0.4)^2 + 0.3^2 = 0.2500$，单步将误差平方降低了 $75\%$。

### 3.2 演练 B：4 步欧拉法采样对比（$\Delta t = 0.25$）

从统一起点 $x_0 = (-1.00, 2.00)$ 出发，对比两个**解析积分终点完全相同**（均为 $(3.00, 0.00)$）的速度场：
- 直线流：$v_{\text{直}}(t) = (4.0,\, -2.0)$；
- 弯曲流：$v_{\text{弯}}(t) = (3.2 + 1.6t,\, -2.8 + 1.6t)$。验证其精确积分：$\int_0^1 (3.2 + 1.6t)\,dt = 3.2 + 0.8 = 4.0$，$\int_0^1 (-2.8 + 1.6t)\,dt = -2.8 + 0.8 = -2.0$，精确解析终点同样为 $(-1, 2) + (4, -2) = (3, 0)$。

执行 4 步显式欧拉积分（$\Delta t = 0.25$）：

| 步数 | 时刻区间 | 直线流：$x_t + 0.25\,v_{\text{直}}$ | 弯曲流：$x_t + 0.25\,v_{\text{弯}}(t)$ |
| :---: | :---: | :--- | :--- |
| 起点 | $t = 0.00$ | $(-1.00,\, 2.00)$ | $(-1.00,\, 2.00)$ |
| 第 1 步 | $0.00 \to 0.25$ | $v=(4.0,-2.0) \to (0.00,\, 1.50)$ | $v=(3.2,-2.8) \to (-0.20,\, 1.30)$ |
| 第 2 步 | $0.25 \to 0.50$ | $v=(4.0,-2.0) \to (1.00,\, 1.00)$ | $v=(3.6,-2.4) \to (0.70,\, 0.70)$ |
| 第 3 步 | $0.50 \to 0.75$ | $v=(4.0,-2.0) \to (2.00,\, 0.50)$ | $v=(4.0,-2.0) \to (1.70,\, 0.20)$ |
| 第 4 步 | $0.75 \to 1.00$ | $v=(4.0,-2.0) \to (3.00,\, 0.00)$ | $v=(4.4,-1.6) \to (2.80,\, -0.20)$ |
| **终点误差** | $t = 1.00$ | **$0.0000$（零误差到达）** | **$\sqrt{(-0.2)^2+(-0.2)^2} = \sqrt{0.08} \approx 0.2828$** |

弯曲流在相同终点前提下，由于存在非零加速度 $x''(t) = (1.6, 1.6)$，4 步大步长欧拉离散产生 $0.2828$ 的偏靶误差；而直线流满足 $x''(t) \equiv 0$，任意步长划分下显式欧拉积分均无截断误差。

---

## 四、四代生成模型对比、NumPy 实现与工程注意点

### 4.1 四代深度生成范式横向对比

| 维度 | **VAE (2013)** | **GAN / WGAN-GP (2014/17)** | **DDPM (2020)** | **Flow Matching (2023+)** |
| :--- | :--- | :--- | :--- | :--- |
| **核心建模思路** | 潜变量变分推断与重构 | 生成器与判别器极小极大博弈 | 离散多步加噪与迭代去噪 | 连续向量场与直线 ODE 输运 |
| **优化目标** | ELBO（重构误差 + KL 散度） | JSD（WGAN 为 $W_1$ 距离） | 回归注入噪声 $\epsilon$ | 回归条件速度 $x_1 - x_0$ |
| **训练稳定性** | 高（单目标稳健收敛） | 偏低，易模式坍塌（WGAN-GP 改善） | 高（回归形式稳定） | 高（无需复杂噪声调度表） |
| **采样步数** | 1 步前向 | 1 步前向 | 较高（$50 \sim 1000$ 步） | 较少（$10 \sim 20$ 步，蒸馏 $1 \sim 4$ 步） |
| **生成质量与覆盖度** | 细节偏平滑、全模式覆盖 | 样本锐利、易遗漏部分模式 | 细节丰富且分布覆盖完整 | 高画质、构图与文本遵循能力强 |
| **典型应用与代表** | SD / Flux 潜空间编解码器 | StyleGAN2/3、超分重建 | SD 1.5、SDXL | SD3、Flux.1、Sora |

### 4.2 纯 NumPy 实现与实验验证

运行 [lab10_gan_flow_matching.py](../../code_labs/lab10_gan_flow_matching.py) 中的 `part2_flow_matching_2d_mlp()`，纯 NumPy 手写了一个 3 层 `tanh` 激活的 MLP（结构为 $3 \to 64 \to 64 \to 2$，输入拼接坐标 $(x_1, x_2)$ 与时间 $t$，输出二维速度向量），配合手写反向传播与 Adam 优化器训练 700 步。

```python
xt = (1.0 - t) * x0 + t * x1                                # 直线插值
target_v = x1 - x0                                          # 恒定目标速度
pred_v, _ = forward(np.hstack([xt, t]))                     # 速度场前向
# 10 步显式欧拉 ODE 积分 (t: 0 -> 1, dt = 0.1)
for k in range(10):
    v_pred, _ = forward(np.hstack([x_curr, np.full((n_eval, 1), k * 0.1)]))
    x_curr = x_curr + 0.1 * v_pred
```

在 600 个标准高斯噪声采样点上仅执行 **10 步显式欧拉法**（$\Delta t = 0.1$），实测结果如下：样本到 2D 四簇目标分布最近簇中心的平均距离从初始 `1.9904` 下降至 `0.4189`（缩减 `79.0%`），`96.2%` 的生成点落入半径 $1.0$ 内的目标簇区域，四个目标簇命中计数为 `[125, 125, 167, 183]`，均匀覆盖全部四个模式而无模式坍塌。

### 4.3 工程实战注意点

1. **为什么 1-Rectified Flow 的 ODE 轨迹仍存在轻微弯曲（Reflow 矫正）**：
   由 2.3 节可知，独立随机配对 $(x_0, x_1)$ 产生的直线段会在半路交叉，而神经网络拟合出的边缘速度场 $u_t(x)$ 在交点处取期望平均，导致真实 ODE 轨迹在交叉区域出现局部弯曲（因此仍需 $10 \sim 20$ 步采样）。**Reflow（重流矫正）** 通过用第一轮训练好的模型积分生成大量确定性配对 $(x_0^{\text{gen}}, x_1^{\text{gen}})$，由于 ODE 轨迹在相同初值下不会交叉，用这批无交叉新配对进行第二轮直线插值训练，可进一步拉直轨迹，支持 $1 \sim 4$ 步极少步数生成。
2. **SD3 / Flux 的多范式融合架构**：
   Flow Matching 并没有取代 VAE，而是与其协同工作：现代文生图系统先利用 **VAE** 将高分辨率像素图像压缩至低维潜空间，再由 **MMDiT（多模态 Diffusion Transformer）** 拟合潜空间速度场 $v_\theta$，最后经 **Rectified Flow** 在约 20 步内完成潜变量去噪并交由 VAE 解码。
3. **Logit-Normal 时间采样权重策略**：
   训练中若简单采用均匀采样 $t \sim U[0, 1]$，在靠近两端（$t \approx 0$ 或 $t \approx 1$）的区域速度估计相对容易，而分布交叉最密集的中间时刻（$t \approx 0.5$）学习难度最高。SD3 论文通过引入 **Logit-Normal 分布**对时间 $t$ 进行重采样，将更多训练算力分配到中间时段，显著提升了复杂构图与文本渲染的准确率。

---

## 五、课后练习与延伸阅读

### 练习 1：CFM 目标与损失手算（计算题）
设起点 $x_0 = (0, 4)$，终点 $x_1 = (4, 0)$，时刻 $t = 0.5$，网络当前预测速度为 $v_\theta = (3.5, -4.5)$，计算插值点 $x_{0.5}$、条件目标速度 $u_t$ 与损失 $\mathcal{L}_{\mathrm{CFM}}$。

<details>
<summary>查看解答</summary>

1. 线性插值点：$x_{0.5} = 0.5(0, 4) + 0.5(4, 0) = (2.0,\, 2.0)$。
2. 目标速度：$u_t = x_1 - x_0 = (4.0,\, -4.0)$。
3. 误差向量：$v_\theta - u_t = (-0.5,\, -0.5)$，故 $\mathcal{L}_{\mathrm{CFM}} = (-0.5)^2 + (-0.5)^2 = 0.50$。

</details>

### 练习 2：二阶 Heun 求解器误差分析（计算题）
对 3.2 节演练 B 中的弯曲流 $v_{\text{弯}}(t) = (3.2 + 1.6t,\, -2.8 + 1.6t)$，若改用二阶 Heun 梯形法 $x_{t+\Delta t} = x_t + \Delta t \cdot \frac{v(t) + v(t+\Delta t)}{2}$ 执行 4 步积分（$\Delta t = 0.25$），终点误差是多少？

<details>
<summary>查看解答</summary>

终点误差严格为 **$0.0000$**。因为 $v_{\text{弯}}(t)$ 是关于时间 $t$ 的一次线性函数，Heun 法采用的梯形数值求积公式对一次多项式精确成立（积分余项正比于速度函数的二阶导数 $v''(t) \equiv 0$）。在工程实践中，面对具有微弱曲率的速度场，采用二阶 Heun 或高阶求解器（如 DPM-Solver++）能够在极少步数下显著压低离散误差。

</details>

### 练习 3：现代生态中的对抗损失融合（概念题）
既然 Flow Matching 已经解决了早期 GAN 的训练不稳定与模式坍塌问题，为何 SD3 与 Flux 生态中仍然广泛保留了 GAN 对抗损失？

<details>
<summary>查看解答</summary>

主要有两处工程用途：一是在潜空间 **VAE 解码器**训练阶段配合 PatchGAN 判别器损失，抑制纯像素 L1/L2 重构带来的高频纹理平滑模糊，保持发丝与皮肤等细节锐度；二是在 **1~4 步极速模型蒸馏**（如 FLUX.1-schnell）中，借用对抗蒸馏目标保证少步输出不退化为条件期望均值模糊。

</details>

### 练习 4：连续性方程散度分析（概念题）
假设某空间区域内速度场满足概率通量散度 $\nabla \cdot (p_t v_t) = -0.3$，根据连续性方程 $\partial_t p_t + \nabla \cdot (p_t v_t) = 0$，该处概率密度 $p_t(x)$ 是在增大还是减小？变化率是多少？

<details>
<summary>查看解答</summary>

由连续性方程移项得 $\frac{\partial p_t}{\partial t} = -\nabla \cdot (p_t v_t) = -(-0.3) = +0.3 > 0$。散度为负说明穿过该微元边界的净流出率为负（即概率通量正在向该区域净流入），因此局部概率密度正在**增大**，瞬时增长率为 $+0.3$。

</details>

### 延伸阅读
- **Flow Matching 原论文（ICLR 2023）**：[Flow Matching for Generative Modeling (arXiv:2210.02747)](https://arxiv.org/abs/2210.02747)
- **Lilian Weng 扩散综述**：[What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- **《动手学深度学习》与 Stanford CS231n**：[https://zh.d2l.ai/](https://zh.d2l.ai/) | [https://cs231n.github.io/](https://cs231n.github.io/)

---

> **导航**：[← 上一节：10.2 GAN 训练病灶与 WGAN](./10_2_GAN训练病灶与WGAN_梯度消失_模式坍塌与推土机距离直觉.md) | [返回专栏总目录](../../README.md) | [在线练习中心](../../docs_html/exercises.html) | [下一章：11.1 MDP 与贝尔曼方程 →](../11_强化学习与推理模型/11_1_马尔可夫决策过程MDP与贝尔曼方程_用递归思想规划未来.md)
