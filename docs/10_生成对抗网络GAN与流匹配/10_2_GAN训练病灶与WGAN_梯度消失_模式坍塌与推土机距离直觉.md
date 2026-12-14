> **导航**：[← 上一节：10.1 生成对抗网络 GAN](./10_1_生成对抗网络GAN_极小极大博弈与JS散度等价证明.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab10_gan_flow_matching.py`](../../code_labs/lab10_gan_flow_matching.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：10.3 从 DDPM 到 Flow Matching 流匹配 →](./10_3_从DDPM到FlowMatching流匹配_新一代文生图SD3与Flux的数学革命.md)

# 10.2 GAN 训练病灶与 WGAN：梯度消失、模式坍塌与推土机距离直觉

[10.1 节](./10_1_生成对抗网络GAN_极小极大博弈与JS散度等价证明.md) 证明了原始 GAN 在理想非参数条件下的全局最优等价于最小化真实分布与生成分布之间的 JS 散度。然而在实际训练高维图像生成模型时，原始 GAN 常出现判别器迅速饱和、生成器停止更新、生成样本丧失多样性或训练震荡发散等现象。

本文按以下主线展开：
1. 分析原始 GAN 的三类核心训练病灶：低维流形不重合引发的梯度消失、非饱和损失隐含反向 KL 导致的模式坍塌，以及同步博弈的鞍点震荡（$r_{k+1}^2=(1+\eta^2)r_k^2$ 数值验证）；
2. 引入**推土机距离（Wasserstein-1 / EMD）**，阐述联合分布 $\Pi(P_r, P_g)$ 的边缘分布约束，并用 $2\times 2$ 传输调度表及孤立点 $\delta_a,\delta_b$ 对比 $W_1$ 与 JSD 的梯度差异；
3. 解释 **Kantorovich-Rubinstein（KR）对偶定理**如何将最小传输代价转化为 1-Lipschitz 约束下的极大化问题，并对比权重裁剪、**WGAN-GP** 与**谱归一化（Spectral Normalization）**的数值实现与 2D/幂迭代演算。

---

## 一、原始 GAN 的三类训练病灶及数学证明

```mermaid
flowchart TD
    V["原始 GAN (隐式 JSD)"] --> B["流形不重叠 → JSD≡ln2 梯度归零 + 坍塌 + 震荡"]
    B --> NS["缓解: 非饱和损失 -ln D(G(z)) (隐含反向KL仍易坍塌)"]
    B --> W["改进: WGAN 推土机距离 W_1 (不重叠时梯度恒为1)"]
    W --> KR["KR 对偶: 去Sigmoid变Critic, 施加1-Lipschitz约束"]
    KR --> C["权重裁剪: 权重聚集于边界"]
    KR --> GP["WGAN-GP: λ(||∇_x̂ D(x̂)||_2 - 1)² 梯度惩罚"]
    KR --> SN["谱归一化 SN: W / σ_max(W) 逐层约束谱范数"]
```

### 1.1 病灶一：高维流形支撑集不重合导致梯度消失

自然图像分布通常嵌入在高维像素空间（例如 $64 \times 64 \times 3 = 12{,}288$ 维）的一个低维流形上，而生成器 $G(z)$ 将低维噪声（如 $100$ 维）映射至像素空间，其诱导分布 $p_g$ 同样被限制在维度至多为 $100$ 的低维流形上。高维空间中两个低维流形的交集在概率测度上几乎为零，即 $p_{\mathrm{data}}$ 与 $p_g$ 的支撑集通常完全分离。

回顾混合分布 $M = \frac{p_{\mathrm{data}}+p_g}{2}$ 与 $\mathrm{JSD}(p_{\mathrm{data}}\|p_g) = \frac{1}{2}D_{\mathrm{KL}}(p_{\mathrm{data}}\|M) + \frac{1}{2}D_{\mathrm{KL}}(p_g\|M)$（约定 $0\ln 0=0$）。当支撑集互不相交时，在 $p_{\mathrm{data}}(x)>0$ 处有 $p_g(x)=0 \implies M(x)=\frac{1}{2}p_{\mathrm{data}}(x)$，在 $p_g(x)>0$ 处有 $p_{\mathrm{data}}(x)=0 \implies M(x)=\frac{1}{2}p_g(x)$。积分立即得到：

$$D_{\mathrm{KL}}(p_{\mathrm{data}}\|M) = \ln 2, \qquad D_{\mathrm{KL}}(p_g\|M) = \ln 2 \implies \mathrm{JSD}(p_{\mathrm{data}}\|p_g) \equiv \mathbf{\ln 2} \approx 0.6931$$

以单点退化分布 $\delta_a$ 与 $\delta_b$ 为例：

$$\mathrm{JSD}(\delta_a\|\delta_b)=\begin{cases}0,&b=a\\ \ln 2,&b\ne a\end{cases} \implies \frac{\partial}{\partial b}\mathrm{JSD}(\delta_a\|\delta_b)=\mathbf{0}\quad (\forall\,b\ne a)$$

只要分布之间未发生重叠，无论相距多远，JS 散度恒为常数 $\ln 2$，其对生成参数 $b$ 的导数严格为 $0$，生成器梯度消失。

### 1.2 病灶二：非饱和损失的初期梯度改善与反向 KL 模式坍塌隐患

为缓解初期 $D(G(z)) \approx 0$ 时的饱和梯度，Goodfellow 提出了**非饱和损失** $\mathcal{L}_{\mathrm{non\text{-}sat}}=-\ln D(G(z))$ 替代原始饱和损失 $\mathcal{L}_{\mathrm{sat}}=\ln(1-D(G(z)))$。设 Sigmoid 前输出 logit 为 $s$，即 $D(G(z))=\sigma(s)=\frac{1}{1+e^{-s}}$，结合 $\sigma'(s)=\sigma(s)(1-\sigma(s))$ 求导：

$$\frac{\partial \mathcal{L}_{\mathrm{sat}}}{\partial s} = \frac{-\sigma'(s)}{1-\sigma(s)} = \mathbf{-\sigma(s)}, \qquad \frac{\partial \mathcal{L}_{\mathrm{non\text{-}sat}}}{\partial s} = -\frac{\sigma'(s)}{\sigma(s)} = \mathbf{-(1-\sigma(s))}$$

当训练初期判别器输出 $D(G(z))=\sigma(s)=0.01$ 时，原始饱和梯度仅为 $-0.01$，非饱和梯度则达到 $-0.99$（放大 $99$ 倍）。

然而，Arjovsky 等人证明在最优判别器 $D^*_G$ 下最小化 $-\ln D^*_G(G(z))$ 等价于最小化：

$$D_{\mathrm{KL}}(p_g\|p_{\mathrm{data}}) - 2\,\mathrm{JSD}(p_{\mathrm{data}}\|p_g)$$

第一项为**反向 KL 散度（Reverse KL）** $\int p_g(x) \ln\frac{p_g(x)}{p_{\mathrm{data}}(x)}\,dx$，其性质与正向 KL 截然相反：
- **正向 KL $D_{\mathrm{KL}}(p_{\mathrm{data}}\|p_g)$（覆盖性 Mode-Covering）**：若在 $p_{\mathrm{data}}(x) > 0$ 的区域令 $p_g(x) \to 0$，积分项 $\ln\frac{p_{\mathrm{data}}}{p_g} \to +\infty$ 会产生无穷惩罚，因此迫使模型覆盖所有真实模式；
- **反向 KL $D_{\mathrm{KL}}(p_g\|p_{\mathrm{data}})$（寻峰性 Mode-Seeking）**：由于 $p_g(x)$ 位于乘子位置，若生成分布放弃某一个真实模式（令该区域 $p_g(x)=0$），该处惩罚为 $0$；相反若 $p_g(x)$ 覆盖了 $p_{\mathrm{data}}(x) \approx 0$ 的低概率过渡区，分母趋零会触发巨大惩罚。

因此，非饱和损失虽然在初期提高了梯度幅值，但理论目标天生倾向于忽略部分真实模式而集中生成少数高分样本，即引发**模式坍塌（Mode Collapse）**——无论噪声 $z$ 如何变化，$G$ 均映射到少数固定模态；若 $G$ 在某阶段更新过快，博弈也会退化为 $\max_D \min_G$，使 $G$ 坍缩至当前固定 $D$ 的单一极大值点 $x^* = \arg\max_x D(x)$。此外，当流形完全分离时，$D$ 在 $p_g$ 局部区域仍可能给出平坦的负常数 logit，仍无法根除梯度消失。

### 1.3 病灶三：零和博弈的鞍点震荡

极小极大博弈的均衡点是参数空间中的**鞍点（Saddle Point）**而非极小值点。考虑最简双线性零和博弈 $\min_x\max_y V(x,y)=xy$（唯一均衡点为 $(0,0)$），执行同步梯度更新 $x_{k+1}=x_k-\eta y_k$，$y_{k+1}=y_k+\eta x_k$。计算迭代后到原点的距离平方：

$$r_{k+1}^2 = (x_k-\eta y_k)^2+(y_k+\eta x_k)^2 = (x_k^2-2\eta x_k y_k+\eta^2 y_k^2)+(y_k^2+2\eta x_k y_k+\eta^2 x_k^2) = \mathbf{(1+\eta^2)\,r_k^2}$$

只要步长 $\eta > 0$，必有 $1+\eta^2 > 1$。例如取 $(x_0, y_0)=(1,0)$、$\eta=0.2$，$r^2$ 依次增长为 $1.04 \to 1.0816 \to 1.1249$，第 $50$ 步增至 $7.11$，轨迹沿螺旋线向外发散而非收敛至均衡点。

---

## 二、WGAN 推土机距离、KR 对偶与 Lipschitz 约束

### 2.1 Wasserstein-1 距离与联合耦合矩阵 $\Pi(P_r, P_g)$

2017 年 Arjovsky 等人提出 **WGAN（Wasserstein GAN）**，采用**推土机距离（Wasserstein-1 Distance / Earth-Mover's Distance, EMD）**替代 JS 散度度量分布差异：

$$W_1(P_r, P_g) = \inf_{\gamma\in\Pi(P_r, P_g)} \mathbb{E}_{(x,y)\sim\gamma}\big[\|x-y\|\big]$$

将概率分布 $P_g$ 与 $P_r$ 视为总质量均为 $1$ 的质量分布，将 $P_g$ 重塑为 $P_r$ 所需的“质量 $\times$ 搬运距离”最小总代价即为 $W_1(P_r, P_g)$。其中 $\Pi(P_r, P_g)$ 表示所有以 $P_r$ 和 $P_g$ 为边缘分布的联合概率分布 $\gamma(x, y)$ 的集合，合法传输方案 $\gamma$ 必须满足三条边缘约束：
1. **非负性**：$\gamma(x,y) \ge 0$；
2. **源分布边缘约束**：$\sum_x \gamma(x,y) = P_g(y)$（位置 $y$ 发出的总质量等于 $P_g(y)$）；
3. **目标分布边缘约束**：$\sum_y \gamma(x,y) = P_r(x)$（位置 $x$ 接收的总质量等于 $P_r(x)$）。

**2×2 离散传输调度表算例**：设一维数轴上源分布 $P_g$ 在 $y_1=0, y_2=2$ 处的质量分别为 $0.6, 0.4$；目标分布 $P_r$ 在 $x_1=1, x_2=4$ 处的质量分别为 $0.5, 0.5$。对比两种合法调度方案：
- **方案 A（顺序就近传输）**：$y_1=0$ 向 $x_1=1$ 传输 $0.5$（距离 $1$）、向 $x_2=4$ 传输 $0.1$（距离 $4$）；$y_2=2$ 向 $x_2=4$ 传输 $0.4$（距离 $2$）。校验边缘和：$y$ 侧 $0.5+0.1=0.6,\; 0.4=0.4$；$x$ 侧 $0.5=0.5,\; 0.1+0.4=0.5$。总代价 $=0.5(1)+0.1(4)+0.4(2)=\mathbf{1.7}$。
- **方案 B（交叉传输）**：$y_1=0$ 向 $x_1=1$ 传输 $0.1$、向 $x_2=4$ 传输 $0.5$；$y_2=2$ 向 $x_1=1$ 传输 $0.4$（距离 $1$）。总代价 $=0.1(1)+0.5(4)+0.4(1)=\mathbf{2.5} > 1.7$。

因此最优传输最小代价为 $W_1(P_r, P_g) = \mathbf{1.7}$。

### 2.2 单点分布 $\delta_a,\delta_b$ 对比：$W_1$ 与 JSD 的梯度行为

对于单点分布 $\delta_a$ 与 $\delta_b$，唯一合法耦合是将 $b$ 处单位质量搬运至 $a$，故：

$$W_1(\delta_a,\delta_b) = \mathbf{|a - b|} \quad \Longrightarrow \quad \frac{\partial W_1(\delta_a,\delta_b)}{\partial b} = \mathrm{sign}(b-a) = \pm \mathbf{1} \quad (\forall\,b\ne a)$$

设 $a=0$，随 $b$ 趋近 $0$ 时两种距离及导数对比如下：

| 生成点 $b$ | $\mathrm{JSD}(\delta_0\|\delta_b)$ | $\partial\mathrm{JSD}/\partial b$ | $W_1(\delta_0,\delta_b)=|b|$ | $\partial W_1/\partial b$ |
| :---: | :---: | :---: | :---: | :---: |
| $10.0$ | $0.6931$ ($\ln 2$) | **$0$（梯度消失）** | $10.0$ | **$+1$** |
| $1.0$ | $0.6931$ ($\ln 2$) | **$0$（梯度消失）** | $1.0$ | **$+1$** |
| $0.01$ | $0.6931$ ($\ln 2$) | **$0$（梯度消失）** | $0.01$ | **$+1$** |
| $0.0$ | $0.0000$ | 不连续跳变 | $0.00$ | 最优点 |

可见，即使两个分布的支撑集完全没有重叠，$W_1$ 仍保持连续可微（几乎处处），并始终向生成器提供幅度恒定为 $1$ 的指向梯度。

### 2.3 KR 对偶定理与 Critic 的 1-Lipschitz 约束

在高维连续空间中直接枚举所有联合分布 $\gamma \in \Pi(P_r, P_g)$ 求解下确界 $\inf_\gamma$ 属于无限维线性规划，计算上不可行。**Kantorovich-Rubinstein（KR）对偶定理**给出了等价的对偶表示：

$$W_1(P_r, P_g) = \sup_{\|f\|_L\le 1}\Big(\mathbb{E}_{x\sim P_r}[f(x)] - \mathbb{E}_{y\sim P_g}[f(y)]\Big)$$

其中 $\|f\|_L \le 1$ 表示函数 $f$ 满足 **1-Lipschitz 连续条件**：对任意两点 $x_1, x_2$ 均有 $|f(x_1) - f(x_2)| \le \|x_1 - x_2\|_2$（若 $f$ 可微，等价于梯度范数 $\|\nabla_x f(x)\|_2 \le 1$）。对偶关系来自对任意合法耦合 $\gamma$ 均有：

$$\mathbb{E}_{P_r}[f(x)] - \mathbb{E}_{P_g}[f(y)] = \mathbb{E}_{(x,y)\sim\gamma}[f(x)-f(y)] \le \mathbb{E}_{(x,y)\sim\gamma}[\|x-y\|_2]$$

因此左侧差值永远以右侧最小搬运代价为上界，且强对偶性保证两者极值相等。以上述 $2\times 2$ 算例和单点分布验证：取满足 1-Lipschitz 的线性函数 $f(x)=x$，在 $2\times 2$ 算例中 $\mathbb{E}_{P_r}[x]-\mathbb{E}_{P_g}[y] = (0.5\times 1 + 0.5\times 4) - (0.6\times 0 + 0.4\times 2) = 2.5 - 0.8 = \mathbf{1.7} = W_1$；在 $\delta_a,\delta_b$（$a>b$）中 $\mathbb{E}_{\delta_a}[x]-\mathbb{E}_{\delta_b}[x]=a-b=|a-b|=W_1$。

据此，WGAN 对原始 GAN 做出三项结构调整：
1. 移除判别器输出层的 Sigmoid 激活函数（此时网络输出无界实数标量分值，改称 **评论家 Critic** $D_w$）；
2. 移除损失函数中的对数 $\ln$ 运算；
3. 对 Critic $D_w$ 施加 **1-Lipschitz 约束**，防止目标差值无限放大。

---

## 三、1-Lipschitz 约束的三种工程实现与演算

### 3.1 权重裁剪（Weight Clipping）与 WGAN-GP

1. **权重裁剪（初代 WGAN，已较少使用）**：每次梯度更新后将 Critic 权重硬截断至 $[-c, c]$（如 $[-0.01, 0.01]$）。该方法易导致参数聚集于 $\pm c$ 边界，严重限制网络非线性表达能力，若 $c$ 取值不当还易引发梯度消失或爆炸。
2. **梯度惩罚（WGAN-GP, Gulrajani et al., 2017）**：利用“最优 Critic 在真假样本最优耦合连线上梯度范数几乎处处等于 $1$”的理论性质，沿真样本 $x$ 与假样本 $\tilde{x}$ 随机线性插值 $\hat{x}=\epsilon x+(1-\epsilon)\tilde{x}$（$\epsilon\sim U[0,1]$），添加双边软惩罚项（常取 $\lambda=10$）：
   $$\mathcal{L}_{\mathrm{Critic}}^{\mathrm{WGAN\text{-}GP}} = \underbrace{\mathbb{E}_{\tilde{x}\sim p_g}[D(\tilde{x})]-\mathbb{E}_{x\sim p_{\mathrm{data}}}[D(x)]}_{\text{负 } W_1 \text{ 估计}} + \underbrace{\lambda\,\mathbb{E}_{\hat{x}}\!\Big[\big(\|\nabla_{\hat{x}}D(\hat{x})\|_2 - 1\big)^2\Big]}_{\text{1-Lipschitz 梯度惩罚 GP}}$$
   **2D 手算算例**：设真样本 $x=(2,0)$、假样本 $\tilde{x}=(0,2)$、$\epsilon=0.5$，得插值点 $\hat{x}=(1,1)$。若 Critic 在 $\hat{x}$ 处关于输入的梯度为 $(1.2, 1.6)$，则 $\|\nabla_{\hat{x}}D(\hat{x})\|_2=\sqrt{1.2^2+1.6^2}=\mathbf{2.0} > 1$，惩罚项为 $\mathrm{GP}=10(2.0-1.0)^2=\mathbf{10.0}$，通过反向二阶导将局部斜率拉回 $1$ 附近。

### 3.2 谱归一化（Spectral Normalization）与幂迭代演算

WGAN-GP 每步需计算输入梯度的二阶导，且仅约束了插值样本路径。**谱归一化（Spectral Normalization, SN, Miyato et al., 2018）**直接从权重矩阵谱范数出发，在全空间严格限制网络 Lipschitz 常数：

- **复合网络 Lipschitz 上界**：对于 $K$ 层网络 $D = f_K \circ \phi_{K-1} \circ \dots \circ f_1$，总 Lipschitz 常数满足 $\|D\|_L \le \prod_{k=1}^K \|f_k\|_L \cdot \|\phi_k\|_L$。常用激活函数 $\mathrm{ReLU}$ 与 $\mathrm{LeakyReLU}$ 本身满足 $1$-Lipschitz，因此只需使每层线性变换 $f_k(h) = W_k h + b_k$ 满足 $\|f_k\|_L \le 1$。
- **线性层的 Lipschitz 常数等于最大奇异值**：作差时偏置抵消 $\|f(h_1)-f(h_2)\|_2 = \|W(h_1-h_2)\|_2$，线性算子的最大拉伸倍率即权重矩阵的最大奇异值（谱范数）$\sigma_{\max}(W) = \max_{\|v\|_2=1}\|Wv\|_2$。前向计算时将权重除以谱范数：
  $$W_{\mathrm{SN}} = \frac{W}{\sigma_{\max}(W)}$$
  即可严格保证 $\|W_{\mathrm{SN}}\|_2 = 1$。
- **2×2 手算验证**：设权重 $W=\begin{pmatrix}3&0\\0&1\end{pmatrix}$，最大奇异值 $\sigma_{\max}(W)=3$。谱归一化后 $W_{\mathrm{SN}}=\begin{pmatrix}1&0\\0&1/3\end{pmatrix}$；对任意输入差 $\Delta h=(a,b)^T$，输出长度 $\sqrt{a^2+(b/3)^2} \le \sqrt{a^2+b^2}=\|\Delta h\|_2$，拉伸上界严格锁定为 $1$ 且保留方向比例结构。
- **幂迭代（Power Iteration）快速近似**：直接对大权重矩阵执行完整 SVD 分解计算开销过高。由于每次梯度步权重变化较小，工程上缓存一对单位向量 $(u, v)$，每步仅需执行 1 次幂迭代：
  $$\tilde{v}\leftarrow \frac{W^\top u}{\|W^\top u\|_2}, \qquad \tilde{u}\leftarrow \frac{W\tilde{v}}{\|W\tilde{v}\|_2}, \qquad \sigma_{\max}(W)\approx \tilde{u}^\top W\tilde{v}$$
  以 $W=\mathrm{diag}(3,1)$、初值 $u_0=(1/\sqrt{2},\,1/\sqrt{2})^T$ 为例演算 1 步：
  1. $W^\top u_0 = (3/\sqrt{2},\, 1/\sqrt{2})^T$，模长为 $\sqrt{5}$，单位化得 $\tilde{v}=(3/\sqrt{10},\,1/\sqrt{10})^T$；
  2. $W\tilde{v}=(9/\sqrt{10},\,1/\sqrt{10})^T$，模长为 $\sqrt{82/10}$，单位化得 $\tilde{u}=(9/\sqrt{82},\,1/\sqrt{82})^T$；
  3. 估计谱范数 $\tilde{u}^\top W\tilde{v} = \frac{82}{\sqrt{820}} = \sqrt{8.2} \approx \mathbf{2.8636}$，单步迭代即迅速逼近真值 $3.0$（第 2 步可达 $2.985$）。

| 1-Lipschitz 约束方案 | 核心原理 | 是否需二阶导 | 表达力与稳定性对比 | 常见应用 |
| :--- | :--- | :---: | :--- | :--- |
| **Weight Clipping** | 硬截断权重 $w \in [-c, c]$ | 否 | 差：权重聚集于边界、易欠拟合或梯度异常 | 初代 WGAN |
| **WGAN-GP** | 插值点梯度惩罚 $(\|\nabla_{\hat{x}}D\|_2-1)^2$ | **是** | 高：平滑逼近 $W_1$ | WGAN-GP、科研基线 |
| **Spectral Norm (SN)** | 逐层归一化 $W_{\mathrm{SN}} = W / \sigma_{\max}(W)$ | 否 | 高：低计算开销、全空间严格 $\le 1$-Lipschitz | SNGAN、BigGAN、PatchGAN |

### 3.3 四代 GAN 判别准则演进总览

| 代际方案 | 核心距离 / 损失函数 | 约束判别器方式 | 不重叠流形梯度 | 训练稳定性 |
| :--- | :--- | :--- | :---: | :--- |
| **原始 GAN (2014)** | $\mathrm{JSD}(P_r\|P_g)$（交叉熵） | Sigmoid 压入 $(0,1)$ | 无（恒为 $0$） | 差（易梯度消失） |
| **非饱和 GAN (2014)** | $-\ln D(G(z))$（含反向 KL） | Sigmoid 压入 $(0,1)$ | 仍可能局部平坦归零 | 中（易模式坍塌） |
| **WGAN (2017)** | $W_1(P_r,P_g)$（KR 对偶） | Weight Clipping 硬截断 | 恒有非零梯度指引 | 中（容量受限） |
| **WGAN-GP (2017)** | $W_1(P_r,P_g)$（KR 对偶） | 插值线梯度惩罚 GP | 恒有非零梯度指引 | 高（稳定性强） |
| **SNGAN / BigGAN (2018)** | 合页损失 / $W_1$ | 谱归一化 $W/\sigma_{\max}(W)$ | 梯度平滑可控 | 高（高分辨率常用） |

---

## 四、NumPy 实现与工程注意点

在 [`code_labs/lab10_gan_flow_matching.py`](../../code_labs/lab10_gan_flow_matching.py) 的 `part1_gan_jsd_and_wasserstein()`（1.2 节）中，在离散网格上构造两个互不重叠的均匀分布 $p=\mathrm{Uniform}[-0.2,0.2]$ 与 $q_\theta=\mathrm{Uniform}[\theta-0.2,\theta+0.2]$，测试 $\theta\in\{0.8,1.5,3.0,5.0,8.0\}$：

```python
jsd_d = js_div(p_disj, q_disj)                      # 恒等于 ln(2) ≈ 0.6931471806
w1_dist = float(np.sum(np.abs(cdf_p - cdf_q)) * dx) # 1D 精确推土机距离 = θ
assert abs(jsd_d - np.log(2.0)) < 1e-12
assert abs(w1_dist - theta) < 1e-3
```

实测控制台输出对齐结果：
- $\theta = 0.8$：`JSD = 0.6931471806`（与 $\ln 2$ 误差 `1.11e-16`），`W_1 = 0.8000`；
- $\theta = 3.0$：`JSD = 0.6931471806`，`W_1 = 3.0000`；
- $\theta = 8.0$：`JSD = 0.6931471806`，`W_1 = 8.0000`。

1D 网格实验利用一维 Wasserstein-1 精确积分公式 $W_1(p,q)=\int|F_p(x)-F_q(x)|\,dx$ 验证了：在不重叠区间内，JSD 始终锁死于常数 $\ln 2$（导数为 $0$），而 $W_1$ 严格随间距 $\theta$ 线性增长（导数恒为 $1$）。

**工程注意点**：
1. **WGAN-GP 的 Critic 禁用 BatchNorm**：BatchNorm 会引入批次内不同样本间的均值方差耦合，破坏单样本插值梯度 $\nabla_{\hat{x}}D(\hat{x})$ 的独立性；应替换为 LayerNorm、InstanceNorm 或改用谱归一化。
2. **Critic 与 Generator 更新比例**：WGAN 框架下常采用多次 Critic 更新配一次 Generator 更新（如 `5:1`），确保 Critic 充分逼近当前 $W_1$ 对偶下界后再回传生成梯度。
3. **损失曲线的可观测性**：WGAN 中负 Critic 损失直接对应 $W_1(P_r, P_g)$ 的近似估计，训练过程中该指标的平稳下降通常与生成样本质量改善呈正相关。

---

## 五、课后练习与延伸阅读

### 练习 1：推土机距离与梯度惩罚手算（计算题）
1. 设一维离散分布 $P$ 在 $0, 2$ 处各有质量 $0.5$，$Q$ 在 $3, 5$ 处各有质量 $0.5$，求 $W_1(P,Q)$ 并利用 KR 对偶取 $f(x)=x$ 验算；
2. 设 WGAN-GP 超参数 $\lambda=10$，若 Critic 在两处插值点上的输入梯度分别为 $(0.6, 0.8)$ 与 $(1.5, 2.0)$，对应的梯度惩罚值各是多少？

<details>
<summary>查看解答</summary>

1. 顺序搬运方案 $0\to 3$（质量 $0.5$，距离 $3$）与 $2\to 5$（质量 $0.5$，距离 $3$）总功最小，得 $W_1(P,Q)=0.5\times 3+0.5\times 3=\mathbf{3.0}$。取满足 1-Lipschitz 的线性函数 $f(x)=x$，对偶期望差为 $\mathbb{E}_Q[x]-\mathbb{E}_P[x]=(0.5\times 3 + 0.5\times 5)-(0.5\times 0 + 0.5\times 2)=4.0-1.0=\mathbf{3.0}$，两者一致。
2. 第一点梯度范数 $\|(0.6, 0.8)\|_2=\sqrt{0.36+0.64}=1.0$，得 $\mathrm{GP}=10(1.0-1)^2=\mathbf{0.0}$；第二点梯度范数 $\|(1.5, 2.0)\|_2=\sqrt{2.25+4.0}=2.5$，得 $\mathrm{GP}=10(2.5-1)^2=\mathbf{22.5}$。

</details>

### 练习 2：WGAN-GP 双边梯度惩罚的依据（概念题）
1-Lipschitz 条件仅要求 $\|\nabla D\|_2 \le 1$，为什么 WGAN-GP 的惩罚项写成双边平方 $(\|\nabla D\|_2-1)^2$ 而非单边惩罚 $\max(0, \|\nabla D\|_2-1)^2$？

<details>
<summary>查看解答</summary>

理论分析证明，在真实分布与生成分布之间的最优耦合连线上，最优 Critic 的梯度范数几乎处处严格等于 $1$。采用双边惩罚 $(\|\nabla D\|_2-1)^2$ 将梯度范数锚定在 $1$ 附近，可避免判别器在局部区域梯度范数坍缩趋近于 $0$，从而为生成器提供幅值稳定的反向传播信号。

</details>

### 练习 3：模式坍塌时学习率调整误区（分析题）
在 GAN 训练中发生严重模式坍塌时，为什么一味调小判别器学习率反而可能使坍塌加剧？

<details>
<summary>查看解答</summary>

当判别器学习率过小导致无法及时跟踪生成分布变化时，博弈动态进一步偏离 $\min_G\max_D$ 而退化为近似固定判别器下的 $\max_D\min_G$。生成器面对更新滞后的判别器，更容易将所有噪声输入集中映射到当前判别器打分最高的少数局部极大点上，使模式坍塌现象恶化。

</details>

### 练习 4：谱归一化权重与网络上界手算（计算题）
已知某线性层权重为 $W=\begin{pmatrix}4&0\\0&-2\end{pmatrix}$、偏置 $b=(100,-50)^T$，计算谱归一化后的权重矩阵 $W_{\mathrm{SN}}$；若由两层相同的谱归一化线性层中间串联一个 $\mathrm{ReLU}$ 激活函数构成网络，整个网络的 Lipschitz 常数上界是多少？

<details>
<summary>查看解答</summary>

1. 对角矩阵的奇异值为各对角元素绝对值，即 $4$ 与 $2$，因此最大奇异值 $\sigma_{\max}(W)=4$。偏置项在作差 $\|f(h_1)-f(h_2)\|_2$ 时相互抵消，不影响 Lipschitz 常数，得：
   $$W_{\mathrm{SN}}=\frac{W}{4}=\begin{pmatrix}1&0\\0&-0.5\end{pmatrix}$$
2. 每层谱归一化线性层的 Lipschitz 常数为 $1$，$\mathrm{ReLU}$ 激活函数也是 $1$-Lipschitz，由复合函数乘积上界法则，整个网络的 Lipschitz 常数上界为 $1\times 1\times 1=\mathbf{1}$。

</details>

### 延伸阅读
- Lilian Weng 深度推导（Wasserstein 距离、KR 对偶与 WGAN-GP）：[From GAN to WGAN](https://lilianweng.github.io/posts/2017-08-20-gan/)
- 《动手学深度学习》在线中文教材（归一化与对抗训练）：[Dive into Deep Learning (zh.d2l.ai)](https://zh.d2l.ai/)
- Stanford CS231n 课程讲义（GAN 演进脉络）：[CS231n Course Notes](https://cs231n.github.io/)

---

> **导航**：[← 上一节：10.1 生成对抗网络 GAN](./10_1_生成对抗网络GAN_极小极大博弈与JS散度等价证明.md) | [返回专栏总目录](../../README.md) | [在线练习中心](../../docs_html/exercises.html) | [下一节：10.3 从 DDPM 到 Flow Matching 流匹配 →](./10_3_从DDPM到FlowMatching流匹配_新一代文生图SD3与Flux的数学革命.md)
