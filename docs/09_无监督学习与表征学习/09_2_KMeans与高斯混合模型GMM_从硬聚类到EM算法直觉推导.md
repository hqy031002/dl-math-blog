> **导航**：[← 上一节：09.1 主成分分析 PCA](./09_1_主成分分析PCA_方差最大化与特征值分解的几何魔法.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab09_pca_kmeans_vae_clip.py`](../../code_labs/lab09_pca_kmeans_vae_clip.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：09.3 变分自编码器 VAE 与重参数化技巧 →](./09_3_变分自编码器VAE与重参数化技巧_把潜空间变成连续画布.md)

# 09.2 K-Means 与高斯混合模型（GMM）：从硬聚类到 EM 算法直觉推导

上一节的 PCA 用于无标签数据的线性降维；在实际无监督任务中，另一类基础问题是**聚类（Clustering）**：给定一组不含类别标签的观测样本，依据样本在特征空间中的分布密度与距离关系将其划分为若干语义或统计簇。

本文按以下主线展开：
1. 给出 K-Means 目标函数 SSE，利用坐标下降法严格证明其单调不增与有限步收敛性；
2. 说明 K-Means++ 初始化、肘部法则选 $K$，以及硬划分与各向同性球形簇假设的局限；
3. 从离散隐变量全概率公式导出高斯混合模型（GMM），利用 **Jensen 不等式**（基于 $\ln x$ 严格凹函数几何性质）构造变分下界并零跳步推导出 EM 算法 E 步与 M 步更新式；
4. 手算 3 个一维数据点的一轮完整 EM 迭代，并与 NumPy 向量化代码核对。

---

## 一、问题引入与几何演化

给定 $n$ 个 $d$ 维无标签样本 $\{\mathbf{x}_1,\dots,\mathbf{x}_n\} \subset \mathbb{R}^d$，K-Means 旨在将样本划分为 $K$ 个互不相交的簇，并用 $K$ 个质心向量 $\boldsymbol{\mu}_1,\dots,\boldsymbol{\mu}_K$ 代表各个簇的中心位置。算法通过两步交替执行完成划分：
1. **分配步（Assignment）**：固定当前质心位置，依据欧氏距离将每个样本指派给距其最近的质心（在几何上构成以质心为生成元的 **Voronoi 图划分**）；
2. **更新步（Update）**：固定样本簇归属，将每个簇的质心更新为该簇内所有样本的几何均值。

![KMeans聚类动态演化](../../assets/gifs/09_kmeans_em_cluster.gif)

上图展示了二维平面上聚类的迭代轨迹：每轮迭代先依据当前质心更新分界超平面（虚线为相邻质心连线的中垂线），再将质心移动至所辖样本的重心，直至所有样本的簇归属不再发生变化。

整体交替优化流程如下：

```mermaid
flowchart LR
    INIT["初始化 K 个质心 (K-Means++)"] --> E["分配步: c_i = argmin ||x_i - μ_k||²"]
    E --> M["更新步: μ_k = 簇内均值"]
    M -->|"分配变化"| E
    M -->|"静止→收敛"| DONE["硬聚类结果 (SSE 局部极小)"]
```

---

## 二、K-Means 目标函数、收敛证明与工程实战

### 2.1 目标函数 SSE 与两步交替收敛证明

K-Means 需要联合优化两组变量：离散簇分配标签 $c = (c_1,\dots,c_n)$（其中 $c_i \in \{1,\dots,K\}$）以及连续质心坐标 $\boldsymbol{\mu} = (\boldsymbol{\mu}_1,\dots,\boldsymbol{\mu}_K)$。目标函数定义为**簇内平方和（Sum of Squared Errors, SSE）**：

$$J(c, \boldsymbol{\mu}) = \sum_{i=1}^n \left\|\mathbf{x}_i - \boldsymbol{\mu}_{c_i}\right\|_2^2 = \sum_{k=1}^K \sum_{i:\, c_i = k} \left\|\mathbf{x}_i - \boldsymbol{\mu}_k\right\|_2^2$$

上式左右两边只是求和顺序不同：左式按样本索引 $i=1,\dots,n$ 累加各自所属质心的距离平方，右式先按簇编号 $k=1,\dots,K$ 分组再求和。

由于 $c_i$ 为离散变量，无法对 $(c, \boldsymbol{\mu})$ 直接联合求导。K-Means 采用**坐标下降法（Coordinate Descent）**交替固定其中一组变量并求另一组变量的最优解，从而保证每轮迭代后目标函数 $J$ 单调不增，并在有限步内收敛：

1. **分配步单调性（固定 $\boldsymbol{\mu}^{(t-1)}$，更新 $c^{(t)}$）**：
   当所有质心固定时，总误差分解为 $n$ 个相互独立的样本项，令每个样本选择距离平方最小的质心即可全局最小化当前步的 $J$：

   $$c_i^{(t)} = \arg\min_{k \in \{1,\dots,K\}} \left\|\mathbf{x}_i - \boldsymbol{\mu}_k^{(t-1)}\right\|_2^2$$

   由于新选择不劣于上一轮分配 $c_i^{(t-1)}$，对所有 $i$ 求和必然满足：

   $$J(c^{(t)}, \boldsymbol{\mu}^{(t-1)}) \le J(c^{(t-1)}, \boldsymbol{\mu}^{(t-1)})$$

2. **更新步单调性（固定 $c^{(t)}$，更新 $\boldsymbol{\mu}^{(t)}$）**：
   设第 $k$ 个簇包含的样本下标集合为 $C_k = \{i : c_i^{(t)} = k\}$，样本数为 $|C_k|$。此时 $K$ 个簇的误差项彼此解耦，第 $k$ 个簇的误差为关于 $\boldsymbol{\mu}_k$ 的二次函数：

   $$f(\boldsymbol{\mu}_k) = \sum_{i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2 = \sum_{i \in C_k} \sum_{j=1}^d (x_{ij} - \mu_{kj})^2$$

   对第 $j$ 维分量 $\mu_{kj}$ 求偏导并令其为零：

   $$\frac{\partial f}{\partial \mu_{kj}} = \sum_{i \in C_k} 2(x_{ij} - \mu_{kj})(-1) = -2 \sum_{i \in C_k} x_{ij} + 2|C_k|\mu_{kj} = 0 \implies \mu_{kj}^{(t)} = \frac{1}{|C_k|}\sum_{i \in C_k} x_{ij}$$

   写成向量形式即为簇内算术均值：

   $$\boldsymbol{\mu}_k^{(t)} = \frac{1}{|C_k|} \sum_{i \in C_k} \mathbf{x}_i$$

   检验二阶偏导 $\frac{\partial^2 f}{\partial \mu_{kj}^2} = 2|C_k| > 0$（假设 $|C_k| > 0$），可知 $f(\boldsymbol{\mu}_k)$ 为严格凸二次函数，算术均值是其**唯一全局极小点**，故必有：

   $$J(c^{(t)}, \boldsymbol{\mu}^{(t)}) \le J(c^{(t)}, \boldsymbol{\mu}^{(t-1)})$$

3. **有限步收敛性证明**：
   首先，平方和目标具有下界 $J(c, \boldsymbol{\mu}) \ge 0$；其次，$n$ 个样本分配到 $K$ 个簇的划分方案总数至多为 $K^n$（有限状态集）。若约定当样本到多个质心距离相等时保持原分配（或取最小簇编号），则每次划分发生变化时 SSE 必定严格下降，不会重访历史划分方案。有下界的单调下降序列且状态空间有限，因此算法必定在有限步内停机。

> **注意事项**：
> 1. $J(c, \boldsymbol{\mu})$ 关于 $(c, \boldsymbol{\mu})$ 联合**非凸**，因此有限步收敛仅保证达到局部极小点，最终聚类质量高度依赖初始质心位置；
> 2. 若某次迭代中出现空簇（$|C_k|=0$），直接计算均值会引发除以零异常，工程实现中需保留旧质心或从当前重构误差最大的样本中重新采样填充。

### 2.2 K-Means++ 初始化与肘部法则

为降低随机初始化陷入劣质局部极小值的风险，以及在无先验知识时选择簇数 $K$，工程中通常配合以下两项方法：

- **K-Means++ 初始化**：
  纯随机抽取 $K$ 个初始质心容易使多个中心落入同一高密度区域。K-Means++ 通过距离平方加权采样分散初始点：
  1. 从样本集中均匀随机选取第 1 个中心 $\boldsymbol{\mu}_1$；
  2. 对每个样本计算其到**最近已有中心**的欧氏距离平方 $D(\mathbf{x}_i)^2 = \min_{1\le m \le r}\|\mathbf{x}_i - \boldsymbol{\mu}_m\|_2^2$；
  3. 按概率 $P(\mathbf{x}_i) = \frac{D(\mathbf{x}_i)^2}{\sum_{j=1}^n D(\mathbf{x}_j)^2}$ 抽取下一个中心，重复至选满 $K$ 个中心。
- **肘部法则（Elbow Method）**：
  SSE 随 $K$ 增大单调递减，当 $K=n$ 时每个样本自成一簇，SSE 降为 $0$，因此不能以 SSE 最小作为选 $K$ 标准。实际做法是绘制 $K=1,2,\dots$ 对应的 SSE 曲线：在达到真实簇数前，新增质心能切分混合簇使 SSE 显著下降；超过真实簇数后，新增质心仅将同一簇一分为二，边际收益骤减。曲线斜率发生明显转折的拐点即为候选最优 $K$，工程中常辅以轮廓系数（Silhouette Score）交叉确认。

### 2.3 硬划分与球形簇假设的局限

K-Means 存在两项结构性约束：
1. **硬划分（Hard Assignment）丢失边界置信度**：对于处于两簇交界处、到两个质心距离相近的样本（如距簇 1 为 $2.01$、距簇 2 为 $2.00$），K-Means 给出非 $0$ 即 $1$ 的归属标签，无法量化后验归属概率；
2. **各向同性欧氏距离约束（球形等方差假设）**：欧氏距离 $\|\mathbf{x}-\boldsymbol{\mu}_k\|_2$ 对各个坐标轴方向权重相同，相邻簇的决策边界必为质心连线的垂直平分面。当数据包含不同尺度大小的簇，或呈斜向拉伸的椭球分布时，K-Means 的直线分割会错误切分长轴簇。

---

## 三、高斯混合模型（GMM）与 EM 算法推导

为支持软概率归属并拟合不同尺度、不同方向的椭球簇，引入概率生成模型——**高斯混合模型（Gaussian Mixture Model, GMM）**。

### 3.1 生成过程与边际对数似然的求解难点

以一维情形为例（高维只需将标量方差 $\sigma_k^2$ 替换为协方差矩阵 $\Sigma_k$），回顾一维高斯概率密度函数：

$$\mathcal{N}(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

其中 $\frac{(x-\mu)^2}{\sigma^2}$ 度量了以标准差 $\sigma$ 为尺度的归一化距离（高维马氏距离 $(\mathbf{x}-\boldsymbol{\mu}_k)^T \Sigma_k^{-1} (\mathbf{x}-\boldsymbol{\mu}_k)$ 可刻画任意方向和长短轴的椭球等高面），前置因子 $\frac{1}{\sqrt{2\pi\sigma^2}}$ 为密度积分等于 $1$ 的归一化常数。

GMM 设参数集为 $\theta = \{(\pi_k, \mu_k, \sigma_k^2)\}_{k=1}^K$，假设每个观测样本 $x_i$ 由以下两步随机过程产生：
1. 从多项分布 $\mathrm{Categorical}(\pi_1,\dots,\pi_K)$ 抽取离散隐变量 $z_i \in \{1,\dots,K\}$，满足 $P(z_i=k) = \pi_k \ge 0$ 且 $\sum_{k=1}^K \pi_k = 1$；
2. 给定隐变量 $z_i = k$，从第 $k$ 个高斯分量 $\mathcal{N}(x_i \mid \mu_k, \sigma_k^2)$ 采样出观测值 $x_i$。

由于隐变量 $z_i$ 不可观测，根据**全概率公式**对 $z_i$ 所有取值边缘化，得到观测样本的边际概率密度：

$$p(x_i \mid \theta) = \sum_{k=1}^K P(z_i = k)\, p(x_i \mid z_i = k, \theta) = \sum_{k=1}^K \pi_k \,\mathcal{N}(x_i \mid \mu_k, \sigma_k^2)$$

假设 $n$ 个样本独立同分布，总观测对数似然函数为：

$$\ell(\theta) = \sum_{i=1}^n \ln p(x_i \mid \theta) = \sum_{i=1}^n \ln \left( \sum_{k=1}^K \pi_k \,\mathcal{N}(x_i \mid \mu_k, \sigma_k^2) \right)$$

**求解难点**：单高斯模型（$K=1$）中 $\ln$ 与 $\exp$ 直接抵消为二次函数，可直接求导得闭式解；而在 $K \ge 2$ 时，对数内部包含求和号 $\sum_{k=1}^K$（和的对数无法直接拆解），对任一分量参数 $\mu_k$ 求偏导时分母包含其余所有分量参数，各分量方程相互耦合，无法直接求得解析闭式解。

### 3.2 EM 算法：E 步、M 步推导与单调性证明

若已知每个样本由第 $k$ 个分量生成的隐含归属，混合求和耦合即告解除。**期望最大化（Expectation-Maximization, EM）算法**通过构造对数似然的变分下界，交替执行后验估计（E 步）与加权参数重估（M 步）。

#### 用 Jensen 不等式构造下界并证明单调不减

回忆自然对数函数 $f(u) = \ln u$（$u > 0$）的凹凸性：一阶导 $f'(u) = \frac{1}{u} > 0$，二阶导 $f''(u) = -\frac{1}{u^2} < 0$，因此 $\ln u$ 在 $(0, +\infty)$ 上是**严格凹函数（上凸）**。由凹函数的几何性质，函数弧线上任意两点连线（割线）均位于弧线下方。例如取 $u_1 = 1, u_2 = 9$ 等权平均：
- 均值的对数（弧线值）：$\ln\frac{1+9}{2} = \ln 5 \approx 1.6094$；
- 对数的均值（割线中点）：$\frac{\ln 1 + \ln 9}{2} \approx 1.0986 < 1.6094$。

推广到一般离散概率分布 $q_i(k) \ge 0$（满足 $\sum_{k=1}^K q_i(k) = 1$），**Jensen 不等式**给出 $\ln\left(\sum_{k=1}^K q_i(k) u_k\right) \ge \sum_{k=1}^K q_i(k) \ln u_k$，当且仅当所有 $u_k$ 相等时取等号。

将其应用于样本 $x_i$ 的边际对数似然（简记 $p_k(x_i) = \mathcal{N}(x_i \mid \mu_k, \sigma_k^2)$）：

$$\ln \sum_{k=1}^K \pi_k p_k(x_i) = \ln \sum_{k=1}^K q_i(k) \frac{\pi_k p_k(x_i)}{q_i(k)} \ge \sum_{k=1}^K q_i(k) \ln \frac{\pi_k p_k(x_i)}{q_i(k)}$$

等号成立的充要条件是比值 $\frac{\pi_k p_k(x_i)}{q_i(k)} = c_i$ 对所有 $k$ 为常数。结合 $\sum_{k=1}^K q_i(k) = 1$ 归一化，解得唯一使下界紧贴原函数的分布 $q_i(k)$：

$$q_i(k) = \frac{\pi_k p_k(x_i)}{\sum_{j=1}^K \pi_j p_j(x_i)}$$

这正是给定当前参数 $\theta^{(t)}$ 下隐变量 $z_i = k$ 的贝叶斯后验概率，记为**响应度（Responsibility）** $\gamma_{ik}$。

当 E 步令 $q_i(k) = \gamma_{ik}$ 固定不变时，下界在 $\theta^{(t)}$ 处与真实对数似然 $\ell(\theta^{(t)})$ **精确相切（等号成立）**；随后 M 步最大化该下界（其中 $\sum_k \gamma_{ik}\ln \gamma_{ik}$ 为与 $\theta$ 无关的常数，最大化下界等价于最大化 $Q(\theta \mid \theta^{(t)})$）得到 $\theta^{(t+1)}$。由链式不等式：

$$\ell(\theta^{(t+1)}) \ge \text{下界}(\theta^{(t+1)}) \ge \text{下界}(\theta^{(t)}) = \ell(\theta^{(t)})$$

从而严格保证每轮 EM 迭代后真实对数似然 $\ell(\theta)$ 单调不减。这套“构造变分下界 $\to$ 交替对齐与抬升”的框架，也是后续 VAE 中 ELBO 推导的理论基础。

#### E 步（Expectation）

固定当前参数 $\theta^{(t)} = \{(\pi_k, \mu_k, \sigma_k^2)\}_{k=1}^K$，利用贝叶斯公式计算每个样本属于第 $k$ 个高斯的后验概率：

$$\gamma_{ik} = P(z_i = k \mid x_i, \theta^{(t)}) = \frac{\pi_k \, \mathcal{N}(x_i \mid \mu_k, \sigma_k^2)}{\sum_{j=1}^K \pi_j \, \mathcal{N}(x_i \mid \mu_j, \sigma_j^2)}$$

对每个样本均满足归一化约束 $\sum_{k=1}^K \gamma_{ik} = 1$。

#### M 步（Maximization）

记第 $k$ 个高斯分量的有效样本数为 $N_k = \sum_{i=1}^n \gamma_{ik}$（满足 $\sum_{k=1}^K N_k = n$）。将 $\gamma_{ik}$ 视为已知权重，待最大化的期望完整对数似然为：

$$Q(\theta \mid \theta^{(t)}) = \sum_{i=1}^n \sum_{k=1}^K \gamma_{ik} \left[\ln \pi_k + \ln \mathcal{N}(x_i \mid \mu_k, \sigma_k^2)\right]$$

此时 $\ln$ 已进入求和号内部，代入一维高斯对数展开式：

$$\ln \mathcal{N}(x_i \mid \mu_k, \sigma_k^2) = -\frac{1}{2}\ln(2\pi) - \frac{1}{2}\ln(\sigma_k^2) - \frac{(x_i - \mu_k)^2}{2\sigma_k^2}$$

逐一求偏导置零可得各参数闭式更新公式：
1. **均值 $\mu_k$**：
   $$\frac{\partial Q}{\partial \mu_k} = \sum_{i=1}^n \gamma_{ik} \frac{x_i - \mu_k}{\sigma_k^2} = 0 \implies \mu_k^{\text{new}} = \frac{1}{N_k}\sum_{i=1}^n \gamma_{ik} x_i$$
2. **方差 $v_k = \sigma_k^2$**：
   利用 $(\ln v_k)' = \frac{1}{v_k}$ 与 $(v_k^{-1})' = -\frac{1}{v_k^2}$：
   $$\frac{\partial Q}{\partial v_k} = \sum_{i=1}^n \gamma_{ik} \left(-\frac{1}{2v_k} + \frac{(x_i - \mu_k^{\text{new}})^2}{2v_k^2}\right) = 0 \implies (\sigma_k^2)^{\text{new}} = \frac{1}{N_k}\sum_{i=1}^n \gamma_{ik}\left(x_i - \mu_k^{\text{new}}\right)^2$$
3. **混合权重 $\pi_k$**（带等式约束 $\sum_{k=1}^K \pi_k = 1$）：
   构造拉格朗日函数 $\mathcal{L}(\pi, \lambda) = \sum_{k=1}^K N_k \ln \pi_k + \lambda\left(\sum_{k=1}^K \pi_k - 1\right)$，对 $\pi_k$ 求偏导置零：
   $$\frac{N_k}{\pi_k} + \lambda = 0 \implies N_k = -\lambda \pi_k$$
   两边对 $k=1,\dots,K$ 求和得 $n = -\lambda \cdot 1 \implies \lambda = -n$，代回即得：
   $$\pi_k^{\text{new}} = \frac{N_k}{n}$$

汇总 K-Means 与 GMM 的核心差异与联系如下表：

| 对比维度 | K-Means | 高斯混合模型（GMM + EM） |
| :--- | :--- | :--- |
| **样本归属** | 硬划分 $\gamma_{ik} \in \{0, 1\}$ | 软概率响应度 $\gamma_{ik} \in [0, 1]$ |
| **簇几何形状** | 等方差正球体（$\Sigma_k = \sigma^2 I$） | 任意椭球与比例（独立 $\Sigma_k$ 与 $\pi_k$） |
| **数学关系** | **GMM 的极限特例**：令 $\pi_k=\frac{1}{K},\; \Sigma_k = \epsilon I$ 且 $\epsilon \to 0^+$，响应度 $\gamma_{ik}$ 退化为 `argmin` 硬标签，EM 退化为 K-Means | 完整概率密度生成模型，可用于密度估计、采样与异常检测 |

---

## 三、3 个一维数据点的完整 EM 迭代手算

设 3 个一维观测样本为 $x_1 = 1,\; x_2 = 3,\; x_3 = 7$，采用 $K=2$ 的 GMM 拟合。设定初始参数：

$$\pi_1 = \pi_2 = 0.5, \qquad \mu_1 = 2,\quad \mu_2 = 6, \qquad \sigma_1^2 = \sigma_2^2 = 4$$

### 3.1 第 1 步（E 步）：计算后验响应度 $\gamma_{ik}$

首轮初始化中，两分量的混合权重 $\pi_1=\pi_2=0.5$ 与方差 $\sigma_1^2=\sigma_2^2=4$ 恰好相等，因此公共前置系数 $\frac{\pi_k}{\sqrt{2\pi\sigma_k^2}} = \frac{0.5}{\sqrt{8\pi}}$ 在分子分母中可以约去，指数项分母为 $2\sigma_k^2 = 8$。计算指数核 $w_{ik} = \exp\!\left(-\frac{(x_i-\mu_k)^2}{8}\right)$ 并归一化：

- **$x_1 = 1$**：
  $w_{11} = e^{-(1-2)^2/8} = e^{-0.125} \approx 0.8825$；$w_{12} = e^{-(1-6)^2/8} = e^{-3.125} \approx 0.0439$
  $$\gamma_{11} = \frac{0.8825}{0.8825 + 0.0439} = \frac{0.8825}{0.9264} = \mathbf{0.9526}, \qquad \gamma_{12} = 1 - 0.9526 = \mathbf{0.0474}$$
- **$x_2 = 3$**（位于两中心之间）：
  $w_{21} = e^{-(3-2)^2/8} = e^{-0.125} \approx 0.8825$；$w_{22} = e^{-(3-6)^2/8} = e^{-1.125} \approx 0.3247$
  $$\gamma_{21} = \frac{0.8825}{0.8825 + 0.3247} = \frac{0.8825}{1.2072} = \mathbf{0.7311}, \qquad \gamma_{22} = 1 - 0.7311 = \mathbf{0.2689}$$
- **$x_3 = 7$**：
  $w_{31} = e^{-(7-2)^2/8} = e^{-3.125} \approx 0.0439$；$w_{32} = e^{-(7-6)^2/8} = e^{-0.125} \approx 0.8825$
  $$\gamma_{31} = \frac{0.0439}{0.0439 + 0.8825} = \mathbf{0.0474}, \qquad \gamma_{32} = \mathbf{0.9526}$$

可以看到，样本 $x_2=3$ 保留了 $73.11\%$ 属于簇 1、$26.89\%$ 属于簇 2 的概率分布，而非硬划分的非此即彼。

### 3.2 第 2 步（M 步）：加权更新 $\pi_k, \mu_k, \sigma_k^2$

1. **有效样本数与混合权重**：
   $$N_1 = 0.9526 + 0.7311 + 0.0474 = 1.7311, \qquad N_2 = 0.0474 + 0.2689 + 0.9526 = 1.2689$$
   验算 $N_1 + N_2 = 3.0000 = n$。更新权重：
   $$\pi_1^{\text{new}} = \frac{1.7311}{3} \approx \mathbf{0.5770}, \qquad \pi_2^{\text{new}} = \frac{1.2689}{3} \approx \mathbf{0.4230}$$

2. **加权均值**：
   $$\mu_1^{\text{new}} = \frac{0.9526\times 1 + 0.7311\times 3 + 0.0474\times 7}{1.7311} = \frac{3.4777}{1.7311} \approx \mathbf{2.0090}$$
   $$\mu_2^{\text{new}} = \frac{0.0474\times 1 + 0.2689\times 3 + 0.9526\times 7}{1.2689} = \frac{7.5223}{1.2689} \approx \mathbf{5.9280}$$

3. **加权方差**（需使用刚更新的 $\mu_1^{\text{new}}=2.0090,\; \mu_2^{\text{new}}=5.9280$）：
   $$(\sigma_1^2)^{\text{new}} = \frac{0.9526(1-2.0090)^2 + 0.7311(3-2.0090)^2 + 0.0474(7-2.0090)^2}{1.7311} \approx \mathbf{1.6574}$$
   $$(\sigma_2^2)^{\text{new}} = \frac{0.0474(1-5.9280)^2 + 0.2689(3-5.9280)^2 + 0.9526(7-5.9280)^2}{1.2689} \approx \mathbf{3.5873}$$

> **迭代注意**：第 1 轮 E 步之所以能约去前置系数 $\frac{\pi_k}{\sqrt{2\pi\sigma_k^2}}$，仅因为初始权重和方差恰好相等；进入第 2 轮 E 步后，权重与方差已分化为 $(0.5770, 1.6574)$ 与 $(0.4230, 3.5873)$，必须完整保留前置系数后再做归一化。

---

## 四、NumPy 实现与工程注意点

对应 [lab09_pca_kmeans_vae_clip.py](../../code_labs/lab09_pca_kmeans_vae_clip.py) 中的 `part2_kmeans_monotonic_sse`（第 101～172 行），核心向量化实现如下：

```python
dist_sq = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)  # (N, K) 距离平方
labels = np.argmin(dist_sq, axis=1)                                     # 分配步
new_centroids = np.array([
    X[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
    for k in range(K)
])                                                                      # 更新步
```

**代码与工程注意点**：
1. **三维广播计算成对距离**：`X[:, None, :]` 形状为 `(N, 1, D)`，`centroids[None, :, :]` 形状为 `(1, K, D)`，相减广播为 `(N, K, D)` 后沿 `axis=2` 求和，即可在无 Python 循环的情况下算出全部 $N \times K$ 距离平方（若 $N$ 与 $K$ 极大，为避免 `(N, K, D)` 中间内存爆炸，可展开为 $\|x\|_2^2 + \|\mu\|_2^2 - 2 x\cdot \mu^T$）。
2. **空簇保护**：`if np.any(labels == k) else centroids[k]` 避免空簇均值计算触发 `ZeroDivisionError` 或 `NaN`。
3. 在 `N=320, D=2, K=4` 的实测运行中，算法在 4 轮内收敛，SSE 从 `2828.23 -> 1161.23 -> 349.18 -> 307.14`（下降 `73.6%`），每步严格满足单调不增断言。

---

## 五、课后练习与延伸阅读

### 练习 1：GMM 方差奇异性（概念与工程处理）
在 GMM 的 EM 训练过程中，若某高斯分量仅包含单个样本 $x_m$（即 $\mu_k = x_m$），M 步更新方差时会出现什么问题？工程中如何预防？

<details>
<summary>查看解答</summary>

当第 $k$ 个分量仅捕获单一样本 $x_m$（对其余样本的响应度趋近于 $0$）时，M 步求均值得到 $\mu_k^{\text{new}} = x_m$，继而计算方差得到 $(x_m - \mu_k^{\text{new}})^2 = 0$，即 $(\sigma_k^2)^{\text{new}} \to 0$。此时该分量在 $x_m$ 处的概率密度 $\frac{1}{\sqrt{2\pi\sigma_k^2}} \to +\infty$，导致总对数似然发散至 $+\infty$ 或产生 `NaN`（即高斯混合模型的方差奇异性/坍塌问题）。工程防御手段包括：M 步更新后向协方差矩阵对角线添加微小正则项 $\Sigma_k \leftarrow \Sigma_k + \epsilon I$（如 `1e-6`），或在有效样本数 $N_k$ 过小时重新初始化该分量参数。

</details>

### 练习 2：GMM 到 K-Means 的退化证明（推导题）
固定 GMM 参数 $\pi_k = \frac{1}{K},\; \Sigma_k = \sigma^2 I$，证明当 $\sigma \to 0^+$ 时，EM 的 E 步严格退化为 K-Means 的硬分配步。

<details>
<summary>查看解答</summary>

将公共常数因子 $\frac{1/K}{(2\pi\sigma^2)^{d/2}}$ 从响应度公式分子分母同时约去后，得：

$$\gamma_{ik} = \frac{\exp(-\|\mathbf{x}_i-\boldsymbol{\mu}_k\|^2/(2\sigma^2))}{\sum_{j=1}^K \exp(-\|\mathbf{x}_i-\boldsymbol{\mu}_j\|^2/(2\sigma^2))}$$

这等效于以温度系数 $2\sigma^2$ 作用于负距离平方的 Softmax 函数。记最近质心为 $k^* = \arg\min_k \|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2$（假设唯一），对任意 $j \ne k^*$，有 $\Delta_j = \|\mathbf{x}_i-\boldsymbol{\mu}_j\|^2 - \|\mathbf{x}_i-\boldsymbol{\mu}_{k^*}\|^2 > 0$。将分子分母同除以 $\exp(-\|\mathbf{x}_i-\boldsymbol{\mu}_{k^*}\|^2/(2\sigma^2))$，当 $\sigma \to 0^+$ 时，其余项 $\exp(-\Delta_j/(2\sigma^2)) \to 0$，从而 $\gamma_{ik^*} \to 1$ 且其余 $\gamma_{ij} \to 0$，精确退化为 K-Means 的 `argmin` 硬分配。

</details>

### 练习 3：特征缩放与正交旋转的不变性（概念题）
K-Means 对特征缩放和正交旋转变换分别具有不变性还是敏感性？

<details>
<summary>查看解答</summary>

1. **对特征缩放极度敏感**：若将某一维特征乘以 $1000$，该维度在欧氏距离平方中的权重会被放大 $10^6$ 倍，主导聚类划分结果，因此聚类前通常需进行标准化处理。
2. **对正交旋转严格不变**：对于任意正交矩阵 $R$（满足 $R^T R = I$），欧氏距离在正交变换下保持严格相等：$\|R\mathbf{x}_i - R\boldsymbol{\mu}_k\|_2 = \|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2$，因此成对距离矩阵与分配结果完全不变。

</details>

### 延伸阅读
- 《动手学深度学习》在线中文教材（无监督与概率建模基础）：[https://zh.d2l.ai/](https://zh.d2l.ai/)
- Stanford CS231n 课程笔记（Data Preprocessing 章节）：[https://cs231n.github.io/](https://cs231n.github.io/)
- 3Blue1Brown 线性代数的本质（二次型与椭球几何）：[YouTube 播放列表](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)

---

> **导航**：[← 上一节：09.1 主成分分析 PCA](./09_1_主成分分析PCA_方差最大化与特征值分解的几何魔法.md) | [返回专栏总目录](../../README.md) | [在线练习中心](../../docs_html/exercises.html) | [下一节：09.3 变分自编码器 VAE 与重参数化技巧 →](./09_3_变分自编码器VAE与重参数化技巧_把潜空间变成连续画布.md)
