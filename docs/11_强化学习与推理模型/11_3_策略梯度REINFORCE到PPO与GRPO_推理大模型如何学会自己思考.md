> **导航**：[← 上一节：11.2 Q-Learning 与深度 Q 网络（DQN）](./11_2_Q学习与深度Q网络DQN_经验回放与目标网络的稳定魔法.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab11_mdp_qlearning_grpo.py`](../../code_labs/lab11_mdp_qlearning_grpo.py) | [在线练习中心](../../docs_html/exercises.html) | [下一章：12.1 图神经网络 GNN 与消息传递 →](../12_图神经网络与AI前沿拓展/12_1_图神经网络GNN与消息传递_当数据不再是网格或序列.md)

# 11.3 策略梯度（REINFORCE）到 PPO 与 GRPO

面对高维连续控制或大语言模型十万级词表的动作空间，基于 $\max_a Q(s, a)$ 的价值法在动作枚举与数值稳定性上存在明显瓶颈。**策略梯度法（Policy Gradient）**直接参数化随机策略 $\pi_\theta(a \mid s)$，以最大化期望累积回报为目标直接沿梯度上升方向更新策略参数 $\theta$。

从 1992 年的 REINFORCE 到 2017 年统治连续控制与 RLHF 的 PPO，再到 2025 年 DeepSeek-R1 用于激发长思维链推理能力的 GRPO，整个策略优化谱系围绕两个核心工程问题演进：**如何降低策略梯度的估计方差**，以及**如何在复用采样数据的同时防止策略更新步幅过大导致性能坍塌**。本文按以下主线展开：
1. 零跳步推导 REINFORCE 策略梯度定理（Log-Derivative Trick），并严格证明状态基线 $b(s)$ 降方差的无偏性；
2. 推导基于重要性采样的近端策略优化（PPO-Clip），完整剖析概率比 $r_t(\theta)$ 在不同优势符号下的截断区间行为；
3. 分析超大模型下标准 PPO 的 Critic 显存瓶颈，拆解 GRPO 的组内 Z-Score 相对优势、KL 正则与 RLVR 机制；
4. 完成 6 组采样奖励的 GRPO 相对优势手算，并与纯 NumPy 实验代码核对结果。

---

## 一、策略梯度定理（REINFORCE）与基线降方差

### 1.1 直接参数化策略与目标函数

令参数化随机策略 $\pi_\theta(a \mid s)$ 直接输出在状态 $s$ 下选择动作 $a$ 的概率分布（在大语言模型中对应下一个 Token 的 Softmax 概率）。设一条完整交互轨迹为 $\tau = (s_0, a_0, r_1, \dots, s_T)$，策略优化的目标是最大化轨迹总回报 $R(\tau)$ 的期望：

$$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\big[R(\tau)\big] = \sum_{\tau} P(\tau; \theta)\, R(\tau)$$

由于目标是最大化回报，参数更新采用梯度上升：$\theta \leftarrow \theta + \alpha \nabla_\theta J(\theta)$。

### 1.2 零跳步推导 Score Function（Log-Derivative Trick）

直接对 $J(\theta)$ 求梯度会遇到两个障碍：一方面，轨迹空间是指数级的，无法遍历所有轨迹求和，必须依赖采样估计期望；另一方面，动作采样过程 $a_t \sim \pi_\theta(\cdot \mid s_t)$ 与黑盒环境转移均不可导，直接求导得 $\sum_\tau \nabla_\theta P(\tau; \theta) R(\tau)$ 后，由于缺少权重因子 $P(\tau; \theta)$，无法重新写成关于 $\tau \sim \pi_\theta$ 的期望形式进行蒙特卡洛估计。

利用微积分对数求导恒等式 $\nabla_\theta \log P(\tau; \theta) = \frac{\nabla_\theta P(\tau; \theta)}{P(\tau; \theta)}$，移项得到 **Log-Derivative Trick（对数导数技巧）**：

$$\nabla_\theta P(\tau; \theta) = P(\tau; \theta)\, \nabla_\theta \log P(\tau; \theta)$$

代入目标函数梯度 $\nabla_\theta J(\theta)$ 并逐行展开：

$$\begin{aligned}
\nabla_\theta J(\theta) &= \nabla_\theta \sum_{\tau} P(\tau; \theta)\, R(\tau) \\
&= \sum_{\tau} \nabla_\theta P(\tau; \theta)\, R(\tau) && \text{（导数线性性，} R(\tau) \text{ 与 } \theta \text{ 无关）} \\
&= \sum_{\tau} P(\tau; \theta)\, \nabla_\theta \log P(\tau; \theta)\, R(\tau) && \text{（代入对数导数恒等式）} \\
&= \mathbb{E}_{\tau \sim \pi_\theta}\Big[\nabla_\theta \log P(\tau; \theta)\, R(\tau)\Big] && \text{（还原为期望形式，可用采样均值估计）}
\end{aligned}$$

再根据马尔可夫链条件概率分解，写出轨迹联合概率 $P(\tau; \theta)$：

$$P(\tau; \theta) = \rho_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t)$$

两边取对数将连乘化为连加，随后对参数 $\theta$ 求梯度：

$$\nabla_\theta \log P(\tau; \theta) = \underbrace{\nabla_\theta \log \rho_0(s_0)}_{=\,0} + \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T-1} \underbrace{\nabla_\theta \log P(s_{t+1} \mid s_t, a_t)}_{=\,0} = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

可见，未知的初始状态分布 $\rho_0(s_0)$ 与环境状态转移概率 $P(s_{t+1} \mid s_t, a_t)$ 均不含参数 $\theta$，求梯度后全部消去。这意味着策略梯度完全不依赖环境动力学模型。

进一步利用时间因果律（Reward-to-Go）：时刻 $t$ 采取的动作 $a_t$ 只能影响时刻 $t$ 及其之后的未来收益，而不会改变此前已获得的奖励。将总回报 $R(\tau)$ 替换为从时刻 $t$ 起算的折扣未来回报 $G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_{k+1}$ 以剔除无关历史奖励方差，即得到标准的 **REINFORCE 策略梯度公式（Williams, 1992）**：

$$\boxed{\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t\right]}$$

其梯度方向含义明确：$\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 指向提高动作 $a_t$ 概率的方向，乘以标量回报 $G_t$ 后，正回报路径上的动作概率被放大，负回报路径上的动作概率被压低。

### 1.3 状态基线 $b(s)$ 降方差与 Actor-Critic

直接按 REINFORCE 公式估计梯度往往方差极大。例如在一个所有样本回报均为正数（如 $G_t \in [80, 100]$）的任务中，无论回报是 $+98$ 还是 $+82$，梯度更新都会推高对应动作的概率，高分与低分样本之间仅靠 Softmax 归一化间接竞争，导致收敛极慢；若对所有奖励统一加上常数偏移，梯度方差会进一步恶化。

解决思路是从 $G_t$ 中减去一个仅依赖当前状态 $s_t$ 的**基线函数（Baseline）** $b(s_t)$（如该状态下的平均期望回报），仅根据动作相对于基线的差值 $(G_t - b(s_t))$ 进行奖惩。

下面证明：**只要基线 $b(s)$ 不依赖动作 $a$，减去它引入的梯度期望偏差严格为零**：

$$\begin{aligned}
\mathbb{E}_{a \sim \pi_\theta(\cdot \mid s)}\big[\nabla_\theta \log \pi_\theta(a \mid s) \cdot b(s)\big]
&= \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\, \frac{\nabla_\theta \pi_\theta(a \mid s)}{\pi_\theta(a \mid s)}\, b(s) && \text{（展开期望与对数导数）} \\
&= b(s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s) && \text{（约去 } \pi_\theta\text{，且 } b(s) \text{ 与 } a \text{ 无关可提出求和号）} \\
&= b(s)\, \nabla_\theta \underbrace{\sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)}_{=\, 1} = b(s) \cdot \nabla_\theta(1) = 0 && \text{（概率分布求和恒为 } 1\text{，梯度为 } 0\text{）}
\end{aligned}$$

在期望无偏的前提下，梯度的二阶矩（与方差正相关）由 $\mathbb{E}[G_t^2]$ 降至 $\mathbb{E}[(G_t - b(s_t))^2]$，方差大幅下降。最常用的状态基线是状态价值函数 $V^\pi(s)$，由此引出**优势函数（Advantage Function）**：

$$A^\pi(s, a) \triangleq Q^\pi(s, a) - V^\pi(s)$$

$A^\pi(s, a) > 0$ 表示动作 $a$ 优于状态 $s$ 的平均策略表现，反之则劣于平均水平。该分解自然形成 **Actor-Critic（演员-评论家）**双网络架构：**Actor** $\pi_\theta(a \mid s)$ 负责采样动作并沿优势加权梯度更新策略；**Critic** $V_\psi(s)$ 负责拟合状态价值基准，并通过 TD 误差或广义优势估计（GAE）计算低方差的优势估计值 $\hat{A}_t$。

---

## 二、重要性采样与 PPO-Clip 比率截断区间分析

### 2.1 重要性采样与代理目标

标准 REINFORCE 与基础 Actor-Critic 属于严格的 On-Policy 算法：策略参数一旦从 $\theta_{\text{old}}$ 更新为 $\theta$，此前采样得到的轨迹数据便不再服从新策略分布，必须丢弃重采，样本利用率低；此外，若某步梯度更新步幅过大导致新策略显著恶化，后续采样将彻底偏离高回报区域，引发难以恢复的性能坍塌。

为在复用同一批采样数据执行多轮（Multiple Epochs）更新的同时约束更新幅度，**PPO（Proximal Policy Optimization, Schulman et al., 2017）**引入**重要性采样（Importance Sampling）**恒等式。只要旧策略覆盖了新策略的支撑集，就可以用概率比值重加权旧策略采样数据来无偏估计新策略下的期望：

$$\mathbb{E}_{x \sim \pi_\theta}\big[f(x)\big] = \sum_x \pi_\theta(x) f(x) = \sum_x \pi_{\theta_{\text{old}}}(x)\, \frac{\pi_\theta(x)}{\pi_{\theta_{\text{old}}}(x)}\, f(x) = \mathbb{E}_{x \sim \pi_{\theta_{\text{old}}}}\left[\frac{\pi_\theta(x)}{\pi_{\theta_{\text{old}}}(x)}\, f(x)\right]$$

定义新旧策略的**概率比（Probability Ratio）**：

$$r_t(\theta) \triangleq \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$$

由此构成保守策略迭代的代理目标函数（Surrogate Objective）：

$$\mathcal{L}^{\text{CPI}}(\theta) = \mathbb{E}_{t \sim \pi_{\theta_{\text{old}}}}\big[\, r_t(\theta)\, \hat{A}_t \,\big]$$

在初始更新点 $\theta = \theta_{\text{old}}$ 处，$r_t(\theta_{\text{old}}) = 1$，且其梯度满足 $\left.\nabla_\theta r_t(\theta)\right|_{\theta=\theta_{\text{old}}} = \frac{\nabla_\theta \pi_\theta}{\pi_{\theta_{\text{old}}}} = \nabla_\theta \log \pi_\theta$，因此第 0 步更新的梯度与标准策略梯度完全一致。

### 2.2 PPO-Clip 目标函数与比率截断区间分析

若直接无约束地最大化 $\mathcal{L}^{\text{CPI}}(\theta)$，面对正优势样本 $\hat{A}_t > 0$，梯度上升会持续放大概率比 $r_t(\theta)$，使新策略过度偏离采样分布 $\pi_{\theta_{\text{old}}}$，导致重要性采样方差急剧膨胀并破坏信任域约束。早期的 TRPO 通过二阶 Hessian 矩阵近似和共轭梯度法求解 KL 散度约束，计算复杂度过高；PPO-Clip 则采用一阶裁剪函数直接构造悲观下界（通常取 $\epsilon = 0.2$，即截断区间 $[0.8, 1.2]$）：

$$\boxed{\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t\Big[\min\big(\, r_t(\theta)\,\hat{A}_t,\;\; \text{clip}\big(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\,\hat{A}_t \,\big)\Big]}$$

![PPO截断护栏函数](../../assets/gifs/11_ppo_clip_surrogate.gif)

结合外层 $\min$ 算子，将概率比 $r_t(\theta)$ 划分为 $(-\infty, 1-\epsilon)$、$[1-\epsilon, 1+\epsilon]$ 与 $(1+\epsilon, +\infty)$ 三个区间，按优势符号 $\hat{A}_t > 0$ 与 $\hat{A}_t < 0$ 展开**逐区间梯度行为分析**：

1. **当 $\hat{A}_t > 0$（优于基线的动作，需要提高其概率 $r_t$）**：
   - 在区间 $r_t \in (0, 1 - \epsilon)$：由于 $r_t < 1 - \epsilon$ 且 $\hat{A}_t > 0$，未截断项 $r_t \hat{A}_t < (1-\epsilon)\hat{A}_t$，$\min$ 选取**未截断分支 $r_t \hat{A}_t$**。此时梯度 $\hat{A}_t \nabla_\theta r_t > 0$ 保持激活——当好动作的概率反而跌破下界 $1-\epsilon$ 时，不加截断地提供全额纠偏梯度。
   - 在区间 $r_t \in [1-\epsilon, 1+\epsilon]$：$\text{clip}(r_t) = r_t$，两分支重合，梯度正常激活，推动策略在安全信任域内提升该动作概率。
   - 在区间 $r_t > 1+\epsilon$：$\text{clip}(r_t)\hat{A}_t = (1+\epsilon)\hat{A}_t < r_t\hat{A}_t$，$\min$ 选取**截断常数分支 $(1+\epsilon)\hat{A}_t$**，关于 $r_t$ 的导数严格为零。动作概率相对旧策略提升超过 $20\%$ 后停止继续推高，防止单批样本过拟合。

2. **当 $\hat{A}_t < 0$（劣于基线的动作，需要压低其概率 $r_t$）**：
   - 由于乘以负数 $\hat{A}_t$ 反转不等号方向，在区间 $r_t < 1-\epsilon$ 时，$r_t\hat{A}_t > (1-\epsilon)\hat{A}_t$，$\min$ 选取**截断常数分支 $(1-\epsilon)\hat{A}_t$**，梯度归零——坏动作概率已压低超过 $20\%$ 后停止过度抑制，保留策略熵以维持探索能力。
   - 在区间 $r_t \in [1-\epsilon, 1+\epsilon]$：两分支重合，按正常负梯度压低该动作概率。
   - 在区间 $r_t > 1+\epsilon$：$r_t\hat{A}_t < (1+\epsilon)\hat{A}_t$，$\min$ 选取**未截断分支 $r_t\hat{A}_t$**，保留全额负梯度——若坏动作概率反而出现大幅上升，不截断梯度以确保及时修正。

取 $\epsilon = 0.2$、$|\hat{A}_t| = 1$ 对四类典型边界场景汇总如下：

| 场景（$\epsilon = 0.2$） | 未截断项 $r \cdot \hat{A}$ | 截断项 $\text{clip}(r)\cdot\hat{A}$ | `min` 输出值 | 梯度状态与作用 |
| :--- | :---: | :---: | :---: | :--- |
| **$\hat{A}=+1,\; r=1.5$**（越过上界） | $+1.5$ | $+1.2$ | $+1.2$（截断分支） | 梯度为 $0$：限制过度提升好动作概率 |
| **$\hat{A}=+1,\; r=0.5$**（跌破下界） | $+0.5$ | $+0.8$ | $+0.5$（未截断分支） | 梯度非零：保留全额纠偏梯度拉回概率 |
| **$\hat{A}=-1,\; r=0.5$**（越过下界） | $-0.5$ | $-0.8$ | $-0.8$（截断分支） | 梯度为 $0$：防止过度压低概率导致熵坍塌 |
| **$\hat{A}=-1,\; r=1.5$**（越过上界） | $-1.5$ | $-1.2$ | $-1.5$（未截断分支） | 梯度非零：保留全额惩罚梯度抑制坏动作 |

这种非对称 `min` 截断构造了期望目标的悲观下界：在沿正确方向更新超出 $[1-\epsilon, 1+\epsilon]$ 区间时截断梯度以保证步长安全，在更新偏离反方向时保留未截断梯度以保证快速纠偏。

---

## 三、GRPO：组内 Z-Score 对比与大模型推理对齐

2025 年发布的 **DeepSeek-R1** 表明，仅依靠可验证结果奖励的纯强化学习即可激发大语言模型生成长思维链（Long CoT）并进行自我校验与回溯修正。其核心优化算法为 **GRPO（Group Relative Policy Optimization，组相对策略优化）**。

### 3.1 大语言模型中标准 PPO 的显存与估计瓶颈

在数百亿（如 70B）乃至数千亿参数（如 DeepSeek-V3/R1 671B）的大语言模型上运行标准 PPO 时，会面临两项结构性瓶颈：
1. **四模型驻留的显存开销**：标准 PPO 需要同时在集群 HBM 显存中驻留 4 个同等或相近量级的模型——训练态的 **Actor 策略模型 $\pi_\theta$**（含权重、梯度与 AdamW 一/二阶动量状态）、训练态的 **Critic 价值模型 $V_\psi$**（为准确评估复杂推理过程，通常与 Actor 同等参数规模，直接占据近半数可训练显存与反向传播算力），以及冻结推理态的 **Reference 参考模型 $\pi_{\text{ref}}$** 和 **Reward Model 奖励模型 $r_\phi$**。
2. **长序列推理的过程信用分配噪声**：在多步数学推演或代码生成中，模型可能先输出数千个推理 Token 才给出最终答案。最终结果是否正确直到序列末尾才能判定，要求 Critic 在中间每个 Token 位置高精度预测整条轨迹的期望总回报，会导致极其严重的价值估计噪声，进而污染优势函数 $\hat{A}_t$。

### 3.2 GRPO 四步机制与组内 Z-Score 标准化对比

针对上述瓶颈，DeepSeekMath 与 DeepSeek-R1（2025）提出的 **GRPO** 直接移除了参数化的 Critic 价值网络 $V_\psi$，改用**同一问题下多条采样轨迹之间的组内统计比较**来构造基线。具体流程分为四步：

1. **同题组采样（Group Sampling）**：针对同一个输入问题 $q$，从旧策略 $\pi_{\theta_{\text{old}}}$ 并行采样生成一组共 $G$ 条独立候选输出 $\{o_1, o_2, \dots, o_G\}$（例如 $G = 16$ 或 $64$）。
2. **RLVR（可验证结果奖励，Reinforcement Learning with Verifiable Rewards）**：在数学、逻辑与编程任务中，放弃容易被表面格式欺骗（Reward Hacking）的黑盒神经奖励模型，改用确定性规则验证器客观打分：
   - **准确性奖励（Accuracy Reward）**：正则提取最终答案与真值比对，或将生成代码送入沙盒执行单元测试，正确得 `1.0`，错误得 `0.0`；
   - **格式奖励（Format Reward）**：检查思考过程是否规范包裹在 `<think>...</think>` 标签中并按规定格式输出结论。
   由此得到该组轨迹的标量奖励向量 $\mathbf{r} = [r_1, r_2, \dots, r_G]$。
3. **组内 Z-Score 相对优势对比**：以同一组内的平均分 $\mu$ 替代 Critic 基线 $V(s)$，并以组内标准差 $\sigma$ 进行尺度归一化：

   $$\boxed{\hat{A}_i = \frac{r_i - \mathrm{mean}(\mathbf{r})}{\mathrm{std}(\mathbf{r}) + \epsilon} = \frac{r_i - \mu}{\sigma + \epsilon}, \qquad \mu = \frac{1}{G}\sum_{j=1}^{G} r_j, \qquad \sigma = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_j - \mu)^2}}$$

   组内 Z-Score 对比具有三项重要性质：
   - **难度自适应**：无论题目极难（组均值 $\mu = 0.1$）还是较易（组均值 $\mu = 0.9$），优势 $\hat{A}_i$ 仅度量轨迹 $o_i$ 相对于同场竞争者平均水平的偏离程度（以标准差为单位），自动消除了不同题目绝对分值偏移带来的梯度尺度差异；
   - **严格零和**：$\sum_{i=1}^G \hat{A}_i = 0$，高分轨迹获得正向梯度强化，低分轨迹获得负向梯度抑制；
   - **序列级共享**：与 1.3 节证明的状态基线无偏性一致，在同一输入 $q$ 下基于整组轨迹计算的归一化结果作为序列级优势，直接广播至轨迹 $o_i$ 内的所有生成 Token $o_{i,t}$。
4. **PPO-Clip 目标与显式 KL 正则项**：将 $\hat{A}_i$ 代入 PPO 截断目标，并在损失函数中直接加入针对参考策略 $\pi_{\text{ref}}$ 的无偏 KL 散度惩罚（而非混入单步奖励中增加估计方差）：

   $$\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\left[\min\Big(r_{i,t}(\theta)\hat{A}_i,\; \text{clip}\big(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon\big)\hat{A}_i\Big) - \beta\, D_{\text{KL}}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big)\right]$$

   其中 $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$。

### 3.3 仅靠结果奖励如何激励自我校验与长思维链

在 DeepSeek-R1-Zero 的纯强化学习实验中，训练目标仅对最终答案正确性与输出格式给分，并未对中间推理步骤施加人工监督标签，但模型在训练中自发涌现出长思维链与自我检查行为（论文中称为 Aha Moment）。从策略梯度选择压力的角度可以清晰解释这一机制：
1. 在训练初期随机采样的 $G$ 条候选轨迹中，步骤跳跃、未经检验的短推理链更容易在复杂计算环节出错，在规则验证器下获得 $r_i = 0$ 与负相对优势 $\hat{A}_i < 0$，其生成模式被持续抑制；
2. 少数随机采样出分步推演、中间变量代入验算或中途发现矛盾后重新推导的轨迹，最终得出正确答案的概率显著更高，从而获得 $r_i = 1$ 与正相对优势 $\hat{A}_i > 0$；
3. 在成千上万次批量组内对比更新后，能够系统性提高最终正确率的行为模式（分解子问题、检验中间结论、回溯纠错）通过正优势梯度被不断放大，在策略分布中稳定固化为长思维链推理范式。

### 3.4 6 组采样奖励的 GRPO 相对优势手算

对照下方动图中的数据实例，对同一问题 $q$ 采样 $G = 6$ 条候选输出，执行一次完整的 Z-Score 相对优势手算：

![DeepSeek GRPO群体相对优势](../../assets/gifs/11_grpo_group_advantage.gif)

设规则验证器返回的奖励向量为（答案正确且格式规范为 `1.0`，正确但格式略欠佳为 `0.9`，格式规范但答案错误为 `0.1 / 0.2`，无效回答为 `0.0`）：

$$\mathbf{r} = [1.0,\; 0.1,\; 1.0,\; 0.0,\; 0.9,\; 0.2]$$

1. **计算组内均值 $\mu$**：
   $$\mu = \frac{1.0 + 0.1 + 1.0 + 0.0 + 0.9 + 0.2}{6} = \frac{3.2}{6} \approx 0.5333$$
2. **计算离差与组内标准差 $\sigma$**：
   各样本离差 $r_i - \mu$ 分别为：
   - $o_1, o_3$: $1.0 - 0.5333 = +0.4667$
   - $o_2$: $0.1 - 0.5333 = -0.4333$
   - $o_4$: $0.0 - 0.5333 = -0.5333$
   - $o_5$: $0.9 - 0.5333 = +0.3667$
   - $o_6$: $0.2 - 0.5333 = -0.3333$

   求总体方差（除以 $G = 6$）与标准差：
   $$\sum_{i=1}^6 (r_i - \mu)^2 = 0.4667^2 + (-0.4333)^2 + 0.4667^2 + (-0.5333)^2 + 0.3667^2 + (-0.3333)^2 \approx 1.1533$$
   $$\sigma^2 = \frac{1.1533}{6} \approx 0.1922, \qquad \sigma = \sqrt{0.1922} \approx 0.4384$$
3. **计算相对优势 $\hat{A}_i = (r_i - \mu)/\sigma$**：

| 候选输出 | 原始奖励 $r_i$ | 均值离差 $r_i - \mu$ | 相对优势 $\hat{A}_i$ | 策略梯度更新方向 |
| :--- | :---: | :---: | :---: | :--- |
| **`o1` / `o3`（正确且规范）** | `1.0` | `+0.4667` | `+1.0644` | 正向强更新，提升该推理路径概率 |
| **`o5`（正确但格式微瑕）** | `0.9` | `+0.3667` | `+0.8363` | 正向更新，幅度低于全规范样本 |
| **`o6`（格式对但算错）** | `0.2` | `-0.3333` | `-0.7603` | 负向更新，降低错误路径概率 |
| **`o2`（格式对但算错）** | `0.1` | `-0.4333` | `-0.9884` | 负向较强更新 |
| **`o4`（错误回答）** | `0.0` | `-0.5333` | `-1.2165` | 负向最强更新，抑制生成概率 |

**零和验证**：$1.0644 - 0.9884 + 1.0644 - 1.2165 + 0.8363 - 0.7603 = 0.0000$，组内优势总和严格为零。

---

## 四、NumPy 实现与工程注意点

以下代码摘自 [lab11_mdp_qlearning_grpo.py](../../code_labs/lab11_mdp_qlearning_grpo.py) 的 `part3_ppo_clip_and_grpo()`，使用纯 NumPy 验证 PPO-Clip 四象限截断行为以及 GRPO 在 6 候选输出上的 Softmax 策略演化：

```python
# 1. PPO Clip 截断目标验证（ε = 0.2）
ppo_obj = min(r * A, float(np.clip(r, 1.0 - eps_clip, 1.0 + eps_clip)) * A)

# 2. DeepSeek-R1 GRPO 组内相对优势与策略梯度更新
rewards = np.array([1.0, 0.1, 1.0, 0.0, 0.9, 0.2])
advantages = (rewards - np.mean(rewards)) / (np.std(rewards) + 1e-8)  # 组内 Z-Score 相对优势
# 对 Softmax 策略 π_θ 执行 10 步带 KL 正则的策略梯度更新：
grad = sum(advantages[i] * (one_hot(i) - probs) for i in range(6)) / 6 - 0.02 * theta
theta = theta + lr * grad
```

**实测结果**：运行 `python code_labs/lab11_mdp_qlearning_grpo.py`，Part 3.1 验证了 `r = 0.5, 0.8, 1.0, 1.2, 1.5, 2.0` 在 $A=+1$ 与 $A=-1$ 下的截断值；Part 3.2 对上述 6 条奖励执行 **10 步** GRPO 策略更新后，正确回答组 `{o1, o3, o5}` 的概率总和由初始均匀分布的 `50.00%` 提升至 `98.91%`。

**工程注意点**：
1. **组大小 $G$ 与采样吞吐权衡**：GRPO 省去了 Critic 模型的前反向传播与显存开销，但每个问题需并行生成 $G$ 条较长的候选推理序列（Rollout 成为主要耗时阶段），通常需配合 vLLM/SGLang 等高效 KV-Cache 推理引擎加速采样。
2. **标准差为零时的数值保护**：当组内 $G$ 条样本得分完全一致时，$\sigma = 0$，分母必须添加平滑项（如 `1e-8`）防止除零 `NaN`；同时此类组产生零梯度，在工程实践中常被动态过滤（见思考题 1）。

---

## 五、课后练习与延伸阅读

### 练习 1：全对或全错组的 GRPO 梯度退化（分析题）
在 GRPO 训练过程中，若某道题过易导致采样的 $G = 8$ 条回答全部正确（$r_i$ 全为 `1.0`），或过难导致全部错误（$r_i$ 全为 `0.0`），相对优势 $\hat{A}_i$ 与策略梯度分别是多少？该现象对训练数据调度有何启发？

<details>
<summary>查看解答</summary>

当组内所有样本奖励相等时，$r_i - \mu = 0$，所有样本的相对优势 $\hat{A}_i = 0$，从而导致该组产生的策略梯度严格为零，白白消耗了 $G$ 条长文本推理的算力。
**工程启发**：GRPO 仅在组内同时存在正确与错误样本（即处于模型当前能力边界、奖励方差非零）的题目上能产生有效梯度信号。因此后续改进方法（如 DAPO 中的 Dynamic Sampling）会在采样后动态过滤全对或全错的题目组，集中算力训练中等难度样本。

</details>

### 练习 2：PPO-Clip 分支与梯度开关手算（计算题）
设 $\epsilon = 0.2$，某动作优势 $\hat{A}_t = -2.0$。当新旧策略概率比分别处于 $r_t(\theta) = 0.75$ 与 $r_t(\theta) = 1.30$ 时，分别计算 $\mathcal{L}^{\text{CLIP}}$ 的取值，并判断对 $r_t(\theta)$ 的梯度是否为零。

<details>
<summary>查看解答</summary>

1. 当 $r = 0.75$（坏动作概率已下降超过 $20\%$）：
   $r\hat{A} = 0.75 \times (-2.0) = -1.50$，$\text{clip}(r, 0.8, 1.2)\hat{A} = 0.8 \times (-2.0) = -1.60$。
   取 $\min(-1.50, -1.60) = -1.60$，落在常数截断分支，对 $r$ 的**梯度为 $0$**（停止过度压低该动作概率）。
2. 当 $r = 1.30$（坏动作概率不降反升 $30\%$）：
   $r\hat{A} = 1.30 \times (-2.0) = -2.60$，$\text{clip}(r, 0.8, 1.2)\hat{A} = 1.2 \times (-2.0) = -2.40$。
   取 $\min(-2.60, -2.40) = -2.60$，落在未截断分支 $r\hat{A}$，对 $r$ 的**梯度为 $-2.0 \ne 0$**，保留全额惩罚梯度将其拉回信任域。

</details>

### 练习 3：基线依赖动作 $b(s, a)$ 的偏差分析（推导题）
回到 1.3 节状态基线 $b(s)$ 的无偏性证明，若将基线替换为同时依赖动作的函数 $b(s, a)$，哪一步推导会失效并引入梯度偏差？

<details>
<summary>查看解答</summary>

在证明 $\sum_a \nabla_\theta \pi_\theta(a \mid s) \cdot b(s) = b(s)\nabla_\theta \sum_a \pi_\theta(a \mid s) = 0$ 时，关键步骤在于 $b(s)$ 与求和指标 $a$ 无关，从而可以提取到求和号与求导算子之外。若基线依赖动作 $a$（记为 $b(s, a)$），则无法提出求和号，$\sum_a b(s, a) \nabla_\theta \pi_\theta(a \mid s)$ 通常不为零，从而破坏期望梯度的无偏性。

</details>

### 延伸阅读
- **DeepSeek-R1 技术报告**：[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948)
- **OpenAI Spinning Up — Policy Gradient & PPO**：[https://spinningup.openai.com/](https://spinningup.openai.com/)
- **Lilian Weng 强化学习综述**：[A (Long) Peek into Reinforcement Learning](https://lilianweng.github.io/posts/2018-02-19-rl-overview/)
- **《动手学深度学习》在线教材**：[https://zh.d2l.ai/](https://zh.d2l.ai/)

---

> **导航**：[← 上一节：11.2 Q-Learning 与深度 Q 网络（DQN）](./11_2_Q学习与深度Q网络DQN_经验回放与目标网络的稳定魔法.md) | [返回专栏总目录](../../README.md) | [在线练习中心](../../docs_html/exercises.html) | [下一章：12.1 图神经网络 GNN 与消息传递 →](../12_图神经网络与AI前沿拓展/12_1_图神经网络GNN与消息传递_当数据不再是网格或序列.md)
