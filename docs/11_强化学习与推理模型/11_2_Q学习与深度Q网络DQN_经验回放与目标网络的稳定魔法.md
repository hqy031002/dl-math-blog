> **导航**：[← 上一节：11.1 MDP 与贝尔曼方程](./11_1_马尔可夫决策过程MDP与贝尔曼方程_用递归思想规划未来.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab11_mdp_qlearning_grpo.py`](../../code_labs/lab11_mdp_qlearning_grpo.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：11.3 策略梯度 REINFORCE 到 PPO 与 GRPO →](./11_3_策略梯度REINFORCE到PPO与GRPO_推理大模型如何学会自己思考.md)

# 11.2 Q-Learning 与深度 Q 网络（DQN）：时序差分与稳定训练机制

上一节讨论的价值迭代属于**基于模型的规划（Model-Based Planning）**，它依赖已知的环境转移概率 $P(s' \mid s, a)$ 与奖励函数 $R(s, a, s')$。但在多数实际控制与博弈场景中（如图像输入的电子游戏、物理机器人控制），环境动力学模型 $P$ 无法显式给出，智能体只能通过与环境交互采样转移四元组 $(s, a, r, s')$ 来学习策略，这类方法称为**免模型强化学习（Model-Free RL）**。

本文按以下主线展开：
1. 说明免模型设定下为何必须直接估计动作价值 $Q(s, a)$ 而非状态价值 $V(s)$，并给出 $\epsilon$-Greedy 探索策略的精确概率形式；
2. 对比蒙特卡洛（MC）与时序差分（TD）的方差与实时性差异，推导 Q-Learning 更新规则并完成 $4\times 4$ 网格 2 步手算；
3. 分析高维状态空间下深度 Q 网络（DQN）面临的致命三角问题，重点剖析**经验回放消除样本相关性**与**冻结目标网络稳定 TD 目标**的统计与优化原因；
4. 用 Jensen 不等式推导标准 DQN 的 $\max$ 过高估计偏差，并说明 Double DQN 的解耦机制与 NumPy 代码验证。

---

## 一、免模型设定与探索-利用权衡

### 1.1 为何免模型 RL 需要直接估计 $Q(s, a)$

即使通过采样学出了状态价值函数 $V(s)$，在缺少转移概率模型 $P(s' \mid s, a)$ 的情况下，智能体仍无法直接执行单步贪心决策，因为依据 $V(s)$ 选取最优动作需要计算一步期望：

$$a^* = \arg\max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\big[R(s, a, s') + \gamma V(s')\big]$$

由于上式显式依赖未知的转移分布 $P$，仅持有 $V(s)$ 无法将状态评价转化为动作选择。相反，若直接估计**动作价值函数 $Q(s, a)$**，则每个状态—动作对的长期期望回报已被显式编码，贪心决策退化为仅对当前可用动作取最大值：

$$a^* = \arg\max_{a \in \mathcal{A}} Q(s, a)$$

该过程完全绕开了环境转移概率 $P(s' \mid s, a)$ 的显式建模。

### 1.2 探索-利用困境与 $\epsilon$-Greedy 策略

在交互采样过程中，智能体面临**探索（Exploration）与利用（Exploitation）**的权衡：完全利用当前 $Q$ 表中的最优动作可能因早期估计偏差而长期陷入局部次优解；而过度随机探索则会降低累计收益。

工程中最常用的折中方案是 **$\epsilon$-Greedy 策略**（设探索率 $\epsilon \in (0, 1)$）：以 $1 - \epsilon$ 的概率选择当前估计 Q 值最大的动作，以 $\epsilon$ 的概率在全部 $|\mathcal{A}|$ 个动作中均匀随机采样（其中包含以 $\frac{1}{|\mathcal{A}|}$ 概率再次选中当前最优动作）。合并两种情形，各动作被执行的概率分布为：

$$\pi(a \mid s) = \begin{cases} 1 - \epsilon + \dfrac{\epsilon}{|\mathcal{A}|}, & a = \arg\max_{a'} Q(s, a') \\[8pt] \dfrac{\epsilon}{|\mathcal{A}|}, & \text{其余 } |\mathcal{A}| - 1 \text{ 个动作} \end{cases}$$

**数值核对**：在 $|\mathcal{A}| = 4$（上、下、左、右）且 $\epsilon = 0.2$ 的条件下，若“向右”当前 $Q$ 值最高，则选中“向右”的概率为 $(1 - 0.2) + \frac{0.2}{4} = 0.85$（$85\%$），其余三个方向各自概率为 $\frac{0.2}{4} = 0.05$（$5\%$），总概率 $0.85 + 3 \times 0.05 = 1.00$。

**探索率退火（$\epsilon$ Decay）**：训练初期 $Q$ 值估计误差较大，通常设置较高的初始探索率（如 $\epsilon = 1.0$）以充分遍历状态空间；随着迭代推进，逐步线性或指数衰减至较小的稳态下限（如 $\epsilon = 0.05$）。配套代码 `lab11_mdp_qlearning_grpo.py` 中即采用线性退火策略：`eps = max(0.05, 1.0 - 0.95 * (ep / 260.0))`。

---

## 二、时序差分（TD）与 Q-Learning 算法推导

### 2.1 蒙特卡洛（MC）与时序差分（TD）的统计权衡

在无法获取转移概率 $P$ 时，需要依赖采样轨迹更新 $Q(s, a)$。两类主流无模型估计范式对比如下：

1. **蒙特卡洛法（Monte Carlo, MC）**：
   等待整条轨迹运行至终止状态，计算从时刻 $t$ 到终局的实际折现总回报 $G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k+1}$，再按增量滑动平均更新：
   $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \big[ G_t - Q(s_t, a_t) \big]$$
   MC 的优势是 $G_t$ 为 $Q^\pi(s_t, a_t)$ 的无偏估计；但其存在两项明显缺陷：一是必须等待回合结束才能更新，无法直接处理连续不终止的任务；二是 $G_t$ 累加了后续 $T - t$ 步全部环境随机转移与策略探索的噪声，**方差随轨迹长度迅速增大**，导致收敛较慢。

2. **时序差分法（Temporal Difference, TD）**：
   利用贝尔曼方程的递归结构，仅执行单步交互 $(s_t, a_t, r_{t+1}, s_{t+1})$，将后续未经历的真实回报 $G_{t+1}$ 替换为当前价值网络的估计值（即**自举，Bootstrapping**）：
   - **在线单步更新**：每一步采样后立即执行参数更新，无需等待回合结束；
   - **显著降低方差**：目标值 $r_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a')$ 仅引入单步转移的随机性，屏蔽了后续长路径累积的随机探索方差（代价是自举初期当 $Q$ 不准确时会引入一定的估计偏差）。

### 2.2 Q-Learning 更新公式与 On-Policy / Off-Policy 辨析

由 11.1 节的 $Q$ 版贝尔曼最优方程：

$$Q^*(s, a) = \mathbb{E}_{s' \sim P(\cdot \mid s, a)} \Big[ R(s, a, s') + \gamma \max_{a'} Q^*(s', a') \Big]$$

以单步交互观测样本 $(s, a, r, s')$ 替代期望，得到 **Q-Learning（Watkins, 1989）** 的增量更新公式（若 $s'$ 为终止状态，未来价值项置零）：

$$\boxed{Q(s, a) \;\leftarrow\; Q(s, a) + \alpha \Big[ \underbrace{r + \gamma \max_{a' \in \mathcal{A}} Q(s', a')}_{\text{TD 目标 } y_{\text{TD}}} - \underbrace{Q(s, a)}_{\text{当前估计}} \Big]}$$

其中 $\alpha \in (0, 1]$ 为学习率，$\delta = y_{\text{TD}} - Q(s, a)$ 称为 **TD 误差（TD Error）**。当 $Q$ 逼近 $Q^*$ 时，TD 误差的条件期望收敛至零。

将 Q-Learning 与同属于 TD 家族的 **SARSA** 对照，可以明确区分强化学习的两种采样策略关系：
- **同策略（On-Policy）—— SARSA**：更新式中使用下一时刻按当前行为策略实际选出的动作 $a'$：
  $$Q_{\text{SARSA}}(s, a) \leftarrow Q(s, a) + \alpha \big[ r + \gamma Q(s', a') - Q(s, a) \big]$$
  这意味着目标策略与用于采样交互的行为策略必须一致。若历史数据由包含较高 $\epsilon$ 探索率的旧策略生成，该数据反映的是旧策略的期望回报，不能直接用于当前策略的精确评估。
- **异策略（Off-Policy）—— Q-Learning**：
  - **行为策略（Behavior Policy）**：负责在环境中采集样本，例如带随机性的 $\epsilon$-Greedy 策略或历史策略日志；
  - **目标策略（Target Policy）**：始终以贪心算子 $\max_{a'} Q(s', a')$ 更新价值，评估的是“假设未来严格采取确定性最优动作”时的价值上界。
  由于转移四元组 $(s, a, r, s')$ 仅取决于环境的客观动力学 $P(s' \mid s, a)$ 与 $R$，与当时采集该样本的行为策略无关，因此 Q-Learning 在数学上允许跨策略复用历史样本。这一异策略解耦性质正是 DQN 引入经验回放池的理论依据。

### 2.3 4×4 网格 2 步 Q 表更新手算

沿用 11.1 节与 `lab11_mdp_qlearning_grpo.py` 的 $4 \times 4$ 网格环境：宝藏 `(0, 3)` 奖励 $+10.0$ 并终止（`done=True`），陷阱 `(1, 3)` 奖励 $-10.0$ 并终止，墙体 `(1, 1)` 不可进入，普通移动步费 $r = -0.2$，折扣因子 $\gamma = 0.9$，学习率 $\alpha = 0.5$，所有格子各动作 $Q$ 值初始化为 $0.00$。

- **第 1 步交互**：智能体位于 $s_1 = (0, 2)$，执行动作 $a_1 = \rightarrow$，抵达宝藏 $s'_1 = (0, 3)$，获得 $r_1 = +10.0$，`done = True`。
  1. 当前估计：$Q((0,2), \rightarrow) = 0.00$；
  2. TD 目标（终止状态无后继折扣项）：$y_1 = r_1 + 0 = +10.0$；
  3. TD 误差：$\delta_1 = 10.0 - 0.00 = +10.0$；
  4. 更新 $Q$ 表：$Q_{\text{new}}((0,2), \rightarrow) = 0.00 + 0.5 \times 10.0 = 5.00$。
  此时在 `(0, 2)` 处四个动作的 $Q$ 值为 $[0, 0, 0, 5.00]$，故 $\max_{a'} Q((0,2), a') = 5.00$。

- **第 2 步交互**：新回合中智能体位于 $s_2 = (0, 1)$，执行 $a_2 = \rightarrow$，转移至 $s'_2 = (0, 2)$，获得普通步费 $r_2 = -0.2$，`done = False`。
  1. 当前估计：$Q((0,1), \rightarrow) = 0.00$；
  2. 读取后继状态最优价值：$\max_{a'} Q((0,2), a') = 5.00$；
  3. 计算 TD 目标：$y_2 = r_2 + \gamma \max_{a'} Q((0,2), a') = -0.2 + 0.9 \times 5.00 = -0.2 + 4.50 = 4.30$；
  4. TD 误差：$\delta_2 = 4.30 - 0.00 = +4.30$；
  5. 更新 $Q$ 表：$Q_{\text{new}}((0,1), \rightarrow) = 0.00 + 0.5 \times 4.30 = 2.15$。

无需事先获知转移矩阵 $P$，仅通过两步局部试错与自举，终态高奖励信号已沿路径 `(0, 3) -> (0, 2) -> (0, 1)` 逐格回传。

---

## 三、深度 Q 网络（DQN）：稳定训练机制与 Double DQN

### 3.1 高维状态空间与神经网络参数化

在 $4 \times 4$ 网格中，$Q$ 表仅需 $16 \times 4 = 64$ 个浮点数即可存储。但在视觉输入任务（如 Atari 游戏以连续 4 帧 $84 \times 84$ 灰度图像作为状态 $s$）中，状态空间规模高达 $256^{84 \times 84} \approx 10^{17000}$（远超可观测宇宙约 $10^{80}$ 的原子数量级），且微小像素偏移即对应全新表项，表格法完全失去存储与泛化能力。

**DQN（Deep Q-Network, Mnih et al., 2015）**采用深度神经网络 $Q_\theta(s, a)$ 近似动作价值函数：网络以高维状态 $s$（如图像张量）为输入，一次前向传播并行输出所有 $|\mathcal{A}|$ 个离散动作的预测 $Q$ 值，通过最小化 TD 均方误差训练参数 $\theta$：

$$\mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s')}\left[\frac{1}{2}\Big(r + \gamma \max_{a'} Q_\theta(s', a') - Q_\theta(s, a)\Big)^2\right]$$

### 3.2 RL 致命三角与朴素 DQN 的不稳定根源

将“**函数逼近（Function Approximation）+ 自举（Bootstrapping）+ 异策略（Off-Policy）**”三者结合，在强化学习理论中被称为**致命三角（Deadly Triad）**——三者耦合可能导致价值估计呈指数发散，具体表现为两个工程病灶，DQN 分别给出了对应解决方案：

#### 1. 经验回放（Experience Replay）：消除样本时间相关性与恢复近似 i.i.d.
随机梯度下降（SGD）及其变体（如 Adam）保持低方差平稳收敛的统计前提是：**Mini-Batch 中的样本近似满足独立同分布（i.i.d.）**，从而使小批量梯度 $\frac{1}{B}\sum_{i=1}^B \nabla_\theta \ell_i$ 成为全数据分布真实梯度的无偏、低方差估计。

但在在线交互中，连续时间步采集的样本 $(s_t, a_t, r_t, s_{t+1})$ 与 $(s_{t+1}, a_{t+1}, r_{t+1}, s_{t+2})$ 沿同一条马尔可夫轨迹高度强相关：
- 连续多帧画面内容几乎重叠，且动作奖励分布高度局部化（例如连续数十秒仅向同一方向移动），直接按时间顺序做梯度更新等效于在局部子分布上反复过拟合，会瞬间覆盖网络在其余状态区域已学到的权重（即**灾难性遗忘**），导致梯度方向随轨迹剧烈震荡。
- **经验回放机制**：维护一个固定容量的环形缓冲区（Replay Buffer，容量通常为 $10^5 \sim 10^6$），存储历史转移元组 $(s, a, r, s', \text{done})$。每次参数更新时，从缓冲区中**均匀随机抽取（Uniform Random Sampling）**一个 Mini-Batch（如 $B=32$ 或 $64$）。随机抽样将原本紧邻的时间序列样本打散混合为来自不同历史回合与状态区域的独立样本，**有效消除相邻样本间的序列自相关性**，使单步梯度更新近似满足 i.i.d. 假设，同时让稀有高价值转移被多次复用以提升样本效率。（正因 Q-Learning 是 Off-Policy 算法，旧策略写入缓冲区的客观转移样本仍可用于当前目标策略更新。）

#### 2. 冻结目标网络（Frozen Target Network）：解除移动靶自举耦合
在朴素损失 $\mathcal{L}_{\text{naive}}(\theta) = \frac{1}{2}\big(r + \gamma \max_{a'} Q_\theta(s', a') - Q_\theta(s, a)\big)^2$ 中，回归目标与预测输出共享同一套参数 $\theta$。由于状态 $s$ 与下一状态 $s'$ 的特征高度相似，梯度更新在将 $Q_\theta(s, a)$ 推向目标的同时，也会同向抬高或拉低 $Q_\theta(s', a')$，使目标本身随 $\theta$ 同步移动，形成正反馈震荡发散。

**冻结目标网络机制**：维护两套结构相同但参数分离的网络：
- **在线网络 $Q_\theta$**：实时参与梯度计算与参数更新，负责动作决策；
- **目标网络 $Q_{\theta^-}$**：在连续 $C$ 步（如 $C = 1000$ 步）内冻结参数 $\theta^-$（不计算梯度），仅用于构建静止的监督目标：
  $$y_i = \begin{cases} r_i, & \text{若 } s'_i \text{ 为终止状态} \\ r_i + \gamma \max_{a'} Q_{\theta^-}(s'_i, a'), & \text{否则} \end{cases}$$
  此时目标 $y_i$ 与 $\theta$ 无关，损失函数梯度严格等于标准非线性回归形式：
  $$\mathcal{L}(\theta) = \frac{1}{B}\sum_{i=1}^{B}\frac{1}{2}\Big(y_i - Q_\theta(s_i, a_i)\Big)^2, \qquad \nabla_\theta \mathcal{L}(\theta) = -\frac{1}{B}\sum_{i=1}^{B}\Big(y_i - Q_\theta(s_i, a_i)\Big)\nabla_\theta Q_\theta(s_i, a_i)$$
  每隔 $C$ 步执行一次硬拷贝同步 $\theta^- \leftarrow \theta$（或在连续控制算法 DDPG/SAC 中采用每步指数移动平均软更新 $\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-$，$\tau \approx 0.005$）。

DQN 完整数据与梯度流如下：

```mermaid
flowchart TB
    ENV["环境 s_t"] -->|"ε-Greedy"| ON["在线网络 Q_θ(s,a)"]
    ON -->|"写入 (s,a,r,s',done)"| BUF[("1. 经验回放池<br/>消除时间相关性")]
    BUF -->|"均匀随机 Mini-Batch"| LOSS["TD 损失 ½(y - Q_θ)²"]
    ON -->|"预测 Q_θ"| LOSS
    TGT["2. 冻结目标网络 Q_{θ-}<br/>(冻结 C 步，无梯度)"] -->|"固定靶 y = r + γ max Q_{θ-}"| LOSS
    LOSS -->|"∇_θ L 仅更新 θ"| ON
    ON -.->|"每 C 步同步 θ- ← θ"| TGT
    style BUF fill:#0f766e,stroke:#34d399,color:#fff
    style TGT fill:#7c2d12,stroke:#fb923c,color:#fff
    style ON fill:#0369a1,stroke:#38bdf8,color:#fff
```

### 3.3 过高估计偏差与 Double DQN 解耦

即便结合上述两项稳定机制，标准 DQN 仍存在系统性的**过高估计偏差（Overestimation Bias）**。

设状态 $s'$ 下各动作的真实最优价值均相等（例如 $Q^*(s', a) = 0$），神经网络估计均带有零均值随机误差 $\varepsilon_a$（$\mathbb{E}[\varepsilon_a] = 0$）。若某次 4 个动作的估计值为 $[+0.8, -0.5, +0.2, -0.5]$（均值仍为 $0$），经过 $\max$ 算子挑选后得到 $\max([+0.8, -0.5, +0.2, -0.5]) = +0.8 > 0$。

由凸函数的 **Jensen 不等式**（$\max$ 为下凸函数）：

$$\mathbb{E}\Big[\max_a\big(Q^*(s', a) + \varepsilon_a\big)\Big] \ge \max_a \mathbb{E}\big[Q^*(s', a) + \varepsilon_a\big] = \max_a Q^*(s', a)$$

标准 DQN 使用同一套参数 $\theta^-$ 既负责**选择最大动作**（$\arg\max_{a'}$）又负责**评估该动作的价值**（$Q_{\theta^-}(s', a')$），必然倾向于选中恰好带有正向随机误差的动作并将其正偏差通过自举向历史状态传播。

**Double DQN（van Hasselt et al., 2016）**将“动作选择”与“价值评估”解耦给两套参数：
1. 由在线网络 $\theta$ 选出下一状态最优动作：$a^* = \arg\max_{a'} Q_\theta(s', a')$；
2. 由目标网络 $\theta^-$ 给出该指定动作的客观估值：
   $$y_{\text{DoubleDQN}} = r + \gamma\, Q_{\theta^-}\!\Big(s',\; \arg\max_{a'} Q_\theta(s', a')\Big)$$

由于 $\theta$ 与 $\theta^-$ 在不同时间步更新，两者的估计噪声近似独立。即便 $\theta$ 因正噪声错误选中某个次优动作 $a^*$，该噪声在独立的 $\theta^-$ 上重复出现同向正偏差的概率较低，从而有效抑制了系统性过高估计。

---

## 四、NumPy 实现与工程注意点

以下代码摘自 [lab11_mdp_qlearning_grpo.py](../../code_labs/lab11_mdp_qlearning_grpo.py) 的 `part2_q_learning_training()`，在不依赖任何环境转移概率 $P$ 的条件下，仅靠交互试错完成 4×4 网格求解：

```python
# 完整实验见 ../../code_labs/lab11_mdp_qlearning_grpo.py Part 2
eps = max(0.05, 1.0 - 0.95 * (ep / 260.0))                     # ε-Greedy 线性退火（1.0 -> 0.05）
a = int(rng.integers(0, 4)) if rng.random() < eps else int(np.argmax(Q[s[0], s[1]]))
nxt, rew, done = env_step(s, a)                                # 黑盒环境单步交互（返回 s', r, done）
td_target = rew if done else rew + GAMMA * float(np.max(Q[nxt[0], nxt[1]]))
Q[s[0], s[1], a] += alpha * (td_target - Q[s[0], s[1], a])     # Q-Learning TD 更新
```

**实测验证结果**：运行 `python code_labs/lab11_mdp_qlearning_grpo.py`，Part 2 设置学习率 `alpha = 0.25`，训练 `400` 回合后进行 100 回合纯贪心评估，取得 **100.0% 胜率**，输出 6 步最短路径，起点 $\max_a Q = 5.0859$，与 Part 1 贝尔曼价值迭代精确解偏差 `< 0.0001`。

**工程注意点**：
1. **平局动作打破对称性（Tie-breaking）**：在训练初期全零初始化时，多个动作并列最大 Q 值。标准 `np.argmax` 默认返回索引 `0`，容易导致智能体在探索早期长期偏向固定方向；在实现中应对并列最大 Q 值的动作集合随机采样（如 `lab11` 中使用 `np.flatnonzero(np.isclose(q_s, max_q))` 后随机抽选）。
2. **离散高维与连续动作的边界**：DQN 依赖显式枚举 $\max_{a \in \mathcal{A}} Q_\theta(s, a)$，适合离散且动作数有限的任务（如 Atari 游戏）。当动作空间连续（如机械臂关节力矩）或离散维度极高（如大语言模型十万级词表）时，必须转向下一节介绍的策略梯度方法。

---

## 五、课后练习与延伸阅读

### 练习 1：Q-Learning 与 SARSA 的悬崖行走行为差异（概念题）
在紧邻高额负奖励悬崖（掉落奖励 $-100$）的网格环境中，若均采用 $\epsilon = 0.1$ 的 $\epsilon$-Greedy 策略训练，为什么 Q-Learning 学出的路径紧贴悬崖边缘走最短路，而 SARSA 会收敛到远离悬崖的安全迂回路线？

<details>
<summary>查看解答</summary>

1. **Q-Learning（异策略）**在更新目标中使用 $\max_{a'} Q(s', a')$，评估的是“假设未来始终执行无探索的最优确定性动作”的价值，忽略了训练期 $\epsilon$ 随机探索可能意外掉入悬崖的风险，因此学得贴近悬崖的理论最短路径（但训练期在线平均得分较低）。
2. **SARSA（同策略）**在更新目标中使用实际由 $\epsilon$-Greedy 采样的动作估值 $Q(s', a')$，直接将“以 $\epsilon$ 概率随机踏入悬崖”的期望损失计入贴边状态的价值估计中，从而主动避开悬崖边缘，学得更保守的安全路径。

</details>

### 练习 2：标准 DQN 与 Double DQN 目标值手算（计算题）
设下一状态 $s'$ 有两个动作 $a_1, a_2$，在线网络输出 $Q_\theta(s', \cdot) = [3.0,\; 2.8]$，目标网络输出 $Q_{\theta^-}(s', \cdot) = [2.5,\; 3.4]$。若当前步奖励 $r = -0.2$、$\gamma = 0.9$，分别计算标准 DQN 与 Double DQN 的 TD 目标 $y$。

<details>
<summary>查看解答</summary>

1. **标准 DQN**：直接由目标网络同时负责选动作与估分，$\max(2.5, 3.4) = 3.4$：
   $$y_{\text{DQN}} = -0.2 + 0.9 \times 3.4 = 2.86$$
2. **Double DQN**：先由在线网络确定动作 $a^* = \arg\max([3.0, 2.8]) = a_1$，再读取目标网络对该动作的估值 $Q_{\theta^-}(s', a_1) = 2.5$：
   $$y_{\text{DoubleDQN}} = -0.2 + 0.9 \times 2.5 = 2.05$$
由此可见，Double DQN 避免了单网络选择噪声峰值导致的乐观估计偏差。

</details>

### 练习 3：大语言模型为何不直接采用 DQN 训练（分析题）
请从动作空间规模与生成策略随机性两个角度分析，为什么主流大语言模型对齐（RLHF / 推理强化学习）采用策略梯度方法（PPO / GRPO）而非 DQN？

<details>
<summary>查看解答</summary>

1. **动作空间规模瓶颈**：大语言模型的每步动作是在词表 $\mathcal{V}$（$|\mathcal{V}| \sim 10^5$）中选择下一个 Token，长序列下分支组合呈指数爆炸，且为十万维动作精确估计各自无偏 $Q$ 值极易因高估偏差或采样稀疏导致崩溃；在连续控制任务中 $\max_a$ 甚至无法枚举。
2. **原生随机策略与分布约束需求**：文本生成需要通过 Softmax 概率分布维持多样化探索及与参考模型（Reference Model）之间的 KL 散度约束，直接参数化随机策略 $\pi_\theta(a \mid s)$ 并沿策略梯度方向优化更加自然且稳定。

</details>

### 延伸阅读
- **OpenAI Spinning Up in Deep RL**：[https://spinningup.openai.com/](https://spinningup.openai.com/)
- **Lilian Weng 强化学习综述**：[A (Long) Peek into Reinforcement Learning](https://lilianweng.github.io/posts/2018-02-19-rl-overview/)
- **《动手学深度学习》在线教材**：[https://zh.d2l.ai/](https://zh.d2l.ai/)

---

> **导航**：[← 上一节：11.1 MDP 与贝尔曼方程](./11_1_马尔可夫决策过程MDP与贝尔曼方程_用递归思想规划未来.md) | [返回专栏总目录](../../README.md) | [在线练习中心](../../docs_html/exercises.html) | [下一节：11.3 策略梯度 REINFORCE 到 PPO 与 GRPO →](./11_3_策略梯度REINFORCE到PPO与GRPO_推理大模型如何学会自己思考.md)
