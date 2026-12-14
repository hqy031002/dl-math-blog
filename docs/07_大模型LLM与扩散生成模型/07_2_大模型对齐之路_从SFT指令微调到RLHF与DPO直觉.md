> **导航**：[← 上一节：07.1 大语言模型原理：BPE 分词、自回归预训练、采样温度与 KV Cache](./07_1_大语言模型原理_BPE分词_自回归预训练_采样温度与KVCache.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab07_llm_sampling_diffusion.py`](../../code_labs/lab07_llm_sampling_diffusion.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：07.3 扩散生成模型入门：从加噪破坏到一步步去噪创造图像 →](./07_3_扩散生成模型入门_从加噪破坏到一步步去噪创造图像.md)

# 07.2 大模型对齐之路：从 SFT 指令微调到 RLHF 与 DPO

经过海量语料自回归预训练得到的基座模型（Base Model）虽然具备丰富的语言和世界知识，但其训练目标仅为“延续前文分布”。当输入一个问题时，基座模型常会沿着互联网语料风格继续生成类似的问题列表，而不是直接作答，也缺乏边界约束与安全拒答能力。

为了使模型满足**有用（Helpful）、诚实（Honest）、无害（Harmless）**的对齐要求，工业界形成了**后训练（Post-Training / Alignment）**标准流程：首先通过 **SFT（监督微调）** 与 **LoRA（低秩适配）** 建立指令遵循与对话格式，随后利用 **RLHF（基于人类反馈的强化学习）** 或 **DPO（直接偏好优化）** 对齐人类偏好排序。本文完整推演各阶段的数学形式、LoRA 梯度初始化条件以及 DPO 闭式替换的代数过程。

---

## 一、后训练三阶段动机与全局流程

### 1.1 为什么 SFT 之后仍需偏好对齐

SFT 使用人工编写或筛选的高质量问答对进行监督微调，能高效激活模型的对话模式。但仅依赖 SFT 存在两项局限：
1. **生成成本高**：为复杂推理、代码或开放写作场景人工撰写大量无瑕疵的参考答案代价高昂；相比之下，让标注员对模型生成的两条回答 $(y_w, y_l)$ 进行优劣排序要容易得多。
2. **缺乏负样本惩罚**：SFT 的交叉熵损失只提高标准答案中词元的似然度，并不直接告诉模型应当抑制哪些表面通顺但事实错误或存在风险的回答。

为此引入基于成对偏好数据的对齐方法：**RLHF** 先依据偏好数据训练独立的奖励模型（Reward Model），再通过 PPO 强化学习优化策略模型；**DPO** 则进一步利用最优策略的解析解形式，消去配分函数与显式奖励模型，直接以分类式目标完成偏好优化。

### 1.2 后训练对齐全景流程图

```mermaid
flowchart TB
    PRE["阶段 0: 海量无标注文本预训练<br/>Next-Token Prediction -> 基座模型 Base Model<br/>(具备知识但仅做条件续写)"] --> SFT["阶段 1: SFT 监督微调 (可选 LoRA 降本)<br/>高质量对话问答对, 仅对 Assistant 回答算 Loss<br/>-> 得到 SFT 模型 (π_ref)"]

    SFT --> SPLIT{"阶段 2: 人类偏好对齐<br/>数据: 同一问题 x 的胜出/落败回答 (y_w, y_l)"}

    subgraph RLHF_PATH["经典路线: RLHF (两步走, 显存开销较大)"]
        direction TB
        RM["2A. 训练独立奖励模型 RM (r_φ)<br/>Bradley-Terry 排序损失: -ln σ(r_w - r_l)"] --> PPO["2B. PPO 强化学习策略优化<br/>最大化: r_φ(x, y) - β * KL(π_θ || π_ref)<br/>(KL 惩罚防止策略偏离参考分布)"]
    end

    subgraph DPO_PATH["简化路线: DPO (单阶段直接优化, 无独立 RM)"]
        direction TB
        DPO["直接偏好优化 DPO<br/>隐式奖励: r = β ln(π_θ / π_ref)<br/>对比式损失直接提高 y_w 相对概率、压低 y_l"]
    end

    SPLIT --> RM
    SPLIT --> DPO
    PPO --> FINAL["最终对齐模型: 有用 / 诚实 / 无害的 Chat LLM"]
    DPO --> FINAL
```

---

## 二、SFT 指令微调与 LoRA 低秩适配

### 2.1 SFT 监督微调与 Prompt Loss Masking

在 SFT 数据中，每条对话样本通过特殊角色标记拼接为统一序列：

$$\underbrace{\texttt{<|user|>}\;\; x_1, x_2, \dots, x_m\;\; \texttt{<|assistant|>}}_{x\;\text{(Prompt 提问部分, 长度 } m)} \;\; \underbrace{y_1, y_2, \dots, y_k\;\; \texttt{<|end|>}}_{y\;\text{(Answer 回答部分, 长度 } k)}$$

虽然模型在整段序列上执行前向计算，但交叉熵损失仅作用于回答部分 $y$，提问部分 $x$ 的损失掩码置零（Prompt Loss Masking）：

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{k} \sum_{t=1}^{k} \ln P_\theta\!\left(y_t \mid x,\; y_{<t}\right)$$

这样做的原因是避免模型消耗参数去拟合用户提问的语言分布，而将全部梯度更新集中在“给定提问条件，生成合规回答”的映射上。PyTorch 实现中通常将 `labels` 张量对应 Prompt 位置的索引设为 `-100`，`CrossEntropyLoss(ignore_index=-100)` 即可自动忽略该部分损失。

### 2.2 LoRA 矩阵分解、压缩比与初始化梯度验证

在 7B 至 70B 量级模型上执行全量微调，需要同时存储全量权重、梯度及优化器状态，显存门槛极高。**LoRA（Low-Rank Adaptation，Hu et al., 2021）**基于权重微调增量具备低内在秩（Intrinsic Rank）的观察，冻结原始预训练权重 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，仅训练旁路的两个低秩矩阵乘积 $\Delta W = B A$：

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r}\, B A x$$

其中 $A \in \mathbb{R}^{r \times d_{\text{in}}}$，$B \in \mathbb{R}^{d_{\text{out}} \times r}$，秩 $r \ll \min(d_{\text{in}}, d_{\text{out}})$（典型值 $r = 4, 8, 16$），$\alpha$ 为缩放超参数，用于解耦秩 $r$ 变化对有效学习率的影响。

**1. 参数压缩比手算**：设 $d_{\text{in}} = d_{\text{out}} = 4096$，$r = 8$：
- 全量微调参数量：$N_{\text{full}} = 4096 \times 4096 = 16{,}777{,}216$（约 $1678$ 万）；
- LoRA 可训练参数量：$N_{\text{LoRA}} = 8 \times 4096 + 4096 \times 8 = 65{,}536$（约 $6.55$ 万）；
- 占比：$\frac{65{,}536}{16{,}777{,}216} = \frac{1}{256} \approx 0.39\%$，可训练参数减少 $99.61\%$。

**2. 初始化方式与反向梯度推导**：设增量输出 $u = B A x$（暂略标量系数），上游梯度为 $g = \frac{\partial \mathcal{L}}{\partial u} \in \mathbb{R}^{d_{\text{out}}}$，由矩阵求导法则可得：

$$\frac{\partial \mathcal{L}}{\partial B} = g (A x)^T, \qquad \frac{\partial \mathcal{L}}{\partial A} = B^T g x^T$$

对比三种初始化方案：
1. **$A, B$ 均随机初始化**：初始前向步 $BA \ne 0$，会立刻对预训练基座分布施加随机扰动；
2. **$A = 0,\; B = 0$（全零初始化）**：第 0 步无损，但代入梯度公式后，$\frac{\partial \mathcal{L}}{\partial B} = g (0)^T = 0$ 且 $\frac{\partial \mathcal{L}}{\partial A} = 0^T g x^T = 0$，两矩阵梯度恒为零，无法启动训练；
3. **$A \sim \mathcal{N}(0, \sigma^2),\; B = 0$（LoRA 标准初始化）**：第 0 步 $\Delta W = B A = 0$，输出与基座模型严格一致；第 1 步反向传播时，虽然 $\frac{\partial \mathcal{L}}{\partial A} = 0$，但 $\frac{\partial \mathcal{L}}{\partial B} = g (Ax)^T \ne 0$，更新 $B$ 为非零矩阵后，第 2 步起 $A$ 即可获得有效梯度。

此外，训练完成后可将低秩增量离线合并回主权重：$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$，从而在部署推理时消除任何旁路计算延迟。

---

## 三、RLHF 核心数学与 DPO 闭式替换代数推导

### 3.1 Bradley-Terry 奖励模型与 PPO-KL 目标

给定提示词 $x$ 及偏好对 $(y_w, y_l)$（$y_w$ 表示人类偏好胜出回答，$y_l$ 表示落败回答），奖励模型 $r_\phi(x, y) \in \mathbb{R}$ 为回答输出标量评分。依据 **Bradley-Terry 成对比较模型**，$y_w$ 优于 $y_l$ 的概率定义为分差的 Sigmoid 映射：

$$P_\phi(y_w \succ y_l \mid x) = \sigma\!\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) = \frac{1}{1 + \exp\!\big(-(r_\phi(x, y_w) - r_\phi(x, y_l))\big)}$$

对偏好数据集 $\mathcal{D}$ 最小化负对数似然，即得到奖励模型训练损失：

$$\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\ln \sigma\!\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\right]$$

**数值直觉验算**：
- 判对方向（$r_w = 2.0,\; r_l = 0.5$，$\Delta r = +1.5$）：$\sigma(1.5) \approx 0.8176$，损失 $-\ln(0.8176) \approx 0.2014$；
- 判反方向（$r_w = 0.5,\; r_l = 2.0$，$\Delta r = -1.5$）：$\sigma(-1.5) \approx 0.1824$，损失 $-\ln(0.1824) \approx 1.7014$，产生显著更高的惩罚梯度。

训练完 $r_\phi$ 后将其冻结，在 RLHF 阶段使用 PPO 优化策略模型 $\pi_\theta$，目标为最大化期望奖励并施加相对参考策略 $\pi_{\text{ref}}$（SFT 模型）的 KL 散度约束：

$$\max_{\pi_\theta}\; \mathbb{E}_{x \sim \mathcal{D},\; y \sim \pi_\theta(\cdot \mid x)}\!\left[r_\phi(x, y) - \beta\, \ln \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right] = \max_{\pi_\theta}\; \mathbb{E}_{x}\!\left[\mathbb{E}_{y \sim \pi_\theta}\!\big[r_\phi(x, y)\big] - \beta\, D_{\mathrm{KL}}\!\big(\pi_\theta(\cdot \mid x)\,\|\,\pi_{\text{ref}}(\cdot \mid x)\big)\right]$$

其中 $\beta > 0$ 控制约束强度。KL 散度项用于防止策略过度迎合奖励模型的近似漏洞（Reward Hacking），抑制策略生成偏离自然语言分布的异常高频模板或乱码。

### 3.2 DPO 闭式替换与代数展开推导

2023 年斯坦福团队提出的 **DPO（Direct Preference Optimization，Rafailov et al.）** 指出，无需训练独立奖励模型与运行强化学习循环，通过代数替换即可直接从偏好对优化策略 $\pi_\theta$。以下逐步展开推导：

**第 1 步：求解带 KL 约束目标的最优解析策略 $\pi^*$**

将上述 RLHF 目标函数改写为对固定 $x$ 的最小化问题（整体取负并除以 $\beta$）：

$$\min_{\pi}\; \mathbb{E}_{y \sim \pi(\cdot \mid x)}\!\left[\ln \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - \frac{1}{\beta} r(x, y)\right]$$

定义只依赖输入 $x$ 的归一化配分函数（Partition Function）：

$$Z(x) = \sum_{y} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$$

并构造辅助概率分布 $\pi^*(y \mid x) \triangleq \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$。利用对数代数恒等式展开原目标函数中的被积项：

$$\begin{aligned}
\ln \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - \frac{1}{\beta} r(x, y) &= \ln \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)} \\
&= \ln \frac{\pi(y \mid x)}{Z(x) \, \pi^*(y \mid x)} \\
&= \ln \frac{\pi(y \mid x)}{\pi^*(y \mid x)} - \ln Z(x)
\end{aligned}$$

对 $y \sim \pi(\cdot \mid x)$ 取期望，由于 $\ln Z(x)$ 与 $\pi$ 无关，优化问题严格等价于：

$$\min_{\pi}\; D_{\mathrm{KL}}\!\big(\pi(\cdot \mid x)\,\|\,\pi^*(\cdot \mid x)\big) - \ln Z(x)$$

依据 KL 散度的非负性，当且仅当 $\pi = \pi^*$ 时取全局最小值 $0$。故最优策略具有唯一闭式表达：

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$$

**第 2 步：反解奖励函数 $r(x, y)$**

对最优策略闭式解两边同除以 $\pi_{\text{ref}}(y \mid x)$ 并乘以 $Z(x)$，随后两边取自然对数 $\ln$ 并乘以 $\beta$，可得隐式奖励表示：

$$r(x, y) = \beta \ln \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \ln Z(x)$$

**第 3 步：代入 Bradley-Terry 模型消去配分函数 $Z(x)$**

配分函数 $Z(x)$ 涉及对整个回答空间求和，直接计算不可行。但对于同一提示词 $x$ 下的成对回答 $y_w$ 与 $y_l$，$Z(x)$ 完全相同，相减时该项精确抵消：

$$\begin{aligned}
r(x, y_w) - r(x, y_l) &= \left(\beta \ln \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} + \cancel{\beta \ln Z(x)}\right) - \left(\beta \ln \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} + \cancel{\beta \ln Z(x)}\right) \\
&= \beta \ln \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \ln \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
\end{aligned}$$

将该差值直接代回 Bradley-Terry 负对数似然损失，并用可训练参数化策略 $\pi_\theta$ 替代 $\pi^*$，即得到 **DPO 损失函数**：

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\ln \sigma\!\left(\beta \ln \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \ln \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

**第 4 步：具体数值手算 DPO 损失**

取 $\beta = 0.1$，某偏好对的序列对数概率之和为：
- 参考模型 $\pi_{\text{ref}}$：$\ln \pi_{\text{ref}}(y_w \mid x) = -10.0$，$\ln \pi_{\text{ref}}(y_l \mid x) = -10.0$；
- 当前模型 $\pi_\theta$：$\ln \pi_\theta(y_w \mid x) = -8.0$，$\ln \pi_\theta(y_l \mid x) = -13.0$。

代入计算：
1. 胜出回答隐式奖励：$\hat{r}_w = 0.1 \times (-8.0 - (-10.0)) = +0.20$；
2. 落败回答隐式奖励：$\hat{r}_l = 0.1 \times (-13.0 - (-10.0)) = -0.30$；
3. 隐式奖励差值：$\Delta \hat{r} = 0.20 - (-0.30) = +0.50$；
4. 损失值：$\sigma(0.50) = \frac{1}{1 + e^{-0.50}} \approx 0.6225$，$\mathcal{L}_{\text{DPO}} = -\ln(0.6225) \approx 0.4741$。

对 $\mathcal{L}_{\text{DPO}}$ 求导可得到自适应加权系数 $\sigma(\hat{r}_l - \hat{r}_w)$：当模型对错误样本赋分高于正确样本时，权重接近 $1$ 以加大惩罚梯度；当偏好间隔已明确拉开时，权重趋近于 $0$ 以抑制过拟合。

---

## 四、NumPy 实现与工程注意点

以下代码用纯 NumPy 实现 LoRA 无损初始化与离线合并、以及 DPO 损失与动态梯度权重计算。完整第 07 章实验代码请见 [`lab07_llm_sampling_diffusion.py`](../../code_labs/lab07_llm_sampling_diffusion.py)。

```python
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class LoRALinear:
    """纯 NumPy 演示 LoRA 线性层: y = (W0 + (alpha/r) * B @ A) @ x"""
    def __init__(self, d_in, d_out, r=8, alpha=16.0, seed=42):
        rng = np.random.default_rng(seed)
        self.W0 = rng.standard_normal((d_out, d_in)) * 0.02  # 冻结的预训练权重矩阵
        self.A = rng.standard_normal((r, d_in)) * 0.01       # 高斯初始化
        self.B = np.zeros((d_out, r))                        # 全零初始化, 保证初始增量为零
        self.scale = alpha / r

    def forward(self, x):
        return self.W0 @ x + self.scale * (self.B @ (self.A @ x))

    def merge_and_forward(self, x):
        # 推理前将低秩增量合并回 W0, 消除旁路推理延迟
        W_merged = self.W0 + self.scale * (self.B @ self.A)
        return W_merged @ x


def dpo_loss_and_metrics(pi_logp_w, pi_logp_l, ref_logp_w, ref_logp_l, beta=0.1):
    """
    严格映射 DPO 损失函数:
    L = -ln sigmoid(beta * (log(pi_w/ref_w) - log(pi_l/ref_l)))
    """
    r_w = beta * (pi_logp_w - ref_logp_w)       # 胜出回答的隐式奖励
    r_l = beta * (pi_logp_l - ref_logp_l)       # 落败回答的隐式奖励
    margin = r_w - r_l                          # 隐式奖励差值
    loss = -np.log(sigmoid(margin))
    grad_weight = sigmoid(-margin)              # 错误越严重, 纠错梯度权重越接近 1
    return loss, r_w, r_l, grad_weight


if __name__ == "__main__":
    # 1. 验证 LoRA 参数压缩比与起步无损性
    d_in, d_out, r = 4096, 4096, 8
    lora = LoRALinear(d_in, d_out, r=r, alpha=16.0)
    x = np.random.randn(d_in)
    diff_init = np.max(np.abs(lora.forward(x) - lora.W0 @ x))
    ratio = (lora.A.size + lora.B.size) / lora.W0.size * 100
    print(f"LoRA 可训练参数占比: {ratio:.4f}% (压缩了 {100 - ratio:.2f}%)")
    print(f"第 0 步起步输出与基座最大误差: {diff_init:.2e}")

    # 模拟训练更新 B 之后, 验证离线合并等价性
    lora.B += 0.05
    diff_merge = np.max(np.abs(lora.forward(x) - lora.merge_and_forward(x)))
    print(f"离线合并后推理输出最大误差: {diff_merge:.2e}")

    # 2. 验证本节 DPO 数值手算示例
    loss, r_w, r_l, gw = dpo_loss_and_metrics(
        pi_logp_w=-8.0, pi_logp_l=-13.0,
        ref_logp_w=-10.0, ref_logp_l=-10.0, beta=0.1
    )
    print(f"\nDPO 数值验证: r_w={r_w:.2f}, r_l={r_l:.2f}, Loss={loss:.4f}, 纠错权重={gw:.4f}")
```

**工程注意点**：
1. **SFT 的知识边界**：模型的世界知识主要来自预训练语料，SFT（如 LIMA 研究表明约 1000 条精选样本即可激发出规范对话形态）主要重塑交互格式与表达风格。若依赖 SFT 强制注入大量未见事实知识，反而容易破坏分布校准、诱发幻觉；新增事实知识优先采用 RAG 检索或继续预训练（CPT）。
2. **LoRA 挂载层选择**：早期研究仅在注意力层的 $W^Q, W^V$ 挂载 LoRA；后续实证（如 QLoRA）表明，将 LoRA 同时挂载到所有注意力投影与 FFN 线性层上，在低秩预算下性能明显更接近全量微调。
3. **离线偏好优化（DPO）与在线强化学习（PPO / GRPO）的适用场景**：DPO 适合基于固定对话偏好对进行稳定低成本对齐；而在数学推理、代码竞赛等存在确定性自动验证器的任务中，以 **GRPO** 为代表的在线（On-Policy）强化学习算法允许模型动态探索推理路径，往往能取得更高的推理上限。

---

## 五、课后练习与延伸阅读

### 练习 1：LoRA 矩阵秩与参数计算（数学计算）
已知某线性层权重 $W_0 \in \mathbb{R}^{2048 \times 1024}$。若采用秩 $r = 16$ 的 LoRA 适配，则增量矩阵 $\Delta W = BA$ 的秩最大不超过多少？可训练参数量相比全量微调减少了多少百分比？

<details>
<summary>查看解答</summary>

- 由矩阵乘积秩不等式 $\mathrm{rank}(BA) \le \min(\mathrm{rank}(B), \mathrm{rank}(A)) \le r$，增量矩阵 $\Delta W$ 的秩最大不超过 $16$。
- 全量参数量：$2048 \times 1024 = 2{,}097{,}152$。
- LoRA 参数量：$A(16 \times 1024) + B(2048 \times 16) = 16{,}384 + 32{,}768 = 49{,}152$。
- 占比：$49{,}152 / 2{,}097{,}152 = 2.34375\%$，因此可训练参数量减少了 $97.66\%$。

</details>

### 练习 2：DPO 的似然偏移问题（机制分析）
在 DPO 损失函数 $-\ln \sigma\!\left(\beta \ln \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \ln \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)$ 中，若训练过程出现好回答的概率 $\pi_\theta(y_w|x)$ 下降、但坏回答的概率 $\pi_\theta(y_l|x)$ 下降幅度更大的情况，DPO 损失值会减小吗？这在实践中会带来什么问题？

<details>
<summary>查看解答</summary>

- **DPO 损失会减小**：因为损失函数仅取决于对数概率比之差 $\ln \pi_\theta(y_w|x) - \ln \pi_\theta(y_l|x)$。只要 $\ln \pi_\theta(y_l|x)$ 的下降幅度大于 $\ln \pi_\theta(y_w|x)$ 的下降幅度，差值仍会增大，从而使损失值继续下降。
- **实践隐患**：该现象称为 **Likelihood Displacement（似然偏移）**。模型可能将概率质量转移到既非 $y_w$ 也非 $y_l$ 的分布区域，引发回答质量退化或风格异常。工程上常采用在 DPO 目标中叠加小权重 SFT 损失（如 RPO / CPO 等变体）的方式维持 $y_w$ 的绝对概率。

</details>

### 延伸阅读
- 《动手学深度学习》在线中文教材：[Dive into Deep Learning (zh.d2l.ai)](https://zh.d2l.ai/)
- Jay Alammar 图解大模型系列：[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- 3Blue1Brown 深度学习视觉系列：[3Blue1Brown: Neural Networks Playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)

---

> **导航**：[← 上一节：07.1 大语言模型原理：BPE 分词、自回归预训练、采样温度与 KV Cache](./07_1_大语言模型原理_BPE分词_自回归预训练_采样温度与KVCache.md) | [返回专栏总目录](../../README.md) | [在线练习中心](../../docs_html/exercises.html) | [下一节：07.3 扩散生成模型入门：从加噪破坏到一步步去噪创造图像 →](./07_3_扩散生成模型入门_从加噪破坏到一步步去噪创造图像.md)
