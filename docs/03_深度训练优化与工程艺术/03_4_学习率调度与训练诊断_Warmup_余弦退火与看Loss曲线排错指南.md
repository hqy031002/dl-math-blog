> **导航**：[← 上一节：03.3 Dropout 与权重衰减](./03_3_Dropout与权重衰减_深度网络如何防止死记硬背.md) | [返回专栏总目录](../../README.md) | **当前：第 03 章 · 第 04 节** | [配套源码：`lab03_optimizers_bn_dropout.py`](../../code_labs/lab03_optimizers_bn_dropout.py) | [在线练习中心](../../docs_html/exercises.html) | [下一章：04.1 卷积的直觉与数学 →](../04_卷积神经网络CNN/04_1_卷积的直觉与数学_局部连接_权值共享与感受野.md)

# 03.4 学习率调度与训练诊断：Warmup、余弦退火与 Loss 曲线排错

学习率 $\eta$ 是神经网络优化中最敏感的超参数之一。即使选定了 AdamW 优化器并配置了归一化与正则化层，将学习率全程固定为单一常数通常也难以兼顾前期的全局探索效率与后期的局部收敛精度。

本文分为学习率调度与训练诊断两部分：
1. 分析固定学习率在优化早期与后期的矛盾，引入动态学习率调度；
2. 从早期梯度分布冲击与 Adam 二阶矩小样本高方差两方面解释线性 Warmup 的数学必要性；
3. 推导余弦退火（Cosine Annealing）公式并完成 5 个关键进度节点的手算，横向对比四大主流调度器；
4. 构建基于 `Train Loss` 与 `Val Loss` 曲线的 6 类经典训练故障决策树与排查清单；
5. 提供纯 NumPy 调度器对比代码与常见工程注意点。

---

## 一、问题引入：固定学习率的收敛矛盾

在非凸高维优化过程中，训练不同阶段对步长的要求存在根本矛盾：
- **训练前期**：参数距离最优点较远，此时较大的步长可以加快穿越平坦高原区，且适度的更新噪声有助于跨过损失面上的浅层局部极小值或鞍点；
- **训练后期**：参数已经进入局部极小值邻域。在 Mini-Batch SGD 中，由于小批量梯度估计始终存在采样方差，固定不变的较大学习率会导致参数在极小值附近持续震荡（收敛误差半径正比于 $\eta$），无法稳定落入谷底。

因此，工程上通常使学习率 $\eta_t$ 随训练步数 $t$ 动态调整，即**学习率调度器（Learning Rate Scheduler）**。下图对比了不同调度策略下的学习率变化曲线与最终收敛过程：

![学习率调度曲线与收敛对比](../../assets/gifs/03_lr_schedules.gif)

---

## 二、Warmup 预热与余弦退火的数学原理

### 2.1 Warmup 预热：为什么训练初期不直接采用峰值学习率

在 Transformer、ViT 与现代大型 CNN 训练中，最初 $1\% \sim 5\%$ 的迭代步数通常采用**线性预热（Linear Warmup）**，将学习率从接近 $0$ 线性提升至目标峰值 $\eta_{\max}$：

$$\eta_t = \eta_{\max} \cdot \frac{t}{T_{\text{warm}}}, \qquad 1 \le t \le T_{\text{warm}}$$

采用 Warmup 主要有两条数学依据：

1. **抑制随机初始化初期的剧烈梯度冲击**
   在迭代第 $0$ 步时，网络权重均为随机采样结果，模型预测输出接近均匀噪声或无序分布，初期几个 mini-batch 的损失值和梯度模长往往显著偏大且方向随机。如果第 $1$ 步直接使用峰值学习率 $\eta_{\max}$，单步过大的参数偏移容易将大量神经元推入激活函数饱和区（例如使大量 ReLU 神经元权重偏负而永久停止激活，或使注意力打分 $QK^\top / \sqrt{d_k}$ 极端化导致 Softmax 梯度趋近于 $0$）。

2. **缓解 Adam 二阶矩在早期的小样本高方差陷阱**
   回顾 03.1 节的 Adam 更新式：
   $$\theta_{t+1} = \theta_t - \eta_t \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
   虽然偏差修正项 $(1 - \beta_2^t)$ 保证了 $\mathbb{E}[\hat{v}_t] = \mathbb{E}[g^2]$ 的**期望无偏性**，但并**不能降低估计方差**。当 $t = 1, 2, 3$ 时，$\hat{v}_t$ 实质上仅由 $1 \sim 3$ 个 mini-batch 估计得出，样本方差极大。若前几个 batch 碰巧梯度较小导致 $\hat{v}_t$ 偏小，紧接着某一步出现较大梯度时，比值 $\frac{\hat{m}_t}{\sqrt{\hat{v}_t}}$ 会产生异常大幅度的跳变。通过前 $T_{\text{warm}}$ 步缓慢增大 $\eta_t$，可以使 Adam 先累积足够数量的梯度样本以稳定二阶矩分母估计，再进入全速优化。

---

### 2.2 余弦退火公式拆解与手算示例

预热结束后，余弦退火（Cosine Annealing，Loshchilov & Hutter, ICLR 2017）按余弦半周期将学习率从 $\eta_{\max}$ 平滑降至 $\eta_{\min}$（常设为 $\eta_{\max}$ 的 $1\% \sim 10\%$ 或 $0$）。设余弦衰减阶段总步数为 $T$，当前衰减步为 $t \in [0, T]$：

$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{t}{T}\pi\right)\right)$$

按结构逐项分析其衰减曲线形状：
1. 相位 $\frac{t}{T}\pi$ 随着进度 $\frac{t}{T}$ 从 $0$ 线性变化到 $\pi$；
2. $\cos\left(\frac{t}{T}\pi\right)$ 从 $+1$ 单调降至 $-1$；
3. $\frac{1}{2}\left(1 + \cos\left(\frac{t}{T}\pi\right)\right)$ 将区间线性映射到 $[1, 0]$，作为归一化的衰减权重；
4. 观察该曲线的导数（变化速率）$\frac{d\eta_t}{dt} \propto -\sin\left(\frac{t}{T}\pi\right)$：
   - **前期（$t \approx 0$）**：$\sin(0) = 0$，学习率维持在 $\eta_{\max}$ 附近缓慢下降，支持大步探索；
   - **中期（$t \approx T/2$）**：$\sin(\pi/2) = 1$，下降速率达到最大，快速收窄步长；
   - **后期（$t \approx T$）**：$\sin(\pi) = 0$，学习率贴近 $\eta_{\min}$ 平缓收尾，有利于参数精细收敛到平坦极小值且无阶梯跳变。

#### 手算示例
设 $\eta_{\max} = 0.1$，$\eta_{\min} = 0.002$，$T = 100$。跨度 $\eta_{\max} - \eta_{\min} = 0.098$，半跨度为 $0.049$。计算 5 个关键进度节点：

| 步数 $t$ | 进度 $t/T$ | 角度 $\frac{t}{T}\pi$ | $\cos\left(\frac{t}{T}\pi\right)$ | 计算过程 | 学习率 $\eta_t$ |
| :---: | :---: | :---: | :---: | :--- | :---: |
| $0$ | $0\%$ | $0$ | $+1.0000$ | $0.002 + 0.049 \times (1 + 1)$ | $0.1000$ |
| $25$ | $25\%$ | $\pi/4$ | $+\frac{\sqrt{2}}{2} \approx +0.7071$ | $0.002 + 0.049 \times 1.7071$ | $0.0856$ |
| $50$ | $50\%$ | $\pi/2$ | $0.0000$ | $0.002 + 0.049 \times 1.0000$ | $0.0510$ |
| $75$ | $75\%$ | $3\pi/4$ | $-\frac{\sqrt{2}}{2} \approx -0.7071$ | $0.002 + 0.049 \times 0.2929$ | $0.0164$ |
| $100$ | $100\%$ | $\pi$ | $-1.0000$ | $0.002 + 0.049 \times (1 - 1)$ | $0.0020$ |

前 $25\%$ 步数仅下降 $0.0144$，中间 $50\%$ 步数下降 $0.0692$，最后 $25\%$ 步数再缓降 $0.0144$，呈现典型的“缓—急—缓”形态。

---

### 2.3 四大经典学习率调度器横向对比

| 调度策略 | 数学形式 / 变化规律 | 主要优势 | 局限性 | 典型应用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Step Decay**（阶梯衰减） | 每隔 $S$ 步或轮乘以 $\gamma$：$\eta_t = \eta_0 \cdot \gamma^{\lfloor t/S \rfloor}$ | 实现简单，每次衰减后验证精度常出现台阶式提升 | 需手动设定多个衰减节点（如第 30、60、90 轮） | 早期 ResNet / VGG 标准训练配置 |
| **Warmup + Cosine**（预热+余弦） | 前期线性爬坡至 $\eta_{\max}$，随后余弦衰减至 $\eta_{\min}$ | 仅需设置总步数 $T$ 与峰值 $\eta_{\max}$，曲线平滑且收敛稳定性高 | 需要提前确定总训练步数 $T$ | Transformer、ViT、大语言模型与扩散模型主流方案 |
| **OneCycleLR**（单周期策略） | 学习率由低升至极大峰值再降至极小值（同时反向调节动量） | 中期高学习率起到强隐式正则化效果，常可显著缩短训练轮数 | 峰值学习率需先通过 LR Range Test 确定 | 限时训练竞赛与快速迁移微调 |
| **ReduceLROnPlateau**（平台自适应） | 监控验证集损失，若连续 $K$ 轮无改善则按因子打折（如 $\times 0.5$） | 无需预先知道总步数 $T$，按实际收敛进度触发 | 容易受验证集小批噪声影响而过早触发衰减 | 小数据集表格任务或基线探索实验 |

---

## 三、看 Loss 曲线诊断排错指南

训练过程中的 `Train Loss` 与 `Val Loss` 曲线是判断模型优化状态最直接的观测指标。以下汇总了工程中最常见的 6 类训练故障及其数学成因与排查方案。

### 3.1 Loss 曲线故障诊断决策树

```mermaid
flowchart TD
    S["检查 Train Loss 与 Val Loss 曲线"] --> Q1{"Loss 出现 NaN / Inf<br/>或指数级发散？"}
    Q1 -->|"是"| F1["故障 1：梯度爆炸 / 数值溢出<br/>降 lr 10倍 + 加梯度裁剪 + 查脏数据与log(0)"]
    Q1 -->|"否"| Q2{"Train Loss 长期保持<br/>水平直线基本不降？"}
    Q2 -->|"是"| F2["故障 2：梯度消失 / 神经元死亡 / 代码断流<br/>查 zero_grad 与 step + 查初始化与激活函数"]
    Q2 -->|"否"| Q3{"Train Loss 剧烈上下震荡<br/>整体难以下降？"}
    Q3 -->|"是"| F3["故障 3：步长过大 / 批梯度方差过高<br/>降 lr 2~5倍 + 增大 Batch Size + 加 Warmup"]
    Q3 -->|"否"| Q4{"Train Loss 持续下降，<br/>但 Val Loss 拐头上升？"}
    Q4 -->|"是"| F4["故障 4：过拟合（高方差）<br/>加数据增强 + 加 Weight Decay/Dropout + 早停"]
    Q4 -->|"否"| Q5{"Train & Val Loss<br/>同时卡在高位降不下？"}
    Q5 -->|"是"| F5["故障 5：欠拟合（高偏差）<br/>扩大模型容量 + 减弱正则 + 核查特征与标签"]
    Q5 -->|"否"| Q6{"Val Loss 持续低于<br/>Train Loss？"}
    Q6 -->|"是"| F6["故障 6：训练/验证模式差异或数据泄露<br/>核查 Dropout/增强关闭与数据集划分去重"]
    Q6 -->|"否"| OK["正常收敛：两条曲线同步平滑下降并接近"]

    style F1 fill:#ffebee,stroke:#c62828
    style F2 fill:#fff3e0,stroke:#e65100
    style F3 fill:#fffde7,stroke:#f9a825
    style F4 fill:#e3f2fd,stroke:#1565c0
    style F5 fill:#f3e5f5,stroke:#6a1b9a
    style F6 fill:#e8f5e9,stroke:#2e7d32
```

### 3.2 六类经典故障原因剖析与排查清单

| 故障类型与曲线特征 | 数学与工程成因 | 标准排查步骤 |
| :--- | :--- | :--- |
| **1. `Loss = NaN` / `Inf`**（初期或中途突然溢出） | ① 学习率超出稳定上界 $\eta > \frac{2}{\lambda_{\max}}$ 导致参数指数级发散溢出浮点上限；<br/>② 运算中出现 `log(0)`、`1/0`、`sqrt(负数)` 或 `exp(过大值)`；<br/>③ 输入特征或标签本身混入 `NaN` 脏数据。 | 1. 降低学习率（如缩小 10 倍）并启用线性 Warmup；<br/>2. 开启梯度范数裁剪 `clip_grad_norm_(params, max_norm=1.0)`；<br/>3. 对输入批次检查 `assert not np.isnan(X).any()`，并使用带 `log-sum-exp` 稳定实现的内置交叉熵损失函数（避免手写 `log(softmax(z))`）。 |
| **2. Loss 水平停滞**（训练损失几乎不变） | ① 深层梯度连乘消失（如深层用 Sigmoid 或权重方差过小导致 $\prod \sigma'(z) \approx 0$）；<br/>② ReLU 预激活全为负值引发“神经元失活”；<br/>③ 工程代码缺陷：遗漏 `optimizer.step()`、未将参数注册到优化器或损失脱离计算图。 | 1. 执行**单 Batch 过拟合测试**（仅取 8~16 条样本关闭正则化训练 100~200 步，若 Loss 仍不能降到接近 0，可判定存在前向/反向或标签对齐错误）；<br/>2. 打印各层 `param.grad.abs().mean()` 定位梯度为零的断流层；<br/>3. 改用 AdamW（`lr=1e-3`）+ Kaiming 初始化 + ReLU/GELU + BN/LN。 |
| **3. Loss 剧烈锯齿震荡**（整体难下降，高频毛刺大） | ① 学习率略高于当前地形稳定阈值，在山谷两侧反复跨步震荡；<br/>② Batch Size 过小（如 `batch=2`）造成小批量随机梯度方差过大；<br/>③ 数值特征未做标准化导致各维度尺度失衡，或数据未随机打乱。 | 1. 将学习率下调 $3 \sim 5$ 倍并配合 Cosine Annealing；<br/>2. 增大 Batch Size（或使用梯度累积）降低梯度估计方差 $\sigma^2 / B$；<br/>3. 核查数值特征 Z-Score 标准化与 DataLoader `shuffle=True`。 |
| **4. 训练下降、验证上升**（两条曲线张开分叉） | **过拟合（高方差）**：模型参数自由度远高于训练数据信息量，开始拟合训练集独有的随机噪声。 | 1. 引入或增强数据增强（图像随机裁剪/翻转、Mixup 等）；<br/>2. 增强正则约束（Weight Decay `1e-2`、Dropout `0.1~0.5`、Label Smoothing）；<br/>3. 启用 Early Stopping 并保存 `Val Loss` 最低点的模型权重。 |
| **5. 训练与验证均卡在高位**（两条曲线贴近但误差大） | **欠拟合（高偏差）**：模型表达能力不足、正则化惩罚过重，或输入特征与预测目标缺乏有效相关性。 | 1. 暂时关闭 Dropout 与 Weight Decay 验证是否因过度正则受限；<br/>2. 增加网络深度、隐藏维度或训练总轮数；<br/>3. 核查特征预处理流水线与特征/标签索引是否错位。 |
| **6. 验证 Loss 低于训练 Loss** | 常见三类正常机制与一类错误：<br/>- 正常原因①：Dropout 与强数据增强仅在训练期开启，评估期关闭后网络满容量预测；<br/>- 正常原因②：Train Loss 统计的是整轮更新中的均值，而 Val Loss 是该轮更新完成后的测量值；<br/>- 正常原因③：验证集样本难度偶然偏低；<br/>- **严重错误**：验证集样本混入训练集导致**数据泄露**。 | 1. 优先核查训练集与验证集的样本 ID 与哈希去重，排除数据泄露；<br/>2. 临时关闭训练集 Dropout 与强增强观察一轮，若 Train Loss 立刻降至 Val Loss 下方则属正常正则效应。 |

**单 Batch 过拟合调试准则**：在启动全量数据集长周期训练前，先抽取 $8 \sim 16$ 条样本、关闭全部正则化与数据增强运行 $100$ 步。一个实现正确的网络应当能够将该微型批次的训练损失迅速压低至接近 `0`。若无法做到，应先排查代码与数据对齐错误，再调整超参数。

---

## 四、NumPy 实现与工程注意点

下面用纯 NumPy 实现 4 种学习率调度器，验证 2.2 节余弦退火 5 个节点的数值计算，并在带随机梯度噪声的二维二次型 $f(w_1, w_2) = 5w_1^2 + 2w_2^2$ 上对比收敛效果。完整实验见 [lab03_optimizers_bn_dropout.py](../../code_labs/lab03_optimizers_bn_dropout.py)。

```python
import numpy as np

# 1. 四种核心学习率调度器函数
def lr_constant(t, total_steps, eta_max=0.16):
    return eta_max

def lr_step_decay(t, total_steps, eta_max=0.16, step_size=30, gamma=0.3):
    return eta_max * (gamma ** (t // step_size))

def lr_warmup_cosine(t, total_steps, eta_max=0.16, eta_min=0.002, warmup_steps=10):
    if t < warmup_steps:
        # 线性预热阶段：从接近 0 平滑爬升到 eta_max
        return eta_max * (t + 1) / warmup_steps
    # 余弦退火阶段
    progress = (t - warmup_steps) / max(1, total_steps - warmup_steps)
    return eta_min + 0.5 * (eta_max - eta_min) * (1.0 + np.cos(np.pi * progress))

def lr_one_cycle(t, total_steps, eta_max=0.18, pct_start=0.3):
    up_steps = int(total_steps * pct_start)
    if t < up_steps:
        # 前 30%：余弦上升至峰值
        p = t / max(1, up_steps)
        return (eta_max / 10.0) + 0.5 * (eta_max - eta_max / 10.0) * (1.0 - np.cos(np.pi * p))
    else:
        # 后 70%：余弦衰减至极小值
        p = (t - up_steps) / max(1, total_steps - up_steps)
        return (eta_max / 100.0) + 0.5 * (eta_max - eta_max / 100.0) * (1.0 + np.cos(np.pi * p))

# 2. 验证正文手算的 5 个余弦退火节点
print("=== 验证纯余弦退火公式（eta_max=0.1, eta_min=0.002, T=100） ===")
for t_val in [0, 25, 50, 75, 100]:
    eta = lr_warmup_cosine(t_val, total_steps=100, eta_max=0.1, eta_min=0.002, warmup_steps=0)
    print(f"t = {t_val:3d} -> lr = {eta:.6f}")

# 3. 模拟带噪声 Mini-Batch SGD 在二次山谷 f(w1, w2) = 5*w1^2 + 2*w2^2 上的收敛对比
def simulate(scheduler_fn, name, total_steps=100, seed=42):
    rng = np.random.default_rng(seed)
    w = np.array([2.0, 5.0])  # 初始点距最优点 (0, 0) 较远
    last20_losses = []
    for t in range(total_steps):
        lr = scheduler_fn(t, total_steps)
        # 真实梯度 [10*w1, 4*w2] + 模拟 mini-batch 随机噪声
        grad = np.array([10.0 * w[0], 4.0 * w[1]]) + rng.normal(0, 1.5, size=2)
        w = w - lr * grad
        if t >= total_steps - 20:
            last20_losses.append(5.0 * w[0]**2 + 2.0 * w[1]**2)
    print(f"[{name:16s}] 最终坐标 w = ({w[0]:+.4f}, {w[1]:+.4f}) | 后20步平均 Loss = {np.mean(last20_losses):.6f}")

print("\n=== 四大调度器 100 步带噪优化对比 ===")
simulate(lr_constant,      "Constant LR")
simulate(lr_step_decay,    "Step Decay")
simulate(lr_warmup_cosine, "Warmup + Cosine")
simulate(lr_one_cycle,     "OneCycleLR")
```

在上述带噪优化对比中，固定学习率（`Constant LR`）在后期持续受随机梯度噪声干扰而在谷底附近震荡，后 20 步平均 Loss 停留在 `0.6528`；而 `Warmup + Cosine` 在后期将步长平滑收窄至 `0.002`，显著抑制了噪声扰动，后 20 步平均 Loss 降至 `0.0051`。

**常见误区与工程注意点**：
1. **使用 AdamW 仍需搭配学习率调度器**：Adam 只根据历史梯度幅值调整各参数之间的相对缩放比例，不会在训练后期将全局步长自动降为零。不加 Warmup 早期易受 $v_t$ 高方差影响，不加 Cosine 衰减后期参数仍在最优点附近晃动。
2. **`scheduler.step()` 的调用粒度**：对于按轮次定义的 `StepLR`（如每 30 个 epoch 衰减一次），应在每个 epoch 结束时调用；而对于 **Warmup + Cosine** 与 **OneCycleLR**，通常按迭代步（每个 batch 结束后）更新，这样 Warmup 才能精细覆盖最初的几十到几百个更新步。
3. **退火至 `0` 后的续训问题**：当余弦调度到达终点且 $\eta_{\min} = 0$ 时，权重更新量 $\Delta \theta = 0$，继续训练不会带来任何参数改变。若计划中途重启或延长训练，应改用带重启的余弦退火（Cosine Annealing with Warm Restarts, SGDR）或一开始准确设定总步数 $T$。

---

## 五、课后练习与延伸阅读

### 练习 1：手算 Warmup + 余弦退火调度器学习率（计算题）
某训练任务总步数 $T_{\text{total}} = 1000$ 步：前 $T_{\text{warm}} = 100$ 步采用线性 Warmup（从 $0$ 升至 $\eta_{\max} = 3 \times 10^{-4}$）；后 $900$ 步采用余弦退火降至 $\eta_{\min} = 3 \times 10^{-5}$。分别计算以下三个时刻的学习率：
1. $t = 50$ 步；
2. $t = 100$ 步；
3. $t = 550$ 步。

<details>
<summary>查看解答</summary>

1. **$t = 50$ 步（线性 Warmup 期）**：
   $$\eta_{50} = \eta_{\max} \cdot \frac{50}{100} = 3 \times 10^{-4} \times 0.5 = 1.5 \times 10^{-4}$$
2. **$t = 100$ 步（Warmup 终点 / 余弦起点）**：
   $$\eta_{100} = \eta_{\max} = 3.0 \times 10^{-4}$$
3. **$t = 550$ 步（余弦退火期）**：
   余弦阶段已推进 $550 - 100 = 450$ 步，总余弦阶段步数为 $1000 - 100 = 900$ 步，进度为 $\frac{450}{900} = \frac{1}{2}$。由于 $\cos\left(\frac{\pi}{2}\right) = 0$，学习率恰好位于最大与最小值的算术中点：
   $$\eta_{550} = 3 \times 10^{-5} + \frac{1}{2}(3 \times 10^{-4} - 3 \times 10^{-5})(1 + 0) = \frac{3\times 10^{-4} + 3\times 10^{-5}}{2} = 1.65 \times 10^{-4}$$

</details>

### 练习 2：初始 Loss 异常诊断（分析题）
在 10 分类图像分类任务中采用标准 `CrossEntropyLoss`。刚完成第 1 个前向批次尚未反向传播时，打印出 `Initial Loss = 18.42`。请判断该数值是否正常，并给出最可能的两类代码或配置原因。

<details>
<summary>查看解答</summary>

该初始损失明显异常。
1. **理论基准值**：随机初始化的 10 分类模型近似均匀猜测（每类预测概率 $p \approx 0.1$），第 0 步的理论初始交叉熵损失应当接近 $-\ln(0.1) = \ln(10) \approx 2.3026$。
2. **数值反推**：初始 Loss 高达 `18.42`，意味着模型对正确类别的初始预测概率低至 $e^{-18.42} \approx 10^{-8}$，即输出的 logits 幅值极端偏大。
3. **常见根因**：
   - **权重初始化方差过大或输入未归一化**：例如未按 Xavier / Kaiming 缩放权重，或图像像素保持在 `[0, 255]` 而未缩放到 `[0, 1]` 或标准化，导致线性输出 logits 绝对值高达数十；
   - **重复调用了 Softmax**：PyTorch 的 `nn.CrossEntropyLoss` 内部已包含 `LogSoftmax`，若在网络输出层额外接入了 `nn.Softmax()`，会导致二次非线性压缩，破坏初始损失基准与梯度传播。

</details>

### 练习 3：Batch Size 与学习率线性缩放规则（推导题）
当多卡并行将 `batch_size` 从 $64$ 扩大 $4$ 倍至 $256$ 时，从统计学梯度估计方差的角度解释为什么学习率通常也应随之增大（Linear Scaling Rule）。

<details>
<summary>查看解答</summary>

设单样本梯度估计的方差为 $\sigma^2$，则由 $B$ 个独立样本求平均得到的 Mini-Batch 梯度估计方差为 $\frac{\sigma^2}{B}$。
- 当 `batch_size` 扩大 $k$ 倍（如 $k = 4$）时，小批量梯度的估计噪声方差缩减为原来的 $\frac{1}{k}$，更新方向更接近真实全量梯度；
- 在梯度方向方差更低的前提下，优化器可以安全采用更大的步长加速收敛（且同时补偿总更新步数减少为 $1/k$ 带来的总推进量损失）。Goyal 等人（*Accurate, Large Minibatch SGD*）的实证表明：在 SGD 下将 Batch Size 扩大 $k$ 倍时，学习率大致按线性比例扩大 $k$ 倍（在 Adam 下大约按 $\sqrt{k}$ 倍缩放），并配合初期 Warmup 过渡，可保持与小 Batch 相当的泛化精度。

</details>

### 延伸阅读
- Andrej Karpathy 神经网络训练指南：[A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
- Google Research 深度学习调参手册：[Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)
- Optuna 自动超参搜索官方文档：[https://optuna.readthedocs.io/](https://optuna.readthedocs.io/)
- 《动手学深度学习》第 11.11 节 学习率调度器：[https://zh.d2l.ai/](https://zh.d2l.ai/)
- Stanford CS231n 训练监控与诊断讲义（Babysitting the Learning Process）：[https://cs231n.github.io/](https://cs231n.github.io/)
- 3Blue1Brown 梯度下降与优化可视化：[https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)

---

> **导航**：[← 上一节：03.3 Dropout 与权重衰减](./03_3_Dropout与权重衰减_深度网络如何防止死记硬背.md) | [返回专栏总目录](../../README.md) | [下一章：04.1 卷积的直觉与数学 →](../04_卷积神经网络CNN/04_1_卷积的直觉与数学_局部连接_权值共享与感受野.md) | [在线练习中心](../../docs_html/exercises.html)
