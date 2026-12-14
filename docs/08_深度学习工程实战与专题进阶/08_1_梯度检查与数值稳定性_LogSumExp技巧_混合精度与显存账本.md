> **导航**：[← 上一章：07.4 大模型推理与系统专题：Scaling Laws、MoE、量化与 RAG/Agent](../07_大模型LLM与扩散生成模型/07_4_大模型推理与系统专题_ScalingLaws_MoE混合专家与RAG_Agent直觉.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab08_mini_gpt_from_scratch.py`](../../code_labs/lab08_mini_gpt_from_scratch.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：08.2 端到端全流程实战蓝图：手写 Mini-GPT 与自查清单 →](./08_2_端到端全流程实战蓝图_从零手写微型GPT与深度学习自查清单.md)

# 08.1 梯度检查与数值稳定性：LogSumExp 技巧、混合精度与显存账本

在深度学习工程实践中，模型公式在数学上正确并不意味着程序可以稳定运行。浮点表示的范围与精度限制（例如 `float32` 在输入超过约 `88.7` 时指数函数即会上溢为 `inf`）、反向传播中的梯度实现缺陷、半精度下溢以及静态/动态显存溢出（OOM）是工程排错中最常遇到的四类问题。

本文系统梳理这四项工程基础技术：首先推导并数值验证 **Log-Sum-Exp（LSE）** 稳定技巧与合并版 `log_softmax` 交叉熵，随后利用泰勒展开证明**中心差分梯度检查**的 $O(\epsilon^2)$ 误差阶并给出判定阈值，接着剖析 **AMP 混合精度训练与 Loss Scaling** 机制，最后逐字节核算 **7B 模型**在全量微调、混合精度、激活检查点及 QLoRA 下的显存账本明细。

---

## 一、数值稳定性与 Log-Sum-Exp 技巧

IEEE 754 `float64` 的最大有限正数约为 $1.8 \times 10^{308}$（`exp(710)` 即上溢），而深度学习主力格式 `float32` 最大仅约 $3.4 \times 10^{38}$（`exp(89)` 即发生上溢）。

### 1.1 Naive Softmax 溢出与 `NaN` 传播对比

对于直接按公式实现的朴素 Softmax：`p = np.exp(z) / np.sum(np.exp(z))`。当模型输出的 Logits 数值较大，例如 $z = [1000,\; 1001,\; 1002]$：
- **数学精确值**：三者仅相差 $0, 1, 2$，真实概率分布为 $[0.0900,\; 0.2447,\; 0.6652]$；
- **朴素浮点计算结果**：`np.exp(1000)` 直接上溢为 `inf`，分子分母出现 `inf / inf`，返回 `[NaN, NaN, NaN]`。前向输出一旦产生 `NaN`，反向梯度与后续参数更新即全部污染。

### 1.2 Log-Sum-Exp 恒等式证明与上/下界分析

在交叉熵损失、对数似然与配分函数计算中，核心运算是 **Log-Sum-Exp（LSE）**：

$$\mathrm{LSE}(z) = \log \sum_{i=1}^{K} e^{z_i}$$

**定理（LSE 数值稳定恒等变换）**：记 $M = \max_{1 \le i \le K} z_i$，则恒有：

$$\log \sum_{i=1}^{K} e^{z_i} = M + \log \sum_{i=1}^{K} e^{z_i - M}$$

**证明**：

$$\begin{aligned}
\log \sum_{i=1}^{K} e^{z_i} &= \log \sum_{i=1}^{K} \left(e^{M} \cdot e^{z_i - M}\right) \\
&= \log \left( e^{M} \sum_{i=1}^{K} e^{z_i - M} \right) \\
&= \log(e^{M}) + \log \sum_{i=1}^{K} e^{z_i - M} \\
&= M + \log \sum_{i=1}^{K} e^{z_i - M} \qquad \blacksquare
\end{aligned}$$

**界限与稳定性验证**：
1. **绝对不上溢**：由于 $M = \max_i z_i$，对所有 $i$ 均有 $z_i - M \le 0$，因此每一项指数满足 $0 < e^{z_i - M} \le e^0 = 1$，求和上界严格受限于 $K$，彻底杜绝指数上溢。
2. **绝对不触发 $\log(0)$**：至少存在一个下标 $i^*$ 满足 $z_{i^*} = M$，使得该项指数精确等于 $e^0 = 1$，因此总和严格满足 $1 \le \sum_{i=1}^K e^{z_i - M} \le K$，对数值稳定落在 $[0, \log K]$ 区间内，绝不会出现 `log(0) = -inf`。

**以 $z = [1000,\; 1001,\; 1002]$ 进行数值对比验证**：
- 提取 $M = 1002$，平移得 $z - M = [-2,\; -1,\; 0]$；
- 计算各指数项：$e^{-2} \approx 0.1353,\; e^{-1} \approx 0.3679,\; e^0 = 1.0000$，和为 $1.5032$；
- 得 $\mathrm{LSE}(z) = 1002 + \ln(1.5032) \approx 1002.4076$；
- 对应概率 $p_i = \exp(z_i - \mathrm{LSE}(z)) \approx [0.0900,\; 0.2447,\; 0.6652]$，与数学真实值完全吻合。

### 1.3 为什么 Cross-Entropy 必须合并为 `log_softmax`

即使使用了上述安全 Softmax，分开写成 `loss = -np.log(safe_softmax(z)[y_true])` 仍存在下溢隐患：若正确类别得分为 $z_y = -50$ 而另一类得分为 $z_{\text{other}} = 50$，安全 Softmax 中计算 $e^{-50 - 50} = e^{-100} \approx 3.7 \times 10^{-44}$，在 `float32` 中已低于最小次正规数（$\approx 1.4 \times 10^{-45}$ 的精度边缘，如 $z_y = -60$ 时 $e^{-110}$ 直接下溢为 `0.0`），随后执行 `-np.log(0.0)` 会直接报错或返回 `+inf`。

**合体写法（`log_softmax` 交叉熵）**：直接将对数概率化简至 LSE 形式（这也是 PyTorch `F.cross_entropy` 接收原始 logits 而非概率的原因）：

$$\mathcal{L}_{\text{CE}}(z, y) = -\log \frac{e^{z_y}}{\sum_{j=1}^K e^{z_j}} = \mathrm{LSE}(z) - z_y = M + \log \sum_{j=1}^K e^{z_j - M} - z_y$$

代入 $z_y = -50,\; M = 50$，上式直接得出精确损失值 $50 + \log(1 + e^{-100}) - (-50) \approx 100.0$，全程绕开了概率下溢与 `log(0)` 奇点。

---

## 二、梯度检查（Gradient Checking）：泰勒证明与工程阈值

在手工推导反向传播或编写自定义算子时，代码往往不会报错崩溃，但微小的符号、转置或索引错误会导致收敛变慢或最终精度下降。**数值梯度检查**利用有限差分直接对比解析梯度的正确性。

### 2.1 泰勒展开证明中心差分误差为 $O(\epsilon^2)$

设标量损失函数 $f(\theta)$ 充分光滑，取小扰动 $\epsilon > 0$，将 $f(\theta + \epsilon)$ 与 $f(\theta - \epsilon)$ 在 $\theta$ 处作泰勒展开：

$$f(\theta + \epsilon) = f(\theta) + \epsilon f'(\theta) + \frac{\epsilon^2}{2} f''(\theta) + \frac{\epsilon^3}{6} f'''(\theta) + O(\epsilon^4) \qquad (1)$$

$$f(\theta - \epsilon) = f(\theta) - \epsilon f'(\theta) + \frac{\epsilon^2}{2} f''(\theta) - \frac{\epsilon^3}{6} f'''(\theta) + O(\epsilon^4) \qquad (2)$$

1. **单边前向差分**：由 $(1)$ 移项除以 $\epsilon$：
   $$\frac{f(\theta + \epsilon) - f(\theta)}{\epsilon} = f'(\theta) + \underbrace{\frac{\epsilon}{2} f''(\theta) + O(\epsilon^2)}_{\text{截断误差 } O(\epsilon)}$$
2. **双边中心差分**：将 $(1) - (2)$ 后除以 $2\epsilon$，常数项 $f(\theta)$ 与二阶导数项 $\frac{\epsilon^2}{2}f''(\theta)$ 相互抵消：
   $$\frac{f(\theta + \epsilon) - f(\theta - \epsilon)}{2\epsilon} = \frac{2\epsilon f'(\theta) + \frac{\epsilon^3}{3} f'''(\theta) + O(\epsilon^5)}{2\epsilon} = f'(\theta) + \underbrace{\frac{\epsilon^2}{6} f'''(\theta) + O(\epsilon^4)}_{\text{截断误差 } O(\epsilon^2)}$$

当 $\epsilon = 10^{-6}$ 时，单边差分截断误差在 $10^{-6}$ 量级，而中心差分截断误差降至 $10^{-12}$ 量级。

**数值手算对比**：取 $f(\theta) = \theta^3$ 在 $\theta = 2.0$ 处（精确导数 $f'(2) = 12.0$），设 $\epsilon = 10^{-4}$：
- 单边差分：$\frac{(2.0001)^3 - 2^3}{10^{-4}} = \frac{8.001200060001 - 8}{10^{-4}} = 12.00060001$（绝对误差 $6.00 \times 10^{-4}$）；
- 中心差分：$\frac{(2.0001)^3 - (1.9999)^3}{2 \times 10^{-4}} = \frac{8.001200060001 - 7.998800059999}{2 \times 10^{-4}} = 12.00000001$（绝对误差 $1.00 \times 10^{-8}$）。

### 2.2 相对误差判定标准与使用规范

将全部参数的解析梯度向量记为 $g_{\text{ana}}$，数值梯度向量记为 $g_{\text{num}}$，定义对称相对误差：

$$\text{RelErr} = \frac{\|g_{\text{ana}} - g_{\text{num}}\|_2}{\|g_{\text{ana}}\|_2 + \|g_{\text{num}}\|_2 + 10^{-12}}$$

| 相对误差区间 | 诊断状态 | 排查建议 |
| :--- | :--- | :--- |
| **$< 10^{-7}$** | [通过] 验证一致 | 解析反向传播实现准确 |
| **$10^{-5} \sim 10^{-3}$** | [警告] 存在偏差 | 核查是否误用 `float32` 精度，或样本点恰好跨过 ReLU 零点不可导处 |
| **$> 10^{-2}$** | [异常] 实现有误 | 检查转置方向、局部链式法则漏项、以及共享变量梯度是否漏用 `+=` 累加 |

**梯度检查三条工程约束**：
1. 必须在双精度 `float64` 下运行，避免 `float32` 舍入误差淹没微小差分；
2. 测试期间必须关闭 Dropout 随机丢弃或固定随机掩码与 BatchNorm 统计模式，保证 $f(\theta + \epsilon)$ 与 $f(\theta - \epsilon)$ 对应同一确定性函数；
3. 仅在单元测试阶段使用小型网络与少量迭代步检查，因为每个参数标量需额外执行 2 次前向传播，严禁放入正式训练循环。

---

## 三、混合精度训练（AMP）与动态 Loss Scaling

现代 GPU（Volta / Ampere / Hopper 架构）的 Tensor Core 在 FP16 / BF16 下的矩阵乘算力是 FP32 的 $2 \sim 8$ 倍，且半精度激活显存直接减半，构成了**自动混合精度（Automatic Mixed Precision, AMP）**的基础。

### 3.1 纯 FP16 训练的梯度下溢与更新量吞噬

FP16 仅含 5 位指数位和 10 位尾数位，最小正规正数为 $2^{-14} \approx 6.10 \times 10^{-5}$，最小次正规正数为 $2^{-24} \approx 5.96 \times 10^{-8}$。纯 FP16 训练面临两重数值问题：
1. **梯度下溢（Underflow）**：深层网络反向传播后期的许多梯度落在 $10^{-6} \sim 10^{-9}$ 区间，低于次正规下界（如 $3 \times 10^{-8}$）的梯度在 FP16 中直接截断为 `0.0`，导致权重停止更新。
2. **更新量吞噬（Swamping）**：即使梯度处于可表示区间（如 $g = 10^{-4}$，学习率 $\eta = 10^{-3}$，更新量 $\eta g = 10^{-7}$），当权重本身 $w = 1.0$ 时，FP16 在 $1.0$ 附近的最小可分辨步长（ULP）为 $2^{-10} \approx 9.77 \times 10^{-4}$，执行 `1.0 - 1e-7` 在浮点对齐舍入后结果仍保持为 `1.0`。

### 3.2 FP32 Master Weights 与动态 Loss Scaling

针对上述问题，标准 AMP 方案（Micikevicius et al., ICLR 2018）采用两项机制协同保障：
1. **FP32 主权重副本（Master Weights）**：前向和反向矩阵运算使用 FP16 加速，但优化器始终在 FP32 精度下维护主权重与动量状态，确保微小更新量 $-\eta g$ 被精确累加。
2. **动态损失缩放（Dynamic Loss Scaling）**：在反向传播启动前，将标量损失乘以缩放因子 $S$（如 $S = 65536 = 2^{16}$）。由线性求导性质：
   $$\tilde{\mathcal{L}} = S \cdot \mathcal{L} \implies \frac{\partial \tilde{\mathcal{L}}}{\partial w} = S \cdot \frac{\partial \mathcal{L}}{\partial w}$$
   前述梯度 $g = 3 \times 10^{-8}$ 放大后变为 $1.97 \times 10^{-3}$，安全落入 FP16 正规表达区间。待全部反向传播结束、更新 FP32 主权重之前，再将所有梯度统一除以 $S$ 还原（Unscale：$g = \tilde{g} / S$）。`GradScaler` 会监测梯度是否出现 `inf`/`NaN`：若溢出则跳过本步优化器更新并将 $S$ 减半；若连续 $2000$ 步无溢出，则尝试将 $S$ 翻倍。

> **BF16 硬件支持差异**：在 Ampere 及更新架构显卡上使用 **BF16** 时，由于 BF16 拥有与 FP32 相同的 8 位指数，动态范围与 FP32 一致，训练时无需配置 Loss Scaling，但仍需保留 FP32 Master Weights 以防止小更新量被吞噬。

---

## 四、大模型训练显存账本：7B 模型的逐字节核算

以 **7B 参数模型（$N = 7 \times 10^9$，按十进制 $1\text{ GB} = 10^9\text{ Bytes}$ 核算）** 为例，拆解不同训练与微调模式下的显存构成。

![7B大模型训练显存账本对比](../../assets/gifs/08_memory_breakdown.gif)

### 4.1 静态显存（与 Batch Size 无关的常驻部分）

使用 Adam / AdamW 优化器全量训练时，静态显存由参数权重、梯度、以及优化器状态（一阶动量 $m_t$、二阶方差 $v_t$）组成：

1. **纯 FP32 全量训练**：
   - 模型参数（FP32，4B）：$4N = 28\text{ GB}$；
   - 参数梯度（FP32，4B）：$4N = 28\text{ GB}$；
   - Adam 状态 $m_t, v_t$（各占 FP32 4B）：$(4 + 4)N = 56\text{ GB}$；
   - **静态合计**：$(4 + 4 + 8) = 16\text{ B/param} \implies 16 \times 7\text{B} = 112\text{ GB}$。

2. **BF16 / FP16 混合精度全量训练（含 FP32 Master Weights）**：
   - BF16 参数副本（2B）：$2N = 14\text{ GB}$；
   - BF16 梯度（2B）：$2N = 14\text{ GB}$；
   - FP32 优化器状态（FP32 主权重 4B + $m_t$ 4B + $v_t$ 4B）：$12N = 84\text{ GB}$；
   - **静态合计**：依然为 $(2 + 2 + 12) = 16\text{ B/param} = 112\text{ GB}$。

> **混合精度的显存与性能收益来源**：标准 AMP 并未减少静态权重与优化器状态总字节数，其显存收益主要来自**前向激活值显存减半**以及 Tensor Core 带来的 **2~4 倍算力加速**。若需进一步压缩静态显存，则需结合 8-bit 优化器（将 $m_t, v_t$ 降至每参数 2B）或 ZeRO-3 / FSDP 跨卡状态分片。

### 4.2 动态激活显存与激活检查点（Activation Checkpointing）

前向传播生成的中间激活张量（Attention 矩阵、Norm 中间结果、SwiGLU 门控状态等）必须保留至反向传播完成。对于 $L$ 层网络，朴素保存全部激活的显存复杂度为 $O(L)$，在大 Batch Size 或长序列下极易超过静态显存。

**激活检查点（Gradient / Activation Checkpointing）**采用以计算换空间的策略：前向传播仅保留每隔 $\sqrt{L}$ 层（或每个 Transformer Block 入口）的输入检查点，丢弃层内中间激活；反向传播到达该层段时，从最近的检查点临时重算一遍局部前向激活。该策略将激活显存复杂度从 $O(L)$ 降至 $O(\sqrt{L})$（在 32 层模型上通常减少 $80\%$ 以上激活占用），代价是整体前向计算量由 $2ND$ 变为 $4ND$，总训练时间（前向 + 反向 $6ND$）仅增加约 $\frac{2ND}{6ND} \approx 33\%$。

### 4.3 QLoRA 显存明细（单卡 8GB 消费级显卡微调 7B）

2023 年提出的 **QLoRA** 结合 4-bit NormalFloat（NF4）量化、双重量化与 LoRA 旁路微调，将 7B 模型微调显存降至约 5 GB 量级：
1. **冻结的 4-bit 底座权重**：$7\text{B} \times 0.5\text{ B} = 3.5\text{ GB}$，加上双重量化缩放常数元数据约 $0.3\text{ GB}$，合计约 $3.8\text{ GB}$（无梯度、无优化器状态）；
2. **可训练 LoRA 低秩旁路**：取 $r = 16$（约占总参数 $0.5\% \approx 40\text{M}$），仅这部分参数需存储 BF16 权重、梯度及 FP32 Adam 状态（16 B/param），约 $40\text{M} \times 16\text{ B} = 0.64\text{ GB}$；
3. **动态激活显存**：开启激活检查点并配合小微批次（micro-batch）梯度累积，激活占用约 $0.6 \sim 1.0\text{ GB}$。

不同训练与部署模式下的 7B 模型显存账本汇总如下：

| 训练 / 部署模式（7B 参数模型） | 模型权重 | 梯度 | 优化器状态 | 激活值（典型） | 总显存估算 | 典型硬件需求 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FP32 全量训练** | 28 GB | 28 GB | 56 GB | 30+ GB | **140+ GB** | 至少 2×A100-80G |
| **BF16 混合精度全量训练** | 14 GB | 14 GB | 84 GB (FP32) | 15 GB | **约 127 GB** | 2×A100-80G / 4×A6000 |
| **BF16 推理（不训练）** | 14 GB | 0 | 0 | KV Cache (~1 GB) | **约 15 GB** | 单卡 RTX 4090 (24G) |
| **QLoRA 4-bit 微调 (+ Checkpointing)** | 3.8 GB | 0.08 GB | 0.48 GB | 约 0.8 GB | **约 5.2 GB** | 单卡 RTX 4060 (8G) |

---

## 五、NumPy 实现与工程注意点

以下代码实现了稳定版 Log-Sum-Exp、`log_softmax` 合体交叉熵及解析梯度、双精度中心差分梯度检查器以及静态显存账本计算函数；第 08 章完整实战脚本见 [`lab08_mini_gpt_from_scratch.py`](../../code_labs/lab08_mini_gpt_from_scratch.py)。

```python
import numpy as np


def log_sum_exp(z, axis=-1, keepdims=False):
    """数值稳定的 Log-Sum-Exp"""
    m = np.max(z, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(z - m), axis=axis, keepdims=True))
    return res if keepdims else np.squeeze(res, axis=axis)


def stable_cross_entropy(logits, target_idx):
    """
    合体版交叉熵损失（避免先算 softmax 再取 log）
    logits: (K,)
    target_idx: int
    """
    lse = log_sum_exp(logits)
    loss = lse - logits[target_idx]
    # 解析梯度: dL/dz = softmax(z) - one_hot(y)
    probs = np.exp(logits - lse)
    grad = probs.copy()
    grad[target_idx] -= 1.0
    return loss, grad


def numerical_gradient_check(f, theta, analytic_grad, eps=1e-6):
    """
    通用中心差分梯度检查器（双精度 float64）
    f: 接受 ndarray theta 返回标量 loss 的函数
    """
    theta = theta.astype(np.float64).copy()
    num_grad = np.zeros_like(theta)
    it = np.nditer(theta, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = theta[idx]
        theta[idx] = orig + eps
        loss_plus = f(theta)
        theta[idx] = orig - eps
        loss_minus = f(theta)
        theta[idx] = orig
        num_grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
        it.iternext()

    rel_err = np.linalg.norm(analytic_grad - num_grad) / (
        np.linalg.norm(analytic_grad) + np.linalg.norm(num_grad) + 1e-12
    )
    return num_grad, rel_err


def estimate_llm_memory_gb(num_params_b=7.0, mode="fp32_train", lora_ratio=0.006):
    """大模型静态显存账本估算器（十进制 GB）"""
    if mode == "fp32_train":
        return {"weights": 4*num_params_b, "grads": 4*num_params_b, "optim": 8*num_params_b, "total_static": 16*num_params_b}
    if mode == "bf16_amp":
        return {"weights": 2*num_params_b, "grads": 2*num_params_b, "optim": 12*num_params_b, "total_static": 16*num_params_b}
    if mode == "qlora":
        base = 0.54 * num_params_b  # 4-bit + 双重量化元数据
        lora = 16.0 * num_params_b * lora_ratio
        return {"base_4bit": round(base, 2), "lora_full": round(lora, 2), "total_static": round(base + lora, 2)}
    raise ValueError("Unknown mode")


if __name__ == "__main__":
    # 1. 验证极端大数 logits 下的稳定交叉熵与梯度检查
    z_huge = np.array([1000.0, 1001.0, 1002.0], dtype=np.float64)
    y_true = 0
    loss, grad_ana = stable_cross_entropy(z_huge, y_true)
    grad_num, rel_err = numerical_gradient_check(
        lambda z: stable_cross_entropy(z, y_true)[0], z_huge, grad_ana
    )
    print(f"LSE([1000,1001,1002]) = {log_sum_exp(z_huge):.4f}, Loss(y=0) = {loss:.4f}")
    print(f"解析梯度: {np.round(grad_ana, 6)}")
    print(f"数值梯度: {np.round(grad_num, 6)} | 相对误差: {rel_err:.2e} ({'PASS' if rel_err < 1e-7 else 'FAIL'})")

    # 2. 打印 7B 模型静态显存账本
    for m in ["fp32_train", "bf16_amp", "qlora"]:
        print(f"7B [{m:10s}] ->", estimate_llm_memory_gb(7.0, m))
```

**工程注意点**：
1. **梯度检查步长 $\epsilon$ 的精度折中**：数值差分总误差等于截断误差 $O(\epsilon^2)$ 与浮点舍入误差 $O(u / \epsilon)$ 之和（`float64` 机器精度 $u \approx 2.2 \times 10^{-16}$）。若将 $\epsilon$ 设得过小（如 $10^{-15}$），$f(\theta+\epsilon) - f(\theta-\epsilon)$ 会引发严重大数消去误差（Catastrophic Cancellation）；实践最优步长通常位于 $[10^{-6}, 10^{-5}]$。
2. **Loss Scaling 不改变等效学习率**：由于优化器更新参数前执行了等价的除法还原（Unscale），只要未出现梯度溢出或下溢，Loss Scaling 对参数实际更新量保持严格恒等。
3. **梯度累积对显存与速度的影响**：将大 Batch 拆分为多个 Micro-Batch 顺序执行前向反向并累加梯度（Gradient Accumulation），可将动态激活显存按累积步数成比例降低（不包含依赖全局批次统计量的 BatchNorm）；但由于增加了内核调度次数与通信同步次数，单步总耗时通常持平或略长，属于用时间换显存空间的策略。

---

## 六、课后练习与延伸阅读

### 练习 1：$\mathrm{Softplus}(z)$ 的数值稳定化推导（数学推导）
在逻辑回归与能量模型中常需计算 $\mathrm{Softplus}(z) = \log(1 + e^z)$。当 $z = 1000$ 时直接计算会产生 `inf`。请用 Log-Sum-Exp 恒等技巧，推导对任意实数 $z \in (-\infty, +\infty)$ 均不发生溢出的稳定计算式。

<details>
<summary>查看解答</summary>

- 将 $1$ 改写为 $e^0$，则 $\log(1 + e^z) = \log(e^0 + e^z)$ 为二元 LSE 形式。
- 令 $M = \max(0, z)$，提取公因子 $e^M$：
  $$\log(1 + e^z) = \max(0, z) + \log\big(e^{0 - \max(0, z)} + e^{z - \max(0, z)}\big) = \max(0, z) + \log\big(1 + e^{-|z|}\big)$$
- 验证极端情况：当 $z = 1000$ 时，输出 $1000 + \log(1 + e^{-1000}) = 1000.0$；当 $z = -1000$ 时，输出 $0 + \log(1 + e^{-1000}) = 0.0$。由于指数项恒为 $-|z| \le 0$，函数在全实数域均不发生上溢。

</details>

### 练习 2：ReLU 不可导拐点对梯度检查的影响（排查分析）
某开发者在 `float64` 下对包含 ReLU 激活函数的网络执行中心差分梯度检查，大部分元素相对误差小于 $10^{-9}$，唯独个别参数在某次测试中相对误差达到 $0.33$。请分析造成该现象的原因及验证手段。

<details>
<summary>查看解答</summary>

- **原因（ReLU 拐点效应）**：当某神经元预激活输入 $z$ 落在零点极邻域（$|z| < \epsilon$）时，$\theta_i + \epsilon$ 与 $\theta_i - \epsilon$ 可能分别位于 $z > 0$（导数 $1$）和 $z < 0$（导数 $0$）两侧。中心差分求得的是跨越折点的平均斜率（介于 $0$ 与 $1$ 之间），从而与解析次梯度（$0$ 或 $1$）产生较大偏差。
- **排查验证方法**：更换随机种子避开预激活零点，或将网络激活函数临时替换为处处光滑的 `SiLU` / `tanh` 重新检查；若相对误差立即回落至 $10^{-8}$ 以下，即可确认反向传播实现无误。

</details>

### 练习 3：SGD 与 AdamW 优化器的静态显存核算（系统计算）
在纯 FP32 精度下训练一个 $13\text{B}$（$1.3 \times 10^{10}$ 参数）模型：若使用无动量的普通 SGD，静态显存需要多少 GB？若改用 AdamW 优化器，静态显存需要多少 GB？

<details>
<summary>查看解答</summary>

- **无动量普通 SGD**：仅需存储 FP32 参数（4B）与 FP32 梯度（4B），共 $8\text{ B/param}$：
  $$13\text{B} \times 8\text{ B} = 104\text{ GB}$$
- **AdamW 优化器**：需额外存储一阶动量 $m_t$（4B）与二阶方差 $v_t$（4B），共 $16\text{ B/param}$：
  $$13\text{B} \times 16\text{ B} = 208\text{ GB}$$
  优化器状态单独占用了 $104\text{ GB}$ 显存，这也是 8-bit AdamW、Adafactor 及 ZeRO 状态分片在训练百亿级以上模型时成为标配的原因。

</details>

### 延伸阅读
- 斯坦福 CS231n 课程讲义（Optimization & Gradient Checking）：[CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/)
- 《动手学深度学习》在线中文教材（第 4.8 节数值稳定性与第 12 章计算性能）：[Dive into Deep Learning (zh.d2l.ai)](https://zh.d2l.ai/)
- 3Blue1Brown 神经网络与深度学习系列：[3Blue1Brown: Neural Networks Playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)

---

> **导航**：[← 上一章：07.4 大模型推理与系统专题：Scaling Laws、MoE、量化与 RAG/Agent](../07_大模型LLM与扩散生成模型/07_4_大模型推理与系统专题_ScalingLaws_MoE混合专家与RAG_Agent直觉.md) | [返回专栏总目录](../../README.md) | [在线练习中心](../../docs_html/exercises.html) | [下一节：08.2 端到端全流程实战蓝图：手写 Mini-GPT 与自查清单 →](./08_2_端到端全流程实战蓝图_从零手写微型GPT与深度学习自查清单.md)
