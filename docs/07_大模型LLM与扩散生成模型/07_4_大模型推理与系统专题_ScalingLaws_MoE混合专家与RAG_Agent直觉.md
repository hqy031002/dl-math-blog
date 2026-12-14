> **导航**：[← 上一节：07.3 扩散生成模型入门：从加噪破坏到一步步去噪创造图像](./07_3_扩散生成模型入门_从加噪破坏到一步步去噪创造图像.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab07_llm_sampling_diffusion.py`](../../code_labs/lab07_llm_sampling_diffusion.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：08.1 梯度检查与数值稳定性：LogSumExp 技巧、混合精度与显存账本 →](../08_深度学习工程实战与专题进阶/08_1_梯度检查与数值稳定性_LogSumExp技巧_混合精度与显存账本.md)

# 07.4 大模型推理与系统专题：Scaling Laws、MoE 混合专家、量化与 RAG / Agent

在理解了现代 Transformer 解码器结构与训练对齐流程之后，大模型的工程落地还涉及四个关键的系统级命题：如何根据算力预算规划模型参数与语料规模（**Scaling Laws**），如何在增大参数容量时保持推理计算量可控（**MoE 混合专家**），如何通过低比特表示降低部署显存与带宽压力（**模型量化**），以及如何为静态权重模型接入动态外部知识与工具执行环境（**RAG 与 Agent**）。

本文分别给出上述四个专题的核心数学关系、数值手算示例与纯 NumPy 验证实现。

---

## 一、Scaling Laws 与 Chinchilla 算力最优配比

### 1.1 幂律经验公式与算力估算 $C \approx 6ND$

2020 年 Kaplan 等人以及 2022 年 DeepMind（Hoffmann et al., *Chinchilla*）的实证研究表明，在数据分布一致且架构合理的前提下，大语言模型的测试集交叉熵损失 $L$ 随非嵌入参数量 $N$ 与训练 Token 数量 $D$ 遵循平滑的幂律（Power Law）下降规律：

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

各项物理意义如下：
- **$E$（不可约熵，约 $1.69$）**：自然语言本身固有的随机性熵下界；
- **$\frac{A}{N^\alpha}$**：模型参数容量有限引起的拟合误差项；
- **$\frac{B}{D^\beta}$**：训练语料规模有限引起的样本误差项。
- Chinchilla 论文拟合出的指数经验值分别为 $\alpha \approx 0.34$、$\beta \approx 0.28$，两者量级接近，说明同步扩展参数量与数据量具有相近的边际收益。

**训练总算力 $C \approx 6ND$ 的估算依据**：
1. **前向传播**：单个 Token 经过每个线性权重参数需执行 1 次乘法和 1 次加法（$2\text{ FLOPs}$），故 $N$ 个参数处理 1 个 Token 消耗 $2N\text{ FLOPs}$；
2. **反向传播**：链式法则需计算关于输入激活值的梯度（$2N\text{ FLOPs}$）与关于权重参数的梯度（$2N\text{ FLOPs}$），共消耗 $4N\text{ FLOPs}$；
3. **总计**：处理 $D$ 个 Token 的训练总浮点计算量近似为：
   $$C \approx (2N + 4N) D = 6 N D$$

### 1.2 Chinchilla 最优比例 $D \approx 20N$ 与推理导向的“过训练”策略

在固定总算力预算 $C = 6ND$ 约束下对 $L(N, D)$ 求条件极值，Chinchilla 论文得出训练算力最优的参数与数据配比为：每 1 个模型参数约匹配 20 个训练 Token，即：

$$D_{\text{opt}} \approx 20 N$$

**7B 模型算力账单示例**：
- 按 $D = 20 N$ 配比，7B 参数模型需准备 $D = 20 \times 7 \times 10^9 = 140\text{B}$ Tokens 语料；
- 训练总算力：$C \approx 6 \times (7 \times 10^9) \times (140 \times 10^9) = 5.88 \times 10^{21}\text{ FLOPs}$；
- 以单张 A100（80GB）的 BF16 峰值算力 $312\text{ TFLOPS}$、按 $40\%$ 有效模型算力利用率（MFU）折算为 $125\text{ TFLOPS} = 1.25 \times 10^{14}\text{ FLOP/s}$ 估算，总计算时长为：
  $$\frac{5.88 \times 10^{21}}{1.25 \times 10^{14} \times 3600} \approx 13{,}067\text{ GPU-Hours}$$
  在 64 卡 A100 集群上约需运行 $13{,}067 / (64 \times 24) \approx 8.5$ 天。

**工程演进：为什么现代小尺寸模型普遍显著超过 $20N$？**
例如 Llama-3-8B 使用了约 $15\text{T}$ Tokens（高达 $1875 N$）进行训练。这是因为 Chinchilla 仅优化了**单次训练总成本**，而上线服务的长期推理成本主要与部署时的参数量 $N$ 成正比。与其部署一个满足 Chinchilla 最优比但推理缓慢昂贵的 70B 模型，不如对 8B 紧凑模型施加超大规模语料进行**过训练（Over-training）**，以更高的离线预训练成本换取线上推理吞吐量与单位请求电费的大幅下降。

---

## 二、稀疏混合专家（MoE）：路由计算与负载均衡

在传统稠密（Dense）Transformer 中，参数容量与单步计算量呈严格的线性正比关系。**稀疏混合专家（Sparse Mixture of Experts, MoE）**将单一的 FFN 层替换为 $N$ 个结构相同的并行前馈子网络（Experts），并在入口处引入一个轻量路由器（Router / Gating Network），对每个 Token 仅动态激活其中得分最高的 $K$ 个专家（$K \ll N$），从而实现参数容量与单 Token 计算量的解耦。

![MoE稀疏混合专家动态路由](../../assets/gifs/07_moe_routing.gif)

### 2.1 MoE 核心公式与 4 专家 Top-2 路由手算

设输入 Token 隐状态为 $x \in \mathbb{R}^d$，共有 $N$ 个专家 $E_1(x), \dots, E_N(x)$，路由线性投影矩阵为 $W_r \in \mathbb{R}^{N \times d}$：
1. **路由器打分**：$z = W_r x \in \mathbb{R}^N$；
2. **Top-K 选通与 Softmax 归一化**：仅选取得分最高的 $K$ 个下标集合 $\mathrm{TopK}(z)$，其余 $N - K$ 个专家跳过不计算，对选出专家做局部 Softmax：
   $$g_i(x) = \frac{\exp(z_i)}{\sum_{j \in \mathrm{TopK}(z)} \exp(z_j)}, \qquad i \in \mathrm{TopK}(z)$$
3. **加权聚合**：$y = \sum_{i \in \mathrm{TopK}(z)} g_i(x)\, E_i(x)$。

典型工业模型中，Mixtral 8×7B 总参数为 46.7B，每次激活 8 个专家中的 2 个，单 Token 激活参数量为 12.9B；DeepSeek-V3 总参数为 671B，采用细粒度路由后单 Token 仅激活 37B（约 $5.5\%$）。

**具体数值手算（$N = 4,\; K = 2$）**：
设某 Token 的路由原始打分为 $z = [2.0,\; 0.5,\; 1.5,\; -1.0]$：
1. **Top-2 选通**：选中分数最高的 **Expert 1（$z_1 = 2.0$）** 与 **Expert 3（$z_3 = 1.5$）**，Expert 2 与 Expert 4 不参与运算；
2. **计算门控权重**（减去最大值 $2.0$ 保稳定）：
   - $e^{2.0 - 2.0} = 1.0000$，$e^{1.5 - 2.0} = e^{-0.5} \approx 0.6065$，求和为 $1.6065$；
   - $g_1 = \frac{1.0000}{1.6065} \approx 0.6225$，$g_3 = \frac{0.6065}{1.6065} \approx 0.3775$（两者之和为 $1.0000$）。
3. **加权输出**：若选中专家输出分别为 $E_1(x) = [2.0,\; 4.0]^T$、$E_3(x) = [-1.0,\; 2.0]^T$，则：
   $$y = 0.6225 \begin{bmatrix} 2.0 \\ 4.0 \end{bmatrix} + 0.3775 \begin{bmatrix} -1.0 \\ 2.0 \end{bmatrix} = \begin{bmatrix} 1.2450 - 0.3775 \\ 2.4900 + 0.7550 \end{bmatrix} = \begin{bmatrix} 0.8675 \\ 3.2450 \end{bmatrix}$$

### 2.2 路由坍塌（Routing Collapse）与负载均衡损失

如果路由完全自由竞争，容易发生马太效应：初始略占优势的少数专家获得更多 Token 样本并快速收敛，促使路由器进一步将流量集中向它们倾斜，其余专家因长期得不到梯度而退化闲置，使系统在占用 $N$ 份显存的同时退化为少数专家工作。

为避免该现象，Switch Transformer 与 GShard 引入**负载均衡辅助损失（Load Balancing Loss）**。设批次共包含 $T$ 个 Token，对每个专家 $i$ 统计：
- **$f_i$**：本批次中被实际路由分配给专家 $i$ 的 Token 比例；
- **$P_i$**：本批次所有 Token 对专家 $i$ 的平均路由 Softmax 概率（可微，用于回传梯度至 $W_r$）。

辅助损失定义为：

$$\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i \cdot P_i$$

**均衡态与坍塌态对比（以 $N = 4$ 为例）**：
- **完全均衡状态**（各专家均分 $25\%$ 负载，$f_i = P_i = 0.25$）：
  $$\mathcal{L}_{\text{aux}} = \alpha \cdot 4 \times (4 \times 0.25 \times 0.25) = 1.0\,\alpha$$
- **严重坍塌状态**（全部流量集中至 Expert 1，$f_1 = 1.0,\; P_1 = 0.90$，其余 $f_{2,3,4} = 0$）：
  $$\mathcal{L}_{\text{aux}} = \alpha \cdot 4 \times (1.0 \times 0.90) = 3.6\,\alpha$$

根据柯西-施瓦茨不等式，在 $\sum f_i = 1,\; \sum P_i = 1$ 约束下，当且仅当分布完全均匀时 $\sum f_i P_i$ 取得最小值。梯度下降会自动抑制热门专家的路由偏置并抬升冷门专家概率（注：DeepSeek-V3 进一步采用动态偏置调节策略实现无辅助损失的负载均衡，以免辅助梯度干扰主语言建模任务）。

---

## 三、模型量化基础：浮点位宽与对称 INT8 手算

### 3.1 IEEE 浮点数位宽布局与动态范围

IEEE 754 浮点数表示为 $(-1)^{\text{S}} \times (1.\text{M}) \times 2^{\text{E} - \text{bias}}$。**指数位（Exponent, E）**决定数值可跨越的动态范围，**尾数位（Mantissa, M）**决定局部小数精度。

| 数据格式 | 总位宽 | 符号位 (S) | **指数位 (E)** | 尾数位 (M) | 最大可表示正数 | 深度学习工程定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FP32** | 32 bit (4B) | 1 | **8** | 23 | $\approx 3.4 \times 10^{38}$ | 主权重副本（Master Weights）与基准精度 |
| **FP16** | 16 bit (2B) | 1 | **5** | 10 | $65{,}504$（动态范围较窄） | 易上下溢，训练需配合 Loss Scaling |
| **BF16** | 16 bit (2B) | 1 | **8** | 7 | $\approx 3.4 \times 10^{38}$ | 现代大模型训练主力半精度格式 |
| **INT8** | 8 bit (1B) | — | — | 8 位整数 | $[-128, 127]$ | 推理量化（显存降为 FP32 的 $1/4$） |
| **INT4** | 4 bit (0.5B) | — | — | 4 位整数 | $[-8, 7]$ | 消费级端侧部署与 QLoRA（显存降为 $1/8$） |

深度神经网络对尾数细微舍入噪声具有较强容忍度，但对指数溢出的稳定性非常敏感。**BF16（Brain Float 16）**保留了与 FP32 相同的 8 位指数位，仅截断尾数至 7 位，从而在显存与带宽减半的前提下获得了与 FP32 一致的 $10^{-38} \sim 10^{38}$ 动态范围，大幅降低了溢出风险。

### 3.2 对称 INT8 量化公式与异常值精度退化对比

对于一组浮点权重 $x$，映射到有符号对称整型区间 $[-127, 127]$ 的步骤为：
1. 计算缩放因子（Scale）：$s = \frac{\max_i |x_i|}{127}$；
2. 量化：$q_i = \mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{x_i}{s}\right),\; -127,\; 127\right)$；
3. 反量化重构：$\hat{x}_i = q_i \cdot s$。

**对比算例 1：正常分布权重** $w = [-1.20,\; -0.35,\; 0.00,\; 0.62,\; 1.50]$
- 缩放因子 $s = \frac{1.50}{127} \approx 0.011811$；
- 量化整型：$q = [-102,\; -30,\; 0,\; 52,\; 127]$；
- 反量化重构：$\hat{w} = [-1.2047,\; -0.3543,\; 0.0000,\; 0.6142,\; 1.5000]$；
- 最大绝对误差为 $|0.62 - 0.6142| = 0.0058$（不超过理论半步长上界 $s/2 \approx 0.0059$）。

**对比算例 2：含单个异常值（Outlier）的权重** $w' = [-1.20,\; -0.35,\; 0.00,\; 0.62,\; 15.00]$
- 由于极大值增至 $15.00$，缩放因子被动扩大 10 倍：$s' = \frac{15.00}{127} \approx 0.118110$；
- 前 4 个正常权重被压缩到极窄整数区间：$q' = [-10,\; -3,\; 0,\; 5,\; 127]$；
- 反量化重构：$\hat{w}' = [-1.1811,\; -0.3543,\; 0.0000,\; 0.5906,\; 15.0000]$，其中 $0.62$ 的重构误差跃升至 $0.0294$（扩大为原来的 5 倍）。在 INT4（范围 $[-7, 7]$）下，这些正常权重更会全部下溢为 $0$。

**工业应对方案**：**分组量化（Group-wise Quantization，如 GPTQ / AWQ / GGUF）**不采用整张矩阵共享单一 $s$，而是将张量划分为每组 64 或 128 个元素，各自独立存储缩放因子 $s_g$，从而将少数离群异常值的量化损失严格隔离在局部小组内。

---

## 四、RAG 检索增强生成与 AI Agent 执行闭环

单独的预训练或对齐模型受限于训练语料时间截止点、私有领域知识缺失导致的幻觉问题，以及仅能输出文本而无法直接操作外部系统。工程应用层通过 **RAG** 与 **Agent** 弥补这两类局限。

### 4.1 RAG（检索增强生成）与余弦相似度计算

RAG 将外部文档库切分为文本片段并编码为向量存入向量数据库（Vector Database），在推理前动态召回与当前问题最相关的片段拼接至上下文中作为参考依据。

```mermaid
flowchart LR
    Q["用户提问 Query<br/>如: 本学期期末考在几号?"] --> EMB["Embedding 编码模型<br/>将问题转为向量 q"]
    EMB --> VDB["向量数据库检索<br/>计算余弦相似度 Top-K"]
    DOCS["外挂知识库切片<br/>(PDF / 网页 / 教务通知)"] --> VDB
    VDB -->|"召回最相关原文片段 d*"| PROMPT["拼接增强提示词 Prompt<br/>【参考资料】+【用户问题】"]
    Q --> PROMPT
    PROMPT --> LLM["大语言模型 LLM<br/>严格依据资料作答"]
    LLM --> ANS["带出处的准确回答<br/>(大幅降低幻觉风险)"]
```

**余弦相似度检索手算**：设提问编码向量 $q = [0.8,\; 0.6]^T$（$\|q\|_2 = 1.0$），库中 3 个候选文档向量分别为：
- $d_1 = [0.9,\; 0.4]^T$（《2026 期末考试日程表》），$\|d_1\|_2 = \sqrt{0.97} \approx 0.9849$
- $d_2 = [-0.6,\; 0.8]^T$（《食堂新菜品菜单》），$\|d_2\|_2 = 1.0000$
- $d_3 = [0.6,\; 0.8]^T$（《期中复习提纲》），$\|d_3\|_2 = 1.0000$

代入余弦相似度公式 $\cos(q, d) = \frac{q^T d}{\|q\|_2 \|d\|_2}$：
- $\cos(q, d_1) = \frac{0.8 \times 0.9 + 0.6 \times 0.4}{1.0 \times 0.9849} = \frac{0.96}{0.9849} \approx 0.9747$（Top-1 召回）
- $\cos(q, d_2) = \frac{0.8 \times (-0.6) + 0.6 \times 0.8}{1.0 \times 1.0} = 0.0000$（向量正交）
- $\cos(q, d_3) = \frac{0.8 \times 0.6 + 0.6 \times 0.8}{1.0 \times 1.0} = 0.9600$（Top-2 召回）

### 4.2 AI Agent 与 ReAct 闭环范式

**AI Agent** 以大语言模型作为任务规划核心，通过外接工具接口（搜索引擎、代码沙盒、数据库 API）和状态记忆体，完成多步交互式任务。主流执行框架 **ReAct（Reasoning + Acting）**按“思考（Thought）$\to$ 行动（Action）$\to$ 观察（Observation）”交替推进：

```mermaid
flowchart LR
    USER["复杂目标<br/>如: 计算今日特斯拉股价<br/>乘以 150 股合多少人民币"] --> TH["Thought (推理规划)<br/>需查询实时股价与汇率,<br/>不能依赖静态权重记忆"]
    TH --> ACT["Action (调用外部工具)<br/>search_stock('TSLA')<br/>get_fx_rate('USD','CNY')"]
    ACT --> OBS["Observation (工具返回真实结果)<br/>TSLA = $250.4, 汇率 = 7.20"]
    OBS -->|"拼接回上下文继续推理"| TH2["Thought (再次规划)<br/>数据完备, 调用 Python 执行精确算术,<br/>避免文本心算误差"]
    TH2 --> ACT2["Action (调用代码工具)<br/>run_python('250.4 * 150 * 7.2')"]
    ACT2 --> OBS2["Observation<br/>270432.0"]
    OBS2 --> FINAL["Final Answer<br/>汇报计算结果: 270,432 元人民币"]
```

从底层机制来看，ReAct 本质上仍是自回归文本生成：当模型输出预先约定的结构化工具调用标记（如 JSON 函数签名）时，外围调度器暂停解码并实际执行对应外部函数，随后将执行输出以 `Observation` 角色追加到上下文末尾，再触发模型下一轮自回归生成，直至模型输出最终回答。

---

## 五、NumPy 实现与工程注意点

以下代码完整实现 MoE Top-K 稀疏路由、INT8 对称量化与异常值误差对比、以及 RAG 余弦检索，验证了正文中的所有手算数值。第 07 章综合脚本见 [`lab07_llm_sampling_diffusion.py`](../../code_labs/lab07_llm_sampling_diffusion.py)。

```python
import numpy as np


def softmax(x):
    x_s = x - np.max(x)
    e = np.exp(x_s)
    return e / np.sum(e)


def moe_top_k_forward(router_logits, expert_outputs, k=2):
    """
    MoE Top-K 稀疏路由前向传播
    router_logits:  (N,)      路由器对 N 个专家的原始打分
    expert_outputs: (N, d)    各专家对输入 x 的计算结果（实际仅计算被选中的 k 个）
    """
    top_idx = np.argsort(router_logits)[::-1][:k]
    top_logits = router_logits[top_idx]
    gates = softmax(top_logits)
    y = np.sum(gates[:, None] * expert_outputs[top_idx], axis=0)
    return y, top_idx, gates


def symmetric_int8_quantize(w):
    """INT8 有符号对称量化与反量化"""
    scale = np.max(np.abs(w)) / 127.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    w_hat = q.astype(np.float64) * scale
    max_err = np.max(np.abs(w - w_hat))
    return q, scale, w_hat, max_err


def rag_cosine_search(query_vec, doc_matrix):
    """RAG 向量余弦相似度检索"""
    q_norm = np.linalg.norm(query_vec)
    d_norms = np.linalg.norm(doc_matrix, axis=1)
    sims = (doc_matrix @ query_vec) / (q_norm * d_norms + 1e-12)
    rank = np.argsort(sims)[::-1]
    return sims, rank


if __name__ == "__main__":
    # 1. 验证 MoE 4 专家 Top-2 手算
    logits = np.array([2.0, 0.5, 1.5, -1.0])
    experts = np.array([[2.0, 4.0], [0.0, 0.0], [-1.0, 2.0], [0.0, 0.0]])
    y_moe, idx, g = moe_top_k_forward(logits, experts, k=2)
    print("MoE 选中专家(0-based):", idx, "权重:", np.round(g, 4), "输出 y:", np.round(y_moe, 4))

    # 2. 验证 INT8 对称量化与异常值误差放大现象
    w_normal = np.array([-1.20, -0.35, 0.00, 0.62, 1.50])
    q1, s1, wh1, e1 = symmetric_int8_quantize(w_normal)
    print(f"\n正常分布 INT8: s={s1:.6f}, q={q1}, max_err={e1:.5f}")

    w_outlier = np.array([-1.20, -0.35, 0.00, 0.62, 15.00])
    q2, s2, wh2, e2 = symmetric_int8_quantize(w_outlier)
    print(f"含异常值 INT8: s={s2:.6f}, q={q2}, max_err={e2:.5f}")

    # 3. 验证 RAG 余弦相似度检索
    q_vec = np.array([0.8, 0.6])
    docs = np.array([[0.9, 0.4], [-0.6, 0.8], [0.6, 0.8]])
    sims, rank = rag_cosine_search(q_vec, docs)
    print("\nRAG 余弦相似度:", np.round(sims, 4), "召回排序(0-based):", rank)
```

**工程注意点**：
1. **MoE 减少计算量但不减少静态权重显存**：由于无法预先得知下一批 Token 会被路由器分派给哪几个专家，全部 $N$ 个专家的权重参数都必须常驻加载在 GPU 显存中，因此 MoE 模型部署通常仍需要较高的总显存容量或张量/专家并行切分。
2. **量化压缩比特位宽而非参数数量**：INT4 量化后模型的总参数个数与拓扑连接保持不变，减少的是单参数的存储比特数（从 32 位或 16 位压至 4 位），从而同比例减少权重文件体积与解码期的访存读取带宽。
3. **RAG 与微调的分工边界**：SFT/LoRA 微调适合规范模型输出风格、结构化格式及特定任务推理模式；RAG 适合低成本接入海量、频繁更新且需可溯源的动态事实性知识，企业系统通常采用“微调控格式 + RAG 供事实”的组合方案。

---

## 六、课后练习与延伸阅读

### 练习 1：Scaling Laws 算力预算规划（预算计算）
某实验室计划按 Chinchilla 最优比例（$D \approx 20N$）从零预训练一个 $10\text{B}$（$10^{10}$ 参数）的语言模型。请计算：(1) 需要准备多少 Token 的训练语料？(2) 总训练算力大约为多少 FLOPs？(3) 若总算力预算扩大为原来的 $4$ 倍，根据 Chinchilla 等比例缩放结论，参数量 $N$ 和数据量 $D$ 应分别扩大几倍？

<details>
<summary>查看解答</summary>

- (1) 最优语料规模：$D \approx 20 N = 20 \times 10^{10} = 200\text{B}$ Tokens（2000 亿 Token）。
- (2) 总训练算力：$C \approx 6ND = 6 \times 10^{10} \times 2 \times 10^{11} = 1.2 \times 10^{22}\text{ FLOPs}$。
- (3) 当总算力 $C = 6ND$ 扩大为 $4$ 倍时，由于最优解要求 $N$ 与 $D$ 同步缩放（$N \propto C^{0.5},\; D \propto C^{0.5}$），因此参数量 $N$ 扩大 $2$ 倍（至 $20\text{B}$），数据量 $D$ 同步扩大 $2$ 倍（至 $400\text{B}$），总算力恰好扩大 $2 \times 2 = 4$ 倍。

</details>

### 练习 2：FP16 与 BF16 数值溢出特性对比（底层原理）
若将数值 $x = 80{,}000.0$ 分别转换为 **FP16** 和 **BF16** 表示，两者分别会产生什么结果？为什么在神经网络前向传播中，BF16 仅保留 7 位尾数（约 $2 \sim 3$ 位十进制有效数字）仍能保持训练精度？

<details>
<summary>查看解答</summary>

- **数值表示差异**：FP16 仅含 5 位指数，最大有限正数为 $65{,}504$，因此 $80{,}000.0$ 转换为 FP16 会发生上溢（Overflow）变为 `inf` 进而引发 `NaN`；而 BF16 拥有 8 位指数，动态范围上限达 $3.4 \times 10^{38}$，$80{,}000.0$ 可近似表示为约 $79{,}872$ 而不发生溢出。
- **低尾数精度足够的原因**：随机梯度下降（SGD/Adam）优化过程本身存在批次采样噪声，轻微的表示舍入误差不会破坏梯度方向稳定性；且混合精度训练在梯度累积及优化器更新步仍维护 FP32 主权重（Master Weights），保证微小的参数更新量能够被准确累加。

</details>

### 练习 3：RAG 文档切块策略（系统设计）
在 RAG 系统中，为什么通常不将一篇数百页的 PDF 整体编码为单个向量，而是先切分为每段 300 至 500 字并保留重叠区域（Chunking with Overlap）的小块？

<details>
<summary>查看解答</summary>

1. **避免多主题语义稀释**：固定维度的密集向量（如 1024 维）难以同时表征长文档中包含的上百个独立主题；切分为短文本块后，每段向量聚焦于单一明确语义，能够显著提升向量检索的区分度与召回准确率。
2. **上下文限制与边界保护**：切片粒度可控便于满足大模型 Prompt 的有效窗口及推理成本约束；相邻块之间保留一定重叠字数（如 50 至 100 字），可以避免关键逻辑陈述正好在切分边界处被截断而引发检索漏召回。

</details>

### 延伸阅读
- 《动手学深度学习》在线中文教材：[Dive into Deep Learning (zh.d2l.ai)](https://zh.d2l.ai/)
- 3Blue1Brown 神经网络与深度学习系列：[3Blue1Brown: Neural Networks Playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- Jay Alammar 图解 Transformer：[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- 斯坦福 CS231n 课程讲义：[CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/)

---

> **导航**：[← 上一节：07.3 扩散生成模型入门：从加噪破坏到一步步去噪创造图像](./07_3_扩散生成模型入门_从加噪破坏到一步步去噪创造图像.md) | [返回专栏总目录](../../README.md) | [在线练习中心](../../docs_html/exercises.html) | [下一节：08.1 梯度检查与数值稳定性：LogSumExp 技巧、混合精度与显存账本 →](../08_深度学习工程实战与专题进阶/08_1_梯度检查与数值稳定性_LogSumExp技巧_混合精度与显存账本.md)
