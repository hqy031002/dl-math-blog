> **导航**：[← 上一章：12.3 模型压缩与高效部署](../12_图神经网络与AI前沿拓展/12_3_模型压缩与高效部署_知识蒸馏_剪枝与FlashAttention内存墙直觉.md) | [返回专栏总目录](../../README.md) | [配套源码：`lab14_ai_prompt_tuning_lab.py`](../../code_labs/lab14_ai_prompt_tuning_lab.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：13.2 AI 辅助科学调参实战 →](./13_2_AI辅助科学调参实战_消融实验_超参搜索与日志诊断Prompt模板库.md)

# 13.1 用 AI 高效辅助深度学习编程：从数学公式到 PyTorch 代码的协作心法

在深度学习课程实验与科研复现中，使用 AI 编程助手时常见的两类偏差是：一类是完全手写所有样板代码，将大量时间消耗在 `Dataset` 读写、训练循环与基础绘图排错上；另一类是将需求粗略交给 AI 生成后直接运行，只要未报语法错误便认为实现正确，最终却面临模型不收敛或指标异常而无从排查的困境。

高效的工程协作模式要求明确角色分工：**开发者负责定义数学公式、张量维度契约与边界条件（规格设计）；AI 负责生成 PyTorch 模块、数据管线与测试脚手架（代码实现）；开发者通过三步标准验证流程完成代码验收（质量核查）。**

```mermaid
flowchart LR
    A["1. 规格定义<br/>明确数学公式、张量 Shape 与数值边界"] --> B["2. 代码生成<br/>AI 输出 PyTorch 模块、DataLoader 与单测"]
    B --> C["3. 工程验收<br/>Shape 断言 + 初始 Loss 校验 + 单 Batch 过拟合"]
    C -->|"未通过：反馈实测报错或 Shape 偏差"| B
    C -->|"全部通过：计算链路可信"| D["4. 合入主实验开展训练与调参"]
```

| 任务环节 | AI 辅助的典型表现 | 开发者必须核查的关键点 |
| :--- | :--- | :--- |
| 样板代码（`DataLoader`、日志、绘图） | 生成效率高，适合快速搭建框架 | 检查训练/验证/测试集隔离及 `shuffle` 设置，防止数据泄露 |
| 公式转代码（注意力、自定义 Loss） | 依赖提示词精度，规格模糊时会自行假设 | 显式锁定公式下标、归约维度（`dim`）与数值稳定写法 |
| 张量维度与内存排布 | 易发生隐式广播或 `view` 维度错位 | 在关键节点添加 `assert` 强制校验 Shape 与设备一致性 |

深度学习工程中最隐蔽的风险往往不是报错退出的 `SyntaxError` 或 `RuntimeError`，而是**静默错误（Silent Bug）**——程序可以正常执行前向与反向传播，GPU 利用率正常，但实际计算的数学逻辑偏离了预期目标。

---

## 一、四层规格提问框架：S-D-C-V 契约法

如果向 AI 提供模糊指令（如“写一个简洁高效的注意力层”），模型在遇到未指定细节时会按训练语料中的常见模式自行补全，往往埋下隐蔽错误。推荐采用 **S-D-C-V 四层契约法** 精确约束代码生成：

1. **S — Spec（数学契约）**：写明精确的数学表达式、归约或 Softmax 作用的维度（如 `dim=-1` 与 `dim=1` 的区别）、缩放系数（如 $1/\sqrt{d_k}$）以及线性层是否保留偏置 `bias`。
2. **D — Dimensions（Shape 维度约束）**：标明所有输入输出张量的形状、数据类型（`float32` / `bool` / `int64`）与布尔掩码语义（例如明确 `pad_mask: (B, T)` 中 `True` 代表填充位还是有效位，不同开源库约定往往相反）。
3. **C — Constraints（数值与边界约束）**：堵死常见数值隐患——因果掩码与 Padding 在 Softmax 前填充 `-inf` 而非 `0`、处理全 Padding 行防止产生 `0/0 = NaN`、禁止原地修改张量破坏自动求导计算图、指定 PyTorch 2.x 现代 API。
4. **V — Verification（单元测试自检）**：要求在 `if __name__ == "__main__":` 中附带可执行的验证断言，覆盖输出维度校验、防信息泄露扰动测试、极值边界测试及 `backward()` 梯度有限性测试。

### 1.1 实战对照：因果多头自注意力层

- **低效模糊提问**：“请用 PyTorch 写一个带掩码的多头自注意力层，用于 Decoder，尽量简洁。”
  - *潜在隐患*：AI 自行决定 Mask 布尔极性；可能将遮挡分数乘 `0` 导致未来信息泄露；可能直接 `view(B, H, T, D)` 打乱序列内存；且缺少自动化验证逻辑。
- **S-D-C-V 规范提问**：
```text
请用 PyTorch 2.x 实现 `CausalMultiHeadAttention(nn.Module)`，严格遵守以下四层 S-D-C-V 契约：
[S - 数学契约] Q, K, V 经线性投影后分 H 头（D = d_model // H），Scores = (Q @ K^T) / sqrt(D)，A = softmax(Scores + Mask, dim=-1)，输出 W_o(Concat(A @ V))。
[D - Shape 维度约束] 输入 x: float(B, T, d_model)；可选 key_padding_mask: bool(B, T)（规定 True 表示该位置是 Padding 需遮挡）；输出 out: float(B, T, d_model)。
[C - 数值与边界约束] 位置 i 仅能看到 j <= i；未来位置与 Padding 在 Softmax 前必须 masked_fill 为 float('-inf')，且在 float32 精度下算 Softmax 防混合精度溢出；若某行全被遮挡，需防 Softmax 输出 NaN；拆头必须先 view(B, T, H, D) 再 transpose(1, 2)。
[V - 单元测试自检] 在 __main__ 编写 3 项 assert：(1) (B=2, T=7, d_model=32, H=4) 输出严格为 (2, 7, 32)；(2) 随机扰动输入后半段 x[:, 4:, :] 时，前半段输出 out[:, :4, :] 的最大绝对变化 < 1e-6（验证因果性）；(3) out.sum().backward() 后全部参数 .grad 非 None 且 torch.isfinite 全为 True。
```

### 1.2 实战对照：对称图文对比损失（InfoNCE）

```text
请用 PyTorch 2.x 实现对称图文对比损失 `SymmetricInfoNCELoss(nn.Module)`：
[S - 数学契约] 对图像特征 img_emb 与文本特征 txt_emb 沿最后一维做 L2 归一化，计算相似度矩阵 logits = (img_norm @ txt_norm.T) / tau；分别对行（图搜文）和列（文搜图）以对角线下标 [0..B-1] 为正样本算交叉熵并取平均：0.5 * (CE(logits, arange(B)) + CE(logits.T, arange(B)))。
[D - Shape 维度约束] img_emb, txt_emb: float(B, D)；标量温度 tau > 0（可传 float 或可学习标量参数）；返回标量 loss: ()。
[C - 数值与边界约束] 归一化必须用 F.normalize(..., p=2, dim=-1, eps=1e-8) 防止全零向量除零；严禁在调用 F.cross_entropy 前手写 softmax；若 tau 可学习，前向时需 clamp 限制在 [0.01, 100.0] 范围内防指数溢出。
[V - 单元测试自检] 在 __main__ 编写 3 项 assert：(1) 输入 B=8, D=16 校验输出为标量且无 NaN；(2) 当 B=8 且特征随机正交/均等时，tau=1.0 下初始 loss 接近 ln(8) ≈ 2.0794；(3) 验证 img_emb.requires_grad=True 时反向传播梯度有限且非全零。
```

---

## 二、代码合入前的三步标准验收流程

即使采用了 S-D-C-V 契约生成代码，在合并进入大规模训练任务前，仍建议执行以下三步验证流程（源自 Andrej Karpathy《神经网络训练秘籍》的工程实践）：

### 2.1 Shape 与设备契约断言

在张量形态变换和损失函数计算前加入显式断言，防止隐式广播与设备错配静默传播：
```python
assert logits.shape == (B, num_classes), f"logits 形状异常: {tuple(logits.shape)}"
assert targets.shape == (B,), f"标签应为 1D (B,)，实得 {tuple(targets.shape)}"
assert logits.device == targets.device, f"设备不一致: {logits.device} vs {targets.device}"
assert torch.isfinite(loss), f"Loss 出现 NaN/Inf: {loss.item()}"
```

### 2.2 单 Batch 过拟合测试

在运行全量数据集前，从训练集中抽取 **1 个微型 Batch（例如 4～8 条样本）**，**关闭 Dropout、关闭 Weight Decay、关闭随机数据增强**，使用适中偏大的学习率（如 AdamW `lr=1e-2`）仅对该 Batch 迭代更新 100～200 步：
- **通过标准**：分类 Loss 稳定下降至 `< 1e-3`（样本准确率达到 100%）。这说明数据加载、前向传播、损失计算、反向传播及参数更新整条链路工作正常。
- **失败排查**：如果模型无法记忆少量固定样本，应立即停止并检查代码实现（常见原因包括遗漏 `optimizer.zero_grad()`、输入与标签错位、双重 Softmax 或中间调用了 `.detach()` 阻断梯度），此时调整超参数无法解决问题。

### 2.3 初始 Loss 校验（$\ln K$）与数值梯度检查

- **第 0 步初始 Loss 校验**：在标准小随机权重初始化下，网络初始输出的 logits 接近于 $0$，经 Softmax 后的预测概率接近均匀分布 $1/K$。代入交叉熵公式：
  $$\mathcal{L}_0 \approx -\ln\left(\frac{1}{K}\right) = \ln K$$
  因此，$K$ 分类交叉熵在第 0 步的理论初始 Loss 约等于 $\ln K$（如 2 分类约为 `0.6931`，10 分类约为 `2.3026`，1000 分类约为 `6.9078`）。若初始值明显偏离理论值（例如达到 `15.4` 或 `0.002`），需立即检查初始化方差、输入特征归一化或标签编码范围。
- **中心差分数值梯度检查**：对于手写的自定义算子或损失函数（详见 [08.1 梯度检查与数值稳定性](../08_深度学习工程实战与专题进阶/08_1_梯度检查与数值稳定性_LogSumExp技巧_混合精度与显存账本.md)），在 `float64` 双精度下取微扰 $\varepsilon = 10^{-5}$，利用中心差分公式 $g_{\text{num},i} = \frac{\mathcal{L}(\theta+\varepsilon e_i)-\mathcal{L}(\theta-\varepsilon e_i)}{2\varepsilon}$ 校验解析梯度，要求相对误差 $\frac{\|g_{\text{ana}}-g_{\text{num}}\|_2}{\|g_{\text{ana}}\|_2+\|g_{\text{num}}\|_2} < 10^{-6}$（PyTorch 可直接调用 `torch.autograd.gradcheck`）。

---

## 三、深度学习工程中 6 类常见静默 Bug 排查与代码对照

以下是辅助编程与代码复现中最常出现的 6 类无报错逻辑错误及其定量根因分析。

### 3.1 `nn.CrossEntropyLoss` 前重复调用 `Softmax`

- **典型现象**：第 0 步初始 Loss 仍接近 $\ln K$（具有极强迷惑性），但训练后期训练集准确率已达 99% 时，训练 Loss 却停滞在某个固定下界无法继续降低。
- **根因分析**：PyTorch 的 `nn.CrossEntropyLoss` 内部已整合 `LogSoftmax + NLLLoss`，要求输入为未归一化的原始 logits。若模型 `forward` 末尾额外输出了 `torch.softmax(x, dim=-1)`，输入给损失函数的概率向量各分量被限制在 $[0, 1]$ 之间。
  以 10 分类为例，即便模型已完美预测出 `[1.0, 0.0, ..., 0.0]`，送入 `CrossEntropyLoss` 内部的第二层 Softmax 后，正确类别概率存在理论上限：
  $$p_{\max} = \frac{e^1}{e^1 + 9 \cdot e^0} = \frac{2.71828}{11.71828} \approx 0.23197 \implies \mathcal{L}_{\min} = -\ln(0.23197) \approx 1.4612$$

```python
# [错误] forward 多套一层 softmax，双重指数压缩梯度，10 分类 Loss 下界锁死在 1.4612
def forward(self, x):
    return torch.softmax(self.head(x), dim=-1)
loss = nn.CrossEntropyLoss()(model(x), y)

# [正确] 模型输出原始 logits，仅在需要输出概率展示时再显式调用 softmax
def forward(self, x):
    return self.head(x)
logits = model(x)
loss = nn.CrossEntropyLoss()(logits, y)
```

### 3.2 累加带计算图的 `loss` 张量引发显存泄漏，及训练/评估状态未隔离

- **典型现象**：小模型在低 Batch Size 下前 1～2 个 Epoch 显存正常，随后显存占用线性增长，最终触发 `CUDA out of memory`。
- **根因分析**：PyTorch 中的 `loss` 是绑定了整条动态反向传播计算图的 `Tensor` 对象。若在统计平均损失时写成 `epoch_loss += loss`，`epoch_loss` 会持有每个 Step 的计算图引用，导致中间激活张量无法被垃圾回收机制释放。此外，训练循环中遗漏 `optimizer.zero_grad(set_to_none=True)` 会导致梯度跨步累加；验证循环中遗漏 `model.eval()` 与 `torch.no_grad()` 则会导致 Dropout 继续生效、BatchNorm 统计量被验证集污染以及构建冗余计算图。

```python
# [错误] 未清零梯度；epoch_loss 持有计算图导致 OOM；验证阶段未关闭训练态与建图
loss = criterion(model(x), y); loss.backward(); optimizer.step()
epoch_loss += loss
val_loss = sum(criterion(model(x), y) for x, y in val_loader)

# [正确] 隔离训练与评估模式，日志累加使用 .item() 剥离计算图
model.train()
optimizer.zero_grad(set_to_none=True)
loss = criterion(model(x), y)
loss.backward()
optimizer.step()
epoch_loss += loss.item()

model.eval()
with torch.no_grad():
    for x, y in val_loader:
        val_sum += criterion(model(x), y).item() * x.size(0)
```

### 3.3 维度未对齐引发右对齐广播：`(B, 1)` 减 `(B,)` 扩充为 `(B, B)`

- **典型现象**：在简单回归任务中，模型对所有不同输入样本均输出相同的常数预测值（接近标签均值），且用真值代入计算 MSE 仍不为 0。
- **根因分析**：假设线性层输出 `pred` 形状为 `(4, 1)`，而数据集返回的标签 `y` 形状为 `(4,)`，标签为 `[1, 2, 3, 4]`。根据 NumPy/PyTorch 右对齐广播规则，`(4,)` 会先补齐前导维度为 `(1, 4)`，相减后静默广播成 `(4, 4)` 全配对矩阵：
  $$\text{pred} - y = \begin{bmatrix} \hat{y}_1 - y_1 & \hat{y}_1 - y_2 & \hat{y}_1 - y_3 & \hat{y}_1 - y_4 \\ \hat{y}_2 - y_1 & \hat{y}_2 - y_2 & \hat{y}_2 - y_3 & \hat{y}_2 - y_4 \\ \hat{y}_3 - y_1 & \hat{y}_3 - y_2 & \hat{y}_3 - y_3 & \hat{y}_3 - y_4 \\ \hat{y}_4 - y_1 & \hat{y}_4 - y_2 & \hat{y}_4 - y_3 & \hat{y}_4 - y_4 \end{bmatrix}$$
  最小化该矩阵的均方误差等价于迫使每一个 $\hat{y}_i$ 同时逼近全部标签 $[1, 2, 3, 4]$，其唯一解析最优解即为样本均值 $\bar{y} = 2.5$（此时 MSE 卡在 $1.25$）。

```python
# [错误] (64, 1) - (64,) 静默广播成 (64, 64) 矩阵，不报错但优化目标彻底改变
loss = ((model(x) - y) ** 2).mean()

# [正确] 显式 squeeze(-1) 对齐维度（避免无参 squeeze() 在 B=1 时退化为标量）并加断言
pred = model(x).squeeze(-1)
assert pred.shape == y.shape, f"形状不匹配: pred={pred.shape}, y={y.shape}"
loss = F.mse_loss(pred, y)
```

### 3.4 预处理泄露、同源切片跨集与评估 `shuffle=True` 错位

- **典型现象**：本地交叉验证指标极高（如 99%），但测试集或外部部署准确率跌至接近随机水平；或评估准确率正常，但导出的预测提交文件完全错位。
- **根因分析**：
  1. **全局统计泄露**：在划分训练集与验证集前对全部样本执行 `StandardScaler().fit_transform(X_all)`（或全集构建词表/IDF），导致验证集的分布统计量泄露给训练预处理阶段。
  2. **同源样本跨集泄露**：例如医疗影像同一病人的相邻切片、视频相邻帧或同一时序实体的滑动窗口切片，未按实体分组（`GroupKFold`）而直接随机划分，导致高度相似的同源样本同时出现在训练集与验证集。
  3. **验证/测试 `DataLoader` 误开 `shuffle=True`**：评估单 Batch 时预测与标签同步打乱，内部计算的 `val_acc` 看似正常，但当收集预测结果列表与外部有序样本 ID 对齐输出时，对应关系彻底错位。

```python
# [错误] 先全局 fit_transform 再划分数据集，造成验证集统计量泄露
X_scaled = StandardScaler().fit_transform(X_all)
X_tr, X_val = train_test_split(X_scaled, test_size=0.2, random_state=42)

# [正确 1] 先按独立实体/时间划分数据集，仅在训练集上调用 fit
X_tr, X_val = train_test_split(X_all, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_val = scaler.transform(X_val)

# [正确 2] 仅训练 DataLoader 开启 shuffle=True，验证与测试严格锁定 shuffle=False
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
```

### 3.5 AI 幻觉调用已废弃或不存在的库接口

大语言模型训练语料跨度较大，可能混合旧版本 API 或虚构参数名称，例如生成 `nn.Linear(64, 32, activation='relu')`（`Linear` 并不存在 `activation` 参数），或者沿用已废弃接口（如旧版 `torch.cuda.amp.autocast()`，在 PyTorch 2.4+ 中推荐使用 `torch.amp.autocast('cuda', dtype=torch.bfloat16)`）。

遇到存疑的库接口或参数签名时，直接在命令行通过 Python `inspect` 模块核实：
```bash
python -c "import inspect, torch; print(inspect.signature(torch.nn.Linear))"
```

### 3.6 `view`/`reshape` 粗暴拆分多头注意力导致内存顺序错位

在多头注意力中，设批量 $B=1$，序列长度 $T=3$，头数 $H=2$，每头维度 $D=2$（总维度 $H \times D = 4$）。线性投影输出 `q` 的形状为 `(1, 3, 4)`，其在内存中连续存储的 12 个元素依次为：
`[10, 11, 12, 13 | 20, 21, 22, 23 | 30, 31, 32, 33]`（十位代表词位置 1/2/3；个位 `0,1` 属于 Head 0，个位 `2,3` 属于 Head 1）。

如果直接调用 `q.view(1, 2, 3, 2)`，`view` 仅按线性内存顺序每 6 个元素切片，导致 Head 0 错误分得 `[[10, 11], [12, 13], [20, 21]]`——第 1 个词的 Head 1 特征被错当成了第 2 个词的特征。尽管输出形状依然满足 `(1, 2, 3, 2)`，语义已被彻底打乱。

```python
# [错误] 直接 view(B, H, T, D) 按线性内存切分，混叠时间轴与注意力头轴
q_bad = q.view(B, H, T, D)

# [正确] 先在最后一维拆出 (H, D)，再通过 transpose 交换时间维 T 与头维 H
q_good = q.view(B, T, H, D).transpose(1, 2)               # 形状: (B, H, T, D)
# 多头合并时需逆序 transpose，调用 contiguous() 重排物理内存后再 view 回 (B, T, H*D)
out = out_heads.transpose(1, 2).contiguous().view(B, T, H * D)
```

---

## 四、纯 NumPy 对应自检代码

下面用零依赖纯 NumPy 代码复现三步验收流程与上述核心静默 Bug（完整实验脚本见 [lab14_ai_prompt_tuning_lab.py](../../code_labs/lab14_ai_prompt_tuning_lab.py) Part 1）：

```python
import numpy as np

def softmax(z, axis=-1):
    e = np.exp(z - np.max(z, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)

def ce_logits(logits, y):
    p = softmax(logits, axis=-1)
    return -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))

rng = np.random.default_rng(42)
# 1) 初始 Loss ≈ ln(K) & 3.1（双重 Softmax 下界 1.4612）
B, K = 32, 10
y = rng.integers(0, K, size=B)
print(f"[初始 Loss] 理论 ln(10)={np.log(K):.4f} | 实测={ce_logits(rng.normal(0, 0.01, (B, K)), y):.4f}")
perf = np.zeros((B, K)); perf[np.arange(B), y] = 20.0
print(f"[Bug 1] 正常完美 CE={ce_logits(perf, y):.6f} | 双重 Softmax 下界={ce_logits(softmax(perf), y):.4f}")

# 2) 3.3：静默广播 (4,1) - (4,) -> (4,4)
pred_col, y_1d = np.array([[1.], [2.], [3.], [4.]]), np.array([1., 2., 3., 4.])
print(f"[Bug 3] 正常 MSE={np.mean((pred_col.squeeze(-1)-y_1d)**2):.4f} | 静默广播错算={np.mean((pred_col-y_1d)**2):.4f}")

# 3) 3.6：多头 reshape 与 transpose 错位对比
q = np.array([[[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]]])  # (1, T=3, H*D=4)
print("[Bug 6] 正确 Head0:\n", q.reshape(1, 3, 2, 2).transpose(0, 2, 1, 3)[0, 0])
print("[Bug 6] 错误 Head0 (混入 token0 的 Head1):\n", q.reshape(1, 2, 3, 2)[0, 0])

# 4) 中心差分梯度检查 + 单 Batch 4 样本过拟合
X_m, y_m = rng.normal(size=(4, 6)), np.array([0, 1, 2, 0])
W, b = rng.normal(0, 0.1, (6, 3)), np.zeros(3)
def loss_grad(Wc, bc):
    p = softmax(X_m @ Wc + bc)
    L = -np.mean(np.log(p[np.arange(4), y_m] + 1e-12))
    dz = p.copy(); dz[np.arange(4), y_m] -= 1.0; dz /= 4.0
    return L, X_m.T @ dz, dz.sum(axis=0)

_, gW, _ = loss_grad(W, b)
eps = 1e-5; Wp, Wm = W.copy(), W.copy(); Wp[0, 0] += eps; Wm[0, 0] -= eps
g_num = (loss_grad(Wp, b)[0] - loss_grad(Wm, b)[0]) / (2 * eps)
print(f"[梯度检查] 相对误差={abs(gW[0,0]-g_num)/(abs(gW[0,0])+abs(g_num)+1e-12):.2e}")
for _ in range(150):
    L, gW, gb = loss_grad(W, b); W -= 0.5 * gW; b -= 0.5 * gb
print(f"[单 Batch 过拟合] 150 步后 Loss={L:.6f} -> {'PASS' if L < 1e-2 else 'FAIL'}")
```

---

## 五、排错思考题

1. **初始 Loss 与下界定位**：在 CIFAR-10（$K=10$）分类实验中，第 0 步初始 Loss 为 `2.3026`，训练 50 轮后训练集准确率达到 99%，但训练 Loss 始终卡在 `1.4612` 附近无法继续下降。请定位原因并给出定量推导。
   <details>
   <summary>点击查看参考解答</summary>

   - **根因**：对应 3.1 节错误——模型最后一层输出前加了 `Softmax`，外部损失又使用了 `nn.CrossEntropyLoss`。
   - **定量证明**：初始化时 logits $\approx 0$，经第一层 Softmax 后输出均匀分布 `0.1`，再次经由交叉熵内部的 Softmax 仍为均匀分布，因此第 0 步 Loss 仍等于 $\ln 10 \approx 2.3026$。当训练后期模型将正类概率学到接近 `1.0`、其余类为 `0.0` 时，送入第二层 Softmax 后正类概率存在上界 $\frac{e^1}{e^1+9e^0} = 0.23197$，取负对数 $-\ln(0.23197) = 1.46115$，形成无法突破的下界。移除模型末尾的 `Softmax` 即可恢复正常。
   </details>

2. **静默广播手算诊断**：取 4 条回归样本（标签 $y = [10, 20, 30, 40]$）做单 Batch 过拟合测试，训练 500 步后 MSE 停留在 `125.0`，且 4 条样本的预测输出全部为 `25.0`。请解释原因并手算 `125.0` 的数值来源。
   <details>
   <summary>点击查看参考解答</summary>

   - **根因**：对应 3.3 节错误——模型输出形状 `(4, 1)` 减去标签形状 `(4,)` 触发右对齐广播，实际优化目标变为 $(4, 4)$ 矩阵上的均方误差 $\mathcal{L} = \frac{1}{16}\sum_{i=1}^4\sum_{j=1}^4 (\hat{y}_i - y_j)^2$。
   - **手算验证**：对每个 $\hat{y}_i$ 求导置零得唯一极小点为标签均值 $\hat{y}_i^* = \bar{y} = \frac{10+20+30+40}{4} = 25.0$。代回损失式得 $\mathcal{L} = \frac{(15^2+5^2+5^2+15^2)}{4} = \frac{500}{4} = 125.0$。在计算损失前执行 `pred = model(x).squeeze(-1)` 并添加 `assert pred.shape == y.shape` 即可解决。
   </details>

3. **显存增长与导出结果错位**：某训练脚本第 1 个 Epoch 显存占用 `2.1 GB`，第 2 个 Epoch 涨至 `4.3 GB`，第 3 个 Epoch 报 `CUDA out of memory`；同时验证集内存内评估准确率达 `92%`，但将验证集预测结果按顺序写入 `submission.csv` 并与有序文件名比对时，准确率跌至 `10%`（随机水平）。请问脚本存在哪两处错误？
   <details>
   <summary>点击查看参考解答</summary>

   - **显存增长根因**：对应 3.2 节错误——在循环中执行了 `train_loss += loss` 而非 `loss.item()`（或将未脱离计算图的 `loss` 张量存入列表），使每一步的计算图持续累积无法回收，导致显存随步数线性上涨。
   - **导出结果错位根因**：对应 3.4 节错误——构建 `val_loader` 时错误设置了 `shuffle=True`。评估循环内部 `pred` 和 `y` 同批次同步打乱，因此内存计算出的 `val_acc = 92%` 数值看似正常；但按遍历顺序将预测结果写入固定顺序的文件名列表时，样本顺序已完全打乱。验证与测试 `DataLoader` 必须强制设置 `shuffle=False`。
   </details>

---

## 六、延伸阅读

- **Andrej Karpathy《神经网络训练秘籍》**：[https://karpathy.github.io/2019/04/25/recipe/](https://karpathy.github.io/2019/04/25/recipe/)（单 Batch 过拟合与初始 Loss 校验原始出处）
- **PyTorch 官方教程**：[https://pytorch.org/tutorials/](https://pytorch.org/tutorials/)（核验 API 签名与 `autograd.gradcheck` 规范）
- **《动手学深度学习》（D2L 官方中文版）**：[https://zh.d2l.ai/](https://zh.d2l.ai/)
