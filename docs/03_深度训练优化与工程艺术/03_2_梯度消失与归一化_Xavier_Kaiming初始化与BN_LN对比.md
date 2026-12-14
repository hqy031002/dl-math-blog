> **导航**：[← 上一节：03.1 优化器进化史](./03_1_优化器进化史_SGD_Momentum_RMSProp到Adam偏差修正.md) | [返回专栏总目录](../../README.md) | **当前：第 03 章 · 第 02 节** | [配套源码：`lab03_optimizers_bn_dropout.py`](../../code_labs/lab03_optimizers_bn_dropout.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：03.3 Dropout 与权重衰减 →](./03_3_Dropout与权重衰减_深度网络如何防止死记硬背.md)

# 03.2 梯度消失与归一化：Xavier / Kaiming 初始化与 BN / LN 对比

深层神经网络由数十甚至上百个线性变换与非线性激活层依次复合而成。前向激活信号与反向梯度信号在逐层传递过程中都服从连乘规律：只要每一层的平均缩放系数稍微偏离 $1.0$，经过多层累积后就会产生指数级衰减或放大。

本文围绕“信号尺度稳定”这一核心问题展开：
1. 量化说明多层信号连乘导致的梯度消失与梯度爆炸现象；
2. 证明全零初始化引发的神经元对称性退化问题；
3. 利用概率论方差公式零跳步推导出 Xavier 与 Kaiming（He）初始化方差；
4. 剖析 BatchNorm 的四步标准化流程、可学习参数 $\gamma,\beta$ 的作用与 `train` / `eval` 模式差异，并完成 $4\times 2$ 矩阵手算；
5. 通过张量维度切面对比 BatchNorm、LayerNorm 与 RMSNorm 的计算轴向与适用架构。

---

## 一、问题引入：多层信号连乘的尺度失控

假设一个深度网络共有 $50$ 层，每层前向或反向传递对信号幅度的平均缩放系数为 $\alpha$，经过 $50$ 层连乘后的累积倍率为 $\alpha^{50}$：

- **梯度消失（$\alpha < 1$）**：若每层仅衰减 $20\%$（即 $\alpha = 0.8$），经过 $50$ 层后信号尺度只剩
  $$0.8^{50} \approx 1.43 \times 10^{-5}$$
  信号缩小了约 $7$ 万倍。反向传播时浅层参数接收到的梯度接近于 $0$，底层特征提取器几乎无法更新。
- **梯度爆炸（$\alpha > 1$）**：若每层仅放大 $20\%$（即 $\alpha = 1.2$），经过 $50$ 层后信号尺度放大为
  $$1.2^{50} \approx 9100.4$$
  前向激活值或反向梯度以指数级增长，数步迭代后即可超出 `float32` / `float16` 数值上限，导致参数溢出为 `NaN`。

要使深层网络顺利训练，必须从两个阶段控制每层的激活与梯度方差接近 $1.0$：
1. **训练初始阶段（第 0 步）**：通过权重初始化（Xavier / Kaiming）设定合理的初始权重方差，使前向激活与反向梯度在出发时不发生逐层缩水或暴涨；
2. **训练全过程（动态调控）**：在网络层间插入归一化层（BatchNorm / LayerNorm / RMSNorm），即使权重在迭代中发生变化，也能实时将层间特征分布重整到可控的均值与方差区间。

---

## 二、几何与统计可视化：BatchNorm 对激活分布的调节

在深层网络训练过程中，由于前面各层权重不断更新，后续某层线性变换后的预激活值 $z$ 可能整体偏离激活函数的有效工作区。例如，在下图中，假设某批样本的预激活分布漂移到了均值 $\mu \approx 4.8$、标准差 $\sigma \approx 2.1$ 的区域：

![BatchNorm拉回分布动画](../../assets/gifs/03_bn_distribution_shift.gif)

对比图中左右两侧的分布与导数响应：
- **归一化前（橙色直方图与右侧红点）**：绝大多数样本落入 $z \in [2, 9]$ 的右侧区域。对于 Sigmoid 激活函数，该区间的导数 $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ 趋近于 $0$，导致该批次平均局部梯度不足 $0.03$，反向传播梯度严重受阻。
- **BatchNorm 归一化后（青色直方图与右侧绿点）**：整批样本被减均值、除以标准差重新映射回 $\mu = 0.00,\; \sigma = 1.00$ 的标准分布，主要样本集中在 $z \in [-2, 2]$ 的高梯度活性区内，Sigmoid 平均局部梯度回升至约 $0.21$，从而恢复有效的误差回传。

---

## 三、数学推导与具体数值手算

### 3.1 为什么权重不能全部初始化为 0（对称性破缺证明）

将偏置 $\mathbf{b}$ 初始化为 $0$ 通常是安全的，但如果将权重矩阵 $W$ 全部初始化为 $0$ 或同一常数 $c$，会引发**神经元对称性退化（Symmetry Problem）**。

**证明**：设第 1 隐藏层有 $H$ 个神经元，所有输入权重均为同一常数 $w_{ji}^{(1)} = c$，偏置 $b_j^{(1)} = 0$。
1. **前向传播**：对于任意输入向量 $\mathbf{x}$，隐藏层任意两个神经元 $j$ 与 $k$ 的预激活与激活输出完全相等：
   $$z_j^{(1)} = \sum_i c \cdot x_i = z_k^{(1)} \implies a_j^{(1)} = \phi(z_j^{(1)}) = a_k^{(1)}$$
2. **反向传播**：若下一层对应权重也相同（均为 $c'$），所有隐藏单元收到的误差信号完全一致：
   $$\delta_j^{(1)} = \delta^{(2)} c' \cdot \phi'(z_j^{(1)}) = \delta_k^{(1)}$$
3. **参数更新**：各神经元对应边上的权重梯度完全相同：
   $$\frac{\partial L}{\partial w_{ji}^{(1)}} = \delta_j^{(1)} x_i = \delta_k^{(1)} x_i = \frac{\partial L}{\partial w_{ki}^{(1)}}$$
   因此，无论执行多少次确定性梯度下降迭代，同一个隐藏层内的所有神经元权重始终保持完全一致，整层 $H$ 个神经元在表达能力上等价于 $1$ 个神经元。

**结论**：权重矩阵 $W$ 必须采用随机初始化以打破神经元之间的对称性，而偏置 $\mathbf{b}$ 通常初始化为 $0$ 即可。

---

### 3.2 方差传播推导：Xavier 与 Kaiming 初始化

既然需要从均值为 $0$ 的分布中随机采样初始化权重 $W$，下一个关键问题是确定方差 $\mathrm{Var}(W)$ 的精确取值。

#### 预备引理（独立随机变量乘积的方差）
设随机变量 $W$ 与 $X$ 相互独立，且 $\mathbb{E}[W] = 0$。利用方差定义 $\mathrm{Var}(Z) = \mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$ 展开 $\mathrm{Var}(WX)$：

$$\begin{aligned}
\mathrm{Var}(WX) &= \mathbb{E}[(WX)^2] - \big(\mathbb{E}[WX]\big)^2 \\
                 &= \mathbb{E}[W^2]\,\mathbb{E}[X^2] - \big(\mathbb{E}[W]\,\mathbb{E}[X]\big)^2 \\
                 &= \mathrm{Var}(W)\,\mathbb{E}[X^2]
\end{aligned}$$

特别地，当 $\mathbb{E}[X] = 0$ 也成立时，有 $\mathbb{E}[X^2] = \mathrm{Var}(X)$，从而得到：

$$\mathrm{Var}(WX) = \mathrm{Var}(W)\,\mathrm{Var}(X) \tag{1}$$

#### 推导一：Xavier（Glorot）初始化（2010，适用于 Tanh / Sigmoid 等关于原点对称的激活函数）

考虑某线性层单个输出神经元（忽略初始为 $0$ 的偏置）：

$$y = \sum_{i=1}^{n_{\text{in}}} w_i x_i$$

其中 $n_{\text{in}}$ 为输入维度（fan-in），假设权重 $w_i$ 独立同分布（均值 $0$，方差 $\mathrm{Var}(W)$），输入 $x_i$ 独立同分布（均值 $0$，方差 $\mathrm{Var}(X)$），且 $W$ 与 $X$ 相互独立。由独立随机变量之和的方差性质与式 $(1)$：

$$\mathrm{Var}(y) = \sum_{i=1}^{n_{\text{in}}} \mathrm{Var}(w_i x_i) = \sum_{i=1}^{n_{\text{in}}} \mathrm{Var}(W)\,\mathrm{Var}(X) = \big(n_{\text{in}}\,\mathrm{Var}(W)\big)\,\mathrm{Var}(X)$$

1. **前向方差不变条件**：令 $n_{\text{in}}\,\mathrm{Var}(W) = 1$，得 $\mathrm{Var}(W) = \frac{1}{n_{\text{in}}}$。
2. **反向方差不变条件**：梯度从 $n_{\text{out}}$ 个输出节点回传时，对应扇出维度为 $n_{\text{out}}$，同理要求 $n_{\text{out}}\,\mathrm{Var}(W) = 1$，即 $\mathrm{Var}(W) = \frac{1}{n_{\text{out}}}$。
3. **调和折中**：当 $n_{\text{in}} \neq n_{\text{out}}$ 时，取两者平均形式得到 **Xavier 初始化方差**：
   $$\mathrm{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$$
   - 正态分布采样：$W \sim \mathcal{N}\!\left(0,\ \frac{2}{n_{\text{in}} + n_{\text{out}}}\right)$；
   - 均匀分布采样：$W \sim \mathcal{U}\!\left(-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}},\ +\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\right)$（利用均匀分布 $\mathcal{U}(-a, a)$ 的方差为 $\frac{a^2}{3}$）。

*(注：上述推导基于激活函数在原点附近近似线性的假设，即 $\tanh(z) \approx z$。)*

#### 推导二：Kaiming（He）初始化（2015，适用于 ReLU 激活函数）

ReLU 激活函数 $x_l = \max(0, y_{l-1})$ 将所有负半轴输入置为 $0$，不再满足原点对称和零均值假设（$\mathbb{E}[x_l] > 0$）。因此不能直接套用式 $(1)$，必须使用更一般的二阶矩关系式 $\mathrm{Var}(y_l) = n_{\text{in}}\,\mathrm{Var}(W_l)\,\mathbb{E}[x_l^2]$。

假设上一层线性预激活输出 $y_{l-1}$ 的分布关于 $0$ 对称（均值 $\mathbb{E}[y_{l-1}] = 0$，密度函数满足 $p(-u) = p(u)$），则经过 ReLU 后的二阶矩为：

$$\mathbb{E}[x_l^2] = \int_{-\infty}^{+\infty} \big(\max(0, u)\big)^2 p(u)\,du = \int_{0}^{+\infty} u^2 p(u)\,du = \frac{1}{2}\int_{-\infty}^{+\infty} u^2 p(u)\,du = \frac{1}{2}\mathbb{E}[y_{l-1}^2] = \frac{1}{2}\mathrm{Var}(y_{l-1})$$

代入 $\mathrm{Var}(y_l)$ 的表达式：

$$\mathrm{Var}(y_l) = \frac{1}{2}\, n_{\text{in}}\, \mathrm{Var}(W_l)\, \mathrm{Var}(y_{l-1})$$

从公式可以看出：每次经过 ReLU，特征方差都会缩减为原来的一半。若在 $30$ 层 ReLU 网络上错误套用 Xavier 初始化（$\mathrm{Var}(W) \approx \frac{1}{n_{\text{in}}}$），信号方差在 $30$ 层后会衰减为 $(1/2)^{30} \approx 9.3 \times 10^{-10}$。

为保持前向方差恒定（$\frac{1}{2}\, n_{\text{in}}\, \mathrm{Var}(W_l) = 1$），解得 **Kaiming（He）初始化**：

$$\mathrm{Var}(W) = \frac{2}{n_{\text{in}}} \quad \Longleftrightarrow \quad W \sim \mathcal{N}\!\left(0,\ \frac{2}{n_{\text{in}}}\right)$$

（若按反向传播通道维度 $n_{\text{out}}$ 推导，则有 $\mathrm{Var}(W) = \frac{2}{n_{\text{out}}}$，对应 PyTorch 中的 `mode='fan_out'`。）

---

### 3.3 BatchNorm（批归一化）四步公式与手算示例

2015 年 Ioffe 与 Szegedy 提出的 **Batch Normalization（BN）** 对一个 Mini-Batch 中的 $m$ 个样本 $\{z_1, z_2, \dots, z_m\}$ 按特征维度（或通道）执行以下四步计算：

1. **计算当前批次均值**：
   $$\mu_B = \frac{1}{m} \sum_{i=1}^{m} z_i$$
2. **计算当前批次方差**：
   $$\sigma_B^2 = \frac{1}{m} \sum_{i=1}^{m} (z_i - \mu_B)^2$$
3. **标准化为零均值、单位方差**：
   $$\hat{z}_i = \frac{z_i - \mu_B}{\sqrt{\sigma_B^2 + \varepsilon}} \qquad (\varepsilon = 10^{-5}\text{ 防止除零})$$
4. **可学习仿射变换（Scale and Shift）**：
   $$y_i = \gamma \hat{z}_i + \beta$$

#### 两个关键机制说明

1. **为什么第 4 步需要引入可学习参数 $\gamma$ 和 $\beta$**：
   若仅执行前 3 步，所有层的预激活分布都会被强制锁定在 $\mathcal{N}(0, 1)$ 范围内。例如在 Sigmoid 激活前，这会限制输出始终处于近似线性的 $[-1, 1]$ 区间，削弱网络的非线性拟合能力。引入可学习的缩放参数 $\gamma$（初值为 $1$）和平移参数 $\beta$（初值为 $0$）后，网络可根据需要学习出 $\gamma = \sqrt{\sigma_B^2 + \varepsilon},\; \beta = \mu_B$，从而恢复出任意最优尺度和偏移。
2. **训练阶段（`train`）与推理阶段（`eval`）的区别**：
   在推理部署时，输入批大小往往为 $m = 1$（单样本方差恒为 $0$，无法归一化）。因此：
   - **训练阶段**：使用当前批的 $\mu_B, \sigma_B^2$ 进行归一化，同时通过指数滑动平均更新全局统计量缓存：
     $$\mu_{\text{run}} \leftarrow (1 - \alpha)\,\mu_{\text{run}} + \alpha\,\mu_B, \qquad \sigma_{\text{run}}^2 \leftarrow (1 - \alpha)\,\sigma_{\text{run}}^2 + \alpha\,\sigma_B^2 \quad (\text{PyTorch 默认 } \alpha = 0.1)$$
   - **推理阶段（`model.eval()`）**：停止更新并使用冻结的 $\mu_{\text{run}}$ 和 $\sigma_{\text{run}}^2$ 执行归一化。评估时遗漏 `model.eval()` 会导致验证集输出随批内其他样本而波动，造成测试指标下降。

#### 手算示例：$4\times 2$ 批次矩阵的 BatchNorm 前向计算

设批大小 $m = 4$、特征维度 $D = 2$ 的输入矩阵 $Z$，以及参数 $\boldsymbol{\gamma} = [1.5,\; 0.5]$、$\boldsymbol{\beta} = [0.2,\; -1.0]$：

$$Z = \begin{bmatrix} 2.0 & 10.0 \\ 4.0 & 12.0 \\ 6.0 & 14.0 \\ 8.0 & 16.0 \end{bmatrix}$$

按列（每个特征维度跨 4 个样本）依次计算：
1. **批均值 $\boldsymbol{\mu}_B$**：
   - 第 1 列：$\mu_1 = \frac{2+4+6+8}{4} = 5.0$
   - 第 2 列：$\mu_2 = \frac{10+12+14+16}{4} = 13.0$
2. **批方差 $\boldsymbol{\sigma}_B^2$ 与标准差**：
   - 第 1 列：$\sigma_1^2 = \frac{(-3)^2 + (-1)^2 + 1^2 + 3^2}{4} = \frac{20}{4} = 5.0$，$\sigma_1 = \sqrt{5} \approx 2.2361$
   - 第 2 列：偏差同样为 $(-3, -1, +1, +3)$，故 $\sigma_2^2 = 5.0$，$\sigma_2 \approx 2.2361$
3. **标准化 $\hat{Z} = (Z - \boldsymbol{\mu}_B) / \sqrt{\boldsymbol{\sigma}_B^2 + 10^{-5}}$**：
   $$\hat{Z} = \begin{bmatrix} -1.3416 & -1.3416 \\ -0.4472 & -0.4472 \\ +0.4472 & +0.4472 \\ +1.3416 & +1.3416 \end{bmatrix}$$
   原本处于不同偏移区间 $[2, 8]$ 与 $[10, 16]$ 的两列特征，被统一对齐到了零均值、单位方差的标准尺度。
4. **缩放和平移 $Y = \boldsymbol{\gamma} \odot \hat{Z} + \boldsymbol{\beta}$**：
   $$Y = \begin{bmatrix} 1.5(-1.3416)+0.2 & 0.5(-1.3416)-1.0 \\ 1.5(-0.4472)+0.2 & 0.5(-0.4472)-1.0 \\ 1.5(+0.4472)+0.2 & 0.5(+0.4472)-1.0 \\ 1.5(+1.3416)+0.2 & 0.5(+1.3416)-1.0 \end{bmatrix} = \begin{bmatrix} -1.8125 & -1.6708 \\ -0.4708 & -1.2236 \\ +0.8708 & -0.7764 \\ +2.2125 & -0.3292 \end{bmatrix}$$

---

### 3.4 BatchNorm、LayerNorm 与 RMSNorm 的维度切面对比

各类归一化方法的根本区别在于**沿哪几个张量维度聚合计算均值和方差**。以序列任务张量 $(N, L, D)$（批大小 $N$、序列长度 $L$、特征维 $D$）为例，将同一特征矩阵按统计轴向切分如下：

```text
  特征维度 D ──────────────────►
 ┌──────────────────────────────┐  ▲
 │ 样本1: [ x11  x12  x13  x14 ] │  │   BatchNorm (BN): 沿 N 维跨样本求统计量
 │ 样本2: [ x21  x22  x23  x24 ] │  N   同一特征通道的所有样本合在一起算 μ, σ
 │ 样本3: [ x31  x32  x33  x34 ] │  │   -> 统计稳定性依赖 Batch Size
 │ 样本4: [ x41  x42  x43  x44 ] │  ▼
 └──────────────────────────────┘
            ▲
            └── BN 聚合这一整列

 ┌──────────────────────────────┐
 │ 样本1: [====================] │  <- LayerNorm (LN) / RMSNorm: 沿 D 维单样本内求统计量
 │ 样本2: [ x21  x22  x23  x24 ] │     每个词元向量内部独立计算，样本之间互不依赖
 └──────────────────────────────┘     -> 与 Batch Size 及变长序列无关
```

三者的技术特性对照如下：

| 对比维度 | BatchNorm (BN) | LayerNorm (LN) | RMSNorm (Root Mean Square Norm) |
| :--- | :--- | :--- | :--- |
| **归一化轴向** | 跨样本（对同一通道沿 $N, H, W$ 归一） | 单样本内（对单个样本/词元沿特征维 $D$ 归一） | 单样本内（沿特征维 $D$，不减均值） |
| **核心公式** | $\gamma \frac{x - \mu_B}{\sqrt{\sigma_B^2+\varepsilon}} + \beta$ | $\gamma \frac{x - \mu_L}{\sqrt{\sigma_L^2+\varepsilon}} + \beta$ | $\gamma \frac{x}{\sqrt{\frac{1}{D}\sum_{j=1}^D x_j^2 + \varepsilon}}$ |
| **是否依赖 Batch Size** | 强依赖（小批如 $N \le 4$ 时统计噪声大） | 完全独立（$N=1$ 即可正常运行） | 完全独立 |
| **训练/推理计算一致性** | 不一致（需额外维护滑动平均缓存） | 完全一致（无状态统计缓存） | 完全一致（省去均值计算与 $\beta$ 平移） |
| **主要适用架构** | 卷积神经网络（ResNet / EfficientNet 等） | 经典 Transformer（BERT / GPT-2 / ViT） | 现代大语言模型（LLaMA / Qwen / DeepSeek） |

**RMSNorm 的计算简化依据**：Zhang & Sennrich（2019）指出，LayerNorm 带来训练稳定性的主要贡献来自于**对特征向量的尺度缩放不变性（Re-scaling）**，而减去均值做中心平移（Re-centering）收益有限却增加了统计扫描与显存读写开销。因此 RMSNorm 去掉了减均值操作与偏置 $\beta$，直接按均方根 $\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{D}\sum_{j=1}^D x_j^2 + \varepsilon}$ 缩放，在保持与 LN 相当训练效果的同时节省了约 $10\% \sim 40\%$ 的归一化算子耗时。

---

## 四、NumPy 实现与工程注意点

下面的纯 NumPy 代码包含两项实验：（1）验证 50 层 ReLU 网络在不同初始化方差下的前向激活标准差变化；（2）实现支持 `train` / `eval` 模式切换的 `BatchNorm1d` 并复现 3.3 节手算矩阵结果。完整实验见 [lab03_optimizers_bn_dropout.py](../../code_labs/lab03_optimizers_bn_dropout.py)。

```python
import numpy as np

# 实验 1：50 层 ReLU 网络方差传播测试（对比 Xavier 与 Kaiming）
rng = np.random.default_rng(42)
n_dim = 256
x_init = rng.normal(0.0, 1.0, size=(128, n_dim))  # 初始标准差 = 1.0

for name, std in [
    ("太小初始化 (std=0.04)", 0.04),
    ("Xavier 初始化 (1/sqrt(n))", np.sqrt(1.0 / n_dim)),
    ("Kaiming 初始化 (sqrt(2/n))", np.sqrt(2.0 / n_dim)),
    ("太大初始化 (std=0.15)", 0.15),
]:
    h = x_init.copy()
    for _ in range(50):
        W = rng.normal(0.0, std, size=(n_dim, n_dim))
        h = np.maximum(0.0, h @ W)  # ReLU 激活
    print(f"{name:28s} -> 穿过 50 层后激活标准差 = {h.std():.6e}")

# 实验 2：纯 NumPy BatchNorm1d（含 train / eval 双模式）
class BatchNorm1d:
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.gamma = np.ones((1, num_features))
        self.beta = np.zeros((1, num_features))
        self.running_mean = np.zeros((1, num_features))
        self.running_var = np.ones((1, num_features))

    def forward(self, Z, training=True):
        if training:
            mu = Z.mean(axis=0, keepdims=True)
            var = Z.var(axis=0, keepdims=True)
            # 更新推理阶段使用的全局移动平均
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
            Z_hat = (Z - mu) / np.sqrt(var + self.eps)
        else:
            # 推理阶段：使用冻结的全局统计量，支持 Batch Size = 1
            Z_hat = (Z - self.running_mean) / np.sqrt(self.running_var + self.eps)
        return self.gamma * Z_hat + self.beta

# 复现 3.3 节手算例题
Z_demo = np.array([[2.0, 10.0], [4.0, 12.0], [6.0, 14.0], [8.0, 16.0]])
bn = BatchNorm1d(num_features=2)
bn.gamma = np.array([[1.5, 0.5]])
bn.beta = np.array([[0.2, -1.0]])
Y_demo = bn.forward(Z_demo, training=True)
print("\nBatchNorm 手算例题复现结果 Y:\n", np.round(Y_demo, 4))
```

在实验 1 中，Xavier 初始化穿过 50 层 ReLU 后标准差衰减至 $10^{-8}$ 量级，过大初始化则呈指数级发散，只有 Kaiming 初始化使 50 层后的激活标准差仍稳定维持在 $1.0$ 附近。

**常见误区与工程注意点**：
1. **BatchNorm 前面的线性层或卷积层通常关闭偏置（`bias=False`）**：前一层输出的常数偏置 $b$ 在进入 BN 后会被“减均值”步骤完全抵消，其梯度恒为 $0$，且 BN 自身已包含平移参数 $\beta$。
2. **BatchNorm 稳定训练的核心机制不仅是减少内部协变量偏移**：Santurkar 等（NeurIPS 2018）的实验研究表明，BN 最核心的作用在于显著平滑了损失函数的优化地形（减小了目标函数与梯度的 Lipschitz 常数），从而允许使用更稳定的大学习率。
3. **单卡小批量场景的选型**：当受显存限制导致单卡 Batch Size $\le 4$（如高分辨率目标检测或 3D 医学影像分割）时，单批均值和方差估计噪声极大，此时应改用与批大小无关的 **GroupNorm**、**LayerNorm**，或跨多卡同步统计量的 **SyncBatchNorm**。

---

## 五、课后练习与延伸阅读

### 练习 1：BatchNorm 消除前层偏置的代数验证（推导题）
设 $z_i = u_i + b$（其中 $b$ 是所有样本共享的常数偏置）。请通过代数推导说明，经过 BatchNorm 前 3 步标准化后，$\hat{z}_i$ 的值与 $b$ 无关。

<details>
<summary>查看解答</summary>

1. 计算批均值：$\mu_z = \frac{1}{m}\sum_{i=1}^m (u_i + b) = \mu_u + b$；
2. 计算中心化差值：$z_i - \mu_z = (u_i + b) - (\mu_u + b) = u_i - \mu_u$（偏置 $b$ 被完全消去）；
3. 方差同样与 $b$ 无关：$\sigma_z^2 = \frac{1}{m}\sum_{i=1}^m (u_i - \mu_u)^2 = \sigma_u^2$。

因此标准化结果 $\hat{z}_i = \frac{u_i - \mu_u}{\sqrt{\sigma_u^2 + \varepsilon}}$ 与 $b$ 完全无关。

</details>

### 练习 2：Leaky ReLU 的 Kaiming 初始化推广（推导题）
若将 ReLU 替换为负半轴斜率为 $\alpha$ 的 Leaky ReLU（$u > 0$ 时输出 $u$，$u \le 0$ 时输出 $\alpha u$），仿照 3.2 节的积分推导，求保持信号方差不变的权重初始化方差 $\mathrm{Var}(W)$。（提示：$\alpha=0$ 时应退化为 $\frac{2}{n_{\text{in}}}$，$\alpha=1$ 时应退化为 $\frac{1}{n_{\text{in}}}$。）

<details>
<summary>查看解答</summary>

对称零均值输入 $y_{l-1}$ 穿过 Leaky ReLU 后的二阶矩为：

$$\mathbb{E}[x_l^2] = \int_0^{+\infty} u^2 p(u)\,du + \int_{-\infty}^0 (\alpha u)^2 p(u)\,du = \frac{1}{2}\mathrm{Var}(y_{l-1}) + \frac{\alpha^2}{2}\mathrm{Var}(y_{l-1}) = \frac{1 + \alpha^2}{2}\mathrm{Var}(y_{l-1})$$

代入 $\mathrm{Var}(y_l) = n_{\text{in}}\mathrm{Var}(W)\mathbb{E}[x_l^2]$，令前向方差传递系数等于 $1$，解得：

$$\mathrm{Var}(W) = \frac{2}{(1 + \alpha^2)\, n_{\text{in}}}$$

边界检验：$\alpha = 0$（标准 ReLU）时为 $\frac{2}{n_{\text{in}}}$；$\alpha = 1$（恒等线性函数）时退化为 $\frac{1}{n_{\text{in}}}$。这也正是 PyTorch 中 `nn.init.kaiming_normal_(w, a=alpha)` 源码使用的公式。

</details>

### 练习 3：RMSNorm 手算（计算题）
给定单个词元的 4 维特征向量 $\mathbf{x} = [3.0, -4.0, 0.0, 0.0]$，缩放参数 $\boldsymbol{\gamma} = [1, 1, 1, 1]$，忽略 $\varepsilon$。计算它的 RMSNorm 输出向量。

<details>
<summary>查看解答</summary>

1. 先算均方值（Mean Square）：
   $$\text{MS} = \frac{3^2 + (-4)^2 + 0^2 + 0^2}{4} = \frac{9 + 16}{4} = 6.25$$
2. 开方得到均方根：
   $$\text{RMS}(\mathbf{x}) = \sqrt{6.25} = 2.5$$
3. 逐元素除以 $2.5$ 再乘以 $\boldsymbol{\gamma}$：
   $$\mathbf{y} = \left[\frac{3.0}{2.5},\ \frac{-4.0}{2.5},\ 0,\ 0\right] = [1.2,\ -1.6,\ 0.0,\ 0.0]$$

验算输出向量的均方根：$\sqrt{(1.2^2 + (-1.6)^2)/4} = \sqrt{(1.44 + 2.56)/4} = 1.0$。

</details>

### 延伸阅读
- 《动手学深度学习》数值稳定性、模型初始化与批量规范化：[https://zh.d2l.ai/](https://zh.d2l.ai/)
- Stanford CS231n 神经网络训练 Part 2（权重初始化与 Batch Normalization 剖析）：[https://cs231n.github.io/](https://cs231n.github.io/)
- 3Blue1Brown 深度学习系列：[https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)

---

> **导航**：[← 上一节：03.1 优化器进化史](./03_1_优化器进化史_SGD_Momentum_RMSProp到Adam偏差修正.md) | [返回专栏总目录](../../README.md) | [下一节：03.3 Dropout 与权重衰减 →](./03_3_Dropout与权重衰减_深度网络如何防止死记硬背.md) | [在线练习中心](../../docs_html/exercises.html)
