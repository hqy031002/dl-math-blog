> **导航**：[← 上一节：04.1 卷积的直觉与数学](./04_1_卷积的直觉与数学_局部连接_权值共享与感受野.md) | [返回专栏总目录](../../README.md) | **当前：第 04 章 · 第 02 节** | [配套源码：`lab04_cnn_conv_resnet.py`](../../code_labs/lab04_cnn_conv_resnet.py) | [在线练习中心](../../docs_html/exercises.html) | [下一节：04.3 卷积反向传播与现代视觉 →](./04_3_卷积反向传播与现代视觉_转置卷积_深度可分离卷积与ViT初探.md)

# 04.2 经典架构与 ResNet 残差连接：为什么恒等跳跃能训练上百层

在 2015 年之前，卷积神经网络的深度通常限制在二十余层以内。即便是引入了 BatchNorm 与 Kaiming 初始化解决了基本的数值溢出与方差衰减问题后，研究人员在实验中仍观察到一个反常现象：将普通堆叠卷积网络从 20 层加深到 56 层时，**不仅测试集误差上升，连训练集误差也显著高于 20 层网络**。这一称为“网络退化（Degradation）”的优化瓶颈，最终由何恺明等人提出的 **ResNet 残差网络（Residual Network）** 解决。

本文按照架构演进与梯度推导两条主线展开：
1. 梳理从 LeNet-5、AlexNet、VGG、GoogLeNet 到 ResNet 的架构演进与核心设计权衡；
2. 结合梯度流对比动图与 Mermaid 结构图，对比普通块、BasicBlock 与 Bottleneck 块的数据流；
3. 推导 $1\times 1$ 卷积的逐像素矩阵乘法本质，并区分网络退化与过拟合；
4. 零跳步推导 ResNet 跨层求导公式，证明 `+x` 恒等支路在反向传播中产生的 `+1` 无损梯度通道，并通过 20 层网络数值算例与 Bottleneck 参数对比验证其效果；
5. 提供纯 NumPy 20 层反向梯度仿真代码与常见工程避坑要点。

---

## 一、CNN 架构演进与退化问题

### 1.1 经典 CNN 架构演进（1998—2015）

| 里程碑架构 | 年份 | 典型深度 | 核心架构贡献 |
| :--- | :---: | :---: | :--- |
| **LeNet-5** | 1998 | 5 层 | 确立 `Conv → Pool → Conv → Pool → FC` 的现代卷积网络基础范式，成功用于手写数字识别。 |
| **AlexNet** | 2012 | 8 层 | 采用 **ReLU** 缓解 Sigmoid 饱和梯度消失、引入 **Dropout** 抑制全连接层过拟合、结合数据增强与多 GPU 并行训练，在 ImageNet 竞赛中显著领先传统方法。 |
| **VGG-16/19** | 2014 | 16~19 层 | 证明连续堆叠 $3\times 3$ 小卷积核可以在保持等价大感受野的同时减少参数量并增加非线性层数，确立了模块化重复堆叠设计思想。 |
| **GoogLeNet (Inception)** | 2014 | 22 层 | 并行融合 $1\times 1$、$3\times 3$、$5\times 5$ 多尺度感受野分支；大规模使用 **$1\times 1$ 卷积实现跨通道降维**，并用全局平均池化（GAP）替代末端大参数全连接层，参数量仅为 AlexNet 的 1/12。 |
| **ResNet** | 2015 | 50~152+ 层 | 识别并解决深层网络“退化问题”，提出恒等跳跃连接 $H(x) = F(x) + x$ 与 Bottleneck 瓶颈结构，实现上百层网络的稳定端到端训练。 |

### 1.2 退化问题（Degradation）与过拟合的本质区别

当训练深层普通堆叠网络（PlainNet）时，在 CIFAR-10 和 ImageNet 上均可复现同一实验现象：56 层普通网络的**训练误差和测试误差同时高于** 20 层普通网络。

- **过拟合（Overfitting）**：模型容量过大，**训练集误差极低（趋近于 0）**，仅在验证集/测试集上误差升高；
- **退化（Degradation）**：**连训练集误差都无法降下去**，本质属于优化困难而非泛化问题。

从函数空间构造性角度看，56 层网络的表达能力严格包含 20 层网络：只要令前 20 层复制 20 层网络的参数，后 36 层均实现**恒等映射（Identity Mapping）** $H(x) = x$，56 层网络的训练误差至少不应劣于 20 层网络。然而在标准非线性堆叠 $\text{ReLU}(W_2 \cdot \text{ReLU}(W_1 x))$ 中，优化器很难将多层非线性权重精准调谐为恒等映射。

### 1.3 残差学习的重构思路

ResNet 的核心思路是**改变网络层需要拟合的目标函数**：若某一段堆叠层的理想映射 $H(x)$ 接近恒等映射 $x$，则显式将 $x$ 经由跳跃连接（Shortcut Connection）直接旁路相加，让非线性主支路只拟合两者的差值——**残差映射（Residual Mapping）**：

$$F(x) := H(x) - x \quad \Longleftrightarrow \quad H(x) = F(x) + x$$

当某个阶段的最优变换就是恒等映射 $H(x) = x$ 时，在残差重构下只需将主支路 $F(x)$ 的权重推向 $0$（这与权重衰减 L2 正则化的趋零偏好一致），即可低成本地实现 $H(x) = 0 + x = x$。

---

## 二、梯度流可视化与残差块结构

### 2.1 20 层普通网络 vs ResNet 反向梯度流对比

下图对比了同一初始顶层梯度从第 20 层逐层反向传播至第 1 层时，普通网络与 ResNet 在各层接收到的梯度幅值变化：

![ResNet残差梯度高速公路](../../assets/gifs/04_resnet_gradient_highway.gif)

- **上方（普通 20 层网络）**：由于缺少跨层相加通道，梯度在每层反向传播中必须乘以局部导数（图中演示每层缩放因子为 $0.72$）。经过 10 层后幅值明显衰减，传回第 1 层时仅剩约 $0.0020$，浅层卷积核难以获得有效更新信号。
- **下方（ResNet 残差网络）**：前向中的 $+ x$ 操作在反向传播中对应导数 $+ 1$，使顶层梯度能够沿恒等通道无衰减地直达任意浅层，第 1 层至第 20 层的梯度范数始终保持在 $1.0$ 附近。

### 2.2 结构对比：Plain Block、BasicBlock 与 Bottleneck

```mermaid
flowchart LR
    subgraph Plain["普通网络块 (Plain Block)"]
        direction TB
        P1["输入 x"] --> P2["3×3 Conv + BN + ReLU"]
        P2 --> P3["3×3 Conv + BN"]
        P3 --> P4["ReLU 输出 H(x)"]
    end

    subgraph Basic["ResNet 基础残差块 (BasicBlock)"]
        direction TB
        B1["输入 x"] --> B2["3×3 Conv + BN + ReLU"]
        B2 --> B3["3×3 Conv + BN → 残差 F(x)"]
        B3 --> B4(("逐元素相加 +"))
        B1 -- "恒等跳跃连接 (+x)" --> B4
        B4 --> B5["ReLU 输出 F(x) + x"]
    end

    subgraph Bottle["ResNet 瓶颈块 (Bottleneck, 256通道)"]
        direction TB
        T1["输入 x (256维)"] --> T2["1×1 Conv 降维 (256→64)"]
        T2 --> T3["3×3 Conv 空间特征 (64→64)"]
        T3 --> T4["1×1 Conv 升维 (64→256)"]
        T4 --> T5(("逐元素相加 +"))
        T1 -- "Shortcut (+x)" --> T5
        T5 --> T6["ReLU 输出 (256维)"]
    end
```

---

## 三、数学推导与具体数值手算

### 3.1 $1\times 1$ 卷积的跨通道线性变换本质

设输入特征张量 $X \in \mathbb{R}^{C_{\text{in}} \times H \times W}$，经过 $C_{\text{out}}$ 个 $1\times 1$ 卷积核（权重矩阵 $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times 1 \times 1}$）运算后，输出张量任意元素为：

$$Y[k, i, j] = \sum_{c=0}^{C_{\text{in}}-1} W[k, c] \cdot X[c, i, j] + b[k]$$

固定任意空间坐标 $(i, j)$，该位置跨越所有输入通道的数值构成列向量 $\mathbf{x}_{i,j} \in \mathbb{R}^{C_{\text{in}}}$。上述求和式与标准矩阵-向量乘法完全一致：

$$\mathbf{y}_{i,j} = W \mathbf{x}_{i,j} + \mathbf{b}$$

因此，$1\times 1$ 卷积不感知空间邻域像素，其数学本质是**在每个空间像素位置上独立执行、全图共享权重的跨通道全连接层（Channel-wise Linear Projection）**，核心作用包括：
1. 灵活压缩或扩张通道维度（$C_{\text{in}} \to C_{\text{out}}$），控制后续 $3\times 3$ 卷积的参数与计算量；
2. 对不同通道的特征图做跨通道线性组合与信息融合；
3. 结合非线性激活函数，在不改变空间分辨率 $(H, W)$ 的前提下增加网络非线性深度。

---

### 3.2 零跳步证明：ResNet 反向传播的 `+1` 恒等梯度通道

为严格分析梯度传播性质，采用 He 等人在《Identity Mappings in Deep Residual Networks》（2016，Pre-activation ResNet）中分析的纯净恒等跳跃形式（ReLU 与 BN 置于残差分支内部，主干通道不含阻挡激活）。

#### 第一步：写出单块递推关系
设第 $l$ 个残差块的输入张量为 $x_l$，残差分支映射为 $F(x_l, \mathcal{W}_l)$，则输出（下一块输入）为：

$$x_{l+1} = x_l + F(x_l, \mathcal{W}_l)$$

#### 第二步：从任意浅层 $l$ 展开到任意深层 $L$（$L > l$）
逐层递推展开：
- $x_{l+1} = x_l + F(x_l, \mathcal{W}_l)$
- $x_{l+2} = x_{l+1} + F(x_{l+1}, \mathcal{W}_{l+1}) = x_l + F(x_l, \mathcal{W}_l) + F(x_{l+1}, \mathcal{W}_{l+1})$
- 递推至第 $L$ 层，得到任意两层之间的直接加法表示：
  $$x_L = x_l + \sum_{i=l}^{L-1} F(x_i, \mathcal{W}_i)$$

对比普通深度网络 $x_L = f_{L-1}(f_{L-2}(\cdots f_l(x_l)\cdots))$ 的层层复合结构，ResNet 将任意深层与浅层的联系由“连乘嵌套”转变为“恒等项加残差和”。

#### 第三步：链式求导得出反向传播表达式
设总损失为 $\mathcal{L}$，由链式法则求损失对第 $l$ 层特征 $x_l$ 的梯度：

$$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \cdot \frac{\partial x_L}{\partial x_l}$$

将第二步展开式代入并利用求导的线性性质：

$$\frac{\partial x_L}{\partial x_l} = \frac{\partial x_l}{\partial x_l} + \frac{\partial}{\partial x_l}\left( \sum_{i=l}^{L-1} F(x_i, \mathcal{W}_i) \right) = \mathbf{1} + \frac{\partial}{\partial x_l} \sum_{i=l}^{L-1} F(x_i, \mathcal{W}_i)$$

*(注：对于向量或张量形式的 $x_l$，上式中的 $\mathbf{1}$ 对应单位雅可比矩阵 $I$。)*

回代链式法则，即得 ResNet 反向传播核心方程：

$$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \left( \mathbf{1} + \frac{\partial}{\partial x_l} \sum_{i=l}^{L-1} F(x_i, \mathcal{W}_i) \right) = \underbrace{\frac{\partial \mathcal{L}}{\partial x_L}}_{\text{恒等直传项}} + \underbrace{\frac{\partial \mathcal{L}}{\partial x_L} \cdot \frac{\partial}{\partial x_l} \sum_{i=l}^{L-1} F(x_i, \mathcal{W}_i)}_{\text{残差分支回传项}}$$

该公式解释了 ResNet 可训练至上百层的两项核心机制：
1. **梯度直通性**：即便深层残差支路的权重较小导致乘积项趋近于 $0$，深层梯度 $\frac{\partial \mathcal{L}}{\partial x_L}$ 依然可以通过第一项无衰减地直接注入任意浅层 $x_l$，不再因深层连乘而完全消失；
2. **抵消极小概率**：在 Mini-Batch 多样本平均下，残差分支导数之和 $\frac{\partial}{\partial x_l}\sum F$ 几乎不可能对所有样本精确等于 $-\mathbf{1}$ 而抵消恒等直传项；
3. **隐式多路径集成视角**：将 $N$ 个残差块的前向表达式展开，输入信号同时经过了 $2^N$ 条不同长度的路径（从跳过全部残差块到穿过全部 $N$ 个残差块），使网络具备指数级不同深度子网络的集成效应（Veit 等，NeurIPS 2016）。

---

### 3.3 数值算例：20 层连乘衰减 vs `+1` 恒等通道

设第 20 层输出处接收到的上游梯度标量值为 $\frac{\partial \mathcal{L}}{\partial x_{20}} = 1.0000$，反向回传至第 1 层（跨越 $19$ 个层间跳转）：

#### 场景 A：普通 20 层网络（每层局部导数为 $0.72$）
梯度按 $\frac{\partial \mathcal{L}}{\partial x_l} = 1.0 \times 0.72^{20 - l}$ 逐层衰减：
- 第 19 层（跨 1 层）：$0.72^{1} = 0.7200$
- 第 15 层（跨 5 层）：$0.72^{5} \approx 0.1935$
- 第 10 层（跨 10 层）：$0.72^{10} \approx 0.0374$
- 第 05 层（跨 15 层）：$0.72^{15} \approx 0.0072$
- 第 01 层（跨 19 层）：$0.72^{19} \approx 0.00195$（缩水约 $512$ 倍；若延伸至 56 层，$0.72^{55} \approx 1.4 \times 10^{-8}$）

*(注：若试图通过调大权重使每层局部导数升至 $1.25$，则 $1.25^{19} \approx 69.39$，到 56 层达到 $1.25^{55} \approx 213{,}821$，会引发梯度爆炸。普通深层网络在“消失”与“爆炸”之间缺乏稳定的中间态。)*

#### 场景 B：20 层 ResNet 残差网络
每个残差块的局部导数为 $\frac{\partial x_{k+1}}{\partial x_k} = 1 + F'_k(x_k)$：
- 在经过 BatchNorm 初始化的真实网络中，各层 $F'_k$ 通常为围绕 $0$ 正负分布的较小量（如 $|F'_k| \le 0.04$），连乘后第 1 层梯度幅值稳健保持在 $0.92 \sim 1.08$ 区间；
- 即使处于极端情况——假设所有残差支路权重都很小（$F'_k = 0.001$）：普通网络连乘 $0.001^{19} = 10^{-57}$ 已彻底截断，而 ResNet 下每步因子为 $(1 + 0.001)$，回传至第 1 层为：
  $$(1 + 0.001)^{19} \approx 1.0192$$
  梯度幅值依然保持在 $1.0$ 附近。

---

### 3.4 Bottleneck 瓶颈结构与 BasicBlock 参数量手算对比

当网络深入至 50 层以上且深层通道数达到 $C = 256$ 时，若继续使用连续两层 $3\times 3$ 卷积的 BasicBlock（用于 ResNet-18/34），参数量与乘加计算量会迅速膨胀。ResNet-50/101/152 采用**先 $1\times 1$ 降维、再 $3\times 3$ 空间卷积、最后 $1\times 1$ 升维**的三层 **Bottleneck（瓶颈块）**。

对比两者在通道数 $C = 256$ 下的卷积权重参数量（均忽略偏置与 BN 仿射参数）：

1. **BasicBlock（$256 \xrightarrow{3\times 3} 256 \xrightarrow{3\times 3} 256$）**：
   - 第 1 层 $3\times 3$ 卷积：$256 \times 256 \times 3 \times 3 = 589{,}824$
   - 第 2 层 $3\times 3$ 卷积：$256 \times 256 \times 3 \times 3 = 589{,}824$
   - **合计**：$589{,}824 + 589{,}824 = 1{,}179{,}648$（约 $118$ 万参数）

2. **Bottleneck（$256 \xrightarrow{1\times 1} 64 \xrightarrow{3\times 3} 64 \xrightarrow{1\times 1} 256$）**：
   - 第 1 层 $1\times 1$ 降维：$256 \times 64 \times 1 \times 1 = 16{,}384$
   - 第 2 层 $3\times 3$ 空间特征提取：$64 \times 64 \times 3 \times 3 = 36{,}864$
   - 第 3 层 $1\times 1$ 升维还原：$64 \times 256 \times 1 \times 1 = 16{,}384$
   - **合计**：$16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$（约 $7$ 万参数）

3. **参数压缩比例**：
   $$\frac{\text{BasicBlock 参数量}}{\text{Bottleneck 参数量}} = \frac{1{,}179{,}648}{69{,}632} \approx 16.94$$
   单块参数量与计算量下降约 $94.1\%$。借助残差跳跃连接解决深层优化退化、借助 Bottleneck 压缩百层计算开销，使得 152 层的 ResNet-152 计算量低于 19 层的 VGG-19，同时具备更高的分类精度。

---

## 四、NumPy 实现与工程注意点

下面用纯 NumPy 实现 20 层普通网络与 ResNet 反向传播的梯度范数追踪对比，以及单个残差块 `SimpleResidualBlock` 的前向与反向传播解析实现。完整实验见 [lab04_cnn_conv_resnet.py](../../code_labs/lab04_cnn_conv_resnet.py)。

```python
import numpy as np


def simulate_20_layer_backprop(num_layers: int = 20, dim: int = 16, seed: int = 42):
    """
    纯 NumPy 对比 20 层普通网络与 20 层 ResNet 残差网络的反向梯度范数变化
    """
    rng = np.random.default_rng(seed)

    # PlainNet 权重缩放约为 0.72；ResNet 残差支路 F(x) = W_i @ x 初始化为较小微调权重
    plain_weights = [rng.normal(0, 0.72 / np.sqrt(dim), size=(dim, dim)) for _ in range(num_layers)]
    res_weights = [rng.normal(0, 0.15 / np.sqrt(dim), size=(dim, dim)) for _ in range(num_layers)]

    # 第 20 层输出处传回的单位梯度向量 ||grad_top|| = 1.0
    grad_top = rng.normal(0, 1.0, size=(dim,))
    grad_top = grad_top / np.linalg.norm(grad_top)

    # 1. 普通网络反向传播：dL/dx_l = W_l^T @ (dL/dx_{l+1})
    g_plain = grad_top.copy()
    plain_norms = [np.linalg.norm(g_plain)]
    for l in range(num_layers - 1, -1, -1):
        g_plain = plain_weights[l].T @ g_plain
        plain_norms.append(np.linalg.norm(g_plain))

    # 2. ResNet 反向传播：x_{l+1} = x_l + W_l @ x_l => dL/dx_l = (I + W_l^T) @ (dL/dx_{l+1})
    g_res = grad_top.copy()
    res_norms = [np.linalg.norm(g_res)]
    for l in range(num_layers - 1, -1, -1):
        # 恒等路径直传梯度 g_res 与残差支路回传梯度叠加
        g_res = g_res + res_weights[l].T @ g_res
        res_norms.append(np.linalg.norm(g_res))

    print(f"{'回传位置':<14} | {'普通网络梯度范数':<18} | {'ResNet 梯度范数':<18}")
    print("-" * 56)
    for step in [0, 5, 10, 15, 20]:
        layer_idx = num_layers - step
        print(f"到达第 {layer_idx:02d} 层   | {plain_norms[step]:<18.6f} | {res_norms[step]:<18.6f}")


class SimpleResidualBlock:
    """极简残差块 y = x + W2 @ ReLU(W1 @ x) 的前向与反向传播实现"""
    def __init__(self, dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.1, size=(dim, dim))
        self.W2 = rng.normal(0, 0.1, size=(dim, dim))

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        self.h_pre = self.W1 @ x
        self.h = np.maximum(0.0, self.h_pre)        # ReLU 激活
        fx = self.W2 @ self.h                       # 残差分支输出 F(x)
        return x + fx                               # 残差连接 H(x) = x + F(x)

    def backward(self, dy: np.ndarray):
        # 1. 残差支路内部反向求导
        dW2 = np.outer(dy, self.h)                  # dL/dW2
        dh = self.W2.T @ dy                         # 反向穿过 W2
        dh_pre = dh * (self.h_pre > 0)              # 反向穿过 ReLU 导数
        dW1 = np.outer(dh_pre, self.x)              # dL/dW1
        dx_branch = self.W1.T @ dh_pre              # 残差支路回传梯度 dF/dx

        # 2. 相加节点分流：dx = dy（来自 +x 恒等支路）+ dx_branch（来自残差支路）
        dx = dy + dx_branch
        return dx, dW1, dW2


if __name__ == "__main__":
    simulate_20_layer_backprop()
```

**常见误区与工程注意点**：
1. **跳跃连接两端张量形状不一致时的对齐方式**：当网络进入下一个降采样阶段（例如高宽步幅 $S=2$ 减半、通道数 $64 \to 128$ 翻倍）时，主分支输出 $F(x)$ 与原输入 $x$ 形状不同，不能直接相加。标准做法是在跳跃支路上插入一个**步幅 $S=2$、输出通道数为目标通道数的 $1\times 1$ 投影卷积**（配合 BN），即 $H(x) = F(x) + W_s x$，对齐维度后再执行逐元素相加。
2. **标准恒等跳跃连接本身不增加权重参数**：恒等路径 $x \mapsto x$ 仅为张量引用传递与逐元素加法，额外参数量为 $0$；仅在少数跨阶段维度对齐处需要引入轻量的 $1\times 1$ 投影矩阵。
3. **残差连接与归一化层的功能互补**：BatchNorm / LayerNorm 负责控制每层前向激活数值的统计均值与方差、平滑优化地形；ResNet 跳跃连接负责打通跨层反向梯度直通路径、消除优化退化。两者的结合也是 Transformer 架构中 `Add & Norm` 模块的标准形式。

---

## 五、课后练习与延伸阅读

### 练习 1：退化现象与过拟合诊断（分析题）
在训练一个 50 层普通卷积网络（无跳跃连接）时，发现训练集准确率仅达到 $65\%$，而同一数据集上一个 18 层浅网络的训练集准确率可达 $92\%$。有人判断“50 层网络参数太多导致严重过拟合，应加大 Dropout 与 L2 正则化”。请指出该诊断的错误之处，并给出正确调整方案。

<details>
<summary>查看解答</summary>

该诊断混淆了**过拟合（Overfitting）**与**优化退化（Degradation）**。
- 过拟合的标志是训练集准确率高（如接近 $99\%$）而验证集准确率明显偏低；本例中 50 层网络连训练集准确率都远低于浅层模型（$65\% < 92\%$），属于典型的深层优化受阻/欠拟合现象。
- 在优化未收敛的情况下增大 Dropout 或 L2 惩罚会进一步抑制拟合能力，导致训练精度更低。
- **正确方案**：引入 ResNet 残差跳跃连接（$H(x) = F(x) + x$），并检查是否已配合使用 BatchNorm 与 Kaiming 初始化，先保证训练集能够充分收敛，再视验证集表现考虑正则化。

</details>

### 练习 2：BasicBlock 与 Bottleneck 参数量手算（计算题）
某阶段特征图通道数达到 $C = 512$（忽略偏置与 BN 参数）。分别计算：（1）一个 BasicBlock（$512 \xrightarrow{3\times 3} 512 \xrightarrow{3\times 3} 512$）；（2）一个 Bottleneck 块（$512 \xrightarrow{1\times 1} 128 \xrightarrow{3\times 3} 128 \xrightarrow{1\times 1} 512$）各自的参数量，以及 Bottleneck 节省的参数比例。

<details>
<summary>查看解答</summary>

1. **BasicBlock（$512 \to 512 \to 512$）**：
   $$2 \times (512 \times 512 \times 3 \times 3) = 2 \times 2{,}359{,}296 = 4{,}718{,}592$$
2. **Bottleneck（$512 \to 128 \to 128 \to 512$）**：
   - 第 1 层 $1\times 1$ 降维：$512 \times 128 \times 1 \times 1 = 65{,}536$
   - 第 2 层 $3\times 3$ 卷积：$128 \times 128 \times 3 \times 3 = 147{,}456$
   - 第 3 层 $1\times 1$ 升维：$128 \times 512 \times 1 \times 1 = 65{,}536$
   - 合计：$65{,}536 + 147{,}456 + 65{,}536 = 278{,}528$
3. **参数节省比例**：
   $$\frac{4{,}718{,}592 - 278{,}528}{4{,}718{,}592} = \frac{4{,}440{,}064}{4{,}718{,}592} \approx 94.1\%$$
   参数比值为 $\frac{18 C^2}{(17/16) C^2} = \frac{288}{17} \approx 16.94$ 倍（在瓶颈压缩比为 $4$ 时，该比例与通道基数 $C$ 无关）。

</details>

### 练习 3：残差加法通道向时间维度的迁移（概念题）
本节证明了在网络空间深度维度上引入加法跳跃 $x_{l+1} = x_l + F(x_l)$ 可以避免梯度随深度连乘衰减。若处理长达上百个词元的序列任务，要在时间维度上保留长距离上下文信息并避免梯度沿时间步连乘消失，可以如何构造类似的加法通道？

<details>
<summary>查看解答</summary>

这一思路对应后续第 05 章的 **LSTM（长短期记忆网络）** 细胞状态更新机制：
$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$
其中 $C_t$ 构成了沿时间维度传递的加法记忆通道。当遗忘门 $f_t \approx 1$ 时，细胞状态的时间偏导数 $\frac{\partial C_t}{\partial C_{t-1}} \approx 1$，使误差梯度和早期上下文记忆能够像 ResNet 穿过深层网络一样跨越大量时间步稳定回传。

</details>

### 延伸阅读
- 《动手学深度学习（D2L）》第 7 章 现代卷积神经网络：[https://zh.d2l.ai/](https://zh.d2l.ai/)
- Stanford CS231n 卷积神经网络架构演进讲义：[https://cs231n.github.io/](https://cs231n.github.io/)

---

> **导航**：[← 上一节：04.1 卷积的直觉与数学](./04_1_卷积的直觉与数学_局部连接_权值共享与感受野.md) | [返回专栏总目录](../../README.md) | [下一节：04.3 卷积反向传播与现代视觉 →](./04_3_卷积反向传播与现代视觉_转置卷积_深度可分离卷积与ViT初探.md) | [在线练习中心](../../docs_html/exercises.html)
