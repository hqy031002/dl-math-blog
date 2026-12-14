> **导航**：[← 上一节：02.3 反向传播算法](./02_3_反向传播算法_大一微积分彻底吃透BP与数字手算.md) | [返回专栏总目录](../../README.md) | **当前：第 02 章 · 第 4 节** | [下一章：03.1 优化器进化史 →](../03_深度训练优化与工程艺术/03_1_优化器进化史_SGD_Momentum_RMSProp到Adam偏差修正.md) | [配套源码：`lab02b_micrograd_autograd.py`](../../code_labs/lab02b_micrograd_autograd.py) | [在线练习中心](../../docs_html/exercises.html)

# 02.4 自动微分引擎原理：从零实现微型 Autograd

上一节手动推导了 `2-2-1` 两层 MLP 的梯度公式。在包含数百层残差块与注意力机制的现代模型中，为每个完整架构手动推导解析梯度既易出错也难以维护。PyTorch、JAX 等框架通过**反向模式自动微分（Reverse-Mode Automatic Differentiation，简称 Autograd）** 在前向计算的同时动态构建计算图，从而只需调用 `loss.backward()` 即可自动完成全部参数求导。

本文对比三种程序求导范式的复杂度差异，阐明动态计算图节点设计、`topo` 拓扑序逆向回传与分支梯度 `+=` 累加两项核心工程规则，逐步手算追踪带分支汇聚的算例 $y = (a\cdot b + a)^2$，最后用不到 70 行纯 Python 实现微型标量 Autograd 引擎 `Value`。

---

## 一、求导范式对比与反向模式的复杂度依据

给定映射 $L(\mathbf{w}): \mathbb{R}^P \to \mathbb{R}$（$P$ 可达数亿级），计算机自动求导主要有三条技术路线：

| 求导方式 | 实现原理 | 求 $P=10^8$ 参数梯度所需前向次数 | 精度与局限 | 典型代表 |
| :--- | :--- | :---: | :--- | :--- |
| **数值微分**<br/>（Numerical Diff） | 有限差分近似：<br/>$\dfrac{f(w_i+\varepsilon)-f(w_i-\varepsilon)}{2\varepsilon}$ | $2 \times 10^8$ 次 | 含泰勒截断误差与浮点相减舍入误差 | 仅用于 `gradcheck` 单元测试 |
| **符号微分**<br/>（Symbolic Diff） | 表达式代数变换，化简生成解析导数公式 | 编译期指数膨胀 | 嵌套复合导致表达式规模膨胀；难以直接处理 `if / for` 动态分支 | Mathematica、SymPy |
| **反向模式自动微分**<br/>（Reverse-Mode AD） | 将运算拆解为基本原子算子组成的**有向无环图（DAG）**，缓存中间数值并按拓扑逆序局部执行链式法则 | **1 次前向 + 1 次反向**（与 $P$ 无关） | 达到机器浮点精度（无截断近似），原生支持动态控制流；需内存暂存前向激活值 | PyTorch、JAX、TensorFlow、micrograd |

### 前向模式 vs 反向模式自动微分

自动微分包含两个对称方向：
- **前向模式（Forward-Mode AD）**：输入维数为 $n$、输出维数为 $m$ 时，单次遍历计算 **1 个输入分量**对全部 $m$ 个输出的导数，求完整雅可比矩阵需运行 $n$ 遍（复杂度 $O(n)$），适用于“输入少、输出多”（$n \ll m$）的物理仿真。
- **反向模式（Reverse-Mode AD）**：单次遍历计算 **1 个输出分量**对全部 $n$ 个输入的偏导数，求完整雅可比矩阵需运行 $m$ 遍（复杂度 $O(m)$）。

深度神经网络的参数数量 $n$ 极大（$10^6 \sim 10^{11}$），而训练目标损失 $L$ 是一个标量（$m = 1$）。因此反向模式只需 $1$ 次反向遍历即可求得全部参数梯度，这是现代深度学习框架统一采用反向模式 Autograd 的根本复杂度依据。

---

## 二、动态计算图（DAG）与核心节点设计

当代码执行复合运算 `c = a * b; d = c + a; y = d ** 2` 时，动态图引擎（Define-by-Run）不仅计算输出标量数值，还在前向执行过程中即时记录算子间的依赖关系，构建出一张**有向无环图（DAG）**。

观察下面动图中前向建图、拓扑排序与反向逆序累加的完整流程：

![微型Autograd计算图拓扑逆传](../../assets/gifs/02_autograd_dag.gif)

要使普通浮点数具备自动求导能力，只需将其封装为 `Value` 节点对象，维护四个核心属性与一个反向传播入口：

```mermaid
classDiagram
    class Value {
        +float data        : "前向计算数值 (如 6.0)"
        +float grad        : "∂Loss/∂self 累积梯度 (初始化为 0.0)"
        +set _prev         : "直接父节点集合 (如 {a, b})"
        +function _backward: "将该节点的 grad 按局部导数传回父节点的闭包"
        +str _op           : "生成该节点的运算符标签 (如 '*', '+', '**')"
        +backward()        : "1. 拓扑排序  2. 置 self.grad=1  3. 逆序调用 _backward()"
    }
```

各成员的分工如下：
1. **`data`**：保存前向运算得到的数值（例如 `a=2, b=3` 时 `c.data = 6.0`）。
2. **`grad`**：保存最终输出对当前节点的梯度 $\frac{\partial y}{\partial \text{self}}$，初始值必须清零（`0.0`）。
3. **`_prev`**：记录直接生成当前节点的父节点集合（如 `c = a * b` 则 `c._prev = {a, b}`），用于从输出节点回溯整张计算图。
4. **`_backward`**：在执行前向运算生成输出节点 `out` 时同步注册的局部闭包函数。每个原子算子只需要定义自身对直接输入的局部偏导规则，而不必关心全局网络深度，实现了计算图构建与链式求导的模块化分离。

---

## 三、拓扑排序与梯度累加规则

正确实现自动微分引擎依赖两条不可违背的图上计算规则。

### 3.1 规则一：先拓扑排序，再逆序执行 `_backward()`

在存在分支汇聚的计算图（如下方菱形图 $y = (a \cdot b + a)^2$）中，如果仅按节点 `_prev` 指针直接做简单递归，会导致错误与性能退化：

```mermaid
flowchart LR
    a(("a = 2")) -->|"分支1 (乘)"| c["c = a * b = 6"]
    b(("b = 3")) --> c
    c --> d["d = c + a = 8"]
    a -->|"分支2 (加)"| d
    d --> y(("y = d² = 64"))

    style a fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style d fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style y fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
```

设节点 `a` 还有前置祖先节点 `x`（例如 $a = x^3$）。若不经排序直接沿着 `y -> d -> a -> x` 递归求导：
1. `d` 将分支 2 的梯度写入 `a.grad` 后，来自 `c`（分支 1）的梯度尚未到达 `a`，程序却提前调用 `a._backward()`，导致传给 `x` 的梯度残缺；
2. 随后沿 `y -> d -> c -> a` 到达 `a` 时又会再次触发 `a._backward()`。对于包含 $30$ 个此类分叉汇聚块的网络（如残差网络），未合并的递归调用次数会按 $2^{30} \approx 10^9$ 指数级爆炸。

**拓扑排序（Topological Sort）** 保证：对图中的每条有向依赖边 $u \to v$（$v$ 依赖 $u$），节点 $u$ 在排序序列中必然出现在 $v$ 之前。将拓扑序列反转（`reversed(topo)`）后：
- 轮到节点 $u$ 执行 `u._backward()` 时，所有依赖 $u$ 的下游节点 $v$ 均已完成局部反向传播；
- 节点 $u$ 已完整收齐来自全部下游分支的梯度贡献，且整张图上每个节点仅执行**精确 1 次** `_backward()`。

对 $y = (a \cdot b + a)^2$ 执行后序深度优先搜索（DFS）：
- 正向拓扑序：`[a, b, c, d, y]`
- 反向执行队列：`y -> d -> c -> b -> a`（`a` 位于 `d` 与 `c` 之后，等待两分支梯度全部汇入后再向更上游回传）。

### 3.2 规则二：使用 `+=` 累加梯度而非 `=` 覆盖

在菱形图中，节点 $a$ 被下游两个算子共同引用（乘法 $c = a \cdot b$ 与加法 $d = c + a$）。由多元函数全微分链式法则，总偏导数等于所有路径贡献之和：
$$\frac{\partial y}{\partial a} = \frac{\partial y}{\partial d} \cdot \frac{\partial d}{\partial a} + \frac{\partial y}{\partial c} \cdot \frac{\partial c}{\partial a}$$

因此每个算子的 `_backward()` 中写回父节点梯度时**必须使用 `+=` 累加**：
```python
a.grad += b.data * out.grad   # 正确：保留并累加其他分支已写入的梯度
# a.grad = b.data * out.grad  # 错误：覆盖清零先前其他分支传入的梯度
```

这也解释了 PyTorch 训练循环中每轮迭代开始时必须调用 `optimizer.zero_grad()` 的底层机制：框架默认对梯度执行 `+=` 累加（既支持图内多分支汇合，也支持跨多个 mini-batch 的梯度累积），若不显式清零，下一轮迭代的梯度会叠加到上一轮残留值上。

---

## 四、算例逐拍手算追踪：$y = (a \cdot b + a)^2$

在 $a = 2.0,\; b = 3.0$ 处逐步模拟微型 Autograd 引擎的执行过程。

### 第 1 步：前向建图与计算 `.data`
初始化叶节点 `a = Value(2.0)`、`b = Value(3.0)`，此时所有节点 `.grad = 0.0`：
1. `c = a * b`：`c.data = 2 * 3 = 6`，`_prev = {a, b}`，局部规则为 `a.grad += b.data * c.grad`、`b.grad += a.data * c.grad`。
2. `d = c + a`：`d.data = 6 + 2 = 8`，`_prev = {c, a}`，局部规则为 `c.grad += 1.0 * d.grad`、`a.grad += 1.0 * d.grad`。
3. `y = d ** 2`：`y.data = 8^2 = 64`，`_prev = {d}`，局部规则为 `d.grad += (2 * d.data**1) * y.grad`。

### 第 2 步：拓扑排序并反转
DFS 后序拓扑序列为 `[a, b, c, d, y]`，逆序队列为 `[y, d, c, b, a]`。

### 第 3 步：设置输出梯度并按队列逆序执行 `_backward()`

| 执行步序 | 当前节点操作 | 局部计算过程 | 节点梯度快照 `(y, d, c, b, a)` |
| :---: | :---: | :--- | :--- |
| **启动** | 初始化终点 | 置终点自导数 `y.grad = 1.0` | `y:1, d:0, c:0, b:0, a:0` |
| **Step 1** | `y._backward()` ($y=d^2$) | `d.grad += 2 * d.data * y.grad = 0 + 2 * 8 * 1 = 16` | `y:1, d:16, c:0, b:0, a:0` |
| **Step 2** | `d._backward()` ($d=c+a$) | `c.grad += 1 * 16 = 16`<br/>`a.grad += 1 * 16 = 16` | `y:1, d:16, c:16, b:0, a:16` |
| **Step 3** | `c._backward()` ($c=a\cdot b$) | `a.grad += b.data * 16 = 16 + 3 * 16 = 64`<br/>`b.grad += a.data * 16 = 0 + 2 * 16 = 32` | `y:1, d:16, c:16, b:32, a:64` |
| **Step 4** | `b._backward()`, `a._backward()` | 叶节点无父节点，空操作结束 | 最终结果：$\frac{\partial y}{\partial a} = 64,\; \frac{\partial y}{\partial b} = 32$ |

### 解析求导交叉验算
直接展开 $y = (ab + a)^2 = a^2(b + 1)^2$：
- $\left.\frac{\partial y}{\partial a}\right|_{a=2, b=3} = 2a(b + 1)^2 = 2(2)(4)^2 = 64$
- $\left.\frac{\partial y}{\partial b}\right|_{a=2, b=3} = 2a^2(b + 1) = 2(4)(4) = 32$

手算追踪结果与解析公式完全一致。注意 Step 3 中若将 `a.grad += ...` 误写为 `a.grad = ...`，则会丢失 Step 2 传入的 `16`，得到错误结果 `48`。

---

## 五、纯 Python 实现微型 Autograd 引擎 `Value`

下面代码参考 Andrej Karpathy 的 `micrograd` 教学内核编写，不依赖任何第三方库，完整实现了动态计算图、运算符重载、拓扑排序与反向自动微分。进阶 MLP 分类实验见 [lab02b_micrograd_autograd.py](../../code_labs/lab02b_micrograd_autograd.py) 与 [lab02_mlp_backprop_xor.py](../../code_labs/lab02_mlp_backprop_xor.py)。

```python
import math

class Value:
    """微型标量自动微分节点（动态 DAG + 拓扑逆序反向传播）"""
    def __init__(self, data, _children=(), _op=''):
        self.data = float(data)          # 前向标量数值
        self.grad = 0.0                  # 反向累积梯度 ∂Loss/∂self
        self._backward = lambda: None    # 局部反向传播闭包
        self._prev = set(_children)      # 父节点集合
        self._op = _op                   # 算子标识

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, n):
        assert isinstance(n, (int, float)), "指数仅支持 int 或 float 常数"
        out = Value(self.data ** n, (self,), f'**{n}')

        def _backward():
            self.grad += (n * (self.data ** (n - 1))) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(0.0 if self.data < 0 else self.data, (self,), 'ReLU')

        def _backward():
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')

        def _backward():
            self.grad += (1.0 - t ** 2) * out.grad
        out._backward = _backward
        return out

    # 派生运算符（基于上述原子算子组合，自动继承求导能力）
    def __neg__(self): return self * -1.0
    def __sub__(self, other): return self + (-other)
    def __truediv__(self, other): return self * (other ** -1)
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for parent in v._prev:
                    build_topo(parent)
                topo.append(v)

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

# 1. 复现手算算例 y = (a * b + a)^2
a = Value(2.0)
b = Value(3.0)
y = (a * b + a) ** 2
y.backward()
print(f"y = {y.data:.1f} | dy/da = {a.grad:.1f} (手算 64.0) | dy/db = {b.grad:.1f} (手算 32.0)")

# 2. 训练单神经元示例
x1, x2 = Value(2.0), Value(-1.0)
w1, w2, bias = Value(0.5), Value(-0.5), Value(0.1)
target = 1.0
lr = 0.1

for step in range(5):
    pred = (w1 * x1 + w2 * x2 + bias).tanh()
    loss = (pred - target) ** 2
    for p in (w1, w2, bias):
        p.grad = 0.0
    loss.backward()
    for p in (w1, w2, bias):
        p.data -= lr * p.grad
    print(f"Step {step+1} | pred={pred.data:.4f} | loss={loss.data:.6f}")
```

上述标量引擎与 PyTorch Autograd 的底层设计完全同源，工业级框架的差异主要在于两方面：将标量 `float` 替换为支持 GPU/BLAS 并行计算的多维 `Tensor`，并在 C++/CUDA 层预先实现了卷积、矩阵乘法、LayerNorm 等张量算子的 `_backward` 规则。

### 基本算子在反向传播中的梯度路由规律
- **加法节点（`+`）**：将上游梯度等比例复制传回全部输入分支；
- **乘法节点（`*`）**：将上游梯度乘以另一操作数的前向缓存值后传回对应输入；
- **ReLU / Max 节点**：仅向大于 $0$（或胜出）的输入分支传递上游梯度，其余分支梯度置 $0$；
- **多分支引用（扇出拷贝）**：前向一条边分叉为多路输出，反向传播时各路传回梯度通过 `+=` 求和合并。

**工程注意点**：
1. **避免对需要求导的中间变量做原地修改（In-place Operation）**：例如乘法梯度 `self.grad += other.data * out.grad` 依赖前向保存的 `other.data`。若原地改写中间张量覆盖旧值，反向传播局部导数会失效，这也是 PyTorch 触发 `modified by an inplace operation` 异常的原因。
2. **显存管理与 `no_grad()`**：训练阶段动态图必须保留所有中间节点 `.data` 直至 `backward()` 结束；评估与推理阶段务必包裹在 `with torch.no_grad():` 上下文中，跳过建图与中间激活缓存以大幅节省显存。
3. **自乘情形 `z = a * a` 的正确性**：当 `self` 与 `other` 指向同一个 `Value` 对象 `a` 时，`__mul__` 中的两行 `+=` 依次将 `a.data * out.grad` 累加两次，结果恰好为 `2 * a.data * out.grad`，与 $(a^2)' = 2a$ 一致。

---

## 六、课后练习与延伸阅读

### 练习 1：补充 `exp()` 算子并组合验证 Sigmoid 梯度（编程与手算）
为 `Value` 类新增 `.exp()` 方法（$y = e^x$），然后不单独推导 Sigmoid 导数公式，直接用运算符组合定义 `sigmoid(x) = 1 / (1 + (-x).exp())`。手算追踪 `x = Value(0.0)` 时 `sigmoid(x).backward()` 的每一步中间梯度，验证是否等于 $0.25$。

<details>
<summary>查看解答</summary>

1. **新增 `.exp()` 方法**（利用 $(e^x)' = e^x$）：
   ```python
   def exp(self):
       x = self.data
       out = Value(math.exp(x), (self,), 'exp')
       def _backward():
           self.grad += out.data * out.grad
       out._backward = _backward
       return out
   ```
2. **在 $x = 0$ 处逐节点追踪**：
   - 前向计算：设 $u = -x = 0$，$v = e^u = 1$，$w = 1 + v = 2$，$s = w^{-1} = 0.5$。
   - 反向传播（拓扑逆序 $s \to w \to v \to u \to x$）：
     - $\frac{\partial s}{\partial w} = -w^{-2} = -\frac{1}{4} = -0.25$
     - $\frac{\partial s}{\partial v} = 1 \cdot (-0.25) = -0.25$
     - $\frac{\partial s}{\partial u} = e^u \cdot (-0.25) = 1 \cdot (-0.25) = -0.25$
     - $\frac{\partial s}{\partial x} = (-1) \cdot (-0.25) = +0.25$
   - 与解析导数 $\sigma'(0) = \sigma(0)(1 - \sigma(0)) = 0.5 \times 0.5 = 0.25$ 一致。

</details>

### 练习 2：梯度清零遗漏与梯度累积（工程题）
如果在上述训练循环中删掉 `p.grad = 0.0`，参数更新会发生什么问题？另一方面，在显存受限场景下，为什么有时会故意延迟数步再清零梯度？

<details>
<summary>查看解答</summary>

1. **遗漏清零的后果**：第 $t$ 步的 `.grad` 会变成过去所有步梯度的无衰减累计和 $\sum_{k=1}^t g_k$，导致更新步长持续失控放大并引起优化发散。
2. **梯度累积（Gradient Accumulation）**：若目标逻辑批大小为 `batch_size = 64`，而显卡单步最多容纳 `batch_size = 16`，可连续运行 $4$ 个 `batch_size = 16` 的微批次，每次将损失除以 $4$ 后调用 `loss.backward()` 且**暂不执行 `zero_grad()`**，让梯度通过 `+=` 自动累加。攒满 $4$ 步后再执行一次 `optimizer.step()` 与 `optimizer.zero_grad()`，在数学上等价于单步 `batch_size = 64` 更新，同时峰值激活显存降为原来的 $\frac{1}{4}$。

</details>

### 练习 3：动态计算图与条件控制流求导（分析题）
考虑如下带 `while` 循环的函数：
```python
def loop_fn(x):
    y = x * 2
    while y.data < 10:
        y = y * 2
    return y
```
当输入 `x = Value(3.0)` 时，调用 `loop_fn(x).backward()` 后 `x.grad` 等于多少？说明动态计算图（Define-by-Run）与静态符号微分在处理此类控制流时的差异。

<details>
<summary>查看解答</summary>

1. **执行追踪**：
   - 初始 `y = x * 2`，此时 `y.data = 6.0 < 10`；
   - 执行 $1$ 次循环体：`y = y * 2`，`y.data = 12.0 >= 10`，退出循环；
   - 本次前向动态构建出的计算图等价于线性链 `x -> (*2) -> (*2) -> y`，即 $y = 4x$；
   - 调用 `backward()` 沿该条实际执行的图回传梯度，得到 `x.grad = 4.0`。
2. **动态图优势**：当输入改为 `x = Value(1.0)` 时，循环执行 $3$ 次，计算图动态变为 $y = 16x$，`x.grad = 16.0`。符号微分要求在运行前将所有条件展开为固定解析表达式，面对依赖运行期数值的循环难以处理；而动态图仅记录当次前向真实执行的算子路径，因此可原生支持任意 Python `if / for / while` 控制流。

</details>

### 延伸阅读
- 《动手学深度学习》第 2.5 节 自动微分：[https://zh.d2l.ai/](https://zh.d2l.ai/)
- Stanford CS231n 反向传播与计算图讲义：[https://cs231n.github.io/](https://cs231n.github.io/)
- 3Blue1Brown 深度学习系列第 3~4 集（反向传播微积分直觉）：[https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)

---

> **章节导航**：[← 上一节：02.3 反向传播算法](./02_3_反向传播算法_大一微积分彻底吃透BP与数字手算.md) | [返回专栏总目录](../../README.md) | [下一章：03.1 优化器进化史 →](../03_深度训练优化与工程艺术/03_1_优化器进化史_SGD_Momentum_RMSProp到Adam偏差修正.md) | [在线练习中心](../../docs_html/exercises.html)
