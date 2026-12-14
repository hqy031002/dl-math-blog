# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》进阶实验 02b：手写微型自动微分引擎（MicroGrad）
文件名：code_labs/lab02b_micrograd_autograd.py
依赖：仅需 Python 标准库（math, random）—— 零框架、零 NumPy、彻底零黑盒！
====================================================================
本实验包含 2 个核心模块：
  1. Part 1：从零手写标量自动微分引擎 `Value` 类（支持 +, -, *, /, **, tanh, relu, exp,
             逆拓扑排序 backward() 与多路径梯度累加 `+=`）：
     - 精确复现动图与讲义经典例题：y = (a * b + a)^2（a=2.0, b=3.0），
       验证 a.grad == 64.0、b.grad == 32.0；
     - 现场演示“梯度累加 `+=` vs 误写覆盖 `=`”的翻车对比，直击计算图分叉汇聚的本质；
     - 全算子复合表达式中心有限差分梯度校验（最大误差 < 1e-7）。
  2. Part 2：基于手写 `Value` 引擎组装 `Neuron / Layer / MLP` 类：
     - 搭建 2-4-1 微型神经网络攻克经典非线性二分类问题 XOR；
     - 纯手动梯度清零 -> 前向传播 -> 反向传播 -> 参数更新，
       打印训练 Loss 稳步下降至接近 0 与最终 100% 分类准确率！
"""

import math
import random
from typing import Callable, Iterable, List, Set, Tuple, Union


Number = Union[int, float]


def print_banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


# ====================================================================
# 核心引擎：纯 Python 标量自动微分节点 Value（动态计算图 + 反向模式 AD）
# ====================================================================
class Value:
    """
    存储单个标量数值 `data` 及其梯度 `grad`（dL / dself），
    同时记录前驱节点 `_prev` 与局部反向传播闭包 `_backward`。
    """

    def __init__(
        self,
        data: float,
        _children: Tuple["Value", ...] = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data: float = float(data)
        self.grad: float = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: Set["Value"] = set(_children)
        self._op: str = _op
        self.label: str = label

    def __repr__(self) -> str:
        name = f"{self.label}=" if self.label else ""
        return f"Value({name}data={self.data:.6f}, grad={self.grad:.6f})"

    @staticmethod
    def _ensure_value(other: Union["Value", Number]) -> "Value":
        return other if isinstance(other, Value) else Value(other)

    # ---------- 基础四则运算与幂运算 ----------
    def __add__(self, other: Union["Value", Number]) -> "Value":
        other = self._ensure_value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            # 关键！必须是 +=（多路径梯度累加），绝不能写成 =（覆盖）！
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: Number) -> "Value":
        return self + other

    def __neg__(self) -> "Value":
        return self * -1.0

    def __sub__(self, other: Union["Value", Number]) -> "Value":
        return self + (-self._ensure_value(other))

    def __rsub__(self, other: Number) -> "Value":
        return self._ensure_value(other) + (-self)

    def __mul__(self, other: Union["Value", Number]) -> "Value":
        other = self._ensure_value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            # 乘法求导法则：d(a*b)/da = b, d(a*b)/db = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: Number) -> "Value":
        return self * other

    def __pow__(self, exponent: Number) -> "Value":
        if not isinstance(exponent, (int, float)):
            raise TypeError("当前标量幂运算仅支持 int/float 常数指数")
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            # 幂函数求导法则：d(x^n)/dx = n * x^(n-1)
            self.grad += (exponent * (self.data ** (exponent - 1.0))) * out.grad

        out._backward = _backward
        return out

    def __truediv__(self, other: Union["Value", Number]) -> "Value":
        # a / b = a * (b ** -1)
        return self * (self._ensure_value(other) ** -1.0)

    def __rtruediv__(self, other: Number) -> "Value":
        return self._ensure_value(other) * (self ** -1.0)

    # ---------- 常用非线性激活与超越函数 ----------
    def exp(self) -> "Value":
        val = math.exp(self.data)
        out = Value(val, (self,), "exp")

        def _backward() -> None:
            # d(e^x)/dx = e^x = out.data
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> "Value":
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            # d(tanh(x))/dx = 1 - tanh(x)^2
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> "Value":
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "ReLU")

        def _backward() -> None:
            # d(ReLU(x))/dx = 1 (x > 0) else 0
            self.grad += (1.0 if out.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    # ---------- 逆拓扑排序一键反向传播 ----------
    def backward(self) -> List["Value"]:
        """
        1. 通过 DFS 构建计算图的拓扑排序（前驱节点一定排在后继节点前面）；
        2. 设输出节点自身梯度 dy/dy = 1.0；
        3. 按逆拓扑序依次调用每个节点的 `_backward()`，沿链式法则反传并累加梯度。
        """
        topo: List[Value] = []
        visited: Set[Value] = set()

        def build_topo(node: Value) -> None:
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
        return topo


# ====================================================================
# Part 1：复现讲义例题 y = (a * b + a)^2 + 覆盖Bug对比 + 全算子梯度校验
# ====================================================================
def part1_verify_autograd_and_accumulation() -> None:
    print_banner("Part 1：精确复现 y = (a*b + a)^2 与“梯度累加 +=”核心铁律验证")

    # 1) 精确复现讲义与动图例题：a = 2.0, b = 3.0
    a = Value(2.0, label="a")
    b = Value(3.0, label="b")
    u = a * b
    u.label = "u=a*b"
    v = u + a
    v.label = "v=u+a"
    y = v ** 2
    y.label = "y=v^2"

    topo = y.backward()

    print("  [例题表达式] y = (a * b + a)^2，代入 a = 2.0, b = 3.0")
    print("  [前向计算过程]")
    print(f"    u = a * b = {a.data:.1f} * {b.data:.1f} = {u.data:.1f}")
    print(f"    v = u + a = {u.data:.1f} + {a.data:.1f} = {v.data:.1f}")
    print(f"    y = v^2   = {v.data:.1f}^2      = {y.data:.1f}")

    print("\n  [逆拓扑反向传播结果]")
    for node in reversed(topo):
        op_str = node._op if node._op else "leaf"
        print(f"    节点 {node.label:8s} (op={op_str:4s}) | data = {node.data:6.2f} | grad = {node.grad:6.2f}")

    # 解析解核对：
    # dy/dv = 2v = 16
    # 路径 1（经 u=a*b）：dy/du * du/da = 16 * b = 16 * 3 = 48
    # 路径 2（经 v=u+a）：dy/dv * dv/da = 16 * 1 = 16
    # a.grad = 48 + 16 = 64.0；b.grad = 16 * a = 16 * 2 = 32.0
    assert abs(y.data - 64.0) < 1e-12, f"y 值错误: {y.data}"
    assert abs(a.grad - 64.0) < 1e-12, f"a.grad 错误: {a.grad} != 64.0"
    assert abs(b.grad - 32.0) < 1e-12, f"b.grad 错误: {b.grad} != 32.0"

    # 中心差分交叉验证
    eps = 1e-6
    f = lambda av, bv: (av * bv + av) ** 2
    num_da = (f(2.0 + eps, 3.0) - f(2.0 - eps, 3.0)) / (2.0 * eps)
    num_db = (f(2.0, 3.0 + eps) - f(2.0, 3.0 - eps)) / (2.0 * eps)
    assert abs(a.grad - num_da) < 1e-6
    assert abs(b.grad - num_db) < 1e-6

    print("\n  [严格断言通过] a.grad = 64.000000 (数值差分 = {:.6f})".format(num_da))
    print("  [严格断言通过] b.grad = 32.000000 (数值差分 = {:.6f})".format(num_db))

    # 2) 反面教材对比：如果把 `self.grad += ...` 错写成覆盖 `self.grad = ...` 会怎样？
    print("\n  [避坑警示：如果把梯度累加 `+=` 错写成覆盖 `=` 会发生什么？]")
    # 模拟逆拓扑序下：先执行 v = u + a 的反传（写入 16.0），再执行 u = a * b 的反传（覆盖为 48.0）
    buggy_a_grad_order1 = 0.0
    buggy_a_grad_order1 = 16.0 * 1.0  # 来自 v = u + a 的直连分支
    buggy_a_grad_order1 = 16.0 * 3.0  # 来自 u = a * b 的乘法分支直接覆盖了前者！

    print("    - 正确写法 (`+=` 多路径累加)：a.grad = 16.0 (直连分支) + 48.0 (乘法分支) = 64.0  [正确!]")
    print(f"    - 错误写法 (`=`  直接覆盖) ：a.grad 先被写为 16.0，又被覆盖成 {buggy_a_grad_order1:.1f}  [丢掉 16.0!]")
    print("    -> 只要一个变量（或权重矩阵）在计算图中被多次复用（如残差连接、RNN权重共享），")
    print("       反传必须用 `+=` 累加所有分支贡献，且每次迭代前必须手动清零 grad = 0！")

    # 3) 覆盖全部 8 种算子 (+, -, *, /, **, tanh, relu, exp) 的综合有限差分校验
    def complex_expr(x1: Value, x2: Value, x3: Value) -> Value:
        t1 = (x1 * x2 - x3) / (x1 + 2.5)
        t2 = (t1.tanh() + (x2 * 0.4).exp()) ** 2
        t3 = (x3 * 1.5 - 0.2).relu()
        return t2 - t3 / 3.0 + (x1 ** 3) * 0.1

    p1, p2, p3 = Value(1.3), Value(-0.7), Value(0.9)
    z = complex_expr(p1, p2, p3)
    z.backward()

    raw_vals = [1.3, -0.7, 0.9]
    ana_grads = [p1.grad, p2.grad, p3.grad]
    max_err = 0.0
    for i in range(3):
        plus = list(raw_vals)
        minus = list(raw_vals)
        plus[i] += eps
        minus[i] -= eps
        z_plus = complex_expr(*(Value(v) for v in plus)).data
        z_minus = complex_expr(*(Value(v) for v in minus)).data
        num_g = (z_plus - z_minus) / (2.0 * eps)
        err = abs(ana_grads[i] - num_g)
        max_err = max(max_err, err)

    assert max_err < 1e-7, f"全算子复合梯度检查失败，最大误差 = {max_err}"
    print(f"\n  [全算子校验通过] (+, -, *, /, **, tanh, relu, exp) 复合函数最大梯度误差 = {max_err:.2e} < 1e-7")


# ====================================================================
# Part 2：基于手写 Value 引擎搭建微型神经网络库 (Neuron / Layer / MLP)
# ====================================================================
class Module:
    """仿 PyTorch nn.Module 极简基类：统一管理参数与梯度清零"""

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self) -> List[Value]:
        return []


class Neuron(Module):
    """单个神经元：y = act(sum_i w_i * x_i + b)"""

    def __init__(self, n_in: int, nonlin: bool = True, rng: random.Random = None) -> None:
        r = rng if rng is not None else random
        # Xavier 尺度初始化，避免 tanh 初始落入饱和区
        scale = 1.0 / math.sqrt(n_in)
        self.w: List[Value] = [Value(r.uniform(-scale, scale)) for _ in range(n_in)]
        self.b: Value = Value(0.0)
        self.nonlin: bool = nonlin

    def __call__(self, x: Iterable[Value]) -> Value:
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh() if self.nonlin else act

    def parameters(self) -> List[Value]:
        return self.w + [self.b]


class Layer(Module):
    """全连接层：由 n_out 个独立 Neuron 并行组成"""

    def __init__(self, n_in: int, n_out: int, nonlin: bool = True, rng: random.Random = None) -> None:
        self.neurons: List[Neuron] = [Neuron(n_in, nonlin=nonlin, rng=rng) for _ in range(n_out)]

    def __call__(self, x: List[Value]) -> Union[List[Value], Value]:
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self) -> List[Value]:
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    """多层感知机：按 layer_sizes 依次串联全连接层"""

    def __init__(self, n_in: int, n_outs: List[int], seed: int = 2026) -> None:
        rng = random.Random(seed)
        dims = [n_in] + n_outs
        # 隐藏层使用 tanh 非线性激活，最后一层保持线性输出（用于回归/二分类边界）
        self.layers: List[Layer] = [
            Layer(dims[i], dims[i + 1], nonlin=(i != len(n_outs) - 1), rng=rng)
            for i in range(len(n_outs))
        ]

    def __call__(self, x: List[Value]) -> Union[List[Value], Value]:
        h: Union[List[Value], Value] = x
        for layer in self.layers:
            assert isinstance(h, list)
            h = layer(h)
        return h

    def parameters(self) -> List[Value]:
        return [p for layer in self.layers for p in layer.parameters()]


def part2_train_xor_mlp() -> None:
    print_banner("Part 2：用纯手写 Value 引擎搭建 2-4-1 MLP 攻克非线性二分类（XOR）")

    # 经典 XOR 数据集（线性不可分！单层感知机永远无法做到 100% 准确率）
    # 使用对称标签 {-1.0, +1.0}，与 tanh 隐藏层天然契合，决策边界为 0.0
    xs = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
    ys = [-1.0, 1.0, 1.0, -1.0]

    model = MLP(n_in=2, n_outs=[4, 1], seed=42)
    params = model.parameters()
    print(f"  网络结构：2 -> 4 (tanh) -> 1 (linear) | 可训练标量参数总数：{len(params)} 个")
    print("  （注：隐藏层 2*4+4=12 个参数 + 输出层 4*1+1=5 个参数 = 17 个 Value 对象）\n")

    # 采用带微弱动量的 SGD（全纯 Python 标量实现）
    lr = 0.08
    momentum = 0.85
    velocities = [0.0 for _ in params]
    epochs = 250

    print("  Epoch |    MSE Loss    |  训练准确率")
    print("  " + "-" * 40)

    initial_loss = 0.0
    final_loss = 0.0
    for epoch in range(1, epochs + 1):
        # 1. 前向传播：把每个样本送入计算图
        preds = [model([Value(v) for v in x]) for x in xs]
        # 均方误差 Loss = (1/N) * sum (y_pred - y_true)^2
        loss = sum(((yp - yt) ** 2 for yp, yt in zip(preds, ys)), Value(0.0)) / len(xs)

        # 2. 梯度清零（防止与上一轮的 += 混在一起！）
        model.zero_grad()

        # 3. 逆拓扑反向传播，一键算出全部 17 个参数的精确梯度
        loss.backward()

        # 4. 动量梯度下降更新参数
        for i, p in enumerate(params):
            velocities[i] = momentum * velocities[i] - lr * p.grad
            p.data += velocities[i]

        if epoch == 1:
            initial_loss = loss.data
        final_loss = loss.data

        if epoch in (1, 20, 50, 100, 150, 200, 250):
            correct = sum(1 for yp, yt in zip(preds, ys) if (yp.data > 0.0) == (yt > 0.0))
            acc = 100.0 * correct / len(xs)
            print(f"   {epoch:4d} |   {loss.data:10.6f}   |   {acc:5.1f}% ({correct}/{len(xs)})")

    # 最终预测评估
    print("\n  [最终推理检验（阈值 0.0，预测 > 0 判为 +1，否则判为 -1）]")
    final_preds = [model([Value(v) for v in x]).data for x in xs]
    correct = 0
    for x, yt, yp in zip(xs, ys, final_preds):
        pred_cls = 1.0 if yp > 0.0 else -1.0
        ok = pred_cls == yt
        correct += int(ok)
        mark = "OK" if ok else "FAIL"
        print(f"    输入 {x} -> 目标 {yt:+4.1f} | 模型输出 {yp:+8.5f} -> 判定 {pred_cls:+4.1f} [{mark}]")

    acc_final = 100.0 * correct / len(xs)
    assert final_loss < 0.01, f"XOR Loss 未充分收敛: {final_loss}"
    assert correct == len(xs), f"XOR 分类未达到 100%: {correct}/{len(xs)}"

    print(
        f"\n[验证通过] 零 NumPy / 零 PyTorch！仅靠 120 行纯 Python `Value` 引擎，"
        f"Loss 从 {initial_loss:.4f} 暴跌至 {final_loss:.6f}，XOR 准确率 = {acc_final:.1f}%！"
    )


if __name__ == "__main__":
    print("=" * 72)
    print("  《深度学习从直觉到数学推导》Lab 02b：手写微型自动微分引擎 MicroGrad")
    print("=" * 72)
    part1_verify_autograd_and_accumulation()
    part2_train_xor_mlp()
    print("\n[全部完成] Lab 02b 所有自动微分与 XOR 训练验证 100% 通过！")
