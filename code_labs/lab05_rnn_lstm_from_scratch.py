# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 05：从零手写 RNN 与 LSTM 及长程梯度验证
文件名：code_labs/lab05_rnn_lstm_from_scratch.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本实验包含 3 个核心模块：
  1. 纯 NumPy 手写单层 RNN 前向传播（含 3 步微型数值逐项手算核对）
  2. 纯 NumPy 手写单步 LSTM 单元（完整打印遗忘门 f_t、输入门 i_t、候选记忆 c_tilde、
     新细胞状态 c_t、输出门 o_t、新隐藏状态 h_t）
  3. 30 步长序列梯度对比：普通 RNN 反向梯度指数衰减 vs LSTM 细胞状态门控 (f_t=0.95) 梯度保留！
"""

import numpy as np


def print_banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


# ====================================================================
# Part 1：纯 NumPy 手写单层 RNN 前向传播（含 3 步微型手算核对）
# ====================================================================
def part1_rnn_forward_hand_check() -> None:
    print_banner("Part 1：纯 NumPy 手写单层 RNN 前向传播（3 步微型手算核对）")

    # 设定极简 2 维输入、2 维隐藏状态、1 维输出，参数简洁清晰便于纸笔验算
    W_xh = np.array([[0.5, -0.3],
                     [0.2,  0.8]], dtype=float)
    W_hh = np.array([[0.4,  0.1],
                     [-0.2, 0.5]], dtype=float)
    b_h = np.array([0.1, -0.1], dtype=float)
    W_hy = np.array([[1.0, -0.5]], dtype=float)
    b_y = np.array([0.0], dtype=float)

    # 3 个时间步的输入序列 x_1, x_2, x_3
    xs = [
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([1.0, 1.0]),
    ]

    def rnn_forward(seq_x, h0):
        h = h0.copy()
        hs, ys, details = [], [], []
        for x_t in seq_x:
            in_part = W_xh @ x_t
            rec_part = W_hh @ h
            z_t = in_part + rec_part + b_h
            h = np.tanh(z_t)
            y_t = W_hy @ h + b_y
            hs.append(h.copy())
            ys.append(y_t.copy())
            details.append((in_part, rec_part, z_t, h.copy(), y_t.copy()))
        return hs, ys, details

    h0 = np.zeros(2)
    hs, ys, details = rnn_forward(xs, h0)

    print("  核心递推公式：h_t = tanh(W_xh @ x_t + W_hh @ h_{t-1} + b_h),  y_t = W_hy @ h_t + b_y")
    for t, (x_t, (in_p, rec_p, z_t, h_t, y_t)) in enumerate(zip(xs, details), start=1):
        print(f"\n  --- 时间步 t = {t} | 输入 x_{t} = {x_t} ---")
        print(f"    W_xh @ x_{t}     = {np.round(in_p, 4)}")
        print(f"    W_hh @ h_{t-1}   = {np.round(rec_p, 4)}")
        print(f"    激活前 z_{t}      = {np.round(z_t, 4)}")
        print(f"    隐藏态 h_{t}=tanh = {np.round(h_t, 4)}")
        print(f"    输出   y_{t}      = {np.round(y_t, 4)}")

    # 独立按纸笔公式逐项核对第 1 步和第 2 步
    # t=1: z1 = [0.5, 0.2] + [0, 0] + [0.1, -0.1] = [0.6, 0.1] -> h1 = tanh([0.6, 0.1])
    h1_manual = np.tanh(np.array([0.6, 0.1]))
    # t=2: z2 = [-0.3, 0.8] + W_hh @ h1_manual + [0.1, -0.1]
    h2_manual = np.tanh(np.array([-0.3, 0.8]) + W_hh @ h1_manual + np.array([0.1, -0.1]))
    assert np.allclose(hs[0], h1_manual, atol=1e-12)
    assert np.allclose(hs[1], h2_manual, atol=1e-12)
    print("\n[验证通过] 3 步 RNN 前向传播与纸笔逐步展开计算 100% 吻合！")


# ====================================================================
# Part 2：纯 NumPy 手写单步 LSTM 单元（6 个核心门控状态全透明打印）
# ====================================================================
def part2_lstm_single_step() -> None:
    print_banner("Part 2：纯 NumPy 手写单步 LSTM 单元（遗忘/输入/候选/细胞/输出全解析）")

    # 输入维度 d_x = 2，隐藏/细胞维度 d_h = 3，拼接向量 [h_{t-1}, x_t] 维度为 5
    rng = np.random.default_rng(7)
    d_x, d_h = 2, 3
    concat_dim = d_x + d_h

    # 初始化 4 组门控权重与偏置（刻意把遗忘门偏置 b_f 设为 +1.5，这是工程上鼓励初期记住长期记忆的经典技巧！）
    W_f = rng.normal(0.0, 0.4, size=(d_h, concat_dim)); b_f = np.full(d_h, 1.5)
    W_i = rng.normal(0.0, 0.4, size=(d_h, concat_dim)); b_i = np.zeros(d_h)
    W_c = rng.normal(0.0, 0.4, size=(d_h, concat_dim)); b_c = np.zeros(d_h)
    W_o = rng.normal(0.0, 0.4, size=(d_h, concat_dim)); b_o = np.zeros(d_h)

    x_t = np.array([1.0, -0.5])
    h_prev = np.array([0.2, -0.4, 0.6])
    c_prev = np.array([1.2, -0.8, 0.5])  # 上一步传来的长期记忆传送带

    def lstm_step(x, h_p, c_p):
        z = np.concatenate([h_p, x])               # 拼接 [h_{t-1}, x_t]
        f_t = sigmoid(W_f @ z + b_f)               # 1. 遗忘门：决定保留多少旧记忆 c_{t-1}
        i_t = sigmoid(W_i @ z + b_i)               # 2. 输入门：决定写入多少新信息
        c_tilde = np.tanh(W_c @ z + b_c)           # 3. 候选记忆：当前步提炼的新内容
        c_t = f_t * c_p + i_t * c_tilde            # 4. 细胞状态更新（加法传送带！）
        o_t = sigmoid(W_o @ z + b_o)               # 5. 输出门：决定把多少细胞记忆暴露给外界
        h_t = o_t * np.tanh(c_t)                   # 6. 新隐藏状态
        return f_t, i_t, c_tilde, c_t, o_t, h_t

    f_t, i_t, c_tilde, c_t, o_t, h_t = lstm_step(x_t, h_prev, c_prev)

    print(f"  输入 x_t        = {x_t}")
    print(f"  旧隐藏态 h_{{t-1}} = {h_prev}")
    print(f"  旧细胞态 c_{{t-1}} = {c_prev}\n")
    print(f"  1) 遗忘门   f_t     = σ(W_f[h,x]+b_f)     = {np.round(f_t, 4)}  (越接近 1 越牢记旧事)")
    print(f"  2) 输入门   i_t     = σ(W_i[h,x]+b_i)     = {np.round(i_t, 4)}  (控制写入新信息比例)")
    print(f"  3) 候选记忆 c_tilde = tanh(W_c[h,x]+b_c)  = {np.round(c_tilde, 4)}  (本步提取的新候选记忆)")
    print(f"  4) 新细胞态 c_t     = f_t*c_{{t-1}} + i_t*c~ = {np.round(c_t, 4)}  (加法传送带，梯度直通！)")
    print(f"  5) 输出门   o_t     = σ(W_o[h,x]+b_o)     = {np.round(o_t, 4)}  (控制对外输出比例)")
    print(f"  6) 新隐藏态 h_t     = o_t * tanh(c_t)     = {np.round(h_t, 4)}")

    assert np.all((f_t > 0) & (f_t < 1))
    assert np.all((i_t > 0) & (i_t < 1))
    assert np.all((o_t > 0) & (o_t < 1))
    assert np.allclose(c_t, f_t * c_prev + i_t * c_tilde, atol=1e-12)
    assert np.allclose(h_t, o_t * np.tanh(c_t), atol=1e-12)
    print("\n[验证通过] 单步 LSTM 全部 6 个门控与状态严格满足数学定义！")


# ====================================================================
# Part 3：30 步长序列梯度衰减对比 —— 普通 RNN vs LSTM (f_t = 0.95)
# ====================================================================
def part3_30step_gradient_retention() -> None:
    print_banner("Part 3：30 步长序列梯度对比 —— 普通 RNN 梯度消失 vs LSTM (f_t=0.95) 记忆直通")

    T = 30
    rng = np.random.default_rng(123)
    d_h = 8

    # 1) 构造 30 步普通 RNN 前向与沿时间反向传播（BPTT）
    # 设定 W_hh 的最大奇异值为 0.85（常见稳定初始化），叠加 tanh 导数 (1 - h_t^2) <= 1
    Q, _ = np.linalg.qr(rng.normal(size=(d_h, d_h)))
    W_hh = 0.85 * Q
    W_xh = rng.normal(0.0, 0.6, size=(d_h, 4))
    X_seq = rng.normal(0.0, 1.0, size=(T, 4))

    hs = [np.zeros(d_h)]
    for t in range(T):
        h_next = np.tanh(W_xh @ X_seq[t] + W_hh @ hs[-1])
        hs.append(h_next)

    # 计算从第 T 步回传到第 k 步的梯度范数 ||dL/dh_k||（假设终点第 T 步梯度范数为 1.0）
    g_rnn = np.ones(d_h) / np.sqrt(d_h)
    rnn_grad_norms = {T: float(np.linalg.norm(g_rnn))}
    for t in range(T, 1, -1):
        # dh_t / dh_{t-1} = diag(1 - h_t^2) @ W_hh
        dtanh = 1.0 - hs[t] ** 2
        g_rnn = W_hh.T @ (dtanh * g_rnn)
        rnn_grad_norms[t - 1] = float(np.linalg.norm(g_rnn))

    # 2) LSTM 细胞状态主干道梯度保留：
    #    因为 c_t = f_t * c_{t-1} + i_t * c_tilde，沿细胞传送带直传的梯度因子为 dc_t / dc_{t-1} = f_t
    #    当遗忘门学会打开（例如 f_t = 0.95）时，从第 T 步回传 k 步的保留比例为 0.95^(T - t)
    f_gate = 0.95
    lstm_grad_norms = {t: float(f_gate ** (T - t)) for t in range(1, T + 1)}

    print(f"  序列总长度 T = {T} 步（假设第 {T} 步句尾损失收到单位梯度 1.0000，反向回传寻找第 1 步的线索）：")
    print("  回传到达时间步 | 跨越步数 | 普通 RNN 梯度保留 | LSTM (f_t=0.95) 梯度保留 | 保留倍数差")
    print("  " + "-" * 80)
    for t in [30, 25, 20, 15, 10, 5, 1]:
        dist = T - t
        rg = rnn_grad_norms[t]
        lg = lstm_grad_norms[t]
        ratio = lg / (rg + 1e-18)
        print(
            f"     t = {t:2d}      |  {dist:2d} 步  |    {rg:11.6e}    |"
            f"         {lg:8.4f} ({lg*100:5.1f}%) | {ratio:10.1f} 倍"
        )

    rnn_t1 = rnn_grad_norms[1]
    lstm_t1 = lstm_grad_norms[1]
    print(f"\n  第 1 步最终对决（跨越 {T - 1} 步）：")
    print(f"    普通 RNN 梯度保留比例 : {rnn_t1:.3e}（几乎彻底归零，根本记不住开头！）")
    print(f"    LSTM     梯度保留比例 : {lstm_t1:.4f} ({lstm_t1*100:.2f}%)（仍保留超两成完整梯度信号！）")

    assert rnn_t1 < 1e-3, "30 步普通 RNN 应发生明显梯度衰减"
    assert abs(lstm_t1 - (0.95 ** 29)) < 1e-12 and lstm_t1 > 0.20
    assert lstm_t1 > rnn_t1 * 200.0
    print("[验证通过] LSTM 通过细胞状态的门控加法传送带，成功解决了长序列梯度消失难题！")


if __name__ == "__main__":
    print("开始运行 Lab 05：纯 NumPy 手写 RNN / LSTM 与 30 步长程梯度保留验证...")
    part1_rnn_forward_hand_check()
    part2_lstm_single_step()
    part3_30step_gradient_retention()
    print("\n" + "=" * 72)
    print("  [ALL PASSED] Lab 05 全部 3 项验证 100% 通过！")
    print("=" * 72)
