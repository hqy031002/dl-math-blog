# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 04：卷积神经网络 CNN 与 ResNet 残差流
文件名：code_labs/lab04_cnn_conv_resnet.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本实验包含 4 个核心模块：
  1. 手写二维互相关卷积 conv2d（支持任意 padding 和 stride），严格验证输出尺寸公式
     H_out = floor((H + 2P - K) / S) + 1
  2. 复现第 4 章动图 04_convolution_sliding.gif 的 6×6 图像 + 3×3 Sobel 垂直边缘核，
     完整打印 4×4 输出特征图，直观看到竖边高亮！
  3. 手写 2×2 MaxPool 最大池化，完成下采样与空间不变性演示
  4. 对比 20 层普通网络 vs 20 层 ResNet 残差网络的反向梯度流幅值（直击浅层梯度消失奇迹！）
"""

import numpy as np


def print_banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def conv2d(img: np.ndarray, kernel: np.ndarray, padding: int = 0, stride: int = 1) -> np.ndarray:
    """
    纯 NumPy 手写二维互相关卷积（深度学习框架里的 Conv2d 标准定义）
    参数:
        img     : (H, W) 二维灰度图像
        kernel  : (K_h, K_w) 卷积核
        padding : 四周零填充像素数 P
        stride  : 滑动步幅 S
    返回:
        out     : (H_out, W_out) 输出特征图
    """
    H, W = img.shape
    Kh, Kw = kernel.shape

    if padding > 0:
        img_pad = np.pad(img, ((padding, padding), (padding, padding)), mode="constant", constant_values=0.0)
    else:
        img_pad = img

    H_out = (H + 2 * padding - Kh) // stride + 1
    W_out = (W + 2 * padding - Kw) // stride + 1
    out = np.zeros((H_out, W_out), dtype=float)

    for r in range(H_out):
        for c in range(W_out):
            r_start = r * stride
            c_start = c * stride
            patch = img_pad[r_start : r_start + Kh, c_start : c_start + Kw]
            out[r, c] = np.sum(patch * kernel)
    return out


def max_pool2d(feat: np.ndarray, pool_size: int = 2, stride: int = 2) -> np.ndarray:
    """纯 NumPy 手写二维最大池化 MaxPool2d"""
    H, W = feat.shape
    H_out = (H - pool_size) // stride + 1
    W_out = (W - pool_size) // stride + 1
    out = np.zeros((H_out, W_out), dtype=float)
    for r in range(H_out):
        for c in range(W_out):
            patch = feat[r * stride : r * stride + pool_size, c * stride : c * stride + pool_size]
            out[r, c] = np.max(patch)
    return out


# ====================================================================
# Part 1：验证二维卷积输出尺寸公式 floor((W + 2P - K)/S) + 1
# ====================================================================
def part1_verify_conv_output_size() -> None:
    print_banner("Part 1：手写二维卷积 conv2d —— 输出尺寸公式多组配置验证")

    configs = [
        # (H, W, K, P, S)
        (6, 6, 3, 0, 1),   # 动图经典配置 -> 4x4
        (6, 6, 3, 1, 1),   # Same Padding -> 保持 6x6
        (7, 7, 3, 0, 2),   # 步幅 S=2 下采样 -> 3x3
        (8, 8, 3, 1, 2),   # 偶数尺寸带填充下采样 -> 4x4
        (10, 12, 5, 2, 2), # 非正方形图像 + 5x5 核 -> 5x6
    ]

    print("  输入 (H×W) | 核 K | 填充 P | 步幅 S | 公式预测尺寸 | 实测输出尺寸 | 结果")
    print("  " + "-" * 72)
    for H, W, K, P, S in configs:
        dummy_img = np.ones((H, W))
        dummy_k = np.ones((K, K))
        out = conv2d(dummy_img, dummy_k, padding=P, stride=S)
        pred_h = (H + 2 * P - K) // S + 1
        pred_w = (W + 2 * P - K) // S + 1
        assert out.shape == (pred_h, pred_w), f"尺寸不匹配: {out.shape} != {(pred_h, pred_w)}"
        print(
            f"   {H:2d} × {W:<2d}   |  {K}×{K} |   {P:2d}   |   {S:2d}   |"
            f"    {pred_h:2d} × {pred_w:<2d}    |    {out.shape[0]:2d} × {out.shape[1]:<2d}    | OK"
        )
    print("\n[验证通过] 全部 5 组配置严格符合 floor((W + 2P - K)/S) + 1 公式！")


# ====================================================================
# Part 2 & Part 3：6×6 图像 + 3×3 Sobel 垂直边缘核 & 2×2 MaxPool
# ====================================================================
def part2_and_3_sobel_and_maxpool() -> None:
    print_banner("Part 2 & 3：动图 6×6 图像 + 3×3 Sobel 垂直边缘核 & 2×2 MaxPool")

    # 与第 4 章动图 04_convolution_sliding.gif 完全一致的像素矩阵（左暗右亮，中间存在明显竖边）
    img = np.array([
        [1, 1, 1, 8, 8, 8],
        [1, 1, 1, 8, 8, 8],
        [1, 1, 1, 8, 8, 8],
        [1, 2, 1, 8, 7, 8],
        [1, 1, 1, 8, 8, 8],
        [1, 1, 1, 8, 8, 8],
    ], dtype=float)

    sobel_v = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ], dtype=float)

    feat_map = conv2d(img, sobel_v, padding=0, stride=1)
    pooled = max_pool2d(feat_map, pool_size=2, stride=2)

    print("【输入图像 (6×6)】（左半边像素≈1 较暗，右半边像素≈8 很亮）：")
    print(img.astype(int))

    print("\n【Sobel 垂直边缘检测核 (3×3)】（右边正权重减左边负权重）：")
    print(sobel_v.astype(int))

    print("\n【卷积输出特征图 (4×4)】（观察中间两列响应飙升到 26~28，两侧接近 0！）：")
    print(feat_map.astype(int))

    # 校验手算关键值：左上角 [0,0] 全是 1 -> 0；中间 [0,1] 左列=1 右列=8 -> (-1-2-1)*1 + (1+2+1)*8 = 28
    assert feat_map.shape == (4, 4)
    assert feat_map[0, 0] == 0.0 and feat_map[0, 1] == 28.0 and feat_map[0, 2] == 28.0 and feat_map[0, 3] == 0.0

    print("\n【2×2 MaxPool 最大池化输出 (2×2)】（把 4×4 压缩为 2×2，依然牢牢保留“这里有强竖边”信号！）：")
    print(pooled.astype(int))
    assert pooled.shape == (2, 2)
    assert np.array_equal(pooled, np.array([[28.0, 28.0], [27.0, 27.0]]))
    print("\n[验证通过] 卷积成功提取出垂直边缘，2×2 MaxPool 实现 4 倍空间降维且不丢关键特征！")


# ====================================================================
# Part 4：20 层普通网络 vs 20 层 ResNet 残差网络反向梯度流对比
# ====================================================================
def part4_plain_vs_resnet_gradient_flow() -> None:
    print_banner("Part 4：20 层普通网络 vs 20 层 ResNet —— 反向梯度流幅值惊人对比")

    rng = np.random.default_rng(42)
    num_layers = 20
    dim = 16

    # 构造 20 层权重矩阵，特征值谱范数略小于 1（典型深度网络进入温和/轻微收缩状态，每层放大系数约 ~0.72）
    weights = []
    for _ in range(num_layers):
        # 随机正交矩阵乘以 0.72，使普通网络的每层线性雅可比严格收缩 0.72 倍
        Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        weights.append(0.72 * Q)

    # 1) 构造 20 层普通网络：h_{l} = tanh(W_l @ h_{l-1})
    #    反向传播：dL/dh_{l-1} = W_l^T @ ( (1 - h_l^2) * dL/dh_l )
    x0 = rng.normal(0.0, 0.5, size=(dim,))
    h_plain = [x0]
    for W in weights:
        h_plain.append(np.tanh(W @ h_plain[-1]))

    g = np.ones(dim) / np.sqrt(dim)  # 假设第 20 层输出收到单位范数梯度 ||g_20|| = 1.0
    plain_grad_norms = [0.0] * (num_layers + 1)
    plain_grad_norms[num_layers] = float(np.linalg.norm(g))
    for l in range(num_layers, 0, -1):
        dtanh = 1.0 - h_plain[l] ** 2
        g = weights[l - 1].T @ (dtanh * g)
        plain_grad_norms[l - 1] = float(np.linalg.norm(g))

    # 2) 构造 20 层 ResNet 残差网络：h_l = h_{l-1} + 0.15 * tanh(W_l @ h_{l-1})
    #    反向传播：dL/dh_{l-1} = dL/dh_l + 0.15 * W_l^T @ ( (1 - f_l^2) * dL/dh_l )
    #    关键魔法：多出来的恒等项 "+ dL/dh_l" 为梯度修了一条“直通高速路”！
    alpha_res = 0.15
    h_res = [x0]
    f_res = [None]
    for W in weights:
        f_l = np.tanh(W @ h_res[-1])
        f_res.append(f_l)
        h_res.append(h_res[-1] + alpha_res * f_l)

    g_r = np.ones(dim) / np.sqrt(dim)
    res_grad_norms = [0.0] * (num_layers + 1)
    res_grad_norms[num_layers] = float(np.linalg.norm(g_r))
    for l in range(num_layers, 0, -1):
        dtanh = 1.0 - f_res[l] ** 2
        # 恒等分支 (+1) + 残差分支
        g_r = g_r + alpha_res * (weights[l - 1].T @ (dtanh * g_r))
        res_grad_norms[l - 1] = float(np.linalg.norm(g_r))

    print("  从第 20 层（初始梯度范数 = 1.0000）反向传播回浅层，对比各层收到的梯度幅值：")
    print("  网络层数  |  普通 20 层网络 ||dL/dh||  |  ResNet 残差网络 ||dL/dh||  |  两者比值 (Res/Plain)")
    print("  " + "-" * 82)
    for layer in [20, 15, 10, 5, 1]:
        pg = plain_grad_norms[layer - 1] if layer < 20 else plain_grad_norms[20]
        rg = res_grad_norms[layer - 1] if layer < 20 else res_grad_norms[20]
        # 为了直观，索引 l=layer 表示第 layer 层输入收到的梯度（layer=20 为起点）
        p_val = plain_grad_norms[layer]
        r_val = res_grad_norms[layer]
        ratio = r_val / (p_val + 1e-18)
        print(f"   第 {layer:2d} 层  |        {p_val:12.6e}        |         {r_val:10.4f}           |    {ratio:10.1f} 倍")

    g1_plain = plain_grad_norms[1]
    g1_res = res_grad_norms[1]
    print(f"\n  直击第 1 层结果：")
    print(f"    普通网络第 1 层梯度范数 = {g1_plain:.6e} （几乎彻底消失，浅层参数根本学不动！）")
    print(f"    ResNet   第 1 层梯度范数 = {g1_res:.4f}     （保持在 ~1.0 量级，畅通无阻！）")

    assert g1_plain < 1e-2, "普通深层网络应当出现显著梯度衰减"
    assert 0.3 < g1_res < 3.0, "ResNet 浅层梯度应保持在健康 O(1) 数量级"
    assert g1_res > g1_plain * 100.0
    print("[验证通过] ResNet 的 y = F(x) + x 凭求导恒等项 '+1' 彻底打破了深度网络的梯度消失魔咒！")


if __name__ == "__main__":
    print("开始运行 Lab 04：二维卷积、Sobel 边缘提取、MaxPool 与 ResNet 梯度流...")
    part1_verify_conv_output_size()
    part2_and_3_sobel_and_maxpool()
    part4_plain_vs_resnet_gradient_flow()
    print("\n" + "=" * 72)
    print("  [ALL PASSED] Lab 04 全部 4 项验证 100% 通过！")
    print("=" * 72)
