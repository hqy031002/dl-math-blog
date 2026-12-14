# -*- coding: utf-8 -*-
"""
将全课程 49 篇 Markdown 讲义与公式手册编译为 100% 离线可用的亮色技术专栏网页站 (docs_html/)，
同时生成：
1. 17 份纯 NumPy 实验脚本的高亮在线源码阅读页 (docs_html/labs/*.html + docs_html/labs/index.html)
2. 独立网页版在线练习中心 (docs_html/exercises.html，含 30 题互动自测与分章实验任务清单)
3. 根目录技术专栏门户 (index.html)

离线公式引擎使用本地 assets/vendor/katex/。
"""

import argparse
import html
import json
import os
import re
import shutil
from pathlib import Path
import markdown
from pygments import highlight
from pygments.lexers import get_lexer_by_name, PythonLexer, TextLexer
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parent.parent
SITE_BASE = ROOT
DOCS_OUT = ROOT / "docs_html"
OUT_PREFIX = "docs_html/"
ONLINE_MODE = False
BASE_URL = "/dl-math-blog/"

# 在线版英文短路径映射（全部纯 ASCII，不改本地 docs/ 原文件名）
ONLINE_SLUGS = {
    "README.md": "overview.html",
    "docs/深度学习公式与推导速查圣经.md": "articles/formula-reference.html",
    "docs/00_数学直觉与前置准备/00_0_大一数学翻译官_高级数学符号拆解与基础语言推理.md": "articles/00-0-math-symbols.html",
    "docs/00_数学直觉与前置准备/00_1_微积分与链式法则_从斜率到梯度.md": "articles/00-1-calculus-gradient.html",
    "docs/00_数学直觉与前置准备/00_2_线性代数与矩阵几何_空间变换的眼光.md": "articles/00-2-linear-algebra-geometry.html",
    "docs/00_数学直觉与前置准备/00_3_概率统计与信息论_似然与交叉熵的本质.md": "articles/00-3-probability-cross-entropy.html",
    "docs/00_数学直觉与前置准备/00_4_矩阵求导速通手册_神经网络专用的雅可比与布局规则.md": "articles/00-4-matrix-calculus.html",
    "docs/01_回归分类与泛化基石/01_1_线性回归与梯度下降_解析解与一步步手算.md": "articles/01-1-linear-regression-gd.html",
    "docs/01_回归分类与泛化基石/01_2_逻辑回归与交叉熵_从概率到分类边界.md": "articles/01-2-logistic-regression-bce.html",
    "docs/01_回归分类与泛化基石/01_3_欠拟合过拟合与正则化_L1L2几何直觉与泛化评估.md": "articles/01-3-overfitting-regularization.html",
    "docs/01_回归分类与泛化基石/01_4_特征工程与数据预处理_归一化_标准化与类别编码的数学理由.md": "articles/01-4-feature-engineering.html",
    "docs/02_神经网络与反向传播/02_1_感知机与多层网络_异或难题与空间折叠直觉.md": "articles/02-1-perceptron-mlp-xor.html",
    "docs/02_神经网络与反向传播/02_2_激活函数全景_为什么网络必须是非线性的.md": "articles/02-2-activation-functions.html",
    "docs/02_神经网络与反向传播/02_3_反向传播算法_大一微积分彻底吃透BP与数字手算.md": "articles/02-3-backpropagation.html",
    "docs/02_神经网络与反向传播/02_4_自动微分引擎原理_像PyTorch一样手写微型Autograd.md": "articles/02-4-micro-autograd.html",
    "docs/03_深度训练优化与工程艺术/03_1_优化器进化史_SGD_Momentum_RMSProp到Adam偏差修正.md": "articles/03-1-optimizers-sgd-adamw.html",
    "docs/03_深度训练优化与工程艺术/03_2_梯度消失与归一化_Xavier_Kaiming初始化与BN_LN对比.md": "articles/03-2-init-and-normalization.html",
    "docs/03_深度训练优化与工程艺术/03_3_Dropout与权重衰减_深度网络如何防止死记硬背.md": "articles/03-3-dropout-weight-decay.html",
    "docs/03_深度训练优化与工程艺术/03_4_学习率调度与训练诊断_Warmup_余弦退火与看Loss曲线排错指南.md": "articles/03-4-lr-schedule-diagnostics.html",
    "docs/04_卷积神经网络CNN/04_1_卷积的直觉与数学_局部连接_权值共享与感受野.md": "articles/04-1-convolution-receptive-field.html",
    "docs/04_卷积神经网络CNN/04_2_经典架构与ResNet残差革命_为什么加个x就能训练上百层.md": "articles/04-2-cnn-architectures-resnet.html",
    "docs/04_卷积神经网络CNN/04_3_卷积反向传播与现代视觉_转置卷积_深度可分离卷积与ViT初探.md": "articles/04-3-conv-backprop-vit.html",
    "docs/05_循环神经网络RNN与LSTM/05_1_词向量与RNN_让神经网络拥有时间记忆与BPTT瓶颈.md": "articles/05-1-embeddings-rnn-bptt.html",
    "docs/05_循环神经网络RNN与LSTM/05_2_LSTM与GRU_用门控打造长期记忆高速公路.md": "articles/05-2-lstm-gru.html",
    "docs/05_循环神经网络RNN与LSTM/05_3_Seq2Seq编码器解码器与注意力诞生_从机器翻译到束搜索BeamSearch.md": "articles/05-3-seq2seq-attention-beam.html",
    "docs/06_注意力机制与Transformer/06_1_自注意力机制_QKV直觉与除以根号dk的概率方差证明.md": "articles/06-1-self-attention-qkv.html",
    "docs/06_注意力机制与Transformer/06_2_多头注意力与位置编码_Transformer完整解剖与因果掩码.md": "articles/06-2-multihead-pos-causal.html",
    "docs/06_注意力机制与Transformer/06_3_现代Transformer架构演进_RMSNorm_SwiGLU_RoPE旋转位置编码与GQA.md": "articles/06-3-modern-transformer-rope-gqa.html",
    "docs/07_大模型LLM与扩散生成模型/07_1_大语言模型原理_BPE分词_自回归预训练_采样温度与KVCache.md": "articles/07-1-llm-bpe-sampling-kvcache.html",
    "docs/07_大模型LLM与扩散生成模型/07_2_大模型对齐之路_从SFT指令微调到RLHF与DPO直觉.md": "articles/07-2-alignment-sft-lora-dpo.html",
    "docs/07_大模型LLM与扩散生成模型/07_3_扩散生成模型入门_从加噪破坏到一步步去噪创造图像.md": "articles/07-3-diffusion-ddpm.html",
    "docs/07_大模型LLM与扩散生成模型/07_4_大模型推理与系统专题_ScalingLaws_MoE混合专家与RAG_Agent直觉.md": "articles/07-4-scaling-moe-quant-rag.html",
    "docs/08_深度学习工程实战与专题进阶/08_1_梯度检查与数值稳定性_LogSumExp技巧_混合精度与显存账本.md": "articles/08-1-numerical-stability-memory.html",
    "docs/08_深度学习工程实战与专题进阶/08_2_端到端全流程实战蓝图_从零手写微型GPT与深度学习自查清单.md": "articles/08-2-mini-gpt-blueprint.html",
    "docs/09_无监督学习与表征学习/09_1_主成分分析PCA_方差最大化与特征值分解的几何魔法.md": "articles/09-1-pca-eigen-svd.html",
    "docs/09_无监督学习与表征学习/09_2_KMeans与高斯混合模型GMM_从硬聚类到EM算法直觉推导.md": "articles/09-2-kmeans-gmm-em.html",
    "docs/09_无监督学习与表征学习/09_3_变分自编码器VAE与重参数化技巧_把潜空间变成连续画布.md": "articles/09-3-vae-elbo-reparam.html",
    "docs/09_无监督学习与表征学习/09_4_对比学习与CLIP多模态_让图像和文字在同一个向量空间相遇.md": "articles/09-4-contrastive-clip.html",
    "docs/10_生成对抗网络GAN与流匹配/10_1_生成对抗网络GAN_极小极大博弈与JS散度等价证明.md": "articles/10-1-gan-minimax-jsd.html",
    "docs/10_生成对抗网络GAN与流匹配/10_2_GAN训练病灶与WGAN_梯度消失_模式坍塌与推土机距离直觉.md": "articles/10-2-wgan-spectral-norm.html",
    "docs/10_生成对抗网络GAN与流匹配/10_3_从DDPM到FlowMatching流匹配_新一代文生图SD3与Flux的数学革命.md": "articles/10-3-flow-matching.html",
    "docs/11_强化学习与推理模型/11_1_马尔可夫决策过程MDP与贝尔曼方程_用递归思想规划未来.md": "articles/11-1-mdp-bellman.html",
    "docs/11_强化学习与推理模型/11_2_Q学习与深度Q网络DQN_经验回放与目标网络的稳定魔法.md": "articles/11-2-qlearning-dqn.html",
    "docs/11_强化学习与推理模型/11_3_策略梯度REINFORCE到PPO与GRPO_推理大模型如何学会自己思考.md": "articles/11-3-policy-gradient-ppo-grpo.html",
    "docs/12_图神经网络与AI前沿拓展/12_1_图神经网络GNN与消息传递_当数据不再是网格或序列.md": "articles/12-1-gnn-gcn-message-passing.html",
    "docs/12_图神经网络与AI前沿拓展/12_2_图注意力网络GAT与过平滑问题_社交网络与分子预测实战直觉.md": "articles/12-2-gat-oversmoothing.html",
    "docs/12_图神经网络与AI前沿拓展/12_3_模型压缩与高效部署_知识蒸馏_剪枝与FlashAttention内存墙直觉.md": "articles/12-3-distillation-flash-attention.html",
    "docs/12_图神经网络与AI前沿拓展/12_4_本科生科研与面试高频100问速查宝典.md": "articles/12-4-interview-qa-60.html",
    "docs/13_AI辅助编程与科学调参实战/13_1_用AI高效辅助深度学习编程_从数学公式到PyTorch代码的协作心法.md": "articles/13-1-ai-assisted-coding.html",
    "docs/13_AI辅助编程与科学调参实战/13_2_AI辅助科学调参实战_消融实验_超参搜索与日志诊断Prompt模板库.md": "articles/13-2-scientific-tuning-prompts.html",
}

# 全课程 14 大模块 + 49 篇目录顺序（严格保留 src_rel 磁盘路径不动）
CHAPTER_GROUPS = [
    ("总览与速查", [
        ("专栏总览与学习路线", "README.md"),
        ("深度学习公式与推导速查手册", "docs/深度学习公式与推导速查圣经.md"),
    ]),
    ("第 00 章 · 数学直觉与前置准备", [
        ("00.0 常见高级数学符号拆解", "docs/00_数学直觉与前置准备/00_0_大一数学翻译官_高级数学符号拆解与基础语言推理.md"),
        ("00.1 微积分与链式法则：从斜率到梯度", "docs/00_数学直觉与前置准备/00_1_微积分与链式法则_从斜率到梯度.md"),
        ("00.2 线性代数与矩阵几何：空间变换", "docs/00_数学直觉与前置准备/00_2_线性代数与矩阵几何_空间变换的眼光.md"),
        ("00.3 概率统计与信息论：似然与交叉熵", "docs/00_数学直觉与前置准备/00_3_概率统计与信息论_似然与交叉熵的本质.md"),
        ("00.4 矩阵求导速通手册：雅可比与布局", "docs/00_数学直觉与前置准备/00_4_矩阵求导速通手册_神经网络专用的雅可比与布局规则.md"),
    ]),
    ("第 01 章 · 回归、分类与泛化基石", [
        ("01.1 线性回归与梯度下降手算", "docs/01_回归分类与泛化基石/01_1_线性回归与梯度下降_解析解与一步步手算.md"),
        ("01.2 逻辑回归与交叉熵分类边界", "docs/01_回归分类与泛化基石/01_2_逻辑回归与交叉熵_从概率到分类边界.md"),
        ("01.3 欠拟合、过拟合与 L1/L2 正则化", "docs/01_回归分类与泛化基石/01_3_欠拟合过拟合与正则化_L1L2几何直觉与泛化评估.md"),
        ("01.4 特征工程、标准化与类别编码", "docs/01_回归分类与泛化基石/01_4_特征工程与数据预处理_归一化_标准化与类别编码的数学理由.md"),
    ]),
    ("第 02 章 · 神经网络核心与反向传播", [
        ("02.1 感知机与多层网络：XOR 空间折叠", "docs/02_神经网络与反向传播/02_1_感知机与多层网络_异或难题与空间折叠直觉.md"),
        ("02.2 激活函数全景对比：非线性机制", "docs/02_神经网络与反向传播/02_2_激活函数全景_为什么网络必须是非线性的.md"),
        ("02.3 反向传播算法与全数字手算", "docs/02_神经网络与反向传播/02_3_反向传播算法_大一微积分彻底吃透BP与数字手算.md"),
        ("02.4 自动微分引擎原理：微型 Autograd", "docs/02_神经网络与反向传播/02_4_自动微分引擎原理_像PyTorch一样手写微型Autograd.md"),
    ]),
    ("第 03 章 · 深度训练优化与工程技巧", [
        ("03.1 优化器演进：SGD 到 AdamW", "docs/03_深度训练优化与工程艺术/03_1_优化器进化史_SGD_Momentum_RMSProp到Adam偏差修正.md"),
        ("03.2 梯度消失、初始化与 BN / LN", "docs/03_深度训练优化与工程艺术/03_2_梯度消失与归一化_Xavier_Kaiming初始化与BN_LN对比.md"),
        ("03.3 Dropout 与权重衰减正则化", "docs/03_深度训练优化与工程艺术/03_3_Dropout与权重衰减_深度网络如何防止死记硬背.md"),
        ("03.4 学习率调度与 Loss 曲线诊断", "docs/03_深度训练优化与工程艺术/03_4_学习率调度与训练诊断_Warmup_余弦退火与看Loss曲线排错指南.md"),
    ]),
    ("第 04 章 · 卷积神经网络 CNN 与 ViT", [
        ("04.1 卷积直觉、输出尺寸与感受野", "docs/04_卷积神经网络CNN/04_1_卷积的直觉与数学_局部连接_权值共享与感受野.md"),
        ("04.2 经典架构与 ResNet 残差网络", "docs/04_卷积神经网络CNN/04_2_经典架构与ResNet残差革命_为什么加个x就能训练上百层.md"),
        ("04.3 卷积反向传播与视觉 ViT", "docs/04_卷积神经网络CNN/04_3_卷积反向传播与现代视觉_转置卷积_深度可分离卷积与ViT初探.md"),
    ]),
    ("第 05 章 · 循环神经网络与序列建模", [
        ("05.1 词向量、RNN 与 BPTT 瓶颈", "docs/05_循环神经网络RNN与LSTM/05_1_词向量与RNN_让神经网络拥有时间记忆与BPTT瓶颈.md"),
        ("05.2 LSTM 与 GRU 门控机制", "docs/05_循环神经网络RNN与LSTM/05_2_LSTM与GRU_用门控打造长期记忆高速公路.md"),
        ("05.3 Seq2Seq、注意力与 Beam Search", "docs/05_循环神经网络RNN与LSTM/05_3_Seq2Seq编码器解码器与注意力诞生_从机器翻译到束搜索BeamSearch.md"),
    ]),
    ("第 06 章 · 注意力机制与 Transformer", [
        ("06.1 自注意力 QKV 与除以 √d_k 证明", "docs/06_注意力机制与Transformer/06_1_自注意力机制_QKV直觉与除以根号dk的概率方差证明.md"),
        ("06.2 多头注意力、位置编码与因果掩码", "docs/06_注意力机制与Transformer/06_2_多头注意力与位置编码_Transformer完整解剖与因果掩码.md"),
        ("06.3 现代 Transformer：RoPE 与 GQA", "docs/06_注意力机制与Transformer/06_3_现代Transformer架构演进_RMSNorm_SwiGLU_RoPE旋转位置编码与GQA.md"),
    ]),
    ("第 07 章 · 大语言模型与扩散生成", [
        ("07.1 LLM 原理：BPE、采样与 KV Cache", "docs/07_大模型LLM与扩散生成模型/07_1_大语言模型原理_BPE分词_自回归预训练_采样温度与KVCache.md"),
        ("07.2 大模型对齐：SFT / LoRA / RLHF / DPO", "docs/07_大模型LLM与扩散生成模型/07_2_大模型对齐之路_从SFT指令微调到RLHF与DPO直觉.md"),
        ("07.3 扩散生成模型入门（DDPM）", "docs/07_大模型LLM与扩散生成模型/07_3_扩散生成模型入门_从加噪破坏到一步步去噪创造图像.md"),
        ("07.4 Scaling Laws、MoE、量化与 RAG", "docs/07_大模型LLM与扩散生成模型/07_4_大模型推理与系统专题_ScalingLaws_MoE混合专家与RAG_Agent直觉.md"),
    ]),
    ("第 08 章 · 工程实战与专题进阶", [
        ("08.1 数值稳定、LogSumExp 与显存账本", "docs/08_深度学习工程实战与专题进阶/08_1_梯度检查与数值稳定性_LogSumExp技巧_混合精度与显存账本.md"),
        ("08.2 端到端手写 Mini-GPT 蓝图", "docs/08_深度学习工程实战与专题进阶/08_2_端到端全流程实战蓝图_从零手写微型GPT与深度学习自查清单.md"),
    ]),
    ("第 09 章 · 无监督学习与表征学习", [
        ("09.1 主成分分析（PCA）原理与推导", "docs/09_无监督学习与表征学习/09_1_主成分分析PCA_方差最大化与特征值分解的几何魔法.md"),
        ("09.2 K-Means、GMM 与 EM 算法推导", "docs/09_无监督学习与表征学习/09_2_KMeans与高斯混合模型GMM_从硬聚类到EM算法直觉推导.md"),
        ("09.3 变分自编码器 VAE 与重参数化", "docs/09_无监督学习与表征学习/09_3_变分自编码器VAE与重参数化技巧_把潜空间变成连续画布.md"),
        ("09.4 对比学习与 CLIP 多模态对齐", "docs/09_无监督学习与表征学习/09_4_对比学习与CLIP多模态_让图像和文字在同一个向量空间相遇.md"),
    ]),
    ("第 10 章 · 生成对抗网络与流匹配", [
        ("10.1 GAN 极小极大博弈与 JS 散度证明", "docs/10_生成对抗网络GAN与流匹配/10_1_生成对抗网络GAN_极小极大博弈与JS散度等价证明.md"),
        ("10.2 GAN 训练病灶与 WGAN 推土机距离", "docs/10_生成对抗网络GAN与流匹配/10_2_GAN训练病灶与WGAN_梯度消失_模式坍塌与推土机距离直觉.md"),
        ("10.3 Flow Matching 流匹配原理推导", "docs/10_生成对抗网络GAN与流匹配/10_3_从DDPM到FlowMatching流匹配_新一代文生图SD3与Flux的数学革命.md"),
    ]),
    ("第 11 章 · 强化学习与推理大模型", [
        ("11.1 MDP 与贝尔曼方程递归规划", "docs/11_强化学习与推理模型/11_1_马尔可夫决策过程MDP与贝尔曼方程_用递归思想规划未来.md"),
        ("11.2 Q-Learning 与 DQN 稳定训练机制", "docs/11_强化学习与推理模型/11_2_Q学习与深度Q网络DQN_经验回放与目标网络的稳定魔法.md"),
        ("11.3 REINFORCE、PPO 与 DeepSeek GRPO", "docs/11_强化学习与推理模型/11_3_策略梯度REINFORCE到PPO与GRPO_推理大模型如何学会自己思考.md"),
    ]),
    ("第 12 章 · 图网络、系统效率与高频问题", [
        ("12.1 图神经网络 GCN 与消息传递", "docs/12_图神经网络与AI前沿拓展/12_1_图神经网络GNN与消息传递_当数据不再是网格或序列.md"),
        ("12.2 GAT 图注意力与深层过平滑", "docs/12_图神经网络与AI前沿拓展/12_2_图注意力网络GAT与过平滑问题_社交网络与分子预测实战直觉.md"),
        ("12.3 知识蒸馏、剪枝与 FlashAttention", "docs/12_图神经网络与AI前沿拓展/12_3_模型压缩与高效部署_知识蒸馏_剪枝与FlashAttention内存墙直觉.md"),
        ("12.4 科研与面试高频问题 60 问", "docs/12_图神经网络与AI前沿拓展/12_4_本科生科研与面试高频100问速查宝典.md"),
    ]),
    ("第 13 章 · AI 辅助编程与科学调参", [
        ("13.1 用 AI 高效辅助深度学习编程", "docs/13_AI辅助编程与科学调参实战/13_1_用AI高效辅助深度学习编程_从数学公式到PyTorch代码的协作心法.md"),
        ("13.2 AI 辅助科学调参与 Prompt 模板", "docs/13_AI辅助编程与科学调参实战/13_2_AI辅助科学调参实战_消融实验_超参搜索与日志诊断Prompt模板库.md"),
    ]),
]

# 17 份纯 NumPy 实验脚本元数据
LAB_META = [
    {
        "stem": "lab00_math_verify",
        "file_rel": "code_labs/lab00_math_verify.py",
        "chapter": "第 00 章 · 数学前置",
        "title": "微积分数值梯度检查、线性变换与 Softmax 雅可比验证",
        "summary": "复现二元梯度下降手算、中心差分数值梯度检查、矩阵变换、信息论熵与 KL 散度、以及雅可比维度对齐。",
        "doc_rel": "docs/00_数学直觉与前置准备/00_1_微积分与链式法则_从斜率到梯度.md",
    },
    {
        "stem": "lab01_regression_classification",
        "file_rel": "code_labs/lab01_regression_classification.py",
        "chapter": "第 01 章 · 回归与分类",
        "title": "线性回归正规方程、逻辑回归与 L2 正则化对比",
        "summary": "手写闭式正规方程与梯度下降求解线性回归，实现 Sigmoid + 二元交叉熵分类及多项式过拟合惩罚。",
        "doc_rel": "docs/01_回归分类与泛化基石/01_1_线性回归与梯度下降_解析解与一步步手算.md",
    },
    {
        "stem": "lab02_mlp_backprop_xor",
        "file_rel": "code_labs/lab02_mlp_backprop_xor.py",
        "chapter": "第 02 章 · MLP 与反传",
        "title": "纯 NumPy 手写两层 MLP 求解 XOR 与逐层梯度验证",
        "summary": "从零实现前向传播、链式法则反向传播与权重更新，直观验证隐藏层如何解决线性不可分 XOR 问题。",
        "doc_rel": "docs/02_神经网络与反向传播/02_3_反向传播算法_大一微积分彻底吃透BP与数字手算.md",
    },
    {
        "stem": "lab02b_micrograd_autograd",
        "file_rel": "code_labs/lab02b_micrograd_autograd.py",
        "chapter": "第 02 章 · 自动微分",
        "title": "微型标量级自动微分引擎 (Value 类与 DAG 拓扑反传)",
        "summary": "从零编写支持加乘幂激活的标量计算图节点 Value，实现逆拓扑排序自动累加分支梯度。",
        "doc_rel": "docs/02_神经网络与反向传播/02_4_自动微分引擎原理_像PyTorch一样手写微型Autograd.md",
    },
    {
        "stem": "lab03_optimizers_bn_dropout",
        "file_rel": "code_labs/lab03_optimizers_bn_dropout.py",
        "chapter": "第 03 章 · 优化与归一化",
        "title": "SGD/Momentum/RMSProp/AdamW 对比、BatchNorm 与 Inverted Dropout",
        "summary": "对比四大优化器在病态曲面上的收敛速度，手写前向与反向 BatchNorm 及训练/推理一致的 Dropout。",
        "doc_rel": "docs/03_深度训练优化与工程艺术/03_1_优化器进化史_SGD_Momentum_RMSProp到Adam偏差修正.md",
    },
    {
        "stem": "lab04_cnn_conv_resnet",
        "file_rel": "code_labs/lab04_cnn_conv_resnet.py",
        "chapter": "第 04 章 · 卷积网络",
        "title": "二维卷积、Sobel 边缘提取、MaxPool 与 ResNet 残差梯度检验",
        "summary": "手写多层卷积前向与转置核梯度反传，验证残差恒等映射对深层梯度范数的保持效果。",
        "doc_rel": "docs/04_卷积神经网络CNN/04_1_卷积的直觉与数学_局部连接_权值共享与感受野.md",
    },
    {
        "stem": "lab05_rnn_lstm_from_scratch",
        "file_rel": "code_labs/lab05_rnn_lstm_from_scratch.py",
        "chapter": "第 05 章 · 序列模型",
        "title": "纯 NumPy 手写 RNN / LSTM 与 30 步长程梯度保持实验",
        "summary": "完整实现随时间反向传播 (BPTT)，实测对比普通 RNN 的梯度指数消失与 LSTM 细胞状态门控保留。",
        "doc_rel": "docs/05_循环神经网络RNN与LSTM/05_2_LSTM与GRU_用门控打造长期记忆高速公路.md",
    },
    {
        "stem": "lab06_transformer_attention",
        "file_rel": "code_labs/lab06_transformer_attention.py",
        "chapter": "第 06 章 · Transformer",
        "title": "缩放点积注意力、因果掩码、多头拆头与正弦位置编码",
        "summary": "验证 QK^T / sqrt(d_k) 方差稳定性，实现多头注意力维度重排及防未来泄露的下三角因果掩码。",
        "doc_rel": "docs/06_注意力机制与Transformer/06_1_自注意力机制_QKV直觉与除以根号dk的概率方差证明.md",
    },
    {
        "stem": "lab06b_modern_transformer_rope_gqa",
        "file_rel": "code_labs/lab06b_modern_transformer_rope_gqa.py",
        "chapter": "第 06 章 · 现代架构",
        "title": "RMSNorm、SwiGLU、RoPE 旋转位置编码与 GQA 分组查询注意力",
        "summary": "复现主流开源大模型的四大核心组件，验证 RoPE 仅依赖相对位置 m-n 的正交旋转恒等式。",
        "doc_rel": "docs/06_注意力机制与Transformer/06_3_现代Transformer架构演进_RMSNorm_SwiGLU_RoPE旋转位置编码与GQA.md",
    },
    {
        "stem": "lab07_llm_sampling_diffusion",
        "file_rel": "code_labs/lab07_llm_sampling_diffusion.py",
        "chapter": "第 07 章 · LLM 与扩散模型",
        "title": "BPE 分词、Temperature/Top-P 解码与 DDPM 噪声调度",
        "summary": "实现字节对编码合并逻辑、大语言模型采样解码策略及 DDPM 一维/二维闭式加噪与去噪过程。",
        "doc_rel": "docs/07_大模型LLM与扩散生成模型/07_1_大语言模型原理_BPE分词_自回归预训练_采样温度与KVCache.md",
    },
    {
        "stem": "lab08_mini_gpt_from_scratch",
        "file_rel": "code_labs/lab08_mini_gpt_from_scratch.py",
        "chapter": "第 08 章 · 工程实战",
        "title": "端到端纯 NumPy 字符级 Mini-GPT 训练与 LogSumExp 稳定交叉熵",
        "summary": "组装 Embedding、RoPE/注意力、FFN 与数值稳定交叉熵，完成可运行的小规模语言模型训练闭环。",
        "doc_rel": "docs/08_深度学习工程实战与专题进阶/08_2_端到端全流程实战蓝图_从零手写微型GPT与深度学习自查清单.md",
    },
    {
        "stem": "lab09_pca_kmeans_vae_clip",
        "file_rel": "code_labs/lab09_pca_kmeans_vae_clip.py",
        "chapter": "第 09 章 · 无监督与表征",
        "title": "PCA 勾股守恒、GMM-EM 单调性、VAE 重参数化梯度与 InfoNCE",
        "summary": "验证方差+重构MSE=总方差恒等式，实现 EM 迭代推演、VAE 重参数化梯度验证及对比学习温度缩放。",
        "doc_rel": "docs/09_无监督学习与表征学习/09_1_主成分分析PCA_方差最大化与特征值分解的几何魔法.md",
    },
    {
        "stem": "lab10_gan_flow_matching",
        "file_rel": "code_labs/lab10_gan_flow_matching.py",
        "chapter": "第 10 章 · GAN 与流匹配",
        "title": "GAN 最优判别器、Wasserstein-1 对比、幂迭代谱归一化与 Flow Matching",
        "summary": "数值验证非重叠支撑集下 JSD 饱和与 W1 梯度线性性，实现直线流匹配 ODE 少步采样对比。",
        "doc_rel": "docs/10_生成对抗网络GAN与流匹配/10_3_从DDPM到FlowMatching流匹配_新一代文生图SD3与Flux的数学革命.md",
    },
    {
        "stem": "lab11_mdp_qlearning_grpo",
        "file_rel": "code_labs/lab11_mdp_qlearning_grpo.py",
        "chapter": "第 11 章 · 强化学习与 GRPO",
        "title": "4x4 网格价值迭代、Q-Learning、PPO Clip 与 DeepSeek GRPO 组优势",
        "summary": "手写贝尔曼压缩映射求解最优价值，对比无模型 TD 学习、PPO 信任域截断与组相对优势 Z-Score。",
        "doc_rel": "docs/11_强化学习与推理模型/11_3_策略梯度REINFORCE到PPO与GRPO_推理大模型如何学会自己思考.md",
    },
    {
        "stem": "lab12_gcn_distill_flashattn",
        "file_rel": "code_labs/lab12_gcn_distill_flashattn.py",
        "chapter": "第 12 章 · GNN 与高效注意力",
        "title": "GCN 对称归一化、GAT 动态权重、知识蒸馏与分块 Online Softmax",
        "summary": "验证图过平滑余弦收敛现象、蒸馏温度平方梯度补偿，以及 FlashAttention 分块 Online Softmax 等价性。",
        "doc_rel": "docs/12_图神经网络与AI前沿拓展/12_3_模型压缩与高效部署_知识蒸馏_剪枝与FlashAttention内存墙直觉.md",
    },
    {
        "stem": "lab13_full_course_exam_checker",
        "file_rel": "code_labs/lab13_full_course_exam_checker.py",
        "chapter": "全书总复盘 · 15 定理",
        "title": "覆盖全 13 章核心数学性质与梯度恒等式的自动化校验脚本",
        "summary": "汇总全书 15 个核心数学定理与恒等式，运行自动化断言检查数值精确性。",
        "doc_rel": "docs/深度学习公式与推导速查圣经.md",
    },
    {
        "stem": "lab14_ai_prompt_tuning_lab",
        "file_rel": "code_labs/lab14_ai_prompt_tuning_lab.py",
        "chapter": "第 13 章 · AI 协作与调参",
        "title": "静默 Bug 对照排查、超参调度与科学调参对比实验",
        "summary": "复现双重 Softmax、广播错位等静默故障修复对比，并演示 Warmup + Cosine 学习率调度与搜索实验。",
        "doc_rel": "docs/13_AI辅助编程与科学调参实战/13_1_用AI高效辅助深度学习编程_从数学公式到PyTorch代码的协作心法.md",
    },
]

# 35 个常见数学符号速查数据（去 AI 味、平实原理风格）
SYMBOL_GLOSSARY = [
    {"sym": "∇f", "latex": r"\nabla_\theta f(\theta)", "keys": [r"\nabla", "nabla", "梯度"], "name": "梯度算子 Nabla",
     "basic": "将多元函数对所有参数的偏导数按顺序排成一个列向量：[∂f/∂w₁, ∂f/∂w₂, ...]ᵀ。",
     "reason": "由方向导数公式 ∇f·u = ||∇f||cosθ，方向向量与梯度同向时上升最快，因此 -∇f 为局部下降最快方向。",
     "example": "L = w₁² + 3w₂² 在 (2, 1) 处：∂L/∂w₁=4，∂L/∂w₂=6 ⇒ ∇L = [4, 6]ᵀ。"},
    {"sym": "∂ / d", "latex": r"\frac{\partial \mathcal{L}}{\partial w},\; \frac{\mathrm{d}\mathcal{L}}{\mathrm{d}x}", "keys": [r"\partial", "偏导"], "name": "偏导与全导",
     "basic": "∂ 表示其余变量保持常数、仅对当前变量求导；d 表示汇总直接路径与间接路径的总变化率。",
     "reason": "多元链式法则计算规则：单条路径上的偏导依次相乘，多条并行分支的导数结果相加。",
     "example": "y₁=2x, y₂=x², L=y₁+3y₂ ⇒ dL/dx = 1×2 + 3×(2x) = 2+6x。"},
    {"sym": "argmin / argmax", "latex": r"\arg\min_w f(w)", "keys": [r"\arg\min", r"\arg\max", "argmin", "argmax"], "name": "取极值位置算子",
     "basic": "min 求最小函数值，argmin 求取得该最小值时的参数坐标 w*。",
     "reason": "令梯度 ∇f(w)=0 求驻点，再结合二阶条件确认最优参数位置 w*。",
     "example": "f(x)=(x-3)²+5：min f(x)=5，而 argmin f(x)=3。"},
    {"sym": "s.t. / 拉格朗日", "latex": r"\mathcal{L}(u,\lambda)=u^\top S u - \lambda(u^\top u - 1)", "keys": [r"\text{s.t.}", "拉格朗日", r"\lambda"], "name": "带约束拉格朗日乘数法",
     "basic": "s.t. 表示受限于某等式条件；通过引入乘子 λ 将等式约束合并进目标函数一并求导。",
     "reason": "在受限极值点处，目标函数梯度与约束曲面法线方向共线，即 ∇f = λ∇g。",
     "example": "最大化 u₁+u₂ 且 u₁²+u₂²=1 ⇒ 偏导为零得 u₁=u₂=√2/2。"},
    {"sym": "κ(H)", "latex": r"\kappa(H)=\frac{\lambda_{\max}}{\lambda_{\min}}", "keys": [r"\kappa", "条件数", "海森"], "name": "海森矩阵条件数",
     "basic": "损失曲面在各正交主轴方向上最大曲率与最小曲率的比值，衡量等高线椭圆的扁平程度。",
     "reason": "条件数 κ 越大，等高线越狭长，固定步长的一阶梯度下降越容易在陡峭方向震荡而缓方向推进缓慢。",
     "example": "L=0.08w₁²+2.2w₂² 两方向二阶导为 0.16 与 4.4，κ = 4.4/0.16 = 27.5。"},
    {"sym": "O(N²) / O(N)", "latex": r"O(N^2) \;\text{vs}\; O(N)", "keys": ["O(N", "复杂度"], "name": "渐近计算/显存复杂度",
     "basic": "衡量输入长度 N 放大后计算量或显存占用的增长量级（平方增长 vs 线性增长）。",
     "reason": "标准自注意力需构造 N×N 权重矩阵故显存为 O(N²)；分块 Online Softmax 不落盘完整矩阵故降至 O(N)。",
     "example": "N 从 1K 增至 10K，O(N²) 显存增 100 倍，O(N) 仅增 10 倍。"},
    {"sym": "dx/dt = v", "latex": r"\frac{\mathrm{d}x_t}{\mathrm{d}t}=v_\theta(x_t,t)", "keys": ["dx_t", "ODE", "Flow Matching"], "name": "常微分方程与速度场",
     "basic": "描述连续时间 t∈[0,1] 上样本状态 x_t 随时间演化的瞬时速度向量。",
     "reason": "定义线性插值路径 x_t=(1-t)x₀+tx₁，对 t 求导得常速度向量 x₁-x₀；推理阶段可用欧拉积分逐步前进。",
     "example": "x₀=0 到 x₁=10，速度恒为 10，取步长 Δt=0.5 走两步：0+5+5=10。"},
    {"sym": "∑ / ∏", "latex": r"\prod_{t=1}^T P_t \;\xrightarrow{\;\log\;}\; \sum_{t=1}^T \log P_t", "keys": [r"\prod", r"\sum"], "name": "连乘与连加转化",
     "basic": "∏ 表示连续乘积，∑ 表示连续求和。",
     "reason": "多项小于 1 的概率连乘易触发浮点下溢归零，取对数可将乘法转为稳定的加法。",
     "example": "0.1×0.1×0.1=0.001，取对数后变为 3×ln(0.1)。"},
    {"sym": "aᵀb / ⟨a,b⟩", "latex": r"\mathbf{a}^\top\mathbf{b} = \sum_i a_i b_i", "keys": [r"\langle", "点积", "内积"], "name": "向量点积 / 内积",
     "basic": "两个同维向量对应分量相乘后求和。",
     "reason": "满足 aᵀb = ||a||·||b||cosθ，单位化后即余弦相似度，是线性层与注意力的基础计算。",
     "example": "[2,-1,3]ᵀ[4,5,1] = 8 - 5 + 3 = 6。"},
    {"sym": "⊙", "latex": r"C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t", "keys": [r"\odot", "Hadamard"], "name": "Hadamard 逐元素乘",
     "basic": "相同形状数组按对应位置相乘（对应 NumPy 中的 `*` 而非 `@`）。",
     "reason": "结合取值为 0~1 的门控向量，可按特征维度独立控制信息保留或衰减比例。",
     "example": "[0.9, 0.0] ⊙ [5, 8] = [4.5, 0.0]。"},
    {"sym": "⊗ / ∥", "latex": r"\mathbf{u}\otimes\mathbf{v}=\mathbf{u}\mathbf{v}^\top,\quad [\mathbf{u}\parallel\mathbf{v}]", "keys": [r"\otimes", r"\parallel", "拼接"], "name": "外积与向量拼接",
     "basic": "⊗ 为列向量乘行向量生成二维矩阵；∥ 表示按指定维度拼接向量。",
     "reason": "全连接层权重梯度 ∂L/∂W = δ·aᵀ 属于外积形式，每个参数梯度等于输出端误差乘输入端激活。",
     "example": "[1,2]ᵀ⊗[3,4]=[[3,4],[6,8]]；[1,2]∥[3,4]=[1,2,3,4]。"},
    {"sym": "||x||₁ / ||x||₂", "latex": r"\lVert x\rVert_1=\sum|x_i|,\quad \lVert x\rVert_2=\sqrt{\sum x_i^2}", "keys": [r"\lVert", r"\|", "范数"], "name": "L1 与 L2 向量范数",
     "basic": "L1 为各分量绝对值之和；L2 为欧氏空间直线长度。",
     "reason": "L1 次梯度在非零处提供常数回拉利于产生稀疏零权重；L2 梯度正比于参数自身，整体等比例衰减权重。",
     "example": "w=[3,-4]：||w||₁=7，||w||₂=√(9+16)=5。"},
    {"sym": "A⁻¹ / det / diag", "latex": r"A^{-1},\;\det(A),\;\mathrm{diag}(v)", "keys": ["^{-1}", r"\det", r"\mathrm{diag}"], "name": "逆矩阵、行列式与对角阵",
     "basic": "A⁻¹ 表示逆变换；det(A) 度量体积缩放倍率；diag(v) 将向量放置在主对角线上。",
     "reason": "对角矩阵的逆矩阵或负二分之一次幂只需对对角线元素逐一运算即可。",
     "example": "diag(4,9)^{-1/2} = diag(1/2, 1/3) = [[0.5,0],[0,0.333]]。"},
    {"sym": "δ_ij", "latex": r"\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)", "keys": [r"\delta_{ij}", "Kronecker"], "name": "克罗内克 δ 符号",
     "basic": "条件示性记号：当 i == j 时取 1，当 i != j 时取 0。",
     "reason": "可将 Softmax 雅可比矩阵对角元素与非对角元素两种求导公式合并为单行表达式。",
     "example": "p=[0.7,0.3]：i=j=1 得 0.7×(1-0.7)=0.21；i=1,j=2 得 0.7×(0-0.3)=-0.21。"},
    {"sym": "I / I_d", "latex": r"\tilde{A} = A + I,\quad \epsilon \sim \mathcal{N}(0, I)", "keys": ["单位矩阵", r"\mathbf{I}"], "name": "单位矩阵 I",
     "basic": "主对角线为 1、其余元素为 0 的方阵。",
     "reason": "图矩阵加 I 等价于添加自环保留节点自身特征；正态协方差为 I 表示各分量独立且方差均为 1。",
     "example": "2×2 单位阵 [[1,0],[0,1]] 左乘任何二维列向量结果保持不变。"},
    {"sym": "~ (采样)", "latex": r"\epsilon \sim \mathcal{N}(0, 1)", "keys": [r"\sim", "采样"], "name": "分布服从与抽样",
     "basic": "表示左端随机变量服从右端概率分布，代码中对应调用对应分布的采样器。",
     "reason": "用于统一书写数据生成假设或随机噪声注入过程。",
     "example": "ε ~ N(0,1) 对应 NumPy 中的 np.random.randn()。"},
    {"sym": "E[·]", "latex": r"\mathbb{E}_{x\sim p}[f(x)] = \sum_x p(x)f(x)", "keys": [r"\mathbb{E}", "期望"], "name": "数学期望（加权平均）",
     "basic": "按概率分布对函数值加权平均；工程训练中用 mini-batch 样本均值作无偏估计。",
     "reason": "具有期望线性性 E[aX+bY] = aE[X]+bE[Y]，与变量是否独立无关。",
     "example": "均匀 6 面骰子期望为 (1+2+3+4+5+6)/6 = 3.5。"},
    {"sym": "Var(X)", "latex": r"\mathrm{Var}(aX+bY)=a^2\mathrm{Var}(X)+b^2\mathrm{Var}(Y)", "keys": [r"\mathrm{Var}", "方差"], "name": "方差与独立线性叠加",
     "basic": "度量随机变量偏离均值的平方离散程度；常数乘法对方差产生平方倍数缩放，独立变量方差直接相加。",
     "reason": "用于推导参数初始化尺度（Xavier/Kaiming）、注意力和缩放因子 √d_k 与扩散保方差条件。",
     "example": "64 个方差为 1 的独立乘积求和后方差为 64，标准差为 8。"},
    {"sym": "N(μ, σ²)", "latex": r"\mathcal{N}(\mu, \sigma^2)", "keys": [r"\mathcal{N}", "正态", "高斯"], "name": "正态（高斯）分布",
     "basic": "由均值 μ（中心位置）与方差 σ²（离散宽度）唯一确定的连续钟形分布。",
     "reason": "任意高斯随机变量均可由标准正态分布经平移缩放生成。",
     "example": "μ=10, σ=2，取 ε=-0.5，对应样本 10 + 2×(-0.5) = 9.0。"},
    {"sym": "Δ^{K-1}", "latex": r"p \in \Delta^{K-1}", "keys": [r"\Delta^{", "单纯形"], "name": "概率单纯形",
     "basic": "由 K 个非负实数构成且所有分量之和严格等于 1 的概率向量集合。",
     "reason": "和为 1 的约束消去 1 个自由度，因此 K 类概率向量位于 K-1 维单纯形空间中。",
     "example": "K=3 时，[0.2, 0.5, 0.3] 属于 Δ²。"},
    {"sym": "I[条件]", "latex": r"\mathbb{I}[\hat{y}=y]", "keys": [r"\mathbb{I}", "示性"], "name": "示性函数",
     "basic": "括号内命题成立取值为 1，否则取值为 0。",
     "reason": "便于将分类准确率统计或分段条件统一写作求和表达式。",
     "example": "I[3 == 3] = 1，I[3 == 5] = 0。"},
    {"sym": "H(P) / H(P,Q)", "latex": r"H(P,Q) = -\sum_i P(i)\log Q(i)", "keys": ["H(P", "交叉熵"], "name": "信息熵与交叉熵",
     "basic": "H(P) 为分布 P 的固有不确定度；H(P,Q) 为用预测分布 Q 编码真实分布 P 的平均编码长度。",
     "reason": "在 One-Hot 真实标签下交叉熵简化为正确类别预测概率的负对数 -log Q_y。",
     "example": "真类预测概率为 0.9 时，损失为 -ln(0.9)=0.105；预测 0.01 时升至 4.605。"},
    {"sym": "D_KL(P||Q)", "latex": r"D_{\mathrm{KL}}(P\Vert Q)=\sum_i P(i)\log\frac{P(i)}{Q(i)}=H(P,Q)-H(P)", "keys": ["D_{\\mathrm{KL}}", "D_KL", "KL"], "name": "KL 散度（相对熵）",
     "basic": "非负的分布差异度量，反映预测分布 Q 相对于真实分布 P 的额外信息损失。",
     "reason": "因真实数据信息熵 H(P) 为常数，在监督分类中最小化交叉熵严格等价于最小化 KL 散度。",
     "example": "当 P=Q 时，log(P/P)=0，KL 散度取得最小值 0。"},
    {"sym": "JSD(P||Q)", "latex": r"\mathrm{JSD}(P\Vert Q)=\frac{1}{2}D_{\mathrm{KL}}(P\Vert M)+\frac{1}{2}D_{\mathrm{KL}}(Q\Vert M)", "keys": ["JSD", "JS散度"], "name": "JS 散度（对称化散度）",
     "basic": "借助均值分布 M=(P+Q)/2 对 KL 散度做对称平均，值域有界（底数为 e 时处于 [0, ln 2]）。",
     "reason": "原始 GAN 的极小极大优化目标在最优判别器下可化简为 2·JSD(P_data||P_g) - ln 4。",
     "example": "当两分布支撑集完全不相交时，JSD 恒等于常数 ln 2，引发生成器梯度消失。"},
    {"sym": "W₁ / sup / Lip", "latex": r"W_1=\sup_{\lVert f\rVert_L\le 1}(\mathbb{E}_r[f]-\mathbb{E}_g[f])", "keys": ["W_1", r"\sup", "Lipschitz"], "name": "Wasserstein-1 距离与 1-Lipschitz",
     "basic": "sup 表示上确界；||f||_L ≤ 1 表示函数任意两点间的斜率绝对值上限不超过 1。",
     "reason": "限制判别器斜率后，即使真假样本分布无重叠，距离仍随间距线性增长并维持稳定梯度。",
     "example": "对于 x=0 与 x=5 两处单点分布，取 1-Lipschitz 函数 f(x)=x 可测得 W₁ = 5。"},
    {"sym": "ELBO", "latex": r"\log p(x)\ge \mathbb{E}_q[\log p(x|z)] - D_{\mathrm{KL}}(q(z|x)\Vert p(z))", "keys": ["ELBO"], "name": "证据下界（ELBO）",
     "basic": "直接计算对数边缘似然 log p(x) 不可行时，构建的可微优化下界目标。",
     "reason": "由重构期望对数似然项与潜变量先验匹配 KL 项组成，协同约束编码与生成。",
     "example": "在各向同性高斯假设下，后项 KL 鼓励编码器输出向 μ=0, σ=1 靠拢。"},
    {"sym": "z = μ + σ ⊙ ε", "latex": r"z = \mu + \sigma \odot \epsilon,\quad \epsilon\sim\mathcal{N}(0,I)", "keys": ["重参数", r"\epsilon"], "name": "重参数化技巧",
     "basic": "将不可导分布采样抽离为独立标准正态常量 ε 与可导仿射变换的组合。",
     "reason": "改造后偏导数 ∂z/∂μ = 1，∂z/∂σ = ε 明确存在，反向传播可顺利更新编码器参数。",
     "example": "若 μ=2, σ=0.5 且抽样得 ε=1.2，则 z = 2 + 0.5×1.2 = 2.6。"},
    {"sym": "ᾱ_t (alpha_bar)", "latex": r"\bar{\alpha}_t = \prod_{s=1}^t (1-\beta_s),\quad x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon", "keys": [r"\bar{\alpha}", "alpha_bar"], "name": "扩散累积信号保留系数",
     "basic": "表示 DDPM 从原图连续加噪至第 t 步后，原始信号的累积保留权重平方。",
     "reason": "利用高斯独立和的性质，无需循环迭代即可一步直接采样出任意时间步的带噪样本 x_t。",
     "example": "当 ᾱ_t=0.81 时，原图系数为 0.9，标准正态噪声系数为 √0.19 ≈ 0.436。"},
    {"sym": "V(s) / Q(s,a)", "latex": r"V^\pi(s)=\sum_a \pi(a|s)Q^\pi(s,a)", "keys": ["V^", "Q^", "贝尔曼"], "name": "状态价值与动作价值",
     "basic": "V(s) 为状态下按策略 π 行动的期望累积折扣回报；Q(s,a) 为先执行动作 a 再遵循 π 的期望回报。",
     "reason": "利用前后时间步期望递归关系导出贝尔曼方程，支撑动态规划与 TD 学习。",
     "example": "两动作价值分别为 2 与 8 且各以 0.5 概率选取，则状态价值 V = 0.5×2 + 0.5×8 = 5。"},
    {"sym": "∇log π", "latex": r"\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \log \pi_\theta", "keys": [r"\log \pi", r"\log\pi"], "name": "策略梯度对数导数技巧",
     "basic": "依据 (ln f)' = f'/f 整理得到的梯度改写恒等式。",
     "reason": "改写后可将梯度写成关于动作轨迹分布的期望形式，消除不可微离散采样与未知转移概率的影响。",
     "example": "高回报动作提高对数概率梯度权重，低回报动作降低对应选择概率。"},
    {"sym": "clip(r, 1-ε, 1+ε)", "latex": r"\mathrm{clip}(r_t, 1-\epsilon, 1+\epsilon)", "keys": [r"\mathrm{clip}", "clip("], "name": "PPO 比率截断区间",
     "basic": "将新旧策略概率比 r_t 限制在 [1-ε, 1+ε] 区间内，超过边界的部分梯度置零。",
     "reason": "抑制单步梯度更新幅度过大破坏策略稳定性，保障信任域内的单调改善趋势。",
     "example": "ε=0.2 时，clip(1.65, 0.8, 1.2) = 1.2；clip(0.5, 0.8, 1.2) = 0.8。"},
    {"sym": "D⁻¹/² A D⁻¹/²", "latex": r"\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}", "keys": [r"\tilde{D}", r"\tilde{A}"], "name": "图对称归一化矩阵",
     "basic": "将节点 i 与 j 之间的邻接消息按两端度数几何平均 1 / √(d_i · d_j) 缩放。",
     "reason": "同时限制接收端与发送端的度数放大效应，抑制高连接度节点主导特征数值范围。",
     "example": "若两端含自环度数分别为 4 和 9，对应边聚合权重为 1/√(4×9) = 1/6。"},
    {"sym": "QKᵀ / √d_k", "latex": r"\mathrm{Softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V", "keys": ["QK", "d_k", "Softmax"], "name": "缩放点积注意力",
     "basic": "先计算 Q 与 K 转置的相似度打分，除以 √d_k 后按行做 Softmax 归一化再乘以 V。",
     "reason": "单位方差向量做 d_k 维内积的方差为 d_k，除以 √d_k 可使打分方差重回 1，避免 Softmax 饱和。",
     "example": "当注意力头维度 d_k=64 时，内积得分统一除以 8。"},
    {"sym": "R(mθ)", "latex": r"R(m\theta)^\top R(n\theta)=R((n-m)\theta)", "keys": ["R(m", "RoPE"], "name": "RoPE 旋转位置矩阵",
     "basic": "按二维向量成对构造的正交旋转矩阵，位置 m 对应旋转角度 mθ。",
     "reason": "正交矩阵的乘法性质使位置 m 与 n 的内积仅与相对位置差 (n-m) 有关，具备天然相对位置感知能力。",
     "example": "(m=2, n=5) 与 (m=100, n=103) 相距同样步数，旋转角差均为 3θ。"},
    {"sym": "LSE / Online Softmax", "latex": r"M + \log\sum e^{z_i-M};\quad l_{\text{new}} = l_{\text{old}}e^{m_{\text{old}}-m_{\text{new}}}+\dots", "keys": ["LogSumExp", "LSE", "m_{\\text{new}}"], "name": "数值稳定与分块在线 Softmax",
     "basic": "先平移减去局部最大值保证指数 ≤ 1，遇到更大块最大值时按指数差衰减修正先前统计的分母和。",
     "reason": "可在 SRAM 小缓存中分块精确计算注意力，避免将 O(N²) 矩阵写入全局 HBM 显存。",
     "example": "局部最大值由 2 增至 4 时，原分母乘 e^(2-4)=e⁻² 后叠加当前分块贡献，数值结果精确无损。"},
]


def get_title_from_md(md_path: Path, fallback: str) -> str:
    try:
        for ln in md_path.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s.startswith("# "):
                return s[2:].strip()
    except Exception:
        pass
    return fallback


def load_quiz_data() -> dict:
    qpath = ROOT / "scripts" / "quiz_data.json"
    if not qpath.exists():
        raise FileNotFoundError("Missing scripts/quiz_data.json")
    return json.loads(qpath.read_text(encoding="utf-8"))


def doc_out_rel(src_rel: str) -> str:
    if ONLINE_MODE:
        if src_rel not in ONLINE_SLUGS:
            raise KeyError(f"Missing ONLINE_SLUGS entry for: {src_rel}")
        return ONLINE_SLUGS[src_rel]
    if src_rel == "README.md":
        return "docs_html/README.html"
    return "docs_html/" + src_rel[len("docs/"):].replace(".md", ".html")


def build_doc_mapping():
    """构建 src_rel -> 文章元数据映射表"""
    items = []
    mapping = {}
    for ch_title, entries in CHAPTER_GROUPS:
        for short_name, src_rel in entries:
            src_path = ROOT / src_rel
            if not src_path.exists():
                raise FileNotFoundError(f"Missing markdown source: {src_rel}")
            out_rel = doc_out_rel(src_rel)
            full_title = get_title_from_md(src_path, short_name)
            info = {
                "short": short_name,
                "title": full_title,
                "chapter": ch_title,
                "src_rel": src_rel,
                "out_rel": out_rel,
            }
            items.append(info)
            mapping[src_rel] = info
    return items, mapping


def build_lab_mapping() -> dict:
    """构建 code_labs/*.py -> 网页源码页路径映射"""
    lmap = {}
    for lab in LAB_META:
        lmap[lab["file_rel"]] = OUT_PREFIX + "labs/" + lab["stem"] + ".html"
    return lmap


def protect_and_render_markdown(raw_md: str) -> tuple[str, str]:
    """
    先剥离代码块、行内代码、块级数学与行内数学为 XDLBOOK{kind}X{counter}X 占位符，
    再交由 python-markdown 渲染结构，最后精确恢复高亮代码与原始 LaTeX。
    """
    tokens = {}
    counter = 0

    def stash(kind: str, val: str) -> str:
        nonlocal counter
        key = f"XDLBOOK{kind}X{counter}X"
        counter += 1
        tokens[key] = (kind, val)
        return key

    fenced_pat = re.compile(r"(^|\n)(`{3,}|~{3,})([^\n]*)\n(.*?)\n\2(?=\s*(?:\n|$))", re.DOTALL)

    def repl_fenced(m):
        prefix = m.group(1)
        lang = m.group(3).strip()
        code = m.group(4)
        key = stash("FENCE", json.dumps({"lang": lang, "code": code}))
        return prefix + "\n\n" + key + "\n\n"

    text = fenced_pat.sub(repl_fenced, raw_md)

    inline_code_pat = re.compile(r"`([^`\n]+)`")
    text = inline_code_pat.sub(lambda m: stash("ICODE", m.group(1)), text)

    block_math_pat = re.compile(r"\$\$(.*?)\$\$|\\\[(.*?)\\\]", re.DOTALL)

    def repl_bmath(m):
        body = m.group(1) if m.group(1) is not None else m.group(2)
        return stash("BMATH", body.strip())

    text = block_math_pat.sub(repl_bmath, text)

    inline_math_pat = re.compile(r"(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)(?<!\\)\$|\\\(([^)\n]+?)\\\)")

    def repl_imath(m):
        body = m.group(1) if m.group(1) is not None else m.group(2)
        return stash("IMATH", body)

    text = inline_math_pat.sub(repl_imath, text)

    md_engine = markdown.Markdown(
        extensions=["tables", "toc", "sane_lists", "nl2br"],
        extension_configs={"toc": {"permalink": False, "toc_depth": "2-3"}},
    )
    rendered = md_engine.convert(text)
    toc_html = md_engine.toc

    formatter = HtmlFormatter(nowrap=False, cssclass="codehilite")
    for key in sorted(tokens.keys(), key=lambda k: int(k.split("X")[-2]), reverse=True):
        kind, payload = tokens[key]
        if kind == "FENCE":
            obj = json.loads(payload)
            lang = obj["lang"].lower()
            code = obj["code"]
            if lang == "mermaid":
                replacement = (
                    '<div class="mermaid-card">'
                    '<div class="mermaid-badge">结构流程图（Mermaid 文本图解）</div>'
                    f'<pre class="mermaid">{html.escape(code)}</pre></div>'
                )
            else:
                try:
                    lexer = get_lexer_by_name(lang) if lang else TextLexer()
                except Exception:
                    lexer = TextLexer()
                hi = highlight(code, lexer, formatter)
                lang_label = html.escape(lang.upper() if lang else "CODE")
                replacement = (
                    '<div class="code-wrap">'
                    f'<div class="code-head"><span>{lang_label}</span>'
                    '<button class="copy-btn" type="button" onclick="copyCodeBlock(this)">复制代码</button></div>'
                    f'{hi}</div>'
                )
            rendered = rendered.replace(f"<p>{key}</p>", replacement)
            rendered = rendered.replace(key, replacement)
        elif kind == "ICODE":
            rendered = rendered.replace(key, f"<code>{html.escape(payload)}</code>")
            toc_html = toc_html.replace(key, f"<code>{html.escape(payload)}</code>")
        elif kind == "BMATH":
            replacement = f'<div class="math-block">$${html.escape(payload)}$$</div>'
            rendered = rendered.replace(f"<p>{key}</p>", replacement)
            rendered = rendered.replace(key, replacement)
            toc_html = toc_html.replace(key, f"${html.escape(payload)}$")
        elif kind == "IMATH":
            rendered = rendered.replace(key, f"${html.escape(payload)}$")
            toc_html = toc_html.replace(key, f"${html.escape(payload)}$")

    return rendered, toc_html


def rewrite_links_in_html(html_body: str, src_rel: str, out_rel: str, mapping: dict, lab_map: dict) -> str:
    """将 Markdown 内部相对链接与资源链接重写为目标站点的相对路径"""
    src_dir = (ROOT / src_rel).parent
    out_dir = (SITE_BASE / out_rel).parent

    def rel_from_out(target_abs: Path, anchor: str = "") -> str:
        rel = os.path.relpath(target_abs, out_dir).replace("\\", "/")
        return f"{rel}{anchor}"

    def fix_attr(m):
        attr = m.group(1)
        val = m.group(2).strip()
        if not val or val.startswith(("http://", "https://", "#", "mailto:", "javascript:", "data:")):
            return m.group(0)
        parts = val.split("#", 1)
        path_part = parts[0]
        anchor = ("#" + parts[1]) if len(parts) > 1 else ""
        if not path_part:
            return m.group(0)

        resolved_src = (src_dir / path_part).resolve()
        try:
            repo_rel = resolved_src.relative_to(ROOT).as_posix()
        except ValueError:
            return m.group(0)

        if repo_rel in mapping:
            return f'{attr}="{rel_from_out(SITE_BASE / mapping[repo_rel]["out_rel"], anchor)}"'

        if repo_rel in lab_map:
            return f'{attr}="{rel_from_out(SITE_BASE / lab_map[repo_rel], anchor)}"'

        if ONLINE_MODE:
            special = {
                "index.html": "index.html",
                "docs_html/README.html": "overview.html",
                "docs_html/exercises.html": "exercises.html",
                "docs_html/labs/index.html": "labs/index.html",
            }
            if repo_rel in special:
                return f'{attr}="{rel_from_out(SITE_BASE / special[repo_rel], anchor)}"'
            if repo_rel.startswith(("assets/gifs/", "assets/vendor/katex/")):
                return f'{attr}="{rel_from_out(SITE_BASE / repo_rel, anchor)}"'
            raise ValueError(f"Unmapped local link in online mode: {repo_rel} (referenced from {src_rel})")

        return f'{attr}="{rel_from_out(resolved_src, anchor)}"'

    html_body = re.sub(r'(href|src)="([^"]+)"', fix_attr, html_body)
    html_body = html_body.replace("<table>", '<div class="table-scroll"><table>').replace("</table>", "</table></div>")

    def wrap_img(m):
        img_tag = m.group(0)
        alt_m = re.search(r'alt="([^"]*)"', img_tag)
        cap = alt_m.group(1) if alt_m and alt_m.group(1) else "算法原理示意图"
        return f'<figure class="media-card">{img_tag}<figcaption>{cap}（点击放大预览）</figcaption></figure>'

    html_body = re.sub(r'<img\b[^>]*>', wrap_img, html_body)
    return html_body


def write_reader_assets():
    assets_dir = DOCS_OUT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 使用单深色块高亮以搭配全局亮色专栏正文区（CSDN/掘金主流风格）
    pyg_css = HtmlFormatter(style="monokai", linenos="table").get_style_defs(".codehilite")

    reader_css = """
:root {
  --bg: #f5f6f7;
  --bg-grad: none;
  --surface: #ffffff;
  --surface-solid: #ffffff;
  --surface-2: #f8fafc;
  --border: #e5e7eb;
  --text: #222226;
  --text-strong: #111827;
  --muted: #555666;
  --accent: #1d4ed8;
  --accent-2: #2563eb;
  --accent-soft: rgba(29, 78, 216, 0.08);
  --green: #047857;
  --green-soft: rgba(4, 120, 87, 0.08);
  --orange: #c2410c;
  --red: #be123c;
  --yellow: #b45309;
  --code-bg: #1e293b;
  --inline-code-bg: #f1f5f9;
  --shadow: 0 2px 12px rgba(15, 23, 42, 0.05);
  --font-size: 16px;
}

body.dark-theme {
  --bg: #0b1120;
  --bg-grad: radial-gradient(circle at 12% 8%, rgba(56, 189, 248, 0.12), transparent 36%);
  --surface: #111b30;
  --surface-solid: #111b30;
  --surface-2: #182338;
  --border: rgba(148, 163, 184, 0.20);
  --text: #e2e8f0;
  --text-strong: #f8fafc;
  --muted: #94a3b8;
  --accent: #38bdf8;
  --accent-2: #818cf8;
  --accent-soft: rgba(56, 189, 248, 0.12);
  --green: #34d399;
  --green-soft: rgba(52, 211, 153, 0.10);
  --orange: #fb923c;
  --red: #fb7185;
  --yellow: #facc15;
  --code-bg: #090e1a;
  --inline-code-bg: rgba(148, 163, 184, 0.16);
  --shadow: 0 18px 42px rgba(0, 0, 0, 0.42);
}

* { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
  background: var(--bg);
  background-image: var(--bg-grad);
  background-attachment: fixed;
  color: var(--text);
  line-height: 1.80;
  font-size: var(--font-size);
}

.read-progress {
  position: fixed; top: 0; left: 0; height: 3px; width: 0%; z-index: 300;
  background: linear-gradient(90deg, var(--accent), var(--accent-2), var(--green));
}

/* 顶栏 */
.topbar {
  position: fixed; top: 0; left: 0; right: 0; height: 56px; z-index: 200;
  background: var(--surface-solid);
  border-bottom: 1px solid var(--border);
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.04);
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 20px; gap: 10px;
}
.top-left, .top-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.nav-pill {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 5px 11px; border-radius: 8px;
  background: var(--surface-2); border: 1px solid var(--border);
  color: var(--text); text-decoration: none; font-size: 13px; font-weight: 600;
  cursor: pointer; font-family: inherit; transition: all 0.16s;
}
.nav-pill:hover, .nav-pill.highlight {
  border-color: var(--accent); color: var(--accent); background: var(--accent-soft);
}
.nav-pill.green {
  border-color: rgba(4, 120, 87, 0.35); color: var(--green); background: var(--green-soft);
}
.crumb {
  font-size: 13px; color: var(--muted); font-weight: 500;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 320px;
}

/* 三栏博客布局 */
.layout {
  display: grid;
  grid-template-columns: 278px minmax(0, 1fr) 232px;
  gap: 20px;
  max-width: 1480px;
  margin: 0 auto;
  padding: 74px 20px 80px;
}
.layout.two-col {
  grid-template-columns: 278px minmax(0, 1fr);
}
@media (max-width: 1240px) {
  .layout { grid-template-columns: 264px minmax(0, 1fr); }
  .right-toc { display: none; }
}
@media (max-width: 900px) {
  .layout, .layout.two-col { grid-template-columns: 1fr; padding: 68px 12px 56px; }
  .sidebar { display: none; }
  .sidebar.mobile-open {
    display: block; position: fixed; top: 56px; left: 0; bottom: 0; width: 286px;
    z-index: 250; background: var(--surface-solid); padding: 16px; overflow-y: auto;
    border-right: 1px solid var(--border);
  }
  .crumb { display: none; }
}

/* 左侧专栏目录 */
.sidebar {
  position: sticky; top: 72px; max-height: calc(100vh - 90px); overflow-y: auto;
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 14px 12px; box-shadow: var(--shadow);
}
.sidebar::-webkit-scrollbar, .right-toc::-webkit-scrollbar { width: 5px; }
.sidebar::-webkit-scrollbar-thumb, .right-toc::-webkit-scrollbar-thumb {
  background: rgba(148, 163, 184, 0.35); border-radius: 999px;
}
.sb-group { margin-bottom: 8px; }
.sb-group summary {
  list-style: none; cursor: pointer; font-size: 12.8px; font-weight: 700;
  color: var(--accent); padding: 6px 8px; border-radius: 6px;
  background: var(--accent-soft); margin-bottom: 4px;
}
.sb-link {
  display: block; padding: 5px 10px; border-radius: 6px; font-size: 13px;
  color: var(--muted); text-decoration: none; line-height: 1.45; margin-bottom: 2px;
  transition: all 0.14s;
}
.sb-link:hover { background: var(--surface-2); color: var(--text-strong); }
.sb-link.active {
  background: var(--accent-soft);
  color: var(--accent); font-weight: 700; border-left: 3px solid var(--accent);
}

/* 正文主卡片 */
.article-card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 34px 42px; box-shadow: var(--shadow); min-width: 0;
}
@media (max-width: 720px) { .article-card { padding: 20px 16px; } }
.chapter-chip {
  display: inline-block; padding: 3px 10px; border-radius: 6px;
  background: var(--accent-soft); border: 1px solid rgba(29, 78, 216, 0.22);
  color: var(--accent); font-size: 12.5px; font-weight: 700; margin-bottom: 12px;
}
.article-body h1 {
  font-size: clamp(24px, 2.8vw, 32px); font-weight: 800; line-height: 1.30;
  color: var(--text-strong); margin-bottom: 18px; padding-bottom: 14px;
  border-bottom: 1px solid var(--border);
}
.article-body h2 {
  font-size: 21px; font-weight: 700; color: var(--text-strong);
  margin: 32px 0 14px; padding-left: 11px; border-left: 4px solid var(--accent);
}
.article-body h3 {
  font-size: 17.5px; font-weight: 700; color: var(--accent-2); margin: 22px 0 10px;
}
.article-body h4 { font-size: 15.5px; font-weight: 700; color: var(--green); margin: 16px 0 8px; }
.article-body p { margin-bottom: 14px; }
.article-body ul, .article-body ol { padding-left: 24px; margin-bottom: 14px; }
.article-body li { margin-bottom: 6px; }
.article-body a { color: var(--accent); text-decoration: none; border-bottom: 1px solid rgba(29, 78, 216, 0.28); }
.article-body a:hover { border-bottom-color: var(--accent); }
.article-body hr { border: none; border-top: 1px solid var(--border); margin: 24px 0; }
.article-body blockquote {
  background: var(--accent-soft);
  border-left: 4px solid var(--accent);
  border-radius: 0 8px 8px 0;
  padding: 12px 16px; margin: 14px 0; color: var(--text);
}
.article-body blockquote p:last-child { margin-bottom: 0; }
.article-body code {
  background: var(--inline-code-bg); color: var(--orange);
  padding: 2px 6px; border-radius: 5px; font-family: Consolas, "Fira Code", monospace; font-size: 0.9em;
}
.math-block {
  background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 18px; margin: 14px 0; overflow-x: auto; text-align: center;
}

/* 表格 */
.table-scroll { overflow-x: auto; margin: 16px 0; border-radius: 10px; border: 1px solid var(--border); }
.article-body table { width: 100%; border-collapse: collapse; font-size: 14.5px; }
.article-body th, .article-body td { padding: 10px 14px; border-bottom: 1px solid var(--border); text-align: left; }
.article-body th { background: var(--accent-soft); color: var(--text-strong); font-weight: 700; }
.article-body tr:last-child td { border-bottom: none; }

/* 代码块与复制按钮 */
.code-wrap {
  margin: 16px 0; border-radius: 10px; overflow: hidden;
  border: 1px solid #334155; background: var(--code-bg);
}
.code-head {
  display: flex; justify-content: space-between; align-items: center;
  padding: 7px 14px; background: #0f172a;
  border-bottom: 1px solid rgba(148, 163, 184, 0.18);
  font-size: 12px; font-weight: 700; color: #cbd5e1;
}
.copy-btn {
  padding: 3px 10px; border-radius: 5px; border: 1px solid rgba(148, 163, 184, 0.35);
  background: rgba(56, 189, 248, 0.15); color: #7dd3fc;
  font-size: 11.5px; font-weight: 600; cursor: pointer; font-family: inherit;
}
.copy-btn:hover { background: rgba(56, 189, 248, 0.28); }
.codehilite { padding: 14px 16px; overflow-x: auto; font-size: 13.5px; line-height: 1.55; color: #f8f8f2; }
.codehilite pre { font-family: Consolas, "Fira Code", monospace; margin: 0; }
.codehilitetable { width: 100%; border-collapse: collapse; }
.codehilitetable td.linenos {
  width: 44px; padding: 14px 10px; text-align: right; user-select: none;
  color: #64748b; background: rgba(15, 23, 42, 0.65); border-right: 1px solid rgba(148, 163, 184, 0.16);
  font-family: Consolas, "Fira Code", monospace; font-size: 12.5px; line-height: 1.55;
}
.codehilitetable td.code { padding: 0; }
.codehilitetable td.code .codehilite { padding: 14px 16px; }

/* 配图与 Mermaid 卡片 */
.media-card {
  margin: 18px 0; padding: 12px; border-radius: 10px; background: var(--surface-2);
  border: 1px solid var(--border); text-align: center; cursor: zoom-in;
}
.media-card img { max-width: 100%; max-height: 460px; border-radius: 8px; display: block; margin: 0 auto; background: #0f172a; }
.media-card figcaption { margin-top: 8px; font-size: 12.5px; color: var(--muted); }

.mermaid-card {
  margin: 16px 0; padding: 12px 16px; border-radius: 10px;
  background: var(--surface-2); border: 1px solid var(--border); overflow-x: auto;
}
.mermaid-badge { font-size: 12px; font-weight: 700; color: var(--green); margin-bottom: 6px; }
pre.mermaid { font-family: Consolas, "Microsoft YaHei", monospace; font-size: 13px; color: var(--text); white-space: pre-wrap; }

/* 课后练习折叠答案 */
.article-body details {
  background: var(--green-soft);
  border: 1px solid rgba(4, 120, 87, 0.28);
  border-radius: 10px; padding: 10px 16px; margin: 10px 0 18px;
}
.article-body summary {
  cursor: pointer; font-weight: 700; color: var(--green); font-size: 14.5px;
}

/* 上下一节导航卡 */
.pager {
  display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 32px;
  padding-top: 22px; border-top: 1px solid var(--border);
}
@media (max-width: 640px) { .pager { grid-template-columns: 1fr; } }
.pager-card {
  display: block; padding: 13px 16px; border-radius: 10px;
  background: var(--surface-2); border: 1px solid var(--border);
  text-decoration: none; color: var(--text); transition: all 0.16s;
}
.pager-card:hover { border-color: var(--accent); transform: translateY(-1px); }
.pager-card span { display: block; font-size: 12px; color: var(--muted); font-weight: 600; margin-bottom: 3px; }
.pager-card strong { font-size: 14px; color: var(--accent); }

/* 右侧页内 TOC */
.right-toc {
  position: sticky; top: 72px; max-height: calc(100vh - 90px); overflow-y: auto;
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 14px; font-size: 12.8px; box-shadow: var(--shadow);
}
.right-toc h4 { font-size: 13px; color: var(--text-strong); margin-bottom: 10px; font-weight: 700; padding-bottom: 6px; border-bottom: 1px solid var(--border); }
.right-toc ul { list-style: none; padding-left: 0; }
.right-toc ul ul { padding-left: 12px; }
.right-toc li { margin-bottom: 5px; }
.right-toc a { color: var(--muted); text-decoration: none; line-height: 1.45; display: block; }
.right-toc a:hover { color: var(--accent); }

/* 数学符号速查抽屉 */
.glossary-drawer {
  position: fixed; top: 56px; right: -460px; width: min(440px, 95vw); bottom: 0; z-index: 260;
  background: var(--surface-solid); border-left: 1px solid var(--border);
  box-shadow: -12px 0 36px rgba(15, 23, 42, 0.14);
  display: flex; flex-direction: column; transition: right 0.25s ease;
}
.glossary-drawer.open { right: 0; }
.gd-head {
  padding: 14px 16px; border-bottom: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: center;
}
.gd-search { padding: 10px 16px; border-bottom: 1px solid var(--border); }
.gd-search input {
  width: 100%; padding: 8px 12px; border-radius: 8px; border: 1px solid var(--border);
  background: var(--surface-2); color: var(--text); font-family: inherit; font-size: 13.5px;
}
.gd-list { flex: 1; overflow-y: auto; padding: 14px 16px; }
.gd-item {
  background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
  padding: 11px 13px; margin-bottom: 10px;
}
.gd-item.hit { border-color: rgba(4, 120, 87, 0.45); background: var(--green-soft); }
.gd-badge {
  display: inline-block; font-size: 11px; font-weight: 700; padding: 1px 7px;
  border-radius: 6px; background: var(--green-soft); color: var(--green); margin-left: 6px;
}
.gd-title { font-size: 14px; font-weight: 700; color: var(--accent); margin-bottom: 5px; }
.gd-latex { margin-bottom: 6px; font-size: 14px; overflow-x: auto; }
.gd-line { font-size: 13px; color: var(--text); margin-bottom: 4px; line-height: 1.55; }

/* 源码索引页与练习中心共用组件 */
.meta-banner {
  background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
  padding: 16px 18px; margin-bottom: 20px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
}
.lab-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; margin-top: 16px;
}
.lab-card {
  display: flex; flex-direction: column; justify-content: space-between;
  background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
  padding: 16px 18px; text-decoration: none; color: inherit; transition: border-color 0.16s, transform 0.16s;
}
.lab-card:hover { border-color: var(--accent); transform: translateY(-2px); }
.lab-card h3 { font-size: 15.5px; color: var(--text-strong); margin: 6px 0; }
.lab-card p { font-size: 13.5px; color: var(--muted); line-height: 1.6; margin-bottom: 10px; }
.lab-foot { font-size: 12.5px; font-weight: 700; color: var(--accent); display: flex; justify-content: space-between; border-top: 1px solid var(--border); padding-top: 8px; }

/* 灯箱 */
.lightbox {
  position: fixed; inset: 0; background: rgba(2, 6, 23, 0.90);
  display: none; align-items: center; justify-content: center; z-index: 400; padding: 24px; cursor: zoom-out;
}
.lightbox.open { display: flex; }
.lightbox img { max-width: 94vw; max-height: 90vh; border-radius: 10px; border: 1px solid rgba(148, 163, 184, 0.35); }
"""
    (assets_dir / "reader.css").write_text(reader_css + "\n" + pyg_css, encoding="utf-8")

    # 注意：内联与外联 JS 避免包含原始 `$` 以杜绝与公式扫描冲突
    glossary_json = json.dumps(SYMBOL_GLOSSARY, ensure_ascii=False)
    reader_js = (
        "(function () {\n"
        "  var GLOSSARY = " + glossary_json + ";\n"
        "  function applySavedTheme() {\n"
        "    var saved = '';\n"
        "    try { saved = localStorage.getItem('dl_theme') || ''; } catch (e) {}\n"
        "    if (saved === 'dark') document.body.classList.add('dark-theme');\n"
        "    var btnTheme = document.getElementById('btnTheme');\n"
        "    if (btnTheme) btnTheme.textContent = document.body.classList.contains('dark-theme') ? '亮色模式' : '暗色模式';\n"
        "  }\n\n"
        "  function renderMathInNode(el) {\n"
        "    if (typeof window.renderMathInElement !== 'function' || !el) return;\n"
        "    try {\n"
        "      window.renderMathInElement(el, {\n"
        "        delimiters: [\n"
        "          { left: '$$', right: '$$', display: true },\n"
        "          { left: '\\\\[', right: '\\\\]', display: true },\n"
        "          { left: String.fromCharCode(36), right: String.fromCharCode(36), display: false },\n"
        "          { left: '\\\\(', right: '\\\\)', display: false }\n"
        "        ],\n"
        "        ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'],\n"
        "        throwOnError: false\n"
        "      });\n"
        "    } catch (e) { console.warn(e); }\n"
        "  }\n\n"
        "  window.copyCodeBlock = function (btn) {\n"
        "    var wrap = btn.closest('.code-wrap');\n"
        "    var codeTd = wrap ? wrap.querySelector('td.code pre') : null;\n"
        "    var pre = codeTd || (wrap ? wrap.querySelector('pre') : null);\n"
        "    if (!pre || !navigator.clipboard) return;\n"
        "    navigator.clipboard.writeText(pre.innerText).then(function () {\n"
        "      var old = btn.textContent;\n"
        "      btn.textContent = '已复制';\n"
        "      setTimeout(function () { btn.textContent = old; }, 1400);\n"
        "    });\n"
        "  };\n\n"
        "  function buildGlossary(query) {\n"
        "    var listEl = document.getElementById('glossaryList');\n"
        "    if (!listEl) return;\n"
        "    var bodyText = (document.querySelector('.article-body') || {}).textContent || '';\n"
        "    var q = (query || '').trim().toLowerCase();\n"
        "    var items = GLOSSARY.map(function (it) {\n"
        "      var hit = it.keys.some(function (k) { return bodyText.indexOf(k) !== -1; });\n"
        "      return { item: it, hit: hit };\n"
        "    });\n"
        "    items.sort(function (a, b) { return (b.hit ? 1 : 0) - (a.hit ? 1 : 0); });\n"
        "    listEl.innerHTML = '';\n"
        "    items.forEach(function (entry) {\n"
        "      var it = entry.item;\n"
        "      var hay = (it.sym + ' ' + it.name + ' ' + it.basic + ' ' + it.reason).toLowerCase();\n"
        "      if (q && hay.indexOf(q) === -1) return;\n"
        "      var div = document.createElement('div');\n"
        "      div.className = 'gd-item' + (entry.hit ? ' hit' : '');\n"
        "      var badge = entry.hit ? '<span class=\"gd-badge\">本页出现</span>' : '';\n"
        "      var dollar = String.fromCharCode(36);\n"
        "      div.innerHTML =\n"
        "        '<div class=\"gd-title\">' + it.sym + ' · ' + it.name + badge + '</div>' +\n"
        "        '<div class=\"gd-latex\">' + dollar + it.latex + dollar + '</div>' +\n"
        "        '<div class=\"gd-line\"><strong>符号含义：</strong>' + it.basic + '</div>' +\n"
        "        '<div class=\"gd-line\"><strong>推导逻辑：</strong>' + it.reason + '</div>' +\n"
        "        '<div class=\"gd-line\" style=\"color:var(--green);\"><strong>数值示例：</strong>' + it.example + '</div>';\n"
        "      listEl.appendChild(div);\n"
        "    });\n"
        "    renderMathInNode(listEl);\n"
        "  }\n\n"
        "  window.addEventListener('DOMContentLoaded', function () {\n"
        "    applySavedTheme();\n"
        "    renderMathInNode(document.querySelector('.article-body'));\n"
        "    renderMathInNode(document.querySelector('.right-toc'));\n"
        "    var progress = document.getElementById('readProgress');\n"
        "    window.addEventListener('scroll', function () {\n"
        "      if (!progress) return;\n"
        "      var h = document.documentElement.scrollHeight - window.innerHeight;\n"
        "      progress.style.width = (h > 0 ? (window.scrollY / h) * 100 : 0) + '%';\n"
        "    });\n\n"
        "    var curSize = 16;\n"
        "    var btnSmall = document.getElementById('btnFontDec');\n"
        "    var btnLarge = document.getElementById('btnFontInc');\n"
        "    if (btnSmall) btnSmall.addEventListener('click', function () { curSize = Math.max(13, curSize - 1); document.documentElement.style.setProperty('--font-size', curSize + 'px'); });\n"
        "    if (btnLarge) btnLarge.addEventListener('click', function () { curSize = Math.min(20, curSize + 1); document.documentElement.style.setProperty('--font-size', curSize + 'px'); });\n\n"
        "    var btnTheme = document.getElementById('btnTheme');\n"
        "    if (btnTheme) btnTheme.addEventListener('click', function () {\n"
        "      document.body.classList.toggle('dark-theme');\n"
        "      var isDark = document.body.classList.contains('dark-theme');\n"
        "      btnTheme.textContent = isDark ? '亮色模式' : '暗色模式';\n"
        "      try { localStorage.setItem('dl_theme', isDark ? 'dark' : 'light'); } catch (e) {}\n"
        "    });\n\n"
        "    var btnSb = document.getElementById('btnSidebar');\n"
        "    var sb = document.getElementById('sidebar');\n"
        "    if (btnSb && sb) btnSb.addEventListener('click', function () { sb.classList.toggle('mobile-open'); });\n\n"
        "    var gd = document.getElementById('glossaryDrawer');\n"
        "    var btnGd = document.getElementById('btnGlossary');\n"
        "    var btnCloseGd = document.getElementById('closeGlossary');\n"
        "    var searchGd = document.getElementById('glossarySearch');\n"
        "    var built = false;\n"
        "    function openGd() {\n"
        "      if (!gd) return;\n"
        "      gd.classList.toggle('open');\n"
        "      if (!built) { buildGlossary(''); built = true; }\n"
        "    }\n"
        "    if (btnGd) btnGd.addEventListener('click', openGd);\n"
        "    if (btnCloseGd && gd) btnCloseGd.addEventListener('click', function () { gd.classList.remove('open'); });\n"
        "    if (searchGd) searchGd.addEventListener('input', function () { buildGlossary(searchGd.value); });\n\n"
        "    var lb = document.getElementById('imgLightbox');\n"
        "    var lbImg = document.getElementById('lightboxImg');\n"
        "    document.querySelectorAll('.media-card img').forEach(function (img) {\n"
        "      img.addEventListener('click', function () {\n"
        "        if (lb && lbImg) { lbImg.src = img.src; lb.classList.add('open'); }\n"
        "      });\n"
        "    });\n"
        "    if (lb) lb.addEventListener('click', function () { lb.classList.remove('open'); });\n"
        "  });\n"
        "})();\n"
    )
    (assets_dir / "reader.js").write_text(reader_js, encoding="utf-8")


def build_sidebar_html(current_out_rel: str, current_chapter: str, out_dir: Path) -> str:
    parts = []
    labs_index_rel = OUT_PREFIX + "labs/index.html"
    ex_rel = OUT_PREFIX + "exercises.html"
    labs_index_href = os.path.relpath(SITE_BASE / labs_index_rel, out_dir).replace("\\", "/")
    ex_href = os.path.relpath(SITE_BASE / ex_rel, out_dir).replace("\\", "/")
    labs_active = " active" if current_out_rel.startswith(OUT_PREFIX + "labs/") else ""
    ex_active = " active" if current_out_rel == ex_rel else ""

    parts.append(
        '<details class="sb-group" open><summary>源码与在线练习</summary>'
        f'<a class="sb-link{labs_active}" href="{labs_index_href}">配套源码库（17 份 NumPy 实现）</a>'
        f'<a class="sb-link{ex_active}" href="{ex_href}">在线练习中心（30 题自测 + 任务）</a>'
        '</details>'
    )

    for ch_title, entries in CHAPTER_GROUPS:
        is_open = " open" if ch_title == current_chapter else ""
        links = []
        for short_name, src_rel in entries:
            target_out = doc_out_rel(src_rel)
            href = os.path.relpath(SITE_BASE / target_out, out_dir).replace("\\", "/")
            cls = "sb-link active" if target_out == current_out_rel else "sb-link"
            links.append(f'<a class="{cls}" href="{href}">{html.escape(short_name)}</a>')
        parts.append(f'<details class="sb-group"{is_open}><summary>{html.escape(ch_title)}</summary>{"".join(links)}</details>')
    return "\n".join(parts)


def render_shell_page(
    *,
    title: str,
    crumb: str,
    out_rel: str,
    sidebar_chapter: str,
    main_html: str,
    right_toc_html: str = "",
    extra_head: str = "",
    extra_body: str = "",
    use_katex: bool = True,
):
    out_path = SITE_BASE / out_rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir = out_path.parent

    rel_css = os.path.relpath(DOCS_OUT / "assets" / "reader.css", out_dir).replace("\\", "/")
    rel_js = os.path.relpath(DOCS_OUT / "assets" / "reader.js", out_dir).replace("\\", "/")
    rel_home = os.path.relpath(SITE_BASE / "index.html", out_dir).replace("\\", "/")
    rel_labs = os.path.relpath(DOCS_OUT / "labs" / "index.html", out_dir).replace("\\", "/")
    rel_ex = os.path.relpath(DOCS_OUT / "exercises.html", out_dir).replace("\\", "/")

    katex_tags = ""
    if use_katex:
        katex_root = (SITE_BASE / "assets/vendor/katex") if ONLINE_MODE else (ROOT / "assets/vendor/katex")
        rel_katex_css = os.path.relpath(katex_root / "katex.min.css", out_dir).replace("\\", "/")
        rel_katex_js = os.path.relpath(katex_root / "katex.min.js", out_dir).replace("\\", "/")
        rel_katex_auto = os.path.relpath(katex_root / "contrib/auto-render.min.js", out_dir).replace("\\", "/")
        katex_tags = (
            f'<link rel="stylesheet" href="{rel_katex_css}" />\n'
            f'  <script defer src="{rel_katex_js}"></script>\n'
            f'  <script defer src="{rel_katex_auto}"></script>\n  '
        )

    sidebar_html = build_sidebar_html(out_rel, sidebar_chapter, out_dir)
    layout_cls = "layout" if right_toc_html else "layout two-col"
    aside_toc = f'<aside class="right-toc"><h4>本页大纲</h4>{right_toc_html}</aside>' if right_toc_html else ""

    page_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)} — 深度学习技术专栏</title>
  {katex_tags}<link rel="stylesheet" href="{rel_css}" />
  <script defer src="{rel_js}"></script>
  {extra_head}
</head>
<body>
  <div class="read-progress" id="readProgress"></div>

  <header class="topbar">
    <div class="top-left">
      <button class="nav-pill" id="btnSidebar" type="button">章节目录</button>
      <a class="nav-pill" href="{rel_home}">首页</a>
      <span class="crumb">{html.escape(crumb)}</span>
    </div>
    <div class="top-right">
      <a class="nav-pill highlight" href="{rel_labs}">配套源码</a>
      <a class="nav-pill green" href="{rel_ex}">在线练习</a>
      <button class="nav-pill" id="btnGlossary" type="button">数学符号速查</button>
      <button class="nav-pill" id="btnFontDec" type="button">A-</button>
      <button class="nav-pill" id="btnFontInc" type="button">A+</button>
      <button class="nav-pill" id="btnTheme" type="button">暗色模式</button>
    </div>
  </header>

  <div class="{layout_cls}">
    <aside class="sidebar" id="sidebar">
      {sidebar_html}
    </aside>

    <main class="article-card">
      {main_html}
    </main>

    {aside_toc}
  </div>

  <aside class="glossary-drawer" id="glossaryDrawer">
    <div class="gd-head">
      <strong style="font-size:15px;color:var(--accent);">数学符号速查（35 条）</strong>
      <button class="nav-pill" id="closeGlossary" type="button">关闭</button>
    </div>
    <div class="gd-search">
      <input type="text" id="glossarySearch" placeholder="搜索符号或名称，如 KL、∇、RoPE、期望..." />
    </div>
    <div class="gd-list" id="glossaryList"></div>
  </aside>

  <div class="lightbox" id="imgLightbox"><img id="lightboxImg" alt="放大预览" /></div>
  {extra_body}
</body>
</html>
"""
    out_path.write_text(page_html, encoding="utf-8")


def build_labs_pages(mapping: dict):
    """生成 docs_html/labs/index.html 与全部 17 份高亮在线源码阅读页"""
    labs_dir = DOCS_OUT / "labs"
    labs_dir.mkdir(parents=True, exist_ok=True)
    formatter = HtmlFormatter(nowrap=False, cssclass="codehilite", linenos="table")

    # 1. 构建每份源码详情页
    for idx, lab in enumerate(LAB_META):
        src_path = ROOT / lab["file_rel"]
        if not src_path.exists():
            raise FileNotFoundError(f"Missing lab file: {lab['file_rel']}")
        raw_code = src_path.read_text(encoding="utf-8")
        out_rel = f"{OUT_PREFIX}labs/{lab['stem']}.html"
        out_dir = (SITE_BASE / out_rel).parent

        doc_info = mapping[lab["doc_rel"]]
        rel_doc = os.path.relpath(SITE_BASE / doc_info["out_rel"], out_dir).replace("\\", "/")
        rel_labs_idx = os.path.relpath(SITE_BASE / (OUT_PREFIX + "labs/index.html"), out_dir).replace("\\", "/")
        rel_ex = os.path.relpath(SITE_BASE / (OUT_PREFIX + "exercises.html"), out_dir).replace("\\", "/")
        cmd_run = f"python {lab['file_rel']}"
        venv_run = f".\\.venv\\Scripts\\python.exe {lab['file_rel'].replace('/', os.sep)}"

        hi_code = highlight(raw_code, PythonLexer(), formatter)
        line_count = len(raw_code.splitlines())

        prev_html = '<div class="pager-card" style="opacity:0.45;"><span>源码起点</span><strong>第一份脚本</strong></div>'
        if idx > 0:
            prv = LAB_META[idx - 1]
            prev_html = f'<a class="pager-card" href="{prv["stem"]}.html"><span>← 上一份源码</span><strong>{html.escape(prv["stem"])}.py</strong></a>'
        next_html = '<div class="pager-card" style="opacity:0.45;"><span>源码末尾</span><strong>最后一份脚本</strong></div>'
        if idx + 1 < len(LAB_META):
            nxt = LAB_META[idx + 1]
            next_html = f'<a class="pager-card" href="{nxt["stem"]}.html" style="text-align:right;"><span>下一份源码 →</span><strong>{html.escape(nxt["stem"])}.py</strong></a>'

        main_html = f"""
      <span class="chapter-chip">{html.escape(lab["chapter"])} · 配套源码（共 {line_count} 行）</span>
      <article class="article-body">
        <h1>{html.escape(lab["stem"])}.py：{html.escape(lab["title"])}</h1>
        <div class="meta-banner">
          <div style="flex:1;min-width:240px;">
            <p style="margin-bottom:6px;"><strong>实验内容：</strong>{html.escape(lab["summary"])}</p>
            <p style="margin-bottom:0;font-size:13.5px;color:var(--muted);">本地文件：<code>{html.escape(lab["file_rel"])}</code></p>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <a class="nav-pill highlight" href="{rel_doc}">阅读对应原理文章</a>
            <a class="nav-pill green" href="{rel_ex}">前往在线练习</a>
            <a class="nav-pill" href="{rel_labs_idx}">全部源码目录</a>
          </div>
        </div>

        <div class="code-wrap">
          <div class="code-head">
            <span>LOCAL RUN COMMAND</span>
            <button class="copy-btn" type="button" onclick="copyCodeBlock(this)">复制命令</button>
          </div>
          <div class="codehilite"><pre>{html.escape(venv_run)}&#10;# 或在任意已安装 numpy 的环境中运行：&#10;{html.escape(cmd_run)}</pre></div>
        </div>

        <h2>完整源代码（纯 Python / NumPy 实现）</h2>
        <div class="code-wrap">
          <div class="code-head">
            <span>{html.escape(lab["file_rel"])}</span>
            <button class="copy-btn" type="button" onclick="copyCodeBlock(this)">复制全部源码</button>
          </div>
          {hi_code}
        </div>
      </article>
      <nav class="pager">
        {prev_html}
        {next_html}
      </nav>
"""
        render_shell_page(
            title=f"{lab['stem']}.py — 配套源码",
            crumb=f"配套源码 / {lab['stem']}.py",
            out_rel=out_rel,
            sidebar_chapter="源码与在线练习",
            main_html=main_html,
            use_katex=False,
        )

    # 2. 构建源码总览页 labs/index.html
    cards_html = []
    out_dir_idx = labs_dir
    for lab in LAB_META:
        doc_info = mapping[lab["doc_rel"]]
        rel_doc = os.path.relpath(SITE_BASE / doc_info["out_rel"], out_dir_idx).replace("\\", "/")
        cards_html.append(
            f'<div class="lab-card">'
            f'  <div>'
            f'    <span class="chapter-chip">{html.escape(lab["chapter"])}</span>'
            f'    <h3><code>{html.escape(lab["stem"])}.py</code> — {html.escape(lab["title"])}</h3>'
            f'    <p>{html.escape(lab["summary"])}</p>'
            f'  </div>'
            f'  <div class="lab-foot">'
            f'    <a href="{lab["stem"]}.html">查看完整源码 →</a>'
            f'    <a href="{rel_doc}" style="color:var(--green);">对应文章</a>'
            f'  </div>'
            f'</div>'
        )

    idx_main = f"""
      <span class="chapter-chip">配套源码库 · 共 {len(LAB_META)} 份纯 NumPy 实验</span>
      <article class="article-body">
        <h1>深度学习核心算法纯 NumPy 源码库</h1>
        <p>本页面汇集专栏第 00 至第 13 章全部 {len(LAB_META)} 份纯 Python / NumPy 可执行实验脚本。所有脚本均可在本地不依赖 PyTorch / TensorFlow 直接运行，用于交叉验证文章中的公式推导与数值算例。</p>
        <div class="code-wrap">
          <div class="code-head">
            <span>BATCH VERIFY ALL LABS</span>
            <button class="copy-btn" type="button" onclick="copyCodeBlock(this)">复制脚本校验命令</button>
          </div>
          <div class="codehilite"><pre>.\\.venv\\Scripts\\python.exe scripts\\verify_course.py</pre></div>
        </div>
        <div class="lab-grid">
          {"".join(cards_html)}
        </div>
      </article>
"""
    render_shell_page(
        title="配套源码总览（17 份纯 NumPy 实验）",
        crumb="配套源码库",
        out_rel=OUT_PREFIX + "labs/index.html",
        sidebar_chapter="源码与在线练习",
        main_html=idx_main,
        use_katex=False,
    )


def build_exercises_page(mapping: dict):
    """生成独立网页版在线练习中心 exercises.html"""
    quiz = load_quiz_data()
    out_rel = OUT_PREFIX + "exercises.html"
    out_dir = (SITE_BASE / out_rel).parent

    # 分类诊断对应推荐回看文章与源码页
    cat_refs = {
        "math_ml": {
            "doc": os.path.relpath(SITE_BASE / mapping["docs/00_数学直觉与前置准备/00_1_微积分与链式法则_从斜率到梯度.md"]["out_rel"], out_dir).replace("\\", "/"),
            "doc_label": "00.1 微积分与梯度",
            "lab": "labs/lab01_regression_classification.html",
            "lab_label": "lab01_regression_classification.py",
        },
        "mlp_opt": {
            "doc": os.path.relpath(SITE_BASE / mapping["docs/02_神经网络与反向传播/02_3_反向传播算法_大一微积分彻底吃透BP与数字手算.md"]["out_rel"], out_dir).replace("\\", "/"),
            "doc_label": "02.3 反向传播与手算",
            "lab": "labs/lab03_optimizers_bn_dropout.html",
            "lab_label": "lab03_optimizers_bn_dropout.py",
        },
        "cnn_rnn": {
            "doc": os.path.relpath(SITE_BASE / mapping["docs/04_卷积神经网络CNN/04_2_经典架构与ResNet残差革命_为什么加个x就能训练上百层.md"]["out_rel"], out_dir).replace("\\", "/"),
            "doc_label": "04.2 ResNet 与残差分析",
            "lab": "labs/lab05_rnn_lstm_from_scratch.html",
            "lab_label": "lab05_rnn_lstm_from_scratch.py",
        },
        "trans_llm": {
            "doc": os.path.relpath(SITE_BASE / mapping["docs/06_注意力机制与Transformer/06_1_自注意力机制_QKV直觉与除以根号dk的概率方差证明.md"]["out_rel"], out_dir).replace("\\", "/"),
            "doc_label": "06.1 自注意力机制",
            "lab": "labs/lab06_transformer_attention.html",
            "lab_label": "lab06_transformer_attention.py",
        },
        "gen_rl_gnn_ai": {
            "doc": os.path.relpath(SITE_BASE / mapping["docs/09_无监督学习与表征学习/09_1_主成分分析PCA_方差最大化与特征值分解的几何魔法.md"]["out_rel"], out_dir).replace("\\", "/"),
            "doc_label": "09.1 PCA 原理与推导",
            "lab": "labs/lab11_mdp_qlearning_grpo.html",
            "lab_label": "lab11_mdp_qlearning_grpo.py",
        },
    }

    extra_head = """<style>
    .quiz-hud {
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
      padding: 16px 18px; margin-bottom: 18px;
    }
    .hud-row { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 10px; }
    .hud-stats { display: flex; flex-wrap: wrap; gap: 16px; font-size: 14px; font-weight: 600; }
    .hud-stats strong { color: var(--accent); font-size: 16px; }
    .hud-track { width: 100%; height: 8px; border-radius: 999px; background: var(--border); overflow: hidden; }
    .hud-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--accent), var(--green)); transition: width 0.3s ease; }
    .filter-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
    .f-btn {
      padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--surface-2); color: var(--text); font-size: 13px; font-weight: 600; cursor: pointer; font-family: inherit;
    }
    .f-btn.active { border-color: var(--accent); background: var(--accent-soft); color: var(--accent); }
    .q-card {
      background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
      padding: 18px 20px; margin-bottom: 14px;
    }
    .q-card.correct { border-color: rgba(4, 120, 87, 0.45); }
    .q-card.wrong { border-color: rgba(190, 18, 60, 0.45); }
    .q-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
    .q-tag { font-size: 12px; font-weight: 700; padding: 2px 9px; border-radius: 6px; background: var(--accent-soft); color: var(--accent); }
    .q-status { font-size: 13px; font-weight: 700; }
    .q-stem { font-size: 15.5px; font-weight: 600; color: var(--text-strong); margin-bottom: 12px; line-height: 1.65; }
    .q-opts { display: grid; gap: 8px; }
    .opt-btn {
      width: 100%; text-align: left; padding: 10px 14px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
      font-size: 14px; line-height: 1.55; cursor: pointer; font-family: inherit; transition: all 0.14s;
    }
    .opt-btn:hover:not(:disabled) { border-color: var(--accent); background: var(--accent-soft); }
    .opt-btn:disabled { cursor: default; }
    .opt-btn.opt-correct { border-color: var(--green); background: var(--green-soft); color: var(--text-strong); }
    .opt-btn.opt-wrong { border-color: var(--red); background: rgba(190, 18, 60, 0.10); color: var(--text-strong); }
    .q-exp {
      margin-top: 12px; padding: 12px 14px; border-radius: 8px; background: var(--surface-2);
      border-left: 4px solid var(--accent); font-size: 13.5px; color: var(--text); display: none;
    }
    .q-exp.show { display: block; }
    .diag-box {
      margin-top: 22px; padding: 18px 20px; border-radius: 10px;
      background: var(--surface-2); border: 1px solid var(--border);
    }
    .diag-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 12px; }
    .diag-item { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }
    .diag-top { display: flex; justify-content: space-between; font-size: 13px; font-weight: 700; margin-bottom: 6px; }
    .diag-bar { height: 6px; border-radius: 999px; background: var(--border); overflow: hidden; margin-bottom: 8px; }
    .diag-fill { height: 100%; width: 0%; transition: width 0.3s ease; }
    .diag-links { font-size: 12px; display: flex; justify-content: space-between; gap: 8px; }
  </style>"""

    # 分章任务表行
    task_rows = []
    for lab in LAB_META:
        doc_info = mapping[lab["doc_rel"]]
        rel_doc = os.path.relpath(SITE_BASE / doc_info["out_rel"], out_dir).replace("\\", "/")
        task_rows.append(
            f"<tr>"
            f"<td>{html.escape(lab['chapter'])}</td>"
            f"<td><a href=\"{rel_doc}\">{html.escape(doc_info['short'])}</a></td>"
            f"<td><a href=\"labs/{lab['stem']}.html\"><code>{html.escape(lab['stem'])}.py</code></a></td>"
            f"<td>{html.escape(lab['summary'])}</td>"
            f"</tr>"
        )

    filter_btns = ['<button class="f-btn active" data-cat="all" type="button">全部 30 题</button>']
    for cat in quiz["categories"]:
        filter_btns.append(f'<button class="f-btn" data-cat="{html.escape(cat["id"])}" type="button">{html.escape(cat["name"])}</button>')

    main_html = f"""
      <span class="chapter-chip">在线练习中心 · 选择题自测与源码任务清单</span>
      <article class="article-body">
        <h1>深度学习原理自测与分章练习任务</h1>
        <p>本练习中心采用双层设计：上方提供覆盖第 00 至第 13 章核心推导与工程易错点的 30 道互动选择题，答题后实时显示原理解析与板块掌握情况；下方汇总全部 17 份实验源码与专栏课后手算习题入口。</p>

        <h2>一、全课程 30 题互动原理自测</h2>
        <div class="quiz-hud">
          <div class="hud-row">
            <div class="hud-stats">
              <span>已作答：<strong id="hudAnswered">0</strong> / 30</span>
              <span>答对：<strong id="hudCorrect" style="color:var(--green);">0</strong></span>
              <span>答错：<strong id="hudWrong" style="color:var(--red);">0</strong></span>
              <span>正确率：<strong id="hudPct">0%</strong></span>
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
              <button class="nav-pill" id="btnOnlyWrong" type="button">仅刷错题 (0)</button>
              <button class="nav-pill" id="btnResetQuiz" type="button">重置作答</button>
            </div>
          </div>
          <div class="hud-track"><div class="hud-fill" id="hudProgressFill"></div></div>
        </div>

        <div class="filter-row" id="filterBar">
          {"".join(filter_btns)}
        </div>

        <div id="quizList"></div>

        <div class="diag-box">
          <div class="hud-row" style="margin-bottom:6px;">
            <strong style="font-size:15px;">分模块掌握诊断</strong>
            <span id="diagSummaryText" style="font-size:13.5px;color:var(--muted);">开始作答后自动生成各模块正确率与推荐复习入口</span>
          </div>
          <div class="diag-grid" id="diagGrid"></div>
        </div>

        <h2>二、分章节手算练习与配套源码任务清单</h2>
        <p>每篇专栏文章末尾均附有 3–4 道可折叠解析的手算推导与改错思考题。建议配合下表逐章手推并运行对应脚本：</p>
        <div class="table-scroll">
          <table>
            <thead>
              <tr><th>所属章节</th><th>专栏文章与课后题</th><th>配套 NumPy 源码</th><th>实验与验证目标</th></tr>
            </thead>
            <tbody>
              {"".join(task_rows)}
            </tbody>
          </table>
        </div>
      </article>
"""

    quiz_json = json.dumps(quiz, ensure_ascii=False)
    refs_json = json.dumps(cat_refs, ensure_ascii=False)
    # 严禁内联 <script> 出现裸 `$`
    assert "$" not in quiz_json and "$" not in refs_json, "Raw dollar sign found in quiz JSON!"

    extra_body = (
        "<script>\n"
        "(function () {\n"
        "  var DATA = " + quiz_json + ";\n"
        "  var REFS = " + refs_json + ";\n"
        "  var CATEGORIES = DATA.categories;\n"
        "  var QUESTIONS = DATA.questions;\n"
        "  var answers = {};\n"
        "  var activeCat = 'all';\n"
        "  var onlyWrong = false;\n\n"
        "  function renderMath(el) {\n"
        "    if (typeof window.renderMathInElement !== 'function' || !el) return;\n"
        "    var DOL = String.fromCharCode(36);\n"
        "    try {\n"
        "      window.renderMathInElement(el, {\n"
        "        delimiters: [\n"
        "          { left: DOL + DOL, right: DOL + DOL, display: true },\n"
        "          { left: '\\\\[', right: '\\\\]', display: true },\n"
        "          { left: DOL, right: DOL, display: false },\n"
        "          { left: '\\\\(', right: '\\\\)', display: false }\n"
        "        ],\n"
        "        throwOnError: false\n"
        "      });\n"
        "    } catch (e) {}\n"
        "  }\n\n"
        "  function updateHudAndDiag() {\n"
        "    var total = QUESTIONS.length, answered = 0, correct = 0, wrong = 0;\n"
        "    var catStats = {};\n"
        "    for (var c = 0; c < CATEGORIES.length; c++) {\n"
        "      catStats[CATEGORIES[c].id] = { total: 0, answered: 0, correct: 0 };\n"
        "    }\n"
        "    for (var i = 0; i < QUESTIONS.length; i++) {\n"
        "      var q = QUESTIONS[i];\n"
        "      catStats[q.cat].total += 1;\n"
        "      if (Object.prototype.hasOwnProperty.call(answers, q.id)) {\n"
        "        answered += 1;\n"
        "        catStats[q.cat].answered += 1;\n"
        "        if (answers[q.id] === q.ans) { correct += 1; catStats[q.cat].correct += 1; }\n"
        "        else { wrong += 1; }\n"
        "      }\n"
        "    }\n"
        "    var pct = answered > 0 ? Math.round((correct / answered) * 100) : 0;\n"
        "    document.getElementById('hudAnswered').textContent = String(answered);\n"
        "    document.getElementById('hudCorrect').textContent = String(correct);\n"
        "    document.getElementById('hudWrong').textContent = String(wrong);\n"
        "    document.getElementById('hudPct').textContent = pct + '%';\n"
        "    document.getElementById('hudProgressFill').style.width = ((answered / total) * 100).toFixed(1) + '%';\n"
        "    var btnWrong = document.getElementById('btnOnlyWrong');\n"
        "    if (btnWrong) btnWrong.textContent = onlyWrong ? '返回全部题目' : '仅刷错题 (' + wrong + ')';\n\n"
        "    var grid = document.getElementById('diagGrid');\n"
        "    if (!grid) return;\n"
        "    grid.innerHTML = '';\n"
        "    var weakName = '', weakAcc = 101;\n"
        "    for (var j = 0; j < CATEGORIES.length; j++) {\n"
        "      var cat = CATEGORIES[j], st = catStats[cat.id];\n"
        "      var rate = st.answered > 0 ? Math.round((st.correct / st.answered) * 100) : 0;\n"
        "      var barPct = Math.round((st.correct / st.total) * 100);\n"
        "      if (st.answered > 0 && rate < weakAcc) { weakAcc = rate; weakName = cat.name; }\n"
        "      var col = st.answered === 0 ? 'var(--muted)' : (rate >= 80 ? 'var(--green)' : (rate >= 60 ? 'var(--yellow)' : 'var(--red)'));\n"
        "      var rf = REFS[cat.id] || {};\n"
        "      var div = document.createElement('div');\n"
        "      div.className = 'diag-item';\n"
        "      div.innerHTML =\n"
        "        '<div class=\"diag-top\"><span>' + cat.name + '</span><span style=\"color:' + col + ';\">' + st.correct + '/' + st.total + (st.answered > 0 ? ' (' + rate + '%)' : '') + '</span></div>' +\n"
        "        '<div class=\"diag-bar\"><div class=\"diag-fill\" style=\"width:' + barPct + '%;background:' + col + ';\"></div></div>';\n"
        "      var linksDiv = document.createElement('div');\n"
        "      linksDiv.className = 'diag-links';\n"
        "      var aDoc = document.createElement('a');\n"
        "      aDoc.href = rf.doc || '#';\n"
        "      aDoc.textContent = rf.doc_label || '';\n"
        "      var aLab = document.createElement('a');\n"
        "      aLab.href = rf.lab || '#';\n"
        "      aLab.textContent = rf.lab_label || '';\n"
        "      linksDiv.appendChild(aDoc);\n"
        "      linksDiv.appendChild(aLab);\n"
        "      div.appendChild(linksDiv);\n"
        "      grid.appendChild(div);\n"
        "    }\n"
        "    var sumEl = document.getElementById('diagSummaryText');\n"
        "    if (sumEl) {\n"
        "      if (answered === 0) sumEl.textContent = '开始作答后自动生成各模块正确率与推荐复习入口';\n"
        "      else if (wrong === 0 && answered === total) { sumEl.textContent = '30 题全部答对，可结合下方源码清单手动复现关键模块'; sumEl.style.color = 'var(--green)'; }\n"
        "      else if (weakName && weakAcc < 80) { sumEl.textContent = '薄弱模块：' + weakName + '（正确率 ' + weakAcc + '%），可点击对应文章或源码链接复习'; sumEl.style.color = 'var(--orange)'; }\n"
        "      else { sumEl.textContent = '当前整体正确率 ' + pct + '%'; sumEl.style.color = 'var(--accent)'; }\n"
        "    }\n"
        "  }\n\n"
        "  function renderQuiz() {\n"
        "    var list = document.getElementById('quizList');\n"
        "    if (!list) return;\n"
        "    list.innerHTML = '';\n"
        "    var visible = QUESTIONS.filter(function (q) {\n"
        "      if (activeCat !== 'all' && q.cat !== activeCat) return false;\n"
        "      if (onlyWrong && (!Object.prototype.hasOwnProperty.call(answers, q.id) || answers[q.id] === q.ans)) return false;\n"
        "      return true;\n"
        "    });\n"
        "    if (visible.length === 0) {\n"
        "      list.innerHTML = '<div style=\"text-align:center;padding:28px;color:var(--muted);\">' + (onlyWrong ? '当前没有未纠正的错题。' : '当前分类下暂无题目。') + '</div>';\n"
        "      updateHudAndDiag(); return;\n"
        "    }\n"
        "    var LETTERS = ['A', 'B', 'C', 'D'];\n"
        "    visible.forEach(function (q) {\n"
        "      var hasAns = Object.prototype.hasOwnProperty.call(answers, q.id);\n"
        "      var chosen = answers[q.id];\n"
        "      var isRight = hasAns && chosen === q.ans;\n"
        "      var card = document.createElement('div');\n"
        "      card.className = 'q-card' + (hasAns ? (isRight ? ' correct' : ' wrong') : '');\n"
        "      var stText = !hasAns ? '<span class=\"q-status\" style=\"color:var(--muted);\">待作答</span>'\n"
        "        : (isRight ? '<span class=\"q-status\" style=\"color:var(--green);\">回答正确</span>'\n"
        "                   : '<span class=\"q-status\" style=\"color:var(--red);\">回答错误（参考答案：' + LETTERS[q.ans] + '）</span>');\n"
        "      card.innerHTML = '<div class=\"q-head\"><span class=\"q-tag\">Q' + String(q.id).padStart(2, '0') + ' · ' + q.ch + '</span>' + stText + '</div>';\n"
        "      var stem = document.createElement('div'); stem.className = 'q-stem'; stem.innerHTML = q.q; card.appendChild(stem);\n"
        "      var opts = document.createElement('div'); opts.className = 'q-opts';\n"
        "      q.opts.forEach(function (optText, optIdx) {\n"
        "        var btn = document.createElement('button');\n"
        "        btn.type = 'button'; btn.className = 'opt-btn';\n"
        "        btn.innerHTML = '<strong>' + LETTERS[optIdx] + '.</strong> ' + optText;\n"
        "        if (hasAns) {\n"
        "          btn.disabled = true;\n"
        "          if (optIdx === q.ans) btn.classList.add('opt-correct');\n"
        "          else if (optIdx === chosen) btn.classList.add('opt-wrong');\n"
        "        } else {\n"
        "          btn.addEventListener('click', function () { answers[q.id] = optIdx; renderQuiz(); });\n"
        "        }\n"
        "        opts.appendChild(btn);\n"
        "      });\n"
        "      card.appendChild(opts);\n"
        "      var exp = document.createElement('div');\n"
        "      exp.className = 'q-exp' + (hasAns ? ' show' : '');\n"
        "      exp.innerHTML = '<strong>原理解析：</strong>' + q.exp;\n"
        "      card.appendChild(exp);\n"
        "      list.appendChild(card);\n"
        "    });\n"
        "    renderMath(list);\n"
        "    updateHudAndDiag();\n"
        "  }\n\n"
        "  window.addEventListener('DOMContentLoaded', function () {\n"
        "    var fBtns = document.querySelectorAll('#filterBar .f-btn');\n"
        "    fBtns.forEach(function (btn) {\n"
        "      btn.addEventListener('click', function () {\n"
        "        activeCat = btn.getAttribute('data-cat') || 'all';\n"
        "        fBtns.forEach(function (b) { b.classList.remove('active'); });\n"
        "        btn.classList.add('active');\n"
        "        renderQuiz();\n"
        "      });\n"
        "    });\n"
        "    var bW = document.getElementById('btnOnlyWrong');\n"
        "    if (bW) bW.addEventListener('click', function () { onlyWrong = !onlyWrong; renderQuiz(); });\n"
        "    var bR = document.getElementById('btnResetQuiz');\n"
        "    if (bR) bR.addEventListener('click', function () {\n"
        "      answers = {}; onlyWrong = false; activeCat = 'all';\n"
        "      fBtns.forEach(function (b) { b.classList.toggle('active', b.getAttribute('data-cat') === 'all'); });\n"
        "      renderQuiz();\n"
        "    });\n"
        "    renderQuiz();\n"
        "  });\n"
        "})();\n"
        "</script>"
    )

    render_shell_page(
        title="在线练习中心（30 题自测与分章实验）",
        crumb="在线练习中心",
        out_rel=out_rel,
        sidebar_chapter="源码与在线练习",
        main_html=main_html,
        extra_head=extra_head,
        extra_body=extra_body,
        use_katex=True,
    )


def build_root_portal(mapping: dict):
    """生成清爽亮色技术专栏风格的根目录门户 index.html"""
    href_overview = mapping["README.md"]["out_rel"]
    href_labs = OUT_PREFIX + "labs/index.html"
    href_ex = OUT_PREFIX + "exercises.html"
    href_00_0 = mapping["docs/00_数学直觉与前置准备/00_0_大一数学翻译官_高级数学符号拆解与基础语言推理.md"]["out_rel"]
    href_00_1 = mapping["docs/00_数学直觉与前置准备/00_1_微积分与链式法则_从斜率到梯度.md"]["out_rel"]
    href_06_1 = mapping["docs/06_注意力机制与Transformer/06_1_自注意力机制_QKV直觉与除以根号dk的概率方差证明.md"]["out_rel"]
    href_formula = mapping["docs/深度学习公式与推导速查圣经.md"]["out_rel"]
    mode_tag = "面向大一大二本科生 · 在线网页专栏 + 纯 NumPy 源码 + 双层练习" if ONLINE_MODE else "面向大一大二本科生 · 离线 HTML 专栏 + 纯 NumPy 源码 + 双层练习"
    footer_line = (
        '开源仓库与原始 Markdown / 纯 NumPy 代码见 <a href="https://github.com/hqy031002/dl-math-blog" style="color:var(--accent);">GitHub: hqy031002/dl-math-blog</a>'
        if ONLINE_MODE
        else '原始 Markdown 讲义位于 <code>docs/</code> · 可运行 NumPy 脚本位于 <code>code_labs/</code> · 离线网页版位于 <code>docs_html/</code>'
    )

    chapter_cards = []
    for ch_title, entries in CHAPTER_GROUPS:
        if ch_title == "总览与速查":
            continue
        first_short, first_src = entries[0]
        first_href = mapping[first_src]["out_rel"]
        links_html = "".join(
            f'<a class="ch-sub-link" href="{mapping[src]["out_rel"]}">{html.escape(short)}</a>'
            for short, src in entries
        )
        chapter_cards.append(
            f'<div class="ch-card">'
            f'  <div class="ch-card-head"><a href="{first_href}">{html.escape(ch_title)}</a><span>{len(entries)} 篇</span></div>'
            f'  <div class="ch-card-links">{links_html}</div>'
            f'</div>'
        )

    root_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>深度学习原理与数学推导 — 本科生离线网页版技术专栏</title>
  <style>
    :root {{
      --bg: #f5f6f7;
      --surface: #ffffff;
      --surface-2: #f8fafc;
      --border: #e5e7eb;
      --text: #222226;
      --text-strong: #111827;
      --muted: #555666;
      --accent: #1d4ed8;
      --accent-soft: rgba(29, 78, 216, 0.08);
      --green: #047857;
      --green-soft: rgba(4, 120, 87, 0.08);
      --shadow: 0 2px 12px rgba(15, 23, 42, 0.05);
    }}
    body.dark-theme {{
      --bg: #0b1120;
      --surface: #111b30;
      --surface-2: #182338;
      --border: rgba(148, 163, 184, 0.20);
      --text: #e2e8f0;
      --text-strong: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-soft: rgba(56, 189, 248, 0.12);
      --green: #34d399;
      --green-soft: rgba(52, 211, 153, 0.10);
      --shadow: 0 18px 42px rgba(0, 0, 0, 0.42);
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.75;
    }}
    .topbar {{
      position: sticky; top: 0; z-index: 100; background: var(--surface); border-bottom: 1px solid var(--border);
      padding: 10px 24px; display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap;
    }}
    .brand {{ font-size: 16px; font-weight: 800; color: var(--text-strong); }}
    .nav-row {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
    .nav-btn {{
      padding: 5px 12px; border-radius: 8px; border: 1px solid var(--border); background: var(--surface-2);
      color: var(--text); text-decoration: none; font-size: 13px; font-weight: 600; cursor: pointer; font-family: inherit;
    }}
    .nav-btn:hover {{ border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }}
    .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px 20px 64px; }}
    .hero {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
      padding: 32px 30px; box-shadow: var(--shadow); margin-bottom: 24px;
    }}
    .hero-tag {{
      display: inline-block; padding: 3px 10px; border-radius: 6px; font-size: 12.5px; font-weight: 700;
      color: var(--accent); background: var(--accent-soft); margin-bottom: 12px;
    }}
    .hero h1 {{ font-size: clamp(24px, 3.2vw, 34px); color: var(--text-strong); margin-bottom: 10px; line-height: 1.3; }}
    .hero p {{ color: var(--muted); font-size: 15.5px; max-width: 820px; margin-bottom: 18px; }}
    .stats {{ display: flex; flex-wrap: wrap; gap: 10px; }}
    .stat {{ padding: 6px 14px; border-radius: 8px; background: var(--surface-2); border: 1px solid var(--border); font-size: 13.5px; font-weight: 600; }}
    .stat span {{ color: var(--accent); font-weight: 800; margin-right: 4px; }}
    .grid3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 18px; margin-bottom: 24px; }}
    .portal-card {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 22px 22px;
      text-decoration: none; color: inherit; display: flex; flex-direction: column; justify-content: space-between;
      box-shadow: var(--shadow); transition: border-color 0.16s, transform 0.16s;
    }}
    .portal-card:hover {{ border-color: var(--accent); transform: translateY(-2px); }}
    .portal-card h2 {{ font-size: 18.5px; color: var(--text-strong); margin-bottom: 8px; }}
    .portal-card p {{ font-size: 14px; color: var(--muted); margin-bottom: 14px; }}
    .portal-cta {{ font-size: 13.5px; font-weight: 700; color: var(--accent); }}
    .section-title {{ font-size: 18px; font-weight: 700; color: var(--text-strong); margin: 22px 0 12px; padding-left: 10px; border-left: 4px solid var(--accent); }}
    .quick-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; margin-bottom: 24px; }}
    .mini-card {{
      display: block; padding: 15px 17px; border-radius: 10px; background: var(--surface); border: 1px solid var(--border);
      text-decoration: none; color: inherit; box-shadow: var(--shadow); transition: border-color 0.16s;
    }}
    .mini-card:hover {{ border-color: var(--accent); }}
    .mini-card strong {{ display: block; font-size: 14.5px; color: var(--accent); margin-bottom: 5px; }}
    .mini-card span {{ font-size: 13px; color: var(--muted); }}
    .ch-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 16px; }}
    .ch-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; box-shadow: var(--shadow); }}
    .ch-card-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; padding-bottom: 8px; border-bottom: 1px solid var(--border); }}
    .ch-card-head a {{ font-size: 15px; font-weight: 700; color: var(--text-strong); text-decoration: none; }}
    .ch-card-head a:hover {{ color: var(--accent); }}
    .ch-card-head span {{ font-size: 12px; color: var(--muted); background: var(--surface-2); padding: 2px 8px; border-radius: 6px; }}
    .ch-card-links {{ display: flex; flex-direction: column; gap: 5px; }}
    .ch-sub-link {{ font-size: 13.5px; color: var(--muted); text-decoration: none; padding: 3px 6px; border-radius: 5px; }}
    .ch-sub-link:hover {{ color: var(--accent); background: var(--accent-soft); }}
    footer {{ text-align: center; margin-top: 40px; color: var(--muted); font-size: 13px; }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">深度学习原理与数学推导专栏（网页版）</div>
    <nav class="nav-row">
      <a class="nav-btn" href="{href_overview}">技术专栏</a>
      <a class="nav-btn" href="{href_labs}">配套源码</a>
      <a class="nav-btn" href="{href_ex}">在线练习</a>
      <button class="nav-btn" id="btnPortalTheme" type="button">暗色模式</button>
    </nav>
  </header>

  <div class="wrap">
    <section class="hero">
      <div class="hero-tag">{mode_tag}</div>
      <h1>人工智能与深度学习：原理、数学推导与代码实现</h1>
      <p>从大一《高等数学》《线性代数》《概率论》出发，系统推导线性回归、反向传播、CNN/ResNet、LSTM、Transformer、扩散模型、PPO/GRPO 强化学习与 FlashAttention 的数学原理与工程实现，配套 37 张原理动图与 17 份纯 NumPy 代码实验。</p>
      <div class="stats">
        <div class="stat"><span>14</span>个章节模块</div>
        <div class="stat"><span>49</span>篇 HTML 专栏文章</div>
        <div class="stat"><span>17</span>份可运行纯 NumPy 源码</div>
        <div class="stat"><span>30</span>道在线交互自测题</div>
        <div class="stat"><span>37</span>张原理动态图</div>
      </div>
    </section>

    <section class="grid3">
      <a class="portal-card" href="{href_overview}">
        <div>
          <h2>一、技术专栏文章（49 篇）</h2>
          <p>按技术博客三栏布局排版：左侧章节目录，中间正文推导与代码高亮，右侧页面大纲，内置 35 条数学符号速查抽屉与本地 KaTeX 渲染。</p>
        </div>
        <div class="portal-cta">进入专栏总览 →</div>
      </a>

      <a class="portal-card" href="{href_labs}">
        <div>
          <h2>二、配套源码库（17 份脚本）</h2>
          <p>全部 pure Python / NumPy 教学脚本的高亮在线阅读页，附带运行命令、行数索引及与原理章节的互链，不依赖深度学习框架即可实测。</p>
        </div>
        <div class="portal-cta">浏览全部配套源码 →</div>
      </a>

      <a class="portal-card" href="{href_ex}" style="border-color: rgba(4, 120, 87, 0.35);">
        <div>
          <h2>三、在线练习中心</h2>
          <p>汇总 30 道横跨全书的交互式选择题（即时判分、原理解析、错题重刷与按章诊断），以及分章节手算练习和实验代码任务清单。</p>
        </div>
        <div class="portal-cta" style="color: var(--green);">进入练习中心 →</div>
      </a>
    </section>

    <h2 class="section-title">核心推荐入口</h2>
    <section class="quick-row">
      <a class="mini-card" href="{href_00_0}">
        <strong>00.0 常见数学符号拆解</strong>
        <span>拆解 ∇、⊙、𝔼、KL、Lipschitz 等 35 个常见符号的数学定义与算例</span>
      </a>
      <a class="mini-card" href="{href_00_1}">
        <strong>00.1 微积分与链式法则</strong>
        <span>全微分方向导数证明、计算图分岔手算、梯度下降更新与数值梯度校验</span>
      </a>
      <a class="mini-card" href="{href_06_1}">
        <strong>06.1 自注意力机制与方差缩放</strong>
        <span>QKV 检索接口、Var(qᵀk)=d_k 概率方差证明与三词矩阵完整手算</span>
      </a>
      <a class="mini-card" href="{href_formula}">
        <strong>深度学习公式与推导速查手册</strong>
        <span>汇集全书 96 条核心公式、矩阵维度匹配规则与训练显存速查表</span>
      </a>
    </section>

    <h2 class="section-title">全 14 章专栏文章快速目录</h2>
    <section class="ch-grid">
      {"".join(chapter_cards)}
    </section>

    <footer>
      <p>{footer_line}</p>
    </footer>
  </div>

  <script>
    (function () {{
      var btn = document.getElementById('btnPortalTheme');
      function sync() {{
        if (btn) btn.textContent = document.body.classList.contains('dark-theme') ? '亮色模式' : '暗色模式';
      }}
      try {{ if (localStorage.getItem('dl_theme') === 'dark') document.body.classList.add('dark-theme'); }} catch (e) {{}}
      sync();
      if (btn) btn.addEventListener('click', function () {{
        document.body.classList.toggle('dark-theme');
        sync();
        try {{ localStorage.setItem('dl_theme', document.body.classList.contains('dark-theme') ? 'dark' : 'light'); }} catch (e) {{}}
      }});
    }})();
  </script>
</body>
</html>
"""
    (SITE_BASE / "index.html").write_text(root_html, encoding="utf-8")


def build_404_page():
    """生成在线版 404.html（适配任意深度的错误 URL）"""
    base = BASE_URL.rstrip("/") + "/"
    not_found_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>页面未找到 (404) — 深度学习技术专栏</title>
  <style>
    :root {{ --bg:#f5f6f7; --surface:#ffffff; --border:#e5e7eb; --text:#222226; --muted:#555666; --accent:#1d4ed8; }}
    body.dark-theme {{ --bg:#0b1120; --surface:#111b30; --border:rgba(148,163,184,0.20); --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; }}
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{ font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); min-height:100vh; display:flex; align-items:center; justify-content:center; padding:24px; }}
    .card {{ max-width:520px; width:100%; background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:32px 28px; text-align:center; }}
    h1 {{ font-size:42px; color:var(--accent); margin-bottom:8px; }}
    p {{ color:var(--muted); margin-bottom:22px; line-height:1.7; font-size:15px; }}
    .links {{ display:flex; flex-wrap:wrap; justify-content:center; gap:10px; }}
    a {{ padding:8px 14px; border-radius:8px; border:1px solid var(--border); color:var(--text); text-decoration:none; font-size:14px; font-weight:600; }}
    a.primary {{ background:var(--accent); color:#ffffff; border-color:var(--accent); }}
  </style>
</head>
<body>
  <div class="card">
    <h1>404</h1>
    <p>当前访问的地址不存在或已更换为英文短路径，请通过下方入口回到专栏首页或对应模块。</p>
    <div class="links">
      <a class="primary" href="{base}">返回专栏首页</a>
      <a href="{base}overview.html">技术专栏目录</a>
      <a href="{base}labs/index.html">配套源码库</a>
      <a href="{base}exercises.html">在线练习中心</a>
    </div>
  </div>
  <script>
    (function () {{
      try {{ if (localStorage.getItem('dl_theme') === 'dark') document.body.classList.add('dark-theme'); }} catch (e) {{}}
    }})();
  </script>
</body>
</html>
"""
    (SITE_BASE / "404.html").write_text(not_found_html, encoding="utf-8")


def copy_online_static_assets():
    """在线打包时将 GIF 动图与 KaTeX 离线引擎复制到 dist/ 并生成 .nojekyll"""
    if SITE_BASE.exists():
        shutil.rmtree(SITE_BASE)
    SITE_BASE.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "assets/gifs", SITE_BASE / "assets/gifs")
    shutil.copytree(ROOT / "assets/vendor/katex", SITE_BASE / "assets/vendor/katex")
    (SITE_BASE / ".nojekyll").write_text("", encoding="utf-8")


def build_all_pages(online: bool = False, base_url: str = "/dl-math-blog/"):
    global SITE_BASE, DOCS_OUT, OUT_PREFIX, ONLINE_MODE, BASE_URL
    ONLINE_MODE = online
    BASE_URL = base_url
    if online:
        SITE_BASE = ROOT / "dist"
        DOCS_OUT = SITE_BASE
        OUT_PREFIX = ""
        copy_online_static_assets()
    else:
        SITE_BASE = ROOT
        DOCS_OUT = ROOT / "docs_html"
        OUT_PREFIX = "docs_html/"
        DOCS_OUT.mkdir(parents=True, exist_ok=True)

    write_reader_assets()
    items, mapping = build_doc_mapping()
    lab_map = build_lab_mapping()

    for idx, item in enumerate(items):
        src_path = ROOT / item["src_rel"]
        out_dir = (SITE_BASE / item["out_rel"]).parent

        raw_md = src_path.read_text(encoding="utf-8")
        body_html, toc_html = protect_and_render_markdown(raw_md)
        body_html = rewrite_links_in_html(body_html, item["src_rel"], item["out_rel"], mapping, lab_map)

        prev_html = '<div class="pager-card" style="opacity:0.45;"><span>专栏起点</span><strong>已经是第一篇</strong></div>'
        if idx > 0:
            prv = items[idx - 1]
            p_href = os.path.relpath(SITE_BASE / prv["out_rel"], out_dir).replace("\\", "/")
            prev_html = f'<a class="pager-card" href="{p_href}"><span>← 上一篇</span><strong>{html.escape(prv["short"])}</strong></a>'

        next_html = '<div class="pager-card" style="opacity:0.45;"><span>专栏末尾</span><strong>全书完结</strong></div>'
        if idx + 1 < len(items):
            nxt = items[idx + 1]
            n_href = os.path.relpath(SITE_BASE / nxt["out_rel"], out_dir).replace("\\", "/")
            next_html = f'<a class="pager-card" href="{n_href}" style="text-align:right;"><span>下一篇 →</span><strong>{html.escape(nxt["short"])}</strong></a>'

        main_html = f"""
      <span class="chapter-chip">{html.escape(item["chapter"])}</span>
      <article class="article-body">
        {body_html}
      </article>
      <nav class="pager">
        {prev_html}
        {next_html}
      </nav>
"""
        render_shell_page(
            title=item["title"],
            crumb=f"{item['chapter']} / {item['short']}",
            out_rel=item["out_rel"],
            sidebar_chapter=item["chapter"],
            main_html=main_html,
            right_toc_html=toc_html,
            use_katex=True,
        )

    build_labs_pages(mapping)
    build_exercises_page(mapping)
    build_root_portal(mapping)
    if online:
        build_404_page()
        print(f"[OK] Built online site in dist/: {len(items)} articles + {len(LAB_META)+1} lab pages + exercises.html + index.html + 404.html + .nojekyll")
    else:
        print(f"[OK] Built {len(items)} article pages + {len(LAB_META)+1} lab pages + exercises.html + root index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build local docs_html/ or online dist/ static site.")
    parser.add_argument("--online", action="store_true", help="Build self-contained online site under dist/ with English short URLs.")
    parser.add_argument("--base-url", default="/dl-math-blog/", help="Base path used by 404.html links in online mode.")
    args = parser.parse_args()
    build_all_pages(online=args.online, base_url=args.base_url)
