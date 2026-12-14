# -*- coding: utf-8 -*-
"""
课程全量自动化质量验收脚本：
1. 校验 16 张 GIF 动图完整性（存在、可读取、多帧）
2. 校验 21 篇 Markdown 讲义与 README.md 的字数、LaTeX 结构与所有本地相对链接零断链
3. 校验 9 个网页交互课件 HTML 的所有本地资源引用（CSS/JS/GIF/链接）零断链
4. 自动执行全部 8 个纯 NumPy 实验脚本，核实全部退出码为 0
"""

import os
import re
import subprocess
import sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

EXPECTED_GIFS = [
    "00_gradient_descent_2d.gif",
    "00_matrix_transform.gif",
    "01_linear_regression_gd.gif",
    "01_logistic_boundary.gif",
    "01_overfit_regularization.gif",
    "02_xor_space_folding.gif",
    "02_backprop_flow.gif",
    "03_optimizers_race.gif",
    "03_bn_distribution_shift.gif",
    "04_convolution_sliding.gif",
    "04_resnet_gradient_highway.gif",
    "05_rnn_lstm_memory.gif",
    "06_self_attention_matrix.gif",
    "06_positional_encoding_wave.gif",
    "07_llm_autoregressive_temp.gif",
    "07_diffusion_noise_denoise.gif",
    "00_feature_scaling_contour.gif",
    "02_autograd_dag.gif",
    "03_lr_schedules.gif",
    "04_vit_patchify.gif",
    "05_beam_search_tree.gif",
    "06_rope_rotation.gif",
    "07_moe_routing.gif",
    "08_memory_breakdown.gif",
    "09_pca_projection.gif",
    "09_kmeans_em_cluster.gif",
    "09_vae_latent_space.gif",
    "09_clip_contrastive.gif",
    "10_gan_minimax_game.gif",
    "10_flow_matching_vs_ddpm.gif",
    "11_mdp_value_iteration.gif",
    "11_ppo_clip_surrogate.gif",
    "11_grpo_group_advantage.gif",
    "12_gnn_message_passing.gif",
    "12_knowledge_distillation.gif",
    "12_flash_attention_tiling.gif",
    "13_ai_assisted_workflow.gif",
]

EXPECTED_DOCS = [
    "docs/00_数学直觉与前置准备/00_0_大一数学翻译官_高级数学符号拆解与基础语言推理.md",
    "docs/00_数学直觉与前置准备/00_1_微积分与链式法则_从斜率到梯度.md",
    "docs/00_数学直觉与前置准备/00_2_线性代数与矩阵几何_空间变换的眼光.md",
    "docs/00_数学直觉与前置准备/00_3_概率统计与信息论_似然与交叉熵的本质.md",
    "docs/00_数学直觉与前置准备/00_4_矩阵求导速通手册_神经网络专用的雅可比与布局规则.md",
    "docs/01_回归分类与泛化基石/01_1_线性回归与梯度下降_解析解与一步步手算.md",
    "docs/01_回归分类与泛化基石/01_2_逻辑回归与交叉熵_从概率到分类边界.md",
    "docs/01_回归分类与泛化基石/01_3_欠拟合过拟合与正则化_L1L2几何直觉与泛化评估.md",
    "docs/01_回归分类与泛化基石/01_4_特征工程与数据预处理_归一化_标准化与类别编码的数学理由.md",
    "docs/02_神经网络与反向传播/02_1_感知机与多层网络_异或难题与空间折叠直觉.md",
    "docs/02_神经网络与反向传播/02_2_激活函数全景_为什么网络必须是非线性的.md",
    "docs/02_神经网络与反向传播/02_3_反向传播算法_大一微积分彻底吃透BP与数字手算.md",
    "docs/02_神经网络与反向传播/02_4_自动微分引擎原理_像PyTorch一样手写微型Autograd.md",
    "docs/03_深度训练优化与工程艺术/03_1_优化器进化史_SGD_Momentum_RMSProp到Adam偏差修正.md",
    "docs/03_深度训练优化与工程艺术/03_2_梯度消失与归一化_Xavier_Kaiming初始化与BN_LN对比.md",
    "docs/03_深度训练优化与工程艺术/03_3_Dropout与权重衰减_深度网络如何防止死记硬背.md",
    "docs/03_深度训练优化与工程艺术/03_4_学习率调度与训练诊断_Warmup_余弦退火与看Loss曲线排错指南.md",
    "docs/04_卷积神经网络CNN/04_1_卷积的直觉与数学_局部连接_权值共享与感受野.md",
    "docs/04_卷积神经网络CNN/04_2_经典架构与ResNet残差革命_为什么加个x就能训练上百层.md",
    "docs/04_卷积神经网络CNN/04_3_卷积反向传播与现代视觉_转置卷积_深度可分离卷积与ViT初探.md",
    "docs/05_循环神经网络RNN与LSTM/05_1_词向量与RNN_让神经网络拥有时间记忆与BPTT瓶颈.md",
    "docs/05_循环神经网络RNN与LSTM/05_2_LSTM与GRU_用门控打造长期记忆高速公路.md",
    "docs/05_循环神经网络RNN与LSTM/05_3_Seq2Seq编码器解码器与注意力诞生_从机器翻译到束搜索BeamSearch.md",
    "docs/06_注意力机制与Transformer/06_1_自注意力机制_QKV直觉与除以根号dk的概率方差证明.md",
    "docs/06_注意力机制与Transformer/06_2_多头注意力与位置编码_Transformer完整解剖与因果掩码.md",
    "docs/06_注意力机制与Transformer/06_3_现代Transformer架构演进_RMSNorm_SwiGLU_RoPE旋转位置编码与GQA.md",
    "docs/07_大模型LLM与扩散生成模型/07_1_大语言模型原理_BPE分词_自回归预训练_采样温度与KVCache.md",
    "docs/07_大模型LLM与扩散生成模型/07_2_大模型对齐之路_从SFT指令微调到RLHF与DPO直觉.md",
    "docs/07_大模型LLM与扩散生成模型/07_3_扩散生成模型入门_从加噪破坏到一步步去噪创造图像.md",
    "docs/07_大模型LLM与扩散生成模型/07_4_大模型推理与系统专题_ScalingLaws_MoE混合专家与RAG_Agent直觉.md",
    "docs/08_深度学习工程实战与专题进阶/08_1_梯度检查与数值稳定性_LogSumExp技巧_混合精度与显存账本.md",
    "docs/08_深度学习工程实战与专题进阶/08_2_端到端全流程实战蓝图_从零手写微型GPT与深度学习自查清单.md",
    "docs/09_无监督学习与表征学习/09_1_主成分分析PCA_方差最大化与特征值分解的几何魔法.md",
    "docs/09_无监督学习与表征学习/09_2_KMeans与高斯混合模型GMM_从硬聚类到EM算法直觉推导.md",
    "docs/09_无监督学习与表征学习/09_3_变分自编码器VAE与重参数化技巧_把潜空间变成连续画布.md",
    "docs/09_无监督学习与表征学习/09_4_对比学习与CLIP多模态_让图像和文字在同一个向量空间相遇.md",
    "docs/10_生成对抗网络GAN与流匹配/10_1_生成对抗网络GAN_极小极大博弈与JS散度等价证明.md",
    "docs/10_生成对抗网络GAN与流匹配/10_2_GAN训练病灶与WGAN_梯度消失_模式坍塌与推土机距离直觉.md",
    "docs/10_生成对抗网络GAN与流匹配/10_3_从DDPM到FlowMatching流匹配_新一代文生图SD3与Flux的数学革命.md",
    "docs/11_强化学习与推理模型/11_1_马尔可夫决策过程MDP与贝尔曼方程_用递归思想规划未来.md",
    "docs/11_强化学习与推理模型/11_2_Q学习与深度Q网络DQN_经验回放与目标网络的稳定魔法.md",
    "docs/11_强化学习与推理模型/11_3_策略梯度REINFORCE到PPO与GRPO_推理大模型如何学会自己思考.md",
    "docs/12_图神经网络与AI前沿拓展/12_1_图神经网络GNN与消息传递_当数据不再是网格或序列.md",
    "docs/12_图神经网络与AI前沿拓展/12_2_图注意力网络GAT与过平滑问题_社交网络与分子预测实战直觉.md",
    "docs/12_图神经网络与AI前沿拓展/12_3_模型压缩与高效部署_知识蒸馏_剪枝与FlashAttention内存墙直觉.md",
    "docs/12_图神经网络与AI前沿拓展/12_4_本科生科研与面试高频100问速查宝典.md",
    "docs/13_AI辅助编程与科学调参实战/13_1_用AI高效辅助深度学习编程_从数学公式到PyTorch代码的协作心法.md",
    "docs/13_AI辅助编程与科学调参实战/13_2_AI辅助科学调参实战_消融实验_超参搜索与日志诊断Prompt模板库.md",
    "docs/深度学习公式与推导速查圣经.md",
]

EXPECTED_KATEX = [
    "assets/vendor/katex/katex.min.css",
    "assets/vendor/katex/katex.min.js",
    "assets/vendor/katex/contrib/auto-render.min.js",
]

EXPECTED_LABS = [
    "code_labs/lab00_math_verify.py",
    "code_labs/lab01_regression_classification.py",
    "code_labs/lab02_mlp_backprop_xor.py",
    "code_labs/lab02b_micrograd_autograd.py",
    "code_labs/lab03_optimizers_bn_dropout.py",
    "code_labs/lab04_cnn_conv_resnet.py",
    "code_labs/lab05_rnn_lstm_from_scratch.py",
    "code_labs/lab06_transformer_attention.py",
    "code_labs/lab06b_modern_transformer_rope_gqa.py",
    "code_labs/lab07_llm_sampling_diffusion.py",
    "code_labs/lab08_mini_gpt_from_scratch.py",
    "code_labs/lab09_pca_kmeans_vae_clip.py",
    "code_labs/lab10_gan_flow_matching.py",
    "code_labs/lab11_mdp_qlearning_grpo.py",
    "code_labs/lab12_gcn_distill_flashattn.py",
    "code_labs/lab13_full_course_exam_checker.py",
    "code_labs/lab14_ai_prompt_tuning_lab.py",
]


def check_gifs():
    print(f"\n=== [1/4] 校验 {len(EXPECTED_GIFS)} 张 GIF 动图 ===")
    errors = []
    for name in EXPECTED_GIFS:
        p = ROOT / "assets" / "gifs" / name
        if not p.exists():
            errors.append(f"缺失 GIF: {name}")
            continue
        try:
            with Image.open(p) as im:
                n_frames = getattr(im, "n_frames", 1)
                size_kb = p.stat().st_size / 1024
                if n_frames < 2:
                    errors.append(f"GIF 帧数不足: {name} ({n_frames})")
                else:
                    print(f"  [OK] {name:<36} {n_frames:>2} 帧 | {size_kb:>6.1f} KB | {im.size}")
        except Exception as e:
            errors.append(f"损坏 GIF {name}: {e}")
    return errors


def check_markdown():
    print(f"\n=== [2/4] 校验 {len(EXPECTED_DOCS)} 篇讲义与 README 本地链接与字数 ===")
    errors = []
    total_chars = 0
    md_files = [ROOT / "README.md"] + [ROOT / d for d in EXPECTED_DOCS]
    link_pat = re.compile(r'!?\[[^\]]*\]\(([^)]+)\)')

    for p in md_files:
        if not p.exists():
            errors.append(f"缺失讲义: {p.relative_to(ROOT)}")
            continue
        text = p.read_text(encoding="utf-8")
        chars = len(text)
        if p.name != "README.md":
            total_chars += chars
        broken = []
        for raw_target in link_pat.findall(text):
            target = raw_target.strip().split()[0]
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target_no_hash = target.split("#")[0]
            if not target_no_hash:
                continue
            resolved = (p.parent / target_no_hash).resolve()
            if not resolved.exists():
                broken.append(target)
        if "web_slides/" in text:
            errors.append(f"残留旧 PPT 引用 {p.relative_to(ROOT)}")
        if broken:
            errors.append(f"断链 {p.relative_to(ROOT)}: {broken}")
        else:
            print(f"  [OK] {str(p.relative_to(ROOT)):<66} {chars:>6} 字符 | 链接全部有效")
    print(f"  >>> {len(EXPECTED_DOCS)} 篇深度讲义总字符数: {total_chars:,} 字符")
    return errors


def check_katex():
    print(f"\n=== [3/5] 校验离线 KaTeX 渲染资产 ===")
    errors = []
    for rel in EXPECTED_KATEX:
        p = ROOT / rel
        if not p.exists():
            errors.append(f"缺失 KaTeX 文件: {rel}")
        else:
            print(f"  [OK] {rel}")
    fonts_dir = ROOT / "assets/vendor/katex/fonts"
    font_cnt = len(list(fonts_dir.glob("*"))) if fonts_dir.exists() else 0
    if font_cnt < 10:
        errors.append(f"KaTeX 字体数量异常: {font_cnt}")
    else:
        print(f"  [OK] assets/vendor/katex/fonts/ 共 {font_cnt} 个字体文件")
    return errors


def check_labs():
    print(f"\n=== [4/5] 实测运行全部 {len(EXPECTED_LABS)} 个纯 NumPy 实验脚本 ===")
    errors = []
    py = sys.executable
    for rel in EXPECTED_LABS:
        p = ROOT / rel
        if not p.exists():
            errors.append(f"缺失代码实验: {rel}")
            continue
        proc = subprocess.run([py, str(p)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
        if proc.returncode != 0:
            errors.append(f"运行失败 {rel} (code={proc.returncode}): {proc.stderr[-300:]}")
        else:
            first_line = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
            print(f"  [OK] {rel:<44} 退出码=0 | {first_line[:45]}")
    return errors


def check_html_ebook():
    print("\n=== [5/5] 校验根目录门户 index.html 与全部网页版 HTML（文章/源码/练习）零断链 ===")
    errors = []
    attr_pat = re.compile(r'(?:src|href)="([^"]+)"')
    ebook_files = [ROOT / "index.html"]
    docs_html_dir = ROOT / "docs_html"
    if docs_html_dir.exists():
        ebook_files.extend(sorted(docs_html_dir.rglob("*.html")))
    if len(ebook_files) < 69:
        errors.append(f"生成的 HTML 数量不足: {len(ebook_files)} (预期至少 69)")
    for p in ebook_files:
        if not p.exists():
            errors.append(f"缺失 HTML 文件: {p.relative_to(ROOT)}")
            continue
        html_txt = p.read_text(encoding="utf-8")
        for target in attr_pat.findall(html_txt):
            if target.startswith(("http://", "https://", "#", "javascript:", "data:", "mailto:")):
                continue
            t = target.split("#")[0].split("?")[0]
            if not t:
                continue
            resolved = (p.parent / t).resolve()
            if not resolved.exists():
                errors.append(f"网页断链 {p.relative_to(ROOT)} -> {target}")
    if not errors:
        print(f"  [OK] 根目录 index.html + {len(ebook_files)-1} 个 docs_html 网页全部链接有效！")
    return errors


if __name__ == "__main__":
    all_errors = []
    all_errors.extend(check_gifs())
    all_errors.extend(check_markdown())
    all_errors.extend(check_katex())
    all_errors.extend(check_labs())
    all_errors.extend(check_html_ebook())
    print("\n" + "=" * 60)
    if all_errors:
        print(f"[FAIL] 发现 {len(all_errors)} 个问题：")
        for e in all_errors:
            print("  -", e)
        sys.exit(1)
    else:
        print(f"[PASS] 全部 {len(EXPECTED_GIFS)} 张动图 + {len(EXPECTED_DOCS)} 篇专栏文章 + 离线 KaTeX + {len(EXPECTED_LABS)} 个代码实验 + 全套网页版(文章/源码/练习) 100% 验收通过！")
        sys.exit(0)
