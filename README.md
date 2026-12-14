# 深度学习原理与数学推导专栏（本科生入门与实战指南）

> **在线网页版直接访问**：[https://hqy031002.github.io/dl-math-blog/](https://hqy031002.github.io/dl-math-blog/)

本专栏面向大一、大二理工科本科生，从《高等数学》《线性代数》《概率论》出发，完整梳理从梯度下降、反向传播、CNN、RNN/LSTM、Transformer 到扩散模型、强化学习（PPO/GRPO）、图神经网络与工程调参的核心原理。

全套内容采用**「在线/离线 HTML 专栏文章 + 17 份纯 NumPy 源码库 + 双层练习题」**网页版形态组织，所有公式推导均尽量补全中间代数步骤并配合具体数值算例，避免直接跳过关键推导。

---

## 专栏结构与阅读入口

1. **网页端入口**：双击根目录 [index.html](index.html) 即可在浏览器离线浏览全站（默认清爽亮色技术专栏排版，支持一键切换暗色模式与离线 KaTeX 数学公式渲染）：
   - **技术专栏文章总览**：[docs_html/README.html](docs_html/README.html)（左栏章节目录、中栏正文与代码高亮、右栏页内大纲，内置 35 条「数学符号速查」抽屉）
   - **配套源码在线阅读库**：[docs_html/labs/index.html](docs_html/labs/index.html)（17 份纯 Python/NumPy 教学脚本的网页版源码、运行命令与章节关联）
   - **在线练习中心**：[docs_html/exercises.html](docs_html/exercises.html)（30 道交互式原理选择题即时判分、按章薄弱项诊断，以及全书分章推导与编程任务清单）
   - **前置符号与公式速查**：[00.0 数学符号拆解](docs/00_数学直觉与前置准备/00_0_大一数学翻译官_高级数学符号拆解与基础语言推理.md) · [深度学习公式与推导速查手册](docs/深度学习公式与推导速查圣经.md)

2. **本地运行配套源码**：
```powershell
# 使用仓库自带虚拟环境运行
.\.venv\Scripts\python.exe code_labs\lab02_mlp_backprop_xor.py

# 或使用任意已安装 numpy 的 Python 环境
python code_labs/lab06_transformer_attention.py
```

---

## 全书学习路线与章节索引

```mermaid
flowchart LR
    C0["第00章 数学前置\n梯度·矩阵·交叉熵"] --> C1["第01章 机器学习基石\n回归·分类·正则化"]
    C1 --> C2["第02章 神经网络基础\nMLP·激活·反向传播"]
    C2 --> C3["第03章 训练与优化\nAdamW·初始化·BN·LN"]
    C3 --> C4["第04章 计算机视觉\nCNN·ResNet·ViT"]
    C3 --> C5["第05章 序列建模\nRNN·LSTM·Seq2Seq"]
    C4 --> C6["第06章 注意力与Transformer\nSelf-Attention·RoPE·GQA"]
    C5 --> C6
    C6 --> C7["第07章 大模型与扩散模型\nLLM·DPO·DDPM·MoE"]
    C7 --> C8["第08章 工程进阶与实战\n数值稳定·显存账本·Mini-GPT"]
    C3 --> C9["第09章 无监督与多模态\nPCA·GMM·VAE·CLIP"]
    C9 --> C10["第10章 生成对抗与流匹配\nGAN·WGAN·Flow Matching"]
    C7 --> C11["第11章 强化学习与推理模型\nMDP·DQN·PPO·GRPO"]
    C8 --> C12["第12章 图网络、系统与面试\nGCN·GAT·蒸馏·FlashAttention"]
    C8 --> C13["第13章 AI辅助编程与调参\n契约提问·排错·超参搜索"]
```

### 第 00 章：数学直觉与前置准备
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [00.0 常见高级数学符号拆解](docs/00_数学直觉与前置准备/00_0_大一数学翻译官_高级数学符号拆解与基础语言推理.md) | 35 个常见数学符号的含义、基础数学推理与数值示例 | — | [在线练习中心](docs_html/exercises.html) |
| [00.1 微积分与链式法则：从斜率到梯度](docs/00_数学直觉与前置准备/00_1_微积分与链式法则_从斜率到梯度.md) | 偏导数、梯度最速上升证明、多元链式法则、二元梯度下降手算 | [00_gradient_descent_2d.gif](assets/gifs/00_gradient_descent_2d.gif) | [lab00_math_verify.py](code_labs/lab00_math_verify.py) |
| [00.2 线性代数与矩阵几何：空间变换的眼光](docs/00_数学直觉与前置准备/00_2_线性代数与矩阵几何_空间变换的眼光.md) | 点积相似度、矩阵与空间变换、维度追踪与广播规则 | [00_matrix_transform.gif](assets/gifs/00_matrix_transform.gif) | [lab00_math_verify.py](code_labs/lab00_math_verify.py) |
| [00.3 概率统计与信息论：似然与交叉熵的本质](docs/00_数学直觉与前置准备/00_3_概率统计与信息论_似然与交叉熵的本质.md) | 极大似然 MLE、信息熵、交叉熵与 KL 散度等价关系 | Mermaid 计算流 | [在线练习中心](docs_html/exercises.html) |
| [00.4 矩阵求导速通手册：雅可比与布局规则](docs/00_数学直觉与前置准备/00_4_矩阵求导速通手册_神经网络专用的雅可比与布局规则.md) | 雅可比矩阵、Softmax 求导、维度匹配规则与 5 个手算例题 | 维度对照表 | [lab00_math_verify.py](code_labs/lab00_math_verify.py) |

### 第 01 章：回归、分类与泛化基石
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [01.1 线性回归与梯度下降](docs/01_回归分类与泛化基石/01_1_线性回归与梯度下降_解析解与一步步手算.md) | MSE 损失、正规方程推导、3 样本两轮梯度下降手算 | [01_linear_regression_gd.gif](assets/gifs/01_linear_regression_gd.gif) | [lab01_regression_classification.py](code_labs/lab01_regression_classification.py) |
| [01.2 逻辑回归与交叉熵](docs/01_回归分类与泛化基石/01_2_逻辑回归与交叉熵_从概率到分类边界.md) | Sigmoid 求导、MLE 推导 BCE、梯度化简与 Softmax | [01_logistic_boundary.gif](assets/gifs/01_logistic_boundary.gif) | [lab01_regression_classification.py](code_labs/lab01_regression_classification.py) |
| [01.3 欠拟合、过拟合与正则化](docs/01_回归分类与泛化基石/01_3_欠拟合过拟合与正则化_L1L2几何直觉与泛化评估.md) | 偏差-方差分解、L1/L2 正则几何约束、混淆矩阵与 F1/AUC | [01_overfit_regularization.gif](assets/gifs/01_overfit_regularization.gif) | [在线练习中心](docs_html/exercises.html) |
| [01.4 特征工程与数据预处理](docs/01_回归分类与泛化基石/01_4_特征工程与数据预处理_归一化_标准化与类别编码的数学理由.md) | Hessian 条件数、Z-Score vs Min-Max、防止数据泄露 | [00_feature_scaling_contour.gif](assets/gifs/00_feature_scaling_contour.gif) | [在线练习中心](docs_html/exercises.html) |

### 第 02 章：神经网络核心与反向传播
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [02.1 感知机与多层网络](docs/02_神经网络与反向传播/02_1_感知机与多层网络_异或难题与空间折叠直觉.md) | 单层感知机解不了 XOR 的证明、隐藏层空间变换与近似定理 | [02_xor_space_folding.gif](assets/gifs/02_xor_space_folding.gif) | [lab02_mlp_backprop_xor.py](code_labs/lab02_mlp_backprop_xor.py) |
| [02.2 激活函数全景对比](docs/02_神经网络与反向传播/02_2_激活函数全景_为什么网络必须是非线性的.md) | 线性退化证明、Sigmoid/Tanh/ReLU/LeakyReLU/GELU/Swish | 函数对照表 | [lab02_mlp_backprop_xor.py](code_labs/lab02_mlp_backprop_xor.py) |
| [02.3 反向传播算法与数字手算](docs/02_神经网络与反向传播/02_3_反向传播算法_大一微积分彻底吃透BP与数字手算.md) | 计算图、前向与反向全数字手算、矩阵形式四大更新公式 | [02_backprop_flow.gif](assets/gifs/02_backprop_flow.gif) | [lab02_mlp_backprop_xor.py](code_labs/lab02_mlp_backprop_xor.py) |
| [02.4 自动微分引擎原理](docs/02_神经网络与反向传播/02_4_自动微分引擎原理_像PyTorch一样手写微型Autograd.md) | DAG 逆拓扑排序、多分支梯度累加 `+=`、标量 `Value` 类实现 | [02_autograd_dag.gif](assets/gifs/02_autograd_dag.gif) | [lab02b_micrograd_autograd.py](code_labs/lab02b_micrograd_autograd.py) |

### 第 03 章：深度网络训练优化与工程技巧
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [03.1 优化器演进：SGD 到 AdamW](docs/03_深度训练优化与工程艺术/03_1_优化器进化史_SGD_Momentum_RMSProp到Adam偏差修正.md) | 狭长山谷震荡、Momentum、RMSProp、Adam 偏差修正、AdamW | [03_optimizers_race.gif](assets/gifs/03_optimizers_race.gif) | [lab03_optimizers_bn_dropout.py](code_labs/lab03_optimizers_bn_dropout.py) |
| [03.2 梯度消失、初始化与归一化](docs/03_深度训练优化与工程艺术/03_2_梯度消失与归一化_Xavier_Kaiming初始化与BN_LN对比.md) | 对称性破缺、Xavier/Kaiming 方差推导、BN vs LN vs RMSNorm | [03_bn_distribution_shift.gif](assets/gifs/03_bn_distribution_shift.gif) | [lab03_optimizers_bn_dropout.py](code_labs/lab03_optimizers_bn_dropout.py) |
| [03.3 Dropout 与权重衰减](docs/03_深度训练优化与工程艺术/03_3_Dropout与权重衰减_深度网络如何防止死记硬背.md) | Inverted Dropout 期望缩放证明、早停与标签平滑 | — | [lab03_optimizers_bn_dropout.py](code_labs/lab03_optimizers_bn_dropout.py) |
| [03.4 学习率调度与训练诊断](docs/03_深度训练优化与工程艺术/03_4_学习率调度与训练诊断_Warmup_余弦退火与看Loss曲线排错指南.md) | Warmup 作用、余弦退火公式、常见 Loss 曲线异常排查 | [03_lr_schedules.gif](assets/gifs/03_lr_schedules.gif) | [在线练习中心](docs_html/exercises.html) |

### 第 04 章：卷积神经网络（CNN & ViT）
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [04.1 卷积的直觉与数学](docs/04_卷积神经网络CNN/04_1_卷积的直觉与数学_局部连接_权值共享与感受野.md) | 局部连接/权值共享、输出尺寸公式、Sobel 手算、感受野递推 | [04_convolution_sliding.gif](assets/gifs/04_convolution_sliding.gif) | [lab04_cnn_conv_resnet.py](code_labs/lab04_cnn_conv_resnet.py) |
| [04.2 经典架构与 ResNet 残差网络](docs/04_卷积神经网络CNN/04_2_经典架构与ResNet残差革命_为什么加个x就能训练上百层.md) | LeNet→VGG→1×1 卷积、退化现象、ResNet 恒等跳跃梯度分析 | [04_resnet_gradient_highway.gif](assets/gifs/04_resnet_gradient_highway.gif) | [lab04_cnn_conv_resnet.py](code_labs/lab04_cnn_conv_resnet.py) |
| [04.3 卷积反向传播与现代视觉](docs/04_卷积神经网络CNN/04_3_卷积反向传播与现代视觉_转置卷积_深度可分离卷积与ViT初探.md) | 卷积核梯度推导、转置卷积、深度可分离卷积计算量、ViT 切块 | [04_vit_patchify.gif](assets/gifs/04_vit_patchify.gif) | [在线练习中心](docs_html/exercises.html) |

### 第 05 章：序列建模与循环神经网络（RNN / LSTM / Seq2Seq）
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [05.1 词向量与 RNN](docs/05_循环神经网络RNN与LSTM/05_1_词向量与RNN_让神经网络拥有时间记忆与BPTT瓶颈.md) | Word2Vec、RNN 按时间展开、BPTT 梯度连乘消失与裁剪 | [05_rnn_lstm_memory.gif](assets/gifs/05_rnn_lstm_memory.gif) | [lab05_rnn_lstm_from_scratch.py](code_labs/lab05_rnn_lstm_from_scratch.py) |
| [05.2 LSTM 与 GRU 门控机制](docs/05_循环神经网络RNN与LSTM/05_2_LSTM与GRU_用门控打造长期记忆高速公路.md) | 遗忘/输入/输出门、细胞状态加性更新、单步手算、GRU 对比 | [05_rnn_lstm_memory.gif](assets/gifs/05_rnn_lstm_memory.gif) | [lab05_rnn_lstm_from_scratch.py](code_labs/lab05_rnn_lstm_from_scratch.py) |
| [05.3 Seq2Seq 与 Beam Search](docs/05_循环神经网络RNN与LSTM/05_3_Seq2Seq编码器解码器与注意力诞生_从机器翻译到束搜索BeamSearch.md) | Encoder-Decoder、Teacher Forcing、Bahdanau 注意力、束搜索手算 | [05_beam_search_tree.gif](assets/gifs/05_beam_search_tree.gif) | [在线练习中心](docs_html/exercises.html) |

### 第 06 章：注意力机制与 Transformer 演进
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [06.1 自注意力机制与 QKV](docs/06_注意力机制与Transformer/06_1_自注意力机制_QKV直觉与除以根号dk的概率方差证明.md) | QKV 检索映射、除以 $\sqrt{d_k}$ 方差证明、3 词矩阵手算 | [06_self_attention_matrix.gif](assets/gifs/06_self_attention_matrix.gif) | [lab06_transformer_attention.py](code_labs/lab06_transformer_attention.py) |
| [06.2 多头注意力与位置编码](docs/06_注意力机制与Transformer/06_2_多头注意力与位置编码_Transformer完整解剖与因果掩码.md) | Multi-Head 维度追踪、正弦相对位置证明、因果掩码与 FFN | [06_positional_encoding_wave.gif](assets/gifs/06_positional_encoding_wave.gif) | [lab06_transformer_attention.py](code_labs/lab06_transformer_attention.py) |
| [06.3 现代 Transformer 四大演进](docs/06_注意力机制与Transformer/06_3_现代Transformer架构演进_RMSNorm_SwiGLU_RoPE旋转位置编码与GQA.md) | RoPE 旋转矩阵相对位置证明、RMSNorm、SwiGLU、GQA | [06_rope_rotation.gif](assets/gifs/06_rope_rotation.gif) | [lab06b_modern_transformer_rope_gqa.py](code_labs/lab06b_modern_transformer_rope_gqa.py) |

### 第 07 章：大语言模型（LLM）与扩散生成模型（Diffusion）
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [07.1 大语言模型核心原理](docs/07_大模型LLM与扩散生成模型/07_1_大语言模型原理_BPE分词_自回归预训练_采样温度与KVCache.md) | BPE 分词、Next-Token 预训练、困惑度、Temperature/Top-P、KV Cache | [07_llm_autoregressive_temp.gif](assets/gifs/07_llm_autoregressive_temp.gif) | [lab07_llm_sampling_diffusion.py](code_labs/lab07_llm_sampling_diffusion.py) |
| [07.2 大模型对齐之路](docs/07_大模型LLM与扩散生成模型/07_2_大模型对齐之路_从SFT指令微调到RLHF与DPO直觉.md) | SFT 掩码损失、LoRA 低秩分解、RLHF/PPO 奖励模型、DPO 推导 | Mermaid 流程图 | [lab07_llm_sampling_diffusion.py](code_labs/lab07_llm_sampling_diffusion.py) |
| [07.3 扩散生成模型入门](docs/07_大模型LLM与扩散生成模型/07_3_扩散生成模型入门_从加噪破坏到一步步去噪创造图像.md) | 判别 vs 生成、DDPM 闭式加噪证明、噪声预测损失与 CFG | [07_diffusion_noise_denoise.gif](assets/gifs/07_diffusion_noise_denoise.gif) | [lab07_llm_sampling_diffusion.py](code_labs/lab07_llm_sampling_diffusion.py) |
| [07.4 大模型推理与系统专题](docs/07_大模型LLM与扩散生成模型/07_4_大模型推理与系统专题_ScalingLaws_MoE混合专家与RAG_Agent直觉.md) | Chinchilla 缩放定律、MoE 动态路由、INT8 量化手算、RAG & Agent | [07_moe_routing.gif](assets/gifs/07_moe_routing.gif) | [在线练习中心](docs_html/exercises.html) |

### 第 08 章：深度学习工程实战与专题进阶
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [08.1 梯度检查、数值稳定与显存账本](docs/08_深度学习工程实战与专题进阶/08_1_梯度检查与数值稳定性_LogSumExp技巧_混合精度与显存账本.md) | LogSumExp 防溢出、中心差分 $O(\epsilon^2)$、AMP 混合精度、7B 显存估算 | [08_memory_breakdown.gif](assets/gifs/08_memory_breakdown.gif) | [lab08_mini_gpt_from_scratch.py](code_labs/lab08_mini_gpt_from_scratch.py) |
| [08.2 端到端手写 Mini-GPT 蓝图](docs/08_深度学习工程实战与专题进阶/08_2_端到端全流程实战蓝图_从零手写微型GPT与深度学习自查清单.md) | 组装完整 Mini-GPT、训练 10 条检查清单、进阶文献索引 | 架构图 | [lab08_mini_gpt_from_scratch.py](code_labs/lab08_mini_gpt_from_scratch.py) |

### 第 09 章：无监督学习与表征学习（PCA / GMM / VAE / CLIP）
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [09.1 主成分分析（PCA）原理与推导](docs/09_无监督学习与表征学习/09_1_主成分分析PCA_方差最大化与特征值分解的几何魔法.md) | 拉格朗日证 $S\mathbf{u}=\lambda\mathbf{u}$、方差最大与重构误差最小等价性、4 点手算 | [09_pca_projection.gif](assets/gifs/09_pca_projection.gif) | [lab09_pca_kmeans_vae_clip.py](code_labs/lab09_pca_kmeans_vae_clip.py) |
| [09.2 K-Means、GMM 与 EM 算法](docs/09_无监督学习与表征学习/09_2_KMeans与高斯混合模型GMM_从硬聚类到EM算法直觉推导.md) | SSE 单调收敛、K-Means++、GMM 软聚类与 EM 算法 E/M 步手算 | [09_kmeans_em_cluster.gif](assets/gifs/09_kmeans_em_cluster.gif) | [lab09_pca_kmeans_vae_clip.py](code_labs/lab09_pca_kmeans_vae_clip.py) |
| [09.3 变分自编码器 VAE 与重参数化](docs/09_无监督学习与表征学习/09_3_变分自编码器VAE与重参数化技巧_把潜空间变成连续画布.md) | ELBO 证据下界推导、高斯 KL 闭式推导、重参数化 $z=\mu+\sigma\epsilon$ | [09_vae_latent_space.gif](assets/gifs/09_vae_latent_space.gif) | [lab09_pca_kmeans_vae_clip.py](code_labs/lab09_pca_kmeans_vae_clip.py) |
| [09.4 对比学习与 CLIP 多模态](docs/09_无监督学习与表征学习/09_4_对比学习与CLIP多模态_让图像和文字在同一个向量空间相遇.md) | InfoNCE 损失、SimCLR、CLIP 对称对比损失与 Zero-Shot 分类 | [09_clip_contrastive.gif](assets/gifs/09_clip_contrastive.gif) | [lab09_pca_kmeans_vae_clip.py](code_labs/lab09_pca_kmeans_vae_clip.py) |

### 第 10 章：生成对抗网络（GAN）与流匹配（Flow Matching）
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [10.1 GAN 极小极大博弈与 JS 散度证明](docs/10_生成对抗网络GAN与流匹配/10_1_生成对抗网络GAN_极小极大博弈与JS散度等价证明.md) | 最优判别器 $D^*(x)$ 推导、等价于 $2\text{JSD}-\log 4$ 定理与数值验证 | [10_gan_minimax_game.gif](assets/gifs/10_gan_minimax_game.gif) | [lab10_gan_flow_matching.py](code_labs/lab10_gan_flow_matching.py) |
| [10.2 GAN 训练病灶与 WGAN](docs/10_生成对抗网络GAN与流匹配/10_2_GAN训练病灶与WGAN_梯度消失_模式坍塌与推土机距离直觉.md) | JS 散度恒为 $\log 2$ 梯度消失、模式坍塌、Wasserstein 距离与谱归一化 | 几何对比图 | [lab10_gan_flow_matching.py](code_labs/lab10_gan_flow_matching.py) |
| [10.3 从 DDPM 到 Flow Matching 流匹配](docs/10_生成对抗网络GAN与流匹配/10_3_从DDPM到FlowMatching流匹配_新一代文生图SD3与Flux的数学革命.md) | 直线插值 $x_t=(1-t)x_0+tx_1$、速度场回归与欧拉 ODE 采样 | [10_flow_matching_vs_ddpm.gif](assets/gifs/10_flow_matching_vs_ddpm.gif) | [lab10_gan_flow_matching.py](code_labs/lab10_gan_flow_matching.py) |

### 第 11 章：强化学习基石与推理大模型（MDP / DQN / PPO / GRPO）
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [11.1 MDP 与贝尔曼方程](docs/11_强化学习与推理模型/11_1_马尔可夫决策过程MDP与贝尔曼方程_用递归思想规划未来.md) | MDP 五元组、折扣回报、贝尔曼方程与 4×4 网格价值迭代手算 | [11_mdp_value_iteration.gif](assets/gifs/11_mdp_value_iteration.gif) | [lab11_mdp_qlearning_grpo.py](code_labs/lab11_mdp_qlearning_grpo.py) |
| [11.2 Q-Learning 与深度 Q 网络 DQN](docs/11_强化学习与推理模型/11_2_Q学习与深度Q网络DQN_经验回放与目标网络的稳定魔法.md) | TD 时序差分手算、$\epsilon$-Greedy、经验回放与冻结目标网络 | Mermaid 流程图 | [lab11_mdp_qlearning_grpo.py](code_labs/lab11_mdp_qlearning_grpo.py) |
| [11.3 REINFORCE、PPO 与 DeepSeek GRPO](docs/11_强化学习与推理模型/11_3_策略梯度REINFORCE到PPO与GRPO_推理大模型如何学会自己思考.md) | 对数导数技巧、Baseline 降方差、PPO Clip、GRPO 群体优势 | [11_ppo_clip_surrogate.gif](assets/gifs/11_ppo_clip_surrogate.gif) / [11_grpo_group_advantage.gif](assets/gifs/11_grpo_group_advantage.gif) | [lab11_mdp_qlearning_grpo.py](code_labs/lab11_mdp_qlearning_grpo.py) |

### 第 12 章：图神经网络、高效部署与常见问题索引
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [12.1 图神经网络 GCN 与消息传递](docs/12_图神经网络与AI前沿拓展/12_1_图神经网络GNN与消息传递_当数据不再是网格或序列.md) | $AX$ 邻居聚合、加自环、对称归一化 $\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$ 手算 | [12_gnn_message_passing.gif](assets/gifs/12_gnn_message_passing.gif) | [lab12_gcn_distill_flashattn.py](code_labs/lab12_gcn_distill_flashattn.py) |
| [12.2 GAT 图注意力与过平滑问题](docs/12_图神经网络与AI前沿拓展/12_2_图注意力网络GAT与过平滑问题_社交网络与分子预测实战直觉.md) | 邻居注意力权重手算、深层过平滑马尔可夫机制、初始残差 | — | [lab12_gcn_distill_flashattn.py](code_labs/lab12_gcn_distill_flashattn.py) |
| [12.3 知识蒸馏、剪枝与 FlashAttention](docs/12_图神经网络与AI前沿拓展/12_3_模型压缩与高效部署_知识蒸馏_剪枝与FlashAttention内存墙直觉.md) | 蒸馏 $T^2$ 梯度补偿证明、结构化剪枝、SRAM 分块 Online Softmax | [12_knowledge_distillation.gif](assets/gifs/12_knowledge_distillation.gif) / [12_flash_attention_tiling.gif](assets/gifs/12_flash_attention_tiling.gif) | [lab12_gcn_distill_flashattn.py](code_labs/lab12_gcn_distill_flashattn.py) |
| [12.4 科研与面试高频问题 60 问](docs/12_图神经网络与AI前沿拓展/12_4_本科生科研与面试高频100问速查宝典.md) | 覆盖全 13 章 60 道核心概念与推导问答（附可折叠解答） | — | [在线练习中心](docs_html/exercises.html) |
| [附录：深度学习公式与推导速查手册](docs/深度学习公式与推导速查圣经.md) | 全 13 章 96 条核心公式、维度检查表、损失/优化器选型表 | — | [lab13_full_course_exam_checker.py](code_labs/lab13_full_course_exam_checker.py) |

### 第 13 章：AI 辅助深度学习编程与科学调参实战
| 专栏文章 | 核心内容 | 配套动图 | 配套源码与练习 |
| :--- | :--- | :--- | :--- |
| [13.1 用 AI 高效辅助深度学习编程](docs/13_AI辅助编程与科学调参实战/13_1_用AI高效辅助深度学习编程_从数学公式到PyTorch代码的协作心法.md) | S-D-C-V 契约提问、验收三板斧、6 类静默 Bug 排查 | — | [lab14_ai_prompt_tuning_lab.py](code_labs/lab14_ai_prompt_tuning_lab.py) |
| [13.2 AI 辅助科学调参与 Prompt 模板](docs/13_AI辅助编程与科学调参实战/13_2_AI辅助科学调参实战_消融实验_超参搜索与日志诊断Prompt模板库.md) | 超参金字塔、学习率调度曲线、Optuna 搜索与日志诊断 Prompt | [13_ai_assisted_workflow.gif](assets/gifs/13_ai_assisted_workflow.gif) | [lab14_ai_prompt_tuning_lab.py](code_labs/lab14_ai_prompt_tuning_lab.py) |

---

## 仓库目录结构

```text
反重力工作空间/
├── index.html                        # 网页版技术专栏总门户
├── README.md                         # 专栏总目录与学习路线（本文件）
├── docs/                             # 49 篇原始 Markdown 讲义与公式速查手册
├── docs_html/                        # 网页版离线阅读站（50 篇 HTML 文章 + 18 个源码页面 + 练习中心）
│   ├── assets/                       # 电子书样式与交互脚本 (reader.css / reader.js)
│   ├── labs/                         # 17 份纯 NumPy 实验源码的高亮在线阅读页与目录
│   └── exercises.html                # 独立网页版练习中心（30 题在线自测 + 分章实验任务）
├── assets/
│   ├── gifs/                         # 37 张高清中文算法原理动态图 (GIF)
│   ├── preview_frames/               # 37 张静态预览帧 (PNG)
│   └── vendor/katex/                 # 离线 KaTeX 公式渲染库及完整字体
├── code_labs/                        # 17 个纯 Python/NumPy 可运行实验脚本
└── scripts/                          # 动图生成、HTML 网页编译与自动化校验脚本
```

---

## 权威免费参考资料汇总

| 学习主题 | 权威免费资料 | 跳转链接 |
| :--- | :--- | :--- |
| **数学与几何直觉** | 3Blue1Brown 线性代数与微积分 | [YouTube 播放列表](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) |
| **系统教材与实践** | 《动手学深度学习》中文版（D2L） | [zh.d2l.ai](https://zh.d2l.ai/) |
| **视觉与工程基础** | Stanford CS231n · PyTorch 官方教程 | [CS231n](https://cs231n.github.io/) · [PyTorch Tutorials](https://pytorch.org/tutorials/) |
| **优化与训练调参** | Distill · Karpathy · Google 手册 · Optuna | [Why Momentum Works](https://distill.pub/2017/momentum/) · [Karpathy Recipe](https://karpathy.github.io/2019/04/25/recipe/) · [Google Tuning Playbook](https://github.com/google-research/tuning_playbook) · [Optuna](https://optuna.readthedocs.io/) |
| **序列与 Transformer** | Christopher Olah · Jay Alammar · Lilian Weng · CS224N | [Understanding LSTMs](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) · [Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) · [Attention?](https://lilianweng.github.io/posts/2018-06-24-attention/) · [CS224N](https://web.stanford.edu/class/cs224n/) |
| **生成模型与流匹配** | Lilian Weng 系列 · Flow Matching 论文 | [VAE](https://lilianweng.github.io/posts/2018-08-12-vae/) · [GAN/WGAN](https://lilianweng.github.io/posts/2017-08-20-gan/) · [Diffusion](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) · [arXiv:2210.02747](https://arxiv.org/abs/2210.02747) |
| **强化学习与推理** | OpenAI Spinning Up · Lilian Weng · DeepSeek-R1 | [Spinning Up](https://spinningup.openai.com/) · [RL Overview](https://lilianweng.github.io/posts/2018-02-19-rl-overview/) · [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) |
| **图网络与系统效率** | Distill GNN · Stanford CS224W · FlashAttention | [GNN Intro](https://distill.pub/2021/gnn-intro/) · [CS224W](http://web.stanford.edu/class/cs224w/) · [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) |
