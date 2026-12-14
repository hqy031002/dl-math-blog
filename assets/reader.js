(function () {
  var GLOSSARY = [{"sym": "∇f", "latex": "\\nabla_\\theta f(\\theta)", "keys": ["\\nabla", "nabla", "梯度"], "name": "梯度算子 Nabla", "basic": "将多元函数对所有参数的偏导数按顺序排成一个列向量：[∂f/∂w₁, ∂f/∂w₂, ...]ᵀ。", "reason": "由方向导数公式 ∇f·u = ||∇f||cosθ，方向向量与梯度同向时上升最快，因此 -∇f 为局部下降最快方向。", "example": "L = w₁² + 3w₂² 在 (2, 1) 处：∂L/∂w₁=4，∂L/∂w₂=6 ⇒ ∇L = [4, 6]ᵀ。"}, {"sym": "∂ / d", "latex": "\\frac{\\partial \\mathcal{L}}{\\partial w},\\; \\frac{\\mathrm{d}\\mathcal{L}}{\\mathrm{d}x}", "keys": ["\\partial", "偏导"], "name": "偏导与全导", "basic": "∂ 表示其余变量保持常数、仅对当前变量求导；d 表示汇总直接路径与间接路径的总变化率。", "reason": "多元链式法则计算规则：单条路径上的偏导依次相乘，多条并行分支的导数结果相加。", "example": "y₁=2x, y₂=x², L=y₁+3y₂ ⇒ dL/dx = 1×2 + 3×(2x) = 2+6x。"}, {"sym": "argmin / argmax", "latex": "\\arg\\min_w f(w)", "keys": ["\\arg\\min", "\\arg\\max", "argmin", "argmax"], "name": "取极值位置算子", "basic": "min 求最小函数值，argmin 求取得该最小值时的参数坐标 w*。", "reason": "令梯度 ∇f(w)=0 求驻点，再结合二阶条件确认最优参数位置 w*。", "example": "f(x)=(x-3)²+5：min f(x)=5，而 argmin f(x)=3。"}, {"sym": "s.t. / 拉格朗日", "latex": "\\mathcal{L}(u,\\lambda)=u^\\top S u - \\lambda(u^\\top u - 1)", "keys": ["\\text{s.t.}", "拉格朗日", "\\lambda"], "name": "带约束拉格朗日乘数法", "basic": "s.t. 表示受限于某等式条件；通过引入乘子 λ 将等式约束合并进目标函数一并求导。", "reason": "在受限极值点处，目标函数梯度与约束曲面法线方向共线，即 ∇f = λ∇g。", "example": "最大化 u₁+u₂ 且 u₁²+u₂²=1 ⇒ 偏导为零得 u₁=u₂=√2/2。"}, {"sym": "κ(H)", "latex": "\\kappa(H)=\\frac{\\lambda_{\\max}}{\\lambda_{\\min}}", "keys": ["\\kappa", "条件数", "海森"], "name": "海森矩阵条件数", "basic": "损失曲面在各正交主轴方向上最大曲率与最小曲率的比值，衡量等高线椭圆的扁平程度。", "reason": "条件数 κ 越大，等高线越狭长，固定步长的一阶梯度下降越容易在陡峭方向震荡而缓方向推进缓慢。", "example": "L=0.08w₁²+2.2w₂² 两方向二阶导为 0.16 与 4.4，κ = 4.4/0.16 = 27.5。"}, {"sym": "O(N²) / O(N)", "latex": "O(N^2) \\;\\text{vs}\\; O(N)", "keys": ["O(N", "复杂度"], "name": "渐近计算/显存复杂度", "basic": "衡量输入长度 N 放大后计算量或显存占用的增长量级（平方增长 vs 线性增长）。", "reason": "标准自注意力需构造 N×N 权重矩阵故显存为 O(N²)；分块 Online Softmax 不落盘完整矩阵故降至 O(N)。", "example": "N 从 1K 增至 10K，O(N²) 显存增 100 倍，O(N) 仅增 10 倍。"}, {"sym": "dx/dt = v", "latex": "\\frac{\\mathrm{d}x_t}{\\mathrm{d}t}=v_\\theta(x_t,t)", "keys": ["dx_t", "ODE", "Flow Matching"], "name": "常微分方程与速度场", "basic": "描述连续时间 t∈[0,1] 上样本状态 x_t 随时间演化的瞬时速度向量。", "reason": "定义线性插值路径 x_t=(1-t)x₀+tx₁，对 t 求导得常速度向量 x₁-x₀；推理阶段可用欧拉积分逐步前进。", "example": "x₀=0 到 x₁=10，速度恒为 10，取步长 Δt=0.5 走两步：0+5+5=10。"}, {"sym": "∑ / ∏", "latex": "\\prod_{t=1}^T P_t \\;\\xrightarrow{\\;\\log\\;}\\; \\sum_{t=1}^T \\log P_t", "keys": ["\\prod", "\\sum"], "name": "连乘与连加转化", "basic": "∏ 表示连续乘积，∑ 表示连续求和。", "reason": "多项小于 1 的概率连乘易触发浮点下溢归零，取对数可将乘法转为稳定的加法。", "example": "0.1×0.1×0.1=0.001，取对数后变为 3×ln(0.1)。"}, {"sym": "aᵀb / ⟨a,b⟩", "latex": "\\mathbf{a}^\\top\\mathbf{b} = \\sum_i a_i b_i", "keys": ["\\langle", "点积", "内积"], "name": "向量点积 / 内积", "basic": "两个同维向量对应分量相乘后求和。", "reason": "满足 aᵀb = ||a||·||b||cosθ，单位化后即余弦相似度，是线性层与注意力的基础计算。", "example": "[2,-1,3]ᵀ[4,5,1] = 8 - 5 + 3 = 6。"}, {"sym": "⊙", "latex": "C_t = f_t \\odot C_{t-1} + i_t \\odot \\tilde{C}_t", "keys": ["\\odot", "Hadamard"], "name": "Hadamard 逐元素乘", "basic": "相同形状数组按对应位置相乘（对应 NumPy 中的 `*` 而非 `@`）。", "reason": "结合取值为 0~1 的门控向量，可按特征维度独立控制信息保留或衰减比例。", "example": "[0.9, 0.0] ⊙ [5, 8] = [4.5, 0.0]。"}, {"sym": "⊗ / ∥", "latex": "\\mathbf{u}\\otimes\\mathbf{v}=\\mathbf{u}\\mathbf{v}^\\top,\\quad [\\mathbf{u}\\parallel\\mathbf{v}]", "keys": ["\\otimes", "\\parallel", "拼接"], "name": "外积与向量拼接", "basic": "⊗ 为列向量乘行向量生成二维矩阵；∥ 表示按指定维度拼接向量。", "reason": "全连接层权重梯度 ∂L/∂W = δ·aᵀ 属于外积形式，每个参数梯度等于输出端误差乘输入端激活。", "example": "[1,2]ᵀ⊗[3,4]=[[3,4],[6,8]]；[1,2]∥[3,4]=[1,2,3,4]。"}, {"sym": "||x||₁ / ||x||₂", "latex": "\\lVert x\\rVert_1=\\sum|x_i|,\\quad \\lVert x\\rVert_2=\\sqrt{\\sum x_i^2}", "keys": ["\\lVert", "\\|", "范数"], "name": "L1 与 L2 向量范数", "basic": "L1 为各分量绝对值之和；L2 为欧氏空间直线长度。", "reason": "L1 次梯度在非零处提供常数回拉利于产生稀疏零权重；L2 梯度正比于参数自身，整体等比例衰减权重。", "example": "w=[3,-4]：||w||₁=7，||w||₂=√(9+16)=5。"}, {"sym": "A⁻¹ / det / diag", "latex": "A^{-1},\\;\\det(A),\\;\\mathrm{diag}(v)", "keys": ["^{-1}", "\\det", "\\mathrm{diag}"], "name": "逆矩阵、行列式与对角阵", "basic": "A⁻¹ 表示逆变换；det(A) 度量体积缩放倍率；diag(v) 将向量放置在主对角线上。", "reason": "对角矩阵的逆矩阵或负二分之一次幂只需对对角线元素逐一运算即可。", "example": "diag(4,9)^{-1/2} = diag(1/2, 1/3) = [[0.5,0],[0,0.333]]。"}, {"sym": "δ_ij", "latex": "\\frac{\\partial p_i}{\\partial z_j} = p_i(\\delta_{ij} - p_j)", "keys": ["\\delta_{ij}", "Kronecker"], "name": "克罗内克 δ 符号", "basic": "条件示性记号：当 i == j 时取 1，当 i != j 时取 0。", "reason": "可将 Softmax 雅可比矩阵对角元素与非对角元素两种求导公式合并为单行表达式。", "example": "p=[0.7,0.3]：i=j=1 得 0.7×(1-0.7)=0.21；i=1,j=2 得 0.7×(0-0.3)=-0.21。"}, {"sym": "I / I_d", "latex": "\\tilde{A} = A + I,\\quad \\epsilon \\sim \\mathcal{N}(0, I)", "keys": ["单位矩阵", "\\mathbf{I}"], "name": "单位矩阵 I", "basic": "主对角线为 1、其余元素为 0 的方阵。", "reason": "图矩阵加 I 等价于添加自环保留节点自身特征；正态协方差为 I 表示各分量独立且方差均为 1。", "example": "2×2 单位阵 [[1,0],[0,1]] 左乘任何二维列向量结果保持不变。"}, {"sym": "~ (采样)", "latex": "\\epsilon \\sim \\mathcal{N}(0, 1)", "keys": ["\\sim", "采样"], "name": "分布服从与抽样", "basic": "表示左端随机变量服从右端概率分布，代码中对应调用对应分布的采样器。", "reason": "用于统一书写数据生成假设或随机噪声注入过程。", "example": "ε ~ N(0,1) 对应 NumPy 中的 np.random.randn()。"}, {"sym": "E[·]", "latex": "\\mathbb{E}_{x\\sim p}[f(x)] = \\sum_x p(x)f(x)", "keys": ["\\mathbb{E}", "期望"], "name": "数学期望（加权平均）", "basic": "按概率分布对函数值加权平均；工程训练中用 mini-batch 样本均值作无偏估计。", "reason": "具有期望线性性 E[aX+bY] = aE[X]+bE[Y]，与变量是否独立无关。", "example": "均匀 6 面骰子期望为 (1+2+3+4+5+6)/6 = 3.5。"}, {"sym": "Var(X)", "latex": "\\mathrm{Var}(aX+bY)=a^2\\mathrm{Var}(X)+b^2\\mathrm{Var}(Y)", "keys": ["\\mathrm{Var}", "方差"], "name": "方差与独立线性叠加", "basic": "度量随机变量偏离均值的平方离散程度；常数乘法对方差产生平方倍数缩放，独立变量方差直接相加。", "reason": "用于推导参数初始化尺度（Xavier/Kaiming）、注意力和缩放因子 √d_k 与扩散保方差条件。", "example": "64 个方差为 1 的独立乘积求和后方差为 64，标准差为 8。"}, {"sym": "N(μ, σ²)", "latex": "\\mathcal{N}(\\mu, \\sigma^2)", "keys": ["\\mathcal{N}", "正态", "高斯"], "name": "正态（高斯）分布", "basic": "由均值 μ（中心位置）与方差 σ²（离散宽度）唯一确定的连续钟形分布。", "reason": "任意高斯随机变量均可由标准正态分布经平移缩放生成。", "example": "μ=10, σ=2，取 ε=-0.5，对应样本 10 + 2×(-0.5) = 9.0。"}, {"sym": "Δ^{K-1}", "latex": "p \\in \\Delta^{K-1}", "keys": ["\\Delta^{", "单纯形"], "name": "概率单纯形", "basic": "由 K 个非负实数构成且所有分量之和严格等于 1 的概率向量集合。", "reason": "和为 1 的约束消去 1 个自由度，因此 K 类概率向量位于 K-1 维单纯形空间中。", "example": "K=3 时，[0.2, 0.5, 0.3] 属于 Δ²。"}, {"sym": "I[条件]", "latex": "\\mathbb{I}[\\hat{y}=y]", "keys": ["\\mathbb{I}", "示性"], "name": "示性函数", "basic": "括号内命题成立取值为 1，否则取值为 0。", "reason": "便于将分类准确率统计或分段条件统一写作求和表达式。", "example": "I[3 == 3] = 1，I[3 == 5] = 0。"}, {"sym": "H(P) / H(P,Q)", "latex": "H(P,Q) = -\\sum_i P(i)\\log Q(i)", "keys": ["H(P", "交叉熵"], "name": "信息熵与交叉熵", "basic": "H(P) 为分布 P 的固有不确定度；H(P,Q) 为用预测分布 Q 编码真实分布 P 的平均编码长度。", "reason": "在 One-Hot 真实标签下交叉熵简化为正确类别预测概率的负对数 -log Q_y。", "example": "真类预测概率为 0.9 时，损失为 -ln(0.9)=0.105；预测 0.01 时升至 4.605。"}, {"sym": "D_KL(P||Q)", "latex": "D_{\\mathrm{KL}}(P\\Vert Q)=\\sum_i P(i)\\log\\frac{P(i)}{Q(i)}=H(P,Q)-H(P)", "keys": ["D_{\\mathrm{KL}}", "D_KL", "KL"], "name": "KL 散度（相对熵）", "basic": "非负的分布差异度量，反映预测分布 Q 相对于真实分布 P 的额外信息损失。", "reason": "因真实数据信息熵 H(P) 为常数，在监督分类中最小化交叉熵严格等价于最小化 KL 散度。", "example": "当 P=Q 时，log(P/P)=0，KL 散度取得最小值 0。"}, {"sym": "JSD(P||Q)", "latex": "\\mathrm{JSD}(P\\Vert Q)=\\frac{1}{2}D_{\\mathrm{KL}}(P\\Vert M)+\\frac{1}{2}D_{\\mathrm{KL}}(Q\\Vert M)", "keys": ["JSD", "JS散度"], "name": "JS 散度（对称化散度）", "basic": "借助均值分布 M=(P+Q)/2 对 KL 散度做对称平均，值域有界（底数为 e 时处于 [0, ln 2]）。", "reason": "原始 GAN 的极小极大优化目标在最优判别器下可化简为 2·JSD(P_data||P_g) - ln 4。", "example": "当两分布支撑集完全不相交时，JSD 恒等于常数 ln 2，引发生成器梯度消失。"}, {"sym": "W₁ / sup / Lip", "latex": "W_1=\\sup_{\\lVert f\\rVert_L\\le 1}(\\mathbb{E}_r[f]-\\mathbb{E}_g[f])", "keys": ["W_1", "\\sup", "Lipschitz"], "name": "Wasserstein-1 距离与 1-Lipschitz", "basic": "sup 表示上确界；||f||_L ≤ 1 表示函数任意两点间的斜率绝对值上限不超过 1。", "reason": "限制判别器斜率后，即使真假样本分布无重叠，距离仍随间距线性增长并维持稳定梯度。", "example": "对于 x=0 与 x=5 两处单点分布，取 1-Lipschitz 函数 f(x)=x 可测得 W₁ = 5。"}, {"sym": "ELBO", "latex": "\\log p(x)\\ge \\mathbb{E}_q[\\log p(x|z)] - D_{\\mathrm{KL}}(q(z|x)\\Vert p(z))", "keys": ["ELBO"], "name": "证据下界（ELBO）", "basic": "直接计算对数边缘似然 log p(x) 不可行时，构建的可微优化下界目标。", "reason": "由重构期望对数似然项与潜变量先验匹配 KL 项组成，协同约束编码与生成。", "example": "在各向同性高斯假设下，后项 KL 鼓励编码器输出向 μ=0, σ=1 靠拢。"}, {"sym": "z = μ + σ ⊙ ε", "latex": "z = \\mu + \\sigma \\odot \\epsilon,\\quad \\epsilon\\sim\\mathcal{N}(0,I)", "keys": ["重参数", "\\epsilon"], "name": "重参数化技巧", "basic": "将不可导分布采样抽离为独立标准正态常量 ε 与可导仿射变换的组合。", "reason": "改造后偏导数 ∂z/∂μ = 1，∂z/∂σ = ε 明确存在，反向传播可顺利更新编码器参数。", "example": "若 μ=2, σ=0.5 且抽样得 ε=1.2，则 z = 2 + 0.5×1.2 = 2.6。"}, {"sym": "ᾱ_t (alpha_bar)", "latex": "\\bar{\\alpha}_t = \\prod_{s=1}^t (1-\\beta_s),\\quad x_t=\\sqrt{\\bar{\\alpha}_t}x_0+\\sqrt{1-\\bar{\\alpha}_t}\\epsilon", "keys": ["\\bar{\\alpha}", "alpha_bar"], "name": "扩散累积信号保留系数", "basic": "表示 DDPM 从原图连续加噪至第 t 步后，原始信号的累积保留权重平方。", "reason": "利用高斯独立和的性质，无需循环迭代即可一步直接采样出任意时间步的带噪样本 x_t。", "example": "当 ᾱ_t=0.81 时，原图系数为 0.9，标准正态噪声系数为 √0.19 ≈ 0.436。"}, {"sym": "V(s) / Q(s,a)", "latex": "V^\\pi(s)=\\sum_a \\pi(a|s)Q^\\pi(s,a)", "keys": ["V^", "Q^", "贝尔曼"], "name": "状态价值与动作价值", "basic": "V(s) 为状态下按策略 π 行动的期望累积折扣回报；Q(s,a) 为先执行动作 a 再遵循 π 的期望回报。", "reason": "利用前后时间步期望递归关系导出贝尔曼方程，支撑动态规划与 TD 学习。", "example": "两动作价值分别为 2 与 8 且各以 0.5 概率选取，则状态价值 V = 0.5×2 + 0.5×8 = 5。"}, {"sym": "∇log π", "latex": "\\nabla_\\theta \\pi_\\theta = \\pi_\\theta \\nabla_\\theta \\log \\pi_\\theta", "keys": ["\\log \\pi", "\\log\\pi"], "name": "策略梯度对数导数技巧", "basic": "依据 (ln f)' = f'/f 整理得到的梯度改写恒等式。", "reason": "改写后可将梯度写成关于动作轨迹分布的期望形式，消除不可微离散采样与未知转移概率的影响。", "example": "高回报动作提高对数概率梯度权重，低回报动作降低对应选择概率。"}, {"sym": "clip(r, 1-ε, 1+ε)", "latex": "\\mathrm{clip}(r_t, 1-\\epsilon, 1+\\epsilon)", "keys": ["\\mathrm{clip}", "clip("], "name": "PPO 比率截断区间", "basic": "将新旧策略概率比 r_t 限制在 [1-ε, 1+ε] 区间内，超过边界的部分梯度置零。", "reason": "抑制单步梯度更新幅度过大破坏策略稳定性，保障信任域内的单调改善趋势。", "example": "ε=0.2 时，clip(1.65, 0.8, 1.2) = 1.2；clip(0.5, 0.8, 1.2) = 0.8。"}, {"sym": "D⁻¹/² A D⁻¹/²", "latex": "\\tilde{D}^{-1/2}\\tilde{A}\\tilde{D}^{-1/2}", "keys": ["\\tilde{D}", "\\tilde{A}"], "name": "图对称归一化矩阵", "basic": "将节点 i 与 j 之间的邻接消息按两端度数几何平均 1 / √(d_i · d_j) 缩放。", "reason": "同时限制接收端与发送端的度数放大效应，抑制高连接度节点主导特征数值范围。", "example": "若两端含自环度数分别为 4 和 9，对应边聚合权重为 1/√(4×9) = 1/6。"}, {"sym": "QKᵀ / √d_k", "latex": "\\mathrm{Softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V", "keys": ["QK", "d_k", "Softmax"], "name": "缩放点积注意力", "basic": "先计算 Q 与 K 转置的相似度打分，除以 √d_k 后按行做 Softmax 归一化再乘以 V。", "reason": "单位方差向量做 d_k 维内积的方差为 d_k，除以 √d_k 可使打分方差重回 1，避免 Softmax 饱和。", "example": "当注意力头维度 d_k=64 时，内积得分统一除以 8。"}, {"sym": "R(mθ)", "latex": "R(m\\theta)^\\top R(n\\theta)=R((n-m)\\theta)", "keys": ["R(m", "RoPE"], "name": "RoPE 旋转位置矩阵", "basic": "按二维向量成对构造的正交旋转矩阵，位置 m 对应旋转角度 mθ。", "reason": "正交矩阵的乘法性质使位置 m 与 n 的内积仅与相对位置差 (n-m) 有关，具备天然相对位置感知能力。", "example": "(m=2, n=5) 与 (m=100, n=103) 相距同样步数，旋转角差均为 3θ。"}, {"sym": "LSE / Online Softmax", "latex": "M + \\log\\sum e^{z_i-M};\\quad l_{\\text{new}} = l_{\\text{old}}e^{m_{\\text{old}}-m_{\\text{new}}}+\\dots", "keys": ["LogSumExp", "LSE", "m_{\\text{new}}"], "name": "数值稳定与分块在线 Softmax", "basic": "先平移减去局部最大值保证指数 ≤ 1，遇到更大块最大值时按指数差衰减修正先前统计的分母和。", "reason": "可在 SRAM 小缓存中分块精确计算注意力，避免将 O(N²) 矩阵写入全局 HBM 显存。", "example": "局部最大值由 2 增至 4 时，原分母乘 e^(2-4)=e⁻² 后叠加当前分块贡献，数值结果精确无损。"}];
  function applySavedTheme() {
    var saved = '';
    try { saved = localStorage.getItem('dl_theme') || ''; } catch (e) {}
    if (saved === 'dark') document.body.classList.add('dark-theme');
    var btnTheme = document.getElementById('btnTheme');
    if (btnTheme) btnTheme.textContent = document.body.classList.contains('dark-theme') ? '亮色模式' : '暗色模式';
  }

  function renderMathInNode(el) {
    if (typeof window.renderMathInElement !== 'function' || !el) return;
    try {
      window.renderMathInElement(el, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '\\[', right: '\\]', display: true },
          { left: String.fromCharCode(36), right: String.fromCharCode(36), display: false },
          { left: '\\(', right: '\\)', display: false }
        ],
        ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'],
        throwOnError: false
      });
    } catch (e) { console.warn(e); }
  }

  window.copyCodeBlock = function (btn) {
    var wrap = btn.closest('.code-wrap');
    var codeTd = wrap ? wrap.querySelector('td.code pre') : null;
    var pre = codeTd || (wrap ? wrap.querySelector('pre') : null);
    if (!pre || !navigator.clipboard) return;
    navigator.clipboard.writeText(pre.innerText).then(function () {
      var old = btn.textContent;
      btn.textContent = '已复制';
      setTimeout(function () { btn.textContent = old; }, 1400);
    });
  };

  function buildGlossary(query) {
    var listEl = document.getElementById('glossaryList');
    if (!listEl) return;
    var bodyText = (document.querySelector('.article-body') || {}).textContent || '';
    var q = (query || '').trim().toLowerCase();
    var items = GLOSSARY.map(function (it) {
      var hit = it.keys.some(function (k) { return bodyText.indexOf(k) !== -1; });
      return { item: it, hit: hit };
    });
    items.sort(function (a, b) { return (b.hit ? 1 : 0) - (a.hit ? 1 : 0); });
    listEl.innerHTML = '';
    items.forEach(function (entry) {
      var it = entry.item;
      var hay = (it.sym + ' ' + it.name + ' ' + it.basic + ' ' + it.reason).toLowerCase();
      if (q && hay.indexOf(q) === -1) return;
      var div = document.createElement('div');
      div.className = 'gd-item' + (entry.hit ? ' hit' : '');
      var badge = entry.hit ? '<span class="gd-badge">本页出现</span>' : '';
      var dollar = String.fromCharCode(36);
      div.innerHTML =
        '<div class="gd-title">' + it.sym + ' · ' + it.name + badge + '</div>' +
        '<div class="gd-latex">' + dollar + it.latex + dollar + '</div>' +
        '<div class="gd-line"><strong>符号含义：</strong>' + it.basic + '</div>' +
        '<div class="gd-line"><strong>推导逻辑：</strong>' + it.reason + '</div>' +
        '<div class="gd-line" style="color:var(--green);"><strong>数值示例：</strong>' + it.example + '</div>';
      listEl.appendChild(div);
    });
    renderMathInNode(listEl);
  }

  window.addEventListener('DOMContentLoaded', function () {
    applySavedTheme();
    renderMathInNode(document.querySelector('.article-body'));
    renderMathInNode(document.querySelector('.right-toc'));
    var progress = document.getElementById('readProgress');
    window.addEventListener('scroll', function () {
      if (!progress) return;
      var h = document.documentElement.scrollHeight - window.innerHeight;
      progress.style.width = (h > 0 ? (window.scrollY / h) * 100 : 0) + '%';
    });

    var curSize = 16;
    var btnSmall = document.getElementById('btnFontDec');
    var btnLarge = document.getElementById('btnFontInc');
    if (btnSmall) btnSmall.addEventListener('click', function () { curSize = Math.max(13, curSize - 1); document.documentElement.style.setProperty('--font-size', curSize + 'px'); });
    if (btnLarge) btnLarge.addEventListener('click', function () { curSize = Math.min(20, curSize + 1); document.documentElement.style.setProperty('--font-size', curSize + 'px'); });

    var btnTheme = document.getElementById('btnTheme');
    if (btnTheme) btnTheme.addEventListener('click', function () {
      document.body.classList.toggle('dark-theme');
      var isDark = document.body.classList.contains('dark-theme');
      btnTheme.textContent = isDark ? '亮色模式' : '暗色模式';
      try { localStorage.setItem('dl_theme', isDark ? 'dark' : 'light'); } catch (e) {}
    });

    var btnSb = document.getElementById('btnSidebar');
    var sb = document.getElementById('sidebar');
    if (btnSb && sb) btnSb.addEventListener('click', function () { sb.classList.toggle('mobile-open'); });

    var gd = document.getElementById('glossaryDrawer');
    var btnGd = document.getElementById('btnGlossary');
    var btnCloseGd = document.getElementById('closeGlossary');
    var searchGd = document.getElementById('glossarySearch');
    var built = false;
    function openGd() {
      if (!gd) return;
      gd.classList.toggle('open');
      if (!built) { buildGlossary(''); built = true; }
    }
    if (btnGd) btnGd.addEventListener('click', openGd);
    if (btnCloseGd && gd) btnCloseGd.addEventListener('click', function () { gd.classList.remove('open'); });
    if (searchGd) searchGd.addEventListener('input', function () { buildGlossary(searchGd.value); });

    var lb = document.getElementById('imgLightbox');
    var lbImg = document.getElementById('lightboxImg');
    document.querySelectorAll('.media-card img').forEach(function (img) {
      img.addEventListener('click', function () {
        if (lb && lbImg) { lbImg.src = img.src; lb.classList.add('open'); }
      });
    });
    if (lb) lb.addEventListener('click', function () { lb.classList.remove('open'); });
  });
})();
