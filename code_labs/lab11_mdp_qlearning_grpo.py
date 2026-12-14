# -*- coding: utf-8 -*-
"""
====================================================================
《深度学习从直觉到数学推导》实验 11：MDP 贝尔曼迭代、Q-Learning 与 GRPO
文件名：code_labs/lab11_mdp_qlearning_grpo.py
依赖：仅需纯 NumPy（零深度学习框架、零黑盒！）
====================================================================
本实验包含 3 个核心验证模块：
  1. Part 1：4×4 网格世界贝尔曼最优价值迭代（完全对齐动图：
     (0,3) 宝藏 +10、(1,3) 陷阱 -10、(1,1) 墙体、步费 -0.2、γ=0.9）
     打印完整 4×4 最优价值表与方向箭头策略网格
  2. Part 2：纯 NumPy Q-Learning 智能体在同款网格上训练 400 回合，
     验证探索胜率飙升至 100% 并输出学到的最优路径
  3. Part 3：PPO Clip 截断目标函数数值演示 + DeepSeek-R1 GRPO 群体相对优势
     （对 6 条回答奖励 [1.0, 0.1, 1.0, 0.0, 0.9, 0.2] 执行 10 步策略梯度更新，
     验证答对组概率总和从 50% 飙升至 >95%！）
"""

import sys
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def print_banner(title: str) -> None:
    print("\n" + "=" * 74)
    print(f"  {title}")
    print("=" * 74)


# ====================================================================
# 共享环境定义：4×4 网格世界（与动图参数 100% 一致）
# ====================================================================
GRID_H, GRID_W = 4, 4
GOAL = (0, 3)       # 宝藏 (+10)
TRAP = (1, 3)       # 陷阱 (-10)
WALL = (1, 1)       # 墙体（不可穿越）
START = (3, 0)      # 默认起点（左下角）
STEP_COST = -0.2
GAMMA = 0.9

# 四个动作：0:上, 1:下, 2:左, 3:右
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ARROWS = ["↑", "↓", "←", "→"]


def env_step(state: tuple[int, int], action: int) -> tuple[tuple[int, int], float, bool]:
    """确定性网格转移：撞墙/出界则留在原地并扣步费；进入宝藏/陷阱即终止。"""
    if state == GOAL or state == TRAP:
        return state, 0.0, True

    r, c = state
    dr, dc = ACTIONS[action]
    nr, nc = r + dr, c + dc

    # 撞边界或撞墙则停在原地
    if not (0 <= nr < GRID_H and 0 <= nc < GRID_W) or (nr, nc) == WALL:
        nr, nc = r, c

    nxt = (nr, nc)
    if nxt == GOAL:
        return nxt, 10.0, True
    if nxt == TRAP:
        return nxt, -10.0, True
    return nxt, STEP_COST, False


# ====================================================================
# Part 1：4×4 网格世界贝尔曼最优价值迭代
# ====================================================================
def part1_bellman_value_iteration() -> tuple[np.ndarray, np.ndarray]:
    print_banner("Part 1：4×4 网格世界贝尔曼价值迭代（γ=0.9，步费=-0.2）")

    V = np.zeros((GRID_H, GRID_W), dtype=float)
    tol = 1e-10
    iters = 0

    for it in range(1, 500):
        V_new = V.copy()
        max_diff = 0.0
        for r in range(GRID_H):
            for c in range(GRID_W):
                s = (r, c)
                if s in (GOAL, TRAP, WALL):
                    continue
                q_vals = []
                for a in range(4):
                    nxt, rew, done = env_step(s, a)
                    val = rew if done else rew + GAMMA * V[nxt]
                    q_vals.append(val)
                V_new[r, c] = max(q_vals)
                max_diff = max(max_diff, abs(V_new[r, c] - V[r, c]))
        V = V_new
        iters = it
        if max_diff < tol:
            break

    # 提取贪心最优策略
    policy = np.full((GRID_H, GRID_W), -1, dtype=int)
    for r in range(GRID_H):
        for c in range(GRID_W):
            s = (r, c)
            if s in (GOAL, TRAP, WALL):
                continue
            q_vals = []
            for a in range(4):
                nxt, rew, done = env_step(s, a)
                q_vals.append(rew if done else rew + GAMMA * V[nxt])
            policy[r, c] = int(np.argmax(q_vals))

    print(f"  价值迭代在第 {iters} 轮精确收敛（误差 < {tol:.0e}）！\n")
    print("  【最优状态价值表 V*(s)】（宝藏=+10.00，陷阱=-10.00，墙体=WALL）")
    print("  " + "-" * 45)
    for r in range(GRID_H):
        cells = []
        for c in range(GRID_W):
            if (r, c) == GOAL:
                cells.append(" ★+10.00 ")
            elif (r, c) == TRAP:
                cells.append(" ✕-10.00 ")
            elif (r, c) == WALL:
                cells.append("  [WALL] ")
            else:
                cells.append(f"  {V[r, c]:+6.2f} ")
        print("  |" + "|".join(cells) + "|")
        print("  " + "-" * 45)

    print("\n  【贝尔曼最优策略方向网格 π*(s)】")
    print("  " + "-" * 29)
    for r in range(GRID_H):
        cells = []
        for c in range(GRID_W):
            if (r, c) == GOAL:
                cells.append("  ★  ")
            elif (r, c) == TRAP:
                cells.append("  ✕  ")
            elif (r, c) == WALL:
                cells.append("  █  ")
            else:
                cells.append(f"  {ARROWS[policy[r, c]]}  ")
        print("  |" + "|".join(cells) + "|")
        print("  " + "-" * 29)

    # 验证每个可达非终态沿最优策略都能在 10 步内拿到宝藏且不踩陷阱
    for r in range(GRID_H):
        for c in range(GRID_W):
            s = (r, c)
            if s in (GOAL, TRAP, WALL):
                continue
            cur = s
            for _ in range(15):
                cur, _, done = env_step(cur, int(policy[cur]))
                if done:
                    break
            assert cur == GOAL, f"从 {s} 出发的最优策略未抵达宝藏，停在 {cur}"

    # 验证起点 (3,0) 到宝藏 (0,3) 恰好 6 步（最后一步得 +10，前 5 步每步 -0.2）
    expected_v_start = 10.0 * (GAMMA**5) + sum(STEP_COST * (GAMMA**k) for k in range(5))
    assert abs(V[START] - expected_v_start) < 1e-10
    print(f"\n  [验证通过] 起点 (3,0) 最优价值 V*={V[START]:.4f}（理论 6 步解析值={expected_v_start:.4f}），")
    print("             全部 13 个非终态格子均自动学会绕过墙体与陷阱直达宝藏！")
    return V, policy


# ====================================================================
# Part 2：纯 NumPy Q-Learning 智能体训练 400 回合
# ====================================================================
def part2_q_learning_training(V_star: np.ndarray) -> None:
    print_banner("Part 2：纯 NumPy Q-Learning 训练 400 回合 —— 从随机乱撞到 100% 胜率")

    rng = np.random.default_rng(42)
    Q = np.zeros((GRID_H, GRID_W, 4), dtype=float)
    alpha = 0.25
    episodes = 400
    max_steps_per_ep = 60

    win_records = []
    step_records = []

    for ep in range(1, episodes + 1):
        # 探索率从 1.0 逐步衰减到 0.05
        eps = max(0.05, 1.0 - 0.95 * (ep / 260.0))
        s = START
        won = False
        steps = 0

        for _ in range(max_steps_per_ep):
            steps += 1
            if rng.random() < eps:
                a = int(rng.integers(0, 4))
            else:
                q_s = Q[s[0], s[1]]
                max_q = np.max(q_s)
                best_as = np.flatnonzero(np.isclose(q_s, max_q))
                a = int(rng.choice(best_as))

            nxt, rew, done = env_step(s, a)
            td_target = rew if done else rew + GAMMA * float(np.max(Q[nxt[0], nxt[1]]))
            Q[s[0], s[1], a] += alpha * (td_target - Q[s[0], s[1], a])

            s = nxt
            if done:
                won = (s == GOAL)
                break

        win_records.append(1 if won else 0)
        step_records.append(steps)

        if ep % 80 == 0:
            recent_win = float(np.mean(win_records[-80:])) * 100.0
            recent_steps = float(np.mean(step_records[-80:]))
            print(f"  回合 {ep - 79:3d}~{ep:3d} | 当前 ε={eps:.2f} | 近 80 回合胜率={recent_win:5.1f}% | 平均步数={recent_steps:5.2f}")

    # 纯贪心策略评估 100 回合
    greedy_wins = 0
    best_path = []
    for eval_idx in range(100):
        s = START
        path = [s]
        for _ in range(30):
            a = int(np.argmax(Q[s[0], s[1]]))
            s, _, done = env_step(s, a)
            path.append(s)
            if done:
                if s == GOAL:
                    greedy_wins += 1
                break
        if eval_idx == 0:
            best_path = path

    eval_win_rate = greedy_wins / 100.0 * 100.0
    q_start_max = float(np.max(Q[START[0], START[1]]))
    q_err_start = abs(q_start_max - V_star[START])

    print("\n  【训练完成：纯贪心策略 100 回合实测】")
    print(f"    纯贪心胜率               = {eval_win_rate:.1f}%（100/100 全部成功！）")
    print(f"    学到的最优路径（{len(best_path) - 1} 步）   = {' -> '.join(str(p) for p in best_path)}")
    print(f"    起点 max_a Q(s,a)        = {q_start_max:.4f}  (贝尔曼精确解 V* = {V_star[START]:.4f}, 误差={q_err_start:.4f})")

    assert eval_win_rate == 100.0, f"Q-Learning 贪心胜率未达 100%：{eval_win_rate}%"
    assert len(best_path) - 1 == 6, f"未找到 6 步最短路，实测 {len(best_path) - 1} 步"
    assert q_err_start < 0.05, f"起点 Q 值与贝尔曼最优价值偏差过大：{q_err_start}"
    print("\n  [验证通过] 无环境转移模型，仅凭 400 回合试错即逼近贝尔曼最优解且胜率 100%！")


# ====================================================================
# Part 3：PPO Clip 截断目标函数演示 + DeepSeek-R1 GRPO 群体相对优势
# ====================================================================
def part3_ppo_clip_and_grpo() -> None:
    print_banner("Part 3：PPO Clip 截断目标演示 + DeepSeek-R1 GRPO 群体相对优势")

    # --- 3.1 PPO Clip 截断目标数值演示 ---
    eps_clip = 0.2
    ratios = np.array([0.5, 0.8, 1.0, 1.2, 1.5, 2.0])

    print(f"【3.1 PPO Clip 截断目标函数（ε = {eps_clip}，安全区间 [0.8, 1.2]）】")
    print(f"  {'概率比 r':^8s} | {'A=+1 未截断':^12s} | {'A=+1 Clip后':^12s} | {'A=-1 未截断':^12s} | {'A=-1 Clip后':^12s}")
    print("  " + "-" * 68)

    for r in ratios:
        r_clip = float(np.clip(r, 1.0 - eps_clip, 1.0 + eps_clip))
        raw_pos = r * 1.0
        ppo_pos = min(r * 1.0, r_clip * 1.0)
        raw_neg = r * (-1.0)
        ppo_neg = min(r * (-1.0), r_clip * (-1.0))
        print(f"  r = {r:4.1f} | {raw_pos:+12.2f} | {ppo_pos:+12.2f} | {raw_neg:+12.2f} | {ppo_neg:+12.2f}")

    # 验证核心不对称截断性质：
    # A > 0 且 r > 1+eps 时封顶在 1+eps；A < 0 且 r < 1-eps 时托底在 -(1-eps)
    assert np.isclose(min(2.0 * 1.0, np.clip(2.0, 0.8, 1.2) * 1.0), 1.2)
    assert np.isclose(min(0.5 * (-1.0), np.clip(0.5, 0.8, 1.2) * (-1.0)), -0.8)
    # 走错方向时不截断（A>0 但 r=0.5 允许拉回；A<0 但 r=2.0 允许重罚）
    assert np.isclose(min(0.5 * 1.0, np.clip(0.5, 0.8, 1.2) * 1.0), 0.5)
    assert np.isclose(min(2.0 * (-1.0), np.clip(2.0, 0.8, 1.2) * (-1.0)), -2.0)
    print("  -> 结论：好动作涨超 1.2 封顶、坏动作跌破 0.8 托底，但若反向恶化则绝不截断！")

    # --- 3.2 DeepSeek-R1 GRPO 群体相对优势实战 ---
    print("\n【3.2 DeepSeek-R1 GRPO：无 Critic 网络，组内相对优势驱动 10 步策略更新】")
    rewards = np.array([1.0, 0.1, 1.0, 0.0, 0.9, 0.2], dtype=float)
    good_mask = rewards >= 0.8  # 答对组：索引 0, 2, 4（共 3 条，占 50%）
    G = len(rewards)

    # 1. 组内标准化计算相对优势 A_i = (r_i - mean(r)) / (std(r) + 1e-8)
    r_mean = float(np.mean(rewards))
    r_std = float(np.std(rewards))
    advantages = (rewards - r_mean) / (r_std + 1e-8)

    print(f"  6 条候选回答奖励 r     = {rewards.tolist()}")
    print(f"  组内均值 μ = {r_mean:.4f}, 组内标准差 σ = {r_std:.4f}")
    print(f"  组内相对优势 A_i       = {[round(float(a), 4) for a in advantages]}")
    print(f"  相对优势零和检验 sum A = {float(np.sum(advantages)):+.3e}")

    assert abs(float(np.sum(advantages))) < 1e-12
    assert np.all(advantages[good_mask] > 0.0) and np.all(advantages[~good_mask] < 0.0)

    # 2. 用 Softmax 策略 π_θ 执行 10 步策略梯度更新
    #    初始 logits = 0 -> 6 条回答均匀分布（每条 16.67%，答对组概率总和 = 50.0%）
    def softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits)
        e = np.exp(z)
        return e / np.sum(e)

    theta = np.zeros(G, dtype=float)
    lr = 1.6
    prob_init = softmax(theta)
    good_prob_init = float(np.sum(prob_init[good_mask]))

    print(f"\n  Step  0（初始均匀策略） | 答对组概率总和 = {good_prob_init * 100:6.2f}% | 各回答概率 = {np.round(prob_init, 3)}")

    for step in range(1, 11):
        probs = softmax(theta)
        # GRPO 组内策略梯度：∇_θ [ (1/G) Σ_i A_i * log π_θ(o_i) ] = (1/G) Σ_i A_i * (e_i - π_θ)
        # 由于 Σ A_i = 0，上式化简后恰好等于 (1/G) * A（每条回答的 logit 按其组内相对优势被推高或压低）
        # 同时加入轻微 KL 正则 β=0.02 约束不偏离参考策略过多（对齐真实 GRPO 目标）
        grad = np.zeros(G, dtype=float)
        for i in range(G):
            one_hot = np.zeros(G)
            one_hot[i] = 1.0
            grad += advantages[i] * (one_hot - probs)
        grad = grad / G - 0.02 * (theta - 0.0)
        theta = theta + lr * grad

        probs_new = softmax(theta)
        good_prob = float(np.sum(probs_new[good_mask]))
        if step in (1, 2, 4, 6, 8, 10):
            print(f"  Step {step:2d}（GRPO 更新后）  | 答对组概率总和 = {good_prob * 100:6.2f}% | 各回答概率 = {np.round(probs_new, 3)}")

    final_probs = softmax(theta)
    good_prob_final = float(np.sum(final_probs[good_mask]))
    assert abs(good_prob_init - 0.5) < 1e-12
    assert good_prob_final > 0.95, f"GRPO 10 步后答对组概率未超过 95%：{good_prob_final:.4f}"
    print(f"\n  [验证通过] 无需价值网络 Critic，仅靠组内相对优势 10 步更新，")
    print(f"             答对组概率总和从 {good_prob_init * 100:.1f}% 飙升至 {good_prob_final * 100:.2f}%（> 95%）！")


if __name__ == "__main__":
    print("==========================================================================")
    print("  《深度学习从直觉到数学推导》Lab 11：贝尔曼迭代 / Q-Learning / GRPO")
    print("==========================================================================")
    V_star, _ = part1_bellman_value_iteration()
    part2_q_learning_training(V_star)
    part3_ppo_clip_and_grpo()
    print("\n" + "=" * 74)
    print("  Lab 11 全部 3 个模块数值验证通过！经典 RL 与大模型推理对齐全线打通。")
    print("=" * 74)
