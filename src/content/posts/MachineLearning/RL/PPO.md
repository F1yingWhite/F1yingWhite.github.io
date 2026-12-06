---
title: PPO
description: 从 MDP 与策略梯度定理出发，完整推导 Baseline、GAE(λ)、重要性采样、TRPO 到 PPO-Clip 数值分情况解析与裁剪偏置陷阱，并剖析 RLHF 四模型联合目标及 PPO、GRPO 与 Dr.GRPO 的核心差异。
image: ""
published: 2025-07-23
tags:
  - 强化学习
category: 强化学习
draft: false
---

> **前置联动**：本文聚焦策略梯度与 PPO/GRPO 算法族的完整推导与工程落地；关于 KL 正则闭式解、Schulman `k3` 估计量的严格无偏非负证明以及 Performance Difference Lemma（PDL），可对照阅读 [优化与强化学习 01｜Bregman 散度、镜像下降、KL 正则闭式解与 PDL](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/)。

---

## 1. 从经典 MDP 到大语言模型的 Token 级策略建模

在强化学习（Reinforcement Learning, RL）中，智能体（Agent）与环境（Environment）通过持续交互学习最优决策策略。形式化地，我们用马尔可夫决策过程（MDP）五元组 $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ 来刻画这一过程：

- **状态空间 $\mathcal{S}$**：环境在时刻 $t$ 所处状态 $s_t \in \mathcal{S}$ 的集合；
- **动作空间 $\mathcal{A}$**：智能体可采取动作 $a_t \in \mathcal{A}$ 的集合；
- **状态转移概率 $P(s_{t+1} \mid s_t, a_t)$**：执行动作后环境跳转到下一状态的概率分布；
- **即时奖励 $r_t = R(s_t, a_t)$**：环境对单步动作给出的即时反馈；
- **折扣因子 $\gamma \in [0, 1]$**：权衡当前奖励与未来收益的超参数。

```mermaid
flowchart LR
    Agent["Agent 策略 πθ(a_t | s_t)"] -->|"动作 a_t"| Env["Environment 环境"]
    Env -->|"下一状态 s_{t+1} 与奖励 r_t"| Agent
```

从时刻 $t$ 开始的**折扣累积回报（Return）**定义为：

$$
G_t = \sum_{k=0}^{T-1-t} \gamma^k r_{t+k} = r_t + \gamma G_{t+1}.
$$

在此基础上定义三个核心价值函数：

- **状态价值函数（State-Value）**：在状态 $s$ 下按策略 $\pi$ 行动的期望回报 $V^\pi(s) = \mathbb{E}_\pi[G_t \mid s_t = s]$；
- **动作价值函数（Action-Value）**：在状态 $s$ 下先执行动作 $a$、之后按策略 $\pi$ 行动的期望回报 $Q^\pi(s, a) = \mathbb{E}_\pi[G_t \mid s_t = s, a_t = a]$；
- **优势函数（Advantage）**：动作 $a$ 相比于状态平均水平 $V^\pi(s)$ 多出来的收益 $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$。

### 映射到大语言模型（LLM）：Token 级自回归 MDP

把上述框架直接搬到 LLM 的后训练（Post-training / RLHF）中，每个组件都有完全一一对应的物理含义：

| MDP 概念 | 经典控制任务 | LLM 自回归生成（Token 级） |
| :--- | :--- | :--- |
| **状态 $s_t$** | 机器人关节位置、游戏画面 | 输入提示词与已生成前缀 $(x, y_{<t})$ |
| **动作 $a_t$** | 离散按键或连续力矩 | 当前步采样的下一个 Token $y_t \in \mathcal{V}$（词表） |
| **策略 $\pi_\theta(a_t \mid s_t)$** | 策略神经网络 | 语言模型输出的下一个 Token 条件概率 $\pi_\theta(y_t \mid x, y_{<t})$ |
| **状态转移 $P(s_{t+1} \mid s_t, a_t)$** | 带有随机性的物理引擎 | **确定性拼接**：$s_{t+1} = (x, y_{\le t})$（概率为 1） |
| **奖励 $r_t$** | 每帧得分 | 稀疏终局奖励 $R_\psi(x, y) \cdot \mathbb{I}[t=T]$（可叠加每步 KL 惩罚） |

由于 LLM 生成是确定性序列拼接，整条回复 $y = (y_1, \dots, y_T)$ 的轨迹概率直接分解为自回归连乘：

$$
\pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(y_t \mid x, y_{<t}).
$$

---

## 2. 策略梯度定理（REINFORCE）完整推导

策略梯度方法直接优化策略参数 $\theta$，目标是最大化轨迹期望回报：

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[G(\tau)] = \int P_\theta(\tau)\, G(\tau)\, \mathrm{d}\tau,
$$

其中轨迹 $\tau = (s_0, a_0, r_0, \dots, s_{T-1}, a_{T-1}, r_{T-1}, s_T)$ 的生成概率为：

$$
P_\theta(\tau) = \rho_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t).
$$

### 2.1 对数导数技巧（Log-Derivative Trick）

直接对 $J(\theta)$ 求梯度时，环境状态分布和转移概率 $P(s_{t+1} \mid s_t, a_t)$ 未知且不可微。利用恒等式 $\nabla_\theta P_\theta(\tau) = P_\theta(\tau) \nabla_\theta \log P_\theta(\tau)$，把梯度符号搬进期望内部：

$$
\begin{aligned}
\nabla_\theta J(\theta)
&= \int \nabla_\theta P_\theta(\tau)\, G(\tau)\, \mathrm{d}\tau \\
&= \int P_\theta(\tau)\, \nabla_\theta \log P_\theta(\tau)\, G(\tau)\, \mathrm{d}\tau \\
&= \mathbb{E}_{\tau \sim \pi_\theta}\!\big[\nabla_\theta \log P_\theta(\tau)\, G(\tau)\big].
\end{aligned}
$$

再看 $\log P_\theta(\tau)$ 对 $\theta$ 求梯度会发生什么——初态分布 $\rho_0(s_0)$ 与环境转移概率 $P(s_{t+1} \mid s_t, a_t)$ **完全不含 $\theta$，求导全部归零**！

$$
\begin{aligned}
\nabla_\theta \log P_\theta(\tau)
&= \nabla_\theta \left[\log \rho_0(s_0) + \sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T-1} \log P(s_{t+1} \mid s_t, a_t)\right] \\
&= \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t).
\end{aligned}
$$

### 2.2 因果性化简（Reward-to-Go）

如果直接把整条轨迹总回报 $G(\tau) = \sum_{k=0}^{T-1} \gamma^k r_k$ 乘在 $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 上，过去时刻 $k < t$ 的奖励会和当前动作 $a_t$ 强行耦合——但此刻的动作显然无法改变已经发生的过去！由条件期望性质可以证明，对任意 $k < t$：

$$
\mathbb{E}_{\tau \sim \pi_\theta}\!\big[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot r_k\big] = \mathbb{E}_{s_{0:t}, r_k}\!\Big[r_k \sum_{a_t} \nabla_\theta \pi_\theta(a_t \mid s_t)\Big] = \mathbb{E}\big[r_k \nabla_\theta 1\big] = 0.
$$

去掉所有 $k < t$ 的零期望噪声项后，就得到经典的 **REINFORCE 策略梯度定理**（使用因果未来回报 $G_t = \sum_{k=0}^{T-1-t} \gamma^k r_{t+k}$）：

$$
\boxed{
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t\right].
}
$$

对应的最小化损失函数（取负号用于梯度下降）为 $\mathcal{L}_{\text{PG}}(\theta) = -\hat{\mathbb{E}}_t[\log \pi_\theta(a_t \mid s_t)\, G_t]$。

---

## 3. Baseline 与优势函数 $A_t$：为什么需要“预期差”？

虽然 REINFORCE 梯度在数学上是无偏的，但直接拿 $G_t$ 当权重有两个致命缺陷：
1. **方差极高**：不同轨迹哪怕动作相同，后续随机性也会让 $G_t$ 剧烈抖动；
2. **缺乏相对好坏的刻度**：假设某局游戏里所有动作最终都能拿正分（$G_t > 0$），REINFORCE 会同时拉高所有动作的对数概率，只是好动作拉得略多、差动作拉得略少；在有限采样下，偶然采样到的次优动作反而会被错误强化。

### 3.1 任意仅依赖状态的 Baseline 都不引入偏差

假设我们在 $G_t$ 上减去一个只与状态 $s_t$ 有关、与动作 $a_t$ 无关的基线函数 $b(s_t)$，检验它对梯度期望的贡献：

$$
\begin{aligned}
\mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)}\!\big[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, b(s_t)\big]
&= b(s_t) \sum_{a_t \in \mathcal{A}} \pi_\theta(a_t \mid s_t)\, \frac{\nabla_\theta \pi_\theta(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)} \\
&= b(s_t)\, \nabla_\theta \sum_{a_t \in \mathcal{A}} \pi_\theta(a_t \mid s_t)
= b(s_t)\, \nabla_\theta 1 = 0.
\end{aligned}
$$

**只要 $b(s_t)$ 不偷看当前动作 $a_t$，减去它就能在严格保持梯度无偏的同时大幅压低方差。**

### 3.2 直觉理解 Advantage

取状态价值函数 $b(s_t) = V^\pi(s_t)$（由 Critic 模型预估）作为 Baseline，再结合 $\mathbb{E}[G_t \mid s_t, a_t] = Q^\pi(s_t, a_t)$，梯度权重自然变成了**优势函数（Advantage）**：

$$
A^\pi(s_t, a_t) = Q^\pi(s_t, a_t) - V^\pi(s_t).
$$

用游戏里的直觉来说：中路想支援发育路，选走大龙路后 Critic 告诉她“按当前局势平均预期能拿 1 个人头”（$V(s_t)=1$）；结果对面打野刚好不在，她一路收割了 2 个人头（$Q(s_t,a_t)=2$）。**多出来的那 $+1$ 个人头的“甜头”，就是优势 $A_t = 2 - 1 = +1$。**
- 当 $A_t > 0$：实际比预期好，提高动作概率 $\pi_\theta(a_t \mid s_t)$；
- 当 $A_t < 0$：实际不如平均预期（即使总回报本身为正！），压低动作概率 $\pi_\theta(a_t \mid s_t)$。

---

## 4. 广义优势估计 GAE($\lambda$) 完整推导

在实际训练中，$Q^\pi(s_t, a_t)$ 无法直接拿到，我们手头只有带参数的价值估计器 $V_\phi(s_t)$。如何用 $V_\phi$ 构造既低偏差又低方差的优势估计？这就引出了 Schulman 等人提出的 **Generalized Advantage Estimation, GAE($\lambda$)**。

### 4.1 从 TD 残差到 $n$-步优势估计

定义时刻 $t$ 的单步时序差分（TD）残差：

$$
\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t).
$$

注意当 $V = V^\pi$ 精确无误时，$\mathbb{E}[\delta_t^{V^\pi} \mid s_t, a_t] = r_t + \gamma \mathbb{E}[V^\pi(s_{t+1}) \mid s_t, a_t] - V^\pi(s_t) = Q^\pi(s_t, a_t) - V^\pi(s_t) = A^\pi(s_t, a_t)$，它是 $A^\pi$ 的无偏估计。

把视野往后拉长到 $n$ 步，定义 $n$-步优势估计 $\hat{A}_t^{(n)}$，并利用相邻项的**望远镜相消（Telescoping Sum）**：

$$
\begin{aligned}
\hat{A}_t^{(1)} &= \delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t), \\
\hat{A}_t^{(2)} &= \delta_t^V + \gamma \delta_{t+1}^V = r_t + \gamma r_{t+1} + \gamma^2 V(s_{t+2}) - V(s_t), \\
&\;\;\vdots \\
\hat{A}_t^{(n)} &= \sum_{l=0}^{n-1} \gamma^l \delta_{t+l}^V = \left(\sum_{l=0}^{n-1} \gamma^l r_{t+l}\right) + \gamma^n V(s_{t+n}) - V(s_t).
\end{aligned}
$$

展开看得很清楚：中间所有的 $-\gamma^l V(s_{t+l})$ 和 $+\gamma^l V(s_{t+l})$ 逐项消光，只剩头尾！

### 4.2 指数加权平均导出 GAE($\lambda$)

固定选某一个 $n$ 太死板，GAE 对所有步长 $n = 1, 2, \dots$ 的估计量按系数 $(1-\lambda)\lambda^{n-1}$（其中 $\lambda \in [0, 1]$，权重和为 $(1-\lambda)\sum_{n=1}^\infty \lambda^{n-1} = 1$）做指数加权平均：

$$
\begin{aligned}
\hat{A}_t^{\mathrm{GAE}(\gamma,\lambda)}
&= (1-\lambda)\sum_{n=1}^{\infty} \lambda^{n-1} \hat{A}_t^{(n)} \\
&= (1-\lambda)\Big(\delta_t^V + \lambda(\delta_t^V + \gamma \delta_{t+1}^V) + \lambda^2(\delta_t^V + \gamma\delta_{t+1}^V + \gamma^2\delta_{t+2}^V) + \cdots\Big).
\end{aligned}
$$

把同一个 $\delta_{t+l}^V$ 合并同类项：$\delta_{t+l}^V$ 出现在所有 $n \ge l+1$ 的项中，它的总系数是：

$$
(1-\lambda) \gamma^l \sum_{n=l+1}^{\infty} \lambda^{n-1} = (1-\lambda)\gamma^l \cdot \frac{\lambda^l}{1-\lambda} = (\gamma\lambda)^l.
$$

于是 $(1-\lambda)$ 精准消掉，得到极其简洁的递推与展开形式：

$$
\boxed{
\hat{A}_t^{\mathrm{GAE}(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l}^V = \delta_t^V + \gamma\lambda\, \hat{A}_{t+1}^{\mathrm{GAE}(\gamma,\lambda)}.
}
$$

### 4.3 $\lambda$ 控制的偏差-方差权衡（Bias-Variance Tradeoff）

| 特殊取值 | 退化形式 | 偏差（Bias）与方差（Variance）特性 | 工程常用场景 |
| :--- | :--- | :--- | :--- |
| **$\lambda = 0$** | $\hat{A}_t = \delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)$ | **低方差、高偏差**：严重依赖 Critic $V$ 的估值准度 | 价值函数非常准确或单步密集反馈任务 |
| **$\lambda = 1$** | $\hat{A}_t = \sum_{l=0}^{\infty}\gamma^l r_{t+l} - V(s_t)$ | **无偏（对真实 $\gamma$ 回报）、高方差**：累加整条轨迹噪声 | 蒙特卡洛风格估计；等价于无 Critic 偏差路径 |
| **$\lambda \in [0.9, 0.99]$** | 指数衰减加权的多步 TD 残差 | **折中甜点区**：用近期真实奖励冲淡 $V$ 的偏差，同时用 $(\gamma\lambda)^l$ 截断远期噪声 | 经典 PPO-RLHF 通常取 $\gamma=1.0, \lambda=0.95$ |

---

## 5. 重要性采样（Importance Sampling）与样本复用

标准 REINFORCE 是严格的 **On-policy** 算法：用当前策略 $\pi_\theta$ 采一批轨迹，做完 1 次梯度更新后参数变成 $\theta'$，旧数据就必须全部丢弃，否则分布不匹配。在 LLM 训练里，Rollout 生成比反向传播慢得多，每采一批数据只更新一次实在太奢侈。

为了把收集好的一批经验复用多个 Epoch（Mini-batch 多轮更新），引入**重要性采样比率（Importance Sampling Ratio）**：

$$
\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}.
$$

利用期望换元恒等式 $\mathbb{E}_{a \sim \pi_\theta}[f(a)] = \mathbb{E}_{a \sim \pi_{\theta_{\text{old}}}}[\rho_t(\theta) f(a)]$，记采样时的旧策略为 $\pi_{\theta_{\text{old}}}$，我们可以写出以旧策略样本评估新策略的替代目标（Surrogate Objective）：

$$
L^{\mathrm{IS}}(\theta) = \hat{\mathbb{E}}_{t \sim \pi_{\theta_{\text{old}}}}\!\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} \hat{A}_t\right] = \hat{\mathbb{E}}_{t \sim \pi_{\theta_{\text{old}}}}\!\big[\rho_t(\theta)\, \hat{A}_t\big].
$$

验证一下它在 $\theta = \theta_{\text{old}}$ 处的梯度：此时 $\rho_t(\theta_{\text{old}}) = 1$，且 $\nabla_\theta \rho_t(\theta)|_{\theta=\theta_{\text{old}}} = \frac{\nabla_\theta \pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} = \nabla_\theta \log \pi_\theta(a_t \mid s_t)|_{\theta_{\text{old}}}$，因此**一阶导数与真实策略梯度完全一致**。

但这里藏着一只拦路虎：**如果毫无约束地多步最大化 $L^{\mathrm{IS}}(\theta)$，一旦 $\pi_\theta$ 偏离 $\pi_{\theta_{\text{old}}}$ 太远：**
1. 状态访问分布 $d^{\pi_\theta}(s)$ 已经不再等于旧策略的 $d^{\pi_{\theta_{\text{old}}}}(s)$，单步比值 $\rho_t(\theta)$ 无法修正状态分布偏移；
2. 对于 $\hat{A}_t > 0$ 的样本，优化器会把 $\rho_t(\theta)$ 疯狂推大，导致梯度爆炸、策略瞬间坍塌（Policy Collapse）。

---

## 6. 从 TRPO 信赖域到 PPO-Clip 核心目标

### 6.1 TRPO 的思路与计算瓶颈

由 Performance Difference Lemma（PDL）可知，当新旧策略距离足够近时，状态分布偏移引起的误差有界。**TRPO（Trust Region Policy Optimization）** 把每一步策略更新限制在一个平均 KL 信赖域内：

$$
\max_\theta\; \hat{\mathbb{E}}_t\!\big[\rho_t(\theta)\, \hat{A}_t\big]
\quad \text{s.t.} \quad
\hat{\mathbb{E}}_t\!\Big[D_{\mathrm{KL}}\big(\pi_{\theta_{\text{old}}}(\cdot \mid s_t) \,\|\, \pi_\theta(\cdot \mid s_t)\big)\Big] \le \delta.
$$

TRPO 对目标做一阶线性化、对 KL 约束做二阶泰勒展开（Fisher 信息矩阵 $F$），需要用共轭梯度法求解 $F^{-1}g$ 再做线搜索——对于动辄几十亿、几百亿参数的 LLM 而言，计算与显存开销几乎不可接受。

### 6.2 PPO-Clip：一阶实现同样效果的“截断护栏”

Schulman 等人在 PPO 中抛弃了二阶约束，直接把信赖域思想塞进一个**纯一阶可微的裁剪替代目标（Clipped Surrogate Objective）**中：

$$
\boxed{
L^{\mathrm{CLIP}}(\theta) = \hat{\mathbb{E}}_t\!\Big[\min\Big(\rho_t(\theta)\hat{A}_t,\;\; \mathrm{clip}\big(\rho_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_t\Big)\Big],
}
$$

其中 $\epsilon$ 是裁剪阈值（常见取 $\epsilon = 0.2$）。注意外层取 $\min$ 意味着：**我们永远站在对策略更新最保守（取悲观下界）的一侧，既不让好动作一次涨太猛，也不让坏动作一次砍太狠（等等——看下面表里的细节，其实这里极其精妙！）**。

### 6.3 显式分情况数值表：$\hat{A}_t > 0$ vs $\hat{A}_t < 0$

以超参数 $\epsilon = 0.2$（即合法区间 $[0.8, 1.2]$）为例，取两个具体优势值 $\hat{A}_t = +2.0$（好动作）与 $\hat{A}_t = -2.0$（坏动作），逐区间手算 $\min$ 到底选中了谁：

| 优势符号 | 比率区间（以 $\epsilon=0.2$ 为例） | 未裁剪项 $\rho_t \hat{A}_t$ | 裁剪项 $\mathrm{clip}(\rho_t,0.8,1.2)\hat{A}_t$ | $\min(\text{未裁剪}, \text{裁剪})$ 结果 | 对 $\theta$ 的梯度方向与物理含义 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **$\hat{A}_t = +2$** | $\rho_t = 0.5 < 1-\epsilon$ | $1.0$ | $0.8 \times 2 = 1.6$ | **未裁剪项 $1.0$** | **保留梯度**：动作好但概率跌太低，拉回来不加限制 |
| **$\hat{A}_t = +2$** | $\rho_t = 1.1 \in [0.8, 1.2]$ | $2.2$ | $1.1 \times 2 = 2.2$ | **相等 $2.2$** | **正常更新**：安全区内按正比推高概率 |
| **$\hat{A}_t = +2$** | $\rho_t = 1.5 > 1+\epsilon$ | $3.0$ | $1.2 \times 2 = 2.4$ | **裁剪项 $2.4$（平台）** | **梯度归零**：好动作概率已涨超 $20\%$，停止继续奖励 |
| **$\hat{A}_t = -2$** | $\rho_t = 0.5 < 1-\epsilon$ | $-1.0$ | $0.8 \times (-2) = -1.6$ | **裁剪项 $-1.6$（平台）** | **梯度归零**：坏动作概率已压低超 $20\%$，停止继续惩罚 |
| **$\hat{A}_t = -2$** | $\rho_t = 1.1 \in [0.8, 1.2]$ | $-2.2$ | $1.1 \times (-2) = -2.2$ | **相等 $-2.2$** | **正常更新**：安全区内按正比压低概率 |
| **$\hat{A}_t = -2$** | $\rho_t = 1.5 > 1+\epsilon$ | $-3.0$ | $1.2 \times (-2) = -2.4$ | **未裁剪项 $-3.0$** | **保留梯度**：坏动作概率反而涨太高，放开惩罚把它猛拉回来 |

对照第 1 行和第 6 行能一眼看懂 $\min$ 的几何精髓：
- **它不是对称截断梯度，而是只截断“继续把 $\rho_t$ 推离 $1$ 的激进更新”（$\hat{A}_t>0$ 且 $\rho_t > 1+\epsilon$，或 $\hat{A}_t<0$ 且 $\rho_t < 1-\epsilon$）**；
- 如果新策略意外走反了（比如好动作概率掉到 $0.5$，或者坏动作概率飙到 $1.5$），$\min$ 会精准放开护栏，给出完整梯度把它拽回 $[1-\epsilon, 1+\epsilon]$ 信赖区！

### 6.4 容易踩坑的数学细节：为什么裁剪 + 控制变量（Baseline）会引入偏置？

许多初学者把 $L^{\mathrm{CLIP}}$ 当成“带方差缩减的无偏策略梯度”，但实际上这里存在一个微妙却真实的数学陷阱：**PPO-Clip 本身不是无偏策略梯度估计量；如果把未中心化的信号或额外的控制变量（Control Variate）直接塞进 $\min(\rho_t \hat{A}_t, \mathrm{clip}(\rho_t)\hat{A}_t)$ 内部，就会破坏零期望抵消性质，引入梯度偏置。**

原因很直接：
1. 对于无裁剪的重要性采样目标 $\rho_t(\theta)(G_t - b(s_t))$，梯度对 $\pi_{\theta_{\text{old}}}$ 取期望时满足 $\mathbb{E}_{a_t \sim \pi_{\theta_{\text{old}}}}[\nabla_\theta \rho_t(\theta) b(s_t)] = b(s_t) \nabla_\theta \sum_{a_t} \pi_\theta(a_t \mid s_t) = 0$，**之所以能完全消掉，依赖的是所有动作 $a_t$ 上 $\nabla_\theta \rho_t(\theta)$ 的权重都是严格的 $1$**。
2. 一旦套上 $\min(\rho_t \hat{A}_t, \mathrm{clip}(\rho_t)\hat{A}_t)$，梯度的指示函数 $I(s_t, a_t) = \mathbb{I}[\text{未触发裁剪}]$ 会随动作 $a_t$ 变化（某些 $\rho_t$ 越界的动作梯度直接变成 $0$，而另外一些动作没有），而且 $\hat{A}_t$ 的符号本身也会反转触发哪一侧裁剪！此时：

$$
\mathbb{E}_{a_t \sim \pi_{\theta_{\text{old}}}}\!\Big[I(s_t, a_t)\,\nabla_\theta \rho_t(\theta)\, b(s_t)\Big] \ne 0.
$$

3. 因此，在工程上**绝不能**先把优势减去控制变量再当“等价无偏更新”硬套两层裁剪；如果要在裁剪目标下使用 Baseline，必须保证优势估计 $\hat{A}_t$ 本身先完成无偏/低方差中心化（如 GAE 或组内均值去中心化），并在裁剪外部理解它属于一种**一阶悲观信赖域近端近似**，而不是严格无偏的蒙特卡洛梯度估计。

---

## 7. RLHF 四模型架构与完整联合损失函数

回到大语言模型的经典 PPO-RLHF 训练流程，系统里同时存在 **4 个模型**，其中 2 个参数更新、2 个参数冻结：

```mermaid
flowchart TB
    Prompt["Prompt x"] --> Actor["Actor Model πθ (训练更新)"]
    Prompt --> Ref["Reference Model π_ref (参数冻结)"]
    Actor -->|"生成回复 y"| RM["Reward Model Rψ (参数冻结)"]
    Actor -->|"生成回复 y"| Critic["Critic Model Vφ (训练更新)"]
    Actor -->|"log πθ(y_t | s_t)"| KL["KL 散度计算 (Schulman k3)"]
    Ref -->|"log π_ref(y_t | s_t)"| KL
    RM -->|"终局分数 Rψ(x, y)"| GAE["GAE(λ) 优势与回报计算"]
    KL -->|"Token 级 KL 惩罚"| GAE
    Critic -->|"状态价值 Vφ(s_t)"| GAE
    GAE -->|"Advantage Â_t"| ActorLoss["Actor Clip Loss"]
    GAE -->|"Target Return R̂_t"| CriticLoss["Critic MSE Loss"]
```

### 7.1 四个角色的精确分工

1. **Actor Model（演员模型 $\pi_\theta$，更新）**：待对齐的目标语言模型，初始化自 SFT 模型，接收 $s_t = (x, y_{<t})$ 并采样 $a_t = y_t$。
2. **Critic Model（评论家模型 $V_\phi$，更新）**：通常与 Actor（或 Reward Model）共享同架构并在最后一层接标量线性头，预测每个 Token 位置 $t$ 的状态价值 $V_\phi(s_t)$，用于计算 GAE 优势。**之所以不能冻结 Critic，是因为随着 Actor 策略变强，同一前缀下的预期未来收益 $V^{\pi_\theta}(s_t)$ 也在动态升高**。
3. **Reward Model（奖励模型 $R_\psi$，冻结）**：在人类偏好数据集上预训练好的裁判模型（或规则/代码验证器），当整条回复生成完毕（$t=T$）后给出客观终局打分 $R_\psi(x, y)$。
4. **Reference Model（参考模型 $\pi_{\text{ref}}$，冻结）**：固定不变的初始 SFT 模型快照，充当“防训歪锚点”，防止 $\pi_\theta$ 为了刷高 $R_\psi$ 而偏离正常语言分布（Reward Hacking）。

### 7.2 Token 级塑形奖励与 Schulman `k3` KL 散度

在经典 RLHF 实现（如 OpenAI / TRL）中，Reward Model 只在最后一个 Token 给出稀疏分 $R_\psi(x, y)$，而 KL 惩罚则逐 Token 扣在每一步即时奖励里：

$$
r_t = R_\psi(x, y)\cdot \mathbb{I}[t = T] - \beta\, \hat{D}_{\mathrm{KL}}\big(\pi_\theta(\cdot \mid s_t) \,\|\, \pi_{\text{ref}}(\cdot \mid s_t)\big).
$$

在工程中，前向计算可以直接用单样本近似 $k_1(r) = -\log r = \log\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{ref}}(a_t \mid s_t)}$（其中 $r = \frac{\pi_{\text{ref}}(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}$），但正如 [优化与强化学习 01](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/) 所证，直接用 $-\log r$ 会在单样本上吐出负值且方差很大；当把 KL 惩罚作为正则项直接写进损失函数（如 GRPO、DeepSeek-R1、veRL 等现代框架）时，业界标配是 **Schulman `k3` 估计量**：

$$
\boxed{
\hat{D}_{k3}\!\left(r_t^{\mathrm{ref}}\right) = r_t^{\mathrm{ref}} - 1 - \log r_t^{\mathrm{ref}}, \qquad r_t^{\mathrm{ref}} = \frac{\pi_{\text{ref}}(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}.
}
$$

它同时满足两条硬性质：**严格逐点非负**（由 $e^u \ge 1 + u$ 保证，永远 $\ge 0$）且**严格无偏**（因为 $\mathbb{E}_{a_t \sim \pi_\theta}[r_t^{\mathrm{ref}}] = 1$）。

### 7.3 PPO-RLHF 完整联合优化目标

把四项全部拼起来，PPO 在一次参数更新中最小化的总损失为：

$$
\mathcal{L}_{\mathrm{PPO}}(\theta, \phi) = \mathcal{L}_{\mathrm{Actor}}^{\mathrm{CLIP}}(\theta) + c_1\, \mathcal{L}_{\mathrm{Critic}}(\phi) - c_2\, \mathcal{H}(\pi_\theta) + \beta\, \hat{D}_{k3}(\pi_\theta \,\|\, \pi_{\text{ref}}),
$$

每一项的精确展开如下：

1. **Actor 裁剪损失（最小化取负号）**：

$$
\mathcal{L}_{\mathrm{Actor}}^{\mathrm{CLIP}}(\theta) = -\hat{\mathbb{E}}_t\!\Big[\min\Big(\rho_t(\theta)\hat{A}_t,\;\; \mathrm{clip}\big(\rho_t(\theta), 1-\epsilon, 1+\epsilon\big)\hat{A}_t\Big)\Big].
$$

2. **Critic 价值拟合损失（带可选的价值裁剪）**：目标回报 $\hat{R}_t = \hat{A}_t^{\mathrm{GAE}} + V_{\phi_{\text{old}}}(s_t)$，

$$
\mathcal{L}_{\mathrm{Critic}}(\phi) = \frac{1}{2}\,\hat{\mathbb{E}}_t\!\Big[\max\Big(\big(V_\phi(s_t) - \hat{R}_t\big)^2,\;\; \big(\mathrm{clip}(V_\phi(s_t),\, V_{\phi_{\text{old}}}(s_t)-\epsilon_v,\, V_{\phi_{\text{old}}}(s_t)+\epsilon_v) - \hat{R}_t\big)^2\Big)\Big].
$$

3. **策略熵奖励（Entropy Bonus）**：鼓励探索、防止词表分布过早塌缩为单峰确定性输出，

$$
\mathcal{H}(\pi_\theta) = \hat{\mathbb{E}}_t\!\left[-\sum_{v \in \mathcal{V}} \pi_\theta(v \mid s_t)\log \pi_\theta(v \mid s_t)\right].
$$

4. **KL 正则项（若未放入奖励 $r_t$ 中则放入损失）**：使用上面给出的逐 Token `k3` 估计量（注意若按 $\pi_\theta$ 求梯度，不要对 `k3` 里的 $\pi_\theta$ 错误截断梯度，否则无法提供 KL 拉力）。

---

## 8. 演进与前沿对比：PPO vs GRPO vs Dr.GRPO

在推理大模型（DeepSeek-R1、Qwen-RLVR 等）的冲击下，PPO 的重型 4 模型显存架构显得过于笨重（尤其 Critic 与 Actor 同规模时显存直接翻倍，且长推理链上 Token 级 $V_\phi(s_t)$ 极难拟合准确）。**GRPO** 与 **Dr.GRPO** 正是为了解决这一痛点而演化出的关键变体。

### 8.1 GRPO（Group Relative Policy Optimization）

DeepSeekMath / DeepSeek-R1 采用的 **GRPO** 直接砍掉了 Critic 模型：对于同一个 Prompt $x$，从旧策略 $\pi_{\theta_{\text{old}}}$ 中并行采样一组 $G$ 条完整回答 $\{y_1, y_2, \dots, y_G\}$，拿到它们的组内奖励 $\{R_1, R_2, \dots, R_G\}$ 后，用组内均值与标准差直接构造每条轨迹共享的相对优势：

$$
\hat{A}_{i, t}^{\mathrm{GRPO}} = \frac{R_i - \mathrm{mean}(\{R_1, \dots, R_G\})}{\mathrm{std}(\{R_1, \dots, R_G\})}.
$$

同一条回答 $y_i$ 内的所有 Token $t = 1, \dots, |y_i|$ 共享同一个标量优势 $\hat{A}_i$。原始 GRPO 的目标函数为：

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{x, \{y_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}}\!\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \Big(\min\!\big(\rho_{i,t}\hat{A}_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\big) - \beta\, \hat{D}_{k3}(r_{i,t}^{\mathrm{ref}})\Big)\right].
$$

### 8.2 Dr.GRPO：修正 GRPO 的两大隐含偏置

Liu 等人在 *Understanding R1-Zero-Like Training: A Critical Perspective*（Dr.GRPO, 2025）中一针见血地指出，原始 GRPO 公式里藏着两处违背无偏策略梯度的偏差：

1. **回复长度偏置（Response-Level Length Bias）**：
   公式里按每条回复各自的长度 $\frac{1}{|y_i|}$ 做平均，这导致：
   - 当回答**正确**（$\hat{A}_i > 0$）时，短回复每个 Token 分到的权重更大，激励正确输出变短；
   - 当回答**错误**（$\hat{A}_i < 0$）时，长回复每个 Token 分到的负惩罚被 $|y_i|$ 稀释得很小！结果模型一旦做不出来就会倾向于“越写越长、水字数拖延”，出现无意义的长度膨胀（Length Inflation）。
   - **修正**：去掉 $\frac{1}{|y_i|}$，改为对组内 Token 总梯度除以固定常数（如生成上限 $L_{\max}$ 或 Batch 内固定缩放因子），恢复每个 Token 等权重的无偏轨迹梯度。
2. **题目难度标准差偏置（Difficulty-Level Std Bias）**：
   用组内标准差 $\mathrm{std}(\{R_j\})$ 做归一化，会让极简单或极困难的题目（组内几乎全对或全错，$\mathrm{std} \to 0$）一旦出现极个别异类样本，优势放大几十倍，等价于给了极端难度题过大的梯度权重。
   - **修正**：直接去掉标准差除数，退化为纯净的组内去中心化优势 $\hat{A}_i^{\mathrm{Dr.GRPO}} = R_i - \mathrm{mean}(\{R_1, \dots, R_G\})$（仅相差常数倍缩放的 RLOO / REINFORCE 基线）。

### 8.3 三代算法全景对比

| 维度 | PPO (RLHF) | GRPO (DeepSeek-R1) | Dr.GRPO |
| :--- | :--- | :--- | :--- |
| **需要 Critic 模型** | **是**（显存开销大，需 4 模型驻留） | **否**（省去 Critic，仅 3 模型或无 RM 仅 2 模型） | **否** |
| **优势函数 $\hat{A}_{i,t}$** | Token 级 $\mathrm{GAE}(\gamma, \lambda)$ | 组内 z-score：$\frac{R_i - \mu_R}{\sigma_R}$ | 组内去中心化：$R_i - \mu_R$ |
| **长度归一化方式** | 通常按 Batch 总有效 Token 数平均 | 按单条回复长度 $1/\|y_i\|$ 平均（**引入长度偏置**） | 按固定常数 $1/L_{\max}$ 平均（**消除长度偏置**） |
| **KL 散度位置** | 常嵌入 Token 即时奖励 $r_t$ | 直接作为 `k3` 正则项加入 Loss | 直接作为 `k3` 正则项加入 Loss（RLVR 常设 $\beta=0$ 或极小） |
| **核心适用场景** | 密集过程反馈、多轮复杂交互、对话对齐 | 可验证推理任务（数学、代码）与省显存训练 | 追求无偏长思维链优化、抑制无意义啰嗦膨胀 |

---

## 9. LLM 强化学习工程实战中的四大常见陷阱

1. **截断幻觉（Truncation Illusion）**：
   如果某条 Rollout 撞到了 `max_new_tokens` 上限被强行截断（未吐出 EOS），千万不要像正常结束一样把末尾状态的价值硬设为 $V(s_T) = 0$，否则模型会误以为“写到截断不给终局惩罚”。正确做法是区分 `terminated`（正常结束，$V=0$）与 `truncated`（超时截断，保留 $V(s_T)$ 做 Bootstrap，或在 GRPO 中对未结束样本给明确超时负惩罚/Mask 处理）。
2. **奖励黑客与古德哈特定律（Reward Hacking / Over-optimization）**：
   当策略过度迎合固定 Reward Model 的偏好漏洞（例如用大量看似礼貌的免责声明、特定格式列表或超长废话刷分），会出现“RM 分数一路狂飙，但人工评估与真实基准掉头下跌”的现象。必须依靠合理的 KL 惩罚系数 $\beta$、早停机制以及定期更新/集成裁判模型来抑制。
3. **熵坍塌（Entropy Collapse）**：
   在多轮 Off-policy 更新或裁剪范围过大时，策略可能迅速坍塌到少数高频套话模板，表现为生成多样性归零、后期训练完全停滞。可以通过监控 Policy Entropy 曲线、动态调整 Entropy Bonus $c_2$ 或采用非对称 Clip-Higher（如 DAPO 中的 $\epsilon_{\text{high}} > \epsilon_{\text{low}}$）来保护低概率探索路径。
4. **重要性比率数值溢出与推理-训练引擎精度不一致**：
   在大型分布式框架中，vLLM/SGLang（Rollout 引擎）与 FSDP/Megatron（训练引擎）的算子精度或 KV-Cache 实现差异会导致同一个 Token 的 $\pi_{\theta_{\text{old}}}$ 与重新前向算出的 $\pi_{\theta_{\text{old}}}'$ 略有不同，在极端低概率 Token 上放大成 $\rho_t \gg 1$。工程上应务必用**训练引擎自身的旧参数前向**计算对齐分母，或开启 Token 级比率极值过滤（TIS / Dual-Clip PPO）。
