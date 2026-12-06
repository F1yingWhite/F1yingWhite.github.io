---
title: 优化与强化学习 03｜鞅、停时、持续 PAC 泛化界与次模探索
published: 2026-12-05
description: 从信息流与鞅出发，手推可选停时定理、Azuma-Hoeffding 与 Freedman 不等式、Ville 随时有效不等式与持续 PAC-Bayes 泛化界，以及次模函数边际递减与贪心 (1-1/e) 近似比。
image: ""
tags:
  - 数学
  - 最优化
  - 强化学习
category: 数学
draft: false
slug: 数学/优化与强化学习/03-鞅、停时、持续-PAC-泛化界与次模探索
lang: zh_CN
---

[数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [本课程目录](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [← 上一章](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/02-%E7%AD%96%E7%95%A5%E6%A2%AF%E5%BA%A6%E3%80%81%E9%87%8D%E8%A6%81%E6%80%A7%E9%87%87%E6%A0%B7%E4%B8%8E%E6%8E%A7%E5%88%B6%E5%8F%98%E9%87%8F%E6%96%B9%E5%B7%AE%E7%BC%A9%E5%87%8F/) · [下一章 →](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/04-%E5%8F%8C%E5%B1%82%E4%BC%98%E5%8C%96%E3%80%81Stackelberg-%E5%8D%9A%E5%BC%88%E4%B8%8E%E5%8D%8F%E5%90%8C%E8%BF%9B%E5%8C%96%E5%8A%A8%E5%8A%9B%E5%AD%A6/)

## 为什么“边跑边看、涨了就停”的评测，会把纯随机噪声吹成大突破？

想象你在做一次新 Prompt 或新 RL 策略的线上对比评测：每跑一道题，新旧模型正面 PK 一次，赢记 $X_t = +1$，输记 $X_t = -1$。实际上新策略跟老基线**一模一样**（真实胜率正好 $50\%$），但你并不知道。

按教材里的固定样本量 $z$ 检验，你原本设了 $5\%$ 的误报红线：累计胜负差 $S_t = \sum_{s=1}^t X_s$ 满足 $|S_t| / \sqrt{t} \ge 1.96$ 就宣布「统计显著，可以发版！」。如果你老老实实一口气跑满 $T = 100$ 题再看一眼，把纯噪声误报成突破的概率确实只有 **$5.69\%$**（离散二项分布的精确值）。

但现实里没人忍得住不看监控面板。如果你每跑完一题就瞄一眼看板，只要 $t \in \{1, 2, \dots, T\}$ 里**有任何一刻** $|S_t| / \sqrt{t}$ 冲过 $1.96$ 就立刻喊停发喜报，真实误报率会涨到多少？直接用动态规划把所有路径算死：
- 盯着跑到 $T = 100$ 题：误报率从 $5.69\%$ 暴涨到 **$36.4\%$**；
- 盯着跑到 $T = 1000$ 题：误报率直接冲破一半，达到 **$52.4\%$**！

更头疼的是，在强化学习采样和 Agent 自适应进化里，数据连**独立同分布（i.i.d.）** 都不是：第 $t$ 轮用的策略 $\pi_t$、挑的题目、甚至下一步进到的状态 $s_t$，全都取决于前 $t-1$ 轮的成败。老朋友 Hoeffding 不等式需要样本互相独立，传统 $p$ 值需要样本量提前锁死——这两根拐杖在现代 RL 和大模型评测里同时断了。

这一章我们一步步搭起五根能扛住**自适应依赖 + 随时偷看 + 有限预算探索**的数学顶梁柱：
1. **信息流、鞅与鞅差序列**：i.i.d. 失效之后，怎么把自适应随机过程重新理出干净结构；
2. **停时与可选停时定理（OST）**：看盘喊停什么时候公平、什么时候作弊；
3. **Azuma–Hoeffding、Freedman 与 Ville 随时有效不等式**：造出哪怕你每一秒都在偷看也永远守住 $5\%$ 误报红线的置信序列（e-process）；
4. **PAC-Bayes 与持续泛化界**：无缝接上第 01 章的 KL 正则变分结构，把泛化保证推进到多轮自适应学习；
5. **次模函数与贪心 $(1 - 1/e)$ 保证**：当算力或上下文预算只够挑 $k$ 条轨迹 / 工具 / 测试题时，怎么保证贪心探索稳拿全局最优的 $63.2\%$ 以上。

---

## 1．信息流、鞅与鞅差序列：i.i.d. 失效后的救命骨架

在 [概率论与统计 04 · 大数定律、中心极限定理与尾巴界](/posts/%E6%95%B0%E5%AD%A6/%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E7%BB%9F%E8%AE%A1/04-%E5%A4%A7%E6%95%B0%E5%AE%9A%E5%BE%8B%E3%80%81%E4%B8%AD%E5%BF%83%E6%9E%81%E9%99%90%E5%AE%9A%E7%90%86%E4%B8%8E%E5%B0%BE%E5%B7%B4%E7%95%8C/) 里，证明 Hoeffding 不等式的核心一步是把和的指数拆成独立乘积：$\mathbb{E}[e^{\lambda \sum X_t}] = \prod_t \mathbb{E}[e^{\lambda X_t}]$。

放到强化学习 rollout 或在线 A/B 里，这一步当场失效——第 $t$ 步的奖励分布和策略参数是看着前 $t-1$ 步历史动态改出来的，$X_t$ 跟 $X_{t-1}$ 根本不独立。但好消息是：**时间是单向流淌的**。第 $t$ 步的随机性虽然依赖过去，却看不到未来。把“截至 $t$ 时刻已知的全部历史”形式化，就是**信息流（Filtration）**。

### 信息流、适应过程与鞅的严格定义

给定概率空间上的递增 $\sigma$-代数族

$$
\mathcal{F}_0 \subseteq \mathcal{F}_1 \subseteq \mathcal{F}_2 \subseteq \dots \subseteq \mathcal{F}_t \subseteq \dots
$$

我们把 $(\mathcal{F}_t)_{t \ge 0}$ 叫做**信息流**。直觉上不需要背测度论术语，把它当成“截至第 $t$ 轮收盘时，日志里已经记下来的全部事实”（例如 $\mathcal{F}_t = \sigma(X_1, \dots, X_t)$，$\mathcal{F}_0$ 代表开局前的先验信息）：
- 若随机变量 $M_t$ 由截至 $t$ 时刻的信息完全确定（$\mathcal{F}_t$-可测），称序列 $(M_t)_{t \ge 0}$ 是**适应的（Adapted）**；
- 若随机变量 $H_t$ 在第 $t$ 轮开奖**之前**就已敲定（$\mathcal{F}_{t-1}$-可测），称序列 $(H_t)_{t \ge 1}$ 是**可预测的（Predictable）**——例如你根据历史日志调出来的第 $t$ 轮策略 $\pi_t$、第 $t$ 轮的下注额或学习率。

若适应序列 $(M_t)_{t \ge 0}$ 满足每步绝对可积 $\mathbb{E}[|M_t|] < \infty$，且对一切 $t \ge 0$ 都有：

$$
\boxed{
\begin{aligned}
\text{鞅（Martingale）} &: \quad \mathbb{E}[M_{t+1} \mid \mathcal{F}_t] = M_t, \\
\text{上鞅（Supermartingale）} &: \quad \mathbb{E}[M_{t+1} \mid \mathcal{F}_t] \le M_t, \\
\text{下鞅（Submartingale）} &: \quad \mathbb{E}[M_{t+1} \mid \mathcal{F}_t] \ge M_t.
\end{aligned}
}
$$

把 $M_t$ 想象成赌桌上的账户余额：**鞅**是绝对公平的赌局（知道之前所有牌局，下一把收盘的期望余额照样等于手头余额）；**上鞅**是平均走下坡路、至多公平的赌局（英文 super 反而对应 $\le$，记法是“当前值比未来期望更高”，后面造随时有效上界全靠它）；**下鞅**则是平均往上走的赌局。

套用 [概率论与统计 03](/posts/%E6%95%B0%E5%AD%A6/%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E7%BB%9F%E8%AE%A1/03-%E6%9C%9F%E6%9C%9B%E3%80%81%E6%96%B9%E5%B7%AE%E3%80%81%E8%81%94%E5%90%88%E5%88%86%E5%B8%83%E4%B8%8E%E6%9D%A1%E4%BB%B6%E6%9C%9F%E6%9C%9B/) 里的**重期望公式（塔性质）**，把两边同时取外层期望并一路递推到 $t = 0$，立刻得到：

$$
\mathbb{E}[M_t] = \mathbb{E}\big[\mathbb{E}[M_t \mid \mathcal{F}_{t-1}]\big] = \mathbb{E}[M_{t-1}] = \dots = \mathbb{E}[M_0] \qquad (\text{上鞅时 } \mathbb{E}[M_t] \le \mathbb{E}[M_0]).
$$

### 鞅差序列（MDS）：失去独立性，却保住了方差可加性

把每一步的增量记为 $D_t = M_t - M_{t-1}$（$t \ge 1$），于是 $M_T - M_0 = \sum_{t=1}^T D_t$。那么 $(M_t)$ 是鞅，完全等价于 $(D_t)$ 是**鞅差序列（Martingale Difference Sequence, MDS）**：

$$
\mathbb{E}[D_t \mid \mathcal{F}_{t-1}] = 0, \qquad \forall\, t \ge 1.
$$

尽管 $D_1, D_2, \dots, D_T$ **彼此极度不独立**（比如第 $t$ 步的振幅或方差可以直接由 $D_{t-1}$ 决定），它们依然保持着一条极其硬核的性质——**两两不相关**。

**3 行证明：** 任取 $1 \le s < t$。因为 $D_s$ 已经是 $\mathcal{F}_{t-1}$-可测的已知量，可以自由提出条件期望之外：

$$
\mathbb{E}[D_s D_t]
= \mathbb{E}\Big[\mathbb{E}[D_s D_t \mid \mathcal{F}_{t-1}]\Big]
= \mathbb{E}\Big[D_s \,\underbrace{\mathbb{E}[D_t \mid \mathcal{F}_{t-1}]}_{=\,0}\Big]
= 0.
$$

于是所有交叉项 $\sum_{s \ne t} \mathbb{E}[D_s D_t]$ 全部灰飞烟灭！独立性丢了，但**方差可加性（勾股定理）居然原封不动地活了下来**：

$$
\boxed{
\mathrm{Var}(M_T - M_0) = \mathbb{E}\!\left[\left(\sum_{t=1}^T D_t\right)^2\right] = \sum_{t=1}^T \mathbb{E}[D_t^2].
}
$$

### 两个在 RL 与评测里天天见面的鞅构造

1. **Doob 鞅（信息逐步揭晓的期望轨迹）**：设 $Z$ 是任意绝对可积的最终指标（比如整条多轮对话跑完后的总得分），定义 $M_t = \mathbb{E}[Z \mid \mathcal{F}_t]$。由塔性质（因为 $\mathcal{F}_t \subseteq \mathcal{F}_{t+1}$）：
   $$
   \mathbb{E}[M_{t+1} \mid \mathcal{F}_t] = \mathbb{E}\big[\mathbb{E}[Z \mid \mathcal{F}_{t+1}] \mid \mathcal{F}_t\big] = \mathbb{E}[Z \mid \mathcal{F}_t] = M_t.
   $$
   直觉非常漂亮：$M_t$ 是站在第 $t$ 步时对最终答案的最佳预测，而增量 $D_t = M_t - M_{t-1}$ 就是第 $t$ 步新揭晓出来的“纯意外信息”。
2. **自适应评测与 RL 中的中心化误差**：
   - 在自适应评测或上下文老虎机里，第 $t$ 轮根据历史 $\mathcal{F}_{t-1}$ 选出策略 $\pi_t$（可预测），拿到随机回报 $R_t$，令它在当前历史下的条件真均值 $\mu_t = \mathbb{E}[R_t \mid \mathcal{F}_{t-1}]$。虽然每轮分布都在漂移，但差值 $D_t = R_t - \mu_t$ 天然构成鞅差序列：$\mathbb{E}[D_t \mid \mathcal{F}_{t-1}] = 0$。
   - 在折扣 MDP 中，令 $\mathcal{F}_t = \sigma(s_0, a_0, r_0, \dots, s_t)$ 记录**到进入状态 $s_t$ 为止（尚未选取动作 $a_t$）**的历史。只要动作按 $a_t \sim \pi(\cdot \mid s_t)$ 采样、转移按环境 $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ 演化，用真实价值函数 $V^\pi$ 算出的单步 TD 误差 $\delta_t = r(s_t, a_t) + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)$（它是 $\mathcal{F}_{t+1}$-可测的）满足 Bellman 期望方程的 2 行零均值验证：
     $$
     \begin{aligned}
     \mathbb{E}[\delta_t \mid \mathcal{F}_t]
     &= \mathbb{E}_{a_t \sim \pi(\cdot \mid s_t)}\Big[\mathbb{E}_{s_{t+1} \sim P(\cdot \mid s_t, a_t)}\big[r(s_t, a_t) + \gamma V^\pi(s_{t+1})\big]\Big] - V^\pi(s_t) \\
     &= \mathbb{E}_{a_t \sim \pi(\cdot \mid s_t)}\big[Q^\pi(s_t, a_t)\big] - V^\pi(s_t) = V^\pi(s_t) - V^\pi(s_t) = 0,
     \end{aligned}
     $$
     因此折扣累加 $\sum_{t=0}^{T-1} \gamma^t \delta_t$ 是一条如假包换的鞅。
     > **信息流陷阱（Filtration Trap）**：切忌把动作 $a_t$ 塞进条件信息流里！如果你误对 $\mathcal{G}_t = \sigma(s_0, a_0, r_0, \dots, s_t, a_t)$ 取条件期望，此时 $a_t$ 已经定死，剩下仅对环境转移 $s_{t+1}$ 求平均，结果变成
     > $$
     > \mathbb{E}[\delta_t \mid \mathcal{G}_t] = r(s_t, a_t) + \gamma \mathbb{E}_{s_{t+1} \sim P(\cdot \mid s_t, a_t)}[V^\pi(s_{t+1})] - V^\pi(s_t) = Q^\pi(s_t, a_t) - V^\pi(s_t) = A^\pi(s_t, a_t) \ne 0!
     > $$
     > 换言之，$\delta_t$ 仅关于“选动作之前”的信息流 $(\mathcal{F}_t)$ 构成鞅差序列；一旦已知 $a_t$，条件均值就不再是 $0$，而是第 02 章的优势函数 $A^\pi(s_t, a_t)$。

### 手算一个小例子：严重不独立，但方差照样精确相加

设计一个 2 步自适应下注过程，初值 $M_0 = 0$：
- 第 1 步抛公平硬币 $\xi_1 \in \{-1, +1\}$，下注 $H_1 = 1$，得 $D_1 = \xi_1$；
- 第 2 步**看第 1 步输赢调仓位**：如果第 1 步赢了（$D_1 = +1$），加码下注 $H_2 = 2$；如果第 1 步输了（$D_1 = -1$），缩手下注 $H_2 = 0.5$。再抛独立公平硬币 $\xi_2 \in \{-1, +1\}$，得 $D_2 = H_2 \xi_2$。

显然 $D_1$ 和 $D_2$ **强烈不独立**：$\mathbb{P}(|D_2| = 2 \mid D_1 = +1) = 1$，而 $\mathbb{P}(|D_2| = 2 \mid D_1 = -1) = 0$。但因为 $H_2$ 是 $\mathcal{F}_1$-可测的，所以 $\mathbb{E}[D_2 \mid \mathcal{F}_1] = H_2 \mathbb{E}[\xi_2] = 0$，它仍是鞅差序列。

直接把全部 $4$ 条等概率路径（每条概率 $1/4$）列出来硬算验证：
- $(D_1, D_2) \in \{(+1, +2),\; (+1, -2),\; (-1, +0.5),\; (-1, -0.5)\}$，对应的 $M_2 = D_1 + D_2$ 分别是 $3,\; -1,\; -0.5,\; -1.5$。
- 算协方差：$\mathbb{E}[D_1 D_2] = \frac{1}{4}\big(2 - 2 - 0.5 + 0.5\big) = \mathbf{0}$；
- 直接算 $M_2$ 方差（注意 $\mathbb{E}[M_2] = 0$）：
  $$\mathrm{Var}(M_2) = \frac{1}{4}\big(3^2 + (-1)^2 + (-0.5)^2 + (-1.5)^2\big) = \frac{9 + 1 + 0.25 + 2.25}{4} = \frac{12.5}{4} = \mathbf{3.125};$$
- 按各步二阶矩直接相加：
  $$\mathbb{E}[D_1^2] + \mathbb{E}[D_2^2] = 1 + \frac{1}{2}(2^2 + 0.5^2) = 1 + \frac{4.25}{2} = \mathbf{3.125}.$$

丝毫不差。即使第 2 步的波动幅度完全取决于第 1 步结果，只要条件均值为 $0$，交叉项照样清零。

---

## 2．停时与可选停时定理（OST）：为什么“赢了就跑”也有边界？

前面我们只是盯着固定时刻 $T$ 看。现在允许你**边跑边看、自己决定何时离场**——离场时刻变成了一个随机变量 $\tau \in \{0, 1, 2, \dots\} \cup \{\infty\}$。

并不是所有随机时刻都合法。如果规则允许你“事后翻日志挑历史最高点离场”，那不叫策略，叫穿越。为了禁止偷看未来，我们把合法的离场规则定义为**停时（Stopping Time）**：

$$
\boxed{
\forall\, t \ge 0, \qquad \{\tau \le t\} \in \mathcal{F}_t \qquad (\text{等价地 } \{\tau = t\} \in \mathcal{F}_t).
}
$$

人话翻译：**站在第 $t$ 轮收盘时，只翻截至 $t$ 时刻的日志，你必须能干脆地回答“我到现在为止停了没有”**，绝不能说“等我看看第 $t+1$ 轮再决定刚才算不算停”。
- **合法停时**：$\tau_1 = \inf\{t \ge 0 : M_t \ge 10\}$（首次冲到 10 就收手——截至 $t$ 时刻有没有摸过 10，翻日志一眼便知）。
- **非法非停时**：$\tau_{\max} = \arg\max_{0 \le t \le 100} M_t$（全场的最高点——在第 20 轮时你根本不知道后面 80 轮还会不会更高，所以 $\{\tau_{\max} = 20\} \notin \mathcal{F}_{20}$）。

### 被停过程仍是鞅，一步导出有界时间的可选停时定理（OST）

假设你按合法停时 $\tau$ 在公平赌局 $(M_t)$ 里见好就收，把离场之后余额冻结不变的轨迹记成**被停过程（Stopped Process）** $M_{t \wedge \tau}$，其中 $t \wedge \tau := \min(t, \tau)$。

先把 $M_{t \wedge \tau} - M_0$ 写成累加形式：

$$
M_{t \wedge \tau} - M_0 = \sum_{s=1}^t \mathbf{1}_{\{\tau \ge s\}}\, (M_s - M_{s-1}).
$$

盯紧那个指示函数 $H_s = \mathbf{1}_{\{\tau \ge s\}} = 1 - \mathbf{1}_{\{\tau \le s-1\}}$。因为 $\tau$ 是停时，事件 $\{\tau \le s-1\}$ 落在 $\mathcal{F}_{s-1}$ 里，所以 **$H_s$ 是 $\mathcal{F}_{s-1}$-可测（可预测）的**——第 $s$ 轮还没开奖前，你已经知道自己是不是还在牌桌上！

这就把证明变得只有两行：计算被停过程下一步的条件增量，把 $\mathcal{F}_t$-可测的 $\mathbf{1}_{\{\tau \ge t+1\}}$ 提出条件期望外：

$$
\mathbb{E}\big[M_{(t+1)\wedge\tau} - M_{t\wedge\tau} \;\big|\; \mathcal{F}_t\big]
= \mathbf{1}_{\{\tau \ge t+1\}}\,\underbrace{\mathbb{E}[M_{t+1} - M_t \mid \mathcal{F}_t]}_{=\,0\text{（上鞅时 }\le\,0\text{）}}
= 0 \quad (\text{上鞅时 } \le 0).
$$

因此 **$(M_{t \wedge \tau})_{t \ge 0}$ 依然是鞅（若原过程为上鞅，则依然是上鞅）**！由此，对任意固定上限 $N$ 立刻有 $\mathbb{E}[M_{N \wedge \tau}] = \mathbb{E}[M_0]$（上鞅为 $\le$）。

若停时 $\tau$ 被一个确定性时间上限 $N$ 封顶（即 $\tau \le N$ 几乎必然成立），那么 $M_{N \wedge \tau} = M_\tau$，直接得到**有界时间可选停时定理（Bounded Optional Stopping Theorem, OST）**：

$$
\boxed{
\text{若 } \tau \le N \text{ a.s.，则 } \quad \mathbb{E}[M_\tau] = \mathbb{E}[M_0] \qquad (\text{上鞅时 } \mathbb{E}[M_\tau] \le \mathbb{E}[M_0]).
}
$$

**顺手记一条下一节要用的免费推论（非负上鞅 + 无界停时）：** 如果 $M_t \ge 0$ 是**非负上鞅**，哪怕 $\tau$ 没有确定性上限 $N$，对任意落入事件 $\{\tau < \infty\}$ 的样本路径 $\omega$，只要 $t \ge \tau(\omega)$ 就有 $t \wedge \tau(\omega) = \tau(\omega)$，因此序列 $M_{t \wedge \tau(\omega)}(\omega)$ 从第 $\tau(\omega)$ 步起恒等于 $M_{\tau(\omega)}(\omega)$，从而逐点收敛 $M_{t \wedge \tau}\mathbf{1}_{\{\tau < \infty\}} \to M_\tau \mathbf{1}_{\{\tau < \infty\}}$（在 $\{\tau = \infty\}$ 上恒为 $0$）。由于 $M_{t \wedge \tau} \ge 0$，利用 $M_{t \wedge \tau}\mathbf{1}_{\{\tau < \infty\}} \le M_{t \wedge \tau}$ 并套用 Fatou 引理，立刻保证：

$$
\mathbb{E}\big[M_\tau \mathbf{1}_{\{\tau < \infty\}}\big]
= \mathbb{E}\!\left[\liminf_{t \to \infty} M_{t \wedge \tau}\mathbf{1}_{\{\tau < \infty\}}\right]
\le \liminf_{t \to \infty} \mathbb{E}\big[M_{t \wedge \tau}\mathbf{1}_{\{\tau < \infty\}}\big]
\le \liminf_{t \to \infty} \mathbb{E}[M_{t \wedge \tau}]
\le \mathbb{E}[M_0].
$$

**一般无界停时何时保住等式 $\mathbb{E}[M_\tau] = \mathbb{E}[M_0]$？（控制收敛定理零跳步证明）**
当 $(M_t)$ 是鞅且停时 $\tau$ 无确定性上限时，核心是要把极限 $\lim_{t \to \infty}$ 和期望 $\mathbb{E}[\cdot]$ 合法交换：
- **条件 A（单步增量有界 + 期望停时有限）**：若 $|M_s - M_{s-1}| \le c$ a.s. 且 $\mathbb{E}[\tau] < \infty$（自动蕴含 $\tau < \infty$ a.s.），则对一切 $t \ge 0$ 有统一可积包络：
  $$
  |M_{t \wedge \tau}| = \left|M_0 + \sum_{s=1}^{t \wedge \tau} (M_s - M_{s-1})\right| \le |M_0| + c\,(t \wedge \tau) \le |M_0| + c\tau.
  $$
  因为 $\mathbb{E}[|M_0| + c\tau] = \mathbb{E}[|M_0|] + c\,\mathbb{E}[\tau] < \infty$（即 $|M_0| + c\tau \in L^1$），又 $M_{t \wedge \tau} \to M_\tau$ a.s.，直接由 **Lebesgue 控制收敛定理（DCT）** 得到 $\mathbb{E}[M_\tau] = \lim_{t \to \infty} \mathbb{E}[M_{t \wedge \tau}] = \mathbb{E}[M_0]$。
- **条件 B（被停过程一致有界）**：若存在常数 $K$ 使 $|M_{t \wedge \tau}| \le K$ a.s. 且 $\tau < \infty$ a.s.，则常数 $K \in L^1$ 本身就是控制函数，由有界收敛定理同样得 $\mathbb{E}[M_\tau] = \mathbb{E}[M_0]$。

### 经典反例：倍投策略（Martingale Betting）怎么击穿无界停时的 OST？

如果不加“时间有界”或“本金有界”的条件，公平赌局真的能靠“赢了就跑”白嫖期望收益吗？看经典的**加倍下注（翻倍追损 / 圣彼得堡变体）**：

- 抛独立公平硬币 $\xi_t \in \{-1, +1\}$，初始资金 $M_0 = 0$。
- 第 1 轮押注 $1$ 元；只要输了，下一轮就把赌注翻倍（$H_t = 2^{t-1}$）；**只要赢满任意 1 轮就立刻收手**，即 $\tau = \inf\{t \ge 1 : \xi_t = +1\}$。

逐条核查：
1. **每一步都是货真价实的鞅**：第 $t$ 轮赌注 $H_t = 2^{t-1}\mathbf{1}_{\{\tau \ge t\}}$ 完全由前 $t-1$ 轮结果决定，故 $\mathbb{E}[M_t - M_{t-1} \mid \mathcal{F}_{t-1}] = H_t \mathbb{E}[\xi_t] = 0$。
2. **几乎必然有限时间内停下来，甚至期望停时只有 2 轮**：$\mathbb{P}(\tau = t) = 2^{-t}$，所以 $\mathbb{P}(\tau < \infty) = \sum_{t=1}^\infty 2^{-t} = 1$，且 $\mathbb{E}[\tau] = \sum_{t=1}^\infty t 2^{-t} = 2$。
3. **停下来的那刻必赢 $+1$ 元**：若在第 $t$ 轮首次赢，前 $t-1$ 轮累计输掉 $1 + 2 + \dots + 2^{t-2} = 2^{t-1} - 1$，第 $t$ 轮赢回 $+2^{t-1}$，净赚
   $$
   M_\tau = -(2^{t-1} - 1) + 2^{t-1} = \mathbf{+1}!
   $$

于是出现了震撼的悖论：$\mathbb{E}[M_\tau] = 1 \ne 0 = \mathbb{E}[M_0]$！

**破绽到底藏在哪里？手算一把 $N = 10$ 轮封顶的局就全明白了：**
假如你的钱包或赌场限红最多允许翻倍 $N = 10$ 轮（强行在 $\tau \wedge 10$ 停机）：
- 以概率 $1 - 2^{-10} = \frac{1023}{1024} \approx 99.90\%$，你在 10 轮内赢了一把，开心收走 $+1$ 元；
- 以概率 $2^{-10} = \frac{1}{1024} \approx 0.098\%$，你惨遭 10 连黑，累计输掉 $1 + 2 + \dots + 512 = 1023$ 元！
- 算一算截断后的精确期望：
  $$
  \mathbb{E}[M_{\tau \wedge 10}] = \frac{1023}{1024} \times (+1) + \frac{1}{1024} \times (-1023) = \mathbf{0}!
  $$

问题出在取极限 $N \to \infty$ 的那一瞬间：虽然暴雷事件的概率 $2^{-N} \to 0$，但暴雷金额 $-(2^N - 1)$ 按指数同步爆炸，乘积 $2^{-N}\cdot(-(2^N - 1)) \to -1$ **永远不会消失**。对照上面刚证的控制收敛条件，直接算一算倍投过程最大振幅的期望就能彻底死心：在事件 $\{\tau = k\}$（概率 $2^{-k}$）上，你在第 $k$ 轮赢回 $+1$ 之前曾连输 $k - 1$ 轮、账面一度跌到 $-(2^{k-1} - 1)$，因此整条被停轨迹的最大绝对值 $\sup_{t \ge 0} |M_{t \wedge \tau}| = \max(1,\; 2^{k-1} - 1)$，其期望发散到无穷大：

$$
\mathbb{E}\!\left[\sup_{t \ge 0} |M_{t \wedge \tau}|\right]
= \frac{1}{2}\cdot 1 + \frac{1}{4}\cdot 1 + \sum_{k=3}^{\infty} 2^{-k}(2^{k-1} - 1)
= \frac{3}{4} + \sum_{k=3}^{\infty}\left(\frac{1}{2} - 2^{-k}\right)
= +\infty.
$$

不存在任何 $L^1$ 可积包络去压住 $(M_{t \wedge \tau})$（同时也违反了单步增量有界与一致可积性），所以极限和期望不能交换。现实里任何有限资本 $B$ 都会把你强行拉回有界条件，OST 立刻锁死期望为 $0$。

### 直连 LLM / RL 评测的“偷看陷阱”（Peeking / $p$-hacking）

回到开篇的线上 A/B 评测，现在你就能一针见血地说清病根了：

- 固定样本量 $p$ 值保证的是：在**提前定死的时刻 $N$**，$\mathbb{P}_{H_0}(|S_N| / \sqrt{N} \ge 1.96) \le 0.05$；
- 你在看板前“边跑边看、显著就停”，实际使用的是停时 $\tau = \inf\{t \ge 1 : |S_t| / \sqrt{t} \ge 1.96\}$，考察的是整个历史上的**最大值事件** $\left\{\max_{1 \le t \le N} |S_t|/\sqrt{t} \ge 1.96\right\}$！
- 由重对数律（Law of the Iterated Logarithm），零假设下对称随机游走几乎必然满足 $\limsup_{t\to\infty} \frac{|S_t|}{\sqrt{2t\log\log t}} = 1$——这意味着如果你死活不肯在没显著时停机，只要有耐心跑下去，哪怕新模型纯属垃圾，你也有 **$100\%$ 的概率**终将等到一次 $p < 0.05$ 的假高光时刻！

要合法地“边跑边看、随时喊停”，固定时刻的尾巴界不够用，我们需要能**同时管住所有时刻 $t = 1, 2, \dots, \infty$** 的鞅不等式。

---

## 3．Azuma–Hoeffding、Freedman 与 Ville 随时有效不等式

这一节解决两件事：先用指数上鞅把 Hoeffding 和 Bernstein 推广到**非独立的鞅差序列**（Azuma–Hoeffding 与 Freedman），再祭出 **Ville 不等式**，把固定时刻的尾巴界一步升级成**全时间轴随时有效（Anytime-Valid）**的置信序列。

### 3.1 Azuma–Hoeffding：用指数上鞅接管非独立序列

设 $(M_t)_{t=0}^T$ 是关于 $(\mathcal{F}_t)$ 的鞅，增量 $D_t = M_t - M_{t-1}$ 满足有界条件 $|D_t| \le c_t$ a.s.（$c_t > 0$ 为常数）。我们要证明：对任意 $\varepsilon > 0$，

$$
\boxed{
\mathbb{P}(M_T - M_0 \ge \varepsilon) \le \exp\!\left(-\frac{\varepsilon^2}{2\sum_{t=1}^T c_t^2}\right),
\qquad
\mathbb{P}(|M_T - M_0| \ge \varepsilon) \le 2\exp\!\left(-\frac{\varepsilon^2}{2\sum_{t=1}^T c_t^2}\right).
}
$$

（更一般地，如果 $D_t$ 落在不对称区间 $[a_t, b_t]$ 内，宽度为 $b_t - a_t$，由一般 Hoeffding 引理可把上面的 $c_t^2$ 替换为更紧的 $\frac{(b_t - a_t)^2}{4}$，即指数分母为 $\frac{1}{2}\sum_{t=1}^T (b_t - a_t)^2$；当区间对称 $[-c_t, c_t]$ 时宽为 $2c_t$，二者完全一致。）

**三步零跳步推导：**

**第 1 步（条件 Hoeffding 引理）：** 对任意满足 $\mathbb{E}[D \mid \mathcal{F}_{t-1}] = 0$ 且 $D \in [-c, c]$ 的随机变量，以及任意 $\lambda \in \mathbb{R}$，利用指数函数 $x \mapsto e^{\lambda x}$ 在 $[-c, c]$ 上的凸性，把 $D$ 写成两个端点的凸组合 $D = \frac{c + D}{2c}(+c) + \frac{c - D}{2c}(-c)$：

$$
e^{\lambda D} \le \frac{c + D}{2c} e^{\lambda c} + \frac{c - D}{2c} e^{-\lambda c}.
$$

两边取条件期望 $\mathbb{E}[\cdot \mid \mathcal{F}_{t-1}]$，由于 $\mathbb{E}[D \mid \mathcal{F}_{t-1}] = 0$，一次项直接消掉，接着把 $\cosh(\lambda c)$ 按泰勒级数展开：

$$
\mathbb{E}\big[e^{\lambda D} \mid \mathcal{F}_{t-1}\big]
\le \frac{e^{\lambda c} + e^{-\lambda c}}{2}
= \sum_{k=0}^\infty \frac{(\lambda c)^{2k}}{(2k)!}
\le \sum_{k=0}^\infty \frac{(\lambda c)^{2k}}{2^k k!}
= \exp\!\left(\frac{\lambda^2 c^2}{2}\right),
$$

其中不等号 $(2k)! \ge 2^k k!$ 一眼就能看穿：把 $(2k)!$ 里的偶数因子单独拎出来就是 $2\cdot 4\cdots (2k) = 2^k k!$，剩下的奇数因子乘积 $1\cdot 3\cdots (2k-1) \ge 1$。

> **补齐不对称 Hoeffding 引理（供 §4.2 与 §4.3 直接调用）**：如果只知道 $\mathbb{E}[D \mid \mathcal{F}_{t-1}] = 0$ 且 $D \in [a, b]$ a.s.（区间不一定关于 $0$ 对称，例如后文的 $X_i = R(h) - \ell(h, z_i) \in [R(h)-1, R(h)]$），如何证明更紧的 $\mathbb{E}[e^{\lambda D} \mid \mathcal{F}_{t-1}] \le \exp\!\left(\frac{\lambda^2 (b - a)^2}{8}\right)$？
>
> 定义条件累量生成函数（CGF）$\psi(\lambda) := \log \mathbb{E}\big[e^{\lambda D} \mid \mathcal{F}_{t-1}\big]$。直接验证 $\psi(0) = 0$，且一阶导 $\psi'(\lambda) = \frac{\mathbb{E}[D e^{\lambda D} \mid \mathcal{F}_{t-1}]}{\mathbb{E}[e^{\lambda D} \mid \mathcal{F}_{t-1}]}$，故 $\psi'(0) = \mathbb{E}[D \mid \mathcal{F}_{t-1}] = 0$。对 $\psi'(\lambda)$ 再求一次导，恰好得到指数倾斜分布 $dQ_\lambda(x) := \frac{e^{\lambda x}}{\mathbb{E}[e^{\lambda D} \mid \mathcal{F}_{t-1}]}\, dP_{D \mid \mathcal{F}_{t-1}}(x)$ 下的方差：
> $$
> \psi''(\lambda)
> = \frac{\mathbb{E}[D^2 e^{\lambda D} \mid \mathcal{F}_{t-1}]}{\mathbb{E}[e^{\lambda D} \mid \mathcal{F}_{t-1}]}
> - \left(\frac{\mathbb{E}[D e^{\lambda D} \mid \mathcal{F}_{t-1}]}{\mathbb{E}[e^{\lambda D} \mid \mathcal{F}_{t-1}]}\right)^2
> = \mathrm{Var}_{Q_\lambda}(D).
> $$
> 因为 $Q_\lambda$ 仍支撑在 $[a, b]$ 上，取中点 $m = \frac{a + b}{2}$ 套用 **Popoviciu 方差上界**：
> $$
> \mathrm{Var}_{Q_\lambda}(D)
> = \mathbb{E}_{Q_\lambda}\big[(D - m)^2\big] - \big(\mathbb{E}_{Q_\lambda}[D] - m\big)^2
> \le \mathbb{E}_{Q_\lambda}\big[(D - m)^2\big]
> \le \left(\frac{b - a}{2}\right)^2
> = \frac{(b - a)^2}{4}.
> $$
> 由二阶带拉格朗日余项的泰勒展开，存在 $\xi$ 介于 $0$ 与 $\lambda$ 之间，使得 $\psi(\lambda) = \psi(0) + \psi'(0)\lambda + \frac{1}{2}\psi''(\xi)\lambda^2 \le \frac{\lambda^2 (b - a)^2}{8}$，两边取指数即证。当区间宽度 $b - a = 1$ 时即得 $\mathbb{E}[e^{\lambda D} \mid \mathcal{F}_{t-1}] \le e^{\lambda^2 / 8}$。

**第 2 步（构造指数上鞅，代替独立乘积）：** 定义

$$
E_t(\lambda) = \exp\!\left(\lambda (M_t - M_0) - \frac{\lambda^2}{2}\sum_{s=1}^t c_s^2\right), \qquad E_0(\lambda) = 1.
$$

检验它在 $\mathcal{F}_{t-1}$ 下的条件期望：把 $\mathcal{F}_{t-1}$-可测的 $E_{t-1}(\lambda)$ 提出来，只留第 $t$ 步的增量 $D_t$ 在条件期望里：

$$
\mathbb{E}\big[E_t(\lambda) \mid \mathcal{F}_{t-1}\big]
= E_{t-1}(\lambda)\,\exp\!\left(-\frac{\lambda^2 c_t^2}{2}\right)\underbrace{\mathbb{E}\big[e^{\lambda D_t} \mid \mathcal{F}_{t-1}\big]}_{\le\,\exp(\lambda^2 c_t^2 / 2)}
\le E_{t-1}(\lambda).
$$

**$(E_t(\lambda))_{t \ge 0}$ 是一个初值为 $1$ 的非负上鞅（对任意 $\lambda \in \mathbb{R}$ 均成立）！** 不用假设独立，靠塔性质一路剥洋葱即可得 $\mathbb{E}[E_T(\lambda)] \le E_0(\lambda) = 1$，也就是

$$
\mathbb{E}\big[e^{\lambda(M_T - M_0)}\big] \le \exp\!\left(\frac{\lambda^2}{2}\sum_{t=1}^T c_t^2\right).
$$

**第 3 步（Markov 不等式 + 配最紧的 $\lambda$）：** 对任意 $\lambda > 0$，

$$
\mathbb{P}(M_T - M_0 \ge \varepsilon)
= \mathbb{P}\big(e^{\lambda(M_T - M_0)} \ge e^{\lambda \varepsilon}\big)
\le \exp\!\left(-\lambda \varepsilon + \frac{\lambda^2}{2}\sum_{t=1}^T c_t^2\right).
$$

这是关于 $\lambda$ 的开口向上二次函数，求导令为 $0$ 得最优值 $\lambda^* = \frac{\varepsilon}{\sum_{t=1}^T c_t^2} > 0$，代回立得右尾界；把鞅换号为 $(-M_t)$ 得左尾界，联合界乘 $2$ 即得双边 Azuma–Hoeffding。$\square$

### 3.2 Freedman 不等式：方差远小于最坏振幅时的救星

Azuma–Hoeffding 有一个很痛的盲区：**它只看每步最坏振幅 $c_t$，完全不管真实方差有多小。** 在大模型安全评测里，假设某种高危幻觉或工具越权概率只有 $p = 0.01$。每条样本 $X_t \in \{0, 1\}$ 中心化后的 $D_t = X_t - 0.01$ 落在 $[-0.01, 0.99]$，宽度为 $1$——Azuma 会按最大可能方差 $1/4 = 0.25$ 去估它，而它的真实单步方差只有 $p(1-p) = 0.0099$，差了 25 倍！

把各步真实的条件方差累加起来，记为**可预测二次变差（Predictable Quadratic Variation）**：

$$
W_t = \sum_{s=1}^t \mathbb{E}[D_s^2 \mid \mathcal{F}_{s-1}].
$$

设鞅差序列 $(D_t)$ 仅满足单侧上界 $D_t \le b$ a.s.（不需要下界！），记 $\psi(\lambda) = \frac{e^{\lambda b} - 1 - \lambda b}{b^2}$（$\lambda > 0$）。我们来造一条**对真实方差敏感的指数上鞅**：

1. **核心不等式**：函数 $g(x) = \frac{e^x - 1 - x}{x^2}$（补充定义 $g(0) = \frac{1}{2}$）在整条实轴 $\mathbb{R}$ 上严格单调递增——求导得 $g'(x) = \frac{(x - 2)e^x + x + 2}{x^3}$。记分子 $h(x) = (x - 2)e^x + x + 2$，依次求导得 $h'(x) = (x - 1)e^x + 1$、$h''(x) = x e^x$，且 $h(0) = h'(0) = 0$。注意正负半轴上 $h'$ 的单调性刚好合围出同一符号：
   - 当 $x > 0$ 时，$h''(x) > 0$，故 $h'$ 在 $(0, +\infty)$ 上严格递增，从而 $h'(x) > h'(0) = 0$；
   - 当 $x < 0$ 时，$h''(x) < 0$，故 $h'$ 在 $(-\infty, 0)$ 上严格递减，从而同样有 $h'(x) > h'(0) = 0$！
   
   由此 $h'(x) > 0$ 对**所有** $x \ne 0$ 恒成立，说明 $h(x)$ 在整条实轴 $\mathbb{R}$ 上严格递增；结合 $h(0) = 0$，立刻得到 $x > 0$ 时 $h(x) > 0$、$x < 0$ 时 $h(x) < 0$。分子 $h(x)$ 与分母 $x^3$ 永远同号，因此 $g'(x) > 0$ 在 $\mathbb{R}\setminus\{0\}$ 上处处成立（且在原点由泰勒展开知 $g'(0) = \frac{1}{6} > 0$）！
   因为 $D_t \le b$ 且 $\lambda > 0$，有 $\lambda D_t \le \lambda b \implies g(\lambda D_t) \le g(\lambda b)$，当 $D_t \ne 0$ 时乘掉 $(\lambda D_t)^2$（$D_t = 0$ 时两边均为 $1$ 平凡成立）即得
   $$
   e^{\lambda D_t} \le 1 + \lambda D_t + \psi(\lambda) D_t^2.
   $$
2. **取条件期望并用 $1 + x \le e^x$**：利用 $\mathbb{E}[D_t \mid \mathcal{F}_{t-1}] = 0$，
   $$
   \mathbb{E}\big[e^{\lambda D_t} \mid \mathcal{F}_{t-1}\big]
   \le 1 + \psi(\lambda)\,\mathbb{E}[D_t^2 \mid \mathcal{F}_{t-1}]
   \le \exp\!\Big(\psi(\lambda)\,\mathbb{E}[D_t^2 \mid \mathcal{F}_{t-1}]\Big).
   $$
   这就证明了
   $$
   F_t(\lambda) = \exp\!\big(\lambda(M_t - M_0) - \psi(\lambda) W_t\big), \qquad F_0(\lambda) = 1
   $$
   同样是一个**初值为 $1$ 的非负上鞅**！
3. **化简 $\psi(\lambda)$ 并用联合停时升级为全过程上界**：对 $0 < \lambda < \frac{3}{b}$，先验证阶乘放缩 $\frac{2}{k!} \le \frac{1}{3^{k-2}}$（$k \ge 2$）：当 $k = 2$ 时左边 $\frac{2}{2!} = 1 = 3^0$；当 $k \ge 3$ 时，$k! = 2 \cdot 3 \cdot 4 \cdots k \ge 2 \cdot \underbrace{3 \cdot 3 \cdots 3}_{k-2\text{ 项}} = 2 \cdot 3^{k-2}$，故 $\frac{2}{k!} \le 3^{-(k-2)}$ 逐项成立。于是按几何级数求和：
   $$
   \psi(\lambda) = \frac{\lambda^2}{2}\sum_{k=2}^\infty \frac{2}{k!}(\lambda b)^{k-2}
   \le \frac{\lambda^2}{2}\sum_{k=2}^\infty \left(\frac{\lambda b}{3}\right)^{k-2}
   = \frac{\lambda^2}{2(1 - \lambda b / 3)}.
   $$
   接着定义**联合首次越线停时**
   $$
   \tau := \inf\big\{t \ge 1:\; M_t - M_0 \ge \varepsilon \;\text{ 且 }\; W_t \le \sigma^2\big\}.
   $$
   因为 $M_t$ 是 $\mathcal{F}_t$-可测的、$W_t$ 是 $\mathcal{F}_{t-1}$-可测的（自然也落在 $\mathcal{F}_t$ 中），故 $\{\tau \le t\} \in \mathcal{F}_t$，$\tau$ 是合法停时，且我们要估的事件恰好是 $\{\tau \le T\} = \{\exists\, t \le T:\; M_t - M_0 \ge \varepsilon \text{ 且 } W_t \le \sigma^2\}$。在事件 $\{\tau \le T\}$ 上，停机瞬间必然有 $F_\tau(\lambda) = \exp\!\big(\lambda(M_\tau - M_0) - \psi(\lambda)W_\tau\big) \ge \exp\!\big(\lambda\varepsilon - \psi(\lambda)\sigma^2\big)$。对非负上鞅 $F_t(\lambda)$ 和有界停时 $\tau \wedge T$ 套用第 2 节的有界 OST（等价于下一节 3.3 的 Ville 不等式）：
   $$
   1 = F_0(\lambda) \ge \mathbb{E}\big[F_{\tau \wedge T}(\lambda)\big] \ge \mathbb{E}\big[F_\tau(\lambda)\mathbf{1}_{\{\tau \le T\}}\big] \ge \exp\!\big(\lambda\varepsilon - \psi(\lambda)\sigma^2\big)\,\mathbb{P}(\tau \le T),
   $$
   移项即得 $\mathbb{P}(\tau \le T) \le \exp\!\big(-\lambda\varepsilon + \psi(\lambda)\sigma^2\big)$。最后代入 $\lambda = \frac{\varepsilon}{\sigma^2 + b\varepsilon/3} \in (0, 3/b)$，注意到 $1 - \frac{\lambda b}{3} = \frac{\sigma^2}{\sigma^2 + b\varepsilon/3}$，指数内 $\sigma^2$ 奇迹般整项相消：
   $$
   \lambda \varepsilon - \frac{\lambda^2 \sigma^2}{2(1 - \lambda b / 3)}
   = \lambda \varepsilon - \frac{1}{2}\lambda^2\!\left(\sigma^2 + \frac{b\varepsilon}{3}\right)
   = \frac{\varepsilon^2}{2\big(\sigma^2 + \frac{b\varepsilon}{3}\big)}.
   $$

这就零跳步证明了全过程最大化版本的 **Freedman 不等式**：

$$
\boxed{
\mathbb{P}\!\left(\exists\, t \le T:\; M_t - M_0 \ge \varepsilon \;\text{ 且 }\; W_t \le \sigma^2\right)
\le \exp\!\left(-\frac{\varepsilon^2}{2\big(\sigma^2 + \frac{b\varepsilon}{3}\big)}\right).
}
$$

**手算一组数字，看看方差敏感到底能省出几个数量级：**
评测 $T = 1000$ 条查询，真实安全违规率 $p = 0.01$（期望出 $10$ 次违规）。单步偏差 $D_t = X_t - 0.01$ 满足 $D_t \le b = 0.99$，区间宽 $1$，累计真实方差 $\sigma^2 = 1000 \times 0.01 \times 0.99 = 9.9$。现在问：纯靠运气观察到至少 $25$ 次违规（偏差 $\varepsilon = 15$）的概率上界是多少？
- **Azuma–Hoeffding（哪怕用更紧的宽度 $1$ 版本，即 $\frac{1}{2}\sum (b_t - a_t)^2 = 500$）**：
  $$\exp\!\left(-\frac{15^2}{500}\right) = e^{-0.45} \approx \mathbf{63.8\%}$$
  （几乎等于废话，完全拉响不了警报）；
- **Freedman 不等式**：$\sigma^2 = 9.9$，$\frac{b\varepsilon}{3} = \frac{0.99 \times 15}{3} = 4.95$，
  $$\exp\!\left(-\frac{225}{2(9.9 + 4.95)}\right) = \exp\!\left(-\frac{225}{29.7}\right) = e^{-7.576} \approx \mathbf{0.051\%}!$$
- **对照精确二项尾巴**：$\mathbb{P}(\mathrm{Bin}(1000, 0.01) \ge 25) \approx 0.0042\%$。

Azuma 算出来的上界比真值虚高了 **15,000 倍**，而 Freedman 直接精准锁进千分之一以下！下图把 $\varepsilon \in [0, 25]$ 整个偏差区间上的三条对数曲线摆在一起，方差敏感带来的数个数量级收紧一目了然：

![Azuma–Hoeffding、Freedman 与精确二项分布 Bin(1000, 0.01) 右尾概率的对数尺度对比](/notes-assets/6f325339c479b5ad6dbc994d.svg)

### 3.3 Ville 不等式与随时有效置信序列（e-process）

刚才造了两条初值为 $1$ 的非负上鞅 $E_t(\lambda)$ 和 $F_t(\lambda)$。如果只对固定时刻 $T$ 用 Markov 不等式，还是不能边跑边偷看。**Ville 不等式（1939）**只用 5 行，就把 Markov 不等式一举升级到**整条无穷时间轴**：

> **定理（Ville 不等式）**：设 $(E_t)_{t \ge 0}$ 是关于 $(\mathcal{F}_t)$ 的**非负上鞅**（$E_t \ge 0$ a.s.），且 $E_0 = 1$。则对任意显著性水平 $\alpha \in (0, 1)$，
> $$
> \boxed{
> \mathbb{P}\!\left(\exists\, t \ge 1:\; E_t \ge \frac{1}{\alpha}\right) \le \alpha.
> }
> $$

**5 行零跳步证明：**
1. 定义首次越线停时 $\tau = \inf\{t \ge 1 : E_t \ge 1/\alpha\}$（若永远没越线则 $\tau = \infty$）。注意对任意有限时刻 $T$，事件 $\{\tau \le T\}$ 就是 $\{\max_{1 \le t \le T} E_t \ge 1/\alpha\}$。
2. 截断停时 $\tau \wedge T \le T$ 有界，直接对上鞅 $(E_t)$ 套用第 2 节的**有界 OST**：
   $$\mathbb{E}[E_{\tau \wedge T}] \le \mathbb{E}[E_0] = 1.$$
3. 因为 $E_t$ **处处非负**，把期望拆成 $\{\tau \le T\}$ 和 $\{\tau > T\}$ 两块并扔掉非负的后一块；在 $\{\tau \le T\}$ 上 $E_{\tau \wedge T} = E_\tau \ge \frac{1}{\alpha}$：
   $$1 \ge \mathbb{E}[E_{\tau \wedge T}] \ge \mathbb{E}\big[E_\tau \mathbf{1}_{\{\tau \le T\}}\big] \ge \frac{1}{\alpha}\,\mathbb{P}(\tau \le T).$$
4. 于是对**每一个**有限 $T \ge 1$ 都有 $\mathbb{P}(\tau \le T) \le \alpha$。
5. 事件列 $A_T = \{\tau \le T\}$ 单调递增（$A_1 \subseteq A_2 \subseteq \dots$），并集正好是 $\{\tau < \infty\} = \{\exists\, t \ge 1 : E_t \ge 1/\alpha\}$。由概率的下连续性，令 $T \to \infty$ 即得：
   $$\mathbb{P}\!\left(\exists\, t \ge 1:\; E_t \ge \frac{1}{\alpha}\right) = \lim_{T \to \infty} \mathbb{P}(\tau \le T) \le \alpha. \qquad \square$$

先喘口气欣赏一下它的威力：
- 把 Ville 直接套在 3.2 节的非负上鞅 $F_t(\lambda)$ 上，立刻把 Freedman 不等式从“固定时刻 $T$”白嫖升级成了上面写出的“$\exists\, t \le T$”全过程版本！
- 在现代序贯统计里，任何零假设 $H_0$ 下初值为 $1$ 的非负上鞅 $(E_t)$ 都被称为**检验鞅（Test Martingale）**或 **e-process**，它在 $t$ 时刻的取值 $E_t$ 叫做 **e 值（e-value）**——直觉上就是“拿着 1 元本金在公平赌局里跟 $H_0$ 对赌到第 $t$ 轮的实时身家”。Ville 不等式说的是：**在公平赌局里，你从 1 元翻到 20 元（$\alpha = 0.05$）的历史概率——哪怕赌到世界末日——也绝不超过 $5\%$！**

**实战构造：一条随时可以偷看的置信序列（Robbins 高斯混合法）**

回到开篇的 $S_t = \sum_{s=1}^t D_s$（$|D_s| \le 1$，零假设下条件均值为 $0$）。对每个固定 $\lambda \in \mathbb{R}$，我们刚证过 $E_t(\lambda) = \exp\!\big(\lambda S_t - \frac{\lambda^2}{2} t\big)$ 是初值为 $1$ 的非负上鞅。但固定单一 $\lambda$ 只在某个特定样本量 $t$ 附近最紧。

巧妙的是：**任意多个初值为 $1$ 的非负上鞅按固定概率分布 $\nu(d\lambda)$ 做加权平均（混合），结果依然是初值为 $1$ 的非负上鞅！** 因为被积函数 $E_t(\lambda) > 0$ 处处严格非负，由 **Fubini–Tonelli 定理**可以直接交换条件期望与先验积分顺序：$\mathbb{E}\!\left[\int E_t(\lambda)\,\nu(d\lambda) \;\big|\; \mathcal{F}_{t-1}\right] = \int \mathbb{E}[E_t(\lambda) \mid \mathcal{F}_{t-1}]\,\nu(d\lambda) \le \int E_{t-1}(\lambda)\,\nu(d\lambda)$。

我们给 $\lambda$ 挑一个高斯先验 $\lambda \sim \mathcal{N}(0, \rho^{-1})$（超参 $\rho > 0$ 控制重点关注的样本量尺度）。先在指数上对 $\lambda$ 做一步零跳步的**二次配方**：

$$
\lambda S_t - \frac{t + \rho}{2}\lambda^2
= -\frac{t + \rho}{2}\!\left(\lambda^2 - \frac{2S_t}{t + \rho}\lambda + \frac{S_t^2}{(t + \rho)^2}\right) + \frac{S_t^2}{2(t + \rho)}
= -\frac{t + \rho}{2}\!\left(\lambda - \frac{S_t}{t + \rho}\right)^2 + \frac{S_t^2}{2(t + \rho)}.
$$

代回积分并利用标准高斯归一化积分 $\int_{-\infty}^{\infty} \exp\!\left(-\frac{t+\rho}{2}(\lambda - \mu)^2\right) d\lambda = \sqrt{\frac{2\pi}{t + \rho}}$，系数 $\sqrt{2\pi}$ 干净消掉，得到闭式混合上鞅：

$$
\begin{aligned}
M_t^{\text{mix}}
&= \int_{-\infty}^{\infty} \exp\!\left(\lambda S_t - \frac{\lambda^2}{2} t\right) \sqrt{\frac{\rho}{2\pi}}\, e^{-\frac{\rho \lambda^2}{2}}\, d\lambda \\
&= \sqrt{\frac{\rho}{2\pi}}\,\exp\!\left(\frac{S_t^2}{2(t+\rho)}\right) \int_{-\infty}^{\infty} \exp\!\left(-\frac{t+\rho}{2}\left(\lambda - \frac{S_t}{t+\rho}\right)^2\right) d\lambda \\
&= \sqrt{\frac{\rho}{t + \rho}}\,\exp\!\left(\frac{S_t^2}{2(t + \rho)}\right).
\end{aligned}
$$

套用 Ville 不等式 $\mathbb{P}(\exists\, t \ge 1 : M_t^{\text{mix}} \ge 1/\alpha) \le \alpha$，两边取对数把 $|S_t / t|$ 反解出来，立即拿到一条**从 $t = 1$ 到 $t = \infty$ 全程同时成立的随时有效置信序列（Anytime-Valid Confidence Sequence）**：

$$
\boxed{
\mathbb{P}\!\left(\forall\, t \ge 1:\; \left|\frac{S_t}{t}\right| < \frac{1}{t}\sqrt{(t+\rho)\left(2\log\frac{1}{\alpha} + \log\frac{t+\rho}{\rho}\right)}\right) \ge 1 - \alpha.
}
$$

**用数字检验“合法随时偷看”到底贵了多少（取 $\alpha = 0.05,\; \rho = 10$）：**
- 固定样本量双边 Hoeffding（完全不许偷看）：$t = 100$ 时半径是 $\sqrt{\frac{2\log 40}{100}} \approx \mathbf{0.272}$；$t = 1000$ 时是 $\mathbf{0.086}$。
- 上面的 Ville 混合置信序列（**每跑 1 题都可以看盘、随时可以喊停**）：$t = 100$ 时半径是 $\mathbf{0.304}$（只宽了 $11.8\%$）；$t = 1000$ 时是 $\mathbf{0.104}$（只宽了 $20.5\%$）。
- 而把它放回开篇的公平硬币实验里每步偷看直到 $T = 1000$，动态规划算出的真实累计误报率从 $52.4\%$ 暴降回 **$3.20\% \le 5\%$**！多花不到两成的区间宽度，彻底根治线上评测的 $p$-hacking。

![零假设下随机游走均值轨迹、固定样本 z 检验边界与 Robbins 随时有效置信序列，以及精确 DP 累计误报率对比](/notes-assets/0df77681f528691db7fe19a1.svg)

### 3.4 完整实战：LLM 线上 A/B 随时有效监控 Trace 与可运行 Python 实现

除了 Robbins 高斯混合上鞅 $M_t^{\text{mix}}$，工程里还常用另一类更直接的 **赌注型检验鞅（Betting e-process）**：每轮只根据过去历史 $\mathcal{F}_{t-1}$ 押一个截断后的可预测仓位 $\lambda_s \in [-0.5, 0.5]$（例如平滑后的经验均值 $\lambda_s = \operatorname{clip}\!\big(\frac{S_{s-1}}{s - 1 + \rho},\, -0.5,\, 0.5\big)$），令

$$
E_t^{\text{bet}} = \prod_{s=1}^t (1 + \lambda_s X_s), \qquad E_0^{\text{bet}} = 1.
$$

由于 $|X_s| \le 1$ 且 $|\lambda_s| \le 0.5$，每步因子 $1 + \lambda_s X_s \ge 0.5 > 0$ 严格为正；在零假设 $\mathbb{E}[X_s \mid \mathcal{F}_{s-1}] = 0$ 下，$\mathbb{E}[E_t^{\text{bet}} \mid \mathcal{F}_{t-1}] = E_{t-1}^{\text{bet}}(1 + \lambda_t \cdot 0) = E_{t-1}^{\text{bet}}$，因此 $E_t^{\text{bet}}$ 同样是初值为 $1$ 的非负检验鞅，直接受 Ville 不等式保护（停机阈值 $1/\alpha = 20$）。

**工作 Trace（可复现 LLM A/B 评测流）**：设新策略真实胜率 $p = 0.68$（真实均值 $\mu = 2p - 1 = +0.36$），固定随机种子 `seed=4`，显性设定 $\alpha = 0.05,\; \rho = 10$（门槛 $1/\alpha = 20$）。逐轮记录 $S_t$、朴素双边 $z$ 检验 $p$ 值、Robbins $M_t^{\text{mix}}$、赌注 $E_t^{\text{bet}}$ 与 Robbins 随时有效 $95\%$ 置信区间（截断到 $[-1, 1]$）：

| 轮次 $t$ | 累计胜负差 $S_t$ | 样本均值 $\hat{\mu}_t$ | 朴素 $z_t$（双边 $p$ 值） | Robbins $M_t^{\text{mix}}$ | 赌注 $E_t^{\text{bet}}$ | Robbins 随时有效 $95\%$ CI | 决策状态 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| $4$ | $+4$ | $+1.000$ | $+2.00$ ($0.0455$) | $1.50$ | $1.57$ | $[-1.000, +1.000]$ | 朴素 $z$ 仅看 4 题就喊停！e-process 纹丝不动 |
| $10$ | $+4$ | $+0.400$ | $+1.26$ ($0.2059$) | $1.05$ | $1.07$ | $[-0.756, +1.000]$ | 证据尚弱，继续采样 |
| $25$ | $+5$ | $+0.200$ | $+1.00$ ($0.3173$) | $0.76$ | $0.76$ | $[-0.437, +0.837]$ | 均值回落，区间仍含 $0$ |
| $50$ | $+18$ | $+0.360$ | $+2.55$ ($0.0109$) | $6.07$ | $6.51$ | $[-0.072, +0.792]$ | 朴素 $p \approx 0.01$，但随时有效界仍未排除 $0$ |
| **$57$ ($\tau$)** | **$+23$** | **$+0.404$** | **$+3.05$ ($0.0023$)** | **$20.02 \ge 20$** | **$22.65 \ge 20$** | **$[+0.000, +0.807]$** | **到达合法停时 $\tau = 57$，双 e-process 同步越线拒 $H_0$！** |
| $100$ | $+38$ | $+0.380$ | $+3.80$ ($0.0001$) | $213.72$ | $255.49$ | $[+0.076, +0.684]$ | 证据飙升至 $>200$，随时有效下界稳稳大于 $0$ |

下面的纯 Python 3 代码（零第三方依赖）一次性打包了**开篇 5 行精确 DP 校验**、**`AnytimeEvalMonitor`** 与 **`FreedmanSafetyMonitor`**，直接运行即可逐位复现上面的全部数字：

```python
from typing import Optional
import math
import random


def exact_peeking_fpr_dp(T_max: int, boundary_fn) -> list[float]:
    """精确动态规划：计算对称随机游走在 t=1..T_max 内至少越界一次的累计概率。"""
    probs, crossed, curve = {0: 1.0}, 0.0, []
    for t in range(1, T_max + 1):
        b, nxt = boundary_fn(t), {}
        for s, p in probs.items():
            for step in (-1, 1):
                ns = s + step
                if abs(ns) >= b - 1e-12:
                    crossed += 0.5 * p
                else:
                    nxt[ns] = nxt.get(ns, 0.0) + 0.5 * p
        probs = nxt
        curve.append(crossed)
    return curve


class AnytimeEvalMonitor:
    """LLM 线上 A/B 随时有效监控器：同时维护 Robbins 混合上鞅与可预测赌注 e-process。"""
    def __init__(self, alpha: float = 0.05, rho: float = 10.0, bet_cap: float = 0.5):
        self.alpha, self.rho, self.bet_cap = alpha, rho, bet_cap
        self.t, self.S, self.E_bet = 0, 0.0, 1.0

    def update(self, x: float) -> dict:
        # 严格可预测的下注仓位 lambda_t（只依赖 F_{t-1}，截断保证 1 + lam * x > 0）
        lam = 0.0 if self.t == 0 else max(-self.bet_cap, min(self.bet_cap, self.S / (self.t + self.rho)))
        self.E_bet *= (1.0 + lam * x)
        self.t += 1
        self.S += x

        z = self.S / math.sqrt(self.t)
        p_naive = math.erfc(abs(z) / math.sqrt(2.0))
        M_mix = math.sqrt(self.rho / (self.t + self.rho)) * math.exp(self.S ** 2 / (2.0 * (self.t + self.rho)))
        rad = math.sqrt((self.t + self.rho) * (2.0 * math.log(1.0 / self.alpha) + math.log((self.t + self.rho) / self.rho))) / self.t
        mean_hat = self.S / self.t
        return {
            "t": self.t, "S": int(self.S), "mean": mean_hat,
            "z": z, "p_naive": p_naive, "M_mix": M_mix, "E_bet": self.E_bet,
            "ci": (max(-1.0, mean_hat - rad), min(1.0, mean_hat + rad)),
            "stop_mix": M_mix >= 1.0 / self.alpha, "stop_bet": self.E_bet >= 1.0 / self.alpha,
        }


class FreedmanSafetyMonitor:
    """低概率安全违规监控器：对比方差敏感的 Freedman 上界与最坏振幅 Azuma 上界。"""
    def __init__(self, p0: float = 0.01):
        self.p0, self.b = p0, 1.0 - p0
        self.t, self.violations, self.W = 0, 0, 0.0

    def update(self, violation: int, cond_p: Optional[float] = None) -> dict:
        p_t = self.p0 if cond_p is None else cond_p
        self.W += p_t * (1.0 - p_t)          # 累加可预测条件方差 W_t
        self.t += 1
        self.violations += violation
        eps = self.violations - self.t * self.p0
        if eps <= 0:
            return {"t": self.t, "eps": eps, "azuma": 1.0, "freedman": 1.0}
        azuma = math.exp(-2.0 * eps ** 2 / self.t)
        freedman = math.exp(-(eps ** 2) / (2.0 * (self.W + self.b * eps / 3.0)))
        return {"t": self.t, "eps": eps, "W": self.W, "azuma": azuma, "freedman": freedman}


if __name__ == "__main__":
    # 1) 精确 DP 核验：固定 z 检验偷看误报率（36.38% -> 52.41%）vs Robbins（3.20% <= 5%）
    z_fpr = exact_peeking_fpr_dp(1000, lambda t: 1.96 * math.sqrt(t))
    rob_fpr = exact_peeking_fpr_dp(
        1000, lambda t: math.sqrt((t + 10.0) * (2.0 * math.log(20.0) + math.log((t + 10.0) / 10.0)))
    )
    print(f"Peeking z FPR: T=100 -> {z_fpr[99]:.2%}, T=1000 -> {z_fpr[999]:.2%}")
    print(f"Robbins FPR:   T=100 -> {rob_fpr[99]:.2%}, T=1000 -> {rob_fpr[999]:.2%}")

    # 2) 复现上表 LLM A/B 流（真实胜率 0.68，seed=4）
    rng, mon = random.Random(4), AnytimeEvalMonitor(alpha=0.05, rho=10.0)
    for _ in range(100):
        st = mon.update(1.0 if rng.random() < 0.68 else -1.0)
        if st["t"] in (4, 10, 25, 50, 57, 100):
            print(f"t={st['t']:3d} S={st['S']:+3d} p={st['p_naive']:.4f} M_mix={st['M_mix']:6.2f} E_bet={st['E_bet']:6.2f}")

    # 3) 核验安全监控 Freedman vs Azuma（T=1000, p0=0.01, 观测 25 次违规）
    smon = FreedmanSafetyMonitor(p0=0.01)
    for i in range(1000):
        out = smon.update(1 if i < 25 else 0)
    print(f"Safety (k=25/1000): Azuma={out['azuma']:.2%}, Freedman={out['freedman']:.4%}")
```

---

## 4．PAC-Bayes 与持续泛化界：从第 01 章的 KL 变分直通在线学习

前面一直在检验**单个**固定或预先挑好的假设。但在机器学习、大模型微调与持续 RL 里，我们是**看了训练数据 $S$ 之后**，从庞大的假设空间 $\mathcal{H}$ 里挑出一个数据依赖的后验分布 $Q$（例如微调后的策略权重 $\pi_\theta$ 或选中的最优 Prompt 组合）。

如果只靠简单的并集界（Union Bound），连续参数空间里假设有无穷多个，直接失效。**PAC-Bayes 理论**的精妙之处在于：不再数假设的“个数”，而是用**后验 $Q$ 相对先验 $P$ 的 KL 散度 $D_{\mathrm{KL}}(Q \| P)$** 来量你从数据里“偷看了多少比特的信息”！

### 4.1 Donsker–Varadhan 变分公式：和第 01 章 KL 正则闭式解是同一枚硬币

先立一块最关键的基石。设 $P$ 是假设空间 $\mathcal{H}$ 上的任意先验概率分布，$f : \mathcal{H} \to \mathbb{R}$ 是任意满足 $\mathbb{E}_{h \sim P}[e^{f(h)}] < \infty$ 的可测函数。则对**一切**后验分布 $Q$（$Q \ll P$）：

$$
\boxed{
\mathbb{E}_{h \sim Q}[f(h)] - D_{\mathrm{KL}}(Q \| P) \le \log \mathbb{E}_{h \sim P}\big[e^{f(h)}\big],
}
$$

当且仅当 $Q$ 取成 Gibbs 分布 $dQ^*(h) = \frac{e^{f(h)}}{\mathbb{E}_P[e^{f(h)}]}\, dP(h)$ 时取等号。

**3 行零跳步证明（跟 [优化与强化学习 01](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/) 第 3 节的配方路线完全同源）：**

记 $Z = \mathbb{E}_{h \sim P}[e^{f(h)}]$，按定义把 $dQ^*(h) = \frac{1}{Z} e^{f(h)} dP(h)$ 取对数反解出 $f(h) = \log\frac{dQ^*}{dP}(h) + \log Z$，直接代回左边：

$$
\begin{aligned}
\mathbb{E}_{h \sim Q}[f(h)] - D_{\mathrm{KL}}(Q \| P)
&= \mathbb{E}_{h \sim Q}\!\left[\log\frac{dQ^*}{dP}(h) + \log Z - \log\frac{dQ}{dP}(h)\right] \\
&= -\mathbb{E}_{h \sim Q}\!\left[\log\frac{dQ}{dQ^*}(h)\right] + \log Z \\
&= -D_{\mathrm{KL}}(Q \| Q^*) + \log\mathbb{E}_{h \sim P}\big[e^{f(h)}\big]
\le \log\mathbb{E}_{h \sim P}\big[e^{f(h)}\big]. \qquad \square
\end{aligned}
$$

回头对照第 01 章的 KL 正则策略优化 $\max_\pi \mathbb{E}_\pi[r] - \beta D_{\mathrm{KL}}(\pi \| \pi_{\text{ref}})$：令 $f = r / \beta,\; P = \pi_{\text{ref}},\; Q = \pi$，乘上 $\beta$ 就是同一个恒等式！**在策略优化里它给出最优 Gibbs 策略，在泛化理论里它把“依赖数据的后验 $Q$”一键换测度（Change of Measure）成了“不依赖数据的先验 $P$”！**

### 4.2 经典 PAC-Bayes 泛化界（McAllester 形式的零跳步证明）

设损失函数有界 $\ell(h, z) \in [0, 1]$，拿到 $n \ge 2$ 条 i.i.d. 样本 $S = (z_1, \dots, z_n) \sim \mathcal{D}^n$。记真实风险 $R(h) = \mathbb{E}_{z \sim \mathcal{D}}[\ell(h, z)]$，经验风险 $\hat{R}_n(h) = \frac{1}{n}\sum_{i=1}^n \ell(h, z_i)$，差值 $\Delta_n(h) = R(h) - \hat{R}_n(h)$。

**硬性规矩只有一条**：先验分布 $P$ 必须在**看数据 $S$ 之前**定好；后验分布 $Q$ 可以看完整份数据 $S$ 后任意折腾。

**5 步零跳步推完 McAllester 平方根泛化界（连常数都不跳步）：**

1. **单假设的次高斯指数矩**：固定单个假设 $h$，每条样本的中心化误差 $X_i = R(h) - \ell(h, z_i)$ 零均值且落在长度为 $1$ 的区间 $[R(h)-1, R(h)]$ 内。由 Hoeffding 引理，$\mathbb{E}[e^{t X_i}] \le e^{t^2 / 8}$。记 $Z = \sqrt{n}\,\Delta_n(h) = \frac{1}{\sqrt{n}}\sum_{i=1}^n X_i$，由独立性对任意 $s \in \mathbb{R}$ 有
   $$
   \mathbb{E}_S\big[e^{s Z}\big] = \prod_{i=1}^n \mathbb{E}\big[e^{(s/\sqrt{n}) X_i}\big] \le e^{s^2 / 8}.
   $$
2. **用标准正态的矩母函数算出 $\mathbb{E}_S[e^{\eta Z^2}]$**：对任意实数 $z$ 和 $\eta > 0$，标准正态 $g \sim \mathcal{N}(0, 1)$ 满足 $\mathbb{E}_g[e^{\sqrt{2\eta}\, g z}] = e^{\eta z^2}$。因为被积函数严格为正，用 Tonelli 定理交换 $\mathbb{E}_S$ 和 $\mathbb{E}_g$，再对 $g$ 算一步带换元的高斯积分（要求指数系数 $1 - \eta/2 > 0$，即 $\eta < 2$ 才能收敛）：
   $$
   \begin{aligned}
   \mathbb{E}_S\big[e^{\eta Z^2}\big]
   &= \mathbb{E}_g\Big[\mathbb{E}_S\big[e^{\sqrt{2\eta}\, g Z}\big]\Big]
   \le \mathbb{E}_g\big[e^{(\sqrt{2\eta}\, g)^2 / 8}\big]
   = \mathbb{E}_g\big[e^{\frac{\eta}{4} g^2}\big] \\
   &= \frac{1}{\sqrt{2\pi}}\int_{-\infty}^{\infty} \exp\!\left(-\frac{1 - \eta/2}{2}\, x^2\right) dx
   \xlongequal{u = \sqrt{1 - \eta/2}\, x} \frac{1}{\sqrt{1 - \eta/2}}\cdot\frac{1}{\sqrt{2\pi}}\int_{-\infty}^{\infty} e^{-u^2/2}\, du
   = \frac{1}{\sqrt{1 - \eta / 2}} \qquad (\forall\, 0 < \eta < 2).
   \end{aligned}
   $$
   取 $\eta = 2\left(1 - \frac{1}{n}\right) \in (0, 2)$，则 $\eta Z^2 = 2(n-1)\Delta_n(h)^2$，而 $\frac{1}{\sqrt{1 - \eta/2}} = \sqrt{n}$！
3. **利用 $P$ 不依赖数据，交换 $\mathbb{E}_S$ 与 $\mathbb{E}_{h \sim P}$**：令 $f(h) = 2(n-1)\Delta_n(h)^2$，则
   $$
   \mathbb{E}_S\Big[\mathbb{E}_{h \sim P}\big[e^{f(h)}\big]\Big]
   = \mathbb{E}_{h \sim P}\Big[\mathbb{E}_S\big[e^{2(n-1)\Delta_n(h)^2}\big]\Big]
   \le \sqrt{n}.
   $$
4. **Markov 不等式控住先验平均**：以至少 $1 - \delta$ 的概率（关于样本 $S$），
   $$
   \mathbb{E}_{h \sim P}\big[e^{f(h)}\big] \le \frac{\sqrt{n}}{\delta}
   \implies
   \log\mathbb{E}_{h \sim P}\big[e^{f(h)}\big] \le \log\frac{\sqrt{n}}{\delta}.
   $$
5. **Jensen + Donsker–Varadhan 一步到位**：在上述至少 $1-\delta$ 概率的好事件上，对**所有**（哪怕任意依赖数据 $S$ 的）后验 $Q$ 同时成立：
   $$
   2(n-1)\Big(\mathbb{E}_{h\sim Q}[R(h)] - \mathbb{E}_{h\sim Q}[\hat{R}_n(h)]\Big)^2
   \le \mathbb{E}_{h\sim Q}\big[2(n-1)\Delta_n(h)^2\big]
   \le D_{\mathrm{KL}}(Q \| P) + \log\frac{\sqrt{n}}{\delta}.
   $$

两边开方，立刻得到经典 **PAC-Bayes 泛化界**：

$$
\boxed{
\mathbb{P}_S\!\left(\forall\, Q:\; \Big|\mathbb{E}_{h\sim Q}[R(h)] - \mathbb{E}_{h\sim Q}[\hat{R}_n(h)]\Big| \le \sqrt{\frac{D_{\mathrm{KL}}(Q \| P) + \log(\sqrt{n}/\delta)}{2(n-1)}}\right) \ge 1 - \delta.
}
$$

（注：如果把上面的平方偏差 $2\Delta_n^2$ 换成二元相对熵 $\mathrm{kl}(\hat{R}_n(h) \| R(h))$，就能得到更紧的 **Seeger PAC-Bayes 界**——当经验风险接近 $0$ 时泛化误差从 $O(1/\sqrt{n})$ 加速到 $O(1/n)$，背后的机理跟 Freedman 比 Azuma 更紧如出一辙。）

**手算一个小例子：** 从 $K = 100$ 个候选 Prompt 里挑策略，先验 $P$ 均匀分配（每个 $1/100$），在 $n = 200$ 道独立考题上做评测，取置信度 $95\%$（$\delta = 0.05$），此时 $\log(\sqrt{200}/0.05) \approx 5.645$：
- 如果看完成绩把权重全押在得分最高的单个 Prompt $h^*$ 上：$D_{\mathrm{KL}}(Q \| P) = \log 100 \approx 4.605$，泛化间隙上界为 $\sqrt{\frac{4.605 + 5.645}{398}} \approx \mathbf{0.160}$；
- 如果克制一点，在表现最好的 10 个 Prompt 上做均匀集成：$D_{\mathrm{KL}}(Q \| P) = \log 10 \approx 2.303$，上界收紧到 $\sqrt{\frac{2.303 + 5.645}{398}} \approx \mathbf{0.141}$；
- 如果压根不改策略直接沿用先验 $P$：$D_{\mathrm{KL}}(P \| P) = 0$，上界降到 $\mathbf{0.119}$。

### 4.3 持续 / 序贯 PAC-Bayes 泛化界：把 Donsker–Varadhan 焊进 Ville 不等式

真实的大模型后训练和持续 RL 从来不是“一次性拿 200 条 i.i.d. 数据训练完收工”，而是：
1. 数据按轮次 $s = 1, 2, \dots, t, \dots$ 陆续到来，第 $s$ 轮的交互分布依赖于前 $s-1$ 轮的历史 $\mathcal{F}_{s-1}$（**非 i.i.d.**）；
2. 每跑完一轮你都会更新后验策略 $Q_t$，并且可能在任意数据依赖的停时 $\tau$ 叫停发版（**随时偷看**）。

把第 3 节的**指数上鞅 + Ville 不等式**跟 4.1 节的 **Donsker–Varadhan** 焊在一起，只需 4 步就能造出**持续 / 随时有效 PAC-Bayes 界（Anytime-Valid Sequential PAC-Bayes）**：

1. **逐假设的指数上鞅**：固定开局前选好的先验 $P$。对每个假设 $h$ 和轮次 $s \ge 1$，记观测损失 $\ell_s(h) \in [0, 1]$，条件真风险 $R_s(h) = \mathbb{E}[\ell_s(h) \mid \mathcal{F}_{s-1}]$，鞅差 $D_s(h) = R_s(h) - \ell_s(h)$（零条件均值、区间宽 $1$）。选定任意可预测正步长序列 $(\lambda_s)_{s \ge 1}$（$\lambda_s$ 为 $\mathcal{F}_{s-1}$-可测），定义
   $$
   M_t(h) = \exp\!\left(\sum_{s=1}^t \lambda_s D_s(h) - \frac{1}{8}\sum_{s=1}^t \lambda_s^2\right), \qquad M_0(h) = 1.
   $$
   由条件 Hoeffding 引理，$\mathbb{E}[e^{\lambda_s D_s(h)} \mid \mathcal{F}_{s-1}] \le e^{\lambda_s^2 / 8}$，所以对每个固定 $h$，$(M_t(h))_{t \ge 0}$ 都是初值为 $1$ 的非负上鞅。
2. **用先验 $P$ 做混合，保留上鞅性**：令 $\bar{M}_t = \mathbb{E}_{h \sim P}[M_t(h)]$，有 $\bar{M}_0 = 1$。因为 $P$ 在 $t = 0$ 就定死了（不依赖任何后续信息），直接把条件期望搬进先验积分里：
   $$
   \mathbb{E}[\bar{M}_t \mid \mathcal{F}_{t-1}]
   = \mathbb{E}_{h \sim P}\Big[\mathbb{E}[M_t(h) \mid \mathcal{F}_{t-1}]\Big]
   \le \mathbb{E}_{h \sim P}[M_{t-1}(h)]
   = \bar{M}_{t-1}.
   $$
   所以 $(\bar{M}_t)_{t \ge 0}$ 是一条**初值为 $1$ 的非负上鞅**！
3. **套用 Ville 不等式**：对所有轮次 $t = 1, 2, \dots, \infty$ 同时成立：
   $$
   \mathbb{P}\!\left(\exists\, t \ge 1:\; \log \bar{M}_t \ge \log\frac{1}{\delta}\right)
   = \mathbb{P}\!\left(\exists\, t \ge 1:\; \bar{M}_t \ge \frac{1}{\delta}\right)
   \le \delta.
   $$
4. **在每一轮 $t$ 套用 Donsker–Varadhan**：对 $f_t(h) = \sum_{s=1}^t \lambda_s D_s(h) - \frac{1}{8}\sum_{s=1}^t \lambda_s^2$，在至少 $1 - \delta$ 概率的好事件上，对**所有轮次 $t \ge 1$ 和所有自适应后验 $Q_t$ 同时成立**：

$$
\boxed{
\frac{\sum_{s=1}^t \lambda_s \mathbb{E}_{h\sim Q_t}[R_s(h)]}{\sum_{s=1}^t \lambda_s}
\le
\frac{\sum_{s=1}^t \lambda_s \mathbb{E}_{h\sim Q_t}[\ell_s(h)]}{\sum_{s=1}^t \lambda_s}
+ \frac{D_{\mathrm{KL}}(Q_t \| P) + \log(1/\delta) + \frac{1}{8}\sum_{s=1}^t \lambda_s^2}{\sum_{s=1}^t \lambda_s}.
}
$$

选一个完全不用预知总轮数 $T$ 的经典步长 $\lambda_s = \sqrt{\frac{8}{s}}$：利用 $x \mapsto 1/x$ 严格递减的积分夹逼与最小项放缩，两行立得上下界：

$$
\frac{1}{8}\sum_{s=1}^t \lambda_s^2 = \sum_{s=1}^t \frac{1}{s} \le 1 + \int_1^t \frac{1}{x}\, dx = 1 + \log t,
\qquad
\sum_{s=1}^t \lambda_s = \sqrt{8}\sum_{s=1}^t \frac{1}{\sqrt{s}} \ge \sqrt{8}\sum_{s=1}^t \frac{1}{\sqrt{t}} = \sqrt{8t}.
$$

（若对 $\sum_{s=1}^t s^{-1/2}$ 改用积分下界 $\int_1^{t+1} x^{-1/2}\,dx = 2(\sqrt{t+1}-1)$，常数还能再紧约 $2$ 倍。）由此，整个泛化间隙以 $O\!\left(\frac{D_{\mathrm{KL}}(Q_t \| P) + \log(1/\delta) + \log t}{\sqrt{t}}\right)$ 的速度在**任意停时 $\tau$** 稳步收敛！（若想把左边变成等权时间平均，也可以固定常数 $\lambda$ 或按 3.3 节对多个 $\lambda$ 取先验混合。）

**直连大模型后训练与持续学习的两条硬核启发：**
1. **KL 正则就是泛化保险丝**：回头看分子里的 $D_{\mathrm{KL}}(Q_t \| P)$。在线 RLHF / GRPO 边采边训时，如果你把 KL 惩罚 $\beta$ 关掉，策略 $Q_t$ 迅速漂离参考模型 $P = \pi_{\text{ref}}$，$D_{\mathrm{KL}}(Q_t \| P)$ 暴涨，哪怕训练集奖励飙升，上面那条随时有效泛化界也会瞬间炸开——这正是 Reward Hacking 的统计本质。
2. **链式先验（Chained Prior）支撑持续进化**：在多阶段持续学习里，如果第 1 阶段学出的后验 $Q_1$ 固定下来，在**全新的**第 2 阶段数据到来前把它冻结成新先验 $P_2 = Q_1$，那么新阶段的复杂度惩罚只按**本轮增量漂移 $D_{\mathrm{KL}}(Q_2 \| Q_1)$** 记账，而不必每轮都从最初的底座 $P_0$ 重新付全额 KL 账单。

**两阶段链式先验数值对比（$\delta = 0.05$，第 2 阶段全新数据 $t_2 = 1000$ 条）：**
假设第 1 阶段把策略从底座 $P_0$ 微调到 $Q_1$（$D_{\mathrm{KL}}(Q_1 \| P_0) = 40$），第 2 阶段在**全新采集**的 $t_2 = 1000$ 条交互数据上继续微调到 $Q_2$，总漂移 $D_{\mathrm{KL}}(Q_2 \| P_0) = 45$，但相对 $Q_1$ 的本轮增量漂移仅有 $D_{\mathrm{KL}}(Q_2 \| Q_1) = 5$。直接代入第 4.2 节 McAllester 界、第 4.3 节随时有效序贯界（$\lambda_s = \sqrt{8/s}$，其中 $\sum_{s=1}^{1000}\lambda_s \approx 174.80,\; \sum_{s=1}^{1000} s^{-1} \approx 7.485,\; \log(1/\delta) \approx 2.996$）及最优固定步长 $\lambda^* = \sqrt{8(D_{\mathrm{KL}} + \log(1/\delta))/t_2}$ 的等权序贯界：

| 方案（在全新 $t_2 = 1000$ 条数据上评估） | 复杂度项 $D_{\mathrm{KL}}$ | McAllester 有限样本界 | 序贯随时有效界（$\lambda_s = \sqrt{8/s}$） | 序贯定步长界（最优 $\lambda^*$） |
| :--- | :---: | :---: | :---: | :---: |
| **固定初始先验 $P_0$** | $45$ | $0.1605$ | $0.3174$ | $0.1549$ |
| **链式先验 $P_2 = Q_1$** | **$5$** | **$0.0757$（收紧 $2.12\times$）** | **$0.0886$（收紧 $3.58\times$）** | **$0.0632$（收紧 $2.45\times$）** |

> **致命红线：严禁复用第 1 阶段数据！** 链式先验 $P_2 = Q_1$ 之所以合法，**唯一前提是 $P_2$ 在观测第 2 阶段数据之前就已彻底冻结**（即 $P_2$ 是 $\mathcal{F}_{t_1}$-可测的，且第 2 阶段只在新样本 $s > t_1$ 上构造鞅与评估经验风险）。如果你偷懒把训练过 $Q_1$ 的旧数据 $S_1$ 混回第 2 阶段一起算经验风险，那么 $P_2$ 已经“见过”评测样本，第 4.3 节第 2 步里的条件期望与先验积分交换 $\mathbb{E}[\bar{M}_t \mid \mathcal{F}_{t-1}] = \mathbb{E}_{h \sim P_2}[\mathbb{E}[M_t(h) \mid \mathcal{F}_{t-1}]]$ 当场失效——极端情况下你只需令 $Q_2 = P_2$ 就能在背熟的旧数据上伪造出 $D_{\mathrm{KL}} = 0$ 与接近 $0$ 的经验误差，整条泛化界彻底作废。

---

## 5．次模函数与贪心探索的 $(1 - 1/e)$ 近似保证

前面四节解决了“自适应收集数据时怎么不自欺欺人地评估和泛化”。现在把镜头转到硬币的另一面：**主动探索与数据/工具选择**。

假设你手头有 10,000 条候选 RL 轨迹、或 500 个可选工具、或 2,000 道评测用例（记作全集 $V$），但算力或上下文窗口只够挑一个规模不超过 $k$ 的子集 $S \subseteq V$（$|S| \le k$），目标是最大化某种覆盖度或信息增益函数 $f(S)$。暴力穷举全部 $\binom{|V|}{k}$ 种组合是 NP-hard 的；可我们又希望最朴素的**贪心算法**（每次挑一个让当前分数涨得最多的元素）不会选出一堆垃圾。

什么时候贪心算法有铁打的数学底线？答案是：**当 $f$ 满足边际收益递减——也就是次模性（Submodularity）的时候。**

### 5.1 边际增益、单调性与次模性

对任意子集 $S \subseteq V$ 与元素 $e \in V$，定义加入 $e$ 带来的**边际增益（Marginal Gain）**：

$$
\Delta(e \mid S) := f(S \cup \{e\}) - f(S).
$$

我们考虑满足以下三条性质的集合函数 $f : 2^V \to \mathbb{R}$：
1. **归一化与非负**：$f(\emptyset) = 0$；
2. **单调性（Monotonicity）**：$S \subseteq T \implies f(S) \le f(T)$（即 $\Delta(e \mid S) \ge 0$，多加样本/工具不会倒扣分）；
3. **次模性（Submodularity，边际收益递减）**：

$$
\boxed{
\forall\, S \subseteq T \subseteq V,\; \forall\, e \in V \setminus T: \qquad
f(S \cup \{e\}) - f(S) \ge f(T \cup \{e\}) - f(T).
}
$$

大白话就是：**手里东西越少，新塞进来一个元素的边际价值越大；等手里已经塞了一大堆（$T \supseteq S$）时，再加同一个元素 $e$，它能补充的新信息就缩水了。**

**等价刻画证明（并交形式 $\iff$ 边际递减形式）：** 次模性完全等价于对任意 $A, B \subseteq V$ 成立 $f(A) + f(B) \ge f(A \cup B) + f(A \cap B)$。
- **并交 $\Rightarrow$ 边际递减**：任取 $S \subseteq T$ 与 $e \in V \setminus T$，令 $A = S \cup \{e\},\; B = T$，立刻有 $A \cup B = T \cup \{e\}$ 且 $A \cap B = S$，代入并交不等式并移项即得 $f(S \cup \{e\}) - f(S) \ge f(T \cup \{e\}) - f(T)$。
- **边际递减 $\Rightarrow$ 并交**：记 $A \setminus B = \{e_1, \dots, e_m\}$，把两侧差值同时做伸缩求和：
  $$
  f(A) - f(A \cap B) = \sum_{j=1}^m \Delta\big(e_j \mid (A \cap B) \cup \{e_1, \dots, e_{j-1}\}\big)
  \ge \sum_{j=1}^m \Delta\big(e_j \mid B \cup \{e_1, \dots, e_{j-1}\}\big)
  = f(A \cup B) - f(B),
  $$
  其中每项不等号都因为 $(A \cap B) \cup \{e_1, \dots, e_{j-1}\} \subseteq B \cup \{e_1, \dots, e_{j-1}\}$ 且 $e_j$ 落在较大集合之外，直接套用边际递减即证。

AI 与 Agent 工程里最常用的三类探索目标全都是单调次模函数，我们把后两类的严格证明一并补齐：
1. **技能 / 失效模式覆盖（Weighted Set Cover）**：每个候选 $e$ 覆盖一批技能点 $U_e$，$f(S) = \sum_{u \in \bigcup_{e \in S} U_e} w_u$（$w_u \ge 0$）。其边际增益 $\Delta(e \mid S) = \sum_{u \in U_e \setminus \bigcup_{v \in S} U_v} w_u \ge 0$；当 $S \subseteq T$ 时未覆盖集合变小，增益显然单调递减。
2. **设施选址（Facility Location，代表性 SFT / RL 数据筛选）**：给定非负相似度 $s(x, u) \ge 0$，定义 $f(S) = \sum_{x \in \mathcal{D}} m_S(x)$，其中 $m_S(x) := \max_{u \in S} s(x, u)$（约定 $m_\emptyset(x) = 0$）。
   - **单调次模 2 行证明**：加入新候选 $v \notin S$ 时，每个样本 $x$ 的最高代表相似度从 $m_S(x)$ 变为 $\max(m_S(x), s(x, v))$，故边际增益有精确闭式
     $$
     \Delta(v \mid S) = \sum_{x \in \mathcal{D}} \max\!\big(0,\; s(x, v) - m_S(x)\big) \ge 0 \qquad (\text{单调性}).
     $$
     若 $S \subseteq T$，则对每个 $x$ 都有 $m_S(x) \le m_T(x)$，于是 $s(x, v) - m_S(x) \ge s(x, v) - m_T(x)$；两边取非负部 $\max(0, \cdot)$ 再对 $x \in \mathcal{D}$ 求和，立得 $\Delta(v \mid S) \ge \Delta(v \mid T)$（**次模性**）。
3. **信息增益 / 行列式多样性（Log-Det）**：给定半正定核矩阵 $K \succeq 0$ 与噪声精度 $\alpha > 0$，定义 $f(S) = \log\det(I_{|S|} + \alpha K_S)$（$f(\emptyset) = 0$），用于高斯过程主动学习与轨迹嵌入去重探索。
   - **Schur 补 + 条件方差缩减严格证明**：记 $A_S = I_{|S|} + \alpha K_S \succ 0$。加入 $e \notin S$ 后，分块矩阵
     $$
     A_{S \cup \{e\}} = \begin{pmatrix} A_S & \alpha k_{S,e} \\ \alpha k_{S,e}^\top & 1 + \alpha K_{ee} \end{pmatrix}
     $$
     的行列式由 **Schur 补恒等式** $\det\!\begin{pmatrix}A & b\\ b^\top & c\end{pmatrix} = \det(A)\cdot(c - b^\top A^{-1}b)$ 拆出，取对数立刻得到边际增益：
     $$
     \Delta(e \mid S) = \log\det(A_{S \cup \{e\}}) - \log\det(A_S) = \log\!\Big(1 + \alpha K_{ee} - \alpha^2 k_{S,e}^\top (I_{|S|} + \alpha K_S)^{-1} k_{S,e}\Big).
     $$
     构造中心化高斯向量 $X \sim \mathcal{N}(0, K)$ 与独立噪声观测 $Y_i = X_i + \varepsilon_i$（$\varepsilon_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \alpha^{-1})$）。由多元高斯条件方差公式，给定已选观测 $Y_S$ 时 $X_e$ 的后验条件方差恰好为
     $$
     \mathrm{Var}(X_e \mid Y_S) = K_{ee} - k_{S,e}^\top (K_S + \alpha^{-1} I_{|S|})^{-1} k_{S,e} = K_{ee} - \alpha k_{S,e}^\top (I_{|S|} + \alpha K_S)^{-1} k_{S,e},
     $$
     从而 $\Delta(e \mid S) = \log\!\big(1 + \alpha\,\mathrm{Var}(X_e \mid Y_S)\big)$！
     - 因为方差非负，$\mathrm{Var}(X_e \mid Y_S) \ge 0 \implies \Delta(e \mid S) \ge 0$（**单调性**）；
     - 当 $S \subseteq T$ 时，观测集合扩大导致线性预测子空间扩张 $\mathcal{L}(Y_S) \subseteq \mathcal{L}(Y_T)$，最小均方预测误差（条件方差）只减不增：
       $$
       \mathrm{Var}(X_e \mid Y_T) = \min_{g \in \mathcal{L}(Y_T)} \mathbb{E}\big[(X_e - g)^2\big] \le \min_{g \in \mathcal{L}(Y_S)} \mathbb{E}\big[(X_e - g)^2\big] = \mathrm{Var}(X_e \mid Y_S).
       $$
       由 $u \mapsto \log(1 + \alpha u)$ 在 $[0, \infty)$ 上严格递增，即得 $\Delta(e \mid T) \le \Delta(e \mid S)$（**次模性**）！

### 5.2 零跳步证明 Nemhauser–Wolsey–Fisher 定理（$(1 - 1/e)$ 近似比）

**贪心算法**：从 $S_0 = \emptyset$ 出发；第 $i = 1, \dots, k$ 步挑出当前边际增益最大的元素

$$
e_i \in \arg\max_{e \in V} \Delta(e \mid S_{i-1}), \qquad S_i = S_{i-1} \cup \{e_i\}.
$$

记全局最优解为 $S^* \in \arg\max_{|S| \le k} f(S)$。由单调性不妨设 $|S^*| = k$，把里面的元素任意排成一列 $S^* = \{e_1^*, e_2^*, \dots, e_k^*\}$。

> **定理（Nemhauser–Wolsey–Fisher, 1978）**：若 $f$ 归一化（$f(\emptyset) = 0$）、单调且次模，则贪心算法输出 $S_k$ 满足
> $$
> \boxed{
> f(S_k) \ge \left[1 - \left(1 - \frac{1}{k}\right)^k\right] f(S^*) \ge \left(1 - \frac{1}{e}\right) f(S^*) \approx 0.632\, f(S^*).
> }
> $$

**4 步零跳步证明：**

**第 1 步（单步吃掉至少 $1/k$ 的剩余差距）：** 任取一步 $i \in \{1, \dots, k\}$，把全局最优 $S^*$ 和当前贪心集合 $S_{i-1}$ 并起来，再把 $e_1^*, \dots, e_k^*$ 一个个加进去做伸缩求和：

$$
\begin{aligned}
f(S^*)
&\le f(S^* \cup S_{i-1}) && \text{（单调性：} S^* \subseteq S^* \cup S_{i-1}\text{）} \\
&= f(S_{i-1}) + \sum_{j=1}^k \Delta\big(e_j^* \;\big|\; S_{i-1} \cup \{e_1^*, \dots, e_{j-1}^*\}\big) && \text{（伸缩求和）} \\
&\le f(S_{i-1}) + \sum_{j=1}^k \Delta(e_j^* \mid S_{i-1}) && \text{（次模性：} S_{i-1} \subseteq S_{i-1} \cup \{e_1^*, \dots, e_{j-1}^*\}\text{）} \\
&\le f(S_{i-1}) + \sum_{j=1}^k \Delta(e_i \mid S_{i-1}) && \text{（贪心规则：} e_i \text{ 使 } \Delta(\cdot \mid S_{i-1}) \text{ 最大）} \\
&= f(S_{i-1}) + k\,\big(f(S_i) - f(S_{i-1})\big).
\end{aligned}
$$

（细扣一个小边界：第 3 行里万一某个 $e_j^*$ 早就躺在 $S_{i-1}$ 里了呢？那两边增量都是 $0$，$0 \le 0$ 照样严丝合缝成立！）

**第 2 步（写成剩余差距的等比收缩）：** 记第 $i$ 步之后的差距为 $\delta_i = f(S^*) - f(S_i)$。把第 1 步移项得

$$
f(S_i) - f(S_{i-1}) \ge \frac{1}{k}\big(f(S^*) - f(S_{i-1})\big) = \frac{1}{k}\,\delta_{i-1}.
$$

注意到 $f(S_i) - f(S_{i-1}) = \delta_{i-1} - \delta_i$，整理立刻得到：

$$
\delta_i \le \left(1 - \frac{1}{k}\right)\delta_{i-1}.
$$

直觉极度清爽：**贪心每迈出一步，至少把离全局最优还差的那截距离啃掉 $\frac{1}{k}$！**

**第 3 步（从 $k$ 一路展开到 $0$）：** 由于 $f(S_0) = f(\emptyset) = 0$，初始差距 $\delta_0 = f(S^*)$。连乘 $k$ 步：

$$
f(S^*) - f(S_k) = \delta_k \le \left(1 - \frac{1}{k}\right)^k \delta_0 = \left(1 - \frac{1}{k}\right)^k f(S^*).
$$

**第 4 步（套用 $1 - x \le e^{-x}$）：** 令 $x = 1/k$，有 $\left(1 - \frac{1}{k}\right)^k \le (e^{-1/k})^k = e^{-1}$，移项即证毕：

$$
f(S_k) \ge \left[1 - \left(1 - \frac{1}{k}\right)^k\right] f(S^*) \ge \left(1 - \frac{1}{e}\right) f(S^*). \qquad \square
$$

### 5.3 手算一个覆盖选择例子：贪心不完美，但死守底线

假设你要给 Agent 挑 $k = 2$ 道诊断测试题，覆盖 4 种失效模式 $\{u_1, u_2, u_3, u_4\}$，其严重度权重分别为 $w = (10, 10, 9, 9)$。现有 3 个候选测试集：
- $A$ 覆盖 $\{u_1, u_2\}$（价值 $10 + 10 = 20$）；
- $B$ 覆盖 $\{u_1, u_3\}$（价值 $10 + 9 = 19$）；
- $C$ 覆盖 $\{u_2, u_4\}$（价值 $10 + 9 = 19$）。

来走一遍：
- **全局最优解**：一眼看出选 $S^* = \{B, C\}$，把 4 种模式全包圆，$f(S^*) = 10 + 10 + 9 + 9 = \mathbf{38}$。
- **贪心算法**：
  - 第 1 步：$A$ 独领风骚（$20 > 19$），于是贪心毫不犹豫选了 $e_1 = A$，$S_1 = \{A\}$；
  - 第 2 步：$u_1, u_2$ 已经被 $A$ 覆盖掉了，再加 $B$ 只能补上 $u_3$（边际增益 $+9$），加 $C$ 只能补上 $u_4$（边际增益 $+9$）。任选其一得 $S_2 = \{A, B\}$，总分 $f(S_2) = 20 + 9 = \mathbf{29}$。
- **核对近似比**：$\frac{f(S_2)}{f(S^*)} = \frac{29}{38} \approx \mathbf{0.763}$，稳稳压在 $k = 2$ 的理论底线 $1 - (1 - 1/2)^2 = \mathbf{0.750}$（以及通用底线 $1 - 1/e \approx 0.632$）之上！

（再把 $w$ 改成 $(100, 100, 99, 99)$，贪心比值会无限贴近 $3/4 = 0.75$——这说明定理里的系数紧到了极限，一点水分都没有。）

### 5.4 反例：没有次模性（出现互补协同）时，贪心可以错到 $0\%$

如果把边际收益递减拿掉，贪心下界会崩得有多彻底？看一个 Agent 工具编排里的真实场景：预算 $k = 2$，有 3 个工具可选：
- **工具 $A$（独立规则脚本）**：单干就能拿小分，$f(\{A\}) = 1$；
- **工具 $B$（SQL 生成器）** 与 **工具 $C$（数据库执行器）**：单拿任何一个完全跑不通，得分为 $0$（$f(\{B\}) = f(\{C\}) = 0$），跟 $A$ 拼在一起也没加成（$f(\{A, B\}) = f(\{A, C\}) = 1$）；
- **但 $\{B, C\}$ 联手打通完整链路**：$f(\{B, C\}) = \mathbf{100}$！

检验次模性：在空集上加 $C$ 的边际增益是 $\Delta(C \mid \emptyset) = 0$，而在已有 $B$ 的集合上加 $C$ 的边际增益反而暴涨到 $\Delta(C \mid \{B\}) = 100 > 0$——这是**超模（Supermodular / 强互补协同）**，正面违背了次模性。

贪心会怎么死？第 1 步因为 $1 > 0$ 挑走 $A$，第 2 步无论补 $B$ 还是 $C$ 增益都是 $0$，最终得分只有 **$1$**，而全局最优是 **$100$**——近似比跌到 $1\%$（把 100 换成 $M$ 就能让贪心任意接近 $0\%$）。

这条边界非常实用：**做多样性采样、轨迹去重、评估集覆盖、检索片段去冗余时，目标天然次模，放心大胆上贪心（加懒惰贪心加速）；但碰到强互补的“工具链 / 多步协同组件”组合搜索时，贪心天生瞎眼，必须换成规划、树搜索或组合优化。**

![次模贪心差距等比收缩阶梯与次模覆盖对比超模工具链协同失效示意图](/notes-assets/177310bc73c698215c26d47a.svg)

### 5.5 懒惰贪心（Lazy Greedy / CELF）：零误差加速证明、优先队列 Trace 与 Python 实现

朴素贪心每选一个元素都要把剩余全部候选的边际增益重算一遍，总共需要 $O(k|V|)$ 次目标函数调用（Oracle Calls）——在 10,000 条轨迹上跑 Log-Det 或全库 Facility Location 会慢到无法接受。**懒惰贪心（Lazy Greedy / CELF，Minoux 1978）**利用次模性本身，在**不损失一丝精度**的前提下把大量冗余计算直接剪掉：

**2 行零误差精确性证明：**
维护一个大根堆（优先队列），每个节点存三元组 `(upper_bound, item, valid_iter)`，记录元素 $v$ 在过去某一步 $r_v \le i - 1$ 算出的旧边际增益 $u(v) = \Delta(v \mid S_{r_v})$。因为已选集合不断变大（$S_{r_v} \subseteq S_{i-1}$），由**次模性**，堆里**每一个**元素的真实当前增益都不会超过它的陈旧上界：$\Delta(v \mid S_{i-1}) \le u(v)$。在第 $i$ 步弹出堆顶元素 $v^*$ 并只重算它的最新增益 $g^* = \Delta(v^* \mid S_{i-1})$：
- 一旦 $g^*$ 仍然不小于堆里**新堆顶** $w_{\text{top}}$ 的上界 $u(w_{\text{top}})$，那么对堆中所有剩余候选 $w$ 必有
  $$
  \Delta(v^* \mid S_{i-1}) = g^* \ge u(w_{\text{top}}) = \max_{w \ne v^*} u(w) \ge \max_{w \ne v^*} \Delta(w \mid S_{i-1}),
  $$
  于是 $v^*$ **数学上必然就是精确贪心最优解**，其余元素的边际增益压根不用重算！
- 若 $g^* < u(w_{\text{top}})$，则把更新后的 $(g^*, v^*, i)$ 重新压回堆里，继续弹出下一个堆顶即可。

**工作优先队列 Trace（6 候选轨迹 × 6 题型簇 Facility Location，$k = 3$）：**
设 6 条候选轨迹 $v_0, \dots, v_5$ 分属 3 个正交能力簇（$v_1$ 是 $v_0$ 的近重复、$v_3$ 是 $v_2$ 的近重复、$v_5$ 是 $v_4$ 的弱重复），相似度矩阵 $s(x_r, v_c)$ 如下（行对应数据池 6 个题型簇 $x_0 \dots x_5$，列对应 $v_0 \dots v_5$）：

$$
S_{\text{sim}} = \begin{pmatrix}
0.95 & 0.90 & 0.05 & 0.05 & 0.00 & 0.00 \\
0.90 & 0.85 & 0.05 & 0.05 & 0.00 & 0.00 \\
0.05 & 0.05 & 0.92 & 0.80 & 0.05 & 0.00 \\
0.05 & 0.05 & 0.88 & 0.78 & 0.05 & 0.00 \\
0.05 & 0.05 & 0.05 & 0.02 & 0.80 & 0.65 \\
0.05 & 0.05 & 0.05 & 0.02 & 0.75 & 0.60
\end{pmatrix}.
$$

逐步追踪大根堆 `(upper_bound, item, valid_iter)` 与 Oracle 调用次数（朴素贪心需 $6 + 5 + 4 = 15$ 次）：

| 阶段 | 动作与重算结果 | 调用编号 | 操作后的大根堆状态（按 `upper_bound` 降序） |
| :--- | :--- | :---: | :--- |
| **Init** | 对空集算全部 6 个初值（标记 `iter=1`） | #1–#6 | `(2.05,v0,1), (2.00,v2,1), (1.95,v1,1), (1.72,v3,1), (1.65,v4,1), (1.25,v5,1)` |
| **Step 1** | 堆顶 `(2.05,v0,1)` 已是 `iter=1`，**直接选中 $v_0$**（$f=2.05$） | 0 新增 | `(2.00,v2,1), (1.95,v1,1), (1.72,v3,1), (1.65,v4,1), (1.25,v5,1)` |
| **Step 2a** | 弹 `(2.00,v2,1)` $\to$ 重算 $\Delta(v_2 \mid \{v_0\}) = 1.70 < 1.95$，压回 | #7 | `(1.95,v1,1), (1.72,v3,1), (1.70,v2,2), (1.65,v4,1), (1.25,v5,1)` |
| **Step 2b** | 弹 `(1.95,v1,1)`（$v_0$ 重复项）$\to$ 增益骤降至 $0.00$，沉底！ | #8 | `(1.72,v3,1), (1.70,v2,2), (1.65,v4,1), (1.25,v5,1), (0.00,v1,2)` |
| **Step 2c** | 弹 `(1.72,v3,1)` $\to$ 重算得 $1.48 < 1.70$，压回 | #9 | `(1.70,v2,2), (1.65,v4,1), (1.48,v3,2), (1.25,v5,1), (0.00,v1,2)` |
| **Step 2d** | 堆顶 `(1.70,v2,2)` 已是 `iter=2`，**跳过 `v4, v5` 直接选中 $v_2$**（$f=3.75$） | 0 新增 | `(1.65,v4,1), (1.48,v3,2), (1.25,v5,1), (0.00,v1,2)` |
| **Step 3a** | 弹 `(1.65,v4,1)` $\to$ 重算 $\Delta(v_4 \mid \{v_0,v_2\}) = 1.45 < 1.48$，压回 | #10 | `(1.48,v3,2), (1.45,v4,3), (1.25,v5,1), (0.00,v1,2)` |
| **Step 3b** | 弹 `(1.48,v3,2)`（$v_2$ 重复项）$\to$ 增益骤降至 $0.00$，沉底！ | #11 | `(1.45,v4,3), (1.25,v5,1), (0.00,v1,2), (0.00,v3,3)` |
| **Step 3c** | 堆顶 `(1.45,v4,3)` 已是 `iter=3`，**跳过 `v5, v1, v3` 选中 $v_4$**（$f=5.20$） | 0 新增 | `(1.25,v5,1), (0.00,v1,2), (0.00,v3,3)` |

结果与朴素贪心完全一致：$S_3 = \{v_0, v_2, v_4\},\; f(S_3) = 5.20$，但 Oracle 调用从 **15 次降到 11 次**（`v5` 从初始化后一次也没被重算过！在数千条候选的真实 RL 数据池里，CELF 通常能把计算量压缩 $10\times\text{–}100\times$）。

**可运行纯 Python 3 实现（同时覆盖 Facility Location 与 Log-Det 轨迹筛选）：**

```python
import heapq
import math


def lazy_greedy_celf(n_items: int, k: int, eval_fn) -> tuple[list[int], float, int]:
    """通用懒惰贪心（CELF）：对任意单调次模目标返回与朴素贪心完全一致的解。"""
    selected: list[int] = []
    cur_val, oracle_calls = 0.0, 0
    heap: list[tuple[float, int, int]] = []  # (-upper_bound, item_id, valid_iter)

    for v in range(n_items):
        g = eval_fn([v])
        oracle_calls += 1
        heapq.heappush(heap, (-g, v, 1))

    for step in range(1, k + 1):
        while True:
            neg_ub, v, valid_it = heapq.heappop(heap)
            if valid_it == step:
                selected.append(v)
                cur_val += -neg_ub
                break
            fresh_gain = eval_fn(selected + [v]) - cur_val
            oracle_calls += 1
            if not heap or fresh_gain >= -heap[0][0] - 1e-12:
                selected.append(v)
                cur_val += fresh_gain
                break
            heapq.heappush(heap, (-fresh_gain, v, step))
    return selected, cur_val, oracle_calls


def logdet_objective(embs: list[list[float]], alpha: float = 2.0):
    """纯 Python Cholesky 计算 f(S) = log det(I + alpha * K_S)。"""
    def _eval(S: list[int]) -> float:
        m = len(S)
        if m == 0:
            return 0.0
        L = [[0.0] * m for _ in range(m)]
        for i in range(m):
            for j in range(i + 1):
                dot = sum(a * b for a, b in zip(embs[S[i]], embs[S[j]]))
                a_ij = (1.0 if i == j else 0.0) + alpha * dot
                s = sum(L[i][t] * L[j][t] for t in range(j))
                L[i][j] = math.sqrt(a_ij - s) if i == j else (a_ij - s) / L[j][j]
        return 2.0 * sum(math.log(L[i][i]) for i in range(m))
    return _eval


if __name__ == "__main__":
    # 1) 复现上表 6 候选 Facility Location Trace -> S=[0, 2, 4], f=5.20, calls=11 (vs naive 15)
    sim = [
        [0.95, 0.90, 0.05, 0.05, 0.00, 0.00],
        [0.90, 0.85, 0.05, 0.05, 0.00, 0.00],
        [0.05, 0.05, 0.92, 0.80, 0.05, 0.00],
        [0.05, 0.05, 0.88, 0.78, 0.05, 0.00],
        [0.05, 0.05, 0.05, 0.02, 0.80, 0.65],
        [0.05, 0.05, 0.05, 0.02, 0.75, 0.60],
    ]
    fl_eval = lambda S: 0.0 if not S else sum(max(row[j] for j in S) for row in sim)
    print("Facility Location:", lazy_greedy_celf(6, 3, fl_eval))

    # 2) Log-Det 轨迹嵌入去重（3 组近重复单位向量）-> 选出正交基 [0, 2, 4], f=3*log(3)≈3.2958, calls=10
    unit_embs = [
        [1.00, 0.00, 0.00], [0.96, 0.28, 0.00],
        [0.00, 1.00, 0.00], [0.00, 0.96, 0.28],
        [0.00, 0.00, 1.00], [0.28, 0.00, 0.96],
    ]
    print("Log-Det:", lazy_greedy_celf(6, 3, logdet_objective(unit_embs, alpha=2.0)))
```

---

## 6．概念自测题

**题一（非独立鞅差序列与方差可加性）：** 考虑一个 2 步自适应策略收益过程，$M_0 = 0$。第 1 步抛公平硬币 $\xi_1 \in \{-1, +1\}$，下注 $2$ 元，得 $D_1 = 2\xi_1$；第 2 步若 $D_1 = +2$ 则押 $3$ 元，若 $D_1 = -2$ 则押 $1$ 元，再抛独立公平硬币 $\xi_2 \in \{-1, +1\}$ 得 $D_2 = H_2 \xi_2$，令 $M_2 = D_1 + D_2$。请证明 $D_1$ 与 $D_2$ 不独立，验证 $(M_0, M_1, M_2)$ 是鞅，并手算全部 4 条路径核验 $\mathbb{E}[D_1 D_2] = 0$ 与 $\mathrm{Var}(M_2) = \mathbb{E}[D_1^2] + \mathbb{E}[D_2^2]$。

**题二（停时判别与 OST 精确求概率）：** 考虑从 $S_0 = 0$ 出发的一维对称随机游走 $S_{t+1} = S_t + \xi_{t+1}$（$\xi_t \in \{-1, +1\}$ 独立等概率）。
1. 判断 $\tau_1 = \inf\{t \ge 0 : S_t \in \{-2, +3\}\}$ 与 $\tau_2 = \arg\max_{0 \le t \le 10} S_t$ 哪一个是合法停时，简述理由。
2. 利用可选停时定理，手算游走**先撞到 $+3$ 再撞到 $-2$** 的精确概率 $p = \mathbb{P}(S_{\tau_1} = +3)$，并说明为什么无界停时 $\tau_1$ 在这里可以使用 OST（不像倍投反例那样失效）。

**题三（Azuma vs Freedman 与 Ville 门槛）：** 在 $T = 500$ 轮线上安全监控中，零假设下每轮出事故的条件概率恒为 $p = 0.02$（期望 $10$ 次），单轮中心化差值 $D_t = X_t - 0.02$ 满足 $D_t \le 0.98$ 且区间宽为 $1$。现在观察到累计 $20$ 次事故（超额偏差 $\varepsilon = 10$）。
1. 分别手算 Azuma–Hoeffding（宽度 $1$ 版本）与 Freedman 不等式给出的尾概率上界（可保留 $e^{-x}$ 并估算数值）；
2. 若改用 Ville 不等式控制随时偷看的总误报率不超过 $\alpha = 0.01$，初值为 $1$ 的检验上鞅 $E_t$ 需要冲过多少门槛才能拒绝零假设？为什么在首次越线停时 $\tau$ 停止依然守住 $1\%$ 误报红线？

**题四（PAC-Bayes 泛化间隙手算）：** 有 $K = 20$ 个候选策略，采用均匀先验 $P(h) = 1/20$，在 $n = 200$ 条 i.i.d. 样本（损失 $\ell \in [0, 1]$）上评测，取 $\delta = 0.05$（已知 $\log 20 \approx 2.996,\; \log 4 \approx 1.386,\; \log(\sqrt{200}/0.05) \approx 5.645$）。请套用 4.2 节的 McAllester PAC-Bayes 界，分别计算：
1. 把后验 $Q_1$ 全压在表现最好的单个策略上时的泛化间隙上界；
2. 把后验 $Q_2$ 均匀分散在前 5 个策略上时的泛化间隙上界。

**题五（次模贪心验证与超模破坏）：** 有 4 个待覆盖技能 $\{1, 2, 3, 4\}$，权重均为 $1$，候选集为 $A = \{1, 2, 3\}$、$B = \{1, 2\}$、$C = \{3, 4\}$，预算 $k = 2$。
1. 请逐步运行贪心算法求出 $S_2$ 与 $f(S_2)$，再找出全局最优 $S^*$，检验比值 $f(S_2)/f(S^*)$ 是否满足 $k = 2$ 的理论下界 $1 - (1 - 1/2)^2 = 0.75$；
2. 如果修改目标函数：保留原覆盖分，但规定“当且仅当同时选中 $B$ 和 $C$ 时额外奖励 $+10$ 分”。请用反例检查哪一条核心性质被破坏了。

### 参考答案与解题过程

#### 题一解答

1. **不独立性**：$\mathbb{P}(|D_2| = 3 \mid D_1 = +2) = 1$，而 $\mathbb{P}(|D_2| = 3 \mid D_1 = -2) = 0$，条件分布不同，故 $D_1, D_2$ 不独立。
2. **鞅性质**：$\mathbb{E}[D_1 \mid \mathcal{F}_0] = 2\mathbb{E}[\xi_1] = 0$；由于 $H_2$ 由 $D_1$ 决定（$\mathcal{F}_1$-可测），$\mathbb{E}[D_2 \mid \mathcal{F}_1] = H_2 \mathbb{E}[\xi_2 \mid \mathcal{F}_1] = H_2 \cdot 0 = 0$。因此 $\mathbb{E}[M_1 \mid \mathcal{F}_0] = M_0$ 且 $\mathbb{E}[M_2 \mid \mathcal{F}_1] = M_1$，构成鞅。
3. **4 条等概率路径硬算**（每条概率 $1/4$）：$(D_1, D_2) \in \{(2, 3),\, (2, -3),\, (-2, 1),\, (-2, -1)\}$，对应 $M_2 \in \{5, -1, -1, -3\}$。
   - 协方差：$\mathbb{E}[D_1 D_2] = \frac{1}{4}(6 - 6 - 2 + 2) = \mathbf{0}$；
   - 直接算方差：$\mathbb{E}[M_2] = 0$，$\mathrm{Var}(M_2) = \frac{1}{4}(25 + 1 + 1 + 9) = \frac{36}{4} = \mathbf{9}$；
   - 二阶矩求和：$\mathbb{E}[D_1^2] = 4$，$\mathbb{E}[D_2^2] = \frac{1}{2}(3^2 + 1^2) = 5$，总和 $4 + 5 = \mathbf{9}$，精确相等。

#### 题二解答

1. **$\tau_1$ 是合法停时，$\tau_2$ 不是。** 在第 $t$ 步时，翻看截至 $t$ 的轨迹 $(S_0, \dots, S_t)$ 就能立刻判断有没有撞到 $-2$ 或 $+3$，所以 $\{\tau_1 \le t\} \in \mathcal{F}_t$；而要判断 $t$（例如 $t = 3$）是不是前 10 步的全局最大值，必须偷看未来的 $S_4, \dots, S_{10}$，故 $\{\tau_2 = t\} \notin \mathcal{F}_t$。
2. **OST 算精确概率**：因为被停过程 $S_{t \wedge \tau_1}$ 永远被夹在 $[-2, +3]$ 内（一致有界 $|S_{t \wedge \tau_1}| \le 3$），且对称游走几乎必然在有限时间内撞上两端的有界壁（$\mathbb{P}(\tau_1 < \infty) = 1$），由有界收敛定理可从 $\mathbb{E}[S_{t \wedge \tau_1}] = 0$ 合法取极限 $t \to \infty$ 得 $\mathbb{E}[S_{\tau_1}] = 0$（不会出现倍投策略那种无限大的负尾巴）。于是
   $$
   3p + (-2)(1 - p) = 0 \implies 5p = 2 \implies p = \mathbf{\frac{2}{5}} = 0.4.
   $$

#### 题三解答

1. **Azuma vs Freedman**：
   - Azuma–Hoeffding（宽度 $1$ 版本，每步方差代理 $1/4$，总和 $500 / 4 = 125$，分母 $2 \times 125 = 250$）：
     $$\exp\!\left(-\frac{10^2}{250}\right) = e^{-0.4} \approx \mathbf{0.670}\; (67.0\%).$$
   - Freedman：总方差 $\sigma^2 = 500 \times 0.02 \times 0.98 = 9.8$，$b\varepsilon / 3 = 0.98 \times 10 / 3 \approx 3.267$，
     $$\exp\!\left(-\frac{100}{2(9.8 + 3.267)}\right) = \exp\!\left(-\frac{100}{26.133}\right) \approx e^{-3.827} \approx \mathbf{0.0218}\; (2.18\%).$$
   Freedman 直接把上界压低了超过 30 倍。
2. **Ville 门槛**：阈值是 $1/\alpha = 1 / 0.01 = \mathbf{100}$。在首次越线停时 $\tau = \inf\{t \ge 1 : E_t \ge 100\}$ 拒绝零假设，其误报事件恰为 $\{\tau < \infty\} = \{\exists\, t \ge 1 : E_t \ge 100\}$；因为 $E_t$ 是非负上鞅且 $E_0 = 1$，Ville 不等式直接保证该事件概率不超过 $1/100 = 1\%$，无论中间偷看了多少次。

#### 题四解答

分母 $2(n - 1) = 2 \times 199 = 398$，常数项 $\log(\sqrt{200}/0.05) \approx 5.645$。
1. **单个策略 $Q_1$**：$Q_1$ 把全部质量 $1$ 放在某单个 $h^*$ 上，其先验概率为 $1/20$，故
   $$D_{\mathrm{KL}}(Q_1 \| P) = 1 \cdot \log\frac{1}{1/20} = \log 20 \approx 2.996.$$
   泛化间隙上界：
   $$\sqrt{\frac{2.996 + 5.645}{398}} = \sqrt{\frac{8.641}{398}} \approx \sqrt{0.02171} \approx \mathbf{0.147}.$$
2. **前 5 个策略均匀集成 $Q_2$**：每个被选中的策略权重 $1/5$，故
   $$D_{\mathrm{KL}}(Q_2 \| P) = 5 \times \frac{1}{5}\log\frac{1/5}{1/20} = \log 4 \approx 1.386.$$
   泛化间隙上界：
   $$\sqrt{\frac{1.386 + 5.645}{398}} = \sqrt{\frac{7.031}{398}} \approx \sqrt{0.01767} \approx \mathbf{0.133}.$$
   把后验温和分散在 5 个候选上，KL 复杂度从 $2.996$ 砍半到 $1.386$，泛化界随之收紧。

#### 题五解答

1. **贪心步骤与近似比**：
   - 第 1 步：$|A| = 3,\; |B| = 2,\; |C| = 2$，贪心选 $e_1 = A$，$S_1 = \{A\}$，$f(S_1) = 3$；
   - 第 2 步：$\Delta(B \mid \{A\}) = 0$（$\{1,2\}$ 已全被 $A$ 覆盖），$\Delta(C \mid \{A\}) = 1$（新覆盖技能 $4$），贪心选 $e_2 = C$，得 $S_2 = \{A, C\}$，$f(S_2) = \mathbf{4}$。
   - 全局最优：$S^* = \{A, C\}$ 或 $\{B, C\}$ 均覆盖全部 4 个技能，$f(S^*) = 4$。这里贪心比值 $4/4 = \mathbf{1.0} \ge 0.75$（实际上拿到了满分）。
2. **被破坏的性质是次模性（边际收益递减）**：
   取 $S = \emptyset \subseteq T = \{B\}$，考察元素 $e = C$：
   - $\Delta(C \mid \emptyset) = f(\{C\}) - f(\emptyset) = 2 - 0 = 2$；
   - $\Delta(C \mid \{B\}) = f(\{B, C\}) - f(\{B\}) = (4 + 10) - 2 = \mathbf{12} > 2$！
   集合变大了，加入 $C$ 的边际收益反而从 $2$ 暴涨到 $12$，违背次模性。此时贪心第 1 步仍会选 $A$（$3 > 2$），第 2 步选 $C$ 拿到 $4$ 分，错失 $\{B, C\}$ 的 $14$ 分（近似比骤降到 $4/14 \approx 28.6\%$，远低于 $75\%$ 下界）。

---

[数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [本课程目录](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [← 上一章](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/02-%E7%AD%96%E7%95%A5%E6%A2%AF%E5%BA%A6%E3%80%81%E9%87%8D%E8%A6%81%E6%80%A7%E9%87%87%E6%A0%B7%E4%B8%8E%E6%8E%A7%E5%88%B6%E5%8F%98%E9%87%8F%E6%96%B9%E5%B7%AE%E7%BC%A9%E5%87%8F/) · [下一章 →](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/04-%E5%8F%8C%E5%B1%82%E4%BC%98%E5%8C%96%E3%80%81Stackelberg-%E5%8D%9A%E5%BC%88%E4%B8%8E%E5%8D%8F%E5%90%8C%E8%BF%9B%E5%8C%96%E5%8A%A8%E5%8A%9B%E5%AD%A6/)
