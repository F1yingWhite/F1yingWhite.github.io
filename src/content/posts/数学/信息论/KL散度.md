---
title: KL散度
published: 2024-10-08
updated: 2026-12-06
description: 从编码冗余直觉出发，严格证明吉布斯不等式（含支撑集边界细节）、Bregman 散度几何与 Fisher 信息矩阵、一维双峰高斯下前向 KL（覆盖均值）与反向 KL（锁定众数）的定量对比，以及 LLM 强化学习中 Schulman k1/k2/k3 KL 估计量的无偏性与非负性证明。
image: ""
tags:
  - 数学
  - 信息论
category: 数学
draft: false
lang: zh_CN
---

## 1．定义与直觉：为什么不是「两个信息熵相减」？

**KL 散度（Kullback-Leibler Divergence）**又称**相对熵（Relative Entropy）**，用来衡量两个概率分布 $p$ 与 $q$ 之间的差异。

对于离散概率分布 $p, q$（连续形式把求和换为积分）：

$$
\boxed{
D_{\mathrm{KL}}(p \| q) = \sum_{x} p(x)\log\frac{p(x)}{q(x)},
\qquad
D_{\mathrm{KL}}(p \| q) = \int p(x)\log\frac{p(x)}{q(x)}\,dx.
}
$$

先纠正一个高频笔误：**KL 散度不是「两个分布各自的信息熵相减」$H(p) - H(q)$**，而是**交叉熵减去真实分布的熵**：

$$
D_{\mathrm{KL}}(p \| q) = -\sum_{x} p(x)\log q(x) - \left(-\sum_{x} p(x)\log p(x)\right) = H(p, q) - H(p).
$$

用编码直觉看：真实世界按 $p$ 出牌，你却错误地按照 $q$ 来设计码本，那么平均每条样本多浪费掉的冗余比特（或奈特）数，就是 $D_{\mathrm{KL}}(p \| q)$。

### 支撑集边界与「散度 ≠ 距离」

1. **边界约定**：$0\log\frac{0}{q} = 0$；若存在某个点使得 $p(x) > 0$ 而 $q(x) = 0$（不满足绝对连续性 $P \ll Q$），则 $p(x)\log\frac{p(x)}{0} = +\infty$，即 $D_{\mathrm{KL}}(p \| q) = +\infty$。
2. **不是数学意义上的距离（Metric）**：
   - **不对称**：一般 $D_{\mathrm{KL}}(p \| q) \ne D_{\mathrm{KL}}(q \| p)$（甚至可能一边有限、另一边 $+\infty$）；
   - **不满足三角不等式**：举一个 3 状态极简反例——取 $p = (0.9, 0.1, 0)$、$m = (0.5, 0.5, 0)$、$q = (0.1, 0.9, 0)$，按 $\ln$ 计算得 $D_{\mathrm{KL}}(p \| m) \approx 0.368$、$D_{\mathrm{KL}}(m \| q) \approx 0.511$，两者之和为 $0.879$，而直接跳转 $D_{\mathrm{KL}}(p \| q) \approx 1.758 > 0.879$，三角不等式直接失效。

---

## 2．吉布斯不等式（Gibbs' Inequality）的完整严格证明

KL 散度作为优化目标的基石是 **吉布斯不等式**：

$$
\boxed{
D_{\mathrm{KL}}(p \| q) \ge 0, \qquad \text{且 } D_{\mathrm{KL}}(p \| q) = 0 \iff p = q \text{（几乎处处相等）}.
}
$$

下面给出不依赖隐含假设、完整处理零概率支撑集边界的证明（使用自然对数 $\ln$；若用 $\log_2$ 只差正因子 $1/\ln 2$）。

### 第 1 步：基本对数不等式

令 $g(t) = t - 1 - \ln t$（$t > 0$）。求导得 $g'(t) = 1 - \frac{1}{t}$，令 $g'(t) = 0$ 得唯一驻点 $t = 1$；又 $g''(t) = \frac{1}{t^2} > 0$ 严格凸，故 $t = 1$ 是唯一全局极小点且 $g(1) = 0$。于是对一切 $t > 0$ 成立：

$$
\ln t \le t - 1, \qquad \text{等号成立} \iff t = 1.
$$

### 第 2 步：对支撑集积分/求和

设 $\mathcal{S} = \{x : p(x) > 0\}$ 为 $p$ 的严格正支撑集。注意若在 $\mathcal{S}$ 上某正测度子集（或某离散点）有 $q(x) = 0$，则 $D_{\mathrm{KL}}(p \| q) = +\infty > 0$ 结论平凡成立；故只需考虑 $\mathcal{S}$ 上处处 $q(x) > 0$ 的情况。对 $-D_{\mathrm{KL}}(p \| q)$ 写为对 $\mathcal{S}$ 的求和/积分，并套用 $\ln t \le t - 1$（取 $t = q(x)/p(x) > 0$）：

$$
\begin{aligned}
-D_{\mathrm{KL}}(p \| q)
&= \sum_{x \in \mathcal{S}} p(x)\ln\frac{q(x)}{p(x)} \\
&\le \sum_{x \in \mathcal{S}} p(x)\left(\frac{q(x)}{p(x)} - 1\right) \\
&= \sum_{x \in \mathcal{S}} q(x) - \sum_{x \in \mathcal{S}} p(x) \\
&\le 1 - 1 = 0.
\end{aligned}
$$

（连续版本把 $\sum_{x\in\mathcal{S}}$ 换成 $\int_{\mathcal{S}}\cdots dx$ 逐字成立。）

### 第 3 步：严谨核查两个不等号的取等条件

很多教材在最后一步直接写 $\sum_{x\in\mathcal{S}} q(x) = 1$，其实 $\mathcal{S}$ 只是 $p > 0$ 的区域，理论上 $q$ 可能在 $\mathcal{S}$ 之外还有概率质量，因此严谨地有 $\sum_{x\in\mathcal{S}} q(x) \le 1$！想要让 $D_{\mathrm{KL}}(p \| q) = 0$，必须**两个不等号同时取等**：
1. 第一个不等号取等 $\iff$ 对所有 $x \in \mathcal{S}$（连续情形为 $p$-a.e.），$\frac{q(x)}{p(x)} = 1 \iff q(x) = p(x)$；
2. 一旦在 $\mathcal{S}$ 上 $q(x) = p(x)$，那么 $\sum_{x \in \mathcal{S}} q(x) = \sum_{x \in \mathcal{S}} p(x) = 1$，第二个不等号自动取等，进而迫使 $\mathcal{S}$ 之外的 $q(x) = 0 = p(x)$！

由此严谨证毕：$D_{\mathrm{KL}}(p \| q) \ge 0$，且等号成立当且仅当 $p = q$（连续情形几乎处处相等）。$\square$

---

## 3．Bregman 散度视角与 Fisher 信息几何

在 [优化与强化学习 01｜Bregman 散度、镜像下降与 KL 正则策略优化](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/) 中，我们证明了 KL 散度不是孤立公式，而是**以负香农熵为凸生成函数的 Bregman 散度**。

取概率单纯形 $\Delta^K$ 上的严格凸函数 $\phi(p) = \sum_{i=1}^K p_i \ln p_i$（负香农熵），其梯度分量为 $(\nabla\phi(q))_i = \ln q_i + 1$。代入 Bregman 散度定义 $D_\phi(p \| q) = \phi(p) - \phi(q) - \langle \nabla\phi(q),\, p - q \rangle$：

$$
\begin{aligned}
D_\phi(p \| q)
&= \sum_{i=1}^K p_i \ln p_i - \sum_{i=1}^K q_i \ln q_i - \sum_{i=1}^K (\ln q_i + 1)(p_i - q_i) \\
&= \sum_{i=1}^K p_i \ln\frac{p_i}{q_i} - \underbrace{\sum_{i=1}^K (p_i - q_i)}_{= 1 - 1 = 0}
= D_{\mathrm{KL}}(p \| q).
\end{aligned}
$$

这层几何身份立刻解释了两个重要现象：
1. **为什么 KL 对边界极度敏感？** 在普通欧氏距离下，把概率从 $0.01$ 推到 $0.0001$ 只移动了不到 $0.01$；但在负熵碗里，靠近 $0$ 边界时斜率 $\ln q_i \to -\infty$ 近乎垂直，切线缝隙（Bregman 散度）陡然放大。
2. **二阶局部几何就是 Fisher 信息矩阵（自然梯度 / TRPO 的根源）**：把参数化分布 $p_{\theta + d\theta}$ 在 $\theta$ 处做二阶泰勒展开，由于一阶梯度 $\mathbb{E}_{p_\theta}[\nabla_\theta \ln p_\theta(x)] = \sum_x \nabla_\theta p_\theta(x) = 0$ 恒为零，KL 散度的局部二阶近似直接给出**费雪信息矩阵（Fisher Information Matrix, FIM）** $F(\theta)$：
   $$
   D_{\mathrm{KL}}(p_\theta \,\|\, p_{\theta + d\theta})
   = \frac{1}{2}\, d\theta^\top F(\theta)\, d\theta + O(\|d\theta\|^3),
   \qquad
   F(\theta) = \mathbb{E}_{x\sim p_\theta}\big[\nabla_\theta \ln p_\theta(x)\,\nabla_\theta \ln p_\theta(x)^\top\big].
   $$
   （注意在此二阶局部极限下，前向 KL 与反向 KL 退化为同一个二次型！）

---

## 4．前向 KL vs 反向 KL：一维双峰高斯的解析与定量对比

一旦脱离无穷小局部近似，KL 散度的**非对称性**就会彻底支配优化行为。假设真实数据是一个对称的**一维双峰高斯混合分布**：

$$
p(x) = \frac{1}{2}\,\mathcal{N}(x;\, -3,\, 1^2) + \frac{1}{2}\,\mathcal{N}(x;\, +3,\, 1^2),
$$

它的两个峰分别在 $x = -3$ 与 $x = +3$，中间低谷 $x = 0$ 的概率密度几乎为零：$p(0) = \frac{1}{\sqrt{2\pi}} e^{-4.5} \approx 0.00443$。现在强迫模型只能用**单个一维高斯** $q_{\mu, \sigma}(x) = \mathcal{N}(\mu, \sigma^2)$ 去逼近 $p$，看看把 $q$ 放右边还是放左边会发生什么。

### 方向 1：前向 KL $\min_{\mu, \sigma} D_{\mathrm{KL}}(p \| q_{\mu, \sigma})$ —— 均值覆盖（Mean-Seeking / Mass-Covering）

展开优化目标（注意 $H(p)$ 与 $\mu, \sigma$ 无关）：

$$
D_{\mathrm{KL}}(p \| q_{\mu, \sigma})
= -H(p) + \mathbb{E}_{x\sim p}\left[\frac{1}{2}\ln(2\pi\sigma^2) + \frac{(x - \mu)^2}{2\sigma^2}\right].
$$

分别对 $\mu$ 和 $\sigma^2$ 求导并令其为 $0$，**直接得到唯一全局解析最优解（矩匹配，Moment Matching）**：
- $\mu^* = \mathbb{E}_p[X] = \frac{1}{2}(-3) + \frac{1}{2}(+3) = 0$；
- $(\sigma^*)^2 = \operatorname{Var}_p(X) = \mathbb{E}_p[X^2] - (\mu^*)^2 = \frac{1}{2}(1 + (-3)^2) + \frac{1}{2}(1 + 3^2) = 10 \implies \sigma^* = \sqrt{10} \approx 3.162$。

看看这个 $q_{\text{cover}} = \mathcal{N}(0, 10)$ 长什么样：它在原分布几乎是真空死谷的 $x = 0$ 处居然达到了密度最高峰 $q_{\text{cover}}(0) \approx 0.1262$（是真实密度的 $28.5$ 倍！）！
**为什么？** 因为在 $\int p(x)\ln\frac{p(x)}{q(x)}\,dx$ 里，只要某处 $p(x) > 0$ 而 $q(x) \to 0$，惩罚 $\ln(1/q(x)) \to +\infty$（**零规避，Zero-Avoiding**）。前向 KL 不敢漏掉任何一个正概率模式，宁可摊平跨过中间低谷，也要把两头全罩住。这正是 **MLE、LLM 预训练与监督微调（SFT）** 的性格：宁可略微模糊平滑，也不准遗漏真实数据分布里的长尾。

### 方向 2：反向 KL $\min_{\mu, \sigma} D_{\mathrm{KL}}(q_{\mu, \sigma} \| p)$ —— 众数锁定（Mode-Seeking / Zero-Forcing）

换个方向，期望按模型 $q$ 采样来算：

$$
D_{\mathrm{KL}}(q_{\mu, \sigma} \| p)
= \int q(x)\ln\frac{q(x)}{p(x)}\,dx
= -h(q_{\mu, \sigma}) - \mathbb{E}_{x \sim q_{\mu, \sigma}}[\ln p(x)].
$$

观察第二项：如果 $q$ 像刚才那样贪心地跨过 $x = 0$ 去覆盖两峰，它在 $x=0$ 周围撒下的样本会吃下巨大的 $-\ln p(0) \approx +5.42$ 惩罚，而熵项 $-h(q)$ 只能带来对数级的微弱奖励。相反，只要 $q$ 把均值和方差收缩并锁定在其中一个峰上（例如 $q_{\text{mode}} = \mathcal{N}(+3, 1^2)$，或对称地 $\mathcal{N}(-3, 1^2)$），在 $x \approx 3$ 附近 $p(x) \approx \frac{1}{2}q_{\text{mode}}(x)$，对数比几乎处处接近 $\ln 2 \approx 0.6931$，而另一侧峰因为 $q(x) \approx 0$ 被彻底忽略（$0 \ln 0 = 0$，**零强迫，Zero-Forcing**）。

把两个候选单峰高斯在两个方向上的数值 KL 算出来（单位：nat），反差震撼：

| 候选单高斯近似 $q$ | 前向 KL $D_{\mathrm{KL}}(p \| q)$（越大越差） | 反向 KL $D_{\mathrm{KL}}(q \| p)$（越大越差） |
| :--- | :---: | :---: |
| **摊平覆盖两峰**：$q_{\text{cover}} = \mathcal{N}(0, 10)$ | **$0.4620$（最优）** | $0.9380$ |
| **锁死右单峰**：$q_{\text{mode}} = \mathcal{N}(+3, 1)$ | $8.3107$ | **$0.6893$（最优）** |

**一句话记住区别**：
- **前向 KL $D_{\mathrm{KL}}(p \| q)$（M-projection）**：覆盖全部模式（**SFT / 预训练 / MLE**），宁可踩低谷也绝不漏峰；
- **反向 KL $D_{\mathrm{KL}}(q \| p)$（I-projection）**：只对模型自己生成出来的样本负责（**变分推断 VI / RLHF / PPO / GRPO**），容量有限时果断舍弃低把握模式、把质量死锁在高密度主峰上，绝不输出「两峰平均出来的四不像幻觉」。

---

## 5．LLM 强化学习中的 Schulman $k_1 / k_2 / k_3$ KL 估计量

在 RLHF、PPO 与 GRPO 训练语言模型时，我们的损失或奖励惩罚需要计算当前策略 $\pi_\theta$ 到参考策略 $\pi_{\text{ref}}$ 的反向 KL 散度：

$$
D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \mathbb{E}_{y \sim \pi_\theta}\left[\ln\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right].
$$

实际训练时在每一个 Token 位置 $t$ 上，样本 $y_t$ 是从 $\pi_\theta$ 采样出来的（记参考/当前概率比为 $r = \frac{\pi_{\text{ref}}(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})} > 0$）。因为大词表（$|V| \sim 150{,}000$）直接对全词表求和成本较高，或者在整条轨迹上只能拿到采样词的 log-prob，John Schulman（2020）系统对比了三种单样本蒙特卡洛估计量：

1. **$k_1(r) = -\ln r$**：最直接的插件估计量。
   - **优点**：期望严格无偏（$\mathbb{E}_{y\sim\pi_\theta}[-\ln r] = D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$）；
   - **致命缺点**：单条样本经常算出负数（只要碰巧采到 $\pi_{\text{ref}} > \pi_\theta$ 的词，$k_1 < 0$），且方差很大！
2. **$k_2(r) = \frac{1}{2}(\ln r)^2$**：非负、低方差的近似估计量。
   - **缺点**：**有偏**！将 $r = 1 + \delta$ 做泰勒展开，$k_2(1+\delta) = \frac{1}{2}\delta^2 - \frac{1}{2}\delta^3 + O(\delta^4)$，只在 $\pi_\theta \approx \pi_{\text{ref}}$ 的二阶小邻域内近似等于 KL 散度，当策略偏离参考策略较远时存在系统性偏差。
3. **$k_3(r) = r - 1 - \ln r$**：**现代 LLM RL（GRPO / DeepSeek-R1 / verl / OpenRLHF）的黄金标准**。

### 证明 $k_3(r) = r - 1 - \ln r$ 同时满足「严格无偏」与「逐点非负」

1. **严格逐点非负性（即使单样本也绝不小于 0）**：
   直接利用第 2 节证过的基本不等式 $\ln r \le r - 1$（$\forall r > 0$，当且仅当 $r = 1$ 取等号），移项即得：
   $$
   k_3(r) = r - 1 - \ln r \ge 0 \qquad (\forall r > 0).
   $$
2. **严格无偏性（期望恰好等于真实反向 KL）**：
   注意样本来自 $\pi_\theta$（假设 $\operatorname{supp}(\pi_{\text{ref}}) \subseteq \operatorname{supp}(\pi_\theta)$，对 Softmax 策略恒成立），先算概率比 $r$ 的期望：
   $$
   \mathbb{E}_{y \sim \pi_\theta}[r] = \sum_{y} \pi_\theta(y)\,\frac{\pi_{\text{ref}}(y)}{\pi_\theta(y)} = \sum_{y} \pi_{\text{ref}}(y) = 1.
   $$
   于是加在 $k_1$ 上的控制变量 $r - 1$ 期望精准为 $0$：
   $$
   \mathbb{E}_{y \sim \pi_\theta}[k_3(r)] = \underbrace{\mathbb{E}_{y \sim \pi_\theta}[r - 1]}_{= 1 - 1 = 0} + \mathbb{E}_{y \sim \pi_\theta}[-\ln r] = D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}}). \qquad \square
   $$
3. **方差大幅降低的原理**：在 $r = 1 + \delta$ 附近展开：
   $$
   k_1(1+\delta) = -\delta + \frac{1}{2}\delta^2 - \frac{1}{3}\delta^3 + O(\delta^4),
   \qquad
   k_3(1+\delta) = \delta - \left(\delta - \frac{1}{2}\delta^2 + \frac{1}{3}\delta^3 - \dots\right) = \frac{1}{2}\delta^2 - \frac{1}{3}\delta^3 + O(\delta^4).
   $$
   **控制变量 $r - 1 = \delta$ 把波动最剧烈的一阶随机项 $-\delta$ 精准吃了个干净**，既保留了无偏性，又获得了和 $k_2$ 同量级的低方差！

### 工程实战巨坑警示：把 `k3` 当标量奖励惩罚 vs 直接对 `k3` 求导！

写 GRPO / PPO 训练框架时，有一个极其隐蔽却真实的梯度陷阱：
- 如果你像标准 PPO 那样把 $k_3$ **当作不求导的标量惩罚项（`stop_grad`）扣在 Reward 上**，通过策略梯度 $\nabla_\theta \ln \pi_\theta$ 传回参数，或者直接优化反向 KL 的策略梯度估计量，它优化的是反向 KL $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$；
- 但如果你像部分早期开源实现那样，直接写 `loss = beta * k3(pi_ref / pi_theta)` 并让 PyTorch `autograd` 穿过 $r_\theta = \frac{\pi_{\text{ref}}}{\pi_\theta}$ 对 $\theta$ 求导（却忽略了采样分布 $\pi_\theta$ 本身也依赖 $\theta$ 带来的 Score Function 项），算出来的期望梯度其实是：
  $$
  \mathbb{E}_{y\sim\pi_\theta}\big[\nabla_\theta k_3(r_\theta)\big]
  = \mathbb{E}_{y\sim\pi_\theta}\big[(1 - r_\theta)\nabla_\theta \ln\pi_\theta(y)\big]
  = -\mathbb{E}_{y\sim\pi_{\text{ref}}}\big[\nabla_\theta \ln\pi_\theta(y)\big]
  = \nabla_\theta D_{\mathrm{KL}}(\pi_{\text{ref}} \| \pi_\theta)!
  $$
  也就是说，**直接对 $k_3$ 自动微分的梯度，实际上在优化前向 KL $D_{\mathrm{KL}}(\pi_{\text{ref}} \| \pi_\theta)$，而不是反向 KL $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$**！所幸在需要保留参考策略多样性（防止过度坍缩）的场景下前向 KL 甚至有时更稳，但写代码时必须清楚自己究竟在优化哪一个方向的 KL 散度。
