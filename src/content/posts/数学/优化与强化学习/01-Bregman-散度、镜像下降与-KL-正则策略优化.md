---
title: 优化与强化学习 01｜Bregman 散度、镜像下降、KL 正则闭式解与 PDL
published: 2026-12-05
description: 一步步推导 Bregman 散度与三点恒等式、单纯形上的镜像下降与 Hedge、KL 正则 RL 闭式解与 Schulman k3 估计量、Bellman 压缩映射及 Performance Difference Lemma。
image: ""
tags:
  - 数学
  - 最优化
  - 强化学习
category: 数学
draft: false
slug: 数学/优化与强化学习/01-Bregman-散度、镜像下降与-KL-正则策略优化
lang: zh_CN
---

[数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [本课程目录](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [下一章 →](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/02-%E7%AD%96%E7%95%A5%E6%A2%AF%E5%BA%A6%E3%80%81%E9%87%8D%E8%A6%81%E6%80%A7%E9%87%87%E6%A0%B7%E4%B8%8E%E6%8E%A7%E5%88%B6%E5%8F%98%E9%87%8F%E6%96%B9%E5%B7%AE%E7%BC%A9%E5%87%8F/)

## 在概率分布上做梯度下降，为什么不能用普通直尺？

假设你在调一个三分类策略 $p = (0.90, 0.09, 0.01)$，希望把动作 $1$ 的概率往上拉、动作 $3$ 的概率压一压。你要是按普通欧氏梯度下降硬写 $p \leftarrow p - \eta g$，很快就会撞上两个麻烦：

1. **一脚踩出边界**：$0.01$ 减掉 $0.05$ 变成 $-0.04$，不是合法概率了，还得强行投影截断，把信息硬生生砍掉；
2. **尺子量错了几何**：把概率从 $0.50$ 推到 $0.52$ 很轻松，但把 $0.01$ 压到 $0.0001$（信息量差了百倍！）在欧氏距离 $\|p-q\|_2$ 下只算挪了不到 $0.01$，几乎不花代价。

概率单纯形需要一把**越靠近边界 $0$ 越敏感的“弯尺子”**。这把尺子叫 **Bregman 散度**；顺着这把尺子做梯度步，就长出了 **镜像下降**；放到单步语言模型策略优化里，就变成大家都熟悉的 **KL 正则闭式解与 `k3` 估计量**；最后接上多步马尔可夫决策，核心的 **Bellman 压缩映射** 与 **Performance Difference Lemma（PDL）** 就水到渠成。

今天这一章不跳步，拿出纸笔就能顺着从头推到尾。

---

## 1．Bregman 散度：用凸函数的“切线缝隙”当弯尺子

找一个可微的**严格凸函数** $\phi$（比如开口朝上的碗）。站在参考点 $q$ 上，给碗画一条切线（高维时是切超平面）：

$$
L_q(p) = \phi(q) + \langle \nabla\phi(q),\, p - q \rangle.
$$

因为 $\phi$ 是严格凸函数，曲线本身一定严格拱在切线的上方（除非 $p=q$ 重合）。在目标点 $p$ 的位置，**函数真值比这条切线高出来的那段缝隙**，就是 **Bregman 散度（Bregman Divergence）**：

$$
\boxed{
D_\phi(p \| q) = \phi(p) - \phi(q) - \langle \nabla\phi(q),\, p - q \rangle.
}
$$

只看这一条定义就能白捡三条硬性质：
1. **非负性与唯一零点**：由严格凸性，$D_\phi(p \| q) \ge 0$ 恒成立，且 $D_\phi(p \| q) = 0 \iff p = q$。
2. **对第一个变量 $p$ 严格凸**：固定 $q$ 时，切线项只是 $p$ 的线性函数，不改变曲率，所以 $D_\phi(\cdot \| q)$ 对 $p$ 严格凸——优化起来非常乖。
3. **一般不对称**：换边站在 $p$ 点画切线量到 $q$，缝隙高度和刚才不一样，所以一般 $D_\phi(p \| q) \ne D_\phi(q \| p)$。

### 两个必算特例：一把量距离，一把量概率

#### 特例 A：二次函数 $\phi(x) = \frac{1}{2}\|x\|_2^2$

算梯度 $\nabla\phi(q) = q$，直接代入定义拆括号：

$$
\begin{aligned}
D_\phi(p \| q)
&= \frac{1}{2}\|p\|_2^2 - \frac{1}{2}\|q\|_2^2 - \langle q,\, p - q \rangle \\
&= \frac{1}{2}\|p\|_2^2 - \frac{1}{2}\|q\|_2^2 - \langle q, p \rangle + \|q\|_2^2 \\
&= \frac{1}{2}\|p\|_2^2 - \langle p, q \rangle + \frac{1}{2}\|q\|_2^2
= \frac{1}{2}\|p - q\|_2^2.
\end{aligned}
$$

直尺子只是最平庸的那个特例。

#### 特例 B：负香农熵 $\phi(p) = \sum_{i=1}^K p_i \log p_i$（定义在概率单纯形 $\sum_i p_i = \sum_i q_i = 1$ 上）

先对第 $i$ 个分量求偏导：

$$
\frac{\partial \phi(q)}{\partial q_i} = \log q_i + q_i \cdot \frac{1}{q_i} = \log q_i + 1.
$$

把梯度 $\nabla\phi(q) = (\log q_1 + 1, \dots, \log q_K + 1)$ 代进 Bregman 定义，仔细合并常数项：

$$
\begin{aligned}
D_\phi(p \| q)
&= \sum_{i=1}^K p_i \log p_i - \sum_{i=1}^K q_i \log q_i - \sum_{i=1}^K (\log q_i + 1)(p_i - q_i) \\
&= \sum_{i=1}^K p_i \log p_i - \sum_{i=1}^K q_i \log q_i - \sum_{i=1}^K p_i \log q_i + \sum_{i=1}^K q_i \log q_i - \underbrace{\sum_{i=1}^K (p_i - q_i)}_{= 1 - 1 = 0} \\
&= \sum_{i=1}^K p_i (\log p_i - \log q_i)
= \sum_{i=1}^K p_i \log \frac{p_i}{q_i}
= D_{\mathrm{KL}}(p \| q).
\end{aligned}
$$

**KL 散度根本不是天外飞来的公式，它就是拿负香农熵 $\phi(p)=\sum p_i\log p_i$ 当生成函数量出来的切线缝隙！** 越接近边界 $q_i \to 0$，负熵曲线陡得垂直，缝隙急剧拉大——这正是概率单纯形想要的弯尺子。

### 三点恒等式：广义余弦定理（5 行纯代数展开）

在欧氏空间里，证明梯度下降收敛总要反复用余弦恒等式 $\langle y - z, x - y \rangle = \frac{1}{2}\|x-z\|_2^2 - \frac{1}{2}\|x-y\|_2^2 - \frac{1}{2}\|y-z\|_2^2$。换成 Bregman 散度，完全一样的恒等式居然**丝毫不差地照样成立**：

$$
\boxed{
\langle \nabla\phi(y) - \nabla\phi(z),\, x - y \rangle = D_\phi(x \| z) - D_\phi(x \| y) - D_\phi(y \| z).
}
$$

**直接展开右边，看同类项怎么全部抵消：**

$$
\begin{aligned}
D_\phi(x \| z) - D_\phi(x \| y) - D_\phi(y \| z)
&= \big[\phi(x) - \phi(z) - \langle \nabla\phi(z), x - z \rangle\big] \\
&\quad - \big[\phi(x) - \phi(y) - \langle \nabla\phi(y), x - y \rangle\big] \\
&\quad - \big[\phi(y) - \phi(z) - \langle \nabla\phi(z), y - z \rangle\big].
\end{aligned}
$$

先看所有的 $\phi$ 项：$\phi(x) - \phi(x) = 0$，$-\phi(z) + \phi(z) = 0$，$\phi(y) - \phi(y) = 0$，**六个函数值项全部消光**！剩下三项内积：

$$
\begin{aligned}
\text{右边}
&= \langle \nabla\phi(y), x - y \rangle - \langle \nabla\phi(z), (x - z) - (y - z) \rangle \\
&= \langle \nabla\phi(y), x - y \rangle - \langle \nabla\phi(z), x - y \rangle \\
&= \langle \nabla\phi(y) - \nabla\phi(z),\, x - y \rangle = \text{左边}. \qquad \square
\end{aligned}
$$

就这么干净。下一节证明镜像下降 $O(\sqrt{T\log K})$ 遗憾界时，核心伸缩求和全靠这一条恒等式驱动。

### 手算非对称性：前向 KL 追覆盖，反向 KL 追锁峰

既然 $D_{\mathrm{KL}}(p\|q) \ne D_{\mathrm{KL}}(q\|p)$，把目标分布 $q$ 投影到一个简单分布族 $\mathcal{P}$ 时，把待求的 $p \in \mathcal{P}$ 放在左边还是右边，性格完全相反。

**手算一个小例子：** 真实双峰分布有三个状态：$q = (0.49,\, 0.02,\, 0.49)$。但我们的简化模型只允许在这两种受限分布里挑一个：
- 候选 $p_A = (0.34,\, 0.33,\, 0.33)$（铺平覆盖两峰，但踩中中间低谷）；
- 候选 $p_B = (0.96,\, 0.02,\, 0.02)$（只死盯左边一个峰，几乎放弃右边）。

分别算 **前向 KL（$D_{\mathrm{KL}}(q \| p)$，M-projection）** 和 **反向 KL（$D_{\mathrm{KL}}(p \| q)$，I-projection）**：

1. **按前向 KL $\sum_i q_i \log(q_i / p_i)$ 挑选**：
   - 对 $p_A$：$0.49\log\frac{0.49}{0.34} + 0.02\log\frac{0.02}{0.33} + 0.49\log\frac{0.49}{0.33} \approx 0.179 - 0.056 + 0.194 \approx \mathbf{0.317}$。
   - 对 $p_B$：右边那个峰 $q_3=0.49$ 而 $p_{B,3}=0.02$，立刻吃下巨额惩罚 $0.49\log\frac{0.49}{0.02} \approx +1.567$，总和高达 $\mathbf{1.236}$！
   - 结论：前向 KL **不敢漏掉任何 $q_i > 0$ 的地方**（mode-covering），宁可把中间低谷也铺满，也要保住 $p_A$。
2. **按反向 KL $\sum_i p_i \log(p_i / q_i)$ 挑选**：
   - 对 $p_A$：它把 $0.33$ 的权重分给低谷 $q_2=0.02$，自己吃下 $0.33\log\frac{0.33}{0.02} \approx +0.925$ 的惩罚，总和约 $\mathbf{0.671}$。
   - 对 $p_B$：把 $96\%$ 的权重全押在左峰 $q_1=0.49$ 上，右峰权重只有 $0.02$ 所以几乎不罚，总和是 $0.96\log\frac{0.96}{0.49} + 0.02\log 1 + 0.02\log\frac{0.02}{0.49} \approx 0.646 - 0.064 \approx \mathbf{0.582}$！
   - 结论：反向 KL **只对自己挑中的区域负责**（mode-seeking），如果算力或模型容量不够同时吞下两个峰，反向 KL 会果断放弃一头、锁死一个高质量单峰，绝不输出四不像的均值。

这就是为什么标准 RLHF / 策略优化与许多单峰蒸馏偏好使用反向 KL $D_{\mathrm{KL}}(\pi \| \pi_{\text{ref}})$（防止策略为了覆盖所有低质量长尾模式而胡乱摊平）。

---

## 2．镜像下降（Mirror Descent）：去对偶空间走一步，再投回来

普通欧氏梯度下降看似在直接减梯度：

$$
x_{t+1} = x_t - \eta g_t,
$$

但换个等价写法，它其实是在解一个**既想顺着梯度降、又不想离老点太远**的近端问题（Proximal View）：

$$
x_{t+1} = \arg\min_{x \in \mathcal{X}} \left\{ \langle g_t, x \rangle + \frac{1}{2\eta}\|x - x_t\|_2^2 \right\}.
$$

验证一下就知道：无约束时对 $x$ 求导得 $g_t + \frac{1}{\eta}(x - x_t) = 0 \implies x = x_t - \eta g_t$。

**镜像下降（Mirror Descent, Nemirovski & Yudin）只改了最后一个字母——把直尺子 $\frac{1}{2}\|x - x_t\|_2^2$ 换成任意 Bregman 散度 $D_\phi(x \| x_t)$：**

$$
\boxed{
x_{t+1} = \arg\min_{x \in \mathcal{X}} \left\{ \langle g_t, x \rangle + \frac{1}{\eta} D_\phi(x \| x_t) \right\}.
}
$$

先看没有边界约束（或解落在内部）时の一阶条件：对 $x$ 求导并利用 $\nabla_x D_\phi(x \| x_t) = \nabla\phi(x) - \nabla\phi(x_t)$，令梯度为 $0$：

$$
g_t + \frac{1}{\eta}\big(\nabla\phi(x_{t+1}) - \nabla\phi(x_t)\big) = 0
\implies
\nabla\phi(x_{t+1}) = \nabla\phi(x_t) - \eta g_t.
$$

这正是“镜像”这个名字的由来，整步更新分三拍走：
1. **映过去**：用梯度映射 $\theta_t = \nabla\phi(x_t)$ 把当前点 $x_t$ 送进没有边界限制的**对偶空间（Dual Space，比如 logits 空间）**；
2. **走一步**：在对偶空间里舒舒服服地减梯度 $\tilde{\theta}_{t+1} = \theta_t - \eta g_t$；
3. **投回来**：用逆映射（或 Bregman 投影）拉回原空间 $x_{t+1} = \arg\min_{x \in \mathcal{X}} D_\phi(x \| (\nabla\phi)^{-1}(\tilde{\theta}_{t+1}))$。

### 单纯形 + 负熵闭式推导：导出乘性权重（Hedge / EXP3）

现在把 $\mathcal{X} = \Delta^K = \{p \in \mathbb{R}_+^K : \sum_{a=1}^K p(a) = 1\}$ 和负熵 $\phi(p) = \sum_a p(a)\log p(a)$ 代进镜像下降目标：

$$
\min_{p \ge 0,\; \sum_a p(a) = 1} \left\{ \sum_{a=1}^K g_t(a) p(a) + \frac{1}{\eta} \sum_{a=1}^K p(a)\log\frac{p(a)}{p_t(a)} \right\}.
$$

只加一个拉格朗日乘子 $\lambda$ 处理归一化约束 $\sum_a p(a) - 1 = 0$（注意对数自动挡住 $p(a) \le 0$，解一定严格为正）：

$$
\mathcal{L}(p, \lambda) = \sum_{a=1}^K g_t(a) p(a) + \frac{1}{\eta}\sum_{a=1}^K p(a)\log\frac{p(a)}{p_t(a)} + \lambda\left(\sum_{a=1}^K p(a) - 1\right).
$$

对每个 $p(a)$ 求偏导并令其为 $0$：

$$
\frac{\partial \mathcal{L}}{\partial p(a)} = g_t(a) + \frac{1}{\eta}\left(\log\frac{p(a)}{p_t(a)} + 1\right) + \lambda = 0.
$$

移项把 $\log\frac{p(a)}{p_t(a)}$ 单独留在一边：

$$
\log\frac{p(a)}{p_t(a)} = -\eta g_t(a) - (1 + \eta\lambda).
$$

两边取指数，注意到 $C = \exp(-1-\eta\lambda)$ 是对所有动作 $a$ 都一样的公共常数：

$$
p(a) = C \cdot p_t(a) \exp\big(-\eta g_t(a)\big).
$$

最后利用 $\sum_{a'} p(a') = 1$ 直接定死常数 $C = \left[\sum_{a'} p_t(a')\exp(-\eta g_t(a'))\right]^{-1}$，立刻得到极其优雅的**乘性权重 / Hedge 更新公式**：

$$
\boxed{
p_{t+1}(a) = \frac{p_t(a) \exp\big(-\eta g_t(a)\big)}{\sum_{a'=1}^K p_t(a') \exp\big(-\eta g_t(a')\big)}.
}
$$

**手算一个小例子：** 当前 3 动作策略是 $p_t = (0.5, 0.3, 0.2)$，损失梯度 $g_t = (-1, 0, +1)$（动作 1 表现最好，动作 3 表现最差），步长 $\eta = 0.5$：
- 先算未归一化乘子：$p_t(a) e^{-\eta g_t(a)}$ 分别为
  $0.5 e^{+0.5} \approx 0.5 \times 1.6487 = 0.8244$，
  $0.3 e^0 = 0.3000$，
  $0.2 e^{-0.5} \approx 0.2 \times 0.6065 = 0.1213$；
- 求和得归一化分母 $Z = 0.8244 + 0.3000 + 0.1213 = 1.2457$；
- 更新后策略：$p_{t+1} \approx (0.662,\, 0.241,\, 0.097)$。

不用做任何截断，三个分量天然严格为正且加起来等于 $1$；原本只有 $0.2$ 的差动作被温和按指数比例压缩到了 $0.097$。

### 5 步推出核心单步不等式与 $O(\sqrt{T\log K})$ 遗憾界

为什么在大词表或海量动作（比如 $K = 150{,}000$ 个 token）上，大家都用 KL / 乘性更新而不是欧氏投影？用刚才的三点恒等式走一遍就知道差距有多夸张。

**第 1 步（最优性一阶条件）：** 既然 $x_{t+1}$ 是凸集 $\mathcal{X}$ 上的最小化点，对任意竞争者 $u \in \mathcal{X}$，方向导数必须非负：

$$
\left\langle \eta g_t + \nabla\phi(x_{t+1}) - \nabla\phi(x_t),\; u - x_{t+1} \right\rangle \ge 0
\implies
\eta \langle g_t,\, x_{t+1} - u \rangle \le \langle \nabla\phi(x_{t+1}) - \nabla\phi(x_t),\, u - x_{t+1} \rangle.
$$

**第 2 步（套用三点恒等式）：** 把三点恒等式里的 $(x, y, z)$ 换成 $(u, x_{t+1}, x_t)$，右边直接变成三个 Bregman 散度：

$$
\eta \langle g_t,\, x_{t+1} - u \rangle \le D_\phi(u \| x_t) - D_\phi(u \| x_{t+1}) - D_\phi(x_{t+1} \| x_t).
$$

**第 3 步（拆出真正想绑住的当步遗憾 $\langle g_t, x_t - u \rangle$）：**

$$
\eta \langle g_t,\, x_t - u \rangle = \eta \langle g_t,\, x_{t+1} - u \rangle + \eta \langle g_t,\, x_t - x_{t+1} \rangle
\le D_\phi(u \| x_t) - D_\phi(u \| x_{t+1}) + \Big(\eta \langle g_t,\, x_t - x_{t+1} \rangle - D_\phi(x_{t+1} \| x_t)\Big).
$$

**第 4 步（用强凸性与配方法吃掉步长余项）：** 若 $\phi$ 相对某个范数 $\|\cdot\|$ 是 $1$-强凸的（即 $D_\phi(x \| y) \ge \frac{1}{2}\|x - y\|^2$；由 **Pinsker 不等式**，$D_{\mathrm{KL}}(p \| q) \ge \frac{1}{2}\|p - q\|_1^2$，正好对 $\ell_1$ 范数 $1$-强凸！），用 Cauchy/Hölder + 完全平方配方法 $ab - \frac{1}{2}b^2 \le \frac{1}{2}a^2$：

$$
\eta \langle g_t,\, x_t - x_{t+1} \rangle - D_\phi(x_{t+1} \| x_t)
\le \eta \|g_t\|_* \|x_t - x_{t+1}\| - \frac{1}{2}\|x_t - x_{t+1}\|^2
\le \frac{\eta^2}{2}\|g_t\|_*^2.
$$

**第 5 步（对 $t=1,\dots,T$ 伸缩求和并取均匀初始点 $p_1 = (1/K,\dots,1/K)$）：** 相邻轮的 $D_\phi(u \| x_t)$ 一正一负全部抵消，只留头尾（且尾项 $-D_\phi(u\|x_{T+1}) \le 0$ 直接丢掉）：

$$
\sum_{t=1}^T \langle g_t,\, p_t - u \rangle \le \frac{D_{\mathrm{KL}}(u \| p_1)}{\eta} + \frac{\eta}{2}\sum_{t=1}^T \|g_t\|_\infty^2.
$$

由于 $p_1$ 均匀，不管最优策略 $u$ 多极端，$D_{\mathrm{KL}}(u \| p_1) = \sum_i u_i \log(K u_i) \le \log K$！若 $\|g_t\|_\infty \le G$，选最优步长 $\eta = \sqrt{\frac{2\log K}{T G^2}}$，立即给出：

$$
\boxed{
\text{Regret}_T(u) \le G \sqrt{2 T \log K}.
}
$$

对比一下：如果在单纯形上傻用欧氏投影梯度下降，直径平方是 $O(1)$ 但梯度 $\ell_2$ 范数平方 $\|g_t\|_2^2$ 会随动作数 $K$ 爆炸，遗憾界是 $O(G\sqrt{TK})$；而 KL 镜像下降把对动作数 $K$ 的依赖从 $\sqrt{K}$ 硬生生压成了 **$\sqrt{\log K}$**。词表 $K = 150{,}000$ 时，$\sqrt{K} \approx 387$，而 $\sqrt{\log K} \approx 3.45$——差出一百多倍。

---

## 3．KL 正则策略优化的闭式解：从 RLHF / GRPO 到 DPO 与 `k3`

把多步先放一边，先看 LLM 后训练里最核心的单回合（Bandit / 整条回复）带 KL 惩罚的策略优化问题：给定输入 $x$、参考模型 $\pi_{\text{ref}}(\cdot \mid x)$、奖励函数 $r(x, y)$ 与正则系数 $\beta > 0$，求最优分布 $\pi \in \Delta(\mathcal{Y})$ 最大化：

$$
J(\pi) = \mathbb{E}_{y \sim \pi(\cdot \mid x)}[r(x, y)] - \beta\, D_{\mathrm{KL}}\big(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big).
$$

下面用**两条完全不同的路线**推一遍同一个闭式解——路线 A 靠 Lagrange 求导最直接，路线 B 只需三行配方就能顺带证出唯一全局最优性。

### 推导路线 A：Lagrange 乘子硬解

把期望和 KL 写成显式求和，加上 $\sum_y \pi(y\mid x) = 1$ 的乘子 $\lambda$：

$$
\mathcal{L}(\pi, \lambda) = \sum_{y} \pi(y\mid x)\, r(x, y) - \beta \sum_{y} \pi(y\mid x)\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)} - \lambda\left(\sum_{y} \pi(y\mid x) - 1\right).
$$

对任意回答 $y$（假设 $\pi_{\text{ref}}(y\mid x) > 0$）求偏导并令其为 $0$：

$$
\frac{\partial \mathcal{L}}{\partial \pi(y\mid x)} = r(x, y) - \beta \left(\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + 1\right) - \lambda = 0.
$$

移项解出对数比：

$$
\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)} = \frac{r(x, y)}{\beta} - \left(1 + \frac{\lambda}{\beta}\right).
$$

两边取指数，令配分函数 $Z(x) = \sum_{y'} \pi_{\text{ref}}(y'\mid x)\exp\!\left(\frac{r(x, y')}{\beta}\right)$ 使总概率归一，立得 **Gibbs / Boltzmann 最优策略**：

$$
\boxed{
\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{r(x, y)}{\beta}\right).
}
$$

### 推导路线 B：凑成一个 KL 散度（3 行全局最优性证明）

直接把 $\pi^*(y\mid x)$ 的定义反过来拆开看：

$$
\log \pi^*(y\mid x) = \log \pi_{\text{ref}}(y\mid x) + \frac{r(x,y)}{\beta} - \log Z(x)
\implies
r(x,y) = \beta \log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \log Z(x).
$$

把这个 $r(x, y)$ 原封不动代回原目标函数 $J(\pi)$：

$$
\begin{aligned}
J(\pi)
&= \sum_{y} \pi(y\mid x)\left[\beta \log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \log Z(x) - \beta \log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}\right] \\
&= -\beta \sum_{y} \pi(y\mid x)\log\frac{\pi(y\mid x)}{\pi^*(y\mid x)} + \beta \log Z(x) \\
&= -\beta\, D_{\mathrm{KL}}\big(\pi(\cdot\mid x) \,\|\, \pi^*(\cdot\mid x)\big) + \beta \log Z(x).
\end{aligned}
$$

看这最后一行：**优化 $\pi$ 时，$\beta \log Z(x)$ 与 $\pi$ 无关是个常数！而 $D_{\mathrm{KL}}(\pi \| \pi^*) \ge 0$ 且只在 $\pi = \pi^*$ 时取等号 $0$！**

于是不用检查二阶 Hessian，一行之内同时证明了三件事：
1. $\pi^*$ 是唯一全局最优解；
2. 最大化原目标 $J(\pi)$ **严格等价于最小化反向 KL 散度 $D_{\mathrm{KL}}(\pi \| \pi^*)$**；
3. 最优目标值等于对数配分函数（自由能）$\max_\pi J(\pi) = \beta \log Z(x)$。

**手算一个小例子：** 对同一个问题 $x$ 有两个候选回答 $y_1, y_2$，参考策略概率 $\pi_{\text{ref}} = (0.2, 0.8)$，奖励 $r = (1, 0)$，设 $\beta = 0.5$。
- 计算未归一化权重：
  $y_1$: $0.2 \times e^{1 / 0.5} = 0.2 \times e^2 \approx 0.2 \times 7.389 = 1.4778$；
  $y_2$: $0.8 \times e^{0 / 0.5} = 0.8 \times 1 = 0.8000$；
- 归一化分母 $Z(x) = 1.4778 + 0.8000 = 2.2778$；
- 最优策略 $\pi^* = (1.4778 / 2.2778,\, 0.8000 / 2.2778) \approx (0.649,\, 0.351)$。

试着拨动 $\beta$：当 $\beta \to 0^+$ 时，$\exp(1/\beta)$ 把 $y_1$ 拉向 $100\%$ 贪心 argmax；当 $\beta \to \infty$ 时，$\exp(r/\beta) \to 1$，策略被死死锁在 $\pi_{\text{ref}}=(0.2, 0.8)$ 上动弹不得。

### 这条闭式解直接长出当代 LLM 后训练的三块基石

1. **DPO 消去难算的分母 $Z(x)$**：
   上面刚反解出 $r(x, y) = \beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x)$。在 Bradley-Terry 偏好模型里，赢家 $y_w$ 胜过输家 $y_l$ 的概率只依赖奖励差 $r(x, y_w) - r(x, y_l)$。两式一减，讨厌的全局配分函数 $\beta\log Z(x)$ 精准相消：
   $$
   r(x, y_w) - r(x, y_l) = \beta \log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta \log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}.
   $$
2. **与镜像上升 & Harness 内化的联系**：
   若把 $\pi_{\text{ref}}$ 换成上一轮策略 $\pi_t$，并设步长 $\eta = 1/\beta$，那么最大化 $\mathbb{E}_\pi[r] - \beta D_{\mathrm{KL}}(\pi\|\pi_t)$ **在代数上就等于第 2 节的镜像上升闭式步** $\pi_{t+1} \propto \pi_t \exp(\eta r)$。而在「脚手架（Harness）+ 参数权重」联合自进化里，如果脚手架靠工具/反思把隐含分布拉成了更优的目标分布 $q^*$，把好轨迹蒸馏回参数权重 $\pi_\theta$，本质上就是在用参数族去逼近 KL 投影 $\arg\min_\theta D_{\mathrm{KL}}(\pi_\theta \| q^*)$（或前向交叉熵投影 $\arg\min_\theta D_{\mathrm{KL}}(q^* \| \pi_\theta)$）。
3. **为什么实操里 KL 正则全都用 Schulman `k3` 估计量？**
   在 RL 训练里，$y \sim \pi(\cdot \mid x)$ 是从当前策略采样出来的。真实 KL 是 $\mathbb{E}_{y\sim\pi}\left[\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}\right]$。令比值 $r = \frac{\pi_{\text{ref}}(y\mid x)}{\pi(y\mid x)} > 0$，最直接的蒙特卡洛估计量是 $k_1(r) = -\log r$。
   虽然 $k_1$ 在期望上无偏，但单条样本上经常吐出负数（比如 $\pi_{\text{ref}} > \pi$ 时 $-\log r < 0$），方差极大，甚至会把梯度往反方向带偏！
   Schulman 提出的 **`k3` 估计量** 给它加了一项控制变量：
   $$
   \boxed{
   \hat{D}_{k3}(r) = r - 1 - \log r, \qquad r = \frac{\pi_{\text{ref}}(y\mid x)}{\pi(y\mid x)}.
   }
   $$
   两行就能同时验明它的两大神级性质：
   - **严格逐点非负**：由基本不等式 $e^u \ge 1 + u$（$\forall u \in \mathbb{R}$，仅在 $u=0$ 取等号），令 $u = \log r$，立刻得 $r - 1 - \log r \ge 0$，**哪怕只采 1 条轨迹，估计出来的 KL 散度也绝对不可能小于 0**；
   - **严格无偏**：因为采样服从 $\pi$，额外加上去的 $r - 1$ 的期望恰好是 $0$：
     $$
     \mathbb{E}_{y\sim\pi}[r] = \sum_y \pi(y\mid x)\,\frac{\pi_{\text{ref}}(y\mid x)}{\pi(y\mid x)} = \sum_y \pi_{\text{ref}}(y\mid x) = 1
     \implies
     \mathbb{E}_{y\sim\pi}[r - 1 - \log r] = 1 - 1 + \mathbb{E}_{y\sim\pi}\!\left[\log\frac{\pi}{\pi_{\text{ref}}}\right] = D_{\mathrm{KL}}(\pi \| \pi_{\text{ref}}).
     $$
   另外，$r-1$ 与 $-\log r$ 在 $r \approx 1$ 附近一阶项完全反号相消（泰勒展开 $\hat{D}_{k3}(1+\delta) = \frac{1}{2}\delta^2 + O(\delta^3)$），直接把一阶随机波动方差吃了个干净！

---

## 4．从 Bellman 压缩到 Performance Difference Lemma（PDL）

单步做完了，现在把时间轴拉长成多轮序贯决策（比如多轮工具调用、多步临床问诊）。考虑无限期折扣马尔可夫决策过程（MDP）$(\mathcal{S}, \mathcal{A}, P, r, \gamma)$，其中折扣因子 $\gamma \in [0, 1)$。给定策略 $\pi(a \mid s)$：

- **状态价值函数**：$V^\pi(s) = \mathbb{E}_\pi\left[\sum_{t=0}^\infty \gamma^t r(s_t, a_t) \;\middle|\; s_0 = s\right]$；
- **动作价值函数**：$Q^\pi(s, a) = r(s, a) + \gamma\,\mathbb{E}_{s' \sim P(\cdot\mid s,a)}[V^\pi(s')]$；
- **优势函数**：$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$，直接注意到一个恒等式：$\mathbb{E}_{a \sim \pi(\cdot\mid s)}[A^\pi(s, a)] = V^\pi(s) - V^\pi(s) = 0$；
- **折扣状态访问分布**：从初态分布 $\mu$（或单点 $s_0$）出发，
  $$
  d^\pi(s) = (1 - \gamma)\sum_{t=0}^\infty \gamma^t P^\pi(s_t = s).
  $$
  检验一下归一化：$\sum_s d^\pi(s) = (1-\gamma)\sum_{t=0}^\infty \gamma^t \cdot 1 = (1-\gamma)\cdot\frac{1}{1-\gamma} = 1$，它是一个如假包换的概率分布。

### 衔接泛函分析：3 行证明 Bellman 算子是压缩映射

在 [泛函分析 04 · Banach 空间与压缩映射](/posts/%E6%95%B0%E5%AD%A6/%E6%B3%9B%E5%87%BD%E5%88%86%E6%9E%90/04-Banach-%E7%A9%BA%E9%97%B4%E4%B8%8E%E5%8E%8B%E7%BC%A9%E6%98%A0%E5%B0%84/) 里学过，完备赋范空间上的严格压缩映射必有唯一不动点，且反复迭代几何收敛。

把 Bellman 期望算子 $\mathcal{T}^\pi$ 定义在配有无穷范数 $\|V\|_\infty = \sup_s |V(s)|$ 的有界函数空间 $\ell^\infty(\mathcal{S})$ 上：

$$
(\mathcal{T}^\pi V)(s) = \mathbb{E}_{a \sim \pi(\cdot\mid s)}\Big[r(s, a) + \gamma\,\mathbb{E}_{s'\sim P(\cdot\mid s,a)}[V(s')]\Big].
$$

任取两个价值估计 $V_1, V_2 \in \ell^\infty(\mathcal{S})$，做差时即时奖励 $r(s, a)$ 直接抵消：

$$
\begin{aligned}
|(\mathcal{T}^\pi V_1)(s) - (\mathcal{T}^\pi V_2)(s)|
&= \gamma \left|\mathbb{E}_{a\sim\pi,\, s'\sim P}[V_1(s') - V_2(s')]\right| \\
&\le \gamma\, \mathbb{E}_{a\sim\pi,\, s'\sim P}\big[|V_1(s') - V_2(s')|\big] \\
&\le \gamma \|V_1 - V_2\|_\infty.
\end{aligned}
$$

对左边取 $\sup_s$，立得 $\|\mathcal{T}^\pi V_1 - \mathcal{T}^\pi V_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$。因为 $\gamma < 1$，$\mathcal{T}^\pi$ 就是完备空间 $(\ell^\infty(\mathcal{S}), \|\cdot\|_\infty)$ 上的 **$\gamma$-压缩映射**——因此真实价值函数 $V^\pi$ 作为不动点 $\mathcal{T}^\pi V^\pi = V^\pi$ 唯一存在，且策略评估每次迭代至少把误差缩小为 $\gamma$ 倍！

### 一步步推导 Performance Difference Lemma（PDL）

现在问一个策略改进最核心的问题：把旧策略 $\pi$ 换成新策略 $\pi'$ 后，总期望回报到底涨了多少？**Performance Difference Lemma（Kakade & Langford, 2002）** 给出了一个**没有任何近似的精确恒等式**：

$$
\boxed{
V^{\pi'}(s_0) - V^\pi(s_0) = \frac{1}{1-\gamma}\,\mathbb{E}_{s \sim d^{\pi'}}\,\mathbb{E}_{a \sim \pi'(\cdot\mid s)}\big[A^\pi(s, a)\big].
}
$$

**一步步展开（核心技巧就是伸缩求和 Telescoping Sum）：**

1. 按定义把 $V^{\pi'}(s_0)$ 写成新策略 $\pi'$ 轨迹 $\tau = (s_0, a_0, s_1, a_1, \dots)$ 上的折扣求和期望，在求和内部同时加上再减去一个 $-V^\pi(s_0)$：
   $$
   V^{\pi'}(s_0) - V^\pi(s_0) = \mathbb{E}_{\tau \sim \pi'}\left[\sum_{t=0}^\infty \gamma^t r(s_t, a_t) - V^\pi(s_0)\right].
   $$
2. 施展伸缩求和魔法：注意只要 $V^\pi$ 有界且 $\gamma \in [0, 1)$，把 $\sum_{t=0}^\infty \gamma^t \big[\gamma V^\pi(s_{t+1}) - V^\pi(s_t)\big]$ 拆开写：
   $$
   \big[\gamma V^\pi(s_1) - V^\pi(s_0)\big] + \big[\gamma^2 V^\pi(s_2) - \gamma V^\pi(s_1)\big] + \big[\gamma^3 V^\pi(s_3) - \gamma^2 V^\pi(s_2)\big] + \cdots = -V^\pi(s_0)!
   $$
   把这串等价的 $-V^\pi(s_0)$ 塞回第 1 步的括号里并入 $\sum_{t=0}^\infty \gamma^t$：
   $$
   V^{\pi'}(s_0) - V^\pi(s_0) = \mathbb{E}_{\tau \sim \pi'}\left[\sum_{t=0}^\infty \gamma^t \Big(r(s_t, a_t) + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)\Big)\right].
   $$
3. 对每一项条件在 $(s_t, a_t)$ 上套用**全期望公式**：因为 $s_{t+1} \sim P(\cdot \mid s_t, a_t)$，所以
   $$
   \mathbb{E}\big[r(s_t, a_t) + \gamma V^\pi(s_{t+1}) - V^\pi(s_t) \;\big|\; s_t, a_t\big] = Q^\pi(s_t, a_t) - V^\pi(s_t) = A^\pi(s_t, a_t).
   $$
   代回去得：
   $$
   V^{\pi'}(s_0) - V^\pi(s_0) = \sum_{t=0}^\infty \gamma^t\, \mathbb{E}_{s_t \sim P^{\pi'}_t,\, a_t \sim \pi'(\cdot\mid s_t)}\big[A^\pi(s_t, a_t)\big].
   $$
4. 最后乘上再除以 $(1-\gamma)$，并把折扣访问分布 $d^{\pi'}(s) = (1-\gamma)\sum_{t=0}^\infty \gamma^t P^{\pi'}(s_t = s)$ 归拢到一起：
   $$
   V^{\pi'}(s_0) - V^\pi(s_0) = \frac{1}{1-\gamma} \sum_{s \in \mathcal{S}} \underbrace{\left((1-\gamma)\sum_{t=0}^\infty \gamma^t P^{\pi'}(s_t = s)\right)}_{= d^{\pi'}(s)} \mathbb{E}_{a \sim \pi'(\cdot\mid s)}\big[A^\pi(s, a)\big]
   = \frac{1}{1-\gamma}\,\mathbb{E}_{s \sim d^{\pi'}}\,\mathbb{E}_{a \sim \pi'(\cdot\mid s)}\big[A^\pi(s, a)\big]. \quad \square
   $$

### 手算一个小例子验证 PDL：两边精确相等

设计一个极简 2 状态 MDP（$\gamma = 0.5$，初态 $s_0$）：
- 在 $s_0$ 有两个确定性动作：$a_1$ 留在 $s_0$、拿奖励 $0$；$a_2$ 跳去吸收态 $s_1$、拿奖励 $1$。
- 在 $s_1$ 无论干啥都留在 $s_1$、拿奖励 $0$（故对任何策略 $V(s_1) = 0$）。

比较两个策略：旧策略 $\pi$ 在 $s_0$ 对 $(a_1, a_2)$ 概率为 $(0.5, 0.5)$；新策略 $\pi'$ 为 $(0.2, 0.8)$。

**算 法 1（直接解 Bellman 方程算 $V^{\pi'}(s_0) - V^\pi(s_0)$）：**
- 对 $\pi$：$V^\pi(s_0) = 0.5(0 + 0.5 V^\pi(s_0)) + 0.5(1 + 0) = 0.25 V^\pi(s_0) + 0.5 \implies 0.75 V^\pi(s_0) = 0.5 \implies V^\pi(s_0) = \frac{2}{3}$。
- 对 $\pi'$：$V^{\pi'}(s_0) = 0.2(0 + 0.5 V^{\pi'}(s_0)) + 0.8(1 + 0) = 0.1 V^{\pi'}(s_0) + 0.8 \implies 0.9 V^{\pi'}(s_0) = 0.8 \implies V^{\pi'}(s_0) = \frac{8}{9}$。
- **直接差值**：$V^{\pi'}(s_0) - V^\pi(s_0) = \frac{8}{9} - \frac{2}{3} = \mathbf{\frac{2}{9}}$。

**算 法 2（直接套 PDL 右边）：**
- 先算旧策略在 $s_0$ 的优势：$Q^\pi(s_0, a_1) = 0 + 0.5 \cdot \frac{2}{3} = \frac{1}{3}$，故 $A^\pi(s_0, a_1) = \frac{1}{3} - \frac{2}{3} = -\frac{1}{3}$；$Q^\pi(s_0, a_2) = 1$，故 $A^\pi(s_0, a_2) = 1 - \frac{2}{3} = +\frac{1}{3}$。（在 $s_1$ 上所有优势全为 $0$。）
- 再算新策略 $\pi'$ 在 $s_0$ 上的折扣访问概率 $d^{\pi'}(s_0)$：$t=0$ 时以概率 $1$ 在 $s_0$，$t=1$ 时留在 $s_0$ 概率 $0.2$，$t=2$ 时 $0.2^2$……因此
  $$
  d^{\pi'}(s_0) = (1 - 0.5) \sum_{t=0}^\infty (0.5 \times 0.2)^t = 0.5 \times \frac{1}{1 - 0.1} = \frac{5}{9}.
  $$
- 在 $s_0$ 上按新策略算期望优势：$\mathbb{E}_{a\sim\pi'(\cdot\mid s_0)}[A^\pi(s_0, a)] = 0.2\left(-\frac{1}{3}\right) + 0.8\left(+\frac{1}{3}\right) = \frac{0.6}{3} = \frac{1}{5}$。
- 最后代入 PDL：
  $$
  \frac{1}{1 - 0.5} \cdot d^{\pi'}(s_0) \cdot \mathbb{E}_{a\sim\pi'}[A^\pi(s_0, a)] = 2 \times \frac{5}{9} \times \frac{1}{5} = \mathbf{\frac{2}{9}}!
  $$

一分不差。

### PDL 一口气给出的两大洞察

1. **一句话推完 Policy Gradient Theorem**：
   把 $\pi'$ 取成参数化策略 $\pi_\theta$，在 $\theta = \theta_0$（即 $\pi_\theta = \pi$）处对 PDL 两边同时关于 $\theta$ 求梯度。右边是个乘积 $\frac{1}{1-\gamma}\sum_s d^{\pi_\theta}(s)\, \bar{A}(\theta, s)$，其中 $\bar{A}(\theta, s) = \sum_a \pi_\theta(a\mid s) A^{\pi_0}(s, a)$。
   按乘积求导法则展开，会冒出对状态分布 $d^{\pi_\theta}(s)$ 求导的一项 $\sum_s (\nabla_\theta d^{\pi_\theta}(s))\big|_{\theta_0}\, \bar{A}(\theta_0, s)$——**但 $\bar{A}(\theta_0, s) = \mathbb{E}_{a\sim\pi_0}[A^{\pi_0}(s, a)] \equiv 0$ 处处等于零！**
   所以对不可微的环境访问分布求导那一项整项灰飞烟灭，只剩对策略本身求导的一项：
   $$
   \nabla_\theta V^{\pi_\theta}(s_0)\big|_{\theta=\theta_0}
   = \frac{1}{1-\gamma}\,\mathbb{E}_{s \sim d^{\pi_0}}\,\mathbb{E}_{a \sim \pi_0(\cdot\mid s)}\big[\nabla_\theta \log \pi_\theta(a\mid s)\, A^{\pi_0}(s, a)\big].
   $$
2. **分布偏移警示（为什么 TRPO/PPO 与 Harness–Agent 联合进化不能步子扯太大）**：
   注意 PDL 右边期待里的分布是**新策略的访问分布 $d^{\pi'}$**，而不是手里已有的旧数据分布 $d^\pi$。当我们只能在旧分布 $d^\pi$ 上优化代理目标 $L_\pi(\pi') = V^\pi(s_0) + \frac{1}{1-\gamma}\mathbb{E}_{s\sim d^\pi}\mathbb{E}_{a\sim\pi'}[A^\pi(s,a)]$ 时，新旧访问分布的偏差 $|d^{\pi'} - d^\pi|_1$ 会放大出 $O\!\left(\frac{\gamma \epsilon}{(1-\gamma)^2}\right)$ 的二次方落差。只要 Harness 或参数权重一步改得太猛，旧轨迹上的分数看着全涨，真上新轨迹一跑反而掉点——这也解释了为什么无论 PPO 的近端裁剪，还是“脚手架改写 + 权重强化”的双循环交替，都必须死死管住新旧策略之间的分布偏移。

---

## 5．概念自测题

**题一（Bregman 散度与三点恒等式核验）：** 考虑一维空间上的生成函数 $\phi(x) = -\log x$（$x > 0$）。请推导出它对应的 Bregman 散度 $D_\phi(p \| q)$（即信号处理里常用的 **Itakura–Saito 散度**），并手算当 $x=4, y=2, z=1$ 时三点恒等式两边的值，验证它们精确相等。

**题二（单纯形上的镜像下降）：** 某 3 动作策略当前为 $p_t = (0.2, 0.5, 0.3)$，本轮收到的损失梯度为 $g_t = (-2, 0, +1)$，学习率 $\eta = \log 2 \approx 0.6931$。请用负熵镜像下降（Hedge）闭式公式手算更新后的策略 $p_{t+1}$（写出精确分数值即可）。

**题三（KL 正则闭式解与 $\beta$ 的作用）：** 对输入 $x$ 有三个候选回答，参考策略先验 $\pi_{\text{ref}} = (0.5, 0.25, 0.25)$，对应奖励为 $r = (0, 2, 0)$。当正则系数 $\beta = 1$ 时，请手算最优策略 $\pi^*(y\mid x)$ 及最大目标值 $J(\pi^*) = \beta \log Z(x)$（可用 $e^2 \approx 7.389$）。如果把 $\beta$ 调大到 $\beta = 100$，直觉上 $\pi^*$ 和 $J(\pi^*)$ 会发生什么变化？

**题四（Schulman `k3` 估计量的稳定性）：** 分别计算比值 $r = \pi_{\text{ref}}/\pi$ 在 $r = 0.5$ 和 $r = 2.0$ 处，原始无偏估计量 $k_1(r) = -\log r$ 与 $\hat{D}_{k3}(r) = r - 1 - \log r$ 的数值。用这两组数字说明为什么在样本很少时 `k3` 比 `k1` 更稳。

**题五（PDL 与单步优势提升的陷阱）：** 某多步推理任务中，一位同学对策略 $\pi$ 做了一次局部修改得到 $\pi'$，发现在**旧策略经常经过的状态**上 $\mathbb{E}_{a\sim\pi'}[A^\pi(s,a)] > 0$。请问这能保证 $V^{\pi'}(s_0) > V^\pi(s_0)$ 吗？如果改成“在**所有**状态 $s \in \mathcal{S}$ 上都满足 $\mathbb{E}_{a\sim\pi'(\cdot\mid s)}[A^\pi(s,a)] > 0$”呢？请直接用 PDL 回答。

### 参考答案与解题过程

#### 题一解答

先求一阶导：$\phi'(q) = -\frac{1}{q}$。代入 Bregman 散度定义：

$$
D_\phi(p \| q) = -\log p - (-\log q) - \left(-\frac{1}{q}\right)(p - q) = \frac{p}{q} - \log\frac{p}{q} - 1.
$$

（注：把这里的 $p/q$ 换个字母叫 $r$，它居然和 Schulman `k3` 估计量 $\hat{D}_{k3}(r) = r - 1 - \log r$ 长得一模一样！这也从一个侧面解释了为什么 `k3` 严格非负。）

代入 $x=4, y=2, z=1$ 验证三点恒等式：
- 左边：$(\phi'(2) - \phi'(1))(4 - 2) = \left(-\frac{1}{2} - (-1)\right) \times 2 = \frac{1}{2} \times 2 = \mathbf{1}$；
- 右边三项分别为：
  - $D_\phi(4\|1) = \frac{4}{1} - \log 4 - 1 = 3 - \log 4$；
  - $D_\phi(4\|2) = \frac{4}{2} - \log 2 - 1 = 1 - \log 2$；
  - $D_\phi(2\|1) = \frac{2}{1} - \log 2 - 1 = 1 - \log 2$；
- 相减：$D_\phi(4\|1) - D_\phi(4\|2) - D_\phi(2\|1) = (3 - \log 4) - (1 - \log 2) - (1 - \log 2) = 1 - (\log 4 - 2\log 2) = \mathbf{1}$。两边精确相等。

#### 题二解答

因为 $\eta = \log 2$，所以 $e^{-\eta g_t(a)} = 2^{-g_t(a)}$：
- 动作 1：$0.2 \times 2^{-(-2)} = 0.2 \times 4 = 0.8$；
- 动作 2：$0.5 \times 2^0 = 0.5$；
- 动作 3：$0.3 \times 2^{-1} = 0.15$。

归一化分母为 $Z = 0.8 + 0.5 + 0.15 = 1.45$。因此：

$$
p_{t+1} = \left(\frac{0.8}{1.45},\; \frac{0.5}{1.45},\; \frac{0.15}{1.45}\right) = \left(\frac{16}{29},\; \frac{10}{29},\; \frac{3}{29}\right) \approx (0.552,\, 0.345,\, 0.103).
$$

#### 题三解答

当 $\beta = 1$ 时，计算各候选的未归一化权重 $\pi_{\text{ref}}(y) e^{r(y)}$：
- 候选 1：$0.5 \times e^0 = 0.5$；
- 候选 2：$0.25 \times e^2 \approx 0.25 \times 7.389 = 1.8473$；
- 候选 3：$0.25 \times e^0 = 0.25$。

配分函数 $Z(x) = 0.5 + 1.8473 + 0.25 = 2.5973$。最优策略为：

$$
\pi^* = \left(\frac{0.5}{2.5973},\; \frac{1.8473}{2.5973},\; \frac{0.25}{2.5973}\right) \approx (0.193,\, 0.711,\, 0.096).
$$

最大目标值为 $J(\pi^*) = 1 \cdot \log Z(x) = \log(2.5973) \approx \mathbf{0.954}$。（对比：什么都不改直接用 $\pi_{\text{ref}}$ 的收益只有 $0.25 \times 2 = 0.500$。）

如果把 $\beta$ 调大到 $100$，KL 惩罚变得极重，$\pi^*$ 会被拉回非常接近 $\pi_{\text{ref}} = (0.5, 0.25, 0.25)$，而 $J(\pi^*) \approx \mathbb{E}_{\pi_{\text{ref}}}[r] = 0.50$。

#### 题四解答

直接代入计算（取自然对数 $\log 2 \approx 0.6931$）：
- 当 $r = 0.5$ 时：$k_1(0.5) = -\log 0.5 = +0.6931$；$\hat{D}_{k3}(0.5) = 0.5 - 1 + 0.6931 = \mathbf{+0.1931}$。
- 当 $r = 2.0$ 时：$k_1(2.0) = -\log 2 = \mathbf{-0.6931}$（跑出了无意义的负 KL！）；$\hat{D}_{k3}(2.0) = 2 - 1 - 0.6931 = \mathbf{+0.3069}$。

可以看到：`k1` 在两个方向上分别给出 $+0.6931$ 和 $-0.6931$ 的剧烈正负震荡（全靠正负大数相消才能凑出真 KL）；而 `k3` 两条轨迹都温和地落在 $+0.19$ 到 $+0.31$ 的非负区间内，在期望严格不变的前提下大幅压低了单样本估计方差。

#### 题五解答

1. **只在“旧策略常去的状态”上优势为正，不能保证总回报一定上升。** 由 PDL，真正决定 $V^{\pi'}(s_0) - V^\pi(s_0)$ 的是**新策略的访问分布 $d^{\pi'}$** 而不是旧策略的 $d^\pi$。万一修改后的 $\pi'$ 把轨迹带去了旧策略很少踩到的新状态（$d^{\pi'}(s)$ 变大），而那些新状态上 $\mathbb{E}_{a\sim\pi'}[A^\pi(s,a)] < 0$，加权求和照样可能是负的。
2. **如果对“所有”状态 $s \in \mathcal{S}$ 都严格成立 $\mathbb{E}_{a\sim\pi'(\cdot\mid s)}[A^\pi(s,a)] > 0$，则绝对保证 $V^{\pi'}(s_0) > V^\pi(s_0)$！** 因为无论新分布 $d^{\pi'}(s)$ 怎么偏移，它毕竟是一组非负且和为 $1$ 的概率权重——全正的数按任何概率分布加权平均，结果必然严格为正。

---

[数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [本课程目录](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [下一章 →](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/02-%E7%AD%96%E7%95%A5%E6%A2%AF%E5%BA%A6%E3%80%81%E9%87%8D%E8%A6%81%E6%80%A7%E9%87%87%E6%A0%B7%E4%B8%8E%E6%8E%A7%E5%88%B6%E5%8F%98%E9%87%8F%E6%96%B9%E5%B7%AE%E7%BC%A9%E5%87%8F/)
