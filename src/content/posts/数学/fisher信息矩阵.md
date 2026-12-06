---
title: fisher信息矩阵
description: 从参数空间与概率流形的几何差异出发，一步步推导得分函数、Fisher 信息矩阵、KL 散度二阶展开、自然梯度（TRPO/PPO/K-FAC）、Cramér-Rao 下界，以及真 Fisher 与经验 Fisher 的深度学习陷阱与 EWC 持续学习。
image: ""
published: 2025-08-18
tags:
  - 数学
category: 数学
draft: false
---

## 为什么不能只在“参数空间”里量距离？

机器学习中，我们常常构造一个参数化概率模型 $p(x \mid \theta)$，通过优化目标函数 $\mathcal{L}(\theta)$ 来寻找最优参数。普通梯度下降的更新步写成：

$$
\theta_{k+1} = \theta_k - \alpha \nabla_\theta \mathcal{L}(\theta_k).
$$

这背后藏着一个隐含假设：**参数空间是平直的欧氏空间**，每个方向上的单位步长 $\|\delta\|_2$ 造成的“模型变化”是等价的。但现实往往并非如此——我们真正关心的是**模型输出的概率分布 $p(x \mid \theta)$ 变了多少**，而不是坐标数字 $\theta$ 变了多少：

1. **同一参数步长，分布变化天差地别**：考虑一维正态分布 $\mathcal{N}(\mu, \sigma^2)$。若 $\sigma = 10$，把 $\mu$ 移动 $0.1$，两个分布几乎完全重合；若 $\sigma = 0.01$，同样把 $\mu$ 移动 $0.1$，两个分布已经偏离了 $10$ 个标准差，几乎毫无交集。
2. **坐标重参数化不改变分布，却会扭曲欧氏梯度**：如果我们仅仅把参数写成 $\tilde{\theta} = 100\theta$，模型表达的概率分布族完全没变，但普通梯度下降的步长与方向相对几何却被强行拉伸了。

因此，我们需要区分两个空间：
- **参数空间（Parameter Space）**：参数向量 $\theta \in \mathbb{R}^m$ 所在的坐标空间；
- **分布流形（Statistical Manifold）**：所有概率分布 $\{p(x \mid \theta)\}$ 构成的几何流形，上面更自然的“差异尺子”是 **KL 散度** $D_{\mathrm{KL}}(p_\theta \| p_{\theta+\delta})$。

**Fisher 信息矩阵（Fisher Information Matrix, FIM）** 正是连接这两个空间的桥梁：它既是极大似然估计中衡量参数不确定性的核心量，也是分布流形在 KL 散度下的局部曲率度量张量。

---

## 1. 得分函数（Score Function）及其零期望性质

给定数据集 $\mathcal{X} = \{x_1, x_2, \dots, x_n\}$，假设样本独立同分布地采样自 $p(x \mid \theta)$，其中参数向量为 $\theta = [\theta_1, \theta_2, \dots, \theta_m]^T \in \mathbb{R}^m$。对数似然函数定义为：

$$
L(X \mid \theta) = \sum_{i=1}^{n} \log p(x_i \mid \theta).
$$

极大似然估计（MLE）寻找使对数似然最大的参数 $\hat{\theta} = \arg\max_\theta L(X \mid \theta)$。在内点极值处梯度为零：

$$
\nabla_\theta L(X \mid \theta)\big|_{\theta=\hat{\theta}} = \sum_{i=1}^{n} \nabla_\theta \log p(x_i \mid \theta)\big|_{\theta=\hat{\theta}} = \mathbf{0}.
$$

把单个样本的对数似然关于参数 $\theta$ 的梯度单独拎出来，就得到**得分函数（score function）**：

$$
\boxed{
s(x \mid \theta) = \nabla_\theta \log p(x \mid \theta) \in \mathbb{R}^m.
}
$$

> [!IMPORTANT]
> 名字虽叫 score，但求导的对象是**模型参数 $\theta$**（区别于扩散模型里对样本 $x$ 求导的 $\nabla_x \log p(x)$）。它衡量的是：当参数 $\theta$ 微小扰动时，样本 $x$ 的对数似然有多敏感。

在真实分布 $x \sim p(x \mid \theta)$ 下，得分函数有一条极其关键的性质——**期望恒为零**：

$$
\mathbb{E}_{x \sim p(x \mid \theta)}[s(x \mid \theta)] = \mathbf{0}.
$$

**证明（正则条件与积分号下求导）：**

假设模型满足标准正则性条件：概率分布的支撑集 $\mathrm{supp}(p_\theta)$ 不依赖于 $\theta$，且 $p(x \mid \theta)$ 关于 $\theta$ 可微并满足控制收敛条件，从而允许梯度算子 $\nabla_\theta$ 与积分 $\int \cdot\,dx$ 交换顺序（离散情形同理为求导与有限/绝对收敛级数交换）。直接展开期望：

$$
\begin{aligned}
\mathbb{E}_{x \sim p(x \mid \theta)}[s(x \mid \theta)]
&= \int p(x \mid \theta)\, \nabla_\theta \log p(x \mid \theta)\, dx \\
&= \int p(x \mid \theta) \frac{\nabla_\theta p(x \mid \theta)}{p(x \mid \theta)}\, dx \\
&= \int \nabla_\theta p(x \mid \theta)\, dx \\
&= \nabla_\theta \int p(x \mid \theta)\, dx \\
&= \nabla_\theta 1 = \mathbf{0}. \qquad \square
\end{aligned}
$$

直觉上，既然 $\theta$ 就是数据生成分布的真实参数，那么平均来看模型在各个参数方向上都处于“受力平衡”的驻点位置，没有系统性的漂移趋势。

---

## 2. Fisher 信息矩阵的定义与海森等价定理

既然 $s(x \mid \theta)$ 的均值为 $\mathbf{0}$，想刻画随机样本导致的得分波动有多剧烈（即对 $\theta$ 的信息量有多大），最自然的就是看它的**协方差矩阵**。这正是 **Fisher 信息矩阵 $F(\theta)$** 的定义：

$$
\boxed{
F(\theta) = \mathrm{Cov}_{x \sim p(x|\theta)}\big(s(x \mid \theta)\big) = \mathbb{E}_{x \sim p(x|\theta)}\left[\nabla_\theta \log p(x \mid \theta)\, \nabla_\theta \log p(x \mid \theta)^T\right] \in \mathbb{R}^{m \times m}.
}
$$

由外积期望的结构立即可知：对任意向量 $v \in \mathbb{R}^m$，

$$
v^T F(\theta) v = \mathbb{E}_{p_\theta}\big[(v^T s(x \mid \theta))^2\big] \ge 0,
$$

因此 $F(\theta)$ 恒为**对称半正定矩阵**。直觉上，如果某个方向上的得分方差很大，说明样本 $x$ 的微小分布变化会对该方向参数给出很强的信号，即该参数被数据“锁定”得更紧、信息更充足。

### 关键恒等式：$F(\theta) = -\mathbb{E}_{p_\theta}[\mathbf{H}_{\log p}]$

在标准二阶正则条件下，Fisher 信息矩阵不仅等于得分的外积期望，还严格等于**对数似然海森矩阵期望的负值**：

$$
\boxed{
F(\theta) = -\mathbb{E}_{x \sim p(x|\theta)}\left[\mathbf{H}_{\log p(x|\theta)}\right], \qquad \big(\mathbf{H}_{\log p}\big)_{jk} = \frac{\partial^2 \log p(x \mid \theta)}{\partial \theta_j \partial \theta_k}.
}
$$

**证明：**

假设 $p(x \mid \theta)$ 关于 $\theta$ 二阶连续可微，支撑集不依赖 $\theta$，且一阶、二阶偏导均可在积分号下求导（控制收敛定理保证 $\int \mathbf{H}_{p(x|\theta)}\,dx = \mathbf{H}_{\int p(x|\theta)\,dx}$）。

先计算 $\log p(x \mid \theta)$ 的 $(j, k)$ 二阶偏导数（用简写 $p = p(x \mid \theta)$）：

$$
\begin{aligned}
\frac{\partial^2 \log p}{\partial \theta_j \partial \theta_k}
&= \frac{\partial}{\partial \theta_j}\left(\frac{1}{p}\frac{\partial p}{\partial \theta_k}\right) \\
&= \frac{1}{p}\frac{\partial^2 p}{\partial \theta_j \partial \theta_k} - \frac{1}{p^2}\frac{\partial p}{\partial \theta_j}\frac{\partial p}{\partial \theta_k} \\
&= \frac{1}{p}\frac{\partial^2 p}{\partial \theta_j \partial \theta_k} - \left(\frac{\partial \log p}{\partial \theta_j}\right)\left(\frac{\partial \log p}{\partial \theta_k}\right).
\end{aligned}
$$

写成整个矩阵形式，即：

$$
\mathbf{H}_{\log p(x|\theta)} = \frac{\mathbf{H}_{p(x|\theta)}}{p(x \mid \theta)} - \nabla_\theta \log p(x \mid \theta)\, \nabla_\theta \log p(x \mid \theta)^T.
$$

两边关于 $x \sim p(x \mid \theta)$ 取期望：

$$
\begin{aligned}
\mathbb{E}_{p_\theta}\left[\mathbf{H}_{\log p(x|\theta)}\right]
&= \int \frac{\mathbf{H}_{p(x|\theta)}}{p(x \mid \theta)}\, p(x \mid \theta)\, dx - \mathbb{E}_{p_\theta}\left[\nabla_\theta \log p(x \mid \theta)\, \nabla_\theta \log p(x \mid \theta)^T\right] \\
&= \int \mathbf{H}_{p(x|\theta)}\, dx - F(\theta) \\
&= \mathbf{H}_{\int p(x|\theta)\, dx} - F(\theta) \\
&= \mathbf{H}_1 - F(\theta) = -F(\theta). \qquad \square
\end{aligned}
$$

> [!NOTE]
> 注意这里的正则条件不可省略：如果支撑集依赖 $\theta$（例如均匀分布 $\mathrm{Uniform}(0, \theta)$），边界项会产生额外贡献，积分与求导不能直接交换，上述恒等式也不再成立。

---

## 3. 手算实战：一维高斯分布的 $F(\mu, \sigma^2)$

以最常见的一维正态分布 $x \sim \mathcal{N}(\mu, \sigma^2)$ 为例，设参数向量为 $\theta = (\mu, v)^T$，其中方差记为 $v = \sigma^2 > 0$。写出单样本对数似然：

$$
\log p(x \mid \mu, v) = -\frac{1}{2}\log(2\pi) - \frac{1}{2}\log v - \frac{(x-\mu)^2}{2v}.
$$

**第一步：求一阶偏导（得分函数）**

$$
\frac{\partial \log p}{\partial \mu} = \frac{x - \mu}{v}, \qquad \frac{\partial \log p}{\partial v} = -\frac{1}{2v} + \frac{(x - \mu)^2}{2v^2}.
$$

顺手验证 $\mathbb{E}[s] = \mathbf{0}$：因为 $\mathbb{E}[x - \mu] = 0$ 且 $\mathbb{E}[(x-\mu)^2] = v$，两个分量期望确实都为 $0$。

**第二步：求二阶偏导（海森矩阵）**

$$
\frac{\partial^2 \log p}{\partial \mu^2} = -\frac{1}{v}, \qquad \frac{\partial^2 \log p}{\partial \mu \partial v} = -\frac{x-\mu}{v^2}, \qquad \frac{\partial^2 \log p}{\partial v^2} = \frac{1}{2v^2} - \frac{(x-\mu)^2}{v^3}.
$$

**第三步：取期望并加负号，得到 $F(\mu, \sigma^2)$**

再次代入 $\mathbb{E}[x - \mu] = 0$ 与 $\mathbb{E}[(x - \mu)^2] = v = \sigma^2$：

$$
\begin{aligned}
F_{\mu\mu} &= -\mathbb{E}\left[-\frac{1}{v}\right] = \frac{1}{v} = \frac{1}{\sigma^2}, \\
F_{\mu v} &= -\mathbb{E}\left[-\frac{x-\mu}{v^2}\right] = 0, \\
F_{vv} &= -\mathbb{E}\left[\frac{1}{2v^2} - \frac{(x-\mu)^2}{v^3}\right] = -\left(\frac{1}{2v^2} - \frac{v}{v^3}\right) = \frac{1}{2v^2} = \frac{1}{2\sigma^4}.
\end{aligned}
$$

于是得到解析结果：

$$
\boxed{
F(\mu, \sigma^2) =
\begin{bmatrix}
\dfrac{1}{\sigma^2} & 0 \\
0 & \dfrac{1}{2\sigma^4}
\end{bmatrix}.
}
$$

**交叉验证（用 $\mathbb{E}[s s^T]$ 直接算）：**
- $\mathbb{E}[s_\mu^2] = \frac{\mathbb{E}[(x-\mu)^2]}{v^2} = \frac{1}{v} = \frac{1}{\sigma^2}$；
- $\mathbb{E}[s_\mu s_v] = 0$（高斯分布的三阶中心矩 $\mathbb{E}[(x-\mu)^3] = 0$）；
- $\mathbb{E}[s_v^2] = \frac{1}{4v^2}\mathbb{E}\!\left[\left(\frac{(x-\mu)^2}{v} - 1\right)^2\right] = \frac{1}{4v^2}\mathrm{Var}(\chi_1^2) = \frac{2}{4v^2} = \frac{1}{2\sigma^4}$。

两个定义完全一致！这一结果也完美印证了开头的直觉：均值的 Fisher 信息是 $1/\sigma^2$——方差 $\sigma^2$ 越小，同样挪动 $\Delta\mu$ 带来的分布变化越剧烈，信息量越大。若改用标准差 $\sigma$ 参数化 $(\mu, \sigma)$，由链式法则 $\frac{\partial v}{\partial \sigma} = 2\sigma$，立即得到 $F_{\sigma\sigma} = (2\sigma)^2 \cdot \frac{1}{2\sigma^4} = \frac{2}{\sigma^2}$。

---

## 4. KL 散度的二阶泰勒展开：Fisher 矩阵就是流形度规

回到最初的问题：参数从 $\theta$ 扰动到 $\theta + \delta$（$\|\delta\|$ 很小），分布到底变了多少？用 KL 散度来度量：

$$
D_{\mathrm{KL}}\big(p_\theta \,\|\, p_{\theta+\delta}\big) = \int p(x \mid \theta) \log \frac{p(x \mid \theta)}{p(x \mid \theta+\delta)}\, dx = \mathbb{E}_{x \sim p_\theta}\big[\log p(x \mid \theta) - \log p(x \mid \theta+\delta)\big].
$$

固定 $x$，把 $\log p(x \mid \theta + \delta)$ 在 $\delta = \mathbf{0}$ 处做二阶泰勒展开：

$$
\log p(x \mid \theta + \delta) = \log p(x \mid \theta) + \nabla_\theta \log p(x \mid \theta)^T \delta + \frac{1}{2}\delta^T \mathbf{H}_{\log p(x|\theta)}\, \delta + O(\|\delta\|^3).
$$

将其代入 $D_{\mathrm{KL}}(p_\theta \| p_{\theta+\delta})$ 并逐项取期望 $\mathbb{E}_{x \sim p_\theta}[\cdot]$：

$$
\begin{aligned}
D_{\mathrm{KL}}\big(p_\theta \,\|\, p_{\theta+\delta}\big)
&= -\mathbb{E}_{p_\theta}\left[\nabla_\theta \log p(x \mid \theta)\right]^T \delta - \frac{1}{2}\delta^T \mathbb{E}_{p_\theta}\left[\mathbf{H}_{\log p(x|\theta)}\right] \delta + O(\|\delta\|^3) \\
&= -\underbrace{\mathbf{0}^T \delta}_{=0\text{（得分零期望）}} + \frac{1}{2}\delta^T \underbrace{\Big(-\mathbb{E}_{p_\theta}\left[\mathbf{H}_{\log p(x|\theta)}\right]\Big)}_{= F(\theta)} \delta + O(\|\delta\|^3) \\
&= \frac{1}{2}\delta^T F(\theta)\, \delta + O(\|\delta\|^3).
\end{aligned}
$$

于是得到信息几何中最核心的局部公式：

$$
\boxed{
D_{\mathrm{KL}}\big(p_\theta \,\|\, p_{\theta+\delta}\big) = \frac{1}{2}\delta^T F(\theta)\, \delta + O(\|\delta\|^3).
}
$$

**意义：** 在分布空间里，衡量无穷小移动 $\delta$ 引起的分布距离（KL 散度），就是以 $F(\theta)$ 为度规张量（Fisher-Rao 度规）的二次型！这也是 $D_{\mathrm{KL}}(p_\theta \| p_{\theta+\delta})$ 与 $D_{\mathrm{KL}}(p_{\theta+\delta} \| p_\theta)$ 在二阶精度下恰好相等的原因——非对称性只出现在三阶及更高阶项中。

---

## 5. 自然梯度、TRPO/PPO 信赖域与 K-FAC

### 5.1 从信赖域导出自然梯度

既然欧氏距离 $\|\delta\|_2^2$ 量错了分布变化的尺度，那就在**保持分布变化不超过 $\epsilon$** 的前提下，寻找使损失下降最快的参数步长 $\delta$：

$$
\min_{\delta} \; \mathcal{L}(\theta) + \nabla_\theta \mathcal{L}(\theta)^T \delta \qquad \text{s.t.} \quad D_{\mathrm{KL}}\big(p_\theta \,\|\, p_{\theta+\delta}\big) \approx \frac{1}{2}\delta^T F(\theta)\, \delta \le \epsilon.
$$

构造拉格朗日函数（乘子 $\lambda > 0$）：

$$
\mathcal{J}(\delta, \lambda) = \nabla_\theta \mathcal{L}(\theta)^T \delta + \lambda \left(\frac{1}{2}\delta^T F(\theta)\delta - \epsilon\right).
$$

对 $\delta$ 求导并令其为零：

$$
\nabla_\theta \mathcal{L}(\theta) + \lambda F(\theta)\, \delta = \mathbf{0} \implies \delta = -\frac{1}{\lambda} F(\theta)^{-1} \nabla_\theta \mathcal{L}(\theta).
$$

记学习率 $\eta = 1/\lambda$，便得到了 Amari（1998）提出的**自然梯度（Natural Gradient）**：

$$
\boxed{
\tilde{\nabla}_\theta \mathcal{L}(\theta) = F(\theta)^{-1} \nabla_\theta \mathcal{L}(\theta), \qquad \theta_{k+1} = \theta_k - \eta F(\theta_k)^{-1} \nabla_\theta \mathcal{L}(\theta_k).
}
$$

自然梯度的核心美德在于**重参数化不变性**（一阶意义下）：无论你给参数换一套什么可逆光滑坐标 $\theta = \phi(\xi)$，分布流形上的最速下降方向不会改变。

### 5.2 在强化学习 TRPO 与 PPO 中的落地

在策略梯度（如 REINFORCE）中，策略 $\pi_\theta(a \mid s)$ 对参数的敏感度极不均匀，普通梯度步长稍大就可能导致策略突然崩塌。

- **TRPO（Trust Region Policy Optimization）**：直接求解上述 KL 约束优化问题 $\max_\delta g^T \delta \;\text{s.t.}\; \frac{1}{2}\delta^T F \delta \le \epsilon$。为了避免显式构造和求逆 $m \times m$ 矩阵 $F$，TRPO 用 Hessian-free 的**共轭梯度法（Conjugate Gradient）**只计算矩阵向量乘积 $Fv$ 来近似求解 $F^{-1}g$，再配合线性搜索检验真实 KL 散度与目标收益。
- **PPO（Proximal Policy Optimization）**：由于共轭梯度+二阶 Fisher 向量积计算开销大，PPO 改用一阶裁剪代理目标（clipped surrogate objective）或自适应 KL 惩罚项，用轻量级的纯一阶优化近似实现同样的“分布空间信赖域”效果。

### 5.3 大规模神经网络的 K-FAC 近似

对于千万乃至千亿参数的神经网络，直接存储 $P \times P$ 的 $F$（更别说求逆 $F^{-1}$）在显存与算力上完全不可行。**K-FAC（Kronecker-Factored Approximate Curvature，Martens & Grosse, 2015）** 给出了优雅的块对角 Kronecker 分解：

对第 $\ell$ 个全连接层 $s_\ell = W_\ell a_{\ell-1}$，权重梯度为 $\nabla_{W_\ell} \log p = g_\ell a_{\ell-1}^T$（其中 $g_\ell = \nabla_{s_\ell} \log p$），向量化后满足 $\mathrm{vec}(g_\ell a_{\ell-1}^T) = a_{\ell-1} \otimes g_\ell$。忽略不同层之间的交叉块，并将输入激活协方差与反向梯度协方差近似视作统计独立：

$$
F_\ell = \mathbb{E}\big[(a_{\ell-1} \otimes g_\ell)(a_{\ell-1} \otimes g_\ell)^T\big] \approx \underbrace{\mathbb{E}[a_{\ell-1} a_{\ell-1}^T]}_{A_{\ell-1}} \otimes \underbrace{\mathbb{E}[g_\ell g_\ell^T]}_{G_\ell}.
$$

利用 Kronecker 积的核心代数性质 $(A \otimes G)^{-1} = A^{-1} \otimes G^{-1}$：

$$
F_\ell^{-1} \mathrm{vec}(\nabla_{W_\ell} \mathcal{L}) \approx (A_{\ell-1}^{-1} \otimes G_\ell^{-1}) \mathrm{vec}(\nabla_{W_\ell} \mathcal{L}) = \mathrm{vec}\big(G_\ell^{-1} (\nabla_{W_\ell} \mathcal{L}) A_{\ell-1}^{-1}\big).
$$

原本需要求逆 $O((d_{\text{in}} d_{\text{out}})^3)$ 的超大矩阵，瞬间拆成了两个小矩阵 $A_{\ell-1} \in \mathbb{R}^{d_{\text{in}}\times d_{\text{in}}}$ 与 $G_\ell \in \mathbb{R}^{d_{\text{out}}\times d_{\text{out}}}$ 的求逆，使二阶自然梯度真正跑进了深度神经网络。

---

## 6. Cramér-Rao 下界：无偏估计的精度物理极限

Fisher 信息矩阵不仅能用于优化，还刻画了统计学中任何**无偏估计量**方差的理论极限——**Cramér-Rao 下界（CRLB）**。

设 $X = (x_1, \dots, x_n) \stackrel{\text{i.i.d.}}{\sim} p(x \mid \theta)$。由独立性，联合对数似然的得分是单样本得分之和 $S(X \mid \theta) = \sum_{i=1}^n s(x_i \mid \theta)$，且总 Fisher 信息满足可加性：

$$
F_n(\theta) = \mathrm{Cov}(S(X \mid \theta)) = \sum_{i=1}^n \mathrm{Cov}(s(x_i \mid \theta)) = n F(\theta).
$$

先看一维标量参数 $\theta$ 的情况。设 $\hat{\theta}(X)$ 是 $\theta$ 的任意无偏估计量，即 $\mathbb{E}_{p_\theta}[\hat{\theta}(X)] = \theta$。两边对 $\theta$ 求导并交换求导与积分：

$$
1 = \frac{d}{d\theta} \int \hat{\theta}(X)\, p(X \mid \theta)\, dX = \int \hat{\theta}(X)\, \frac{\partial \log p(X \mid \theta)}{\partial \theta} p(X \mid \theta)\, dX = \mathbb{E}\big[\hat{\theta}(X)\, S(X \mid \theta)\big].
$$

又因为 $\mathbb{E}[S(X \mid \theta)] = 0$，所以上式恰是协方差 $\mathrm{Cov}(\hat{\theta}(X), S(X \mid \theta)) = 1$。由 Cauchy-Schwarz 不等式：

$$
1 = \big[\mathrm{Cov}(\hat{\theta}(X), S(X \mid \theta))\big]^2 \le \mathrm{Var}\big(\hat{\theta}(X)\big)\, \mathrm{Var}\big(S(X \mid \theta)\big) = \mathrm{Var}(\hat{\theta}(X)) \cdot n F(\theta).
$$

整理即得一维 Cramér-Rao 下界：

$$
\boxed{
\mathrm{Var}\big(\hat{\theta}(X)\big) \ge \frac{1}{n F(\theta)}.
}
$$

对于多维参数 $\theta \in \mathbb{R}^m$，对应的矩阵不等式（Loewner 序半正定）为：

$$
\mathrm{Cov}(\hat{\theta}(X)) \succeq \big[n F(\theta)\big]^{-1}.
$$

**用前面的一维高斯检查一下：** 样本均值 $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$ 是 $\mu$ 的无偏估计，其方差 $\mathrm{Var}(\bar{x}) = \frac{\sigma^2}{n}$；而刚才算出 $F_{\mu\mu} = \frac{1}{\sigma^2}$，CRLB 下界正好是 $\frac{1}{n F_{\mu\mu}} = \frac{\sigma^2}{n}$。样本均值恰好**达到下界**，因此是最小方差无偏估计（MVUE）！

---

## 7. 深度学习中的实践陷阱与经典应用

### 7.1 真 Fisher vs 经验 Fisher（Kunstner et al. 陷阱）

在监督学习（如分类或回归）中，条件概率模型为 $p_\theta(y \mid x)$，给定数据集 $\{(x_i, y_i)\}_{i=1}^N$。写代码时极容易混淆下面两个长得几乎一模一样的矩阵：

1. **真 Fisher（True Fisher）**：内层期望严格取自**模型自身预测分布 $y \sim p_\theta(y \mid x_i)$**：

$$
F_{\text{true}}(\theta) = \frac{1}{N}\sum_{i=1}^N \mathbb{E}_{y \sim p_\theta(y \mid x_i)}\left[\nabla_\theta \log p_\theta(y \mid x_i)\, \nabla_\theta \log p_\theta(y \mid x_i)^T\right].
$$

2. **经验 Fisher（Empirical Fisher）**：偷懒直接用**数据集真实标签 $y_i$** 代替采样：

$$
\hat{F}_{\text{emp}}(\theta) = \frac{1}{N}\sum_{i=1}^N \nabla_\theta \log p_\theta(y_i \mid x_i)\, \nabla_\theta \log p_\theta(y_i \mid x_i)^T.
$$

表面上看省了一次从 $p_\theta(y \mid x_i)$ 采样（或枚举类别）的麻烦，但 **Kunstner, Hennig & Balles（2019）** 在论文 *《Limitations of the Empirical Fisher Approximation for Natural Gradient Descent》* 中指出，经验 Fisher 存在致命缺陷：

- **它不是曲率矩阵**：仅当模型与真实数据分布重合且处于最优解附近时，数据标签才近似服从 $p_\theta(y \mid x_i)$。在训练过程中，$y_i$ 并不服从当前模型 $p_\theta$，因此得分均值 $\bar{s} = \frac{1}{N}\sum_i \nabla_\theta \log p_\theta(y_i \mid x_i) = -\nabla_\theta \mathcal{L}(\theta) \ne \mathbf{0}$！于是 $\hat{F}_{\text{emp}}$ 是**未中心化的二阶矩**：

$$
\hat{F}_{\text{emp}}(\theta) = \nabla_\theta \mathcal{L}\, \nabla_\theta \mathcal{L}^T + \mathrm{Cov}_{\text{data}}(s),
$$

它掺杂了巨大的一阶梯度外积，严重扭曲曲率方向（在简单线性回归中，如果各样本梯度同向，经验 Fisher 甚至可能把步子拉向错误方向）。
- **过参数化模型在收敛点附近退化为零**：当神经网络插值训练集（$p_\theta(y_i \mid x_i) \to 1$，单样本梯度 $\nabla_\theta \log p_\theta(y_i \mid x_i) \to \mathbf{0}$）时，$\hat{F}_{\text{emp}} \to \mathbf{0}$；而模型在所有非最优类别上的预测曲率依然存在，真 Fisher $F_{\text{true}}$（在指数族/标准交叉熵与均方误差下等价于**广义高斯-牛顿矩阵 GGN**）依然保持非零曲率结构。
- **工程正确做法**：对分类任务，要么按输出分布 $p_\theta(y \mid x_i)$ 采样一个伪标签 $\tilde{y}_i \sim p_\theta(\cdot \mid x_i)$ 做 1 次蒙特卡洛反向传播（这已经是对 $F_{\text{true}}$ 的**无偏估计**！），要么在类别数 $K$ 较小时使用 GGN/精确输出雅可比计算真 Fisher。

> [!TIP]
> 顺便一提，像 Adam 优化器里的 $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$ 本质上属于“对角经验 Fisher / 梯度的未中心化二阶矩”的在线平滑版；它能很好地起到**自适应步长缩放**的作用，但不要把它误认为真正的二阶流形曲率预处理。

### 7.2 弹性权重固化（EWC）与持续学习

神经网络按顺序学习任务 $A$ 再学习任务 $B$ 时，容易发生**灾难性遗忘**（Catastrophic Forgetting）：为了拟合任务 $B$ 把对任务 $A$ 至关重要的参数全改坏了。

**EWC（Elastic Weight Consolidation，Kirkpatrick et al., 2017）** 直接利用任务 $A$ 训练收敛处 $\theta_A^*$ 的对角 Fisher 信息作为参数重要性权重，在训练任务 $B$ 时加入二次正则惩罚：

$$
\mathcal{L}(\theta) = \mathcal{L}_B(\theta) + \frac{\lambda}{2} \sum_{j=1}^m F_{jj}^{(A)} \big(\theta_j - \theta_{A, j}^*\big)^2.
$$

其几何与贝叶斯意义一目了然：
1. **分布流形视角**：$\frac{1}{2}(\theta - \theta_A^*)^T F^{(A)} (\theta - \theta_A^*) \approx D_{\mathrm{KL}}\big(p_{\theta_A^*} \,\|\, p_\theta\big)$。对 $F_{jj}^{(A)}$ 很大的参数，哪怕改动一点点都会剧烈破坏任务 $A$ 的输出分布，因此被高刚度“锁住”；而 $F_{jj}^{(A)}$ 接近 $0$ 的冗余参数，则几乎不受约束，可以自由转向去拟合任务 $B$。
2. **贝叶斯拉普拉斯近似视角**：把任务 $A$ 的后验分布 $p(\theta \mid \mathcal{D}_A)$ 在 $\theta_A^*$ 处做高斯拉普拉斯近似，其精度矩阵正是任务 $A$ 的对数后验海森负值——即先验精度加上 Fisher 信息，由此将任务 $A$ 浓缩为任务 $B$ 的高斯先验。
