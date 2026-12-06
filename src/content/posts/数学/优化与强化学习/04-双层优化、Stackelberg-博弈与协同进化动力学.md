---
title: 优化与强化学习 04｜双层优化、Stackelberg 博弈与协同进化动力学
published: 2026-12-05
description: 从隐函数定理出发，手推双层优化超梯度、Neumann 级数与共轭梯度逆 Hessian 近似，区分 Stackelberg 与 Nash 均衡，并分析极小极大动力学、复制子方程与脚手架-权重协同进化的稳定性边界。
image: ""
tags:
  - 数学
  - 最优化
  - 强化学习
category: 数学
draft: false
slug: 数学/优化与强化学习/04-双层优化、Stackelberg-博弈与协同进化动力学
lang: zh_CN
---

[数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [本课程目录](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [← 上一章](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/03-%E9%9E%85%E3%80%81%E5%81%9C%E6%97%B6%E3%80%81%E6%8C%81%E7%BB%AD-PAC-%E6%B3%9B%E5%8C%96%E7%95%8C%E4%B8%8E%E6%AC%A1%E6%A8%A1%E6%8E%A2%E7%B4%A2/) · [下一章 →](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/05-%E4%BF%A1%E6%81%AF%E5%87%A0%E4%BD%95%E3%80%81f-%E6%95%A3%E5%BA%A6%E4%B8%8E%E4%B8%8A%E4%B8%8B%E6%96%87%E8%92%B8%E9%A6%8F%E6%8A%95%E5%BD%B1/)

## 同时改外层规则与内层权重，为什么系统会原地打转甚至越训越崩？

假设你正在训一套“会自己改工作流、也会自己调参数”的 Agent 系统：外层有一组可调的超参数或脚手架规则 $\lambda$（比如正则权重、奖励函数配比、提示词/工具路由策略），内层是模型权重 $\theta$。你把两边同时放进训练循环里一起更新，很快就会撞上两类奇怪的事故：

1. **直接梯度骗人**：验证集损失 $F(\lambda, \theta)$ 表面上甚至不显式包含 $\lambda$（$\nabla_\lambda F = 0$），但一旦你拨动 $\lambda$，内层训出来的最优权重 $\theta^*(\lambda)$ 会跟着整体漂移；如果你只算显式偏导、不管内层响应 $\frac{d\theta^*}{d\lambda}$，外层要么一动不动，要么直接把系统推向反方向。
2. **双边互追引发螺旋发散**：即使外层和内层都在老老实实做梯度步，只要两者目标存在博弈张力（比如 GAN 的生成器与判别器、RLHF 里的策略与奖励模型、或外层评判器与内层策略），用同一节奏同步做梯度下降-上升，轨线非但不会停在均衡点，反而会像甩干机一样**一圈圈向外螺旋炸飞**。

这一章我们按从静到动的顺序把五块硬核结构一次打穿：**双层优化与隐函数超梯度** $\to$ **亿级参数的逆 Hessian 近似（Neumann 级数、共轭梯度与截断展开）** $\to$ **Stackelberg 与 Nash 均衡的本质差异** $\to$ **极小极大动力学与外梯度/双时间尺度稳定化** $\to$ **复制子方程与“脚手架-权重”协同进化的稳定性边界**。

老规矩，每一步都不跳行，配上手算数字例子和反例。

---

## 1．双层优化与隐函数定理：手推超梯度（Hypergradient）

先立好舞台。**双层优化（Bilevel Optimization）**由内外两层嵌套问题组成：外层选定 $\lambda \in \mathbb{R}^m$，内层在这个 $\lambda$ 下把自己的目标 $L(\lambda, \theta)$ 压到极小，得到最优响应 $\theta^*(\lambda) \in \mathbb{R}^d$；外层真正要最小化的，是把 $\theta^*(\lambda)$ 塞回外层目标后的复合函数 $\mathcal{F}(\lambda)$：

$$
\min_{\lambda \in \mathbb{R}^m} \; \mathcal{F}(\lambda) := F\big(\lambda,\, \theta^*(\lambda)\big)
\qquad \text{s.t.} \qquad
\theta^*(\lambda) = \arg\min_{\theta \in \mathbb{R}^d} L(\lambda, \theta).
$$

你可以随时把这套符号翻译成熟悉的具体场景：
- **超参数优化**：$\lambda$ 是正则系数或数据权重，$L$ 是带正则的训练损失，$F$ 是验证集损失；
- **奖励塑形 / RLHF 外环**：$\lambda$ 是奖励函数参数或验证器规则，$L$ 是内层策略的 RL 损失（负期望回报 + KL 惩罚），$F$ 是真实人类偏好或留出任务评测损失；
- **元学习（Meta-Learning）**：$\lambda$ 是共享初始化或先验，$L$ 是具体任务的适配损失，$F$ 是适配后在查询集上的泛化损失。

### 从一阶最优性条件推出隐函数超梯度

为了求外层总梯度 $\nabla_\lambda \mathcal{F}(\lambda)$（文献里常叫**超梯度 Hypergradient**），先约定清楚向量与矩阵的维度，免得后面转置写反：
- $\lambda \in \mathbb{R}^m$、$\theta \in \mathbb{R}^d$ 都是列向量；梯度 $\nabla_\lambda F \in \mathbb{R}^m$、$\nabla_\theta F \in \mathbb{R}^d$、$\nabla_\theta L \in \mathbb{R}^d$ 也都是列向量。
- 响应雅可比矩阵 $\frac{d\theta^*}{d\lambda} \in \mathbb{R}^{d \times m}$，其第 $(i, j)$ 项为 $\frac{\partial \theta_i^*}{\partial \lambda_j}$。
- 二阶偏导矩阵（Hessian 分块）：
  $$
  \big[\nabla_{\theta\theta}^2 L\big]_{ik} = \frac{\partial^2 L}{\partial \theta_i \partial \theta_k} \in \mathbb{R}^{d \times d},
  \qquad
  \big[\nabla_{\theta\lambda}^2 L\big]_{ij} = \frac{\partial^2 L}{\partial \theta_i \partial \lambda_j} \in \mathbb{R}^{d \times m},
  \qquad
  \nabla_{\lambda\theta}^2 L = \big(\nabla_{\theta\lambda}^2 L\big)^\top \in \mathbb{R}^{m \times d}.
  $$

假设 $L$ 二阶连续可微，内层最优解 $\theta^*(\lambda)$ 是无约束内点且满足一阶驻点条件：

$$
\nabla_\theta L\big(\lambda,\, \theta^*(\lambda)\big) = 0,
$$

同时内层 Hessian $H := \nabla_{\theta\theta}^2 L\big(\lambda, \theta^*(\lambda)\big)$ **可逆**（当 $L$ 关于 $\theta$ 局部强凸时，$H \succ 0$ 自动保证可逆）。由 [微积分 07 · 多变量微分与梯度](/posts/%E6%95%B0%E5%AD%A6/%E5%BE%AE%E7%A7%AF%E5%88%86/07-%E5%A4%9A%E5%8F%98%E9%87%8F%E5%BE%AE%E5%88%86%E4%B8%8E%E6%A2%AF%E5%BA%A6/) 里的**隐函数定理（Implicit Function Theorem, IFT）**，$\theta^*(\lambda)$ 在局部唯一存在且可微。

下面分两步把超梯度一步不跳地推出来：

**第 1 步（对内层驻点方程两边关于 $\lambda_j$ 求全导数）：** 对第 $i$ 个分量 $\frac{\partial L}{\partial \theta_i}(\lambda, \theta^*(\lambda)) \equiv 0$ 套多变量链式法则：

$$
\frac{\partial}{\partial \lambda_j}\!\left(\frac{\partial L}{\partial \theta_i}\right) + \sum_{k=1}^{d} \frac{\partial}{\partial \theta_k}\!\left(\frac{\partial L}{\partial \theta_i}\right)\frac{\partial \theta_k^*}{\partial \lambda_j} = 0.
$$

把 $i = 1, \dots, d$ 和 $j = 1, \dots, m$ 拼回矩阵形式，正好是：

$$
\nabla_{\theta\lambda}^2 L\big(\lambda, \theta^*\big) + \nabla_{\theta\theta}^2 L\big(\lambda, \theta^*\big)\, \frac{d\theta^*}{d\lambda} = 0.
$$

因为 $\nabla_{\theta\theta}^2 L$ 可逆，移项并左乘它的逆，直接解出内层最优解对外层参数的敏感度雅可比：

$$
\boxed{
\frac{d\theta^*}{d\lambda} = -\Big(\nabla_{\theta\theta}^2 L\big(\lambda, \theta^*\big)\Big)^{-1} \nabla_{\theta\lambda}^2 L\big(\lambda, \theta^*\big).
}
$$

**第 2 步（对外层总目标 $\mathcal{F}(\lambda) = F(\lambda, \theta^*(\lambda))$ 求全梯度）：** 对第 $j$ 个分量套链式法则：

$$
\frac{\partial \mathcal{F}}{\partial \lambda_j} = \frac{\partial F}{\partial \lambda_j} + \sum_{i=1}^{d} \frac{\partial F}{\partial \theta_i}\frac{\partial \theta_i^*}{\partial \lambda_j}
\implies
\nabla_\lambda \mathcal{F}(\lambda) = \nabla_\lambda F\big(\lambda, \theta^*\big) + \left(\frac{d\theta^*}{d\lambda}\right)^\top \nabla_\theta F\big(\lambda, \theta^*\big).
$$

把第 1 步的 $\frac{d\theta^*}{d\lambda}$ 代进去。注意对称矩阵的逆仍对称，即 $\big((\nabla_{\theta\theta}^2 L)^{-1}\big)^\top = (\nabla_{\theta\theta}^2 L)^{-1}$，且 $(\nabla_{\theta\lambda}^2 L)^\top = \nabla_{\lambda\theta}^2 L$，于是得到双层优化的**隐函数超梯度公式**：

$$
\boxed{
\nabla_\lambda \mathcal{F}(\lambda) = \underbrace{\nabla_\lambda F(\lambda, \theta^*)}_{\text{直接梯度}} - \underbrace{\nabla_{\lambda\theta}^2 L(\lambda, \theta^*)\, \Big(\nabla_{\theta\theta}^2 L(\lambda, \theta^*)\Big)^{-1} \nabla_\theta F(\lambda, \theta^*)}_{\text{间接梯度（隐响应项）}}.
}
$$

顺手核对一下维度：$\nabla_{\lambda\theta}^2 L$ 是 $m \times d$，逆 Hessian 是 $d \times d$，$\nabla_\theta F$ 是 $d \times 1$，连乘下来恰好是 $m \times 1$，和 $\nabla_\lambda F$ 严丝合缝。

### 隐函数超梯度的三个真实边界条件与内层求解误差界

上面的推导看起来丝滑无比，但一旦把它搬进深度神经网络、带约束决策或有限步迭代的内层求解器，立刻会撞上三条硬边界：

1. **内层 Hessian 奇异或非凸（$\nabla_{\theta\theta}^2 L \not\succ 0$）**：深度学习的内层训练损失几乎从不全局强凸，在平坦极小值或鞍点附近 $H = \nabla_{\theta\theta}^2 L$ 往往存在零特征值甚至负特征值，直接求逆会数值爆炸或反转方向。工程上通常做 **Tikhonov / Levenberg–Marquardt 阻尼**，把 $H^{-1}$ 替换为 $(H + \delta I)^{-1}$（$\delta > 0$，等价于在内层局部叠加近端正则 $\frac{\delta}{2}\|\theta - \hat{\theta}\|_2^2$），或者用半正定的 Gauss–Newton / Fisher 矩阵替代精确 Hessian 再加阻尼。
2. **内层存在激活约束（KKT 隐式微分）**：如果内层问题是带不等式约束的 $\min_\theta L(\lambda, \theta)\;\text{s.t.}\; c(\lambda, \theta) \le 0$（例如策略概率非负约束、预算/安全阈值约束），最优解 $\theta^*(\lambda)$ 未必满足无约束驻点 $\nabla_\theta L = 0$，而是满足 KKT 条件：
   $$
   \nabla_\theta L(\lambda, \theta^*) + \sum_{i} \nu_i^* \nabla_\theta c_i(\lambda, \theta^*) = 0,
   \qquad
   \nu_i^* c_i(\lambda, \theta^*) = 0, \qquad \nu_i^* \ge 0,\; c_i(\lambda, \theta^*) \le 0.
   $$
   在严格互补松弛（Active Set $\mathcal{A} = \{i : c_i = 0, \nu_i^* > 0\}$ 局部不变）的前提下，对驻点方程与激活约束 $c_{\mathcal{A}}(\lambda, \theta^*) = 0$ 同时关于 $\lambda$ 求全导数，解一个带拉格朗日乘子的分块线性方程组（即 OptNet / Amos & Kolter, 2017 的 **KKT 隐式微分**）；但每当 $\lambda$ 跨过使激活集切换的临界点，$\theta^*(\lambda)$ 会出现不可微的折角。
3. **内层求解不精确时的超梯度误差界（$O(\kappa \cdot \|\hat{\theta} - \theta^*\|_2)$）**：现实里内层只跑有限步，拿到的只是近似解 $\hat{\theta} \approx \theta^*(\lambda)$，再把 $\hat{\theta}$ 代进超梯度公式得到近似超梯度 $\widehat{\nabla}_\lambda \mathcal{F} = \nabla_\lambda F(\lambda, \hat{\theta}) - \hat{B}^\top \hat{H}^{-1} \nabla_\theta F(\lambda, \hat{\theta})$（记 $\hat{H} = \nabla_{\theta\theta}^2 L(\lambda, \hat{\theta})$、$\hat{B} = \nabla_{\theta\lambda}^2 L(\lambda, \hat{\theta})$）。设 $L$ 关于 $\theta$ 是 $\mu$-强凸且 $\Lambda$-光滑（条件数 $\kappa = \Lambda/\mu$，从而 $\|H^{-1}\|_2 \le 1/\mu$），$\nabla F$ 是 $L_F$-Lipschitz，二阶导数有界且光滑（$\|B\|_2 \le C_B$，$\|\nabla_\theta F\|_2 \le C_F$，$\|\hat{H} - H\|_2 \le L_{HL}\|\hat{\theta}-\theta^*\|_2$，$\|\hat{B} - B\|_2 \le L_{BL}\|\hat{\theta}-\theta^*\|_2$）：
   - 先看最干净的**局部二次情形**（$H, B$ 近似常阵），把精确式与近似式相减直接套三角不等式：
     $$
     \|\widehat{\nabla}_\lambda \mathcal{F} - \nabla_\lambda \mathcal{F}\|_2
     \le \|\nabla_\lambda F(\hat{\theta}) - \nabla_\lambda F(\theta^*)\|_2 + \|B\|_2 \|H^{-1}\|_2 \|\nabla_\theta F(\hat{\theta}) - \nabla_\theta F(\theta^*)\|_2
     \le \left(L_F + \frac{C_B L_F}{\mu}\right)\|\hat{\theta} - \theta^*\|_2.
     $$
     因为跨块曲率典型量级满足 $C_B \sim \Lambda$，系数 $C_B / \mu$ 正是条件数 $\kappa$，所以内层误差会被放大 **$O(\kappa \cdot \|\hat{\theta} - \theta^*\|_2)$** 倍！
   - 对一般 $C^3$ 非二次内层损失，再利用预解恒等式 $\hat{H}^{-1} - H^{-1} = -\hat{H}^{-1}(\hat{H} - H)H^{-1}$，还会多出一项二阶扰动 $\frac{C_B C_F L_{HL}}{\mu^2}\|\hat{\theta} - \theta^*\|_2$ 与 $\frac{L_{BL} C_F}{\mu}\|\hat{\theta} - \theta^*\|_2$（以及线性求解器残差 $C_B \|\hat{q} - \hat{H}^{-1}\hat{v}\|_2$）。这给工程下了一条死命令：**内层病态（$\kappa$ 很大）时，绝不能敷衍地只跑一两步就硬算隐式超梯度，否则微小的内层残差会被 $H^{-1}$ 放大成纯粹的噪声。**

### 手算一个小例子：二维岭回归的验证集超梯度

构造一个真实参数为 $\theta_{\text{true}} = (1, 0)^\top$ 的二维岭回归问题：训练集因为噪声把两个特征拉偏了，内层训练损失（带 $\ell_2$ 正则权重 $\lambda > 0$）为

$$
L(\lambda, \theta) = \frac{1}{2}(\theta_1 - 2)^2 + \frac{1}{2}(2\theta_2 - 2)^2 + \frac{\lambda}{2}(\theta_1^2 + \theta_2^2).
$$

外层是干净的验证集损失（注意它**不显式包含 $\lambda$**）：

$$
F(\lambda, \theta) = \frac{1}{2}(\theta_1 - 1)^2 + \frac{1}{2}\theta_2^2.
$$

我们来算当前超参数 $\lambda = 1$ 处的超梯度 $\nabla_\lambda \mathcal{F}(1)$，并用两种算法互相对账：

**算法 1（直接套隐函数超梯度公式）：**
1. 先解内层最优解 $\theta^*(\lambda)$：令 $\nabla_\theta L = \begin{pmatrix} (1+\lambda)\theta_1 - 2 \\ (4+\lambda)\theta_2 - 4 \end{pmatrix} = 0$，得
   $$
   \theta^*(\lambda) = \begin{pmatrix} \frac{2}{1+\lambda} \\ \frac{4}{4+\lambda} \end{pmatrix},
   \qquad
   \theta^*(1) = \begin{pmatrix} 1 \\ \frac{4}{5} \end{pmatrix}.
   $$
2. 逐块计算 $\lambda = 1, \theta^* = (1, \frac{4}{5})^\top$ 处的导数：
   - 直接梯度：$\nabla_\lambda F = 0$（如果漏掉隐响应项，你算出来的梯度就是 $0$，正则系数永远动不了）；
   - 验证损失对 $\theta$ 的梯度：$\nabla_\theta F = \begin{pmatrix} \theta_1 - 1 \\ \theta_2 \end{pmatrix} = \begin{pmatrix} 0 \\ 4/5 \end{pmatrix}$；
   - 内层 Hessian 与逆：$\nabla_{\theta\theta}^2 L = \begin{pmatrix} 1+\lambda & 0 \\ 0 & 4+\lambda \end{pmatrix} = \begin{pmatrix} 2 & 0 \\ 0 & 5 \end{pmatrix}$，故 $\big(\nabla_{\theta\theta}^2 L\big)^{-1} = \begin{pmatrix} 1/2 & 0 \\ 0 & 1/5 \end{pmatrix}$；
   - 混合二阶导：对 $\nabla_\theta L$ 再关于 $\lambda$ 求导得 $\nabla_{\theta\lambda}^2 L = \theta^* = \begin{pmatrix} 1 \\ 4/5 \end{pmatrix}$，转置得 $\nabla_{\lambda\theta}^2 L = \begin{pmatrix} 1 & 4/5 \end{pmatrix}$。
3. 代入超梯度公式：
   $$
   \nabla_\lambda \mathcal{F}(1) = 0 - \begin{pmatrix} 1 & \frac{4}{5} \end{pmatrix} \begin{pmatrix} \frac{1}{2} & 0 \\ 0 & \frac{1}{5} \end{pmatrix} \begin{pmatrix} 0 \\ \frac{4}{5} \end{pmatrix}
   = -\frac{4}{5}\cdot\frac{1}{5}\cdot\frac{4}{5} = \mathbf{-\frac{16}{125} = -0.128}.
   $$

**算法 2（直接把闭式 $\theta^*(\lambda)$ 塞回 $F$ 硬求导验算）：**
$$
\mathcal{F}(\lambda) = \frac{1}{2}\left(\frac{2}{1+\lambda} - 1\right)^2 + \frac{1}{2}\left(\frac{4}{4+\lambda}\right)^2.
$$
对 $\lambda$ 求导：
$$
\mathcal{F}'(\lambda) = \left(\frac{2}{1+\lambda} - 1\right)\!\left(-\frac{2}{(1+\lambda)^2}\right) + \left(\frac{4}{4+\lambda}\right)\!\left(-\frac{4}{(4+\lambda)^2}\right).
$$
代入 $\lambda = 1$：前一项因 $\frac{2}{2}-1=0$ 归零，后一项等于 $\frac{4}{5}\cdot\left(-\frac{4}{25}\right) = \mathbf{-\frac{16}{125} = -0.128}$，分毫不差！

看这个符号的物理含义：$\nabla_\lambda \mathcal{F}(1) = -0.128 < 0$，所以外层梯度下降 $\lambda \leftarrow \lambda - \beta \nabla_\lambda \mathcal{F}$ 会自动**调大 $\lambda$**，把被噪声带偏的第二维 $\theta_2 = 0.8$ 往 $0$ 压缩。更微妙的是，如果外层本身还带有一个惩罚 $\lambda$ 过大的直接项（$\nabla_\lambda F > 0$），直接梯度和间接梯度就会反向拔河——漏掉间接项，连优化方向都会完全反转。

---

## 2．亿级参数怎么算逆 Hessian？Neumann 级数、共轭梯度与截断展开

上面手算 2 维矩阵求逆一秒搞定，可现实里神经网络或大模型策略的权重维度 $d$ 动辄 $10^8$ 到 $10^{11}$。别说做 $O(d^3)$ 的矩阵求逆，连把 $d \times d$ 的 Hessian 矩阵 $H = \nabla_{\theta\theta}^2 L$ 存进显存都是天方夜谭。

破局的关键只在一眼观察：**超梯度公式里从来不需要整个逆矩阵 $H^{-1}$，只需要它乘以一个向量 $v := \nabla_\theta F \in \mathbb{R}^d$ 的结果 $q^* = H^{-1} v$！**

一旦拿到了 $q^*$，后面再做一次混合雅可比-向量积 $\nabla_{\lambda\theta}^2 L \, q^*$ 就完事。关键在于这两类矩阵-向量乘积都**完全不需要显式构造 $d\times d$ 的 $H$ 或 $m\times d$ 的 $\nabla_{\lambda\theta}^2 L$**，靠自动微分的 **Pearlmutter 技巧（Reverse-over-Reverse AD）**就能在 $O(d + m)$ 时间和显存内精确算出：

1. **Hessian-向量积（HVP）的逐分量证明**：任给一个**与 $\theta$ 无关（停止梯度）**的向量 $u \in \mathbb{R}^d$，先把内层梯度与 $u$ 做标量内积 $s(\theta) := \langle \nabla_\theta L(\lambda, \theta), \operatorname{sg}(u) \rangle = \sum_{k=1}^d \frac{\partial L(\lambda, \theta)}{\partial \theta_k} u_k$，再对 $\theta$ 做一次反向传播求偏导：
   $$
   \frac{\partial s(\theta)}{\partial \theta_i}
   = \frac{\partial}{\partial \theta_i}\!\left(\sum_{k=1}^{d} \frac{\partial L(\lambda, \theta)}{\partial \theta_k}\, u_k\right)
   = \sum_{k=1}^{d} \frac{\partial^2 L(\lambda, \theta)}{\partial \theta_i \partial \theta_k}\, u_k
   = (H u)_i,
   $$
   写成向量形式就是：
   $$
   \boxed{
   H u = \nabla_\theta \Big(\big\langle \nabla_\theta L(\lambda, \theta),\, \operatorname{sg}(u) \big\rangle\Big).
   }
   $$
   **为什么代码里必须对 `u` 调用 `.detach()`（即 $\operatorname{sg}(u)$）？** 如果 $u$ 本身还连在关于 $\theta$ 的计算图上，乘法法则会在右边凭空多吐出一项 $\sum_{k=1}^d \frac{\partial L}{\partial \theta_k}\frac{\partial u_k}{\partial \theta_i}$——这项只有在严格驻点 $\nabla_\theta L = 0$ 处才归零；只要内层求解哪怕差了一点点（现实里永远如此），忘了 `.detach()` 算出来的根本不是 $H u$！

2. **$O(d + m)$ 的混合雅可比-向量积（Mixed JVP / Cross-Hessian VP）**：拿到 $q^* \approx H^{-1}\nabla_\theta F$ 后，同样把 $\nabla_\theta L(\lambda, \theta^*)$ 与停止梯度后的 $\operatorname{sg}(q^*)$ 做内积，再对**外层参数 $\lambda$** 做一次反向传播：
   $$
   \frac{\partial}{\partial \lambda_j}\!\left(\sum_{i=1}^{d} \frac{\partial L(\lambda, \theta^*)}{\partial \theta_i}\, q_i^*\right)
   = \sum_{i=1}^{d} \frac{\partial^2 L(\lambda, \theta^*)}{\partial \lambda_j \partial \theta_i}\, q_i^*
   = \big[\nabla_{\lambda\theta}^2 L(\lambda, \theta^*)\, q^*\big]_j
   \implies
   \boxed{
   \nabla_{\lambda\theta}^2 L\, q^* = \nabla_\lambda \Big(\big\langle \nabla_\theta L(\lambda, \theta^*),\, \operatorname{sg}(q^*) \big\rangle\Big).
   }
   $$
   全程只保留一张 `grad_L_theta` 的计算图（PyTorch 中 `create_graph=True`），先循环调用 $K$ 次 HVP 求出 $q^*$，最后对 `lam` 做 1 次 `autograd.grad`，显存始终锁死在 $O(d + m)$！

围绕“只用 HVP 怎么把 $q^* = H^{-1}v$ 逼近出来”，现代双层优化和元学习长出了三条主流路线。

### 路线一：Neumann 级数展开与谱半径条件

先推一个在 [线性代数 08 · 特征值、对角化与谱定理](/posts/%E6%95%B0%E5%AD%A6/%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0%E6%95%99%E7%A8%8B/08-%E7%89%B9%E5%BE%81%E5%80%BC%E3%80%81%E5%AF%B9%E8%A7%92%E5%8C%96%E4%B8%8E%E8%B0%B1%E5%AE%9A%E7%90%86/) 里就能直接看穿的矩阵等比级数。对任意方阵 $M \in \mathbb{R}^{d\times d}$，把 $(I - M)$ 乘上有限项级数 $\sum_{k=0}^{K-1} M^k$，相邻项一正一负全部伸缩抵消：

$$
(I - M)\sum_{k=0}^{K-1} M^k = \sum_{k=0}^{K-1} M^k - \sum_{k=1}^{K} M^k = I - M^K.
$$

只要 $M$ 的**谱半径**（最大特征值模长）满足 $\rho(M) < 1$，当 $K \to \infty$ 时必有 $M^K \to 0$，于是两边取极限就得到 **Neumann 级数**：

$$
(I - M)^{-1} = \sum_{k=0}^{\infty} M^k \qquad \big(\rho(M) < 1\big).
$$

现在给对称正定 Hessian $H \succ 0$ 配一个缩放步长 $\alpha > 0$，把 $\alpha H$ 改写成 $I - (I - \alpha H)$，也就是令 $M = I - \alpha H$：

$$
H^{-1} = \alpha (\alpha H)^{-1} = \alpha \Big(I - (I - \alpha H)\Big)^{-1} = \alpha \sum_{k=0}^{\infty} (I - \alpha H)^k.
$$

什么时候 $\rho(I - \alpha H) < 1$？设 $H$ 的特征值为 $0 < \mu = \lambda_{\min}(H) \le \cdots \le \lambda_{\max}(H) = \Lambda$，则 $I - \alpha H$ 的特征值是 $1 - \alpha \lambda_i$。要求所有 $|1 - \alpha \lambda_i| < 1$，即 $-1 < 1 - \alpha \lambda_i < 1$，等价于：

$$
\boxed{
0 < \alpha < \frac{2}{\lambda_{\max}(H)}.
}
$$

截断到前 $K$ 项，再右乘向量 $v = \nabla_\theta F$，就是 Lorraine 等人（2020）提出的大规模隐式超梯度核心公式：

$$
\boxed{
q_K^{\text{Neumann}} = \alpha \sum_{k=0}^{K-1} (I - \alpha H)^k v.
}
$$

写成代码只需要一个循环，维护两个 $d$ 维向量：$u_0 = v$，$q = 0$；每步累加 $q \leftarrow q + \alpha u_k$，然后靠一次 HVP 算 $u_{k+1} = u_k - \alpha H u_k$。全程只需要 $K - 1$ 次 HVP 和 $O(d)$ 显存！

#### 数值验算与反例：步长 $\alpha$ 踩过 $2/\Lambda$ 立刻爆炸

取前面刚算过的 $H = \mathrm{diag}(2, 5)$（这里 $\mu = 2, \Lambda = 5$），取 $v = (1, 1)^\top$，精确解显然是 $q^* = H^{-1}v = (0.5,\; 0.2)^\top$。按上面公式，安全步长上限是 $\frac{2}{\Lambda} = \frac{2}{5} = \mathbf{0.4}$。

- **安全步长 $\alpha = 0.2 < 0.4$**：此时 $I - \alpha H = \mathrm{diag}(0.6,\; 0)$，谱半径 $\rho = 0.6 < 1$。
  - $K = 1$：$q_1 = (0.2,\; 0.2)^\top$（第二维一步就撞上精确解 $0.2$！）；
  - $K = 2$：$q_2 = (0.32,\; 0.2)^\top$；
  - $K = 3$：$q_3 = (0.392,\; 0.2)^\top$；
  - $K = 5$：$q_5 = (0.46112,\; 0.2)^\top$，第一维按 $0.5(1 - 0.6^K)$ 稳步逼近 $0.5$。
- **反例：越界步长 $\alpha = 0.5 > 0.4$**：此时 $I - \alpha H = \mathrm{diag}(0,\; -1.5)$，谱半径 $\rho = 1.5 > 1$！
  - $K = 1$：$q_1 = (0.5,\; 0.5)^\top$；
  - $K = 2$：$q_2 = (0.5,\; -0.25)^\top$；
  - $K = 3$：$q_3 = (0.5,\; 0.875)^\top$；
  - $K = 4$：$q_4 = (0.5,\; -0.8125)^\top$；
  - $K = 5$：$q_5 = (0.5,\; 1.71875)^\top$！第二维正负交替越炸越大，算出来的超梯度彻底废掉。

即使 $\alpha$ 选在安全区间内，如果内层 Hessian **病态**（条件数 $\kappa = \Lambda / \mu$ 很大，比如 $\kappa = 1000$，参考 [线性代数 10 · 正定、矩阵微分与数值稳定性](/posts/%E6%95%B0%E5%AD%A6/%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0%E6%95%99%E7%A8%8B/10-%E6%AD%A3%E5%AE%9A%E3%80%81%E7%9F%A9%E9%98%B5%E5%BE%AE%E5%88%86%E4%B8%8E%E6%95%B0%E5%80%BC%E7%A8%B3%E5%AE%9A%E6%80%A7/)），取典型步长 $\alpha = 1/\Lambda$ 时，最慢特征方向的收缩因子是 $1 - 1/\kappa = 0.999$，需要 $K = O(\kappa)$ 次 HVP 才能消掉截断误差。

### 路线二：共轭梯度法（CG）求解 $H q = v$

当 $H \succ 0$ 时，解线性方程组 $H q = v$ 严格等价于最小化强凸二次函数
$$
\phi(q) = \frac{1}{2}q^\top H q - v^\top q,
\qquad
-\nabla \phi(q_k) = v - H q_k =: r_k \text{（当前残差）}.
$$
**共轭梯度法（Conjugate Gradient, CG，也是 iMAML 的核心求解器）**同样每轮只花 **1 次 HVP** 和 $O(d)$ 显存，但它每一步都构造与前面所有方向 **$H$-共轭**（$p_i^\top H p_j = 0,\; i \ne j$）的搜索方向，从而只需两步纯代数就能推出它的两条核心更新公式：

1. **精确一维线搜索推导步长 $\gamma_k$**：沿当前搜索方向 $p_k$ 走一步 $q_{k+1} = q_k + \gamma p_k$，令目标函数对标量 $\gamma$ 的导数为零：
   $$
   \frac{d}{d\gamma}\phi(q_k + \gamma p_k) = p_k^\top\big(H(q_k + \gamma p_k) - v\big) = \gamma\, p_k^\top H p_k - p_k^\top r_k = 0
   \implies
   \gamma_k = \frac{p_k^\top r_k}{p_k^\top H p_k}.
   $$
   注意新残差满足 $r_{k+1} = v - H(q_k + \gamma_k p_k) = r_k - \gamma_k H p_k$，因此一维最优性保证了 $p_k^\top r_{k+1} = 0$（下一步残差与当前搜索方向正交）。代入 $p_k = r_k + \beta_{k-1} p_{k-1}$ 得 $p_k^\top r_k = r_k^\top r_k + \beta_{k-1}\underbrace{p_{k-1}^\top r_k}_{=0} = r_k^\top r_k$，于是步长化简为：
   $$
   \boxed{\gamma_k = \frac{r_k^\top r_k}{p_k^\top H p_k}.}
   $$
2. **$H$-共轭条件推导组合系数 $\beta_k$**：设新搜索方向为 $p_{k+1} = r_{k+1} + \beta_k p_k$，强制它与 $p_k$ 满足 $H$-共轭 $p_k^\top H p_{k+1} = 0$：
   $$
   p_k^\top H (r_{k+1} + \beta_k p_k) = 0
   \implies
   \beta_k = -\frac{r_{k+1}^\top (H p_k)}{p_k^\top H p_k}.
   $$
   把残差递推式改写成 $H p_k = \frac{1}{\gamma_k}(r_k - r_{k+1})$，并先验证相邻残差正交：$r_{k+1}^\top r_k = r_k^\top r_k - \gamma_k r_k^\top H p_k = r_k^\top r_k - \frac{r_k^\top r_k}{p_k^\top H p_k}(p_k - \beta_{k-1} p_{k-1})^\top H p_k = 0$（利用了 $p_{k-1}^\top H p_k = 0$）。代入即得极其简洁的 Fletcher–Reeves 系数：
   $$
   \beta_k = -\frac{r_{k+1}^\top (r_k - r_{k+1})}{\gamma_k\, p_k^\top H p_k}
   = \frac{r_{k+1}^\top r_{k+1}}{\frac{r_k^\top r_k}{p_k^\top H p_k}\cdot p_k^\top H p_k}
   \implies
   \boxed{\beta_k = \frac{r_{k+1}^\top r_{k+1}}{r_k^\top r_k}.}
   $$

凭借 Krylov 子空间上的最优多项式逼近性质，CG 把迭代次数从 Neumann 的 $O(\kappa)$ 压缩到 $O(\sqrt{\kappa})$：

$$
\|q_K^{\text{CG}} - q^*\|_H \le 2\left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^K \|q_0 - q^*\|_H,
$$

其中 $\|e\|_H := \sqrt{e^\top H e}$。当 $\kappa = 1000$ 时，$\sqrt{\kappa} \approx 31.6$，CG 比 Neumann 少花一个数量级的 HVP。而且在精确算术下，CG 至多 $d$ 步必达**精确解**！

拿刚才的 2 维例子 $H = \mathrm{diag}(2, 5),\, v = (1, 1)^\top$ 跑一遍从 $q_0 = (0, 0)^\top$ 出发的 CG：
- **第 1 步**：初始残差 $r_0 = v = (1, 1)^\top$，方向 $p_0 = (1, 1)^\top$，$H p_0 = (2, 5)^\top$。最优步长 $\gamma_0 = \frac{r_0^\top r_0}{p_0^\top H p_0} = \frac{2}{7}$，更新得 $q_1 = \left(\frac{2}{7}, \frac{2}{7}\right)^\top$，残差 $r_1 = r_0 - \frac{2}{7}H p_0 = \left(\frac{3}{7}, -\frac{3}{7}\right)^\top$。
- **第 2 步**：$\beta_0 = \frac{r_1^\top r_1}{r_0^\top r_0} = \frac{9}{49}$，共轭方向 $p_1 = r_1 + \beta_0 p_0 = \left(\frac{30}{49}, -\frac{12}{49}\right)^\top$（验一下共轭性：$p_0^\top H p_1 = \frac{60 - 60}{49} = 0$！）。算步长 $\gamma_1 = \frac{r_1^\top r_1}{p_1^\top H p_1} = \frac{7}{20}$，更新得
  $$
  q_2 = \begin{pmatrix} \frac{2}{7} + \frac{7}{20}\cdot\frac{30}{49} \\ \frac{2}{7} - \frac{7}{20}\cdot\frac{12}{49} \end{pmatrix}
  = \begin{pmatrix} \frac{2}{7} + \frac{3}{14} \\ \frac{2}{7} - \frac{3}{35} \end{pmatrix}
  = \begin{pmatrix} \frac{1}{2} \\ \frac{1}{5} \end{pmatrix},
  $$
  **2 步直接撞中精确解，残差归零！** 唯一需要注意的是：如果深度网络内层 Hessian 有轻微负特征值（非凸），标准 CG 可能失稳，工程上常给 $H$ 加个阻尼项 $(H + \delta I)q = v$ 保正定。

### 路线三：$K$ 步展开微分（MAML / FOMAML）与截断偏差

还有一种最直观的做法叫**展开微分（Unrolled / Iterative Differentiation, ITD）**：干脆别等内层收敛到 $\theta^*$，直接从初值 $\theta_0$ 跑 $K$ 步梯度下降：

$$
\theta_{t+1}(\lambda) = \theta_t(\lambda) - \alpha \nabla_\theta L\big(\lambda, \theta_t(\lambda)\big), \qquad t = 0, 1, \dots, K-1,
$$

然后沿着这 $K$ 步计算图一路反向传播算 $\frac{d\theta_K}{d\lambda}$。

对递推式两边关于 $\lambda$ 求导（记 $H_t := \nabla_{\theta\theta}^2 L(\lambda, \theta_t)$、$B_t := \nabla_{\theta\lambda}^2 L(\lambda, \theta_t)$），就能一眼看清它和 Neumann 级数的血缘关系：

$$
\frac{d\theta_{t+1}}{d\lambda} = \big(I - \alpha H_t\big)\frac{d\theta_t}{d\lambda} - \alpha B_t.
$$

把这条线性非齐次递推从 $t = 0$ 一路展开到 $t = K$（约定矩阵连乘按左乘顺序 $\prod_{s=t+1}^{K-1}(I - \alpha H_s) := (I - \alpha H_{K-1})\cdots(I - \alpha H_{t+1})$，空乘积定义为 $I$），得到统一元学习与超参数优化的**一般展开微分通式**：

$$
\boxed{
\frac{d\theta_K}{d\lambda}
= \left(\prod_{t=0}^{K-1}(I - \alpha H_t)\right)\frac{d\theta_0}{d\lambda}
- \alpha \sum_{t=0}^{K-1} \left(\prod_{s=t+1}^{K-1}(I - \alpha H_s)\right) B_t.
}
$$

一条公式把两大家族瞬间打通：
- **元学习（MAML）**：外层参数就是初始化 $\lambda = \theta_0$，内层损失 $L(\theta)$ 不显式依赖 $\lambda$，于是 $\frac{d\theta_0}{d\lambda} = I$ 且 $B_t \equiv 0$，通式只剩第一项：$\frac{d\theta_K}{d\theta_0} = \prod_{t=0}^{K-1}(I - \alpha H_t)$。
- **超参数优化 / 奖励塑形（HPO）**：初始化 $\theta_0$ 与 $\lambda$ 无关（$\frac{d\theta_0}{d\lambda} = 0$），通式只剩第二项。特别地，如果轨迹已落到 $\theta^*$ 附近且各步曲率近似不变（$H_t \approx H$、$B_t \approx B$），第二项直接折叠为：

$$
\frac{d\theta_K}{d\lambda} \approx -\alpha \sum_{k=0}^{K-1} (I - \alpha H)^k B.
$$

**在 $\theta^*$ 附近，$K$ 步展开微分在代数上就等于 $K$ 项 Neumann 级数！** 但实际工程里它们有两处硬差别：

1. **显存爆炸 vs 常数显存**：展开微分必须把全部 $K$ 个中间状态 $\theta_0, \dots, \theta_{K-1}$ 留在计算图里反传，显存开销是 $O(Kd)$；而 IFT + Neumann/CG 只在终点 $\theta^*$ 算 HVP，显存永远是 $O(d)$，和内层迭代了多少步无关。
2. **截断偏差（Short-Horizon Bias）与 FOMAML 陷阱**：
   - 当内层还没收敛、$K$ 又取得很小时，展开微分算的并不是 $\nabla_\lambda F(\lambda, \theta^*(\lambda))$，而是“跑 $K$ 步能降多快”的短视梯度——这经常会诱使外层去挑**开头降得猛、后面很快过拟合**的超参数（Wu et al., 2018 称作短视偏差）。
   - 在 **MAML** 里，外层参数就是初始化 $\lambda = \theta_0$，此时 $\frac{d\theta_0}{d\lambda} = I$，于是 1 步展开给出 $\frac{d\theta_1}{d\theta_0} = I - \alpha \nabla_{\theta\theta}^2 L(\theta_0)$。**FOMAML** 为了省掉二阶导，粗暴丢掉 $-\alpha \nabla_{\theta\theta}^2 L(\theta_0)$、强行近似 $\frac{d\theta_K}{d\theta_0} \approx I$。这在元学习里之所以还能凑合用，是因为 $\theta_0$ 靠着单位阵 $I$ 保留了直接通路；可一旦换到超参数或奖励塑形（$\theta_0$ 与 $\lambda$ 无关且 $\nabla_\lambda F = 0$），丢掉二阶项就直接把超梯度砍成了零！

| 方法 | 显存开销 | 单轮外层计算量 | 收敛/精度特征 | 主要误差来源 |
|---|---|---|---|---|
| 精确 IFT 求逆 | $O(d^2)$ | $O(d^3)$ | 精确（小维度基准） | 内层求解不精确 $\nabla_\theta L \ne 0$ |
| IFT + Neumann 级数 | $O(d)$ | $K$ 次 HVP | 几何收敛，需 $0 < \alpha < 2/\Lambda$，$K = O(\kappa)$ | 有限项截断 + 步长越界发散 |
| IFT + 共轭梯度（CG） | $O(d)$ | $K$ 次 HVP | 加速收敛，$K = O(\sqrt{\kappa})$，无须调 $\alpha$ | 需 $H \succ 0$（非凸时需加阻尼 $\delta I$） |
| $K$ 步展开（MAML / ITD） | $O(Kd)$ | $K$ 步反向图展开 | 不要求内层完全收敛，精确匹配 $K$ 步轨迹 | 短视截断偏差（$K$ 小时偏离 $\theta^*$） |
| 一阶截断（FOMAML） | $O(d)$ | 0 次 HVP | 仅当 $\frac{d\theta_0}{d\lambda} = I$ 且 $\alpha H$ 小时有效 | 彻底丢失二阶曲率与隐响应项 |

### 可运行 PyTorch 实现：HVP + Neumann / 阻尼 CG 隐式超梯度

下面给出可直接复制运行的 PyTorch 完整实现，把本节的三个工程关键细节一次写清：（1）一阶内层梯度 `grad_L_theta` 必须带 `create_graph=True` 才能做二阶反向传播；（2）传入 HVP 与最终混合 JVP 的向量 `v`、`q_star` **必须 `.detach()`** 切断梯度；（3）CG 求解器内置 Tikhonov 阻尼 `(H + damping * I) q = v` 以兼容非凸深度学习场景。代码同时在第 1 节的二维岭回归上于 $\lambda = 1.0$ 与 $\lambda = 0.5$ 两处对账：

```python
import torch


def hvp(grad_L_theta: torch.Tensor, theta: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Pearlmutter 技巧计算 H @ v，O(d) 显存；v 必须 detach 防止乘法法则污染。"""
    v_det = v.detach()
    dot = torch.sum(grad_L_theta * v_det)
    return torch.autograd.grad(dot, theta, retain_graph=True)[0].detach()


def solve_neumann(
    grad_L_theta: torch.Tensor, theta: torch.Tensor, v: torch.Tensor, alpha: float, K: int
) -> torch.Tensor:
    """截断 K 项 Neumann 级数近似 q ≈ H^{-1} v（要求 0 < alpha < 2 / lambda_max）。"""
    u = v.detach().clone()
    q = torch.zeros_like(u)
    for k in range(K):
        q = q + alpha * u
        if k < K - 1:
            u = u - alpha * hvp(grad_L_theta, theta, u)
    return q


def solve_cg(
    grad_L_theta: torch.Tensor,
    theta: torch.Tensor,
    v: torch.Tensor,
    K: int,
    damping: float = 0.0,
    tol: float = 1e-12,
) -> torch.Tensor:
    """阻尼共轭梯度法求解 (H + damping * I) q = v。"""
    r = v.detach().clone()
    p = r.clone()
    q = torch.zeros_like(r)
    rs_old = torch.dot(r, r)
    for _ in range(K):
        if rs_old.item() < tol * tol:
            break
        Hp = hvp(grad_L_theta, theta, p) + damping * p
        pHp = torch.dot(p, Hp)
        if pHp.item() <= 1e-18:  # 遇非正曲率及时截断，避免反向爆炸
            break
        gamma = rs_old / pHp
        q = q + gamma * p
        r = r - gamma * Hp
        rs_new = torch.dot(r, r)
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return q


def implicit_hypergrad(L_fn, F_fn, lam, theta_star, method="cg", alpha=0.2, K=10, damping=0.0):
    """计算 ∇_λ F(λ, θ*) = ∂F/∂λ - (∇²_{λθ} L) q*，全程 O(d + m) 显存。"""
    # 1. 外层直接梯度与 v = ∇_θ F（不需要二阶图）
    F_val = F_fn(lam, theta_star)
    grad_F_lam, grad_F_theta = torch.autograd.grad(
        F_val, (lam, theta_star), allow_unused=True
    )
    direct = torch.zeros_like(lam) if grad_F_lam is None else grad_F_lam.detach()
    v = grad_F_theta.detach()

    # 2. 内层梯度 ∇_θ L 必须 create_graph=True，供 HVP 与最终混合 JVP 复用
    L_val = L_fn(lam, theta_star)
    grad_L_theta = torch.autograd.grad(L_val, theta_star, create_graph=True)[0]

    # 3. 无矩阵求解 q* ≈ H^{-1} v
    if method == "neumann":
        q_star = solve_neumann(grad_L_theta, theta_star, v, alpha=alpha, K=K)
    else:
        q_star = solve_cg(grad_L_theta, theta_star, v, K=K, damping=damping)

    # 4. O(d + m) 混合 JVP：∇_λ <∇_θ L, sg(q*)> = (∇²_{λθ} L) q*
    indirect = torch.autograd.grad(
        grad_L_theta, lam, grad_outputs=q_star.detach(), retain_graph=False
    )[0]
    return direct - indirect


if __name__ == "__main__":
    # 复现第 1 节二维岭回归例子
    L_fn = lambda lam, th: 0.5 * (th[0] - 2.0) ** 2 + 0.5 * (2.0 * th[1] - 2.0) ** 2 + 0.5 * lam * (th ** 2).sum()
    F_fn = lambda lam, th: 0.5 * (th[0] - 1.0) ** 2 + 0.5 * th[1] ** 2

    # 检验点 1：λ = 1.0（精确解析超梯度 = -16/125 = -0.128000）
    lam1 = torch.tensor(1.0, requires_grad=True)
    th1 = torch.tensor([2.0 / 2.0, 4.0 / 5.0], requires_grad=True)
    hg_cg1 = implicit_hypergrad(L_fn, F_fn, lam1, th1, method="cg", K=2)
    print(f"[λ=1.0] CG(K=2)={hg_cg1.item():.6f}  (exact=-0.128000)")

    # 检验点 2：λ = 0.5（两维梯度均非零，精确值 = -0.471879，对比 Neumann vs CG 收敛速度）
    lam05 = torch.tensor(0.5, requires_grad=True)
    th05 = torch.tensor([2.0 / 1.5, 4.0 / 4.5], requires_grad=True)
    for K in (1, 3, 10, 25):
        hg_n = implicit_hypergrad(L_fn, F_fn, lam05, th05, method="neumann", alpha=0.2, K=K)
        print(f"[λ=0.5] Neumann(α=0.2, K={K:2d})={hg_n.item():.6f}")
    hg_cg05 = implicit_hypergrad(L_fn, F_fn, lam05, th05, method="cg", K=2)
    print(f"[λ=0.5] CG(K=2)={hg_cg05.item():.6f}            (exact=-0.471879)")
```

对比 $\lambda = 0.5$ 处的输出一目了然：Neumann（$\alpha = 0.2$）在 $K = 1, 3, 10, 25$ 步依次给出 $-0.246914 \to -0.370074 \to -0.463510 \to -0.471840$，需要二十多步才逼近四位精度；而 CG 在第 $K = 2$ 步直接命中精确值 **$-0.471879$**，零截断误差。

---

## 3．Stackelberg 均衡 vs Nash 均衡：先手看穿对手的代价与红利

把双层优化稍微换个马甲，你就站在了博弈论的大门口：现在有两个玩家，**领导者（Leader）**选 $x \in \mathbb{R}^{d_1}$ 最小化自己的代价 $f(x, y)$，**追随者（Follower）**选 $y \in \mathbb{R}^{d_2}$ 最小化自己的代价 $g(x, y)$。

注意：当 $g$ 就是内层训练损失 $L$、$f$ 就是外层验证损失 $F$ 时，**双层优化就是一个如假包换的 Stackelberg 博弈**；而当 $g = -f$ 时，它退化成经典的**零和极小极大博弈** $\min_x \max_y f(x, y)$。

关键分水岭在于**两个玩家是“同时蒙眼出牌”，还是“有先后手”**：

1. **Nash 均衡 $(x^N, y^N)$（同时出牌）**：双方都把对手的动作当成固定常数，谁单方面改动作都占不到便宜：
   $$
   x^N \in \arg\min_x f(x, y^N), \qquad y^N \in \arg\min_y g(x^N, y).
   $$
   内点一阶必要条件是两个**偏导**同时为零：$\nabla_x f(x^N, y^N) = 0$ 且 $\nabla_y g(x^N, y^N) = 0$。
2. **Stackelberg 均衡 $(x^S, y^S)$（领导者先出牌、预判追随者最优响应）**：领导者先承诺 $x$，追随者看到 $x$ 后给出最优响应 $y^*(x) \in \arg\min_y g(x, y)$；领导者把对手的反应算进账里，最小化 $f(x, y^*(x))$：
   $$
   x^S \in \arg\min_x f\big(x,\, y^*(x)\big), \qquad y^S = y^*(x^S).
   $$
   套用第 1 节的隐函数定理（当 $\nabla_{yy}^2 g \succ 0$ 时），领导者的一阶必要条件不是偏导为零，而是**全导数（Stackelberg 梯度）**为零：
   $$
   \boxed{
   D_x f\big(x, y^*(x)\big) := \nabla_x f(x, y^*) - \nabla_{xy}^2 g(x, y^*)\,\Big(\nabla_{yy}^2 g(x, y^*)\Big)^{-1}\nabla_y f(x, y^*) = 0,
   \qquad \nabla_y g(x, y^*) = 0.
   }
   $$

这意味着**同步梯度下降（Simultaneous GD）**瞄准的是 Nash 均衡（$x$ 只看 $\nabla_x f$，$y$ 只看 $\nabla_y g$）；而 **Stackelberg 梯度算法**（如 Foerster et al., 2018 的 LOLA 与 Fiez et al., 2020 的 Stackelberg 学习动态）让领导者沿着全梯度 $D_x f$ 走，主动利用追随者的响应雅可比 $J := \frac{dy^*}{dx} = -(\nabla_{yy}^2 g)^{-1}\nabla_{yx}^2 g$！

再补齐两个常被略过、但决定局部均衡真伪与算法实现的公式：

1. **二阶局部 Stackelberg 均衡条件（Schur 补 Hessian）**：一阶条件 $D_x f = 0, \nabla_y g = 0$ 只保证了驻点，要确保 $(x^S, y^S)$ 是**严格局部 Stackelberg 均衡**（Fiez et al., 2020; Jin et al., 2020），还必须满足二阶正定条件：追随者处于严格局部极小（$\nabla_{yy}^2 g \succ 0$），且领导者的复合全 Hessian 正定（$D_{xx}^2 f(x^S, y^S) \succ 0$）：
   $$
   D_{xx}^2 f(x, y^*)
   = \nabla_{xx}^2 f + \nabla_{xy}^2 f\, J + J^\top \nabla_{yx}^2 f + J^\top \nabla_{yy}^2 f\, J + \sum_{k=1}^{d_2} \frac{\partial f}{\partial y_k}\frac{d^2 y_k^*}{dx^2} \;\succ\; 0.
   $$
   特别地，在**零和博弈**（$g = -f$）下，追随者驻点 $\nabla_y g = 0$ 自动推出 $\nabla_y f = 0$，最后一项三阶导数彻底归零！把 $J = -(\nabla_{yy}^2 f)^{-1}\nabla_{yx}^2 f$ 代入（注意零和最大化要求 $\nabla_{yy}^2 f = -\nabla_{yy}^2 g \prec 0$），中间三项合并成极其经典的 **Schur 补条件**：
   $$
   \boxed{
   D_{xx}^2 f(x^S, y^S) = \nabla_{xx}^2 f - \nabla_{xy}^2 f\,\big(\nabla_{yy}^2 f\big)^{-1}\nabla_{yx}^2 f \;\succ\; 0
   \qquad (\text{零和情形 } g = -f,\; \nabla_{yy}^2 f \prec 0).
   }
   $$
   （细心的读者会发现：即使 $\nabla_{xx}^2 f$ 本身不是正定的，只要耦合项 $-\nabla_{xy}^2 f(\nabla_{yy}^2 f)^{-1}\nabla_{yx}^2 f \succeq 0$ 足够强，领导者依然可以拥有严格局部极小——这正是“先手稳定化”的二阶根源！）

2. **LOLA 的显式一步展开对手塑形公式**：在多智能体 RL 里，精确求 $(\nabla_{yy}^2 g)^{-1}$ 往往太贵。**LOLA（Learning with Opponent-Learning Awareness, Foerster et al., 2018）**让领导者假设追随者会迈出 1 步梯度下降 $y' = y - \alpha \nabla_y g(x, y)$，然后直接对 $f\big(x, y - \alpha \nabla_y g(x, y)\big)$ 关于 $x$ 求导：
   $$
   \nabla_x f\big(x, y - \alpha \nabla_y g(x, y)\big)
   = \nabla_x f(x, y') - \alpha \nabla_{xy}^2 g(x, y)\,\nabla_y f(x, y')
   \approx \underbrace{\nabla_x f(x, y)}_{\text{朴素同步 GD}} - \underbrace{\alpha \nabla_{xy}^2 g(x, y)\,\nabla_y f(x, y)}_{\text{一步对手塑形项}}.
   $$
   拿它和上面的 Stackelberg 全梯度 $D_x f = \nabla_x f - \nabla_{xy}^2 g (\nabla_{yy}^2 g)^{-1} \nabla_y f$ 并排一看就通透了：**LOLA 本质上就是把精确逆 Hessian $(\nabla_{yy}^2 g)^{-1}$ 粗略替换成 $\alpha I$ 的 $K = 1$ 阶 Neumann / 一步展开近似！**

### 手算对比：同一个二次博弈，Stackelberg 与 Nash 差出多远？

看一个极简的双寡头产量竞争（Cournot vs Stackelberg）模型：两家公司分别决定产量 $x, y \ge 0$，市场出清价 $p = 12 - x - y$（零边际成本），各自想最小化**负利润**：

$$
f(x, y) = -x(12 - x - y) = x^2 + xy - 12x,
\qquad
g(x, y) = -y(12 - x - y) = y^2 + xy - 12y.
$$

- **同时出牌（Nash 均衡）**：
  $$
  \begin{cases}
  \nabla_x f = 2x + y - 12 = 0, \\
  \nabla_y g = 2y + x - 12 = 0
  \end{cases}
  \implies (x^N, y^N) = (4,\, 4).
  $$
  双方代价都是 $f(4, 4) = g(4, 4) = \mathbf{-16}$（各自赚 $16$）。

- **先手博弈（Stackelberg 均衡）**：
  1. 先解追随者最优响应：$\nabla_y g = 2y + x - 12 = 0 \implies y^*(x) = 6 - \frac{1}{2}x$，响应斜率 $\frac{dy^*}{dx} = -\frac{1}{2}$。（用 IFT 公式对账：$\nabla_{yy}^2 g = 2$，$\nabla_{yx}^2 g = 1$，故 $-2^{-1}\cdot 1 = -\frac{1}{2}$。）
  2. 写领导者的 Stackelberg 全导数（注意 $\nabla_y f = x$）：
     $$
     D_x f\big(x, y^*(x)\big) = (2x + y^* - 12) + \left(-\frac{1}{2}\right) x.
     $$
     代入 $y^* = 6 - \frac{1}{2}x$：
     $$
     D_x f = 2x + \left(6 - \frac{1}{2}x\right) - 12 - \frac{1}{2}x = x - 6 = 0 \implies x^S = \mathbf{6}, \quad y^S = y^*(6) = \mathbf{3}.
     $$
  3. 结算利润：领导者代价 $f(6, 3) = \mathbf{-18}$（利润从 $16$ 涨到 $18$！），追随者代价 $g(6, 3) = \mathbf{-9}$（利润从 $16$ 腰斩到 $9$！）。
4. 顺手验一下二阶充分条件：$\nabla_{yy}^2 g = 2 > 0$，且因 $y^*(x) = 6 - \frac{1}{2}x$ 是线性函数，$\frac{d^2 y^*}{dx^2} = 0$，代入全 Hessian 公式得 $D_{xx}^2 f = 2 + 1\cdot(-\frac{1}{2}) + (-\frac{1}{2})\cdot 1 + 0 = \mathbf{1 > 0}$，确为严格全局 Stackelberg 均衡。

最耐人寻味的是**站在 Nash 均衡点 $(4, 4)$ 往下看**：此时普通偏导 $\nabla_x f(4, 4) = 0$，同步梯度下降会觉得“已经最优了、别动”；但 Stackelberg 全导数 $D_x f(4, 4) = 0 + (-\frac{1}{2})\cdot 4 = \mathbf{-2 \ne 0}$ 明确喊你继续加产量——因为领导者看穿了“我多产 1 份，对手为了保利润不得不乖乖减产 0.5 份”。

### 反例：非凸-非凹零和博弈里，Nash 甚至不存在，Stackelberg 却稳稳存在

有人可能会想：“如果换成零和博弈 $g = -f$，是不是 $\min_x \max_y f = \max_y \min_x f$，Nash 和 Stackelberg 就一样了？”

**只有 $f$ 关于 $x$ 凸、关于 $y$ 凹（凸-凹博弈）时，von Neumann / Sion 极小极大定理才保证两者重合！** 一旦进入深度学习常见的非凸-非凹零和博弈（如 GAN 或对抗 RLHF），先手顺序会彻底改变解的存在性。

看一个 1 维反例：$f(x, y) = (x - y)^2$，约束 $x, y \in [-1, 1]$，其中 $x$ 最小化、$y$ 最大化（注意 $f$ 关于最大化变量 $y$ 是**凸的**而不是凹的）：
- **先 $x$ 后 $y$（Stackelberg）**：无论 $x \in [-1, 1]$ 怎么选，$\max_{y \in [-1, 1]} (x - y)^2 = (|x| + 1)^2$，它在 $x^S = 0$ 处取到最小值 $\mathbf{1}$（追随者选 $y^S = \pm 1$）。
- **先 $y$ 后 $x$**：无论 $y$ 选什么，$x$ 只要贴着选 $x = y$ 就能把 $(x-y)^2$ 压成 $0$，所以 $\max_y \min_x f(x, y) = \mathbf{0} < 1$。
- **纯策略 Nash 均衡根本不存在**：在 $(0, 1)$ 上 $x$ 想跑到 $1$ 追平；等 $x$ 到了 $1$，$y$ 马上跳到 $-1$ 拉开距离——永无宁日。

这也是为什么在 GAN（生成器 vs 判别器）和对抗对齐里，**谁更新得更快、谁充当追随者**，直接决定了系统收敛到的均衡概念（Jin et al., 2020 把它精准命名为**局部极小极大均衡 Local Minimax / Stackelberg Equilibrium**）。

---

## 4．极小极大动力学：为什么同步梯度下降-上升会向外螺旋发散？

即便 Nash 均衡和 Stackelberg 均衡恰好重合在同一个点，**能不能靠梯度算法走过去**完全是另一码事。

拿极小极大博弈里最干净的骨架——双线性零和博弈开刀：

$$
\min_{x \in \mathbb{R}^{d_1}} \max_{y \in \mathbb{R}^{d_2}} \; f(x, y) = x^\top A y,
\qquad \text{以及它的 1 维原型} \qquad
f(x, y) = xy.
$$

在 1 维原型 $f(x, y) = xy$ 里，唯一均衡点就是原点 $(x^*, y^*) = (0, 0)$。现在把**同步梯度下降-上升（Gradient Descent-Ascent, GDA）**放上去，看看连续时间和离散时间分别发生什么灾难。

### 连续时间 GDA：纯虚特征值，绕圆永不收敛

在连续时间下，$x$ 沿着 $-\nabla_x f = -y$ 下降，$y$ 沿着 $+\nabla_y f = +x$ 上升。记合并状态向量 $z = \begin{pmatrix} x \\ y \end{pmatrix}$：

$$
\dot{z} = \begin{pmatrix} \dot{x} \\ \dot{y} \end{pmatrix} = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} x \\ y \end{pmatrix} = J z.
$$

算一下反对称矩阵 $J$ 的特征值（参考 [微积分 10 · 微分方程、数值方法与复习](/posts/%E6%95%B0%E5%AD%A6/%E5%BE%AE%E7%A7%AF%E5%88%86/10-%E5%BE%AE%E5%88%86%E6%96%B9%E7%A8%8B%E3%80%81%E6%95%B0%E5%80%BC%E6%96%B9%E6%B3%95%E4%B8%8E%E5%A4%8D%E4%B9%A0/)）：

$$
\det(\mu I - J) = \mu^2 + 1 = 0 \implies \mu = \pm i.
$$

特征值全是**纯虚数**，实部严格等于 $0$——系统没有任何阻尼！直接求“到原点距离平方”的时间导数就能一眼证实：

$$
\frac{d}{dt}\left(\frac{1}{2}\|z(t)\|_2^2\right) = x\dot{x} + y\dot{y} = x(-y) + y(x) \equiv 0.
$$

（对一般高维双线性博弈 $f(x, y) = x^\top A y$ 完全一样：$\frac{d}{dt}\big(\frac{1}{2}\|x\|^2 + \frac{1}{2}\|y\|^2\big) = -x^\top A y + y^\top A^\top x \equiv 0$。）

于是 $\|z(t)\|_2 \equiv \|z(0)\|_2$ 恒定不变：连续时间 GDA 永远围着原点转圆圈，**死活进不了 $(0, 0)$**。

### 离散时间 Euler GDA：无论步长多小，一律向外螺旋发散！

一上计算机写离散步长 $\eta > 0$，事情从“原地转圈”直接恶化成**指数级发散**：

$$
x_{t+1} = x_t - \eta y_t, \qquad y_{t+1} = y_t + \eta x_t
\quad \Longleftrightarrow \quad
z_{t+1} = (I + \eta J) z_t = \begin{pmatrix} 1 & -\eta \\ \eta & 1 \end{pmatrix} z_t.
$$

两行代数展开 $\|z_{t+1}\|_2^2$，交叉项正好抵消：

$$
\|z_{t+1}\|_2^2 = (x_t - \eta y_t)^2 + (y_t + \eta x_t)^2
= (x_t^2 - 2\eta x_t y_t + \eta^2 y_t^2) + (y_t^2 + 2\eta x_t y_t + \eta^2 x_t^2)
= (1 + \eta^2)(x_t^2 + y_t^2).
$$

$$
\boxed{
\|z_{t+1}\|_2^2 = (1 + \eta^2)\|z_t\|_2^2 = (1 + \eta^2)^{t+1}\|z_0\|_2^2.
}
$$

（矩阵特征值角度：$(I + \eta J)$ 的特征值是 $1 \pm i\eta$，模长 $\sqrt{1 + \eta^2} > 1$。）

**手算一组数字感受有多惨**：从 $z_0 = (1, 0)^\top$ 出发，取看起来挺温和的步长 $\eta = 0.5$：
- 第 1 步：$z_1 = (1,\; 0.5)^\top$，$\|z_1\|_2^2 = 1.25$；
- 第 2 步：$z_2 = (0.75,\; 1.0)^\top$，$\|z_2\|_2^2 = 1.5625 = 1.25^2$；
- 跑 20 步：$\|z_{20}\|_2^2 = 1.25^{20} \approx \mathbf{86.74}$，半径已经膨胀了近 $10$ 倍！

这和单目标最小化有本质区别：单目标梯度下降只要把步长 $\eta$ 调小就能收敛；但在纯双线性极小极大博弈里，**对任意 $\eta > 0$，都有 $1 + \eta^2 > 1$——把学习率调到 $10^{-6}$ 也挡不住它向外螺旋炸飞**，只是炸得慢一点而已！

### 救场方案 A：外梯度（Extragradient）与乐观梯度（OGDA）

Euler 法为什么往外甩？因为圆弧的切线天生指向圆外，沿当前点的切线直着迈一步必然把半径拉长。Korpelevich（1976）提出的**外梯度法（Extragradient, EG）**用一个极其聪明的“先探路、再迈步”把它掰回圆内：

1. **外推探路步**：先试走一步到预测点 $\tilde{z}_t = z_t + \eta J z_t = (I + \eta J) z_t$；
2. **正式校正步**：用**预测点 $\tilde{z}_t$ 处的梯度**，回到原点 $z_t$ 正式迈出这一步：
   $$
   z_{t+1} = z_t + \eta J \tilde{z}_t = z_t + \eta J(I + \eta J) z_t = \big(I + \eta J + \eta^2 J^2\big) z_t.
   $$

代入 $f(x, y) = xy$ 的反对称矩阵，算出 $J^2 = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}\begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix} = \begin{pmatrix} -1 & 0 \\ 0 & -1 \end{pmatrix} = -I$！

看那个凭空长出来的二阶项 $+\eta^2 J^2 = -\eta^2 I$——**它正好是一个指向原点的径向阻尼力！** 外梯度的更新矩阵变成：

$$
M_{\text{EG}} = (1 - \eta^2) I + \eta J = \begin{pmatrix} 1 - \eta^2 & -\eta \\ \eta & 1 - \eta^2 \end{pmatrix}.
$$

再算一次模长平方，交叉项照样抵消：

$$
\|z_{t+1}\|_2^2 = \Big((1 - \eta^2)^2 + \eta^2\Big)\|z_t\|_2^2
\implies
\boxed{
\|z_{t+1}\|_2^2 = (1 - \eta^2 + \eta^4)\|z_t\|_2^2.
}
$$

检查什么时候严格收缩：$1 - \eta^2 + \eta^4 < 1 \iff \eta^2(\eta^2 - 1) < 0 \iff \mathbf{0 < \eta < 1}$！

**用刚才同一个初始点 $z_0 = (1, 0)^\top$ 和步长 $\eta = 0.5$ 对账**：
- 探路点 $\tilde{z}_0 = (1,\; 0.5)^\top$；
- 校正步 $z_1 = (1 - 0.5 \times 0.5,\; 0 + 0.5 \times 1)^\top = (0.75,\; 0.5)^\top$，$\|z_1\|_2^2 = 0.5625 + 0.25 = \mathbf{0.8125}$；
- 跑 20 步：$\|z_{20}\|_2^2 = 0.8125^{20} \approx \mathbf{0.0157}$，指数级缩回 $(0, 0)$！

外梯度唯一的额外代价是每步要算 2 次梯度（一次在 $z_t$、一次在 $\tilde{z}_t$）。**乐观梯度下降-上升（Optimistic GDA, OGDA）**用“上一步的梯度”代替探路步，每步只需 **1 次**梯度计算：

$$
z_{t+1} = z_t + 2\eta F(z_t) - \eta F(z_{t-1}) \qquad \big(\text{记 } F(z) = (-\nabla_x f, \nabla_y f)^\top\big).
$$

不要靠“$O(\eta^2)$ 近似”含糊带过——我们在双线性原型 $F(z) = J z$ 上直接写出它的**精确两步特征多项式与精确稳定区间**！因为反对称矩阵 $J$ 的两个特征值为 $\pm i$，切到 $J$ 的特征基下，原递推解耦成两条标量二阶复递推 $w_{t+1} = (1 \pm 2i\eta) w_t \mp i\eta w_{t-1}$。代入 $w_t = \lambda^t$，得到精确特征方程：

$$
\boxed{
\lambda^2 - (1 \pm 2i\eta)\lambda \pm i\eta = 0.
}
$$

算一下它的判别式，会发生一个漂亮的虚部全消奇迹：

$$
\Delta_{\text{OGDA}} = (1 \pm 2i\eta)^2 - 4(\pm i\eta) = 1 \pm 4i\eta - 4\eta^2 \mp 4i\eta = 1 - 4\eta^2 \in \mathbb{R}!
$$

由此直接写出所有步长 $\eta > 0$ 下的**精确谱半径 $\rho_{\text{OGDA}}(\eta) = \max(|\lambda_1|, |\lambda_2|)$**：
- **当 $0 < \eta \le \frac{1}{2}$**：$\sqrt{1 - 4\eta^2}$ 为实数，两根为 $\lambda_{1,2} = \frac{1 \pm \sqrt{1 - 4\eta^2}}{2} \pm i\eta$，最大模长平方化简后恰好是
  $$
  \rho_{\text{OGDA}}(\eta)^2 = \left(\frac{1 + \sqrt{1 - 4\eta^2}}{2}\right)^2 + \eta^2 = \frac{1 + \sqrt{1 - 4\eta^2}}{2} < 1.
  $$
  特别地，在临界点 **$\eta^* = \frac{1}{2}$** 处，谱半径取得全局最小值 **$\rho_{\text{OGDA}}(0.5) = \frac{1}{\sqrt{2}} \approx 0.7071$**（比同一 $\eta = 0.5$ 下外梯度法的 $\rho_{\text{EG}} = \sqrt{13}/4 \approx 0.9014$ 还快一大截，且每次迭代只花 1 次梯度计算！）。
- **当 $\eta > \frac{1}{2}$**：$\sqrt{1 - 4\eta^2} = i\sqrt{4\eta^2 - 1}$，较大根的模长平方变成 $\rho^2 = \frac{1}{4} + \left(\eta + \frac{\sqrt{4\eta^2 - 1}}{2}\right)^2$。令 $\rho^2 = 1$ 得 $\eta + \frac{\sqrt{4\eta^2 - 1}}{2} = \frac{\sqrt{3}}{2} \implies 4\eta^2 - 1 = 3 - 4\sqrt{3}\eta + 4\eta^2 \implies \eta = \frac{1}{\sqrt{3}}$。

综上，OGDA 在 $f(x, y) = xy$ 上的**精确充要稳定步长范围**是：

$$
\boxed{
0 < \eta < \frac{1}{\sqrt{3}} \approx 0.57735,
\qquad
\text{最优步长 } \eta^* = \frac{1}{2} \;\big(\rho = 1/\sqrt{2} \approx 0.7071\big).
}
$$

既省了一半梯度开销，又把收敛率拉到极致，这正是 OGDA 成为现代 GAN 与大规模零和自博弈标配稳定器的硬核原因。

### 救场方案 B：双时间尺度 GDA（$\eta_y \gg \eta_x$）——精确 Jury 稳定域与硬边界

另一条在 GAN（TTUR, Heusel et al., 2017）、Actor-Critic 和双层优化里同样高频的思路，是拉大快慢步长比 $\tau = \eta_y / \eta_x \gg 1$，让内层最大化玩家 $y$ 跑得比 $x$ 快得多，把极小极大问题重新拉回 Stackelberg 结构。

但这里藏着一个**很多人容易说漏嘴的硬边界**：

- **如果内层没有任何曲率（纯双线性 $f(x, y) = xy$，$\mu = 0$）**：非对称步长更新矩阵是 $M = \begin{pmatrix} 1 & -\eta_x \\ \eta_y & 1 \end{pmatrix}$，其行列式 $\det(M) = 1 + \eta_x \eta_y > 1$。既然两个特征值的乘积大于 $1$，至少有一个特征值模长严格大于 $1$——**光靠拉大 $\eta_y / \eta_x$ 救不了纯双线性博弈！**
- **只要给内层加上哪怕很小的强凹正则（例如 KL 惩罚或权重衰减）**：考虑 $f(x, y) = xy - \frac{\mu}{2}y^2$（$\mu > 0$）。此时对任意 $x$，内层有唯一最优响应（慢流形）$y^*(x) = x/\mu$，外层变成强凸函数 $\frac{1}{2\mu}x^2$。在连续时间下（设快慢速率比 $\tau = \eta_y / \eta_x$），$\dot{x} = -y,\; \dot{y} = \tau(x - \mu y)$ 的特征方程为 $\lambda^2 + \tau\mu\lambda + \tau = 0$：实部恒负，且只要 $\tau > 4/\mu^2$，判别式 $\tau(\tau\mu^2 - 4) > 0$，虚部消失、振荡彻底停摆。

下面把对应的**离散时间更新矩阵**的**充要稳定域**一次推透。离散迭代为
$$
x_{t+1} = x_t - \eta_x y_t,
\qquad
y_{t+1} = y_t + \eta_y (x_t - \mu y_t)
\quad \Longleftrightarrow \quad
z_{t+1} = M z_t,
\quad
M = \begin{pmatrix} 1 & -\eta_x \\ \eta_y & 1 - \eta_y \mu \end{pmatrix}.
$$
它的迹、行列式和特征多项式分别是：

$$
\operatorname{tr}(M) = 2 - \eta_y \mu,
\qquad
\det(M) = 1 - \eta_y \mu + \eta_x \eta_y,
\qquad
P(\lambda) = \lambda^2 - \operatorname{tr}(M)\lambda + \det(M).
$$

对二维离散系统，所有特征值严格落在单位圆内（$|\lambda_{1,2}| < 1$）的充要条件是经典的 **$2\times 2$ 离散 Jury 稳定判据**：$\det(M) < 1$、$P(1) > 0$ 且 $P(-1) > 0$（等价于 $\det(M) < 1$ 且 $|\operatorname{tr}(M)| < 1 + \det(M)$）。三条不等式逐条代入：

1. **条件一（$\det(M) < 1$）**：
   $$
   1 - \eta_y \mu + \eta_x \eta_y < 1 \iff \eta_y(\eta_x - \mu) < 0 \iff \mathbf{\eta_x < \mu}.
   $$
2. **条件二（$P(1) = 1 - \operatorname{tr}(M) + \det(M) > 0$）**：
   $$
   1 - (2 - \eta_y\mu) + (1 - \eta_y\mu + \eta_x\eta_y) = \eta_x \eta_y > 0 \qquad (\text{对所有 } \eta_x, \eta_y > 0 \text{ 自动成立}).
   $$
3. **条件三（$P(-1) = 1 + \operatorname{tr}(M) + \det(M) > 0$）**：
   $$
   1 + (2 - \eta_y\mu) + (1 - \eta_y\mu + \eta_x\eta_y) = 4 - \eta_y(2\mu - \eta_x) > 0.
   $$
   因为条件一已保证 $\eta_x < \mu \implies 2\mu - \eta_x > \mu > 0$，直接除过去得到快变量步长的精确上界：

$$
\boxed{
\rho(M) < 1 \quad \Longleftrightarrow \quad \eta_x < \mu \quad \text{且} \quad \eta_y < \frac{4}{2\mu - \eta_x}.
}
$$

再顺手算一下特征方程的判别式 $\Delta = \operatorname{tr}(M)^2 - 4\det(M)$：
$$
\Delta = (2 - \eta_y\mu)^2 - 4(1 - \eta_y\mu + \eta_x\eta_y) = \eta_y(\eta_y\mu^2 - 4\eta_x).
$$
令人惊叹的几何结构浮出水面：
- **判别式分界线 $\eta_y = \frac{4\eta_x}{\mu^2}$（即 $\tau = \frac{\eta_y}{\eta_x} = \frac{4}{\mu^2}$）正好与 Jury 上界双曲线 $\eta_y = \frac{4}{2\mu - \eta_x}$ 相切于右顶角 $(\mu, 4/\mu)$！**
- 这条切线把精确 Jury 稳定域干净利落地劈成两半：下方三角形（$\tau < 4/\mu^2$）是**复特征值阻尼振荡区**；上方区域（$\tau > 4/\mu^2$）是**纯实特征值无振荡区**（其中满足 $\det(M) > 0 \iff \eta_y < \frac{1}{\mu - \eta_x}$ 时两实根均严格为正，实现彻底的单调衰减）。

![双时间尺度 GDA 在 μ=0.2 时的精确 Jury 稳定域，划分纯实特征值无振荡区、复特征值阻尼振荡区与发散不稳定区，并标出三组测试点](/notes-assets/97ce7b25473f1f48618073ff.svg)

代一组实数（取弱正则 $\mu = 0.2$，慢流形 $y^*(x) = 5x$，临界比 $4/\mu^2 = 100$）亲眼对比图中的三个测试点：
1. **点 A · 同步同速 $\eta_x = \eta_y = 0.5$**：直接撞穿右边界 $\eta_x = 0.5 > \mu = 0.2$，$\det(M) = 1.15 > 1$，特征值 $0.95 \pm 0.4975i$，模长 $\sqrt{1.15} \approx \mathbf{1.0724 > 1}$——**即使有 $\mu = 0.2$ 正则，只要 $\eta_x \ge \mu$，同速 GDA 照样螺旋发散！**
2. **点 B · 中等时间尺度分离 $\eta_x = 0.05, \eta_y = 2.0$（$\tau = 40 < 100$）**：落在下方蓝色三角形里（$0.05 < 0.2$ 且 $2.0 < 4/0.35 \approx 11.43$），特征值 $0.8 \pm 0.2449i$，模长 $\sqrt{0.7} \approx \mathbf{0.8367 < 1}$，阻尼振荡收拢。
3. **点 C · 充分时间尺度分离 $\eta_x = 0.02, \eta_y = 4.0$（$\tau = 200 > 100$）**：落在上方青色纯实特征值区（且 $\det(M) = 0.28 > 0$），判别式 $\Delta = 0.32 > 0$，两个特征值变成**正实数** $\mathbf{0.8828}$ 和 $\mathbf{0.3172}$——旋转振荡彻底消失，系统单调几何收敛到 $(0, 0)$！

### 逐步轨迹对账表与相图：同速外旋 vs 双时间尺度贴近慢流形

从同一初值 $z_0 = (1, 0)^\top$ 出发，在 $f(x, y) = xy - 0.1y^2$（$\mu = 0.2$，慢流形 $y^* = 5x$）上逐轮追踪点 A 与点 C 的精确数值轨迹：

| 步数 $t$ | 同速 $(0.5, 0.5)$：$x_t$ | 同速：$y_t$ | 同速：$\|z_t\|_2$ | 双时间尺度 $(0.02, 4.0)$：$x_t$ | 双时间尺度：$y_t$ | 双时间尺度：$\|z_t\|_2$ | 距慢流形 $\|y_t - 5x_t\|$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $0$ | $+1.0000$ | $+0.0000$ | $1.0000$ | $+1.0000$ | $+0.0000$ | $1.0000$ | $5.0000$ |
| $1$ | $+1.0000$ | $+0.5000$ | $1.1180$ | $+1.0000$ | $+4.0000$ | $4.1231$ | $1.0000$ |
| $2$ | $+0.7500$ | $+0.9500$ | $1.2104$ | $+0.9200$ | $+4.8000$ | $4.8874$ | $0.2000$ |
| $3$ | $+0.2750$ | $+1.2300$ | $1.2604$ | $+0.8240$ | $+4.6400$ | $4.7126$ | $0.5200$ |
| $4$ | $-0.3400$ | $+1.2445$ | $1.2901$ | $+0.7312$ | $+4.2240$ | $4.2868$ | $0.5680$ |
| $5$ | $-0.9622$ | $+0.9500$ | $1.3522$ | $+0.6467$ | $+3.7696$ | $3.8247$ | $0.5360$ |
| $10$ | $+0.0233$ | $-2.0089$ | $2.0090$ | $+0.3472$ | $+2.0338$ | $2.0632$ | $0.2978$ |

注意表里一个极具启发性的细节：双时间尺度在前两步的欧氏范数 $\|z_t\|_2$ 先从 $1.00$ **瞬间冲高到 $4.89$**——千万别误以为它要发散了！那是因为快变量 $y$ 正用 $2$ 步时间从 $0$ 垂直跃迁到慢流形 $y^* = 5x$ 上（距离 $|y_t - 5x_t|$ 从 $5.0$ 瞬间砸到 $0.20$）；从 $t = 2$ 起，轨迹牢牢锁在离散慢特征向量方向（斜率 $y/x = \frac{1 - \lambda_1}{\eta_x} \approx 5.86$，比静态慢流形 $5.0$ 略陡是因为有限步长 $\eta_x = 0.02$ 带来的 1 步滞后），随后以恒定公比 $\lambda_1 = 0.8828$ 无振荡地笔直滑回原点（到 $t = 30$ 时已缩至 $\|z_{30}\|_2 = 0.1707$）。相反，同速更新的 $(x_t, y_t)$ 符号反复翻转、半径越转越大。

![极小极大博弈三联相图：对比 Euler GDA 外旋发散、Extragradient 与 OGDA 探路内旋收缩，以及双时间尺度贴近慢流形 y*=5x 单调收敛到原点](/notes-assets/86a44737683ee3ee33b295d0.svg)

下面给出一段零外部依赖、可直接运行的 Python 仿真代码，一次复现本节四种算法（Euler GDA、Extragradient、OGDA、Two-Timescale GDA）的数值轨迹与谱半径验算：

```python
import math


def simulate_bilinear(eta: float = 0.5, steps: int = 20):
    """在 f(x, y) = xy 上对比 Euler GDA、Extragradient 与 OGDA（初值 z0=(1,0)）。"""
    x_eu, y_eu = 1.0, 0.0
    x_eg, y_eg = 1.0, 0.0
    x_og, y_og = 1.0, 0.0
    px_og, py_og = 1.0, 0.0  # 记录上一步状态供 OGDA 使用

    for t in range(steps):
        # 1. Euler GDA: z_{t+1} = z_t + eta * J z_t
        x_eu, y_eu = x_eu - eta * y_eu, y_eu + eta * x_eu
        # 2. Extragradient: 先探路 z_tilde，再用 z_tilde 的梯度更新 z_t
        tx, ty = x_eg - eta * y_eg, y_eg + eta * x_eg
        x_eg, y_eg = x_eg - eta * ty, y_eg + eta * tx
        # 3. OGDA: z_{t+1} = z_t + 2*eta*F(z_t) - eta*F(z_{t-1})（首步退化为 Euler）
        if t == 0:
            nx, ny = x_og - eta * y_og, y_og + eta * x_og
        else:
            nx = x_og - 2 * eta * y_og + eta * py_og
            ny = y_og + 2 * eta * x_og - eta * px_og
        px_og, py_og = x_og, y_og
        x_og, y_og = nx, ny

    print(f"Bilinear f=xy (eta={eta}, T={steps}):")
    print(f"  Euler ||z_T|| = {math.hypot(x_eu, y_eu):.4f}  (理论值 {(1 + eta**2)**(steps/2):.4f})")
    print(f"  EG    ||z_T|| = {math.hypot(x_eg, y_eg):.4f}  (理论值 {(1 - eta**2 + eta**4)**(steps/2):.4f})")
    print(f"  OGDA  ||z_T|| = {math.hypot(x_og, y_og):.4f}  (ρ_OGDA(0.5) = 0.7071)")


def simulate_two_timescale(eta_x: float, eta_y: float, mu: float = 0.2, steps: int = 10):
    """在弱正则博弈 f(x, y) = xy - (mu/2)y^2 上运行双时间尺度 GDA。"""
    x, y = 1.0, 0.0
    print(f"\nRegularized f=xy-0.1y^2 (eta_x={eta_x}, eta_y={eta_y}, mu={mu}):")
    for t in range(steps + 1):
        if t in (0, 1, 2, 3, 4, 5, 10):
            print(f"  t={t:2d}: x={x:+7.4f}, y={y:+7.4f}, ||z||={math.hypot(x, y):6.4f}, |y-5x|={abs(y - x/mu):6.4f}")
        x, y = x - eta_x * y, y + eta_y * (x - mu * y)


if __name__ == "__main__":
    simulate_bilinear(eta=0.5, steps=20)        # Euler=9.3132, EG=0.1254, OGDA=0.0145
    simulate_two_timescale(0.5, 0.5, mu=0.2)    # 同速发散：t=10 时 ||z||=2.0090
    simulate_two_timescale(0.02, 4.0, mu=0.2)   # 双时间尺度：t=2 贴近慢流形，随后单调收敛
```

记住这条刚性结论：**双时间尺度稳定化必须同时具备两个条件——内层足够快且不超 Jury 上界（$\eta_x < \mu$ 且 $\eta_y < \frac{4}{2\mu - \eta_x}$）以及内层有正曲率锚定（$\mu > 0$）**。缺了后一条，稳定域的右边界 $\eta_x < \mu$ 直接坍缩为零，快慢步长再怎么调也稳不住。

---

## 5．复制子动力学与“脚手架-权重”协同进化的稳定性边界

前面第 4 节讨论的是无约束欧氏空间里的梯度流。可策略本身住在概率单纯形 $\Delta^K$ 上！把第 4 节的动力学搬回 [第 01 章](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/) 的概率单纯形上，**负熵镜像上升（Hedge）的连续时间极限，恰好就是演化博弈论里最著名的复制子方程（Replicator Dynamics）**。

### 3 步从第 01 章的 Hedge 推出复制子方程

设当前混合策略 $p \in \Delta^K$，各纯策略的收益向量为 $u(p) \in \mathbb{R}^K$，平均收益记为 $\bar{u}(p) = \sum_{j=1}^K p_j u_j(p)$。按第 01 章的负熵镜像上升（Hedge）公式，取小步长 $\eta = \Delta t > 0$：

$$
p_i(t + \Delta t) = \frac{p_i(t)\exp\!\big(\Delta t\, u_i(p)\big)}{\sum_{j=1}^K p_j(t)\exp\!\big(\Delta t\, u_j(p)\big)}.
$$

1. 把指数做一阶 Taylor 展开 $\exp(\Delta t\, u_j) = 1 + \Delta t\, u_j + O(\Delta t^2)$，先算分母：
   $$
   \sum_{j=1}^K p_j(t)\big(1 + \Delta t\, u_j(p)\big) + O(\Delta t^2) = 1 + \Delta t\, \bar{u}(p) + O(\Delta t^2).
   $$
2. 用 $\frac{1}{1 + \Delta t\, \bar{u}} = 1 - \Delta t\, \bar{u} + O(\Delta t^2)$ 把分子分母合并展开：
   $$
   \begin{aligned}
   p_i(t + \Delta t)
   &= p_i(t)\big(1 + \Delta t\, u_i(p)\big)\big(1 - \Delta t\, \bar{u}(p)\big) + O(\Delta t^2) \\
   &= p_i(t) + \Delta t\, p_i(t)\big(u_i(p) - \bar{u}(p)\big) + O(\Delta t^2).
   \end{aligned}
   $$
3. 移项除以 $\Delta t$，令 $\Delta t \to 0^+$，直接得到**复制子动力学 ODE**：
   $$
   \boxed{
   \dot{p}_i = p_i\big(u_i(p) - \bar{u}(p)\big), \qquad i = 1, \dots, K.
   }
   $$

立刻顺手验一下保概率性：$\sum_{i=1}^K \dot{p}_i = \sum_i p_i u_i - \bar{u}\sum_i p_i = \bar{u} - \bar{u} = 0$，且 $p_i = 0$ 时 $\dot{p}_i = 0$，轨线天然被锁在单纯形里。物理直觉直白得像自然选择：收益高于群体平均水平（$u_i > \bar{u}$）的策略按比例扩张，低于平均水平的萎缩。

### KL 散度作 Lyapunov 函数：剪刀石头布里的闭轨守恒与离散外漂

现在把对称零和**剪刀石头布（RPS）**放进复制子方程里。收益矩阵是反对称矩阵：

$$
A = \begin{pmatrix} 0 & -1 & 1 \\ 1 & 0 & -1 \\ -1 & 1 & 0 \end{pmatrix}, \qquad A^\top = -A.
$$

此时 $u(p) = A p$，平均收益 $\bar{u}(p) = p^\top A p = 0$（因为 $p^\top A p = (p^\top A p)^\top = p^\top A^\top p = -p^\top A p$）。唯一混合 Nash 均衡是均匀策略 $p^* = \left(\frac{1}{3}, \frac{1}{3}, \frac{1}{3}\right)^\top$，满足 $A p^* = 0$。

回想第 4 节里，欧氏 GDA 在双线性博弈上守恒了欧氏 Bregman 散度 $\frac{1}{2}\|z - z^*\|_2^2$；到了概率单纯形上，只要初值落在内部（$p_i(0) > 0$），将复制子方程改写为 $\frac{d}{dt}\log p_i(t) = u_i(p(t)) - \bar{u}(p(t))$ 并对时间积分，立刻得到**单纯形内部不变性**：
$$
p_i(t) = p_i(0)\exp\!\left(\int_0^t \big(u_i(p(s)) - \bar{u}(p(s))\big)\,ds\right) > 0 \qquad (\forall\, t \ge 0).
$$
因此在整条轨线上都可以安全对 $\log p_i(t)$ 求导。**把第 01 章的 KL 散度 $D_{\mathrm{KL}}(p^* \| p(t))$ 当成 Lyapunov 候选函数求时间导数**，奇迹再次重演：

$$
\begin{aligned}
\frac{d}{dt} D_{\mathrm{KL}}\big(p^* \,\|\, p(t)\big)
&= \frac{d}{dt}\sum_{i=1}^3 p_i^* \log\frac{p_i^*}{p_i(t)}
= -\sum_{i=1}^3 p_i^* \frac{\dot{p}_i}{p_i} \\
&= -\sum_{i=1}^3 p_i^* \big(u_i(p) - \bar{u}(p)\big)
= -\langle p^*, A p \rangle + \bar{u}(p)\underbrace{\sum_{i=1}^3 p_i^*}_{= 1}.
\end{aligned}
$$

利用反对称性 $A^\top = -A$：$\langle p^*, A p \rangle = (p^*)^\top A p = -(A p^*)^\top p = 0$，且 $\bar{u}(p) = 0$！于是：

$$
\boxed{
\frac{d}{dt} D_{\mathrm{KL}}\big(p^* \,\|\, p(t)\big) \equiv 0.
}
$$

**连续时间复制子动力学在零和博弈里精确守恒 $D_{\mathrm{KL}}(p^* \| p(t))$！** 轨线沿着 KL 等高线一圈圈永不停歇地做周期巡回（Poincaré 回归），最后一轮迭代（last-iterate）永远不会落进 $p^*$。

**手算验证一下“连续守恒、离散外漂”**：取初始策略 $p_0 = (0.5,\; 0.3,\; 0.2)^\top$。
- 初始 KL 距离：$D_{\mathrm{KL}}(p^* \| p_0) = \frac{1}{3}\log\frac{1/3}{0.5} + \frac{1}{3}\log\frac{1/3}{0.3} + \frac{1}{3}\log\frac{1/3}{0.2} = \frac{1}{3}\log\frac{1}{0.81} \approx \mathbf{0.07024}$。
- 连续导数验零：$u(p_0) = A p_0 = (-0.1,\; +0.3,\; -0.2)^\top$，$\dot{p}_0 = (-0.05,\; +0.09,\; -0.04)^\top$，代入得 $-\frac{1}{3}\left(\frac{-0.05}{0.5} + \frac{0.09}{0.3} + \frac{-0.04}{0.2}\right) = -\frac{1}{3}(-0.1 + 0.3 - 0.2) = \mathbf{0}$。
- **定理（两行 Jensen 不等式证明：零和 RPS 上离散 Hedge 必使 $D_{\mathrm{KL}}(p^* \| p_t)$ 严格递增！）**：设一步离散 Hedge 更新为 $p_{t+1,i} = \frac{p_{t,i} e^{\eta u_i(p_t)}}{Z_t}$，其中配分函数 $Z_t = \sum_{j=1}^3 p_{t,j} e^{\eta u_j(p_t)} = \mathbb{E}_{i \sim p_t}[e^{\eta u_i(p_t)}]$。两行代数直接算出单步 KL 增量：
  $$
  \begin{aligned}
  D_{\mathrm{KL}}(p^* \| p_{t+1}) - D_{\mathrm{KL}}(p^* \| p_t)
  &= \sum_{i=1}^3 p_i^* \log\frac{p_{t,i}}{p_{t+1,i}}
  = \sum_{i=1}^3 p_i^* \big(\log Z_t - \eta u_i(p_t)\big) \\
  &= \log Z_t - \eta \underbrace{\langle p^*, A p_t \rangle}_{= 0}
  = \log \mathbb{E}_{i \sim p_t}\!\big[e^{\eta u_i(p_t)}\big]
  \;>\; \eta\,\mathbb{E}_{i \sim p_t}\!\big[u_i(p_t)\big] = \eta\, p_t^\top A p_t = 0.
  \end{aligned}
  $$
  只要 $p_t \ne p^*$，收益向量 $u(p_t) = A p_t$ 就不恒为常数，由指数函数 $x \mapsto e^x$ 的严格凸性与 Jensen 不等式，严格大于号对**任意步长 $\eta > 0$** 永远成立！
- **数值对账**：用步长 $\eta = 1.0$ 从 $p_0 = (0.5, 0.3, 0.2)^\top$ 做一次离散 Hedge 更新：
  - 未归一化权重：$0.5 e^{-0.1} \approx 0.45242$，$0.3 e^{+0.3} \approx 0.40496$，$0.2 e^{-0.2} \approx 0.16375$，配分函数 $Z_0 \approx 1.02112$；
  - 归一化得 $p_1 \approx (0.44306,\; 0.39658,\; 0.16036)^\top$；
  - 新的 KL 距离：$D_{\mathrm{KL}}(p^* \| p_1) \approx \mathbf{0.09114} > 0.07024$，增量 $0.09114 - 0.07024 = \mathbf{0.02090}$，与公式预言的 $\log Z_0 = \log(1.02112) = \mathbf{0.02090}$ 严丝合缝！

就像欧氏空间的 Euler GDA 会向外螺旋发散一样，单纯形上的离散 Hedge 在零和循环博弈里会**一圈圈贴向单纯形边界**，最终走向极端确定性策略的剧烈切换——除非加入**乐观镜像下降（OMD）**、**历史平均（Fictitious Play）**，或加上**熵/KL 锚定正则**把纯虚特征值往左半平面拉进去。

### 回到大模型与 Agent：脚手架（Harness）-权重协同进化的稳定性边界

现在把第 1 节到第 5 节的数学全部对齐到当代 LLM / Agent 自进化系统的核心难题：**同时演化外层脚手架/提示词/奖励评判器 $\lambda$ 与内层模型权重 $\theta$**。在具体落地前，先把三类最典型的真实工程系统精确映射进我们的双层 / Stackelberg 框架：

| 真实 LLM / Agent 协同进化系统 | 外层慢变量 $\lambda$（Leader） | 内层快变量 $\theta$（Follower） | 内层正曲率锚定（$\mu > 0$） | 典型失稳现象 |
|---|---|---|---|---|
| **在线 / 迭代 RLHF** | 奖励模型 $R_\lambda$ 参数或偏好判定准则 | 策略模型 $\pi_\theta$（PPO / GRPO 权重） | $\beta D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$（$\beta \in [0.01, 0.05]$） | 策略钻 RM 空子 $\leftrightarrow$ RM 追着打补丁的红皇后振荡 |
| **提示词/脚手架演化 + 权重微调**（如 **DSPy / MIPRO / GEPA** + **GRPO / LoRA**） | 系统提示词、Few-shot 示例、工具路由与验证脚手架 | 内层 LoRA / RL 策略权重 | KL 惩罚 $\beta \in [0.01, 0.05]$ + LoRA 秩/权重衰减 | 脚手架过拟合瞬态权重快照（短视偏差） |
| **代码演化与脚手架内化**（如 **AlphaEvolve** 管线） | 外层演化搜索生成的算法/验证脚手架与评估模板 | 内层提议模型 / 蒸馏学生权重 | 锚定参考分布与留出基准测试集 | 过拟合代理评测器、退化为不可泛化的特化补丁 |

![左：剪刀石头布概率单纯形上的连续复制子 KL 守恒闭轨与离散 Hedge 外漂轨迹；右：大模型脚手架-权重双时间尺度协同进化架构与两条失稳红线](/notes-assets/cee3aa4d90b8f1019efa7c7b.svg)

把这套双循环抽象成奇异摄动（Singular Perturbation / 快慢动力系统）方程：

$$
\begin{cases}
\dot{\lambda} = -\varepsilon\, \widehat{\nabla}_\lambda F(\lambda, \theta) & \text{（外层脚手架/规则：慢变量，学习率比例 } \varepsilon = \eta_{\text{outer}}/\eta_{\text{inner}}\text{）}, \\
\dot{\theta} = -\nabla_\theta L(\lambda, \theta) & \text{（内层策略权重：快变量）}.
\end{cases}
$$

为什么工程里把外层提示词/评判器和内层 LoRA/RL 权重**按同一节奏同时改**（$\varepsilon \sim 1$），往往要么原地震荡、要么很快出现 Reward Hacking？前四节已经给出了三条精准的数学诊断：

1. **内层未收敛导致的短视截断偏差（第 1–2 节）**：外层超梯度成立的前提是 $\theta \approx \theta^*(\lambda)$（落在慢流形 $\nabla_\theta L = 0$ 上），且内层误差会被放大 $O(\kappa \cdot \|\hat{\theta} - \theta^*\|_2)$。如果内层只跑了一两步，外层就急着改脚手架或奖励配比，相当于用极小 $K$ 做截断展开——外层优化的不是“哪种脚手架能训出好权重”，而是“哪种脚手架在当前瞬态权重 $\theta_t$ 上刷分最快”，导致脚手架过拟合当前模型快照。
2. **反对称耦合驱动的红皇后循环（第 4–5 节）**：一旦外层验证器/对手模型与内层策略之间出现对抗张力（内层钻外层评分规则的空子、外层打补丁堵空子），联合雅可比矩阵里会出现强反对称块 $\nabla_{\lambda\theta}^2$。在无阻尼、同时间尺度的离散更新下，系统会像 $f(x, y) = xy$ 或剪刀石头布一样陷入循环振荡甚至向外发散，账面训练分起伏剧烈，真实能力却原地踏步。
3. **撤掉 KL 锚定摧毁双时间尺度条件（第 4 节 + 第 01 章）**：第 4 节的 Jury 稳定域刚刚证明，双时间尺度稳定化要求 $\eta_x < \mu$——右边界严格取决于内层正曲率 $\mu > 0$。在 LLM 后训练里，这个 $\mu > 0$ 主要就靠 [第 01 章](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/) 的 KL 惩罚 $\beta D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 提供！如果为了“冲高分”把 $\beta$ 压到 $0$（等价于 $\mu \to 0$），整个 Jury 稳定域瞬间塌成空集，内层策略在快时间尺度上会滑向极端脆弱的 Reward Hacking 边界解，再慢的外层更新也拉不回来。

对应地，数学直接给出三条带具体工程参数护栏的协同进化设计法则：
- **严格的时间尺度分离（$\varepsilon \ll 1$）**：每轮冻结外层脚手架/提示词或 RM 规则 $\lambda$，让内层 GRPO / LoRA 至少连续执行 **$50\text{–}200$ 步**权重更新以逼近慢流形 $\theta^*(\lambda)$，再做 1 次低频外层改写（以 Stackelberg 领导者节奏推进）；
- **保住内层正曲率锚点（$\beta \in [0.01, 0.05]$）**：内层 RL/蒸馏始终保留适度的 KL 惩罚系数（或近端信任域），确保 $\nabla_{\theta\theta}^2 L \succ 0$，这是 Jury 稳定域非空和隐函数 $\theta^*(\lambda)$ 连续可微的共同前提；
- **留出评估 + 阻尼外环更新**：外层脚手架/提示词选择（如 DSPy/MIPRO/GEPA 候选筛选）必须基于**独立留出验证集**（防过拟合内层训练噪声，对应第 1 节验证损失 $F$ 与训练损失 $L$ 的分离），并用外梯度/乐观更新或**历史对手/检查点池平均**吃掉残余的旋转分量。

---

## 6．概念自测题

**题一（双层优化与超梯度手算）：** 考虑 1 维岭回归双层问题：内层训练损失 $L(\lambda, \theta) = \frac{1}{2}(\theta - 3)^2 + \frac{\lambda}{2}\theta^2$（$\lambda > 0$），外层验证损失 $F(\lambda, \theta) = \frac{1}{2}(\theta - 1)^2$。
1. 在 $\lambda = 1$ 处，先求 $\theta^*(1)$，再用隐函数超梯度公式逐步计算 $\nabla_{\theta\theta}^2 L$、$\nabla_{\theta\lambda}^2 L$、$\nabla_\theta F$ 与超梯度 $\nabla_\lambda \mathcal{F}(1)$；
2. 把 $\theta^*(\lambda)$ 的闭式解直接代入 $F$ 求导验证结果一致，并解出使验证损失为零的全局最优超参数 $\lambda^*$。

**题二（Neumann 级数收敛边界与截断）：** 已知内层 Hessian $H = \begin{pmatrix} 1 & 0 \\ 0 & 4 \end{pmatrix}$，外层梯度 $v = \begin{pmatrix} 1 \\ 4 \end{pmatrix}$（精确解 $H^{-1}v = (1, 1)^\top$）。
1. 求 Neumann 级数 $\alpha \sum_{k=0}^\infty (I - \alpha H)^k v$ 收敛的步长 $\alpha$ 的精确范围；
2. 分别取 $\alpha = 0.25$ 与 $\alpha = 0.6$，手算 $K = 2$ 项截断近似 $q_2^{\text{Neumann}} = \alpha\big(v + (I - \alpha H)v\big)$，并解释为什么 $\alpha = 0.6$ 的第二维已经变号跑飞。

**题三（Stackelberg 均衡 vs Nash 均衡）：** 设两玩家二次博弈的代价函数分别为

$$
f(x, y) = \frac{1}{2}(x - y)^2 + \frac{1}{2}x^2, \qquad g(x, y) = \frac{1}{2}(y - x - 2)^2.
$$

1. 分别求同时出牌的 **Nash 均衡** $(x^N, y^N)$ 和以 $x$ 为领导者的 **Stackelberg 均衡** $(x^S, y^S)$；
2. 比较领导者在两种均衡下的代价 $f(x^N, y^N)$ 与 $f(x^S, y^S)$，并计算在 Nash 均衡点 $(x^N, y^N)$ 处的 Stackelberg 全导数 $D_x f$。

**题四（双线性极小极大与外梯度收缩条件）：** 考虑零和博弈 $f(x, y) = 2xy$，从 $z_0 = (1, 0)^\top$ 出发，步长取 $\eta = 0.25$。
1. 手算 1 步标准离散 Euler GDA 后的 $z_1$ 与 $\|z_1\|_2^2$；
2. 手算 1 步外梯度法（Extragradient）的探路点 $\tilde{z}_0$、更新点 $z_1$ 与 $\|z_1\|_2^2$，并推导出外梯度法在 $f(x, y) = 2xy$ 上严格收缩的 $\eta$ 精确范围。

**题五（协同进化系统的稳定性诊断）：** 在一套“外层提示词/评分器 + 内层模型权重”协同自进化系统里，工程师做了两个改动：（a）把外层和内层的更新步长设成一样大，每轮同步更新；（b）为了加快刷分，把内层 RL 里的 KL 惩罚系数 $\beta$ 设成了 $0$。请结合第 4 节（正则化双线性系统的双时间尺度分析）和第 5 节（复制子动力学的 KL 守恒/外漂），指出两个相互独立的失稳数学机制，并给出对应的最小修复方案。

### 参考答案与解题过程

#### 题一解答

1. **隐函数超梯度计算**：
   - 内层一阶条件：$\nabla_\theta L = (\theta - 3) + \lambda\theta = (1+\lambda)\theta - 3 = 0 \implies \theta^*(\lambda) = \frac{3}{1+\lambda}$。在 $\lambda = 1$ 处，$\theta^*(1) = \frac{3}{2} = 1.5$。
   - 各块导数：
     - $\nabla_\lambda F = 0$；
     - $\nabla_\theta F = \theta - 1 \implies \nabla_\theta F(1, 1.5) = \frac{1}{2}$；
     - $\nabla_{\theta\theta}^2 L = 1 + \lambda = 2$；
     - $\nabla_{\theta\lambda}^2 L = \theta^* = \frac{3}{2}$。
   - 代入超梯度公式：
     $$
     \nabla_\lambda \mathcal{F}(1) = 0 - \frac{3}{2} \cdot \frac{1}{2} \cdot \frac{1}{2} = \mathbf{-\frac{3}{8} = -0.375}.
     $$
2. **闭式验算与最优 $\lambda^*$**：
   - $\mathcal{F}(\lambda) = \frac{1}{2}\left(\frac{3}{1+\lambda} - 1\right)^2$，求导得 $\mathcal{F}'(\lambda) = \left(\frac{3}{1+\lambda} - 1\right)\!\left(-\frac{3}{(1+\lambda)^2}\right)$。代入 $\lambda = 1$ 得 $\frac{1}{2} \cdot \left(-\frac{3}{4}\right) = \mathbf{-\frac{3}{8}}$，精确一致。
   - 令 $\mathcal{F}(\lambda) = 0$ 即 $\frac{3}{1+\lambda^*} = 1$，解得全局最优超参数 $\lambda^* = \mathbf{2}$。

#### 题二解答

1. **精确收敛范围**：$H$ 的最大特征值 $\lambda_{\max}(H) = 4$，由 $\rho(I - \alpha H) < 1 \iff 0 < \alpha < \frac{2}{\lambda_{\max}(H)}$，精确范围是
   $$
   0 < \alpha < \frac{2}{4} = \mathbf{0.5}.
   $$
2. **两步截断计算**：
   - 当 $\alpha = 0.25$ 时，$I - \alpha H = \mathrm{diag}(0.75,\; 0)$，$(I - \alpha H)v = (0.75,\; 0)^\top$，故
     $$
     q_2^{\text{Neumann}} = 0.25\left[\begin{pmatrix} 1 \\ 4 \end{pmatrix} + \begin{pmatrix} 0.75 \\ 0 \end{pmatrix}\right]
     = \begin{pmatrix} 0.4375 \\ 1.0 \end{pmatrix} = \begin{pmatrix} \frac{7}{16} \\ 1 \end{pmatrix}.
     $$
     第二维一步就精确收敛到 $1$，第一维单调逼近 $1$。
   - 当 $\alpha = 0.6 > 0.5$ 时，$I - \alpha H = \mathrm{diag}(0.4,\; -1.4)$，第二维特征值模长 $|-1.4| = 1.4 > 1$。算得 $(I - \alpha H)v = (0.4,\; -5.6)^\top$，于是
     $$
     q_2^{\text{Neumann}} = 0.6\left[\begin{pmatrix} 1 \\ 4 \end{pmatrix} + \begin{pmatrix} 0.4 \\ -5.6 \end{pmatrix}\right]
     = \begin{pmatrix} 0.84 \\ -0.96 \end{pmatrix} = \begin{pmatrix} \frac{21}{25} \\ -\frac{24}{25} \end{pmatrix}.
     $$
     由于 $1 - 4\alpha = -1.4 < -1$，高次幂 $(-1.4)^k$ 正负交替且指数放大，导致第二维刚到第 2 项就已经翻负跑偏。

#### 题三解答

1. **两种均衡求解**：
   - 追随者一阶最优条件：$\nabla_y g = y - x - 2 = 0 \implies y^*(x) = x + 2$，响应导数 $\frac{dy^*}{dx} = 1$（且 $\nabla_{yy}^2 g = 1 > 0$，确为全局极小）。
   - **Nash 均衡**：同时要求 $\nabla_x f = (x - y) + x = 2x - y = 0$ 且 $y = x + 2$。联立解得 $2x - (x + 2) = 0 \implies x^N = \mathbf{2},\; y^N = \mathbf{4}$。
   - **Stackelberg 均衡**：把 $y^*(x) = x + 2$ 代入 $f$ 得 $\mathcal{F}(x) = \frac{1}{2}(-2)^2 + \frac{1}{2}x^2 = 2 + \frac{1}{2}x^2$，在 $x^S = \mathbf{0}$ 处取全局最小，此时 $y^S = y^*(0) = \mathbf{2}$。
2. **代价对比与 Nash 点处的全导数**：
   - 领导者在 Nash 均衡的代价 $f(2, 4) = \frac{1}{2}(-2)^2 + \frac{1}{2}(2^2) = \mathbf{4}$；在 Stackelberg 均衡的代价 $f(0, 2) = \frac{1}{2}(-2)^2 + 0 = \mathbf{2} < 4$，代价直接减半。
   - 用公式算 Stackelberg 全导数（注意 $\nabla_y f = y - x$）：
     $$
     D_x f(x, y) = \nabla_x f + \frac{dy^*}{dx}\nabla_y f = (2x - y) + 1 \cdot (y - x) = x.
     $$
     在 Nash 点 $(2, 4)$ 处，$\nabla_x f(2, 4) = 0$，但 Stackelberg 全导数 $D_x f(2, 4) = \mathbf{2 \ne 0}$，说明领导者只要往下压 $x$，追随者会同步下移 $y$，从而白白省掉 $\frac{1}{2}x^2$ 的额外代价。

#### 题四解答

对 $f(x, y) = 2xy$，梯度流矩阵为 $J = \begin{pmatrix} 0 & -2 \\ 2 & 0 \end{pmatrix}$，注意 $J^2 = -4 I$。代入 $z_0 = (1, 0)^\top$、$\eta = 0.25$：

1. **Euler GDA**：
   $$
   z_1 = (I + \eta J)z_0 = \begin{pmatrix} 1 & -0.5 \\ 0.5 & 1 \end{pmatrix}\begin{pmatrix} 1 \\ 0 \end{pmatrix} = \begin{pmatrix} 1 \\ 0.5 \end{pmatrix},
   \qquad
   \|z_1\|_2^2 = 1^2 + 0.5^2 = \mathbf{\frac{5}{4} = 1.25 > 1} \text{（发散）}.
   $$
2. **Extragradient**：
   - 探路点：$\tilde{z}_0 = z_0 + \eta J z_0 = (1,\; 0.5)^\top$；
   - 校正步：$z_1 = z_0 + \eta J \tilde{z}_0 = \begin{pmatrix} 1 \\ 0 \end{pmatrix} + 0.25\begin{pmatrix} -2 \times 0.5 \\ 2 \times 1 \end{pmatrix} = \begin{pmatrix} 0.75 \\ 0.5 \end{pmatrix}$；
   - 模长平方：$\|z_1\|_2^2 = 0.75^2 + 0.5^2 = 0.5625 + 0.25 = \mathbf{\frac{13}{16} = 0.8125 < 1}$（严格收缩）。
   - **精确收缩范围**：$M_{\text{EG}} = I + \eta J + \eta^2 J^2 = (1 - 4\eta^2) I + \eta J$，故
     $$
     \|z_{t+1}\|_2^2 = \Big((1 - 4\eta^2)^2 + (2\eta)^2\Big)\|z_t\|_2^2 = \big(1 - 4\eta^2 + 16\eta^4\big)\|z_t\|_2^2.
     $$
     要求 $1 - 4\eta^2 + 16\eta^4 < 1 \iff 4\eta^2(4\eta^2 - 1) < 0 \iff \mathbf{0 < \eta < \frac{1}{2}}$。（本质上就是把第 4 节的 $0 < \eta < 1$ 按双线性系数 $2$ 缩小了一半：$\eta \|A\|_2 < 1$。）

#### 题五解答

两个改动分别击穿了协同进化的两条稳定性支柱：

1. **撤掉 KL 惩罚（$\beta = 0 \implies \mu \to 0$）破坏了内层强凹/强凸曲率**：
   - 由第 4 节的分析，对双线性耦合系统，一旦内层曲率 $\mu = 0$，离散更新矩阵行列式 $\det(M) = 1 + \eta_x \eta_y > 1$，**无论步长比调得多悬殊都必然失稳**；同时在策略空间上，缺少 KL 锚定会让内层策略无阻力地滑向极端边界点，触发 Reward Hacking，并让隐函数 $\theta^*(\lambda)$ 不连续、不可微。
2. **同时间尺度同步更新（$\eta_{\text{outer}} = \eta_{\text{inner}}$）触发旋转外漂与短视截断偏差**：
   - 即使恢复了 $\mu > 0$，第 4 节的数值反例已经表明，只要同速步长 $\eta > \mu$，行列式 $1 - \eta\mu + \eta^2 > 1$ 仍会向外螺旋发散；在单纯形策略博弈视角下（第 5 节），无正则的离散 Hedge 在循环博弈中也会令 $D_{\mathrm{KL}}(p^* \| p_t)$ 严格增大、向边界外漂；此外内层未收敛时外层改写规则会产生短视偏差。

**最小修复方案**：（1）恢复非零 KL 惩罚 $\beta > 0$（提供内层正曲率 $\mu > 0$）；（2）拉开时间尺度 $\eta_{\text{outer}} \ll \eta_{\text{inner}}$（固定外层规则让内层跑够步数逼近 $\theta^*(\lambda)$ 后，再低频且带留出验证地更新外层，并在对抗循环较强时叠加历史平均或乐观更新）。

---

[数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [本课程目录](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [← 上一章](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/03-%E9%9E%85%E3%80%81%E5%81%9C%E6%97%B6%E3%80%81%E6%8C%81%E7%BB%AD-PAC-%E6%B3%9B%E5%8C%96%E7%95%8C%E4%B8%8E%E6%AC%A1%E6%A8%A1%E6%8E%A2%E7%B4%A2/) · [下一章 →](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/05-%E4%BF%A1%E6%81%AF%E5%87%A0%E4%BD%95%E3%80%81f-%E6%95%A3%E5%BA%A6%E4%B8%8E%E4%B8%8A%E4%B8%8B%E6%96%87%E8%92%B8%E9%A6%8F%E6%8A%95%E5%BD%B1/)
