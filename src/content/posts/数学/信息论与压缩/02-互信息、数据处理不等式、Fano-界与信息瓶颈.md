---
title: 信息论与压缩 02｜互信息、数据处理不等式、Fano 界与信息瓶颈
published: 2026-12-06
description: 零跳步推导条件熵与互信息链式法则、数据处理不等式与强 DPI 收缩、Fano 极小极大下界、信息瓶颈（Blahut–Arimoto 与变分 VIB）以及 InfoNCE 对比学习互信息下界与批量天花板。
image: ""
tags:
  - 数学
  - 信息论
  - 信息瓶颈
  - 对比学习
category: 数学
draft: false
slug: 数学/信息论与压缩/02-互信息、数据处理不等式、Fano-界与信息瓶颈
lang: zh_CN
---

[数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [本课程目录](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [← 上一章](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/01-%E4%BF%A1%E6%81%AF%E7%86%B5%E3%80%81%E4%BA%A4%E5%8F%89%E7%86%B5%E3%80%81Kraft-%E4%B8%8D%E7%AD%89%E5%BC%8F%E4%B8%8E%E7%AE%97%E6%9C%AF%E7%BC%96%E7%A0%81/) · [下一章 →](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/03-MDL%E3%80%81Kolmogorov-%E5%A4%8D%E6%9D%82%E5%BA%A6%E3%80%81Solomonoff-%E5%BD%92%E7%BA%B3%E4%B8%8E%E5%8E%8B%E7%BC%A9%E5%8D%B3%E6%99%BA%E8%83%BD%E7%9A%84%E8%BE%B9%E7%95%8C/)

## 把数据揉进 100 层神经网络，信息到底变多了还是变少了？

工程里经常听到一句话：“深层网络把原始像素一层层提炼出了更高级的语义信息。”听上去好像第 50 层比第 1 层“多长出”了某些新信息。

拿信息论的尺子一量，真相刚好相反：**只要网络只看输入 $X$、没偷看外部数据库，无论你叠 10 层还是 1000 层 Transformer，每一层里关于原始输入 $X$ 的总信息量只可能越来越少（或勉强持平），半个比特都凭空造不出来。**

那深度表示学习到底在忙活什么？它在走一根极窄的钢丝：
- **丢得太少**：把背景纹理、采样噪声全背在身上，表示复杂度太高，有限样本上一训就过拟合；
- **丢得太多**：连决定标签 $Y$ 的关键信号也一起洗掉了，下游不管换多强的分类头、砸多少块 GPU，错误率都有一道物理硬地板托着，死活降不下去。

这一章我们把整条钢丝的数学底座从头推透，一口气打通四块硬骨头：
1. **联合熵、条件熵与互信息**：证明链式法则与非负性，顺手用一张 $2 \times 2$ 表格撕碎“多看一条线索就一定更确定”的错觉，再拆穿连续微分熵的负值陷阱；
2. **数据处理不等式（DPI）与强 DPI 指数收缩**：4 行证完经典 DPI，再用 Bregman 积分 6 行证出二元对称信道 $\mathrm{BSC}(p)$ 上精确的 $(1-2p)^2$ 强收缩系数，直接连到深度表示、智能体上下文压缩（Context Compaction）与扩散模型前向加噪；
3. **Fano 不等式与极小极大（Minimax）下界**：从残余条件熵推出任何算法都突破不了的错误率下限，并把样本复杂度下界写到精确数字；
4. **信息瓶颈（IB）、变分信息瓶颈（VIB）与 InfoNCE 对比学习下界**：一步步变分求导推出 Blahut–Arimoto 不动点方程与相变临界点 $\beta_c$，看懂 VIB 就是有监督 $\beta$-VAE，再零近似证出 InfoNCE 的 $\log K$ 批量天花板（彻底解释 CLIP 为什么非要飙到 $K = 32{,}768$）。

> **对数底数约定（整章绝不混用）**：所有熵、条件熵与互信息的**数值算例与图表**均以 **bit（$\log_2$）** 为单位；凡涉及求导、拉格朗日乘子或指数变分公式（如 Blahut–Arimoto、Fano 高斯 KL 推导、InfoNCE 严格下界）时改用 **nat（$\ln$）**，并在两者切换处显式标出换底因子 $\ln 2 \approx 0.693147$（$1\text{ nat} = \frac{1}{\ln 2}\text{ bits} \approx 1.4427\text{ bits}$）。

---

## 1．联合熵、条件熵与互信息：链式法则与两个著名陷阱

设离散随机变量对 $(X, Y)$ 取值于有限集合 $\mathcal{X} \times \mathcal{Y}$，联合分布为 $p(x, y)$，边缘分布为 $p(x) = \sum_y p(x, y)$ 与 $p(y) = \sum_x p(x, y)$，条件分布为 $p(y \mid x) = p(x, y) / p(x)$（对 $p(x) > 0$）。约定 $0 \log 0 = 0$。

先把三个核心量端上桌：
- **联合熵（Joint Entropy）**：衡量同时揭晓 $(X, Y)$ 所需的平均比特数
  $$
  H(X, Y) = -\sum_{x \in \mathcal{X}}\sum_{y \in \mathcal{Y}} p(x, y)\log_2 p(x, y).
  $$
- **条件熵（Conditional Entropy）**：先告诉你 $X = x$ 后，对 $Y$ 剩下的不确定度是 $H(Y \mid X = x) = -\sum_y p(y \mid x)\log_2 p(y \mid x)$；把所有可能的 $x$ 按 $p(x)$ 加权平均，就得到条件熵
  $$
  H(Y \mid X) = \sum_{x \in \mathcal{X}} p(x)\, H(Y \mid X = x) = -\sum_{x, y} p(x, y)\log_2 p(y \mid x).
  $$
- **互信息（Mutual Information）**：衡量 $X$ 和 $Y$ 共享了多少信息量——也就是联合分布 $P_{X,Y}$ 偏离独立乘积分布 $P_X P_Y$ 有多远
  $$
  I(X; Y) = \sum_{x \in \mathcal{X}}\sum_{y \in \mathcal{Y}} p(x, y)\log_2\frac{p(x, y)}{p(x)p(y)} = D_{\mathrm{KL}}(P_{X,Y} \,\|\, P_X P_Y).
  $$

### 零跳步推导：链式法则、非负性与“条件平均降熵”

#### 1. 熵的链式法则：$H(X, Y) = H(X) + H(Y \mid X)$

直接把联合概率拆成 $p(x, y) = p(x)p(y \mid x)$ 代入联合熵定义，每一步都是纯代数：

$$
\begin{aligned}
H(X, Y)
&= -\sum_{x, y} p(x, y)\log_2\big(p(x)\, p(y \mid x)\big) \\
&= -\sum_{x, y} p(x, y)\log_2 p(x) - \sum_{x, y} p(x, y)\log_2 p(y \mid x) \\
&= -\sum_{x} \left(\sum_y p(x, y)\right)\log_2 p(x) - \sum_{x, y} p(x, y)\log_2 p(y \mid x) \\
&= -\sum_{x} p(x)\log_2 p(x) + H(Y \mid X) \\
&= H(X) + H(Y \mid X).
\end{aligned}
$$

对 $n$ 个变量 $(X_1, \dots, X_n)$ 反复套用上式（利用 $p(x_1, \dots, x_n) = \prod_{i=1}^n p(x_i \mid x_1, \dots, x_{i-1})$），立即得到**多变量链式法则**：

$$
\boxed{
H(X_1, X_2, \dots, X_n) = \sum_{i=1}^n H(X_i \mid X_1, \dots, X_{i-1}).
}
$$

大语言模型自回归训练最小化的整句负对数似然，正是把整段文本的联合交叉熵按这个链式法则逐 token 拆成条件交叉熵之和。

#### 2. 互信息的等价恒等式与严格非负性 $I(X; Y) \ge 0$

把 $p(x, y) / (p(x)p(y))$ 写成 $p(x \mid y) / p(x)$，拆开对数：

$$
\begin{aligned}
I(X; Y)
&= \sum_{x, y} p(x, y)\log_2\frac{p(x \mid y)}{p(x)} \\
&= -\sum_{x, y} p(x, y)\log_2 p(x) - \left(-\sum_{x, y} p(x, y)\log_2 p(x \mid y)\right) \\
&= H(X) - H(X \mid Y).
\end{aligned}
$$

完全对称地把比值写成 $p(y \mid x) / p(y)$，再结合链式法则 $H(X \mid Y) = H(X, Y) - H(Y)$，一口气得到香农信息图（I-Diagram）的全部四条等价写法：

$$
\boxed{
I(X; Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) = H(X) + H(Y) - H(X, Y) = D_{\mathrm{KL}}(P_{X,Y} \,\|\, P_X P_Y).
}
$$

**为什么 $I(X; Y) \ge 0$ 恒成立？** 用基本不等式 $\ln u \le u - 1$（$\forall u > 0$，当且仅当 $u = 1$ 取等号）一步不跳地证完（换底成自然对数，乘以正数 $\frac{1}{\ln 2}$）：

$$
\begin{aligned}
-I(X; Y)
&= \frac{1}{\ln 2} \sum_{(x,y):\, p(x,y) > 0} p(x, y)\ln\frac{p(x)p(y)}{p(x, y)} \\
&\le \frac{1}{\ln 2} \sum_{(x,y):\, p(x,y) > 0} p(x, y)\left(\frac{p(x)p(y)}{p(x, y)} - 1\right) \\
&= \frac{1}{\ln 2} \left(\sum_{(x,y):\, p(x,y) > 0} p(x)p(y) - \sum_{(x,y):\, p(x,y) > 0} p(x, y)\right) \\
&\le \frac{1}{\ln 2}\big(1 - 1\big) = 0.
\end{aligned}
$$

注意倒数第二行的第二个不等号：在支撑集 $\{(x,y): p(x,y)>0\}$ 上对 $p(x)p(y)$ 求和，至多等于在全空间 $\mathcal{X}\times\mathcal{Y}$ 上求和（即 $1$）。两边同乘 $-1$，立刻有 **$I(X; Y) \ge 0$**，且等号成立当且仅当支撑集上处处 $\frac{p(x)p(y)}{p(x,y)} = 1$ 且支撑集外 $p(x)p(y) = 0$，也就是 **$X$ 与 $Y$ 严格统计独立（$p(x,y) = p(x)p(y)$）**！

立刻白捡一条著名推论——**条件降低平均熵（Conditioning Reduces Entropy on Average）**：

$$
H(X) - H(X \mid Y) = I(X; Y) \ge 0 \implies \boxed{H(X \mid Y) \le H(X).}
$$

#### 3. 互信息的链式法则（下一节证明 DPI 的唯一发动机）

定义给定 $Z$ 时 $X$ 与 $Y$ 的**条件互信息**：

$$
I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z) = \sum_z p(z)\, D_{\mathrm{KL}}(P_{X,Y \mid Z=z} \,\|\, P_{X \mid Z=z} P_{Y \mid Z=z}) \ge 0.
$$

由于每一项 KL 散度都非负，**$I(X; Y \mid Z) \ge 0$ 同样恒成立**，且等号成立当且仅当在给定 $Z$ 的条件下 $X$ 与 $Y$ 条件独立（记作 $X \perp Y \mid Z$）。

把条件熵的链式法则直接展开，就得到**互信息链式法则**：

$$
\begin{aligned}
I(X; Y, Z)
&= H(X) - H(X \mid Y, Z) \\
&= \big[H(X) - H(X \mid Y)\big] + \big[H(X \mid Y) - H(X \mid Y, Z)\big] \\
&= I(X; Y) + I(X; Z \mid Y).
\end{aligned}
$$

### 陷阱一：手算 $2\times 2$ 反例——为什么“多看一条线索”反而让你更糊涂？

教科书里常把 $H(X \mid Y) \le H(X)$ 简述成“信息永远减少不确定性”。**这话少说了最关键的两个字：“平均”。** 对某一个具体的观测结果 $Y = y_1$，逐点条件熵 $H(X \mid Y = y_1)$ 完全可以远远大于先验熵 $H(X)$！

**来手算一个极简的工业告警系统反例：**
- 设 $X \in \{0, 1\}$ 表示服务器核心磁盘是否故障：平时很稳，先验故障率只有 $P(X = 1) = 0.05$，$P(X = 0) = 0.95$。
- 设 $Y \in \{0, 1\}$ 表示监控探针是否拉响告警：真故障时检出率 $P(Y = 1 \mid X = 1) = 0.95$；正常时误报率 $P(Y = 1 \mid X = 0) = 0.05$。

先把完整的 $2 \times 2$ 联合分布表算死：

| 状态 | $Y = 0$（静默） | $Y = 1$（告警） | 边缘 $P(X)$ |
| :--- | :---: | :---: | :---: |
| $X = 0$（正常） | $0.95 \times 0.95 = 0.9025$ | $0.95 \times 0.05 = 0.0475$ | $0.9500$ |
| $X = 1$（故障） | $0.05 \times 0.05 = 0.0025$ | $0.05 \times 0.95 = 0.0475$ | $0.0500$ |
| **边缘 $P(Y)$** | **$0.9050$** | **$0.0950$** | **$1.0000$** |

现在逐项算熵（使用二元熵函数 $H_2(p) = -p\log_2 p - (1-p)\log_2(1-p)$）：

1. **先验不确定度 $H(X)$**：没看探针前，你有 $95\%$ 把握认为机器好好的，心里其实挺踏实：
   $$
   H(X) = H_2(0.05) = -0.05\log_2 0.05 - 0.95\log_2 0.95 \approx \mathbf{0.2864\text{ bits}}.
   $$
2. **警报拉响后的逐点条件熵 $H(X \mid Y = 1)$**：看表第二列，$P(X = 1, Y = 1) = 0.0475$ 与 $P(X = 0, Y = 1) = 0.0475$ 刚好打平！贝叶斯后验瞬间变成五五开：
   $$
   P(X = 1 \mid Y = 1) = \frac{0.0475}{0.0950} = \mathbf{0.5000} \implies H(X \mid Y = 1) = H_2(0.5) = \mathbf{1.0000\text{ bit}}!
   $$
   **看到了吗？多观测到一条 $Y = 1$ 的告警，你对 $X$ 的不确定度非但没降，反而从 $0.2864\text{ bits}$ 一脚踹到了满额的 $1.0000\text{ bit}$——暴增了 $3.49$ 倍！** 直觉一点都不奇怪：本来你几乎笃定机器没事，突然响起一个真假各半的警报，你反而彻底拿不准了。
3. **探针静默时的逐点条件熵 $H(X \mid Y = 0)$**：看表第一列，
   $$
   P(X = 1 \mid Y = 0) = \frac{0.0025}{0.9050} = \frac{1}{362} \approx 0.002762 \implies H(X \mid Y = 0) \approx \mathbf{0.02746\text{ bits}}.
   $$
4. **验证平均条件熵与互信息**：按 $P(Y)$ 加权平均，
   $$
   H(X \mid Y) = 0.9050 \times 0.02746 + 0.0950 \times 1.0000 \approx 0.02485 + 0.09500 = \mathbf{0.11985\text{ bits}} < H(X) = 0.28640\text{ bits}!
   $$
   于是互信息 $I(X; Y) = 0.28640 - 0.11985 = \mathbf{0.16655\text{ bits}} > 0$（同时 $H(Y) = H_2(0.095) \approx 0.45294\text{ bits}$，$H(Y \mid X) = H_2(0.05) \approx 0.28640\text{ bits}$，联合熵 $H(X, Y) = H(X) + H(Y \mid X) \approx 0.57279\text{ bits}$）。

总结一句工程口诀：**新证据可以在单次事件上剧烈拉高你的困惑（“疑点重重”），但只要它和真相不是完全无关，在所有可能观测结果的期望上，平均困惑度一定严格下降。**

### 陷阱二：连续微分熵会变负数，凭什么互信息却安然无恙？

如果把离散求和直接换成连续密度积分，就得到**微分熵（Differential Entropy）**：

$$
h(X) = -\int_{-\infty}^{\infty} p_X(x)\log_2 p_X(x)\,dx.
$$

新手最容易踩的坑，就是把微分熵当成离散熵来用。只要做一次简单的单位换算 $Y = aX$（$a \ne 0$），根据概率密度变量替换公式 $p_Y(y) = \frac{1}{|a|} p_X(y/a)$，3 行就能看见微分熵的“原形”：

$$
\begin{aligned}
h(aX)
&= -\int p_Y(y)\log_2 p_Y(y)\,dy
= -\int \frac{1}{|a|} p_X\!\left(\frac{y}{a}\right)\log_2\!\left[\frac{1}{|a|} p_X\!\left(\frac{y}{a}\right)\right] dy \\
&\overset{x = y/a}{=} -\int p_X(x)\big(\log_2 p_X(x) - \log_2 |a|\big)\,dx \\
&= h(X) + \log_2 |a|.
\end{aligned}
$$

这直接引发两大灾难：
1. **微分熵可以为负，甚至趋于 $-\infty$**：均匀分布 $X \sim \mathrm{Uniform}(0, 1/4)$ 的密度 $p(x) = 4$，于是 $h(X) = -\int_0^{1/4} 4\log_2 4\,dx = \mathbf{-2\text{ bits}}$！高斯分布 $X \sim \mathcal{N}(0, \sigma^2)$ 的微分熵为 $h(X) = \frac{1}{2}\log_2(2\pi e \sigma^2)$，只要把特征从“米”换成“公里”（乘以 $10^{-3}$），微分熵凭空掉下去 $\log_2 1000 \approx 9.97\text{ bits}$——信息量难道会因为你换了把尺子就蒸发了？
2. **为什么微分熵这样怪异？** 因为把连续变量以网格精度 $\Delta$ 离散化后，离散熵近似等于 $H(X^\Delta) \approx h(X) + \log_2(1/\Delta)$。微分熵本质上只是**减掉了无穷大的基准常数 $\log_2(1/\Delta)$ 之后的相对余项**。

神奇的是，**一旦算两个连续变量的互信息 $I(X; Y)$，所有尺度变换和光滑可逆映射的雅可比行列式会精确分子分母抵消！** 设 $U = \phi(X)$、$V = \psi(Y)$ 是任意两个光滑双射（雅可比矩阵分别为 $J_\phi, J_\psi$），则：

$$
p_U(u) = p_X(x)|\det J_\phi(x)|^{-1}, \quad
p_V(v) = p_Y(y)|\det J_\psi(y)|^{-1}, \quad
p_{U,V}(u,v) = p_{X,Y}(x,y)|\det J_\phi(x)|^{-1}|\det J_\psi(y)|^{-1}.
$$

代入互信息积分，两个雅可比因子上下对消得干干净净：

$$
\begin{aligned}
I\big(\phi(X); \psi(Y)\big)
&= \iint p_{U,V}(u, v)\log_2\frac{p_{U,V}(u, v)}{p_U(u)\, p_V(v)}\,du\,dv \\
&= \iint p_{X,Y}(x, y)\log_2\frac{p_{X,Y}(x, y)\,\cancel{|\det J_\phi|^{-1}}\,\cancel{|\det J_\psi|^{-1}}}{p_X(x)\,\cancel{|\det J_\phi|^{-1}}\, p_Y(y)\,\cancel{|\det J_\psi|^{-1}}}\,dx\,dy \\
&= I(X; Y) \ge 0.
\end{aligned}
$$

**记住这条护身符：微分熵没有绝对零点、依赖坐标系；互信息（和 KL 散度一样）是真正的几何不变量，永远非负且对任何可逆重参数化免疫。** 不过也正因为对可逆映射完全免疫，如果你的神经网络是个无噪可逆连续映射 $T = f(X)$，那么 $I(X; T) = I(X; X) = +\infty$——这个埋伏会在第 6 节的生产排查清单里狠狠咬人一口。

---

## 2．数据处理不等式（DPI）与强 DPI 指数收缩

现在回到开篇那个直击灵魂的问题：数据经过一系列确定性或随机变换后，信息量怎么变？

三个随机变量按 $X \to Y \to Z$ 构成**马尔可夫链（Markov Chain）**，意味着给定中间态 $Y$ 时，过去 $X$ 和未来 $Z$ 条件独立：

$$
p(x, y, z) = p(x)\,p(y \mid x)\,p(z \mid y) \iff X \perp Z \mid Y \iff I(X; Z \mid Y) = 0.
$$

特别地，只要 $Z = g(Y)$ 是 $Y$ 的任意确定性函数，或者 $Z \sim W(\cdot \mid Y)$ 是只依赖 $Y$（不偷看 $X$）的随机信道/采样器，就自动满足 $X \to Y \to Z$。

### 4 行零跳步证明经典数据处理不等式（DPI）

用第 1 节刚推完的互信息链式法则，把 $I(X; Y, Z)$ 按两种顺序各拆一次：

$$
\begin{aligned}
\text{拆法一：}\quad I(X; Y, Z) &= I(X; Y) + I(X; Z \mid Y), \\
\text{拆法二：}\quad I(X; Y, Z) &= I(X; Z) + I(X; Y \mid Z).
\end{aligned}
$$

由马尔可夫性，$I(X; Z \mid Y) = 0$；由条件互信息非负性，$I(X; Y \mid Z) \ge 0$。两式一碰头，证明直接结束：

$$
I(X; Y) = I(X; Z) + \underbrace{I(X; Y \mid Z)}_{\ge 0} \implies \boxed{I(X; Z) \le I(X; Y).}
$$

**等号什么时候成立？** 当且仅当 $I(X; Y \mid Z) = 0$，即 $X \to Z \to Y$ 也反向构成马尔可夫链——用数理统计的行话说，就是 **$Z$ 是 $Y$ 关于 $X$ 的充分统计量（Sufficient Statistic）**：拿到了 $Z$ 之后，再把原始中间特征 $Y$ 摊开给你看，也挤不出半丁点关于 $X$ 的额外信息了。

顺手提一句它的近亲 **KL 散度数据处理不等式**：对同一信道 $W(z \mid y)$ 输入两个不同分布 $P_Y, Q_Y$，输出分布记为 $(P_Y W)(z) = \sum_y P_Y(y)W(z \mid y)$ 与 $Q_Y W$，则在 [信息几何、f-散度与上下文蒸馏投影](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/05-%E4%BF%A1%E6%81%AF%E5%87%A0%E4%BD%95%E3%80%81f-%E6%95%A3%E5%BA%A6%E4%B8%8E%E4%B8%8A%E4%B8%8B%E6%96%87%E8%92%B8%E9%A6%8F%E6%8A%95%E5%BD%B1/) 里学过的 $f$-散度单调性给出 $D_{\mathrm{KL}}(P_Y W \,\|\, Q_Y W) \le D_{\mathrm{KL}}(P_Y \,\|\, Q_Y)$。经典互信息 DPI 只是把 $P_Y = P_{Y \mid X=x}$、$Q_Y = P_Y$ 代进去再对 $x \sim P_X$ 取期望的特例。

### 强数据处理不等式（Strong DPI）：证明 $\mathrm{BSC}(p)$ 的精确收缩系数 $(1 - 2p)^2$

经典 DPI 只告诉我们 $I(X; Z) \le 1 \cdot I(X; Y)$——它没说**噪声信道每过一层到底强制没收掉多少比例的信息**。

如果信道 $W(z \mid y)$ 本身有真噪声（比如每一层都以概率 $p \in (0, 1/2)$ 翻转比特），那么它绝不会只卡在系数 $1$，而是把任何一对输入分布的 KL 散度按严格小于 $1$ 的比例往里压缩！定义信道 $W$ 的 **KL 收缩系数（Strong Data Processing Constant）**：

$$
\eta_{\mathrm{KL}}(W) = \sup_{P \ne Q} \frac{D_{\mathrm{KL}}(PW \,\|\, QW)}{D_{\mathrm{KL}}(P \,\|\, Q)} \in [0, 1].
$$

下面我们用一条**零跳步、纯初等的 Bregman 积分路线**（直接呼应 [优化与强化学习 01 · Bregman 散度](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/)！），完整证明二元对称信道 $W = \mathrm{BSC}(p)$（翻转概率 $p \in [0, 1/2]$）满足：

$$
\boxed{
\eta_{\mathrm{KL}}\big(\mathrm{BSC}(p)\big) = (1 - 2p)^2 \implies I(X; Z) \le (1 - 2p)^2\, I(X; Y).
}
$$

**完整证明（分两步：先证上界 $\le (1-2p)^2$，再构造达到紧界）：**

1. **上界证明（Bregman 积分比较）**：
   设两个二元输入分布为 $P = \mathrm{Bern}(r)$、$Q = \mathrm{Bern}(q)$（$r, q \in (0, 1)$）。经过翻转概率为 $p$ 的 $\mathrm{BSC}(p)$ 后，输出取 $1$ 的概率是仿射收缩映射：
   $$
   \psi(u) = (1 - p)u + p(1 - u) = (1 - 2p)u + p, \qquad \psi'(u) = 1 - 2p.
   $$
   令一维负香农熵（用自然对数 $\ln$）$\phi(u) = u\ln u + (1 - u)\ln(1 - u)$。求两次导数得：
   $$
   \phi'(u) = \ln\frac{u}{1 - u}, \qquad \phi''(u) = \frac{1}{u} + \frac{1}{1 - u} = \frac{1}{u(1 - u)}.
   $$
   我们在 Bregman 散度那一章证过，$D_{\mathrm{KL}}(\mathrm{Bern}(r)\,\|\,\mathrm{Bern}(q))$ 就是 $\phi$ 的 Bregman 切线缝隙 $\phi(r) - \phi(q) - \phi'(q)(r - q)$。用微积分里的**带积分余项的一阶泰勒公式**（分部积分一秒可验：$\int_q^r (r - t)\phi''(t)\,dt = \big[(r-t)\phi'(t)\big]_q^r + \int_q^r \phi'(t)\,dt = -(r-q)\phi'(q) + \phi(r) - \phi(q)$）：
   $$
   D_{\mathrm{KL}}\big(\mathrm{Bern}(r) \,\|\, \mathrm{Bern}(q)\big) = \int_q^r (r - t)\,\phi''(t)\,dt.
   $$
   把同一条积分公式套在经过信道后的 $\psi(r)$ 与 $\psi(q)$ 上，并做变量替换 $s = \psi(t)$（此时 $ds = (1 - 2p)\,dt$，且 $\psi(r) - \psi(t) = (1 - 2p)(r - t)$）：
   $$
   \begin{aligned}
   D_{\mathrm{KL}}(PW \,\|\, QW)
   &= \int_{\psi(q)}^{\psi(r)} \big(\psi(r) - s\big)\,\phi''(s)\,ds \\
   &= (1 - 2p)^2 \int_q^r (r - t)\,\phi''\big(\psi(t)\big)\,dt.
   \end{aligned}
   $$
   现在逐点比较两个被积函数的曲率 $\phi''(\psi(t))$ 和 $\phi''(t)$！因为 $\psi(t) - \frac{1}{2} = (1 - 2p)\left(t - \frac{1}{2}\right)$，且 $|1 - 2p| \le 1$，所以 $\psi(t)$ 永远比 $t$ **更靠近中心 $\frac{1}{2}$**：
   $$
   \left|\psi(t) - \frac{1}{2}\right| \le \left|t - \frac{1}{2}\right|
   \implies
   \psi(t)\big(1 - \psi(t)\big) = \frac{1}{4} - \left(\psi(t) - \frac{1}{2}\right)^2 \ge \frac{1}{4} - \left(t - \frac{1}{2}\right)^2 = t(1 - t).
   $$
   取倒数，曲率不等号反向：
   $$
   \phi''\big(\psi(t)\big) = \frac{1}{\psi(t)(1 - \psi(t))} \le \frac{1}{t(1 - t)} = \phi''(t), \qquad \forall t \in (0, 1).
   $$
   还要注意积分号的方向：不管 $r > q$ 还是 $r < q$，微元 $(r - t)\,dt$ 在 $q$ 到 $r$ 之间**永远非负**（若 $r < q$，翻转上下限得 $\int_r^q (t - r)\,dt \ge 0$）。因此逐点放缩直接保号：
   $$
   D_{\mathrm{KL}}(PW \,\|\, QW)
   = (1 - 2p)^2 \int_q^r (r - t)\,\phi''(\psi(t))\,dt
   \le (1 - 2p)^2 \int_q^r (r - t)\,\phi''(t)\,dt
   = (1 - 2p)^2\, D_{\mathrm{KL}}(P \,\|\, Q).
   $$
   把 $P = P_{Y \mid X=x}$、$Q = P_Y$ 代入，两边再对 $x \sim P_X$ 取期望，立得互信息的强 DPI：
   $$
   I(X; Z) = \mathbb{E}_X\big[D_{\mathrm{KL}}(P_{Z \mid X} \,\|\, P_Z)\big] \le (1 - 2p)^2\,\mathbb{E}_X\big[D_{\mathrm{KL}}(P_{Y \mid X} \,\|\, P_Y)\big] = (1 - 2p)^2\, I(X; Y).
   $$
   （注意乘以 $\frac{1}{\ln 2}$ 后该不等式在 bit 单位下原封不动成立！）

2. **紧性证明（为什么 $(1 - 2p)^2$ 一丁点都不能再压小）**：
   取 $Q = \mathrm{Bern}(\frac{1}{2})$、$P = \mathrm{Bern}(\frac{1}{2} + \epsilon)$（$\epsilon \to 0$）。因为 $\phi''(\frac{1}{2}) = 4$，由二阶泰勒展开得 $D_{\mathrm{KL}}(P \,\|\, Q) = \frac{1}{2}\cdot 4\epsilon^2 + O(\epsilon^4) = 2\epsilon^2 + O(\epsilon^4)$；而 $PW = \mathrm{Bern}(\frac{1}{2} + (1 - 2p)\epsilon)$、$QW = \mathrm{Bern}(\frac{1}{2})$，故 $D_{\mathrm{KL}}(PW \,\|\, QW) = 2(1 - 2p)^2\epsilon^2 + O(\epsilon^4)$。两者之比在 $\epsilon \to 0$ 时精确收敛到 $(1 - 2p)^2$！$\quad \square$

### 多层级联的指数级“信息雪崩”手算

把 $d$ 层独立的 $\mathrm{BSC}(p)$ 串成一条深度为 $d$ 的马尔可夫链 $X \to Y_1 \to Y_2 \to \cdots \to Y_d$（假设初始 $X \sim \mathrm{Bern}(1/2)$，故 $H(X) = 1\text{ bit}$），每跨过一层就乘一次 $(1 - 2p)^2$：

$$
I(X; Y_d) \le (1 - 2p)^{2d}\, H(X) = (1 - 2p)^{2d}\text{ bits}.
$$

与此同时，串联 $d$ 层 $\mathrm{BSC}(p)$ 的等效总翻转概率有精确闭式解 $p_d = \frac{1 - (1 - 2p)^d}{2}$，所以精确互信息是 $I(X; Y_d) = 1 - H_2(p_d)$。对照下面这张 Python 精确核验表，感受一下指数衰减有多狠：

| 深度 $d$ | $p = 0.05$ 上界 ($0.81^d$) | $p = 0.10$ 上界 ($0.64^d$) | $p = 0.10$ 精确 $I(X; Y_d)$ | $p = 0.20$ 上界 ($0.36^d$) |
| :---: | :---: | :---: | :---: | :---: |
| $d = 1$ | $0.8100\text{ bits}$ | $0.6400\text{ bits}$ | $0.5310\text{ bits}$ | $0.3600\text{ bits}$ |
| $d = 2$ | $0.6561\text{ bits}$ | $0.4096\text{ bits}$ | $0.3199\text{ bits}$ | $0.1296\text{ bits}$ |
| $d = 3$ | $0.5314\text{ bits}$ | $0.2621\text{ bits}$ | $0.1984\text{ bits}$ | $0.0467\text{ bits}$ |
| $d = 5$ | $0.3487\text{ bits}$ | **$0.1074\text{ bits}$** | **$0.0789\text{ bits}$** | $0.0060\text{ bits}$ |
| $d = 10$ | $0.1216\text{ bits}$ | **$0.0115\text{ bits}$** | **$0.0083\text{ bits}$** | $0.000037\text{ bits}$ |

哪怕每一层只有 $10\%$ 的比特翻转噪声，过了 10 层之后，关于原始输入的互信息就已经暴跌到 **不到 $1\%$**！

![香农信息图、马尔可夫链 DPI 与 BSC 强数据处理指数收缩](/notes-assets/d8ebe91e72db262190d6d0eb.svg)

### 强 DPI 直通三大现代 AI 系统直觉

1. **深度神经网络从来不“发明”新信息，它只做两件事**：
   把网络的前向传播写成 $X \to h_1 \to h_2 \to \cdots \to h_L \to \hat{Y}$，经典 DPI 铁板钉钉地锁死了 $I(X; h_L) \le \cdots \le I(X; h_1) \le H(X)$。既然越往深处总信息量越少，为什么深层特征做分类反而更准？
   - 第一，**主动丢弃任务无关的冗余干扰**（光照、视角、措辞噪声），让剩余的比特几乎全集中在目标 $Y$ 上；
   - 第二，**拉直几何流形**：原始像素里其实已经包含了 $100\%$ 的猫狗信息，但被非线性扭成了一团麻花，线性分类器读不出来；深层非线性变换把“香农意义下存在、但线性探针算不出来”的锁死信息（计算受限的 $\mathcal{V}$-information），展开成了线性可分、伸手就能摘到的几何结构。
2. **智能体上下文压缩（Agent Context Compaction）的指数失忆病**：
   在 [智能体系统、Harness 工程与上下文动力学](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/05-%E6%99%BA%E8%83%BD%E4%BD%93%E7%B3%BB%E7%BB%9F%E3%80%81Harness-%E5%B7%A5%E7%A8%8B%E4%B8%8E%E4%B8%8A%E4%B8%8B%E6%96%87%E5%8A%A8%E5%8A%9B%E5%AD%A6/) 中，长周期 Agent 撑爆上下文窗口时，常见做法是让 LLM 把旧对话总结成摘要 $C_1$，撑爆了再把 $C_1$ 总结成 $C_2$……这就形成了一条串行有损压缩马尔可夫链 $C_0 \to C_1 \to C_2 \to \cdots \to C_k$！
   由强 DPI，**“对摘要反复再摘要”就像级联 $\mathrm{BSC}(p)$，任务关键约束（文件路径、报错行号、用户禁令）的互信息会随压缩轮数 $k$ 呈指数塌方**！真正稳健的 Harness 工程绝不依赖纯链式再摘要，而是把关键事实落盘到外部无损锚点（文件系统、Git diff、结构化状态机）中，让每一步都从无损源重新投影，直接斩断马尔可夫衰减链。
3. **扩散模型（Diffusion）的前向加噪日程表**：
   扩散模型的前向过程 $x_0 \to x_1 \to \cdots \to x_T$（闭式边际 $x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon$）正是高斯信道上的强 DPI 收缩过程。当信噪比 $\mathrm{SNR}(t) = \frac{\bar{\alpha}_t}{1 - \bar{\alpha}_t}$ 单调降向 $0$ 时，互信息 $I(X_0; X_t)$ 被一路按死到 $0$，保证终点 $p(x_T)$ 彻底忘掉数据分布、干净对齐标准高斯先验 $\mathcal{N}(0, I)$；线性 schedule 之所以在早期信息掉得太猛，本质上就是前几步强 DPI 收缩斜率过陡，而余弦 schedule 则是在拉平 $I(X_0; X_t)$ 随时间步 $t$ 的衰减节奏。

---

## 3．Fano 不等式与统计估计的极小极大（Minimax）下界

DPI 告诉我们噪声信道会丢掉互信息；接下来最自然的问题是：**一旦观测 $Y$ 对真实状态 $X$ 还残留了 $H(X \mid Y)$ 比特的不确定度，任何译码器或机器学习模型预测 $\hat{X} = g(Y)$ 时，错误概率 $P_e = P(\hat{X} \ne X)$ 最低能压到多低？**

**Fano 不等式（Robert Fano, 1952）** 给出了一个不依赖任何算法架构、对全宇宙所有估计器一视同仁的硬地板。

### 零跳步证明 Fano 不等式

设 $X$ 取值于有限集合 $\mathcal{X}$（大小 $|\mathcal{X}| \ge 2$），基于观测 $Y$ 做出的任意估计 $\hat{X} = g(Y)$ 也取值于 $\mathcal{X}$（于是 $X \to Y \to \hat{X}$ 构成马尔可夫链）。定义**错误指示随机变量**：

$$
E = \mathbf{1}_{\{\hat{X} \ne X\}} = \begin{cases} 1, & \hat{X} \ne X \quad (\text{概率 } P_e), \\ 0, & \hat{X} = X \quad (\text{概率 } 1 - P_e). \end{cases}
$$

现在把联合条件熵 $H(E, X \mid \hat{X})$ 用链式法则按**两种不同顺序**各展开一遍：

- **展开一（先拆 $X$ 再拆 $E$）**：
  $$
  H(E, X \mid \hat{X}) = H(X \mid \hat{X}) + \underbrace{H(E \mid X, \hat{X})}_{= 0} = H(X \mid \hat{X}).
  $$
  为什么第二项精确等于 $0$？因为只要同时知道了 $X$ 和 $\hat{X}$，两者是否相等（即 $E$ 是 $0$ 还是 $1$）就是完全确定的，毫无随机性。

- **展开二（先拆 $E$ 再拆 $X$）**：
  $$
  H(E, X \mid \hat{X}) = H(E \mid \hat{X}) + H(X \mid E, \hat{X}).
  $$
  逐项给右边两项上界：
  1. 对第一项，由“条件平均降熵”：
     $$
     H(E \mid \hat{X}) \le H(E) = H_2(P_e).
     $$
  2. 对第二项，把 $E$ 的两种取值显式拆开：
     $$
     H(X \mid E, \hat{X}) = (1 - P_e)\,\underbrace{H(X \mid E = 0, \hat{X})}_{= 0} + P_e\, H(X \mid E = 1, \hat{X}).
     $$
     当 $E = 0$ 且已知 $\hat{X}$ 时，$X$ 必然等于 $\hat{X}$，熵严格为 $0$；而当 $E = 1$ 且已知 $\hat{X} = \hat{x}$ 时，$X$ 已经排除了 $\hat{x}$ 这一个值，只能落在剩下的 $|\mathcal{X}| - 1$ 个元素 $\mathcal{X} \setminus \{\hat{x}\}$ 里！根据离散熵的均匀分布极大值性质，对每一个 $\hat{x}$ 都有
     $$
     H(X \mid E = 1, \hat{X} = \hat{x}) \le \log_2(|\mathcal{X}| - 1),
     $$
     对 $\hat{x}$ 按 $P(\hat{X} = \hat{x} \mid E = 1)$ 加权平均后仍满足 $H(X \mid E = 1, \hat{X}) \le \log_2(|\mathcal{X}| - 1)$。

两路展开合体，最后再接上马尔可夫链 $X \to Y \to \hat{X}$ 的 DPI（$I(X; \hat{X}) \le I(X; Y) \iff H(X \mid \hat{X}) \ge H(X \mid Y)$），完整 **Fano 不等式** 一步到位：

$$
\boxed{
H_2(P_e) + P_e \log_2(|\mathcal{X}| - 1) \ge H(X \mid \hat{X}) \ge H(X \mid Y).
}
$$

为了做解析推导，工程和论文里经常用 $H_2(P_e) \le 1\text{ bit}$（若是自然对数则是 $\ln 2$ nats）与 $\log_2(|\mathcal{X}| - 1) \le \log_2|\mathcal{X}|$ 进一步放宽成**弱化 Fano 下界**（特别当 $X$ 均匀分布于 $\mathcal{X}$ 时，$H(X \mid Y) = \log_2|\mathcal{X}| - I(X; Y)$）：

$$
P_e \ge \frac{H(X \mid Y) - 1}{\log_2(|\mathcal{X}| - 1)} \ge \frac{H(X \mid Y) - 1}{\log_2|\mathcal{X}|} = 1 - \frac{I(X; Y) + 1}{\log_2|\mathcal{X}|}.
$$

### 手算核验（$|\mathcal{X}| = 16$）与等号何时取紧

设真实类别 $X \sim \mathrm{Unif}(\{1, \dots, 16\})$（$H(X) = \log_2 16 = 4\text{ bits}$，$\log_2(|\mathcal{X}| - 1) = \log_2 15 \approx 3.90689\text{ bits}$），经过带噪观测 $Y$ 后互信息 $I(X; Y) = 2.0\text{ bits}$，因此残余条件熵 $H(X \mid Y) = 4.0 - 2.0 = 2.0\text{ bits}$。

- **弱化 Fano 界（用 $\log_2 15$）**：$P_e \ge \frac{2.0 - 1.0}{\log_2 15} \approx \mathbf{0.2560}$（如果分母再松到 $\log_2 16 = 4$，则是 $0.2500$）。
- **精确 Fano 界**：数值求解 $H_2(P_e) + P_e \log_2 15 = 2.0$，代入 $P_e = 0.2897$ 验算：
  $$
  H_2(0.2897) + 0.2897 \times 3.90689 \approx 0.86833 + 1.13183 = 2.00016\text{ bits}
  \implies P_e \ge \mathbf{0.2897}!
  $$
  也就是说，哪怕你拥有神谕级的贝叶斯最优分类器，只要通道只传过来 $2$ 比特信息，16 分类的错误率也**铁定不可能低于 $28.97\%$**！
- **Fano 不等式是紧的吗？** 竟然是**精确可达到等号**的！回头看证明里唯二用到不等号的地方：（1）$H(E \mid \hat{X}) = H(E)$ 需要犯错概率与预测值 $\hat{x}$ 无关；（2）$H(X \mid E = 1, \hat{X} = \hat{x}) = \log_2(|\mathcal{X}| - 1)$ 需要一旦猜错，真值均匀散落在其余 $|\mathcal{X}| - 1$ 个类别里。只要对称信道满足 $P(X = \hat{x} \mid \hat{X} = \hat{x}) = 1 - P_e$、其余 $15$ 个类别各占 $P_e / 15$，Fano 不等式两边一分不差地取等号！

### 从 Fano 到统计样本复杂度极小极大（Minimax）下界

在 [概率论与统计 05 · 参数估计与假设检验](/posts/%E6%95%B0%E5%AD%A6/%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E7%BB%9F%E8%AE%A1/05-%E5%8F%82%E6%95%B0%E4%BC%B0%E8%AE%A1%E3%80%81%E6%9E%81%E5%A4%A7%E4%BC%BC%E7%84%B6%E4%B8%8E%E5%81%87%E8%AE%BE%E6%A3%80%E9%AA%8C/) 和 [概率论与统计 09 · 经验分布与 DKW 置信带](/posts/%E6%95%B0%E5%AD%A6/%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E7%BB%9F%E8%AE%A1/09-%E7%BB%8F%E9%AA%8C%E5%88%86%E5%B8%83%E3%80%81DKW-%E7%BD%AE%E4%BF%A1%E5%B8%A6%E4%B8%8E%E6%88%AA%E6%96%AD%E6%94%B6%E7%BC%A9/) 里，我们算过很多算法的误差**上界**（比如经验分布的 $O(1/\sqrt{n})$ 收敛率）。但你怎么证明自己不是写了个笨算法，而是**全宇宙没有任何估计器能突破这个 $1/\sqrt{n}$ 速度**？靠的就是 **Fano 极小极大下界方法（Le Cam / Fano Minimax Method）**！

**设定（$M$-元假设检验归约）**：我们要从 $n$ 条独立同分布样本 $Y^n = (Y_1, \dots, Y_n) \stackrel{\text{i.i.d.}}{\sim} P_V$ 中分辨出隐藏的真实模型编号 $V \in \{1, \dots, M\}$，取均匀先验 $V \sim \mathrm{Unif}(\{1, \dots, M\})$。本小节全程使用 **nats（$\ln$）**。

**第 1 步（用 KL 凸性与张量化压住互信息 $I(V; Y^n)$）**：
记混合边缘分布 $\bar{P}_n = \frac{1}{M}\sum_{k=1}^M P_k^{\otimes n}$。由互信息与 KL 的等价性，再加上 KL 散度对第二个参数的凸性（Jensen 不等式）：

$$
\begin{aligned}
I(V; Y^n)
&= \frac{1}{M}\sum_{j=1}^M D_{\mathrm{KL}}\!\left(P_j^{\otimes n} \,\Big\|\, \frac{1}{M}\sum_{k=1}^M P_k^{\otimes n}\right) \\
&\le \frac{1}{M^2}\sum_{j=1}^M \sum_{k=1}^M D_{\mathrm{KL}}\!\left(P_j^{\otimes n} \,\|\, P_k^{\otimes n}\right).
\end{aligned}
$$

而独立乘积分布的 KL 散度直接**按样本量 $n$ 线性张量化**：

$$
D_{\mathrm{KL}}(P^{\otimes n} \,\|\, Q^{\otimes n})
= \mathbb{E}_{Y^n \sim P^{\otimes n}}\!\left[\sum_{i=1}^n \ln\frac{p(Y_i)}{q(Y_i)}\right]
= n\, D_{\mathrm{KL}}(P \,\|\, Q).
$$

所以只要任意两两模型单样本 KL 散度满足 $\frac{1}{M^2}\sum_{j,k} D_{\mathrm{KL}}(P_j \,\|\, P_k) \le \bar{D}$（更粗略地取 $\max_{j,k} D_{\mathrm{KL}}(P_j \,\|\, P_k) \le \bar{D}$），就有 $I(V; Y^n) \le n\bar{D}$！

**第 2 步（代入弱化 Fano 不等式，反解最小样本量 $n$）**：
在 nat 单位下，弱化 Fano 给出

$$
P_e \ge 1 - \frac{I(V; Y^n) + \ln 2}{\ln M} \ge 1 - \frac{n\bar{D} + \ln 2}{\ln M}.
$$

想要任何估计器把辨识错误率压到 $P_e \le \frac{1}{2}$ 以下，必须满足 $\frac{n\bar{D} + \ln 2}{\ln M} \ge \frac{1}{2}$，即：

$$
\boxed{
n \ge \frac{\frac{1}{2}\ln M - \ln 2}{\bar{D}}.
}
$$

**具体算例：$d$ 维高斯均值估计的 $\Omega(\sigma^2 d / \epsilon^2)$ 极小极大铁律**

假设我们要在 $\mathbb{R}^d$ 中估计高斯分布 $\mathcal{N}(\mu, \sigma^2 I_d)$ 的未知均值 $\mu$，希望 $\ell_2$ 误差 $\|\hat{\mu} - \mu\|_2 < \epsilon$。
- 构造 $M$ 个难分伯仲的候选均值 $\mu_1, \dots, \mu_M \in \mathbb{R}^d$：比如取 $M = d$ 个正交轴顶点 $\mu_j = \sqrt{2}\,\epsilon\, e_j$（对任意 $j \ne k$，欧氏距离精确等于 $\|\mu_j - \mu_k\|_2 = 2\epsilon$；若改用 Varshamov–Gilbert 二进制编码可在半径 $O(\epsilon)$ 球内塞进指数级 $M = \exp(c d)$ 个间隔 $\ge 2\epsilon$ 的点）。只要估计器满足 $\|\hat{\mu} - \mu_V\|_2 < \epsilon$，由三角不等式它就能唯一认出 $V$，因此估计失败概率至少等于辨识错误率 $P_e$。
- 每对候选高斯的单样本精确 KL 散度是 $D_{\mathrm{KL}}\big(\mathcal{N}(\mu_j, \sigma^2 I_d) \,\|\, \mathcal{N}(\mu_k, \sigma^2 I_d)\big) = \frac{\|\mu_j - \mu_k\|_2^2}{2\sigma^2} = \frac{2\epsilon^2}{\sigma^2}$（nats）。
- **代入具体数字核验**：取正交构造 $d = M = 64$、$\sigma = 1$、$\epsilon = 0.25$。此时两两单样本 KL 为 $D_{\text{pair}} = 2 \times 0.25^2 = 0.125\text{ nats}$（含 $j=k$ 对角零项的平均 $\bar{D}_{\text{avg}} = \frac{63}{64} \times 0.125 = 0.12305\text{ nats}$）：
  - 弱化 Fano（用 $D_{\text{pair}} = 0.125$）：$n \ge \frac{\frac{1}{2}\ln 64 - \ln 2}{0.125} = \frac{2\ln 2}{0.125} \approx \mathbf{11.09} \implies$ 至少 $12$ 条样本；
  - 精确 Fano（解 $\ln 64 - \ln 2 - \frac{1}{2}\ln 63 \le n \bar{D}_{\text{avg}}$）：$n \ge \frac{1.3942}{0.12305} \approx \mathbf{11.33} \implies$ 至少 $12$ 条样本！
- 而采用指数级 Varshamov–Gilbert 填充（$\ln M = \Omega(d)$、$\bar{D} = O(\epsilon^2 / \sigma^2)$）代入同一条公式，立刻得出高维均值估计的**极小极大样本复杂度铁律**：
  $$
  n = \Omega\!\left(\frac{\sigma^2 d}{\epsilon^2}\right) \iff \inf_{\hat{\mu}}\sup_{\mu\in\mathbb{R}^d} \mathbb{E}\big[\|\hat{\mu} - \mu\|_2^2\big] = \Omega\!\left(\frac{\sigma^2 d}{n}\right).
  $$
  样本均值 $\bar{Y}_n$ 的均方误差刚好就是 $\frac{\sigma^2 d}{n}$——Fano 不等式用 5 行信息论，一锤定音地证明了样本均值已经撞上了物理极限，任何更花哨的非线性神经网络都休想把它压成 $O(1/n^2)$。

---

## 4．信息瓶颈（IB）、变分信息瓶颈（VIB）与 InfoNCE 对比学习

前两节讲的是“信息不能凭空增加，丢太多会撞 Fano 地板”。但在表征学习里，我们真正要做的是**有选择地丢**：把原始输入 $X$ 压进紧凑表征 $T$，既要尽量甩掉和任务无关的垃圾（压低 $I(X; T)$），又要死死攥住能预测目标 $Y$ 的精华（拉高 $I(T; Y)$）。这就是 Tishby、Pereira 与 Bialek（1999）提出的**信息瓶颈（Information Bottleneck, IB）**。

### 4.1 信息瓶颈拉格朗日与 Blahut–Arimoto 不动点方程（零跳步变分求导）

考虑马尔可夫链 $Y \leftrightarrow X \to T$：编码器 $p(t \mid x)$ 只能看输入 $X$、绝对不能偷看标签 $Y$，因此 $p(y \mid x, t) = p(y \mid x)$，联合分布分解为 $p(x, y, t) = p(x, y)\, p(t \mid x)$。

我们要在所有合法条件分布 $p(t \mid x)$（满足 $\sum_t p(t \mid x) = 1$）中，最小化**信息瓶颈拉格朗日泛函**（全程使用 **nats $\ln$**，注意由于 $I(X; T)$ 与 $I(T; Y)$ 同单位，权衡系数 $\beta > 0$ 无量纲）：

$$
\mathcal{L}_{\mathrm{IB}}[p(t \mid x)] = I(X; T) - \beta\, I(T; Y).
$$

- $\beta$ 越小，越看重压缩（宁可丢信息也要把 $I(X; T)$ 压扁）；
- $\beta$ 越大，越看重保真（不惜把 $X$ 原样背下来也要把 $I(T; Y)$ 推到上限 $I(X; Y)$）。

加上每个 $x$ 对应的归一化约束乘子 $\lambda(x)$，构造完整拉格朗日函数：

$$
\mathcal{F}[p(t \mid x)] = I(X; T) - \beta\, I(T; Y) + \sum_x \lambda(x)\left(\sum_t p(t \mid x) - 1\right).
$$

**小心！** 很多人在这里推错，是因为忘了 $p(t) = \sum_{x'} p(x')p(t \mid x')$ 和 $p(y \mid t) = \frac{1}{p(t)}\sum_{x'} p(x', y)p(t \mid x')$ **也都隐含依赖于 $p(t \mid x)$**！下面我们一项不漏地把两个偏导数算干净，亲眼看多余的隐式导数项是怎么神奇抵消成 $0$ 的：

#### 第 1 步：计算 $\frac{\partial I(X; T)}{\partial p(t \mid x)}$

写出 $I(X; T) = \sum_{x', t'} p(x')p(t' \mid x')\ln\frac{p(t' \mid x')}{p(t')}$。对某个固定的 $(x, t)$ 求偏导，注意 $\frac{\partial p(t')}{\partial p(t \mid x)} = p(x)\,\mathbf{1}_{\{t' = t\}}$：

$$
\begin{aligned}
\frac{\partial I(X; T)}{\partial p(t \mid x)}
&= p(x)\ln\frac{p(t \mid x)}{p(t)} + p(x)\,p(t \mid x)\cdot\frac{1}{p(t \mid x)}
   - \sum_{x'} p(x')p(t \mid x')\cdot\frac{1}{p(t)}\cdot p(x) \\
&= p(x)\ln\frac{p(t \mid x)}{p(t)} + p(x) - \frac{p(x)}{p(t)}\underbrace{\sum_{x'} p(x')p(t \mid x')}_{= p(t)} \\
&= p(x)\ln\frac{p(t \mid x)}{p(t)} + \cancel{p(x)} - \cancel{p(x)} \\
&= p(x)\ln\frac{p(t \mid x)}{p(t)}.
\end{aligned}
$$

干净得令人发指！所有来自 $p(t)$ 的连锁偏导精确加出了 $-p(x)$，跟显式求导冒出来的 $+p(x)$ 刚好一笔勾销。

#### 第 2 步：计算 $\frac{\partial I(T; Y)}{\partial p(t \mid x)}$

先把 $I(T; Y)$ 写成 $H(Y) - H(Y \mid T) = H(Y) + \sum_{t', y} p(t', y)\ln p(y \mid t')$，其中 $H(Y)$ 与 $p(t \mid x)$ 无关，而 $p(t', y) = \sum_{x'} p(x', y)p(t' \mid x')$，故 $\frac{\partial p(t', y)}{\partial p(t \mid x)} = p(x, y)\,\mathbf{1}_{\{t' = t\}}$。直接用乘积法则求导：

$$
\begin{aligned}
\frac{\partial I(T; Y)}{\partial p(t \mid x)}
&= \sum_y p(x, y)\ln p(y \mid t) + \sum_y p(t, y)\cdot\frac{1}{p(y \mid t)}\,\frac{\partial p(y \mid t)}{\partial p(t \mid x)}.
\end{aligned}
$$

紧盯右边第二项！因为 $\frac{p(t, y)}{p(y \mid t)} = p(t)$ 与 $y$ 无关，可以整个提到求和号外面：

$$
\sum_y p(t)\,\frac{\partial p(y \mid t)}{\partial p(t \mid x)}
= p(t)\,\frac{\partial}{\partial p(t \mid x)}\!\left(\underbrace{\sum_y p(y \mid t)}_{\equiv 1}\right)
= \mathbf{0}!
$$

又一次干净归零！现在把剩下的第一项里的 $p(x, y)$ 拆成 $p(x)p(y \mid x)$，并一加一减一个只跟 $x$ 有关的项 $p(x)\sum_y p(y \mid x)\ln p(y \mid x)$，立刻凑出一个现成的 KL 散度：

$$
\begin{aligned}
\frac{\partial I(T; Y)}{\partial p(t \mid x)}
&= p(x)\sum_y p(y \mid x)\ln p(y \mid t) \\
&= p(x)\sum_y p(y \mid x)\ln\frac{p(y \mid t)}{p(y \mid x)} + p(x)\sum_y p(y \mid x)\ln p(y \mid x) \\
&= -p(x)\, D_{\mathrm{KL}}\!\big(p(y \mid x) \,\|\, p(y \mid t)\big) - p(x)\, H(Y \mid X = x).
\end{aligned}
$$

#### 第 3 步：合并一阶驻点条件，得到 Blahut–Arimoto 三联不动点方程

把上面两个偏导代回 $\frac{\partial \mathcal{F}}{\partial p(t \mid x)} = 0$，两边同时除以 $p(x) > 0$：

$$
\ln\frac{p(t \mid x)}{p(t)} + \beta\, D_{\mathrm{KL}}\!\big(p(y \mid x) \,\|\, p(y \mid t)\big) + \underbrace{\beta H(Y \mid X = x) + \frac{\lambda(x)}{p(x)}}_{\text{记作 }\tilde{\lambda}(x)\text{（仅依赖 }x\text{）}} = 0.
$$

移项取指数，再用归一化条件 $\sum_t p(t \mid x) = 1$ 定出配分函数 $Z(x, \beta) = \sum_{t'} p(t')\exp\!\big(-\beta D_{\mathrm{KL}}(p(y \mid x)\,\|\,p(y \mid t'))\big)$，立刻得到信息瓶颈的 **Blahut–Arimoto 自洽不动点方程组**：

$$
\boxed{
\begin{aligned}
p^{(k+1)}(t \mid x) &= \frac{p^{(k)}(t)}{Z^{(k)}(x, \beta)}\exp\!\Big(-\beta\, D_{\mathrm{KL}}\!\big(p(y \mid x) \,\|\, p^{(k)}(y \mid t)\big)\Big), \\
p^{(k+1)}(t) &= \sum_{x \in \mathcal{X}} p(x)\, p^{(k+1)}(t \mid x), \\
p^{(k+1)}(y \mid t) &= \frac{1}{p^{(k+1)}(t)}\sum_{x \in \mathcal{X}} p(x, y)\, p^{(k+1)}(t \mid x).
\end{aligned}
}
$$

看第一行那股熟悉的感觉：这本质上就是以 **KL 散度 $D_{\mathrm{KL}}(p(y \mid x) \,\|\, p(y \mid t))$ 当“失真距离”**、以 $\beta$ 当“逆温度”的**软聚类（Soft Clustering）**！
- 如果输入 $x_1$ 和 $x_2$ 对目标 $Y$ 的条件预测分布 $p(y \mid x_1)$ 和 $p(y \mid x_2)$ 很像，它们对同一个簇中心 $p(y \mid t)$ 的 KL 失真就都很小，编码器就会心安理得地把 $x_1, x_2$ 揉进同一个潜状态 $t$，省下压缩比特；
- 更惊艳的是**相变（Phase Transition）**与拉格朗日几何意义：沿最优 IB 前沿曲线 $I^*(T; Y)$ 关于 $I(X; T)$ 的切线斜率精确满足
  $$
  \frac{d I^*(T; Y)}{d I(X; T)} = \frac{1}{\beta}.
  $$
  当 $\beta$ 小于某个严格临界值 $\beta_c$ 时，最陡的初始信息收益也抵不过压缩成本，全局最优解直接坍塌到平凡点 $p(t \mid x) = p(t)$（$I(X; T) = I(T; Y) = 0$）。在离散分布上，可以严格证明第一个非平凡相变阈值精确等于信道 $\chi^2$-收缩系数（强 DPI 家族成员！）的倒数：
  $$
  \beta_c = \frac{1}{\eta_{\chi^2}(X \to Y)} = \frac{1}{\lambda_{\max}},
  $$
  其中 $\lambda_{\max}$ 是归一化联合矩阵的最大非平凡奇异值平方（即最大典型相关系数的平方）。第 5 节的 $6\times 3$ 层次数据集上，$\lambda_{\max} = 0.565786 \implies \beta_c = \mathbf{1.7675}$，我们在下方精确求解曲线上能一眼看见系统正好在 $\beta = 1.77$ 处“破冰分叉”！

![Blahut–Arimoto 信息瓶颈前沿曲线与相变结构](/notes-assets/6e17367b02ab4fc6aa0c8824.svg)

### 4.2 变分信息瓶颈（VIB）：高维连续空间的唯一出路 = 有监督 $\beta$-VAE

Blahut–Arimoto 在离散小表上如鱼得水，但一遇到图像、语音或大语言模型隐藏层（$x \in \mathbb{R}^{4096}$），边缘分布 $p(t) = \int p(x)p_\phi(t \mid x)\,dx$ 和精确解码器 $p(y \mid t)$ 根本算不动。Alemi 等人（2017）的 **变分信息瓶颈（Variational Information Bottleneck, VIB）** 用两条极其干脆的变分不等式，瞬间打通了端到端反向传播。

1. **给压缩项 $I(X; T)$ 找一个可算上界**：引入任意简单的固定先验分布 $r(t)$（比如各向同性标准高斯 $\mathcal{N}(0, I_d)$）。在积分里一加一减 $\ln r(t)$：
   $$
   \begin{aligned}
   I(X; T)
   &= \iint p(x)p_\phi(t \mid x)\ln\frac{p_\phi(t \mid x)}{p(t)}\,dx\,dt \\
   &= \iint p(x)p_\phi(t \mid x)\ln\frac{p_\phi(t \mid x)}{r(t)}\,dx\,dt
      - \int \underbrace{\left(\int p(x)p_\phi(t \mid x)\,dx\right)}_{= p(t)}\ln\frac{p(t)}{r(t)}\,dt \\
   &= \mathbb{E}_{x \sim p(x)}\Big[D_{\mathrm{KL}}\big(p_\phi(t \mid x) \,\|\, r(t)\big)\Big] - \underbrace{D_{\mathrm{KL}}\big(p(t) \,\|\, r(t)\big)}_{\ge 0} \\
   &\le \mathbb{E}_{x \sim p(x)}\Big[D_{\mathrm{KL}}\big(p_\phi(t \mid x) \,\|\, r(t)\big)\Big].
   \end{aligned}
   $$
2. **给任务项 $I(T; Y)$ 找一个可算下界（Barber–Agakov 下界）**：引入参数化变分解码器 $q_\psi(y \mid t)$，在条件熵里一加一减 $\ln q_\psi(y \mid t)$：
   $$
   \begin{aligned}
   I(T; Y)
   &= H(Y) + \iint p(t, y)\ln p(y \mid t)\,dt\,dy \\
   &= H(Y) + \iint p(t, y)\ln q_\psi(y \mid t)\,dt\,dy
      + \int p(t)\,\underbrace{D_{\mathrm{KL}}\big(p(y \mid t) \,\|\, q_\psi(y \mid t)\big)}_{\ge 0}\,dt \\
   &\ge H(Y) + \mathbb{E}_{(x,y)\sim p(x,y)}\,\mathbb{E}_{t \sim p_\phi(t \mid x)}\big[\ln q_\psi(y \mid t)\big].
   \end{aligned}
   $$

把“上界减 $\beta$ 倍下界”拼在一起，丢掉与参数 $(\phi, \psi)$ 无关的常数 $-\beta H(Y)$，两边再同除以 $\beta$ 并令瓶颈权重 $\gamma = 1/\beta > 0$，就得到 **VIB 最小化目标函数**：

$$
\boxed{
\mathcal{L}_{\mathrm{VIB}}(\phi, \psi)
= \mathbb{E}_{(x, y)}\!\left[
\mathbb{E}_{t \sim p_\phi(t \mid x)}\big[-\ln q_\psi(y \mid t)\big]
+ \gamma\, D_{\mathrm{KL}}\big(p_\phi(t \mid x) \,\|\, r(t)\big)
\right]
\ge \frac{1}{\beta}\mathcal{L}_{\mathrm{IB}} + \text{const}.
}
$$

**看一眼括号里的两项，是不是眼熟得想拍大腿？**
- 当目标 $Y = X$（重建自己）时，第一项是重建负对数似然，第二项是 $\gamma$ 倍的潜变量 KL 正则——**这分明就是 $\beta$-VAE 的负 ELBO！**
- 当目标 $Y$ 是下游标签时，**VIB 就是一个原汁原味的有监督 $\beta$-VAE**：随机高斯编码器 $p_\phi(t \mid x) = \mathcal{N}\big(\mu_\phi(x), \mathrm{diag}(\sigma_\phi^2(x))\big)$ 通过重参数化技巧 $t = \mu_\phi(x) + \sigma_\phi(x)\odot \varepsilon$（$\varepsilon \sim \mathcal{N}(0, I)$）让梯度畅通无阻，KL 项又有精确闭式解 $\frac{1}{2}\sum_j (\mu_j^2 + \sigma_j^2 - \ln\sigma_j^2 - 1)$！

### 4.3 InfoNCE 对比学习下界：零近似证明与 $\log K$ 批量天花板

在自监督和跨模态学习（CPC、SimCLR、MoCo、CLIP）里，没有显式分类标签 $Y$，只有一个正样本对 $(x, y^+) \sim p(x, y)$（比如一张图和它的文字描述，或同一张图的两种数据增强视角），再加上从边缘分布 $p(y)$ 独立抽来的 $K - 1$ 个负样本 $y_2, \dots, y_K \stackrel{\text{i.i.d.}}{\sim} p(y)$（为记号对称，下面把正样本记作 $y_1 = y^+$，一共 $K$ 个候选 $\{y_1, \dots, y_K\}$）。

用一个打分网络（Critic）$f(x, y) \in \mathbb{R}$（CLIP 里就是归一化余弦相似度除以温度 $\tau$）做 $K$ 选 $1$ 交叉熵分类，这就是鼎鼎大名的 **InfoNCE 损失**（van den Oord et al., 2018）：

$$
\mathcal{L}_{\mathrm{InfoNCE}}(f)
= -\mathbb{E}_{p(x, y_1)\prod_{j=2}^K p(y_j)}\!\left[
\ln\frac{e^{f(x, y_1)}}{e^{f(x, y_1)} + \sum_{j=2}^K e^{f(x, y_j)}}
\right].
$$

很多教材复述 CPC 原论文附录时，会悄悄写一步“当 $K$ 很大时把负样本平均替换成 $1$”的渐近近似（事实上那个草率近似甚至可能反向出错）。下面我们给出**对任意有限 $K \ge 1$、任意打分函数 $f$ 都 100% 严格成立、零近似的完整证明**（Poole et al., 2019 变分框架的 4 行精炼版），并顺带求出精确最优打分函数 $f^*$！

#### 第 1 步：求出贝叶斯最优打分函数 $f^*(x, y)$

把 InfoNCE 看成一个 $K$ 分类问题：给定 $x$ 和无序候选集 $\{y_1, \dots, y_K\}$，真正在第 $i$ 号位放入正样本的后验概率（按均匀先验 $1/K$ 与独立负采样计算）为：

$$
P(\text{pos} = i \mid x, y_{1:K})
= \frac{\frac{1}{K}\, p(y_i \mid x)\prod_{l \ne i} p(y_l)}{\sum_{m=1}^K \frac{1}{K}\, p(y_m \mid x)\prod_{l \ne m} p(y_l)}
= \frac{\dfrac{p(y_i \mid x)}{p(y_i)}}{\sum_{m=1}^K \dfrac{p(y_m \mid x)}{p(y_m)}}.
$$

交叉熵损失当且仅当 softmax 预测精确等于真实后验概率时取全局极小值，因此最优打分函数必然满足密度比对数形式：

$$
\boxed{
f^*(x, y) = \ln\frac{p(y \mid x)}{p(y)} + c(x),
}
$$

其中 $c(x)$ 是只依赖 $x$ 的任意函数（进 softmax 后分子分母精确抵消）。也就是说，**对比学习本质上是在做点互信息（PMI）密度比估计**！

#### 第 2 步：4 行零近似严格证明 $I(X; Y) \ge \ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f)$

对**任意**函数 $f(x, y)$ 与**任意有限** $K \ge 1$，把互信息 $I(X; Y_1)$（nats）和 $\ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f)$ 直接做差：

$$
\begin{aligned}
I(X; Y_1) - \big(\ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f)\big)
&= \mathbb{E}_{p(x, y_1)\prod_{j=2}^K p(y_j)}\!\left[
\ln\frac{p(y_1 \mid x)}{p(y_1)} - \ln\frac{K e^{f(x, y_1)}}{\sum_{j=1}^K e^{f(x, y_j)}}
\right] \\
&= \mathbb{E}_{p(x, y_1)\prod_{j=2}^K p(y_j)}\!\big[-\ln t(x, y_{1:K})\big],
\end{aligned}
$$

其中正随机变量 $t(x, y_{1:K}) = \dfrac{p(y_1)}{p(y_1 \mid x)} \cdot \dfrac{K e^{f(x, y_1)}}{\sum_{j=1}^K e^{f(x, y_j)}}$（定义在联合分布支撑集 $p(y_1 \mid x) > 0$ 上）。

现在祭出老朋友 $-\ln t \ge 1 - t$（$\forall t > 0$）：

$$
I(X; Y_1) - \big(\ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f)\big) \ge 1 - \mathbb{E}_{p(x, y_1)\prod_{j=2}^K p(y_j)}\big[t(x, y_{1:K})\big].
$$

睁大眼睛看最后这一步**测度变换魔法**：在期望积分里，$p(x, y_1) = p(x)p(y_1 \mid x)$ 乘上 $t$ 里的因子 $\frac{p(y_1)}{p(y_1 \mid x)}$，条件密度 $p(y_1 \mid x)$ 瞬间消掉，联合测度直接变成了完全对称的乘积测度 $p(x)\prod_{j=1}^K p(y_j)$！

$$
\begin{aligned}
\mathbb{E}_{p(x, y_1)\prod_{j=2}^K p(y_j)}[t]
&= \int_{\{p(y_1 \mid x) > 0\}} p(x)\left(\prod_{j=1}^K p(y_j)\right) \frac{K e^{f(x, y_1)}}{\sum_{j=1}^K e^{f(x, y_j)}}\,dx\,dy_1\cdots dy_K \\
&\le \mathbb{E}_{p(x)\prod_{j=1}^K p(y_j)}\!\left[\frac{K e^{f(x, y_1)}}{\sum_{j=1}^K e^{f(x, y_j)}}\right].
\end{aligned}
$$

（若联合支撑集覆盖整个乘积支撑集则取等号，否则严格更小，反而让下界更强！）最后利用在乘积测度 $p(x)\prod_{j=1}^K p(y_j)$ 下，$Y_1, Y_2, \dots, Y_K$ **完全独立同分布、地位绝对对称**，把分子换成 $K$ 个槽位的平均：

$$
\mathbb{E}_{p(x)\prod_{j=1}^K p(y_j)}\!\left[\frac{K e^{f(x, y_1)}}{\sum_{j=1}^K e^{f(x, y_j)}}\right]
= \sum_{i=1}^K \mathbb{E}_{p(x)\prod_{j=1}^K p(y_j)}\!\left[\frac{e^{f(x, y_i)}}{\sum_{j=1}^K e^{f(x, y_j)}}\right]
= \mathbb{E}\!\left[\frac{\sum_{i=1}^K e^{f(x, y_i)}}{\sum_{j=1}^K e^{f(x, y_j)}}\right]
= \mathbf{1}!
$$

因此 $1 - \mathbb{E}[t] \ge 0$ 严格成立！换算回 bits（同除以 $\ln 2$），得到无任何近似的 **InfoNCE 互信息下界定理**：

$$
\boxed{
I_{\text{nats}}(X; Y) \ge \ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f),
\qquad
I_{\text{bits}}(X; Y) \ge \log_2 K - \frac{\mathcal{L}_{\mathrm{InfoNCE}}(f)}{\ln 2}.
}
$$

#### 这条公式暴露的致命工程约束：$\log_2 K$ 批量天花板

再盯一眼 InfoNCE 损失本身：因为 softmax 里分子 $e^{f(x, y_1)}$ 是分母 $e^{f(x, y_1)} + \sum_{j=2}^K e^{f(x, y_j)}$ 的一项（且所有指数严格为正），比值永远落在 $(0, 1)$，于是 **$\mathcal{L}_{\mathrm{InfoNCE}}(f) > 0$ 恒成立**！这立刻给下界锁死了一道无论网络多大、训练多久都绝对捅不破的**批量天花板**：

$$
\log_2 K - \frac{\mathcal{L}_{\mathrm{InfoNCE}}(f)}{\ln 2} < \log_2 K!
$$

算几笔工程实账，你就彻底明白为什么视觉对比学习论文全在拼命卷批大小：
- **$K = 16$**：天花板仅 **$4\text{ bits}$**（顶多分辨 16 种粗粒度类别）；
- **$K = 256$**：天花板仅 **$8\text{ bits}$**（哪怕图文真实互信息高达 $20\text{ bits}$，下界过了 $8\text{ bits}$ 就死活涨不动了）；
- **$K = 4{,}096$**（SimCLR 标准批大小）：天花板 **$12\text{ bits}$**；
- **$K = 32{,}768$**（OpenAI CLIP 批大小）：天花板 **$15\text{ bits}$**；
- **$K = 65{,}536$**（MoCo 动量队列）：天花板 **$16\text{ bits}$**。

在下图右面板里，我们用离散 $M = 2^I$ 均匀信道上的精确最优打分函数（此时随机碰撞数 $C \sim \mathrm{Binomial}(K - 1, 2^{-I})$，精确损失 $\mathcal{L}_{\text{bits}} = \mathbb{E}[\log_2(1 + C)]$，零蒙特卡洛噪声）画出了 $K = 16, 256, 4096, 32768$ 四条曲线：每一条在前段都紧贴理想对角线 $y = I(X; Y)$，但一接近 $\log_2 K$ 就立刻拐弯躺平。

![Fano 误差概率下界与 InfoNCE 互信息下界的 log₂ K 批量天花板](/notes-assets/4e9405bae196aff68e2a42df.svg)

---

## 5．可运行代码实战：Blahut–Arimoto IB 求解器 + VIB 与 InfoNCE 数值核验

光推公式不过瘾，下面直接写两段能跑通、能复现本章全部核心曲线与数字的代码。

### 5.1 零依赖纯 Python：精确迭代 Blahut–Arimoto 信息瓶颈求解器

这段代码只用到 Python 标准库 `math` 与 `random`，直接在第 4 节的 $6 \times 3$ 层次聚类联合分布上扫描 $\beta \in [0.5, 20.0]$，完整复现图 3 的相变临界点 $\beta_c = 1.7675$、Pareto 拐点（$\beta = 6.0$）以及逼近无损记忆角点的全过程：

```python
from __future__ import annotations

import math
import random


def kl_nats(p: list[float], q: list[float]) -> float:
    """精确计算离散 KL 散度 D_KL(p || q)（单位：nats）。"""
    return sum(pi * math.log(pi / max(qi, 1e-15)) for pi, qi in zip(p, q) if pi > 1e-15)


def blahut_arimoto_ib(
    px: list[float],
    py_given_x: list[list[float]],
    beta: float,
    n_t: int | None = None,
    max_iter: int = 5000,
    tol: float = 1e-11,
    seed: int = 7,
) -> tuple[float, float, int]:
    """
    迭代求解信息瓶颈不动点方程，返回 (I(X;T)_bits, I(T;Y)_bits, 迭代步数)。
    目标泛函：min_{p(t|x)} I(X;T) - beta * I(T;Y)
    """
    n_x = len(px)
    n_y = len(py_given_x[0])
    n_t = n_x if n_t is None else n_t
    py = [sum(px[x] * py_given_x[x][y] for x in range(n_x)) for y in range(n_y)]

    # 带微扰的近单位阵初始化，避免落入对称鞍点
    rng = random.Random(seed)
    pt_given_x = []
    for x in range(n_x):
        row = [rng.uniform(0.05, 0.25) for _ in range(n_t)]
        row[x % n_t] += 0.7
        s = sum(row)
        pt_given_x.append([v / s for v in row])

    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        # 1) 更新边缘分布 p(t) = sum_x p(x) p(t|x)
        pt = [sum(px[x] * pt_given_x[x][t] for x in range(n_x)) for t in range(n_t)]
        # 2) 更新解码分布 p(y|t) = sum_x p(x) p(y|x) p(t|x) / p(t)
        py_given_t = [
            [1.0 / n_y] * n_y
            if pt[t] < 1e-15
            else [
                sum(px[x] * py_given_x[x][y] * pt_given_x[x][t] for x in range(n_x)) / pt[t]
                for y in range(n_y)
            ]
            for t in range(n_t)
        ]
        # 3) 按 Blahut-Arimoto Gibbs 公式更新编码器 p(t|x)（log-sum-exp 防溢出）
        new_pt_given_x = []
        max_diff = 0.0
        for x in range(n_x):
            log_w = [
                -1e9
                if pt[t] < 1e-15
                else math.log(pt[t]) - beta * kl_nats(py_given_x[x], py_given_t[t])
                for t in range(n_t)
            ]
            m = max(log_w)
            w = [math.exp(v - m) for v in log_w]
            z = sum(w)
            row = [v / z for v in w]
            max_diff = max(max_diff, max(abs(row[t] - pt_given_x[x][t]) for t in range(n_t)))
            new_pt_given_x.append(row)
        pt_given_x = new_pt_given_x
        if max_diff < tol:
            break

    # 计算最终互信息（bits）
    pt = [sum(px[x] * pt_given_x[x][t] for x in range(n_x)) for t in range(n_t)]
    py_given_t = [
        [1.0 / n_y] * n_y
        if pt[t] < 1e-15
        else [
            sum(px[x] * py_given_x[x][y] * pt_given_x[x][t] for x in range(n_x)) / pt[t]
            for y in range(n_y)
        ]
        for t in range(n_t)
    ]
    ixt = max(
        0.0,
        sum(
            px[x] * pt_given_x[x][t] * math.log2(pt_given_x[x][t] / pt[t])
            for x in range(n_x)
            for t in range(n_t)
            if px[x] * pt_given_x[x][t] > 1e-15 and pt[t] > 1e-15
        ),
    )
    ity = max(
        0.0,
        sum(
            pt[t] * py_given_t[t][y] * math.log2(py_given_t[t][y] / py[y])
            for t in range(n_t)
            for y in range(n_y)
            if pt[t] * py_given_t[t][y] > 1e-15 and py[y] > 1e-15
        ),
    )
    return ixt, ity, iters


if __name__ == "__main__":
    # 6 个输入态构成 3 个语义簇（每簇含 1 个清晰态 + 1 个噪声态），均匀先验 p(x)=1/6
    py_given_x = [
        [0.94, 0.04, 0.02],  # x=0: 簇 0（清晰）
        [0.64, 0.24, 0.12],  # x=1: 簇 0（带噪）
        [0.03, 0.93, 0.04],  # x=2: 簇 1（清晰）
        [0.18, 0.64, 0.18],  # x=3: 簇 1（带噪）
        [0.02, 0.05, 0.93],  # x=4: 簇 2（清晰）
        [0.14, 0.22, 0.64],  # x=5: 簇 2（带噪）
    ]
    px = [1.0 / 6.0] * 6
    py = [sum(px[x] * py_given_x[x][y] for x in range(6)) for y in range(3)]
    hx = math.log2(6)
    ixy = -sum(p * math.log2(p) for p in py) + sum(
        px[x] * py_given_x[x][y] * math.log2(py_given_x[x][y]) for x in range(6) for y in range(3)
    )
    print(f"基准极限: H(X) = {hx:.4f} bits, I(X;Y) = {ixy:.4f} bits\n")
    print(f"{'beta':>6s} | {'I(X;T) bits':>11s} | {'I(T;Y) bits':>11s} | {'保留比例':>8s} | {'迭代步':>6s}")
    print("-" * 56)
    for beta in [0.5, 1.0, 1.5, 2.0, 2.5, 4.0, 6.0, 10.0, 15.0, 20.0]:
        best = min(
            (
                (ixt - beta * ity, ixt, ity, iters)
                for seed in (7, 19, 42)
                for ixt, ity, iters in [blahut_arimoto_ib(px, py_given_x, beta, seed=seed)]
            ),
            key=lambda z: z[0],
        )
        _, ixt, ity, iters = best
        print(f"{beta:6.2f} | {ixt:11.5f} | {ity:11.5f} | {100.0 * ity / ixy:7.2f}% | {iters:6d}")
```

运行输出（已实测验证）：
- $\beta \in \{0.5, 1.0, 1.5\}$：$I(X;T) = 0.00000$、$I(T;Y) = 0.00000$（低于 $\beta_c = 1.7675$ 全部坍塌）；
- $\beta = 2.5$：$I(X;T) = 0.86970$、$I(T;Y) = 0.42144$（$57.57\%$）；
- $\beta = 6.0$（Pareto 拐点）：$I(X;T) = 1.53987$、$I(T;Y) = 0.62542$（$85.43\%$）；
- $\beta = 10.0$：$I(X;T) = 2.13230$、$I(T;Y) = 0.69768$（$95.30\%$）；
- $\beta = 20.0$：$I(X;T) = 2.54407$、$I(T;Y) = 0.73037$（$99.77\%$，几乎重合于 $(H(X), I(X;Y)) = (2.5850, 0.7321)$）。

### 5.2 PyTorch 工程实现：VIB（重参数化 + KL 闭式解）与对称 InfoNCE 损失

下面给出生产可直接复用的 PyTorch 核心模块，重点标出最容易写错的两个符号细节：（1）VIB 的 KL 散度必须在潜维度 `dim=-1` 上**求和**再对 batch 取均值，而不是对潜维度取均值（否则隐式把 $\gamma$ 缩小了 $d_z$ 倍！）；（2）InfoNCE 的 `log(K) - loss` 直接给出**实时互信息下界（nats）**，除以 $\ln 2$ 就是 bits，训练期可以直接打进 TensorBoard 监控是否撞上了 $\log_2 K$ 天花板：

```python
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class VariationalInformationBottleneck(nn.Module):
    """有监督变分信息瓶颈（VIB = 有监督 beta-VAE），使用标准高斯先验 r(t) = N(0, I)。"""

    def __init__(self, in_dim: int, latent_dim: int, num_classes: int, gamma: float = 1e-3):
        super().__init__()
        self.gamma = gamma  # gamma = 1 / beta，越大压缩越狠
        self.encoder = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        self.decoder = nn.Linear(latent_dim, num_classes)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        # 截断 logvar 防数值溢出；std = exp(0.5 * logvar)
        logvar = self.fc_logvar(h).clamp(min=-10.0, max=10.0)
        std = torch.exp(0.5 * logvar)

        # 重参数化采样：t = mu + std * eps
        t = mu + std * torch.randn_like(std) if self.training else mu
        logits = self.decoder(t)

        # 1) 任务项上界：-E[log q_psi(y|t)]（nats）
        ce_loss = F.cross_entropy(logits, y)
        # 2) 压缩项上界：E_x[D_KL(N(mu, std^2) || N(0, I))]（对潜维度求和，再对 batch 取均值！）
        kl_nats = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
        total_loss = ce_loss + self.gamma * kl_nats

        return {
            "loss": total_loss,
            "ce_nats": ce_loss.detach(),
            "ixt_upper_bits": (kl_nats / math.log(2.0)).detach(),
        }


def symmetric_infonce_loss(
    z_x: torch.Tensor, z_y: torch.Tensor, temperature: float = 0.07
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    CLIP / SimCLR 风格对称 InfoNCE 损失。
    输入: z_x, z_y 形状均为 (K, D)，批大小 K 即为候选总数（1 正 + K-1 负）。
    返回: (loss_nats, mi_lower_bound_bits)
    """
    z_x = F.normalize(z_x, dim=-1)
    z_y = F.normalize(z_y, dim=-1)
    K = z_x.shape[0]

    # 相似度矩阵 logits[i, j] = <z_x[i], z_y[j]> / tau，对角线 (i, i) 为正样本
    logits = (z_x @ z_y.T) / temperature
    labels = torch.arange(K, device=z_x.device)

    loss_x2y = F.cross_entropy(logits, labels)
    loss_y2x = F.cross_entropy(logits.T, labels)
    loss_nats = 0.5 * (loss_x2y + loss_y2x)

    # 严格互信息下界（bits）：log2(K) - L_InfoNCE / ln(2) <= log2(K)
    mi_lower_bits = math.log2(K) - loss_nats.detach() / math.log(2.0)
    return loss_nats, mi_lower_bits
```

顺手附上一小段**零依赖纯 Python 数值验证脚本**（在任意仅有标准库的机器上都能直接跑），在已知精确互信息 $I_{\text{bits}}(X; Y) = -\frac{d}{2}\log_2(1 - \rho^2)$ 的 $d$ 维相关高斯分布上，拿精确最优打分函数 $f^*(x, y) = \sum_{i=1}^d \left[\frac{y_i^2}{2} - \frac{(y_i - \rho x_i)^2}{2(1 - \rho^2)}\right]$ 实测验证 InfoNCE 下界如何精准贴近真值、又如何在 $\log_2 K$ 处撞墙封顶：

```python
from __future__ import annotations

import math
import random


def verify_infonce_gaussian_ceiling(true_mi_bits: float, K: int, d: int = 4, trials: int = 300, seed: int = 42) -> float:
    """在 d 维相关高斯上用最优打分函数实测 InfoNCE 互信息下界（bits）。"""
    rng = random.Random(seed)
    one_minus_r2 = 2.0 ** (-2.0 * true_mi_bits / d)
    rho = math.sqrt(max(0.0, 1.0 - one_minus_r2))
    s_cond = math.sqrt(one_minus_r2)

    def f_star(xs: list[float], ys: list[float]) -> float:
        return sum(0.5 * y * y - ((y - rho * x) ** 2) / (2.0 * one_minus_r2) for x, y in zip(xs, ys))

    loss_nats = 0.0
    for _ in range(trials):
        xs = [rng.gauss(0.0, 1.0) for _ in range(d)]
        y_pos = [rho * x + s_cond * rng.gauss(0.0, 1.0) for x in xs]
        scores = [f_star(xs, y_pos)]
        for _ in range(K - 1):
            y_neg = [rng.gauss(0.0, 1.0) for _ in range(d)]
            scores.append(f_star(xs, y_neg))
        m = max(scores)
        lse = m + math.log(sum(math.exp(s - m) for s in scores))
        loss_nats += lse - scores[0]
    return math.log2(K) - (loss_nats / trials) / math.log(2.0)


if __name__ == "__main__":
    # 实测真实 MI = 12.0 bits 时，K=16 (天花板 4b) vs K=256 (天花板 8b)
    for K in (16, 256):
        est = verify_infonce_gaussian_ceiling(true_mi_bits=12.0, K=K, trials=300)
        print(f"真实 MI = 12.00 bits | K = {K:3d} (天花板 {math.log2(K):4.1f} bits) -> InfoNCE 实测下界 = {est:.2f} bits")
```

实测结果：当真实互信息高达 $12.00\text{ bits}$ 时，$K = 16$ 的最优打分函数被死死按在 $3.99\text{ bits}$（天花板 $4.0$）；$K = 256$ 被死死按在 $7.90\text{ bits}$（天花板 $8.0$）——无论把打分网络训到多完美，永远突破不了 $\log_2 K$。

---

## 6．生产环境三大静默故障排查清单

信息论公式落到真实训练流水线里时，最危险的不是直接 `NaN` 报错，而是 **loss 看着一路丝滑下降、指标却悄悄报废**。以下三条是最常见的静默事故：

### 故障一：在确定性连续网络里硬算 $I(X; T)$，测出“伪压缩相”

- **静默症状**：你给一个普通确定性 MLP / Transformer（使用 `tanh`、`GELU` 或 `LeakyReLU`）的中间激活值做均匀分箱直方图，画出一张漂亮的“信息平面轨迹”，发现训练后期 $I(X; T)$ 突然暴跌，以为网络自发实现了信息瓶颈压缩。
- **数学根因**：第 1 节已严格证明，对任何光滑可逆连续变换 $T = f(X)$，**真实连续互信息 $I(X; T) \equiv +\infty$ 恒定不变**！你在直方图里看到的“压缩”，很大概率只是 Saxe 等人（ICLR 2018）指出的分箱伪影——比如 `tanh` 激活饱和把所有样本挤进了靠近 $\pm 1$ 的两个分箱里，或者 ReLU 权重缩放改变了分布支撑宽度，而真实信息量根本没减少。
- **排查与修复**：
  1. 若真想控制并度量 $I(X; T)$，必须在瓶颈层**显式注入随机信道噪声** $T = \mu_\phi(x) + \sigma_\phi(x)\odot\varepsilon$（VIB），此时 $I(X; T)$ 才严格有限且有 $\mathbb{E}[D_{\mathrm{KL}}(p_\phi(t \mid x) \,\|\, r(t))]$ 这一可验证上界；
  2. 对确定性网络评估表示压缩，请改测线性探针的 $\mathcal{V}$-information、有效秩（Effective Rank）或输入微扰雅可比范数，切忌把固定步长直方图当真实互信息。

### 故障二：InfoNCE 批量天花板 $\log_2 K$ 饱和与“假负样本碰撞（False-Negative Collision）”双面夹击

- **静默症状**：对比学习训练前期准确率猛涨，中期 loss 停滞不前、微调下游细粒度检索一直拉胯；或者你把 batch size $K$ 从 $256$ 暴力拉到 $4{,}096$ 后，同类别样本的表示反而开始互相排斥、聚类轮廓系数暴跌。
- **数学根因**：这是一个两头受气的经典矛盾：
  - **$K$ 太小**：撞上 $\log_2 K$ 天花板（例如 $K = 256 \implies \le 8\text{ bits}$），只要正负样本靠最粗浅的纹理就能区分，loss 已经逼近 $0$，梯度信号提前熄火，网络压根不去学更深层的语义；
  - **$K$ 盲目过大且语义类别数 $C$ 有限**：在一个含 $K$ 条样本的 batch 里，把其余 $K - 1$ 条统统当负样本推开，期望的**同类假负样本碰撞数**为 $\mathbb{E}[\text{FN}] = \frac{K - 1}{C}$。例如只有 $C = 100$ 个细分类却硬开 $K = 4{,}096$，每条样本每步都在把约 **$41$ 个自己的同类兄弟当成敌人往外踹**！
- **排查与修复**：
  1. 监控 $\log_2 K - \mathcal{L}_{\mathrm{InfoNCE}} / \ln 2$ 与 $\log_2 K$ 的间隙：若间隙已经小于 $0.3\text{ bits}$，说明撞上批量天花板，需要扩 batch、加动量队列（MoCo）或换用不受全局 softmax 批量约束的成对 Sigmoid 损失（SigLIP）；
  2. 估算碰撞比 $(K - 1) / C$：当该比值 $> 1$ 时，必须启用**去偏对比损失（Debiased Contrastive Loss）**、基于标签/聚类的假负样本掩码（Supervised Contrastive / False-Negative Elimination），或调高温度 $\tau$ 减轻对高相似度假负样本的过度排斥。

### 故障三：VIB / $\beta$-VAE 掉进 $\beta < \beta_c$ 相变坍塌陷阱（Posterior Collapse）

- **静默症状**：VIB 或 $\beta$-VAE 训练几十步后，`kl_nats` 精准归零（比如 $< 10^{-4}$），`ce_loss` 死死卡在标签边缘熵 $H(Y)$（比如 10 分类卡在 $\ln 10 \approx 2.3026$）一动不动，编码器彻底躺平，不管输入什么图都输出一模一样的 $\mu_\phi(x) \approx 0, \sigma_\phi(x) \approx 1$。
- **数学根因**：回头看图 3 的相区 I！当你从第 0 步就把 KL 惩罚权重 $\gamma = 1/\beta$ 设得大于 $1/\beta_c = \eta_{\chi^2}$ 时，原点 $I(X; T) = 0$ 是拉格朗日泛函的**局部甚至全局极小值**。训练初期解码器 $q_\psi(y \mid t)$ 还是随机初始化的，根本提取不出 $I(T; Y)$，于是编码器发现把 KL 压到 $0$ 最划算；一旦编码器坍塌成常数，解码器收不到任何信号也学不动，双方陷入死锁。
- **排查与修复**：
  1. **KL 退火预热（KL Warm-up Annealing）**：前 $10\%\text{–}20\%$ 步把 $\gamma$ 从 $0$ 线性爬坡到目标值（等价于把 $\beta$ 从 $+\infty$ 慢慢降下来，先让解码器站稳脚跟跨过 $\beta_c$ 再开始收紧瓶颈）；
  2. **自由比特底线（Free Bits）**：把逐维 KL 改成 $\sum_j \max(\mathrm{KL}_j, \lambda_{\text{free}})$（如 $\lambda_{\text{free}} = 0.25\text{ nats}$），防止在早期就把所有潜通道提前捏死；
  3. 实时盯紧 `ixt_upper_bits` 曲线：若开训前几百步内就掉到 $< 0.05\text{ bits}$，立刻调低 $\gamma$ 或延长预热期。

---

## 7．概念自测题

**题一（逐点条件熵反增与互信息手算）：** 已知二元离散随机变量对 $(X, Y)$ 的联合概率分布表如下：
- $P(X = 0, Y = 0) = 0.64$，$P(X = 0, Y = 1) = 0.16$；
- $P(X = 1, Y = 0) = 0.04$，$P(X = 1, Y = 1) = 0.16$。

请手算（单位 bits，保留 4 位小数）：（1）先验熵 $H(X)$；（2）逐点条件熵 $H(X \mid Y = 0)$ 与 $H(X \mid Y = 1)$；（3）平均条件熵 $H(X \mid Y)$ 与互信息 $I(X; Y)$。并检验 $H(X \mid Y = 1) > H(X)$ 与 $H(X \mid Y) < H(X)$ 是否同时成立。

**题二（强 DPI 多层衰减 vs 精确互信息）：** 设均匀二元信源 $X \sim \mathrm{Bern}(1/2)$（$H(X) = 1\text{ bit}$）依次穿过 $d = 4$ 层独立的二元对称信道 $\mathrm{BSC}(p = 0.15)$，得到输出 $Y_4$。
1. 请用强数据处理不等式计算 $I(X; Y_4)$ 的上界 $(1 - 2p)^{2d} H(X)$（单位 bits）；
2. 请用 4 层串联后的等效翻转概率 $p_4 = \frac{1 - (1 - 2p)^4}{2}$ 计算精确互信息 $I(X; Y_4) = 1 - H_2(p_4)$，并与强 DPI 上界比较。

**题三（Fano 精确检验与极小极大样本量）：**
1. 某 32 分类任务中，真实类别 $X \sim \mathrm{Unif}(\{1, \dots, 32\})$，带噪观测 $Y$ 满足互信息 $I(X; Y) = 2.0\text{ bits}$。请先算弱化 Fano 下界，再代入精确 Fano 不等式 $H_2(P_e) + P_e\log_2 31 \ge H(X \mid Y)$ 严格判定：“某算法宣称在该信道上能达到错误率 $P_e = 0.40$”在信息论上是否可能？（注：$\log_2 31 \approx 4.9542$，$H_2(0.40) \approx 0.9710$。）
2. 若在 $M = 32$ 元假设检验中，任意两个候选分布的单样本 KL 散度均满足 $D_{\mathrm{KL}}(P_j \,\|\, P_k) \le \bar{D} = 0.08\text{ nats}$，要让任何估计器的辨识错误率不超过 $P_e \le 0.50$，分别按弱化 Fano 与精确 Fano（nat 单位）计算至少需要多少条独立同分布样本 $n$（向上取整）？

**题四（Blahut–Arimoto 精确单步手算）：** 某二元标签信息瓶颈任务中，输入 $x_0$ 的条件标签分布为 $p(y \mid x_0) = (0.75, 0.25)$。当前第 $k$ 轮迭代的潜变量先验为 $p^{(k)}(t_0) = 0.6$、$p^{(k)}(t_1) = 0.4$，两个潜簇的预测中心分别为 $p^{(k)}(y \mid t_0) = (0.75, 0.25)$ 与 $p^{(k)}(y \mid t_1) = (0.25, 0.75)$。取逆温度参数 $\beta = 2$，请用 Blahut–Arimoto 方程精确手算更新后的编码概率 $p^{(k+1)}(t_0 \mid x_0)$ 与 $p^{(k+1)}(t_1 \mid x_0)$（写出最简分数与小数）。

**题五（高维高斯互信息与 InfoNCE 批量天花板）：** 设 $(X, Y)$ 由 $d = 4$ 对彼此独立的二元标准正态相关对 $(X_i, Y_i)$ 组成，每对的相关系数均为 $\rho = 0.99$。已知单对二元高斯的精确互信息为 $I_{\text{bits}}(X_i; Y_i) = -\frac{1}{2}\log_2(1 - \rho^2)$。
1. 请计算总真实互信息 $I_{\text{bits}}(X; Y)$；
2. 如果分别用批大小 $K = 64$ 与 $K = 4{,}096$ 的 InfoNCE 损失来估计这个互信息，各自的理论天花板是多少 bits？
3. 要让 InfoNCE 的 $\log_2 K$ 天花板至少不低于真实互信息 $I_{\text{bits}}(X; Y)$，批大小 $K$ 至少要开到多大（向上取整）？

### 参考答案与解题过程

#### 题一解答

先由联合表按行、列求和得出边缘分布：
- $P(X = 0) = 0.64 + 0.16 = 0.80$，$P(X = 1) = 0.04 + 0.16 = 0.20$；
- $P(Y = 0) = 0.64 + 0.04 = 0.68$，$P(Y = 1) = 0.16 + 0.16 = 0.32$。

1. **先验熵 $H(X)$**：
   $$
   H(X) = H_2(0.20) = -0.20\log_2 0.20 - 0.80\log_2 0.80 \approx 0.46439 + 0.25754 = \mathbf{0.7219\text{ bits}}.
   $$
2. **两个逐点条件熵**：
   - 当 $Y = 0$ 时，$P(X = 1 \mid Y = 0) = \frac{0.04}{0.68} = \frac{1}{17} \approx 0.05882$，于是
     $$
     H(X \mid Y = 0) = H_2\!\left(\frac{1}{17}\right) \approx \mathbf{0.3228\text{ bits}}.
     $$
   - 当 $Y = 1$ 时，$P(X = 1 \mid Y = 1) = \frac{0.16}{0.32} = 0.5000$，于是
     $$
     H(X \mid Y = 1) = H_2(0.5) = \mathbf{1.0000\text{ bit}}.
     $$
3. **平均条件熵与互信息**：
   $$
   H(X \mid Y) = 0.68 \times 0.32276 + 0.32 \times 1.0000 \approx 0.21948 + 0.32000 = \mathbf{0.5395\text{ bits}},
   $$
   $$
   I(X; Y) = H(X) - H(X \mid Y) \approx 0.72193 - 0.53947 = \mathbf{0.1825\text{ bits}}.
   $$

检验结论：观测到 $Y = 1$ 时逐点条件熵 $1.0000\text{ bit} > H(X) = 0.7219\text{ bits}$（上升了 $38.5\%$），但加权平均后 $H(X \mid Y) = 0.5395\text{ bits} < 0.7219\text{ bits}$，互信息严格为正，两条不等式同时成立。

#### 题二解答

1. **强 DPI 上界**：单层 $\mathrm{BSC}(0.15)$ 的 KL 收缩系数为
   $$
   \eta_{\mathrm{KL}} = (1 - 2 \times 0.15)^2 = 0.7^2 = 0.49.
   $$
   级联 $d = 4$ 层后，强 DPI 上界为：
   $$
   I(X; Y_4) \le \eta_{\mathrm{KL}}^4\, H(X) = 0.49^4 \times 1 = \mathbf{0.057648\text{ bits}}.
   $$
2. **精确互信息**：4 层串联后的等效翻转概率为
   $$
   p_4 = \frac{1 - (1 - 2 \times 0.15)^4}{2} = \frac{1 - 0.7^4}{2} = \frac{1 - 0.2401}{2} = \mathbf{0.37995}.
   $$
   查算二元熵 $H_2(0.37995) \approx 0.958007\text{ bits}$，因此精确互信息为：
   $$
   I(X; Y_4) = 1 - H_2(0.37995) \approx \mathbf{0.041993\text{ bits}}.
   $$

对比可见：精确互信息 $0.0420\text{ bits}$ 严格落在强 DPI 上界 $0.0576\text{ bits}$ 之下（两者同量级，已经把原始 $1\text{ bit}$ 信息吃掉了超过 $95\%$）。

#### 题三解答

1. **错误率 $P_e = 0.40$ 可行性判定**：
   均匀 32 分类的先验熵 $H(X) = \log_2 32 = 5.0\text{ bits}$，已知 $I(X; Y) = 2.0\text{ bits}$，所以残余条件熵 $H(X \mid Y) = 5.0 - 2.0 = \mathbf{3.0\text{ bits}}$。
   - 弱化 Fano 下界：
     $$
     P_e \ge \frac{H(X \mid Y) - 1}{\log_2 31} = \frac{2.0}{4.95420} \approx \mathbf{0.4037}.
     $$
     光看弱界就已经超过 $0.40$ 了！
   - 精确 Fano 代入检验：把 $P_e = 0.40$ 代入左边，
     $$
     H_2(0.40) + 0.40 \log_2 31 \approx 0.97095 + 0.40 \times 4.95420 = 0.97095 + 1.98168 = \mathbf{2.95263\text{ bits}} < 3.0\text{ bits}!
     $$
     由于 $g(p) = H_2(p) + p\log_2 31$ 在 $p \in [0, 31/32]$ 上严格单调递增，这说明任何译码器的真实错误率必然严格大于 $0.40$（精确数值解为 $P_e \ge \mathbf{0.4086}$）。因此该算法宣称的 $P_e = 0.40$ **违反信息论物理定律，绝对不可能实现**。

2. **极小极大最小样本量 $n$（$M = 32, \bar{D} = 0.08\text{ nats}, P_e \le 0.50$）**：
   - **弱化 Fano**：由 $P_e \ge 1 - \frac{n\bar{D} + \ln 2}{\ln 32}$，令右边 $\le 0.50$：
     $$
     n \ge \frac{\frac{1}{2}\ln 32 - \ln 2}{\bar{D}} = \frac{1.5 \ln 2}{0.08} \approx \frac{1.03972}{0.08} \approx 12.9965 \implies n \ge \mathbf{13\text{ 条样本}}.
     $$
   - **精确 Fano（nats）**：$H_2^{\text{nats}}(0.5) + 0.5\ln 31 \ge \ln 32 - I(V; Y^n) \ge \ln 32 - n\bar{D}$，解出：
     $$
     n \ge \frac{\ln 32 - \ln 2 - 0.5\ln 31}{0.08} = \frac{3.46574 - 0.69315 - 1.71699}{0.08} = \frac{1.05560}{0.08} \approx 13.195 \implies n \ge \mathbf{14\text{ 条样本}}.
     $$

#### 题四解答

先分别计算输入 $p(y \mid x_0) = (0.75, 0.25)$ 到两个潜簇中心 $p^{(k)}(y \mid t_0)$ 和 $p^{(k)}(y \mid t_1)$ 的 KL 散度（单位 nats）：
- 到 $t_0$：分布完全相同，故 $D_{\mathrm{KL}}\big((0.75, 0.25) \,\|\, (0.75, 0.25)\big) = \mathbf{0}$；
- 到 $t_1$：
  $$
  D_{\mathrm{KL}}\big((0.75, 0.25) \,\|\, (0.25, 0.75)\big)
  = 0.75\ln\frac{0.75}{0.25} + 0.25\ln\frac{0.25}{0.75}
  = (0.75 - 0.25)\ln 3
  = \mathbf{\frac{1}{2}\ln 3} \approx 0.549306\text{ nats}.
  $$

代入 Blahut–Arimoto 方程（$\beta = 2$）计算两个未归一化权重 $w(t) = p^{(k)}(t)\exp\!\big(-\beta D_{\mathrm{KL}}(p(y \mid x_0)\,\|\,p^{(k)}(y \mid t))\big)$：
- $w(t_0) = 0.6 \times e^{-2 \times 0} = 0.6 = \frac{3}{5}$；
- $w(t_1) = 0.4 \times e^{-2 \times \frac{1}{2}\ln 3} = 0.4 \times e^{-\ln 3} = 0.4 \times \frac{1}{3} = \frac{2}{15}$。

归一化配分函数 $Z(x_0, 2) = \frac{3}{5} + \frac{2}{15} = \frac{9 + 2}{15} = \frac{11}{15}$。因此更新后的编码概率为：

$$
p^{(k+1)}(t_0 \mid x_0) = \frac{9/15}{11/15} = \mathbf{\frac{9}{11}} \approx \mathbf{0.8182},
\qquad
p^{(k+1)}(t_1 \mid x_0) = \frac{2/15}{11/15} = \mathbf{\frac{2}{11}} \approx \mathbf{0.1818}.
$$

#### 题五解答

1. **总真实互信息**：因为 $4$ 对变量彼此独立，互信息直接可加：
   $$
   I_{\text{bits}}(X; Y)
   = 4 \times \left(-\frac{1}{2}\log_2(1 - 0.99^2)\right)
   = -2\log_2(1 - 0.9801)
   = -2\log_2(0.0199)
   \approx -2 \times (-5.65109)
   = \mathbf{11.3022\text{ bits}}.
   $$
2. **两种批大小的 InfoNCE 天花板**：
   - 当 $K = 64$ 时，天花板为 $\log_2 64 = \mathbf{6.0\text{ bits}}$——远低于真值 $11.30\text{ bits}$，估计器会被死死压瘪在 $6\text{ bits}$ 以下，丢失近一半信息量；
   - 当 $K = 4{,}096$ 时，天花板为 $\log_2 4096 = \mathbf{12.0\text{ bits}}$——终于高过真值 $11.30\text{ bits}$，使下界有机会逼近真实互信息（但在靠近天花板处仍存在有限样本偏移）。
3. **跨过真值所需的最小批大小 $K$**：
   要求 $\log_2 K \ge 11.30218$，即：
   $$
   K \ge 2^{11.30218} \approx 2525.19 \implies K \ge \mathbf{2{,}526}.
   $$
   （换言之，哪怕只面对一个 4 维强相关高斯玩具分布，用 $K = 256$ 或 $1{,}024$ 的批大小跑 InfoNCE 在数学上都绝对不可能恢复全部互信息！）

---

[数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [本课程目录](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [← 上一章](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/01-%E4%BF%A1%E6%81%AF%E7%86%B5%E3%80%81%E4%BA%A4%E5%8F%89%E7%86%B5%E3%80%81Kraft-%E4%B8%8D%E7%AD%89%E5%BC%8F%E4%B8%8E%E7%AE%97%E6%9C%AF%E7%BC%96%E7%A0%81/) · [下一章 →](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/03-MDL%E3%80%81Kolmogorov-%E5%A4%8D%E6%9D%82%E5%BA%A6%E3%80%81Solomonoff-%E5%BD%92%E7%BA%B3%E4%B8%8E%E5%8E%8B%E7%BC%A9%E5%8D%B3%E6%99%BA%E8%83%BD%E7%9A%84%E8%BE%B9%E7%95%8C/)
