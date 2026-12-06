---
title: 信息论与压缩 01｜信息熵、交叉熵、Kraft 不等式与算术编码
published: 2026-12-06
description: 从香农公理、Kraft–McMillan 不等式与 Gibbs 不等式出发，零跳步证明香农信源编码定理与交叉熵比特税，手写有限精度算术编码器打通语言模型与无损压缩的等价性，并拆穿跨词表 PPL 对比的 BPE 陷阱。
image: ""
tags:
  - 数学
  - 信息论
  - 数据压缩
  - 大模型
category: 数学
draft: false
slug: 数学/信息论与压缩/01-信息熵、交叉熵、Kraft-不等式与算术编码
lang: zh_CN
---

[数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [本课程目录](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [下一章 →](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/02-%E4%BA%92%E4%BF%A1%E6%81%AF%E3%80%81%E6%95%B0%E6%8D%AE%E5%A4%84%E7%90%86%E4%B8%8D%E7%AD%89%E5%BC%8F%E3%80%81Fano-%E7%95%8C%E4%B8%8E%E4%BF%A1%E6%81%AF%E7%93%B6%E9%A2%88/)

## 同样一段偏斜词流，为什么有人要花 2 bit，有人只要 1.23 bit？

假设你手里有一个极简的 4 词元（token）信源 $\mathcal{X} = \{A, B, C, D\}$，它在长文本里出现的真实概率分布严重偏斜：

$$
P = (0.70,\; 0.20,\; 0.08,\; 0.02).
$$

比如在代码日志里，$A$ 是出现七成以上的 `OK`，$B$ 是 `RETRY`，$C$ 是 `WARN`，$D$ 是罕见的 `FATAL`。现在要把一条包含一百万个符号的流无损存到硬盘上，摆在你面前有三种编码方案：

1. **最朴素的定长 2-bit 编码**：给四个符号各发 2 个比特——$A\mapsto\texttt{00}$、$B\mapsto\texttt{01}$、$C\mapsto\texttt{10}$、$D\mapsto\texttt{11}$。平均每个符号死板地交出 **$2.0000\text{ bits/symbol}$**，一百万个符号吃掉 $200$ 万比特（$250\text{ KB}$）。哪怕 `OK` 占了七成，它也得跟罕见的 `FATAL` 交一样的“房租”。
2. **Huffman 变长前缀码**：按概率从高到低发长短不一的码字——$A\mapsto\texttt{0}$（1 bit）、$B\mapsto\texttt{10}$（2 bit）、$C\mapsto\texttt{110}$（3 bit）、$D\mapsto\texttt{111}$（3 bit）。没有任何码字是另一个的前缀，解码器读到一位就能切开。平均码长立刻砍到：
   $$
   \mathbb{E}[\ell_{\text{Huff}}] = 0.70 \times 1 + 0.20 \times 2 + 0.08 \times 3 + 0.02 \times 3 = 0.70 + 0.40 + 0.24 + 0.06 = \mathbf{1.4000\text{ bits/symbol}}.
   $$
   一百万个符号只要 $140$ 万比特，立省 $30\%$ 硬盘空间。
3. **算术编码（Arithmetic Coding）**：把整条百万长度的符号流一口气塞进实数区间 $[0, 1)$ 里的一个极窄子区间。结果一百万个符号最终只吐出大约 **$122.9$ 万比特**，平均每个符号只要 **$1.2290\text{ bits/symbol}$**！

慢着——**$1.2290$ 这个数字到底是从哪儿冒出来的？** 是算术编码凑巧省出来的，还是宇宙里存在一堵谁也撞不穿的“无损压缩物理墙”？为什么最聪明的 Huffman 树已经被证明是“最优单符号前缀码”，却还是被死死按在 $1.4000$ 上，比极限白白多交了 $+0.1710\text{ bits/symbol}$？更进一步——大模型预训练天天最小化的交叉熵损失 $\mathcal{L}_{\text{CE}}$，跟压缩这百万个符号到底是不是**同一件事**？

今天这一章不跳步，拿出纸笔就能从头推到尾：**香农公理唯一锁定信息熵 → Kraft–McMillan 不等式锁死所有唯一可译码 → Gibbs 不等式与交叉熵比特税 → 算术编码打通“语言模型 = 无损压缩器”的精确等价（附完整 32-bit 整数编解码 Python 代码） → 拆穿跨词表 PPL 对比的 BPE 陷阱与生产排障清单**。

---

## 1．香农公理：为什么信息量非得长成 $-\log_2 p$？

很多人背了一辈子公式 $H(P) = -\sum_i p_i \log_2 p_i$，却总犯嘀咕：凭什么拿 $-\log_2 p$ 量“不确定性”？换成 $1 - p$、$1/p$ 或者方差不行吗？

1948 年 Claude Shannon 在《通信的数学理论》里给出了一份干脆利落的证明：**只要你对“不确定性度量 $H(p_1, \dots, p_n)$”提出三条几乎像废话一样合情合理的公理，函数形式就被彻底锁死成 $-\sum_i p_i \log_2 p_i$，连改一个系数的自由度都没有（除了换对数底数）。**

### 三条香农公理

设离散分布 $P = (p_1, \dots, p_n)$ 满足 $p_i \ge 0$ 且 $\sum_{i=1}^n p_i = 1$，我们要找一个实值函数 $H(p_1, \dots, p_n)$ 度量“抽样前的不确定性大小”：

1. **公理 1（连续性，Continuity）**：$H(p_1, \dots, p_n)$ 关于每个概率分量 $p_i$ 连续。直觉：把一枚硬币的正反面概率从 $(0.5, 0.5)$ 微调成 $(0.5001, 0.4999)$，不确定性只能微调，不能突然跳崖。
2. **公理 2（均匀分布单调性，Monotonicity）**：记 $n$ 个等可能结果的熵为 $A(n) \triangleq H\!\left(\frac{1}{n}, \dots, \frac{1}{n}\right)$。当等可能选项增多时，猜中结果更难，所以 $A(n)$ 关于正整数 $n$ **严格递增**（$A(1) < A(2) < A(3) < \cdots$）。
3. **公理 3（分组可加性 / 链式拆解，Grouping Axiom）**：把一个大随机选择拆成“先选大组、再在组内细分”两步，总不确定性必须等于“选大组的不确定性”加上“各个大组内部不确定性的加权平均”。精确写法：若把第 $1$ 个概率 $p_1$ 拆成 $m$ 个子结果 $(p_1 q_1, \dots, p_1 q_m)$（其中 $\sum_{j=1}^m q_j = 1$），则
   $$
   H(p_1 q_1, \dots, p_1 q_m,\, p_2, \dots, p_n)
   = H(p_1, p_2, \dots, p_n) + p_1\, H(q_1, \dots, q_m).
   $$
   （更一般地，把 $k$ 个组同时细分，就得到 $H(p_1 q_{1,1}, \dots, p_k q_{k,m_k}) = H(p_1, \dots, p_k) + \sum_{i=1}^k p_i H(q_{i,1}, \dots, q_{i,m_k})$。）

### 零跳步四步唯一性证明

**第 1 步（从分组公理推出乘积变加法 $A(mn) = A(m) + A(n)$）：**

考虑 $m \cdot n$ 个等可能结果（每个概率 $\frac{1}{mn}$），把它们均匀分成 $m$ 组，每组 $n$ 个。选哪一组的概率分布是均匀的 $\left(\frac{1}{m}, \dots, \frac{1}{m}\right)$，进到任意一组内部之后，子分布也是均匀的 $\left(\frac{1}{n}, \dots, \frac{1}{n}\right)$。直接套用公理 3：

$$
A(mn) = A(m) + \sum_{i=1}^m \frac{1}{m}\, A(n) = A(m) + A(n).
$$

（顺手代 $m = n = 1$：立刻得 $A(1) = A(1) + A(1) \implies A(1) = 0$——确定事件的不确定性恰好为 $0$！）反复数学归纳，对任意正整数 $m, k \ge 1$ 立刻有：

$$
A(m^k) = k\, A(m).
$$

**第 2 步（用 $2$ 的幂夹逼，强行锁出 $A(m) = c \log_2 m$）：**

任取整数 $m \ge 2$ 和任意大的正整数 $k \ge 1$。正整数 $m^k$ 一定落在某两个相邻的 $2$ 的幂次之间——也就是说，存在唯一非负整数 $r$，使得

$$
2^r \le m^k < 2^{r+1}.
$$

我们对这个双边不等式做**两件完全平行的操作**：

- **操作一（两边取 $\log_2$ 再除以 $k$）**：因为 $\log_2$ 严格递增，
  $$
  r \le k \log_2 m < r + 1
  \implies
  \frac{r}{k} \le \log_2 m < \frac{r}{k} + \frac{1}{k}.
  $$
- **操作二（两边套用函数 $A(\cdot)$ 再除以 $k\,A(2)$）**：由公理 2，$A$ 严格递增且 $A(2) > A(1) = 0$，再利用第 1 步的 $A(x^y) = y A(x)$：
  $$
  A(2^r) \le A(m^k) < A(2^{r+1})
  \implies
  r\, A(2) \le k\, A(m) < (r + 1)\, A(2)
  \implies
  \frac{r}{k} \le \frac{A(m)}{A(2)} < \frac{r}{k} + \frac{1}{k}.
  $$

盯住上面两行结论：实数 $\log_2 m$ 和实数 $\frac{A(m)}{A(2)}$ **被同时夹在同一个宽度只有 $\frac{1}{k}$ 的区间 $\left[\frac{r}{k},\, \frac{r}{k} + \frac{1}{k}\right)$ 里**！因此两者的绝对差必然满足：

$$
\left|\frac{A(m)}{A(2)} - \log_2 m\right| < \frac{1}{k}, \qquad \forall k \in \mathbb{Z}_+.
$$

让 $k \to \infty$，右边 $\frac{1}{k} \to 0$，两者只能严格相等！记正常数 $c = A(2) > 0$，于是对一切正整数 $n \ge 1$（$n=1$ 时 $0 = c \log_2 1$ 照样成立）：

$$
A(n) = c \log_2 n.
$$

如果约定“抛一次公平硬币（$n = 2$）的不确定性等于 $1\text{ bit}$”，即 $A(2) = 1$，常数 $c$ 就被钉死成 $c = 1$，从而 $A(n) = \log_2 n$。

**第 3 步（推广到所有有理数概率分布）：**

设分布 $P = (p_1, \dots, p_k)$ 的每个分量都是正有理数，通分写成 $p_i = \frac{n_i}{N}$，其中 $n_i \in \mathbb{Z}_+$ 且 $\sum_{i=1}^k n_i = N$。

反过来用一次公理 3：设想有一个 $N$ 面均匀骰子，总熵是 $A(N) = \log_2 N$。现在把这 $N$ 个等可能面按大小 $(n_1, n_2, \dots, n_k)$ 涂成 $k$ 种颜色：
- 第一步先看颜色（分布恰好是 $p_i = n_i / N$），不确定性是我们要算的 $H(p_1, \dots, p_k)$；
- 第二步已知落在第 $i$ 种颜色后，该颜色内部还有 $n_i$ 个等可能面，条件不确定性是 $A(n_i) = \log_2 n_i$。

由分组公理，两步合起来必须等于直接掷 $N$ 面骰子的总熵：

$$
\log_2 N = A(N) = H(p_1, \dots, p_k) + \sum_{i=1}^k p_i \log_2 n_i.
$$

移项，并把 $\log_2 N$ 写成 $\sum_{i=1}^k p_i \log_2 N$（因为 $\sum_i p_i = 1$），同类项合并：

$$
\begin{aligned}
H(p_1, \dots, p_k)
&= \sum_{i=1}^k p_i \log_2 N - \sum_{i=1}^k p_i \log_2 n_i \\
&= \sum_{i=1}^k p_i \log_2 \frac{N}{n_i}
= -\sum_{i=1}^k p_i \log_2 \frac{n_i}{N}
= -\sum_{i=1}^k p_i \log_2 p_i.
\end{aligned}
$$

**第 4 步（由有理数稠密性与连续性推广到任意实数分布）：**

任意实数概率分布 $P = (p_1, \dots, p_k)$ 都可以用一列正有理数分布 $P^{(m)} \to P$ 逼近。由公理 1（连续性），等式左边 $H(P^{(m)}) \to H(P)$；等式右边只需补充连续延拓约定 $0 \log_2 0 \triangleq \lim_{p \to 0^+} p \log_2 p = 0$，同样连续收敛。因此对**一切离散概率分布**，香农熵唯一具有形式：

$$
\boxed{
H(P) = -\sum_{i=1}^k p_i \log_2 p_i = \mathbb{E}_{X \sim P}\big[I(X)\big],
\qquad
I(x) \triangleq -\log_2 p(x).
}
\qquad \square
$$

### 自信息（惊奇度）与单位换算：bit vs nat

上面顺手浮现出的单事件量 $I(x) = -\log_2 p(x)$ 叫**自信息（Self-Information / Surprisal）**。它完美符合人类直觉：
- 太阳从东边升起（$p \approx 1$）：$I(x) = -\log_2 1 = 0\text{ bits}$，说了等于没说；
- 独立事件同时发生（$p(x, y) = p(x)p(y)$）：$I(x, y) = -\log_2(p(x)p(y)) = I(x) + I(y)$，**概率相乘、信息相加**——这正是对数函数的杀手锏。

顺手算一下开篇 4 词元信源 $P = (0.70, 0.20, 0.08, 0.02)$ 每个符号的自信息与总熵：
- $I(A) = -\log_2 0.70 \approx 0.5146\text{ bits}$（只值半个比特！），贡献 $0.70 \times 0.5146 = 0.3602$；
- $I(B) = -\log_2 0.20 \approx 2.3219\text{ bits}$，贡献 $0.20 \times 2.3219 = 0.4644$；
- $I(C) = -\log_2 0.08 \approx 3.6439\text{ bits}$，贡献 $0.08 \times 3.6439 = 0.2915$；
- $I(D) = -\log_2 0.02 \approx 5.6439\text{ bits}$，贡献 $0.02 \times 5.6439 = 0.1129$；
- 求和得 $H(P) = 0.3602 + 0.4644 + 0.2915 + 0.1129 = \mathbf{1.2290\text{ bits/symbol}}$！

**工程单位提醒**：信息论与压缩用底数 $2$，单位叫 **bit（比特）**；而 PyTorch / TensorFlow 里的 `CrossEntropyLoss` 因为求导方便（$\frac{d}{dx}\ln x = \frac{1}{x}$ 不用带多余常数），默认用自然对数 $\ln$，单位叫 **nat（奈特）**。两者永远靠一个常数互转：

$$
1\text{ nat} = \frac{1}{\ln 2}\text{ bits} \approx 1.4427\text{ bits},
\qquad
H_{\text{bit}}(P) = \frac{H_{\text{nat}}(P)}{\ln 2}.
$$

别小看这个 $\frac{1}{\ln 2}$——第 5 节我们会看到，生产代码里忘了除这个常数，就能让你的模型在 PPT 上“突破香农极限”整整 $30.7\%$。

---

## 2．前缀码与 Kraft–McMillan 不等式：码长的“宇宙总预算”

刚才从公理推出来的 $H(P) = 1.2290$ 还只是个漂亮的数学函数。它凭什么等于“物理磁盘上至少要花多少个 0/1 比特”？把“抽象概率”与“真实二进制码串”焊死在一起的桥梁，正是 **Kraft–McMillan 不等式**。

### 三类码本的嵌套层级

给定符号表 $\mathcal{X} = \{x_1, \dots, x_m\}$，一个二进制符号码（Symbol Code）是映射 $C: \mathcal{X} \to \{0, 1\}^+$，记第 $i$ 个码字的长度为 $\ell_i = |C(x_i)| \in \mathbb{Z}_+$。把码字首尾无缝拼接就得到对任意序列的扩展编码 $C^*(x_{i_1} x_{i_2} \cdots x_{i_k}) = C(x_{i_1})C(x_{i_2})\cdots C(x_{i_k})$。按解码难易程度，码本分三层严格嵌套：

$$
\text{前缀码（Prefix-Free / 即时码）}
\;\subsetneq\;
\text{唯一可译码（Uniquely Decodable, UD）}
\;\subsetneq\;
\text{非奇异码（Non-Singular）}.
$$

- **非奇异码**：单个符号互不撞码（$x_i \ne x_j \implies C(x_i) \ne C(x_j)$），但拼起来可能撞车。比如 $C = \{A\mapsto\texttt{0},\; B\mapsto\texttt{1},\; C\mapsto\texttt{01}\}$：单看三个码字都不一样，但收到比特流 `01` 时，你根本分不清原消息是 $AB$ 还是 $C$！
- **唯一可译码（UD）**：任意两条**不同**的有限符号序列，拼出来的二进制串绝不相同（$C^*$ 是单射）。只要读完一整串，就保证只有唯一一种拆法。
- **前缀码 / 即时码（Prefix-Free / Instantaneous）**：**没有任何一个码字是另一个码字的开头（前缀）**。解码器从左往右一位位扫，一旦匹配到码表里的某个码字，立刻确定边界、当场吐出符号，零前瞻（zero lookahead）。

### 一个容易看走眼的例子：非前缀、但依然唯一可译！

很多同学误以为“唯一可译 = 前缀码”，其实不然。来看下面这个 3 符号码本：

$$
C_{\text{UD}} = \{A \mapsto \texttt{0},\quad B \mapsto \texttt{01},\quad C \mapsto \texttt{011}\}.
$$

- **它显然不是前缀码**：`0` 是 `01` 和 `011` 的前缀，`01` 又是 `011` 的前缀。读到第一个 `0` 时，你不敢立刻输出 $A$，必须往后偷看几位。
- **但它确实是严格唯一可译码！** 为什么？盯住每个码字的结构：每个码字都以**恰好一个 `0` 开头**，后面跟着 $0$、$1$ 或 $2$ 个 `1`。所以把任意比特流丢过来——比如 `0110010110`——你只要在**每个 `0` 的正前方切一刀**：
  $$
  \texttt{011} \mid \texttt{0} \mid \texttt{01} \mid \texttt{011} \mid \texttt{0}
  \;\Longrightarrow\;
  C\; A\; B\; C\; A.
  $$
  切法绝对唯一！（它只是把前缀码 $\{\texttt{0}, \texttt{10}, \texttt{110}\}$ 整个左右倒过来写——变成“后缀码”，必须等到下一个 `0` 甚至流结束才能吐出前一个符号。）

顺手算一下它的**码长幂次和（Kraft 和）**：

$$
2^{-1} + 2^{-2} + 2^{-3} = \frac{1}{2} + \frac{1}{4} + \frac{1}{8} = 0.875 \le 1.
$$

对比前面那个撞车的非唯一可译码 $\{A\mapsto\texttt{0},\; B\mapsto\texttt{1},\; C\mapsto\texttt{01}\}$：它的 Kraft 和是 $2^{-1} + 2^{-1} + 2^{-2} = 1.25 > 1$，超预算了！这绝不是巧合——下面我们来证明：**任何唯一可译码（哪怕允许你任意前瞻、甚至等到海枯石烂读完整篇文件再倒推），码长都绝对不能打破 $\sum_i 2^{-\ell_i} \le 1$ 这道铁律。**

### 定理 2.1（Kraft 不等式：前缀码的充要条件，双向零跳步证明）

> **定理（Kraft, 1949）**：存在码长为正整数 $\ell_1, \ell_2, \dots, \ell_m$ 的二进制**前缀码**，当且仅当
> $$
> \boxed{\sum_{i=1}^m 2^{-\ell_i} \le 1.}
> $$

#### 方向一（必要性 $\implies$）：满二叉树叶子配额计数

把所有长度不超过 $\ell_{\max} \triangleq \max_{1 \le i \le m} \ell_i$ 的二进制串画成一棵高度为 $\ell_{\max}$ 的**满二叉树**（每步向左记 `0`，向右记 `1`）。这棵树的底层（深度 $\ell_{\max}$）一共有 $2^{\ell_{\max}}$ 片叶子。

现在把第 $i$ 个码字 $c_i$ 放进树里：它停在深度 $\ell_i$ 的某个节点上。从这个节点往下再走 $\ell_{\max} - \ell_i$ 层，会覆盖底层恰好 **$2^{\ell_{\max} - \ell_i}$ 片后代叶子**。

前缀码的定义说“没有码字是另一个码字的前缀”——翻译成树的语言，就是**没有任何两个码字节点存在祖先–后代关系**。等价地说，各个码字所独占的底层后代叶子集合**两两互不相交（disjoint）**！

既然它们两两不重叠，全都在同一棵只有 $2^{\ell_{\max}}$ 片叶子的树底下瓜分地盘，占领的叶子总数绝不可能超过总叶子数：

$$
\sum_{i=1}^m 2^{\ell_{\max} - \ell_i} \le 2^{\ell_{\max}}.
$$

两边同时除以正数 $2^{\ell_{\max}}$，立刻得到：

$$
\sum_{i=1}^m 2^{-\ell_i} \le 1.
$$

直觉特别好记：**在二进制码空间里，你手里的“总预算”永远是 $1$ 块钱。买一个长度为 $\ell$ 的短码字，就相当于把树上一整个子树全剪掉独占，立刻扣掉 $2^{-\ell}$ 元预算**——买一个 1-bit 码字直接花掉一半预算（$0.5$ 元），买一个 2-bit 码字花掉四分之一（$0.25$ 元），花超了 $1$ 元必然撞车。

#### 方向二（充分性 $\impliedby$）：贪心左对齐构造法

反过来，只要你给我一组正整数 $\ell_1, \dots, \ell_m$ 满足 $\sum_{i=1}^m 2^{-\ell_i} \le 1$，我们不用猜，直接动手造出一个合法前缀码！

1. 先把码长从小到大排好序：$\ell_1 \le \ell_2 \le \dots \le \ell_m$。
2. 对第 $i$ 个码字，计算它前面所有码字已经花掉的累计预算：
   $$
   F_i = \sum_{j=1}^{i-1} 2^{-\ell_j} \qquad (F_1 = 0).
   $$
   注意一个精妙的整除性质：对每个 $j < i$，都有 $\ell_j \le \ell_i$，所以 $2^{-\ell_j} = 2^{\ell_i - \ell_j} \cdot 2^{-\ell_i}$ 是 $2^{-\ell_i}$ 的**整数倍**！因此 $F_i$ 必然是 $2^{-\ell_i}$ 的整数倍，写进二进制小数里，小数点后第 $\ell_i$ 位往后**全都是 $0$**。
3. 把实数 $F_i \in [0, 1)$ 展开成二进制小数 $0.b_1 b_2 \cdots b_{\ell_i}$，直接取这前 $\ell_i$ 位作为第 $i$ 个码字 $c_i$！
4. 检验为什么绝不冲突：码字 $c_i$ 对应的所有“以 $c_i$ 开头的二进制小数”恰好构成半开二进区间 $I_i = [F_i,\, F_i + 2^{-\ell_i})$。而下一个码字的起点正是 $F_{i+1} = F_i + 2^{-\ell_i}$，且最后一个区间的右端点 $F_m + 2^{-\ell_m} = \sum_{i=1}^m 2^{-\ell_i} \le 1$！所以 $I_1, \dots, I_m$ 像砖块一样严丝合缝地依次铺在 $[0, 1)$ 内，**两两互不相交**——如果 $c_j$ 是 $c_i$ 的前缀，那么区间 $I_i$ 必然包含在 $I_j$ 内部，与两两不相交矛盾！这就彻底证明了构造出的码本是合法前缀码。$\square$

### 定理 2.2（McMillan 推广：为什么“非前缀唯一可译码”占不到半点便宜？）

你可能会不甘心：前缀码必须满足 $\sum 2^{-\ell_i} \le 1$，那像 $C_{\text{UD}} = \{\texttt{0}, \texttt{01}, \texttt{011}\}$ 这样允许往后偷看的**非前缀唯一可译码**，能不能靠牺牲解码实时性，换来更短的码长、让 $\sum 2^{-\ell_i}$ 偷偷突破 $1$ 呢？

1956 年 Brockway McMillan 用一个绝妙的 **$k$ 次幂多项式展开技巧**（后由 Karush 简化成 6 行）彻底打碎了这个幻想：

> **定理（McMillan, 1956）**：任何**唯一可译码（UD）**的码长 $\ell_1, \dots, \ell_m$ 都必须同样满足 Kraft 不等式 $\sum_{i=1}^m 2^{-\ell_i} \le 1$。

**零跳步证明（6 行神来之笔）：**

记 $S \triangleq \sum_{i=1}^m 2^{-\ell_i}$，$\ell_{\max} \triangleq \max_i \ell_i$。任取一个正整数 $k$，把 $S^k$ 按乘法分配律完全展开成 $m^k$ 项：

$$
S^k = \left(\sum_{i=1}^m 2^{-\ell_i}\right)^k
= \sum_{i_1=1}^m \sum_{i_2=1}^m \cdots \sum_{i_k=1}^m 2^{-(\ell_{i_1} + \ell_{i_2} + \cdots + \ell_{i_k})}.
$$

每一项 $(i_1, \dots, i_k)$ 恰好对应一条长度为 $k$ 的符号序列 $x_{i_1} \cdots x_{i_k}$，而指数里的和 $L = \ell_{i_1} + \cdots + \ell_{i_k}$ 正是这条序列拼接编码后的**总比特长度**！因为每个码字长度在 $1$ 到 $\ell_{\max}$ 之间，总长度 $L$ 必然落在 $k \le L \le k\ell_{\max}$ 范围内。

把所有总长度恰好等于 $L$ 的项合并到一起，记 $N(L)$ 为“编码总长度恰好等于 $L$ 的 $k$-符号序列条数”：

$$
S^k = \sum_{L = k}^{k\ell_{\max}} N(L)\, 2^{-L}.
$$

最关键的一击来了：因为码本是**唯一可译的**，任意两条不同的 $k$-符号序列，拼出来的长度为 $L$ 的二进制串必须互不相同！而世界上长度为 $L$ 的二进制串一共只有 $2^L$ 个。所以无论码本设计得多花哨，都绝不可能打破鸽巢原理：

$$
N(L) \le 2^L, \qquad \forall L.
$$

代入上式，指数 $2^L$ 与 $2^{-L}$ 精准相消成 $1$：

$$
S^k = \sum_{L = k}^{k\ell_{\max}} N(L)\, 2^{-L}
\le \sum_{L = k}^{k\ell_{\max}} 2^L \cdot 2^{-L}
= \sum_{L = k}^{k\ell_{\max}} 1
= k\ell_{\max} - k + 1
\le k\ell_{\max}.
$$

两边同时开 $k$ 次方根：

$$
S \le (k\ell_{\max})^{1/k} = \exp\!\left(\frac{\ln k + \ln \ell_{\max}}{k}\right).
$$

因为上式对**任意大的正整数 $k$** 都成立，让 $k \to \infty$：指数分子的对数增长远远跑不过分母的线性增长，$\frac{\ln k + \ln \ell_{\max}}{k} \to 0$，于是右边极限精确等于 $e^0 = 1$！所以

$$
S = \sum_{i=1}^m 2^{-\ell_i} \le 1. \qquad \square
$$

**这条定理对工程的威力太大了**：把 Kraft 充分性和 McMillan 必要性拼在一起看——**任何唯一可译码能做到的码长组合，前缀码也能原封不动做到！** 你完全不需要为了省比特去设计需要缓存前瞻的诡异非前缀码，安心用即读即译的前缀码，连半个比特都不亏。

---

## 3．香农信源编码定理与交叉熵比特税

有了 Kraft–McMillan 不等式这把锁，我们只需要再配一把 3 行就能证完的钥匙——**Gibbs 不等式**——就能一口气推完整个信息论第一定理，并且直接看穿大模型交叉熵损失的物理本质。

### 引理 3.1（Gibbs 不等式：$D_{\mathrm{KL}}(P \| Q) \ge 0$）

先准备一条微积分里最朴素的不等式：对一切 $x > 0$，

$$
\ln x \le x - 1, \qquad \text{等号当且仅当 } x = 1 \text{ 时成立}.
$$

（两行核验：令 $f(x) = x - 1 - \ln x$，求导 $f'(x) = 1 - \frac{1}{x}$，在 $(0, 1)$ 严格递减、在 $(1, \infty)$ 严格递增，故 $x = 1$ 是唯一全局严格最小值点 $f(1) = 0$。）

现在对任意两个离散分布 $P, Q$（记 $P$ 的支集为 $\mathcal{S} = \{i : p_i > 0\}$；若存在 $i \in \mathcal{S}$ 使得 $q_i = 0$，约定 $D_{\mathrm{KL}}(P\|Q) = +\infty$，不等式自动成立），把 **KL 散度（相对熵）** 的相反数写出来，换底成自然对数后逐项套用 $\ln x \le x - 1$：

$$
\begin{aligned}
-D_{\mathrm{KL}}(P \| Q)
&= -\sum_{i \in \mathcal{S}} p_i \log_2 \frac{p_i}{q_i}
 = \frac{1}{\ln 2} \sum_{i \in \mathcal{S}} p_i \ln \frac{q_i}{p_i} \\
&\le \frac{1}{\ln 2} \sum_{i \in \mathcal{S}} p_i \left(\frac{q_i}{p_i} - 1\right) \\
&= \frac{1}{\ln 2} \left(\sum_{i \in \mathcal{S}} q_i - \sum_{i \in \mathcal{S}} p_i\right)
 \le \frac{1}{\ln 2}(1 - 1) = 0.
\end{aligned}
$$

两边同乘 $-1$，立刻得到 **Gibbs 不等式**：

$$
\boxed{
D_{\mathrm{KL}}(P \| Q) = \sum_{i} p_i \log_2 \frac{p_i}{q_i} \ge 0,
\qquad
D_{\mathrm{KL}}(P \| Q) = 0 \iff P = Q.
}
$$

（等号成立条件也很清楚：第一步取等要求所有 $i \in \mathcal{S}$ 均有 $q_i / p_i = 1$ 即 $q_i = p_i$；第二步 $\sum_{i \in \mathcal{S}} q_i = 1$ 保证 $\mathcal{S}$ 外所有 $q_i = 0 = p_i$。顺便衔接你在 [优化与强化学习 01 · Bregman 散度、镜像下降与 KL 正则策略优化](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/) 里学过的几何视角：KL 散度正是以负香农熵 $\phi(p) = \sum_i p_i \log p_i$ 为生成函数的 Bregman 散度，其非负性等价于负熵的严格凸性！）

### 定理 3.2（香农信源编码定理：单符号编码的精确上下界）

> **定理（Shannon Source Coding Theorem, 单符号版）**：对分布为 $P$ 的离散信源，任意唯一可译码的期望码长 $\mathbb{E}_P[\ell] = \sum_i p_i \ell_i$ 必满足下界 $\mathbb{E}_P[\ell] \ge H(P)$；并且最优前缀码（Huffman 码）的期望码长 $\mathbb{E}_P[\ell^*]$ 严格满足：
> $$
> \boxed{H(P) \;\le\; \mathbb{E}_P[\ell^*] \;<\; H(P) + 1.}
> $$

#### 下界证明（拆出两项清清楚楚的“浪费来源”）

任取一个码长为 $\ell_1, \dots, \ell_m$ 的唯一可译码。由 McMillan 定理，其 Kraft 和 $Z \triangleq \sum_{j=1}^m 2^{-\ell_j} \le 1$。我们把 $2^{-\ell_i}$ 除以 $Z$ 归一成一个合法概率分布 $R$：

$$
r_i \triangleq \frac{2^{-\ell_i}}{Z} \implies 2^{-\ell_i} = Z \cdot r_i \implies \ell_i = -\log_2 r_i + \log_2 \frac{1}{Z}.
$$

把期望码长减去香农熵，直接代入上式：

$$
\begin{aligned}
\mathbb{E}_P[\ell] - H(P)
&= \sum_{i=1}^m p_i \ell_i + \sum_{i=1}^m p_i \log_2 p_i \\
&= \sum_{i=1}^m p_i \left(-\log_2 r_i + \log_2 \frac{1}{Z} + \log_2 p_i\right) \\
&= \underbrace{\sum_{i=1}^m p_i \log_2 \frac{p_i}{r_i}}_{D_{\mathrm{KL}}(P \| R) \,\ge\, 0}
 + \underbrace{\log_2 \frac{1}{Z}}_{\ge\, 0 \text{（因 } Z \le 1\text{）}}
\;\ge\; 0.
\end{aligned}
$$

看这最后一行，它把编码为什么达不到香农熵拆成了**两笔互不混淆的账**：
1. **$\log_2(1/Z)$**：树上没用满的叶子配额（只要前缀树是满的，$Z = 1$，这项归零）；
2. **$D_{\mathrm{KL}}(P \| R)$**：真实分布 $P$ 和码长隐含的“二进分布” $r_i = 2^{-\ell_i}$ 之间的散度！**等号 $\mathbb{E}_P[\ell] = H(P)$ 能取到，当且仅当 $Z = 1$ 且所有 $p_i$ 恰好都是 $2$ 的负整数次幂（dyadic 分布，比如 $(0.5, 0.25, 0.125, 0.125)$）**！

#### 上界证明（Shannon 码构造）

为了证明总能找到平均码长小于 $H(P) + 1$ 的前缀码，直接令每个符号取向上取整码长：

$$
\ell_i^{\text{Shannon}} = \big\lceil -\log_2 p_i \big\rceil.
$$

- **先验 Kraft 预算**：因为 $\lceil u \rceil \ge u$，所以 $2^{-\ell_i^{\text{Shannon}}} \le 2^{\log_2 p_i} = p_i$，求和得
  $$
  \sum_{i=1}^m 2^{-\ell_i^{\text{Shannon}}} \le \sum_{i=1}^m p_i = 1.
  $$
  由 Kraft 充分性，对应前缀码**必然存在**！
- **再算期望码长**：向上取整最多比真值多加不到 $1$（即 $-\log_2 p_i \le \lceil -\log_2 p_i \rceil < -\log_2 p_i + 1$）。两边同乘 $p_i$ 再求和：
  $$
  H(P) \le \mathbb{E}_P[\ell^{\text{Shannon}}] < H(P) + 1.
  $$
- 由于最优前缀码（Huffman 码）的平均码长一定不高于 Shannon 码（$\mathbb{E}_P[\ell^*] \le \mathbb{E}_P[\ell^{\text{Shannon}}]$），于是 $H(P) \le \mathbb{E}_P[\ell^*] < H(P) + 1$。$\square$

### 交叉熵比特税：拿错配模型 $Q$ 压缩真实世界 $P$

现实世界里，你几乎永远不知道真实分布 $P$，手里只有一个训练出来的语言模型 $Q$。如果你相信了模型 $Q$，按 $Q$ 的预测概率去构造 Shannon 前缀码：

$$
\ell_i^{(Q)} = \big\lceil -\log_2 q_i \big\rceil
\qquad \left(\text{检查 Kraft：}\sum_i 2^{-\ell_i^{(Q)}} \le \sum_i q_i = 1\text{，合法！}\right),
$$

然后把这套为 $Q$ 量身定制的码本，拿去压缩从**真实分布 $P$** 吐出来的数据流，平均每个符号要花多少比特？照抄刚才的夹逼：

$$
-\log_2 q_i \le \ell_i^{(Q)} < -\log_2 q_i + 1
\;\xLongrightarrow{\text{按真分布 } P \text{ 取期望}}\;
H(P, Q) \le \mathbb{E}_P\!\left[\ell^{(Q)}\right] < H(P, Q) + 1,
$$

其中 **交叉熵（Cross-Entropy）** 拆开写成一行，瞬间惊艳：

$$
\boxed{
H(P, Q)
\triangleq -\sum_{i} p_i \log_2 q_i
= \underbrace{-\sum_{i} p_i \log_2 p_i}_{\text{世界固有的不可压缩下界 } H(P)}
+ \underbrace{\sum_{i} p_i \log_2 \frac{p_i}{q_i}}_{\text{模型无知交的“比特税” } D_{\mathrm{KL}}(P \| Q)}.
}
$$

这句话值得刻在每个大模型工程师的工位上：
- **$H(P)$** 是人类语言 / 代码本身自带的固有随机性，神仙来了也压不下去；
- **$D_{\mathrm{KL}}(P \| Q)$** 是你的模型 $Q$ 没猜准真实分布 $P$ 所必须多交的**精确比特税（Bit Tax）**——每当 $Q$ 猜偏一点点，压缩同一批真实数据时就实打实多吐出 $D_{\mathrm{KL}}(P \| Q)$ 个多余比特；
- **交叉熵 $H(P, Q)$** 就是两者之和。在 [概率论与统计 06 · 对数几率、恰当评分规则与概率校准](/posts/%E6%95%B0%E5%AD%A6/%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E7%BB%9F%E8%AE%A1/06-%E5%AF%B9%E6%95%B0%E5%87%A0%E7%8E%87%E3%80%81%E6%81%B0%E5%BD%93%E8%AF%84%E5%88%86%E8%A7%84%E5%88%99%E4%B8%8E%E6%A6%82%E7%8E%87%E6%A0%A1%E5%87%86/) 里我们从评分规则角度见过它；在这里我们看到了它更硬核的物理身份：**最小化语言模型的交叉熵损失，数学上严格等价于把模型无知的比特税 $D_{\mathrm{KL}}(P \| Q)$ 压向零！**

**手算一笔比特税账单**：沿用开篇真分布 $P = (0.70, 0.20, 0.08, 0.02)$（$H(P) = 1.2290\text{ bits}$），假设一个训练欠拟合的粗糙模型猜出了 $Q = (0.40, 0.30, 0.20, 0.10)$：

$$
H(P, Q) = -\big(0.70\log_2 0.40 + 0.20\log_2 0.30 + 0.08\log_2 0.20 + 0.02\log_2 0.10\big)
\approx 0.9253 + 0.3474 + 0.1858 + 0.0664 = \mathbf{1.5249\text{ bits}}.
$$

两数一减，模型 $Q$ 每次预测都要白白缴纳 $D_{\mathrm{KL}}(P\|Q) = 1.5249 - 1.2290 = \mathbf{+0.2960\text{ bits/symbol}}$ 的比特税（额外多占 $24.1\%$ 的磁盘体积）。

### 手算反例：为什么偏斜信源能把 Huffman 码逼到 $12.4\times$ 膨胀？

回头看看香农定理里那个看似不起眼的 $+1$ 上界：$H(P) \le \mathbb{E}[\ell^*] < H(P) + 1$。很多教科书一带而过说“只差不到 1 比特，挺紧的了”。但在真实数据和 AI 压缩里，**这个 $+1$ 比特的整数壁垒是灾难性的！**

考虑一个在稀疏特征、二值掩码、高置信语言模型预测里司空见惯的偏斜信源——**$\mathrm{Bernoulli}(0.99)$**：符号 `0` 出现概率 $0.99$，符号 `1` 出现概率 $0.01$。

1. **真实信息熵**：
   $$
   H(0.99) = -0.99\log_2 0.99 - 0.01\log_2 0.01 \approx 0.01435 + 0.06644 = \mathbf{0.0808\text{ bits/symbol}}.
   $$
   平均每 $100$ 个符号里其实只藏着大约 $8.08$ 比特的信息！
2. **单符号 Huffman 编码**：只有两个符号，最优前缀码只能给 `0` 分配 1 bit（码字 `0`）、给 `1` 分配 1 bit（码字 `1`），**期望码长直接锁死在 $\mathbf{1.0000\text{ bit/symbol}}$**！
3. **灾难性膨胀**：实际开销比香农极限足足多交了 $+0.9192\text{ bits/symbol}$——**足足膨胀了 $1.0000 / 0.0808 \approx \mathbf{12.38\times}$**！把本来 10 MB 就能存完的文件硬生生吹成了 124 MB！

为什么连最优的 Huffman 码都救不了场？因为单符号前缀码被卡死在**整数比特壁垒**上：符号 `0` 的理想自信息只有 $-\log_2 0.99 \approx 0.0145\text{ bits}$，可你根本画不出一个长度为 $0.0145$ 比特的离散二叉树分支，哪怕是最短的码字也得咬牙花出整整 $1$ 比特！

下面这张双联图把左边开篇四符号的 **Kraft 前缀树剪枝配额** 和右边的 **交叉熵比特税 + Bernoulli(0.99) 整数壁垒灾难** 摆在同一张画布上：

![Kraft 前缀树配额守恒与交叉熵比特税分解](/notes-assets/45669abfb32d86b5aa103534.svg)

你可能会说：“那我把 $N$ 个符号打包成一个超级符号（Block Coding），一起建 Huffman 树不就行了吗？”——理论上确实能把单符号冗余压成 $< \frac{1}{N}$；但工程上直接死刑：**字母表大小会从 $|\mathcal{X}|$ 指数爆炸成 $|\mathcal{X}|^N$**！对于词表 $V = 128{,}000$ 的现代大语言模型，哪怕只打包 $N = 2$ 个 token，Huffman 树就要建 $1.6 \times 10^{10}$ 片叶子；打包 $N = 10$ 个 token，叶子数直接超过全宇宙原子总数！

我们需要一种**不需要建指数大码表、却能顺着自回归模型一步步给每个符号精确分配小数比特（比如 $0.0145\text{ bit}$）**的算法——这就是下一节的主角：**算术编码**。

---

## 4．算术编码、rANS 与“语言模型 = 无损压缩器”

算术编码（Arithmetic Coding，由 Elias 提出雏形、Rissanen 与 Pasco 系统化、Witten–Neal–Cleary 1987 给出经典有限精度整数实现）的破局思路极其惊艳：**别再给单个符号分配整数比特了，干脆把整条长度为 $N$ 的序列 $x_{1:N} = (x_1, \dots, x_N)$ 映射成实数轴 $[0, 1)$ 上的一个嵌套子区间 $[L_N, H_N)$！**

### 自回归区间细分与精确宽度定理

设我们手里有一个任意强大的自回归语言模型 $Q(x_t \mid x_{<t})$（比如 GPT、Llama、Qwen，或者一个简单的马尔可夫转移表）。词表按固定顺序排成 $0, 1, \dots, V-1$。在时刻 $t$，拿到模型预测的条件概率分布 $Q(\cdot \mid x_{<t})$ 后，定义该步的左、右累计分布函数（CDF）：

$$
F_t(s) = \sum_{u < s} Q(u \mid x_{<t}),
\qquad
F_t^+(s) = F_t(s) + Q(s \mid x_{<t}).
$$

显然对词表里每个符号 $s$，子区间 $[F_t(s), F_t^+(s))$ 的宽度恰好等于 $Q(s \mid x_{<t})$，而且所有符号的子区间两两不重叠，严丝合缝地拼满整个 $[0, 1)$。

编码器从初始区间 $[L_0, H_0) = [0, 1)$（宽度 $W_0 = 1$）出发，每读入一个真实符号 $x_t$，就把当前区间 $[L_{t-1}, H_{t-1})$ 按该步的条件 CDF 等比例切开，只保留 $x_t$ 对应的那一截：

$$
\boxed{
L_t = L_{t-1} + W_{t-1} \cdot F_t(x_t),
\qquad
H_t = L_{t-1} + W_{t-1} \cdot F_t^+(x_t),
\qquad
W_t = H_t - L_t.
}
$$

**一步归纳即可看出区间宽度的惊人恒等式**：

$$
W_t = H_t - L_t = W_{t-1} \cdot \big(F_t^+(x_t) - F_t(x_t)\big) = W_{t-1} \cdot Q(x_t \mid x_{<t}).
$$

从 $t = 1$ 一路连乘到 $t = N$，由概率论乘法链式法则，最终区间的宽度**严格等于整条序列在语言模型下的联合概率**：

$$
\boxed{
W_N = H_N - L_N = \prod_{t=1}^N Q(x_t \mid x_{<t}) = Q(x_{1:N}).
}
$$

而且不同序列 $x_{1:N} \ne x'_{1:N}$ 在首次分岔的那一步就已经切进了互不相交的子区间，后续再怎么细切也不可能重新相交！因此，只要发送一个**落在 $[L_N, H_N)$ 内部的二进制小数**（准确地说，让它对应的二进区间完全落进 $[L_N, H_N)$ 内部），解码器就能站在同一台自回归模型 $Q(\cdot \mid x_{<t})$ 上，每一步看看收到的二进制小数落在当前哪一个符号的子区间里，把 $x_1, x_2, \dots, x_N$ **一个不差地逐位还原出来**！

### 零跳步证明：总码长 $\le \lceil -\log_2 Q(x_{1:N}) \rceil + 2$ 比特

为了把一个二进制串 $b_1 b_2 \cdots b_k$ 发送出去，而且做到**前缀唯一可译**（即使后面接着任意其他比特、或者补零，解码值依然死死锁在 $[L_N, H_N)$ 内），我们只需寻找一个长度为 $k$ 的二进制整数 $m \in \{0, 1, \dots, 2^k - 1\}$，使得它张开的整个 $k$-bit 二进区间（dyadic interval）完全落在 $[L_N, H_N)$ 内部：

$$
\left[\frac{m}{2^k},\; \frac{m+1}{2^k}\right) \subseteq [L_N, H_N).
$$

这样的 $k$ 最小只要取多大？直接构造验证！取

$$
k = \big\lceil -\log_2 W_N \big\rceil + 1,
\qquad
m = \big\lceil 2^k L_N \big\rceil.
$$

逐条核对左右两个端点（零跳步）：
1. **左端点**：由向上取整定义 $m \ge 2^k L_N$，两边同除 $2^k$ 立刻得 $\frac{m}{2^k} \ge L_N$。
2. **右端点**：同样由向上取整定义 $m < 2^k L_N + 1$，因此 $m + 1 < 2^k L_N + 2$。两边同除 $2^k$：
   $$
   \frac{m + 1}{2^k} < L_N + \frac{2}{2^k} = L_N + 2^{-(k - 1)}.
   $$
   而我们的 $k$ 满足 $k - 1 = \lceil -\log_2 W_N \rceil \ge -\log_2 W_N$，两边取 $2$ 的负幂（单调递减反转不等号）得 $2^{-(k-1)} \le W_N$！代回上式立刻得出：
   $$
   \frac{m + 1}{2^k} < L_N + W_N = H_N!
   $$

两边同时满足 $L_N \le \frac{m}{2^k} < \frac{m+1}{2^k} < H_N$，整个 $k$-bit 码字区间严丝合缝地坐进了 $[L_N, H_N)$ 肚子里面！而在下面要写的**有限精度整数流式算术编码器**里，因为需要多吐 1 比特在流尾解除 E3 悬停歧义，总输出码长至多再多 $1$ 比特，也就是经典的**整串 +2 比特上界**：

$$
\boxed{
L_{\text{AC}}(x_{1:N}) \;\le\; \big\lceil -\log_2 Q(x_{1:N}) \big\rceil + 2
\;<\; -\log_2 Q(x_{1:N}) + 3.
}
$$

把两边同时除以序列长度 $N$，看一眼**平均每个符号的比特成本**：

$$
\frac{L_{\text{AC}}(x_{1:N})}{N}
\;\le\;
\underbrace{\frac{1}{N}\sum_{t=1}^N \big(-\log_2 Q(x_t \mid x_{<t})\big)}_{\text{语言模型在该序列上的交叉熵（bits/token）}}
+ \frac{3}{N}
\;\xrightarrow{\;N \to \infty\;}\;
H(P, Q)!
$$

**到这里，AI 领域最深刻的一座大桥正式合龙了——语言建模与无损压缩在数学上是严格等价的：**
- 你给 LLM 省下来的每 $0.01\text{ bit/token}$ 的交叉熵损失，接上算术编码器后，都会 **1:1 实时变成硬盘上省下来的 $0.01\text{ bit/token}$ 真实体积**；
- 哪怕面对 $\mathrm{Bernoulli}(0.99)$ 这种把 Huffman 逼疯 $12.4\times$ 的极端偏斜源，算术编码对 $N = 5{,}000$ 长度序列的摊销额外开销也只有 $3 / 5000 = 0.0006\text{ bits/symbol}$，直接贴死 $0.0808\text{ bits/symbol}$ 的香农理论底线！

### 3 步手算追踪：编码序列 `A B A`

拿开篇分布 $Q = (0.70, 0.20, 0.08, 0.02)$（对应符号 $A, B, C, D$）手算一遍序列 `A B A` 的全过程。各符号固定 CDF 切片为：$A \mapsto [0.00, 0.70)$、$B \mapsto [0.70, 0.90)$、$C \mapsto [0.90, 0.98)$、$D \mapsto [0.98, 1.00)$：

| 步数 $t$ | 读入符号 $x_t$ | 区间更新公式 | 细分后区间 $[L_t, H_t)$ | 区间宽度 $W_t$ | 累计自信息 $-\log_2 W_t$ |
|---|---|---|---|---|---|
| $0$ | （初始） | — | $[0.000,\; 1.000)$ | $1.000$ | $0.000\text{ bits}$ |
| $1$ | `A` $[0, 0.70)$ | $[0 + 1\cdot 0,\; 0 + 1\cdot 0.70)$ | $[0.000,\; 0.700)$ | $0.700$ | $0.515\text{ bits}$ |
| $2$ | `B` $[0.70, 0.90)$ | $[0 + 0.70\cdot 0.70,\; 0 + 0.70\cdot 0.90)$ | $[0.490,\; 0.630)$ | $0.140$ | $2.837\text{ bits}$ |
| $3$ | `A` $[0, 0.70)$ | $[0.49 + 0.14\cdot 0,\; 0.49 + 0.14\cdot 0.70)$ | **$[0.490,\; 0.588)$** | **$0.098$** | **$3.351\text{ bits}$** |

检查宽度：$W_3 = 0.70 \times 0.20 \times 0.70 = 0.098$，分毫不差！现在按刚证完的保底公式找二进制码字：
- $k = \lceil -\log_2 0.098 \rceil + 1 = \lceil 3.351 \rceil + 1 = \mathbf{5\text{ bits}}$；
- $m = \lceil 2^5 \times 0.490 \rceil = \lceil 15.68 \rceil = \mathbf{16}$，写成 5 位二进制就是 `10000`；
- 检验它张开的二进区间：$[16/32,\, 17/32) = [0.5000,\, 0.53125) \subset [0.490,\, 0.588)$！（事实上因为 $0.5000$ 刚好落在里面，哪怕只给 4 位码字 `1000`，其区间 $[8/16, 9/16) = [0.5000, 0.5625)$ 也已经完全塞进 $[0.490, 0.588)$ 里了。）

把这三步嵌套缩放和最底层的二进制码点画成一张图，整个算术编码的几何灵魂一眼看透：

![算术编码三步区间细分轨迹与二进制码点定位](/notes-assets/857ce6432c3bfd75cbab6662.svg)

顺手注意一下图最底部那条醒目的**红色虚线 $0.500$**——区间 $[0.490, 0.588)$ 左边差一点点不到 $0.5$、右边又超过了 $0.5$，刚好**骑在 $0.5$ 中线上**！这恰好引出了工程实现里最核心的一道坎。

### 有限精度整数重归一化：E1 / E2 / E3 缩放与 rANS 简介

上面的推导用的是“无限精度实数”，可一写进代码立刻就撞墙：哪怕序列只有 $N = 300$ 个 token，平均每个 token 概率 $0.1$，联合概率 $W_{300} = 10^{-300}$ 眼看就要砸穿 IEEE-754 `float64` 的最小正规数（$2^{-1022} \approx 2.2 \times 10^{-308}$），区间两端 $L_t$ 和 $H_t$ 在浮点数里直接粘成同一个数，全盘崩溃！

解决方案非常优雅——**用 $P$ 位无符号整数（如 $P = 32$）表示闭区间 `[low, high]` $\subseteq [0, 2^P - 1]$，每当最高位（MSB）已经板上钉钉、或者区间快被卡死在 $0.5$ 附近时，边编码边把区间放大 $2$ 倍吐出比特（Renormalization）**。记：

$$
\texttt{FULL} = 2^P, \qquad
\texttt{HALF} = 2^{P-1}\; (0.5), \qquad
\texttt{QUARTER} = 2^{P-2}\; (0.25), \qquad
\texttt{THREE\_QUARTERS} = 3 \cdot 2^{P-2}\; (0.75).
$$

每吃进一个符号、按整数累计频数表 `cdf`（总和 `TOTAL` 必须满足 $V \le \texttt{TOTAL} \le 2^{P-2}$，且每个非零概率符号**保底占至少 $1$ 刻度**以防区间归零）收缩 `[low, high]` 后，反复循环执行三条重归一化规则，直到一条都不满足为止：

1. **E1 规则（全在下半区：`high < HALF`）**：整个区间落进 $[0, 0.5)$，最终码点的第一位二进制**铁定是 `0`**！立刻输出 `0`（如果之前攒了 `pending` 个悬而未决的位，紧跟着补吐 `pending` 个 `1` 并清零），然后把 $[0, 0.5)$ 线性拉伸回 $[0, 1)$：
   $$
   \texttt{low} \leftarrow 2\cdot\texttt{low}, \qquad \texttt{high} \leftarrow 2\cdot\texttt{high} + 1.
   $$
2. **E2 规则（全在上半区：`low >= HALF`）**：整个区间落进 $[0.5, 1)$，最高位**铁定是 `1`**！立刻输出 `1`（紧跟着补吐 `pending` 个 `0` 并清零），把 $[0.5, 1)$ 平移并拉伸回 $[0, 1)$：
   $$
   \texttt{low} \leftarrow 2(\texttt{low} - \texttt{HALF}), \qquad \texttt{high} \leftarrow 2(\texttt{high} - \texttt{HALF}) + 1.
   $$
3. **E3 规则（跨中点下溢防锁死：`low >= QUARTER and high < THREE_QUARTERS`）**：就像刚才 `A B A` 的 $[0.490, 0.588)$ 一样，区间死死骑在 $0.5$ 上！虽然还不知道将来会偏向 `0.0111...`（略小于 $0.5$）还是 `0.1000...`（略大于 $0.5$），但你已经百分之百确定：**不管将来最高位是 `0` 还是 `1`，紧随其后的下一位一定跟最高位相反**（`0` 后面跟 `1`，`1` 后面跟 `0`）！于是记一笔账 `pending += 1`，把中间半区 $[0.25, 0.75)$ 放大两倍撑开回 $[0, 1)$：
   $$
   \texttt{low} \leftarrow 2(\texttt{low} - \texttt{QUARTER}), \qquad \texttt{high} \leftarrow 2(\texttt{high} - \texttt{QUARTER}) + 1.
   $$
   一旦退出循环，区间宽度必然满足 $\texttt{high} - \texttt{low} + 1 > \texttt{QUARTER} = 2^{P-2}$！只要频率表总刻度 $\texttt{TOTAL} \le 2^{P-2}$，下一步切给任何一个频数 $\ge 1$ 的符号，整数除法都不会把子区间压扁成空集——彻底消灭下溢！

> **顺便提一句工业界新贵 rANS（Range Asymmetric Numeral Systems, Duda 2009）**：
> 算术编码维护**两个**区间端点整数 `(low, high)`，而且编解码是**先进先出（FIFO）**的——编码器从 $x_1$ 编到 $x_N$，解码器也从 $x_1$ 解到 $x_N$。现代通用压缩软件（Zstd、LZFSE、JPEG XL）与神经图像压缩则大规模改用了 **rANS**：它用**单个**无符号整数状态 $x$ 编码整段历史，每编进一个频数为 $f_s$、累计起点为 $c_s$（总频数 $M = 2^r$）的符号，只需一行无分支算术：
> $$
> x' = \left\lfloor \frac{x}{f_s} \right\rfloor \cdot M + c_s + (x \bmod f_s).
> $$
> 因为只需维护单状态、易于多路交错 SIMD 并行，rANS 吞吐比传统算术编码快数倍，还能达到完全相同的香农熵压缩率。不过 rANS 天然是**后进先出（LIFO 栈）**——最后编进去的符号最先解出来。对于自回归大语言模型（例如 DeepMind 的 *Language Modeling Is Compression*, Delétang et al., 2024），推理阶段必须从左到右维护因果 KV Cache，因此**算术编码的 FIFO 顺序反而跟自回归 LLM 是天生绝配**（若用 rANS，则需先把所有 token 的预测分布前向算完存下来，再从右往左倒着编码）。

### 完整可运行 Python 实现：32-bit 整数自回归算术编解码器

下面这份 100 行纯标准库 Python 代码实现了完整的 32-bit E1/E2/E3 整数算术编解码器，不依赖任何第三方库，复制下来即可运行，验证**无损往返**以及**实测比特数与理论信息量 $-\log_2 Q(x_{1:N})$ 的精确对齐**：

```python
import math
import random

# 32-bit 有限精度整数算术编码器（Witten-Neal-Cleary E1/E2/E3 重归一化）
PRECISION = 32
FULL = 1 << PRECISION            # 2^32
HALF = 1 << (PRECISION - 1)      # 2^31  -> 0.50
QUARTER = 1 << (PRECISION - 2)   # 2^30  -> 0.25
THREE_QUARTERS = 3 * QUARTER     # 3*2^30 -> 0.75
MASK = FULL - 1                  # 2^32 - 1


def probs_to_cdf(probs: list[float], total: int = 1 << 16) -> list[int]:
    """将浮点概率分布量化为整数 CDF [0, ..., total]，保证每个符号频数 >= 1。"""
    k = len(probs)
    assert k <= total <= QUARTER, "必须满足词表大小 <= total <= 2^(P-2)"
    rem = total - k  # 先给每个符号预留 1 个保底刻度，防止 p=0 坍缩
    raw = [p * rem for p in probs]
    freqs = [1 + int(math.floor(x)) for x in raw]
    leftover = total - sum(freqs)
    # 按小数余数从大到小分配剩余刻度（最大余数法）
    order = sorted(range(k), key=lambda i: raw[i] - math.floor(raw[i]), reverse=True)
    for i in order[:leftover]:
        freqs[i] += 1
    cdf = [0]
    for f in freqs:
        cdf.append(cdf[-1] + f)
    return cdf


def encode_seq(seq: list[int], get_probs, total: int = 1 << 16) -> list[int]:
    """自回归 32-bit 整数算术编码器：输入符号序列与条件概率模型，输出比特列表。"""
    low, high = 0, MASK
    pending = 0
    bits: list[int] = []

    def emit(bit: int) -> None:
        nonlocal pending
        bits.append(bit)
        if pending:
            bits.extend([1 - bit] * pending)
            pending = 0

    history: list[int] = []
    for sym in seq:
        cdf = probs_to_cdf(get_probs(history), total=total)
        span = high - low + 1
        high = low + (span * cdf[sym + 1]) // total - 1
        low = low + (span * cdf[sym]) // total

        while True:
            if high < HALF:                               # E1: [low, high] ⊂ [0, 0.5)
                emit(0)
                low = low << 1
                high = (high << 1) | 1
            elif low >= HALF:                             # E2: [low, high] ⊂ [0.5, 1)
                emit(1)
                low = (low - HALF) << 1
                high = ((high - HALF) << 1) | 1
            elif low >= QUARTER and high < THREE_QUARTERS:  # E3: 跨 0.5 中点，防下溢
                pending += 1
                low = (low - QUARTER) << 1
                high = ((high - QUARTER) << 1) | 1
            else:
                break
        history.append(sym)

    # 流尾冲刷：退出循环时必有 [QUARTER, HALF) ⊂ [low, high] 或 [HALF, THREE_QUARTERS) ⊂ [low, high]
    pending += 1
    emit(0 if low < QUARTER else 1)
    return bits


def decode_seq(bits: list[int], length: int, get_probs, total: int = 1 << 16) -> list[int]:
    """与 encode_seq 严格配对的自回归 32-bit 整数算术解码器。"""
    low, high = 0, MASK
    code = 0
    bit_idx = 0

    def read_bit() -> int:
        nonlocal bit_idx
        if bit_idx < len(bits):
            b = bits[bit_idx]
            bit_idx += 1
            return b
        return 0  # 流尾隐含补零

    for _ in range(PRECISION):
        code = (code << 1) | read_bit()

    history: list[int] = []
    for _ in range(length):
        cdf = probs_to_cdf(get_probs(history), total=total)
        span = high - low + 1
        # 精确反演编码器的整数下取整切分：找满足 cdf[sym] <= scaled 的最大索引
        scaled = ((code - low + 1) * total - 1) // span
        lo_i, hi_i = 0, len(cdf) - 2
        while lo_i < hi_i:
            mid = (lo_i + hi_i + 1) // 2
            if cdf[mid] <= scaled:
                lo_i = mid
            else:
                hi_i = mid - 1
        sym = lo_i

        high = low + (span * cdf[sym + 1]) // total - 1
        low = low + (span * cdf[sym]) // total

        while True:
            if high < HALF:
                low = low << 1
                high = (high << 1) | 1
                code = (code << 1) | read_bit()
            elif low >= HALF:
                low = (low - HALF) << 1
                high = ((high - HALF) << 1) | 1
                code = ((code - HALF) << 1) | read_bit()
            elif low >= QUARTER and high < THREE_QUARTERS:
                low = (low - QUARTER) << 1
                high = ((high - QUARTER) << 1) | 1
                code = ((code - QUARTER) << 1) | read_bit()
            else:
                break
        history.append(sym)
    return history


if __name__ == "__main__":
    # 实验 1：4 词元自回归上下文模型（模拟小型神经语言模型 Q(x_t | x_<t)）
    INIT_P = [0.70, 0.20, 0.08, 0.02]
    TRANS = [
        [0.75, 0.18, 0.05, 0.02],  # 上一步是 A 后的条件分布
        [0.45, 0.35, 0.15, 0.05],  # 上一步是 B 后的条件分布
        [0.60, 0.10, 0.25, 0.05],  # 上一步是 C 后的条件分布
        [0.80, 0.10, 0.05, 0.05],  # 上一步是 D 后的条件分布
    ]
    ar_model = lambda hist: INIT_P if not hist else TRANS[hist[-1]]

    rng = random.Random(42)
    N = 2000
    seq: list[int] = []
    for _ in range(N):
        seq.append(rng.choices(range(4), weights=ar_model(seq), k=1)[0])

    bitstream = encode_seq(seq, ar_model)
    recovered = decode_seq(bitstream, len(seq), ar_model)
    assert recovered == seq, "无损往返校验失败！"

    ideal_bits = 0.0
    hist: list[int] = []
    for s in seq:
        ideal_bits += -math.log2(ar_model(hist)[s])
        hist.append(s)

    print(f"[自回归 4 词元, N={N}] 无损往返通过！")
    print(f"  理论信息量 -log2 Q(x_1:N) = {ideal_bits:.3f} bits ({ideal_bits/N:.5f} bits/sym)")
    print(f"  算术编码实测总比特        = {len(bitstream)} bits ({len(bitstream)/N:.5f} bits/sym)")
    print(f"  整串总开销               = {len(bitstream) - ideal_bits:+.3f} bits")

    # 实验 2：极端偏斜 Bernoulli(0.99) 实测对比单符号 Huffman
    rng2 = random.Random(7)
    N2 = 5000
    bern_seq = [0 if rng2.random() < 0.99 else 1 for _ in range(N2)]
    bern_model = lambda _: [0.99, 0.01]
    b_bits = encode_seq(bern_seq, bern_model)
    assert decode_seq(b_bits, N2, bern_model) == bern_seq
    b_ideal = sum(-math.log2(0.99 if s == 0 else 0.01) for s in bern_seq)
    print(f"\n[Bernoulli(0.99), N={N2}] 无损往返通过！")
    print(f"  理论信息量 = {b_ideal:.3f} bits | 算术编码 = {len(b_bits)} bits | 单符号 Huffman = {N2} bits")
```

实测输出让人拍案叫绝：
- **2,000 个自回归词元**：理论信息量 $-\log_2 Q(x_{1:2000}) = \mathbf{2518.090\text{ bits}}$，我们的 32-bit 整数算术编码器吐出 **`2519` bits**——整整两千个符号加起来，实际开销比香农理论下界只多出 **$+0.910\text{ bits}$**（均摊每符号 **$+0.000455\text{ bits}$**）！
- **5,000 个 $\mathrm{Bernoulli}(0.99)$ 符号**：理论信息量 `384.078` bits，算术编码器压到 **`386` bits**（`0.07720 bits/sym`），而单符号 Huffman 死卡在 `5000` bits——直接砍掉 **$92.28\%$** 的存储体积！

---

## 5．PPL、BPC、BPB 与跨词表对比的 BPE 陷阱

既然语言模型的本质就是接上算术编码器的无损压缩器，那你马上就会看穿 LLM 圈子里流传最广、也最容易让人上当的一个评测幻觉：**直接拿两个不同分词器（Tokenizer）模型的困惑度（Perplexity, PPL）拉表比大小。**

### 四个指标的精确单位换算（零跳步推导）

设一段待评测的原始 UTF-8 文本在硬盘上占 $N_{\text{bytes}}$ 个字节、包含 $N_{\text{chars}}$ 个 Unicode 字符；经过某无损分词器切分后变成长度为 $N_{\text{tok}}$ 的 token 序列 $x_{1:N_{\text{tok}}}$。语言模型 $Q$ 跑完前向传播后，PyTorch 的 `F.cross_entropy` 返回每个 token 的平均负对数似然（单位 **nat**）：

$$
\mathcal{L}_{\text{nat}}
= -\frac{1}{N_{\text{tok}}} \sum_{t=1}^{N_{\text{tok}}} \ln Q(x_t \mid x_{<t}).
$$

从这一个数字出发，四个常见指标严格串联如下：

1. **每 Token 比特数（Bits Per Token）**：除以 $\ln 2$ 换底成比特：
   $$
   \mathcal{L}_{\text{bit}} = \frac{\mathcal{L}_{\text{nat}}}{\ln 2} = -\frac{1}{N_{\text{tok}}} \sum_{t=1}^{N_{\text{tok}}} \log_2 Q(x_t \mid x_{<t}).
   $$
2. **困惑度（Perplexity, PPL）**：把每步平均信息量放回指数上，表示“模型在每一步预测下一个 token 时，等效于在多少个等概率选项里盲猜”：
   $$
   \mathrm{PPL} = e^{\mathcal{L}_{\text{nat}}} = 2^{\mathcal{L}_{\text{bit}}} = \left(\prod_{t=1}^{N_{\text{tok}}} Q(x_t \mid x_{<t})\right)^{-1/N_{\text{tok}}}.
   $$
3. **每字符比特数（Bits Per Character, BPC）**：先把整篇文档的总压缩比特数乘回来（$N_{\text{tok}} \cdot \mathcal{L}_{\text{bit}}$），再摊到每个字符上：
   $$
   \mathrm{BPC} = \frac{1}{\ln 2} \cdot \frac{N_{\text{tok}}}{N_{\text{chars}}} \cdot \mathcal{L}_{\text{nat}} = \frac{N_{\text{tok}} \cdot \log_2(\mathrm{PPL})}{N_{\text{chars}}}.
   $$
4. **每字节比特数（Bits Per Byte, BPB）**：同样算出整篇文档的总压缩比特数 $-\log_2 Q(\text{file}) = N_{\text{tok}} \cdot \mathcal{L}_{\text{bit}}$，但分母改用**物理硬盘上的原始 UTF-8 字节数 $N_{\text{bytes}}$**：
   $$
   \boxed{
   \mathrm{BPB}
   = \frac{1}{\ln 2} \cdot \frac{N_{\text{tok}}}{N_{\text{bytes}}} \cdot \mathcal{L}_{\text{nat}}
   = \frac{N_{\text{tok}} \cdot \log_2(\mathrm{PPL})}{N_{\text{bytes}}}
   = \frac{-\log_2 Q(x_{1:N_{\text{tok}}})}{N_{\text{bytes}}}.
   }
   $$

### 为什么只有字节级 BPB 是词表无关的公平尺子？

先看 **PPL 为什么会疯狂撒谎**：
假设两个模型对同一篇文档的**真实压缩能力一模一样**（总比特数 $B_{\text{total}} = -\log_2 Q(\text{file})$ 丝毫不差）。现在你把模型 B 的 BPE 词表扩充，让每个 token 平均吞下的字节数翻了一倍——这意味着整篇文档切出来的 $N_{\text{tok}}$ 直接腰斩（减半）。

因为总比特数不变，模型 B 平均到每个 token 上的比特数 $\mathcal{L}_{\text{bit}} = B_{\text{total}} / N_{\text{tok}}$ 就被迫**翻倍**，于是它的困惑度

$$
\mathrm{PPL}_B = 2^{\mathcal{L}_{\text{bit}, B}} = 2^{2\,\mathcal{L}_{\text{bit}, A}} = \big(\mathrm{PPL}_A\big)^2!
$$

**同样的真实建模水平，仅仅因为 BPE 切词粗了一倍，PPL 竟然直接平方爆炸**（从 `8` 暴涨到 `64`）！反过来，只要你把分词器拆碎成单字节（Vocab = 256），每次只需要猜 1 个字节而不是一整个英文单词，单步 $\mathcal{L}_{\text{bit}}$ 轻松跌到 `1.3`，PPL 就能刷出极其好看的 `2.46`——哪怕它实际压出来的压缩包比别人胖了一大圈！

再看 **BPC 为什么也不够彻底**：同样是“1 个字符”，英文 ASCII 只占 1 字节，常见汉字在 UTF-8 里占 3 字节，Emoji 占 4 字节，而且 Unicode 还有 NFC / NFD 等不同规范化拆法（`é` 可以算 1 个字符也可以算 `e + 组合重音` 2 个字符）。唯有 **原始 UTF-8 字节数 $N_{\text{bytes}}$** 是操作系统文件系统里铁板钉钉的物理量；同时 $\mathrm{BPB} / 8$ 直接给出接上算术编码后的**无损压缩后体积占比**（因为 1 字节 = 8 比特）。

> **一个细微但严谨的数学补充（多切分边界上界）**：同一段字节流在 BPE 词表下往往有多种合法切分（比如 `"playing"` 可以切成 `["play", "ing"]` 或 `["p", "l", "a", ...]`），语言模型对原始字节流的真正边际概率是 $Q_{\text{byte}}(s) = \sum_{\text{所有还原为 } s \text{ 的 } x} Q(x) \ge Q(x_{\text{canonical}})$。因为规范分词（canonical tokenization）只取了其中一条路径，我们算出的 $-\log_2 Q(x_{\text{canonical}})$ 实际上是真实自信息 $-\log_2 Q_{\text{byte}}(s)$ 的一个**可实现无损压缩上界**——只要分词器严格满足无损往返 `decode(encode(s)) == s`（现代 byte-level BPE 均满足），用算术编码配合规范分词确实能把文档无损压成这个比特数，拿 BPB 做横向对比完全站得住脚！

### 数值反例：Model B 的 PPL 惨败 $2\times$，却是全场最佳无损压缩器！

把三个使用不同分词器的模型放到**同一份 $N_{\text{bytes}} = 10{,}000$ 字节的 UTF-8 测试文档**上同场竞技：

| 模型与分词器 | 压缩粒度（Bytes/tok） | 切分长度 $N_{\text{tok}}$ | 每 Token 损失 $\mathcal{L}_{\text{nat}}$ / $\mathcal{L}_{\text{bit}}$ | **单 Token PPL（误导！）** | 文档总压缩比特数 | **字节级 BPB（真相！）** | 算术编码后文件体积 |
|---|---|---|---|---|---|---|---|
| **Byte-level**（$V=256$） | $1.00$ B/tok | $10{,}000$ | $0.9011\text{ nat}$ / $1.30\text{ bit}$ | **$\mathbf{2.46}$**（看似第一！） | $13{,}000\text{ bits}$ | **$1.300$**（实际最差！） | $1{,}625\text{ Bytes}$（缩至 $16.3\%$） |
| **Model A**（32k BPE） | $2.50$ B/tok | $4{,}000$ | $2.0794\text{ nat}$ / $3.00\text{ bit}$ | **$8.00$**（看似居中） | $12{,}000\text{ bits}$ | **$1.200$**（居中） | $1{,}500\text{ Bytes}$（缩至 $15.0\%$） |
| **Model B**（128k BPE） | $4.00$ B/tok | $2{,}500$ | $2.7726\text{ nat}$ / $4.00\text{ bit}$ | **$\mathbf{16.00}$**（看似惨败 $2\times$ / $6.5\times$！） | **$10{,}000\text{ bits}$** | **$\mathbf{1.000}$**（**真正冠军！**） | **$1{,}250\text{ Bytes}$**（缩至 $12.5\%$） |

逐行核验：
- 如果只看 PPL 榜单，你会以为 Byte-level（`2.46`）吊打 Model A（`8.00`），而 Model B（`16.00`）烂到没眼看；
- 翻开真实压缩账本，结果**三名选手的排名彻底倒转**：Model B 用 $2{,}500 \times 4.00 = \mathbf{10{,}000\text{ bits}}$ 就把整份一万字节的文档无损打包完毕，比 Model A 整整省下 $2{,}000\text{ bits}$（体积直降 **$16.7\%$**），比 Byte-level 省下 $3{,}000\text{ bits}$（体积直降 **$23.1\%$**）！

把左边的“误导 PPL 榜单”和右边的“真实 BPB 压缩体积”并排画出来，反差触目惊心：

![跨词表评测陷阱：单 Token PPL 幻觉 vs 字节级 BPB 真实压缩率](/notes-assets/9133fc6e30d5ef8f5827386d.svg)

---

## 6．生产故障排查清单：3 个最隐蔽的静默坑

信息论的公式看着只有几行，但在大模型评测与神经无损压缩落地时，下面这 **3 类静默 Bug** 既不报错也不抛异常，却能让你把实验结论全盘看反，或者把线上压缩包解成乱码：

| 序号 | 静默故障现象 | 数学 / 工程根因 | 排查与根治手段 |
|---|---|---|---|
| **1** | **跨词表 PPL 榜单误导，或 `<unk>` 导致虚假极低 BPB** | 不同 BPE 词表切出的 $N_{\text{tok}}$ 差距可达 $1.5\times\text{–}3\times$，直接比 PPL 是拿不同长度的尺子比刻度；更隐蔽的是，如果旧词表未开 **byte-fallback**，把罕见中文/Emoji 统统映射成单个 `<unk>`，虽然 BPB 看着极低，其实已经变成了**有损压缩**（原文本再也还原不回来了）。 | ① 跨词表对比一律换算成原始 UTF-8 **BPB**；<br>② 评测脚本启动前强制跑断言 `assert tokenizer.decode(tokenizer.encode(raw)) == raw`，一票否决任何有损分词器。 |
| **2** | **算术编码器偶发死循环、崩溃，或跨卡解码后半段雪崩乱码** | ① 长尾 token 概率 $q_i < 2^{-24}$ 在 float32 下直接量化为整数频数 `freq = 0`，一旦真数据命中该 token，编码区间瞬间归零（`low > high`）；<br>② 编码端（如 H100 BF16 + batch=8）与解码端（如 A100 FP32 + batch=1）存在 $10^{-5}$ 级浮点非确定性漂移，哪怕某一步 `cdf` 偏了 $1$ 个整数刻度，后续全部字节像多米诺骨牌一样雪崩成乱码。 | ① 量化 CDF 时强制每个词表项保底 `freq >= 1`（见第 4 节 `probs_to_cdf`）；<br>② 编解码两侧锁定同一确定性内核（`torch.use_deterministic_algorithms(True)` + 固定 FP32/固定量化定点表）并在长流里每 $K$ 个 token 插入独立同步帧头。 |
| **3** | **BPB 凭空缩水 $30.7\%$，或 Padding / BOS 污染分母** | ① PyTorch `CrossEntropyLoss` 默认返回 **nat/token**，直接拿它乘 `N_tok / N_bytes` 却忘了除以 $\ln 2 \approx 0.6931$，账面 BPB 立刻虚低 $1 - \ln 2 \approx 30.7\%$；<br>② 算总 NLL 时没屏蔽 `ignore_index` padding，或把不参与 next-token 预测的 `<BOS>` 错算进 $N_{\text{tok}}$，悄悄拉偏 PPL 与 BPB。 | ① 代码变量命名强制带单位后缀（`loss_nats`、`loss_bits`、`bpb`）；<br>② 写一条硬单测：对 $V=256$ 字节级均匀模型（每字节概率 $1/256$），断言算出来的 `bpb == 8.0000`（误差 $< 10^{-6}$），一秒揪出漏除 $\ln 2$ 或错算分母的 Bug。 |

---

## 7．概念自测题

下面 5 道题覆盖本章全部核心推导与工程陷阱，建议先遮住答案拿纸笔手算一遍，再对照解析逐行核对。

**题一（熵、自信息与 Kraft–McMillan 判定）：**
1. 对二进分布 $P = (0.5,\; 0.25,\; 0.125,\; 0.125)$，手算每个符号的自信息 $I(x_i)$、香农熵 $H(P)$，并给出一组精确达到 $\mathbb{E}[\ell] = H(P)$ 的前缀码。
2. 检查以下三组码长或码本，哪些满足 Kraft 不等式？哪些可以构造前缀码？哪些是唯一可译码？
   - (a) 码长组合 $\{1, 2, 2, 3\}$；
   - (b) 码长组合 $\{1, 3, 3, 3, 3\}$；
   - (c) 具体码本 $C = \{\texttt{0},\; \texttt{10},\; \texttt{100}\}$。

**题二（交叉熵比特税与“过度自信归零”惩罚）：**
真实三分类信源分布为 $P = (0.80,\; 0.10,\; 0.10)$。现有两个近似模型：
- 保守模型 $Q_1 = (0.50,\; 0.25,\; 0.25)$；
- 过度自信模型 $Q_2 = (0.98,\; 0.01,\; 0.01)$。

请手算真熵 $H(P)$、交叉熵 $H(P, Q_1)$ 与 $H(P, Q_2)$，以及两个模型各自缴纳的 KL 比特税 $D_{\mathrm{KL}}(P\|Q_1)$、$D_{\mathrm{KL}}(P\|Q_2)$（可用 $\log_2 0.8 \approx -0.3219$，$\log_2 0.1 \approx -3.3219$，$\log_2 0.98 \approx -0.0291$，$\log_2 0.01 \approx -6.6439$）。结合数字说明为什么语言模型训练中“把小概率真样本压到近乎 $0$”代价极度惨重。

**题三（$\mathrm{Bernoulli}(0.9)$ 单符号 Huffman 瓶颈 vs 2-符号分块改善）：**
考虑偏斜二元信源 $X \sim \mathrm{Bernoulli}(0.9)$，即 $P(0) = 0.9,\; P(1) = 0.1$（可用 $\log_2 0.9 \approx -0.1520$，$\log_2 0.1 \approx -3.3219$）。
1. 计算单符号熵 $H(X)$、单符号最优 Huffman 码期望长度及冗余倍数；
2. 将相邻两个独立符号打包成 4 个超级符号 $(00, 01, 10, 11)$，写出联合分布 $P^2$，构造最优 Huffman 树，计算**平均每个原始符号**消耗的比特数，看看分块把冗余砍掉了多少。

**题四（算术编码三步手算与解码还原）：**
字母表 $\{A, B, C\}$ 的固定概率为 $Q(A) = 0.5,\; Q(B) = 0.3,\; Q(C) = 0.2$（CDF 切片依次为 $[0, 0.5)$、$[0.5, 0.8)$、$[0.8, 1.0)$）。
1. 对 3 符号序列 `B C A`，一步步手算每步区间 $[L_t, H_t)$、最终宽度 $W_3$ 与理论自信息 $-\log_2 W_3$（可用 $\log_2 0.03 \approx -5.0589$）；
2. 用第 4 节的保底公式 $k = \lceil -\log_2 W_3 \rceil + 1$ 与 $m = \lceil 2^k L_3 \rceil$ 算出保底二进制码字，并检验更短的实数码点 $v = (0.110000)_2 = 0.75$ 是否也严格落在 $[L_3, H_3)$ 内——如果是，站在解码器视角演示如何只凭 $v = 0.75$ 逐位反推出 `B C A`。

**题五（跨词表 PPL vs BPB 陷阱与漏除 $\ln 2$ 排错）：**
同一份 $N_{\text{bytes}} = 20{,}000$ 字节的 UTF-8 技术文档，两个采用无损 byte-level BPE 的语言模型跑出的评测日志如下：
- **Model X**：切分出 $N_{\text{tok}} = 6{,}400$ 个 token，PyTorch `CrossEntropyLoss` 均值 $\mathcal{L}_{\text{nat}} = 1.9408\text{ nats/tok}$；
- **Model Y**：切分出 $N_{\text{tok}} = 4{,}800$ 个 token，PyTorch `CrossEntropyLoss` 均值 $\mathcal{L}_{\text{nat}} = 2.4260\text{ nats/tok}$。

（取 $\ln 2 \approx 0.69315$。）
1. 分别计算 Model X 和 Model Y 的每 token 比特数 $\mathcal{L}_{\text{bit}}$、单 token 困惑度 $\mathrm{PPL}$ 以及字节级 $\mathrm{BPB}$；哪一个才是更优秀的无损压缩器？
2. 如果一位粗心的工程师忘了把 `loss_nats` 除以 $\ln 2$，直接算 `N_tok * loss_nats / N_bytes`，他会把 Model Y 的 BPB 算错成多少？

---

### 参考答案与解题过程

#### 题一解答

1. 对 $P = (0.5, 0.25, 0.125, 0.125) = (2^{-1}, 2^{-2}, 2^{-3}, 2^{-3})$：
   - 四个符号的自信息恰好全是整数：$I = (1,\; 2,\; 3,\; 3)\text{ bits}$；
   - 香农熵：
     $$
     H(P) = 0.5(1) + 0.25(2) + 0.125(3) + 0.125(3) = 0.5 + 0.5 + 0.375 + 0.375 = \mathbf{1.7500\text{ bits/sym}}.
     $$
   - 直接取前缀码 $\{\texttt{0},\; \texttt{10},\; \texttt{110},\; \texttt{111}\}$：码长 $(1, 2, 3, 3)$，Kraft 和 $= 1$，期望码长精确等于 $\mathbf{1.7500\text{ bits/sym}} = H(P)$，零冗余！

2. 逐项用 Kraft–McMillan 不等式核查：
   - **(a) $\{1, 2, 2, 3\}$**：Kraft 和 $= 2^{-1} + 2^{-2} + 2^{-2} + 2^{-3} = 0.5 + 0.25 + 0.25 + 0.125 = \mathbf{1.125 > 1}$。由 McMillan 定理，既**不可能构造前缀码，也不可能存在任何唯一可译码**！
   - **(b) $\{1, 3, 3, 3, 3\}$**：Kraft 和 $= 2^{-1} + 4 \times 2^{-3} = 0.5 + 0.5 = \mathbf{1.000 \le 1}$。由 Kraft 充分性，必然存在前缀码，例如 $\{\texttt{0},\; \texttt{100},\; \texttt{101},\; \texttt{110},\; \texttt{111}\}$。
   - **(c) $C = \{\texttt{0}, \texttt{10}, \texttt{100}\}$**：虽然码长 $(1, 2, 3)$ 的 Kraft 和 $= 0.875 \le 1$，但 **Kraft 不等式只是唯一可译的必要条件，不是对具体码字集合的充分条件**！检查这个具体码本：收到 `100` 时，既可以拆成 `10 + 0`（第二个符号 + 第一个符号），也可以拆成 `100`（第三个符号）——**它连唯一可译码都不是**！

#### 题二解答

1. **真实香农熵 $H(P)$**：
   $$
   H(P) = -\big(0.80\log_2 0.80 + 0.20\log_2 0.10\big)
   \approx -\big(0.80(-0.3219) + 0.20(-3.3219)\big)
   = 0.2575 + 0.6644 = \mathbf{0.9219\text{ bits}}.
   $$
2. **保守模型 $Q_1 = (0.50, 0.25, 0.25)$**（精确对数 $\log_2 0.5 = -1, \log_2 0.25 = -2$）：
   $$
   H(P, Q_1) = -\big(0.80(-1) + 0.10(-2) + 0.10(-2)\big) = 0.80 + 0.20 + 0.20 = \mathbf{1.2000\text{ bits}}.
   $$
   KL 比特税：$D_{\mathrm{KL}}(P \| Q_1) = 1.2000 - 0.9219 = \mathbf{+0.2781\text{ bits/sym}}$。
3. **过度自信模型 $Q_2 = (0.98, 0.01, 0.01)$**：
   $$
   H(P, Q_2) = -\big(0.80(-0.0291) + 0.20(-6.6439)\big)
   \approx 0.0233 + 1.3288 = \mathbf{1.3521\text{ bits}}.
   $$
   KL 比特税：$D_{\mathrm{KL}}(P \| Q_2) = 1.3521 - 0.9219 = \mathbf{+0.4302\text{ bits/sym}}$。

**洞察**：虽然 $Q_2$ 在主类上更接近真值（$|0.98 - 0.80| = 0.18 < |0.50 - 0.80| = 0.30$），但它在两个 $10\%$ 的小类上过度自信地把概率压到了 $0.01$，导致一撞上小类就吃下 $-\log_2 0.01 \approx 6.64\text{ bits}$ 的天价罚单，总比特税反而比“看起来更平庸”的 $Q_1$ 贵了 $55\%$！这正是交叉熵（前向 KL）强烈惩罚过度自信、鼓励概率校准的原因。

#### 题三解答

1. **单符号情况**：
   - 真熵：$H(0.9) = -\big(0.9(-0.1520) + 0.1(-3.3219)\big) = 0.1368 + 0.3322 = \mathbf{0.4690\text{ bits/sym}}$。
   - 单符号 Huffman 码只能分配 `0 -> 0`、`1 -> 1`，平均码长 $\mathbf{1.0000\text{ bit/sym}}$，冗余 $+0.5310\text{ bit}$，是理论下界的 **$2.13\times$**。
2. **2-符号分块**：
   - 四个超级符号的联合概率：$P(00) = 0.81$、$P(01) = 0.09$、$P(10) = 0.09$、$P(11) = 0.01$。
   - 贪心合并最小两项建 Huffman 树：先合并 $0.01 + 0.09 = 0.10$，再合并 $0.10 + 0.09 = 0.19$，最后合并 $0.19 + 0.81 = 1.00$。得到最优前缀码：
     `00 -> 0`（1 bit）、`01 -> 10`（2 bit）、`10 -> 110`（3 bit）、`11 -> 111`（3 bit）。
   - 每 2 个符号的期望码长：$0.81(1) + 0.09(2) + 0.09(3) + 0.01(3) = 0.81 + 0.18 + 0.27 + 0.03 = 1.2900\text{ bits / 2 symbols}$。
   - 折合**每个原始符号**：$1.2900 / 2 = \mathbf{0.6450\text{ bits/sym}}$！冗余从 $+0.5310$ 骤降到 $+0.1760\text{ bits/sym}$（砍掉了三分之二的整数浪费），代价是码表大小从 $2$ 涨成了 $2^2 = 4$。

#### 题四解答

1. **三步区间细分**：
   - 初始：$[L_0, H_0) = [0.00, 1.00)$，$W_0 = 1.00$；
   - 步 1（`B` 占 $[0.5, 0.8)$）：$[L_1, H_1) = [0.50,\; 0.80)$，$W_1 = 0.30$；
   - 步 2（`C` 占 $[0.8, 1.0)$）：$L_2 = 0.50 + 0.30 \times 0.8 = 0.74$，$H_2 = 0.50 + 0.30 \times 1.0 = 0.80$，即 $[0.74,\; 0.80)$，$W_2 = 0.06$；
   - 步 3（`A` 占 $[0.0, 0.5)$）：$L_3 = 0.74 + 0.06 \times 0 = 0.74$，$H_3 = 0.74 + 0.06 \times 0.5 = 0.77$，最终区间 **$[0.74,\; 0.77)$**，宽度 **$W_3 = 0.03 = 0.3 \times 0.2 \times 0.5$**；
   - 理论自信息：$-\log_2 0.03 \approx \mathbf{5.0589\text{ bits}}$。

2. **保底码字与解码演示**：
   - 保底公式：$k = \lceil 5.0589 \rceil + 1 = \mathbf{7\text{ bits}}$，$m = \lceil 2^7 \times 0.74 \rceil = \lceil 94.72 \rceil = \mathbf{95}$，7 位二进制为 **`1011111`**，对应二进区间 $[95/128,\, 96/128) = [0.7421875,\, 0.750000) \subset [0.74, 0.77)$。
   - 检验 $v = (0.110000)_2 = \frac{1}{2} + \frac{1}{4} = 0.75$：显然 $0.74 \le 0.75 < 0.77$（6 位二进区间 $[48/64, 49/64) = [0.75, 0.765625)$ 也完整落入 $[0.74, 0.77)$）。
   - **解码器反推**：
     - 步 1：在 $[0, 1)$ 里，$0.75 \in [0.5, 0.8) \implies$ 吐出 **`B`**，缩放至 $[0.50, 0.80)$；
     - 步 2：在 $[0.50, 0.80)$ 内算出三段切点为 $A:[0.50, 0.65)$、$B:[0.65, 0.74)$、$C:[0.74, 0.80)$；$0.75 \in [0.74, 0.80) \implies$ 吐出 **`C`**，缩放至 $[0.74, 0.80)$；
     - 步 3：在 $[0.74, 0.80)$ 内三段切点为 $A:[0.74, 0.77)$、$B:[0.77, 0.788)$、$C:[0.788, 0.80)$；$0.75 \in [0.74, 0.77) \implies$ 吐出 **`A`**！序列 `B C A` 完美无损复原。

#### 题五解答

1. 逐项换算：
   - **Model X**：
     - 每 token 比特数：$\mathcal{L}_{\text{bit}, X} = 1.9408 / 0.69315 = \mathbf{2.8000\text{ bits/tok}}$；
     - 单 token 困惑度：$\mathrm{PPL}_X = e^{1.9408} = 2^{2.8000} \approx \mathbf{6.964}$；
     - 字节级 BPB：$\mathrm{BPB}_X = \frac{6{,}400 \times 2.8000}{20{,}000} = \frac{17{,}920}{20{,}000} = \mathbf{0.8960\text{ bits/byte}}$。
   - **Model Y**：
     - 每 token 比特数：$\mathcal{L}_{\text{bit}, Y} = 2.4260 / 0.69315 = \mathbf{3.5000\text{ bits/tok}}$；
     - 单 token 困惑度：$\mathrm{PPL}_Y = e^{2.4260} = 2^{3.5000} \approx \mathbf{11.314}$；
     - 字节级 BPB：$\mathrm{BPB}_Y = \frac{4{,}800 \times 3.5000}{20{,}000} = \frac{16{,}800}{20{,}000} = \mathbf{0.8400\text{ bits/byte}}$。
   - **结论**：虽然 Model Y 的单 token PPL（`11.314`）看起来比 Model X（`6.964`）惨烈了 $62\%$，但把同一份 20,000 字节文档无损存盘时，Model Y 只需要 $16{,}800\text{ bits}$，比 Model X（$17{,}920\text{ bits}$）实打实少花 $1{,}120\text{ bits}$（压缩体积再降 $6.25\%$）。**Model Y 才是更优秀的无损压缩器！**

2. **忘了除以 $\ln 2$ 的错误数值**：
   $$
   \mathrm{BPB}_{\text{wrong}, Y} = \frac{4{,}800 \times 2.4260}{20{,}000} = \mathbf{0.5822\text{ nats/byte}}
   $$
   （把它错当成 bits/byte 写进报告，会凭空把压缩率虚报低 $30.7\%$！）。

---

[数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [本课程目录](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [下一章 →](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/02-%E4%BA%92%E4%BF%A1%E6%81%AF%E3%80%81%E6%95%B0%E6%8D%AE%E5%A4%84%E7%90%86%E4%B8%8D%E7%AD%89%E5%BC%8F%E3%80%81Fano-%E7%95%8C%E4%B8%8E%E4%BF%A1%E6%81%AF%E7%93%B6%E9%A2%88/)
