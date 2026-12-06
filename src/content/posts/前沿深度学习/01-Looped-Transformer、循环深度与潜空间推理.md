---
title: 前沿深度学习 01｜Looped Transformer、循环深度与潜空间推理
published: 2026-12-05
description: 从固定深度 Transformer 的表达力天花板出发，零跳步推导 Looped Transformer 的 Prelude-Core-Coda 循环动力学、压缩映射不动点与非收敛推理循环、截断 BPTT / 随机循环深度 / 隐式微分训练，以及潜空间推理与显式 CoT 的带宽和算力权衡。
image: ""
tags:
  - 深度学习
  - 前沿AI
  - Looped-Transformer
  - 大模型
category: 深度学习
draft: false
slug: 前沿深度学习/01-Looped-Transformer、循环深度与潜空间推理
lang: zh_CN
---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [下一章 →](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/02-Test-Time-Training%E3%80%81%E5%BF%AB%E6%9D%83%E9%87%8D%E4%B8%8E%E5%9C%A8%E7%BA%BF%E8%AE%B0%E5%BF%86%E6%9E%B6%E6%9E%84/)

## 把同一组权重循环跑 32 遍，为什么能打破固定深度大模型的天花板？

假设你手里有一个标准的 32 层稠密 Transformer（$N \approx 7\text{B}$ 参数）。不管你问它“法国的首都是哪里？”，还是甩给它一道“20 个节点的有向图，从节点 1 到节点 20 能不能走通、最短路是多少？”，它对**每一个 token** 干的事情都完全一模一样：老老实实过完 32 层，烧掉几乎完全相同的 $C \approx 2N = 14\text{ GFLOPs}$。

这种“参数量和推理深度焊死在一起”的设计，很快就会撞上两堵硬墙：

1. **想加深就得翻倍买参数**：如果不写显式草稿（CoT），32 层串行网络在物理上就走不完 40 跳图搜索或 40 步线性方程迭代。想把深度拉到 128 层？标准架构逼着你把参数量直接翻 4 倍到 $28\text{B}$，显存和解码时的 HBM 权重搬运量跟着原地涨 4 倍；
2. **简单 token 白烧算力，难题 token 不够用**：生成一个虚词“的”和推导出关键一步转折，花的是完全一样的深度预算。

把那道焊缝切开，只用改一个极简的结构：**让中间几层核心 Transformer 块共享权重、在潜空间里反复循环 $T$ 遍**。这就是从 Universal Transformer（2018）、Looped Transformer（2023）一路演进到 Geiping 等人 **Recurrent Depth / Huginn（2025）** 与 **Coconut 潜空间推理** 的核心脉络。

今天这一章不跳步，从计算复杂性天花板出发，一路把**循环动力学与输入注入**、**省显存训练的三板斧（截断 BPTT、随机循环深度、DEQ 隐式微分）**，以及**潜空间推理与显式 CoT 的通道带宽与显存账**全部推穿。

---

## 1．参数与算力解耦：固定深度 Transformer 的表达力天花板

### 参数–算力耦合：$C \approx 2N$ 的代价

先算一笔最朴素的账。在一个标准 $L$ 层稠密 Transformer 里，记非嵌入总参数量为 $N$，上下文长度为 $S$，隐藏维度为 $d$。单 token 前向推理时，每个参数矩阵参与一次乘加（2 次浮点运算），外加注意力打分与加权求和的 $4 L S d$，因此每生成一个 token 的前向算力是：

$$
C_{\text{std}} \approx 2N + 4 L S d.
$$

在中短上下文下，$2N$ 占绝对大头——**参数量 $N$ 和单步算力 $C$ 被焊成了一条死线 $C \approx 2N$**。只要网络层数 $L$ 固定下来，推理时你既没法给简单 token 省算力，也没法给硬骨头多拨几步串行深度。

现在把网络拆成三段：**前奏层（Prelude）$P$**（$L_P$ 层，参数 $N_P$）、**循环核心（Core）$f_\theta$**（$L_C$ 层，参数 $N_{\text{core}}$）和**尾声层（Coda）$C$**（$L_D$ 层，参数 $N_D$）。前向时让核心块带着同一套权重 $\theta$ 串行循环 $T$ 遍：

$$
\boxed{
N_{\text{loop}} = N_P + N_{\text{core}} + N_D = O(1),
\qquad
D_{\text{eff}}(T) = L_P + T L_C + L_D = O(T),
\qquad
C_{\text{loop}}(T) \approx 2(N_P + N_D) + 2T \cdot N_{\text{core}}.
}
$$

**参数量定死在 $O(1)$，有效串行深度和算力随 $T$ 线性伸缩。** 这就是参数与测试时算力（Test-Time Compute）在**深度维度**上的彻底解耦。

### 固定深度为什么逃不出 $\mathrm{TC}^0$ 牢笼？

光说“更深更好”太虚，电路复杂性理论直接给固定深度 Transformer 画了条红线（Merrill & Sabharwal, 2023）。

考虑一个**层数 $L = O(1)$ 固定、宽度 $d = \mathrm{poly}(n)$、数值精度 $O(\log n)$ bit** 的标准 Transformer（不含自回归 CoT）。每一层里，自注意力做的是对 $n$ 个位置的加权求和与比较（可在常数层阈值门电路中完成），MLP 做的是分段线性变换。把常数 $L$ 层串起来，整张网络能计算的函数全部落在统一电路复杂性类 **$\mathrm{TC}^0$**（常数深度、多项式规模的阈值电路）里面。

在标准复杂性假设（$\mathrm{TC}^0 \subsetneq \mathrm{NC}^1 \subseteq \mathrm{NL}$）下，不管你把隐藏维度 $d$ 扩到多宽、参数堆到几千亿，**只要层数 $L$ 固定且不吐中间 token**，有三类典型推理问题它从根上就解不了任意规模的实例：

1. **任意长度的状态机追踪（State Tracking）**：比如给定一串长度 $n$ 的 $S_5$ 群置换操作（或一段含条件分支的状态转移代码），要求一步直接报出最终状态。群字问题（Word Problem on $S_5$）是 $\mathrm{NC}^1$-完全的，固定深度电路无法追踪任意长度的串行状态演化；
2. **多跳图可达性与最短路（Multi-hop Reachability）**：在 $n$ 个节点的图上查 $u \leadsto v$ 是否连通（$\mathrm{NL}$-完全）。即便每一层用“路径倍增（Pointer Jumping）”把可达跳数翻倍，处理 $k$ 跳路径至少也需要 $\lceil \log_2 k \rceil$ 层；如果是局部消息传递，则需要 $O(k)$ 层——一旦问题跳数超过 $2^L$（或 $L$），固定深度必然失明；
3. **高条件数线性方程与迭代优化**：解对称正定方程 $A s = b$（$A \succ 0$，条件数 $\kappa = \lambda_{\max}/\lambda_{\min}$）时，从 $s_0 = 0$ 出发，每一层线性注意力加残差最多把当前状态左乘一次 $A$ 再与 $b$ 线性组合，因此 $L$ 层固定网络的输出必然落在 $L$ 阶 Krylov 子空间 $\mathcal{K}_L(A, b) = \mathrm{span}\{b, Ab, \dots, A^{L-1}b\}$ 内，即 $s_L = p_{L-1}(A)b$（$\deg p_{L-1} \le L-1$）。代入 $b = A s^*$，残差向量满足：
   $$
   s_L - s^* = \big(p_{L-1}(A)A - I\big) s^* = -q_L(A) s^*,
   \qquad
   q_L(\lambda) := 1 - \lambda p_{L-1}(\lambda),\;\; \deg(q_L) \le L,\;\; q_L(0) = 1.
   $$
   把 $A$ 谱分解到特征值区间 $[\lambda_{\min}, \lambda_{\max}]$ 上，由第一类切比雪夫多项式 $T_L$ 的极小极大定理，任何 $L$ 层线性注意力在最坏初始误差上的相对残差都有硬下界：
   $$
   \min_{\deg(q_L)\le L,\, q_L(0)=1} \max_{\lambda \in [\lambda_{\min},\lambda_{\max}]} |q_L(\lambda)|
   = \frac{1}{T_L\!\left(\frac{\kappa+1}{\kappa-1}\right)}
   = \frac{2}{\left(\frac{\sqrt{\kappa}+1}{\sqrt{\kappa}-1}\right)^L + \left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^L}
   \ge \left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^L.
   $$
   代个具体数感受一下：当 $\kappa = 100$ 时，哪怕 $L = 8$ 层取到理论最优多项式，最坏相对误差依然高达 $0.386$（下界 $0.201$）；只有把有效深度拉到 $L = 32$，才压得下 $0.0033$——只要 $\kappa \gg L^2$，固定 $L$ 层就死死卡在巨大残差上。

### 显式构造：$O(1)$ 参数如何跑出 $T$ 步梯度下降与 Bellman 松弛？

Looped Transformer 凭什么冲破这堵墙？因为它把“写死 $L$ 步的展开图”换回了一台**可按需循环 $T$ 步的通用迭代机器**（Giannou et al., 2023 甚至证明了固定大小的权重共享 Transformer 块可以模拟任意循环程序）。我们直接写两个零跳步的显式迭代机制：

**机制 A：权重共享实现 $T$ 步 Richardson 迭代 / 梯度下降。**
考虑最小化二次目标 $\min_s \frac{1}{2} s^\top A s - b^\top s$（等价于求解对称正定线性方程组 $A s = b$，或上下文线性回归 $\min_w \frac{1}{2}\|Xw - y\|_2^2$）。梯度下降的一步更新是：

$$
s_{t+1} = s_t - \eta (A s_t - b) = (I - \eta A) s_t + \eta b.
$$

仔细看这个式子里的参数：步长 $\eta$、计算 $A s_t$ 的线性注意力投影、以及加上残差项 $\eta b$ 的权重，**在每一步 $t = 0, 1, \dots, T-1$ 里完全一模一样！** 把这同一组 $O(1)$ 参数的残差块循环跑 $T$ 遍，从 $s_0$ 出发逐步展开：

$$
\begin{aligned}
s_1 &= (I - \eta A) s_0 + \eta b, \\
s_2 &= (I - \eta A)^2 s_0 + \eta \big(I + (I - \eta A)\big) b, \\
&\;\;\vdots \\
s_T &= (I - \eta A)^T s_0 + \eta \sum_{k=0}^{T-1} (I - \eta A)^k b.
\end{aligned}
$$

令真解 $s^* = A^{-1} b$（满足 $s^* = (I - \eta A) s^* + \eta b$），把 $s_{t+1}$ 与 $s^*$ 相减，常数项 $\eta b$ 精准抵消：

$$
s_{t+1} - s^* = (I - \eta A)(s_t - s^*)
\implies
\boxed{
\|s_T - s^*\|_2 \le \|I - \eta A\|_2^T \, \|s_0 - s^*\|_2 = \rho(I - \eta A)^T \, \|s_0 - s^*\|_2.
}
$$

只要选步长 $0 < \eta < 2/\lambda_{\max}(A)$ 让谱半径 $\rho(I - \eta A) < 1$（见 [线性代数 08 · 特征值、对角化与谱定理](/posts/%E6%95%B0%E5%AD%A6/%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0%E6%95%99%E7%A8%8B/08-%E7%89%B9%E5%BE%81%E5%80%BC%E3%80%81%E5%AF%B9%E8%A7%92%E5%8C%96%E4%B8%8E%E8%B0%B1%E5%AE%9A%E7%90%86/)），**不加一个新参数**，光靠加大测试时循环步数 $T$，就能把任意病态方程的误差压到任意精度！

**机制 B：权重共享实现 $T$ 跳 Bellman–Ford 最短路松弛（显式 $(Q, K, V)$ 构造）。**
对 $n$ 个节点的有向带权图 $G=(V, E, W)$，补上自环边权 $W_{ii} = 0$，无连边置为极大值 $W_{ij} = M \gg 1$。让第 $i$ 个节点 token 在第 $t$ 步的隐藏状态拼上静态图结构通道（通过每步输入注入保持不变）：

$$
h_i^{(t)} = \begin{bmatrix} d_i^{(t)} \\ 1 \\ e_i \\ W_{i,:}^\top \end{bmatrix} \in \mathbb{R}^{2n + 2},
$$

其中 $d_i^{(t)}$ 是节点 $i$ 当前距离估计，$e_i \in \{0,1\}^n$ 是节点 one-hot 编号，$W_{i,:} = (W_{i1}, \dots, W_{in})$ 是指向节点 $i$ 的入边权行向量。取**完全与具体图无关的固定共享投影矩阵** $W_Q, W_K, W_V \in \mathbb{R}^{(n+1)\times(2n+2)}$，把对应槽位抽出：

$$
q_i = W_Q h_i^{(t)} = -\beta\sqrt{n+1}\begin{bmatrix} 1 \\ W_{i,:}^\top \end{bmatrix},
\qquad
k_j = W_K h_j^{(t)} = \begin{bmatrix} d_j^{(t)} \\ e_j \end{bmatrix},
\qquad
v_j = W_V h_j^{(t)} = \begin{bmatrix} d_j^{(t)} \\ e_j \end{bmatrix}.
$$

算一下缩放点积注意力 logits（$d_k = n + 1$）与注意力输出 $o_i$：

$$
\frac{q_i^\top k_j}{\sqrt{n+1}}
= -\beta\big(1 \cdot d_j^{(t)} + W_{i,:} e_j\big)
= -\beta\big(d_j^{(t)} + W_{ij}\big),
\qquad
o_i = \sum_{j=1}^n \alpha_{ij} v_j
= \begin{bmatrix} o_{i,d} \\ o_{i,e} \end{bmatrix}
= \begin{bmatrix} \sum_{j=1}^n \alpha_{ij} d_j^{(t)} \\ \alpha_{i,:}^\top \end{bmatrix}.
$$

紧接在注意力后的门控 FFN（SwiGLU / 双线性通道）把注意力读出的分布向量 $o_{i,e} = \alpha_{i,:}^\top$ 与节点 $i$ 残差流里自带的 $W_{i,:}$ 做逐元素相乘求和 $\langle W_{i,:}^\top,\, o_{i,e}\rangle = \sum_j \alpha_{ij} W_{ij}$，再叠加上 $o_{i,d}$，得到下一步距离：

$$
d_i^{(t+1)} = o_{i,d} + \langle W_{i,:}^\top,\, o_{i,e}\rangle
= \sum_{j=1}^n \alpha_{ij}\big(d_j^{(t)} + W_{ij}\big)
\xrightarrow{\beta \to \infty}
\min\Big(d_i^{(t)},\; \min_{j \in \mathcal{N}(i)} \big(d_j^{(t)} + W_{ij}\big)\Big).
$$

这个构造甚至对**等距平局（Tie）**免疫：即便两条候选路径恰好同为最短（$d_{j_1}^{(t)}+W_{ij_1} = d_{j_2}^{(t)}+W_{ij_2}$），softmax 平分权重后的线性凸组合依然精确等于同一个最小值！循环 $T$ 遍，就能用一套共享权重算出所有不超过 $T$ 跳的最短路——深度不够时只需在推理期把 $T$ 调大，完全不用重训一张更大的网络。

### 手算数字对比：固定 2 层 vs 循环 20 步

取二维对角系统 $A = \begin{pmatrix} 2 & 0 \\ 0 & 0.5 \end{pmatrix}$，$b = \begin{pmatrix} 2 \\ 1 \end{pmatrix}$（精确解 $s^* = (1, 2)^\top$，条件数 $\kappa = 4$），选步长 $\eta = 0.4$，初值 $s_0 = (0, 0)^\top$。

迭代矩阵为 $I - \eta A = \begin{pmatrix} 1 - 0.8 & 0 \\ 0 & 1 - 0.2 \end{pmatrix} = \begin{pmatrix} 0.2 & 0 \\ 0 & 0.8 \end{pmatrix}$，谱半径 $\rho = 0.8$。第 $T$ 步状态有闭式解 $s_T = \big(1 - 0.2^T,\; 2(1 - 0.8^T)\big)^\top$：

- **固定深度 $L = 2$（停在 $s_2$）**：
  - $s_1 = (0.80,\; 0.40)^\top$，$\ell_2$ 误差 $\|s_1 - s^*\|_2 = \sqrt{0.2^2 + 1.6^2} \approx \mathbf{1.612}$；
  - $s_2 = (0.96,\; 0.72)^\top$，$\ell_2$ 误差 $\|s_2 - s^*\|_2 = \sqrt{0.04^2 + 1.28^2} \approx \mathbf{1.281}$——第二维误差还高达 $64\%$，但层数用光了，只能硬着头皮交卷。
- **同一组权重循环到 $T = 10$**：
  - $s_{10} = (1 - 0.2^{10},\; 2(1 - 0.8^{10}))^\top \approx (1.0000,\; 1.7853)^\top$，误差降到 $\mathbf{0.215}$；
- **继续循环到 $T = 20$**：
  - $s_{20} = (1 - 0.2^{20},\; 2(1 - 0.8^{20}))^\top \approx (1.0000,\; 1.9769)^\top$，误差骤降到 $\mathbf{0.023}$——**零新增参数，精度直接提升 $55$ 倍！**

---

## 2．Prelude–Core–Coda 架构与输入注入动力学

把上面简化的线性迭代放回真实的现代大模型里，怎么搭架构才不会循环 32 遍后跑飞或者“彻底忘掉题目”？以 Geiping 等人（2025）提出的 **Recurrent Depth（Huginn-3.5B）** 为代表，现代循环深度大模型普遍采用 **Prelude–Core–Coda** 三段式结构：

1. **Prelude（前奏层）**：将输入 token 序列 $x$ 编码为静态语义表征 $e_x = P_\phi(x) \in \mathbb{R}^{S \times d}$，并初始化潜状态 $s_0 \in \mathbb{R}^{S \times d}$（例如随机高斯初态 $s_0 \sim \mathcal{N}(0, \sigma^2 I)$，或由 $e_x$ 初始化）；
2. **Recurrent Core（带输入注入的循环核心）**：对 $t = 0, 1, \dots, T-1$，每一步都把**当前潜状态 $s_t$** 和**静态输入表征 $e_x$** 通过适配器（Adapter，常见为拼接投影 $W_{\text{in}}[s_t; e_x]$ 或门控残差相加）重新融合，再送入权重共享的 $L_C$ 层 Transformer 块：
   $$
   \boxed{
   s_{t+1} = f_\theta(s_t, e_x) = \mathrm{Core}_\theta\!\Big(\mathrm{Adapter}_\theta(s_t, e_x)\Big).
   }
   $$
3. **Coda（尾声层）**：将最终潜状态 $s_T$ 经几层专用解码块和 LM Head 映射回词表 logits：$y = C_\psi(s_T)$。

注意这个核心方程里最不起眼、却救命的一项：**每一步都把 $e_x$ 再次喂给 $\mathrm{Core}_\theta$（Input Injection）**。先看清 Huginn-3.5B 级别的完整数据流、张量形状与截断梯度边界，再把背后的动力系统拆透：

![Huginn Prelude–Core–Coda 循环架构、截断梯度边界与 KV-Cache 布局](/notes-assets/e30f10ab22e64bf7de661acd.svg)

### Huginn-3.5B 完整前向与截断反向 PyTorch 伪代码

按 Huginn-3.5B 的真实规模配一组尺寸：隐藏维 $d = 5280$，注意力 $n_h = 55, d_h = 96$，SwiGLU 中间维 $d_{\text{ff}} = 17920$，词表 $V = 65536$（绑定输入/输出嵌入），层数 $L_P = 2, L_C = 4, L_D = 2$（共 8 个独立 Transformer 块 $\approx 3.16\text{B}$ + Adapter $55.8\text{M}$ + 绑定嵌入 $346\text{M} \approx \mathbf{3.56\text{B}}$ 参数）。下面把 Gaussian 初态、`Adapter([s; e_x])`、Sandwich-Norm（Pre + Post RMSNorm）以及 `no_grad` / `.detach()` / $k=8$ 步梯度边界全部写实：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # x: [B, S, d] -> 投影到半径 sqrt(d) 的超球面
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

class SandwichBlock(nn.Module):
    """Huginn 核心块：Pre-RMSNorm 稳输入，Post-RMSNorm 锁残差半径"""
    def __init__(self, d: int = 5280, n_heads: int = 55, d_ff: int = 17920):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d, n_heads)   # d_h = 5280 // 55 = 96
        self.mlp = SwiGLU(d, d_ff)                       # 3 * d * d_ff ≈ 283.9M

    def forward(self, x: torch.Tensor, kv_cache=None) -> torch.Tensor:
        # x: [B, S, 5280]
        x = rms_norm(x + self.attn(rms_norm(x), kv_cache=kv_cache))  # Pre + Post Norm
        x = rms_norm(x + self.mlp(rms_norm(x)))                      # [B, S, 5280]
        return x

class HuginnRecurrentLM(nn.Module):
    def __init__(self, vocab: int = 65536, d: int = 5280,
                 L_P: int = 2, L_C: int = 4, L_D: int = 2, init_std: float = 1.0):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)              # [65536, 5280]
        self.prelude = nn.ModuleList([SandwichBlock(d) for _ in range(L_P)])
        self.adapter = nn.Linear(2 * d, d, bias=False)   # [10560 -> 5280], 55.8M
        self.core = nn.ModuleList([SandwichBlock(d) for _ in range(L_C)])
        self.coda = nn.ModuleList([SandwichBlock(d) for _ in range(L_D)])
        self.init_std = init_std

    def core_step(self, s: torch.Tensor, e_x: torch.Tensor) -> torch.Tensor:
        # 1. 拼接潜状态与静态输入语义: [B, S, 5280] + [B, S, 5280] -> [B, S, 10560]
        h = self.adapter(torch.cat([s, e_x], dim=-1))    # -> [B, S, 5280]
        # 2. 穿过权重共享的 L_C = 4 层 Sandwich-Norm 核心块
        for blk in self.core:
            h = blk(h)                                   # -> [B, S, 5280]
        return h

    def forward(self, input_ids: torch.Tensor, r: int = 32, k: int = 8) -> torch.Tensor:
        # input_ids: [B, S]
        e_x = self.embed(input_ids)                      # [B, S, 5280]
        for blk in self.prelude:
            e_x = blk(e_x)                               # 静态输入表征: [B, S, 5280]

        # 高斯噪声初态 s_0 ~ N(0, sigma^2 I)，阻断 s_0 = e_x 走捷径
        s = torch.randn_like(e_x) * self.init_std        # [B, S, 5280]

        # Phase 1: 前 max(r - k, 0) 步纯前向空跑，零激活显存开销
        n_nograd = max(r - k, 0)
        with torch.no_grad():
            for _ in range(n_nograd):
                s = self.core_step(s, e_x)               # [B, S, 5280]

        # 显式切断计算图，激活显存恒定锁死在 O(k * L_C)
        s = s.detach()

        # Phase 2: 最后 min(r, k) 步（默认 k = 8）保留计算图做截断 BPTT
        for _ in range(min(r, k)):
            s = self.core_step(s, e_x)                   # [B, S, 5280]

        # Coda 解码并投影回词表（权重与 embed 绑定）
        out = s
        for blk in self.coda:
            out = blk(out)                               # [B, S, 5280]
        logits = F.linear(rms_norm(out), self.embed.weight)  # [B, S, 65536]
        return logits
```

盯住上面这段代码里的三个工程细节，后面两节的数学全是对它们的精确解释：
- 为什么 `s` 初始化成 `torch.randn_like(e_x)` 并且每步都要 `torch.cat([s, e_x])`？看下面的压缩动力学与坍缩反例；
- 为什么每个块都要加 Post-RMSNorm（Sandwich-Norm）？看下面 RMSNorm 雅可比的径向零空间证明；
- 为什么 `n_nograd = max(r - k, 0)` 后必须 `.detach()` 再跑 `k = 8` 步？看第 3 节的 Neumann 截断误差账。

一旦把循环核心看成一个离散动力系统 $s_{t+1} = f_\theta(s_t, e_x)$，你会立刻撞见两种截然不同的动力学流派——以及一个如果不加输入注入就会必掉的致命陷阱。

### 流派 A：压缩映射不动点与“缺输入注入”的坍缩陷阱

先看压缩态。固定输入编码 $e_x$，记核心块关于状态 $s$ 的雅可比矩阵为 $J_s(s, e_x) = \frac{\partial f_\theta(s, e_x)}{\partial s}$。如果在其作用区域内，雅可比的谱范数一致严格小于 $1$：

$$
\sup_{s} \|J_s(s, e_x)\|_2 \le \gamma < 1,
$$

则由多元中值定理，对任意两个状态 $u, v$ 都有 $\|f_\theta(u, e_x) - f_\theta(v, e_x)\|_2 \le \gamma \|u - v\|_2$。按照 [泛函分析 04 · Banach 空间与压缩映射](/posts/%E6%95%B0%E5%AD%A6/%E6%B3%9B%E5%87%BD%E5%88%86%E6%9E%90/04-Banach-%E7%A9%BA%E9%97%B4%E4%B8%8E%E5%8E%8B%E7%BC%A9%E6%98%A0%E5%B0%84/) 中的 **Banach 不动点定理**，对每一个给定输入 $e_x$，都存在**唯一**的依赖输入的不动点 $s^*(e_x) = f_\theta(s^*(e_x), e_x)$，且迭代误差以几何级数清零：

$$
\boxed{
\|s_T - s^*(e_x)\|_2 \le \gamma^T \|s_0 - s^*(e_x)\|_2 \le \frac{\gamma^T}{1 - \gamma}\|s_1 - s_0\|_2.
}
$$

**反例警告：如果偷懒去掉输入注入（只在 $t=0$ 设 $s_0 = e_x$，之后只跑 $s_{t+1} = g_\theta(s_t)$），会发生什么？**

只要 $g_\theta$ 是 $\gamma$-压缩映射，它的唯一不动点 $s^*$ 就**与输入 $x$ 完全无关**！拿两个意思风马牛不相及的输入 $e_{x^{(1)}}$ 和 $e_{x^{(2)}}$，循环 $T$ 步之后，它们潜状态之间的距离被强行捏成一团：

$$
\|s_T^{(1)} - s_T^{(2)}\|_2 \le \gamma^T \|e_{x^{(1)}} - e_{x^{(2)}}\|_2 \xrightarrow{T \to \infty} 0!
$$

不管题目是什么，循环 32 遍后全部坍缩到同一个平庸吸引子 $s^*$ 上——这就是**无输入注入的坍缩陷阱（Representation Collapse）**。

#### 手算反例对照：有 vs 无输入注入

考虑一个 2 维线性循环核心 $s_{t+1} = W s_t + B e_x$，权重矩阵为：

$$
W = \begin{pmatrix} 0.6 & 0.2 \\ 0 & 0.5 \end{pmatrix}.
$$

先算算它的谱范数（最大奇异值）：$W^\top W = \begin{pmatrix} 0.36 & 0.12 \\ 0.12 & 0.29 \end{pmatrix}$，特征多项式为 $\lambda^2 - 0.65\lambda + 0.09 = 0$，两特征值精确为 $0.45$ 与 $0.20$，所以 $\|W\|_2 = \sqrt{0.45} = \frac{3\sqrt{5}}{10} \approx \mathbf{0.671} < 1$，是一个严格压缩映射。

给它喂两个正交的不同题目：$e_1 = (2, 0)^\top$ 和 $e_2 = (0, 2)^\top$（初始间距 $\|e_1 - e_2\|_2 = 2\sqrt{2} \approx 2.828$）：

1. **去掉输入注入（$B = 0$，初值 $s_0 = e_i$）**：
   - 循环 $T = 10$ 步后：$W^{10} e_1 \approx (0.0121, 0)^\top$，$W^{10} e_2 \approx (0.0203, 0.0020)^\top$，两题距离缩水到 $\mathbf{0.0084}$；
   - 循环 $T = 32$ 步后：压缩界给出 $0.671^{32}\times 2.828 \approx 8.0\times 10^{-6}$，精确距离更是跌到 **$\mathbf{1.58 \times 10^{-7}}$**！两个完全不同的题目在潜空间里彻底撞成同一个零点 $(0, 0)^\top$，模型得了彻底的“深层失忆症”。
2. **保留输入注入（$B = I$）**：
   - 不动点满足 $s^* = W s^* + e \implies s^*(e) = (I - W)^{-1} e$。
   - 手算逆矩阵：$I - W = \begin{pmatrix} 0.4 & -0.2 \\ 0 & 0.5 \end{pmatrix}$，行列式为 $0.2$，故 $(I - W)^{-1} = \begin{pmatrix} 2.5 & 1.0 \\ 0 & 2.0 \end{pmatrix}$。
   - 代入两个题目：
     $$
     s^*(e_1) = \begin{pmatrix} 5 \\ 0 \end{pmatrix},
     \qquad
     s^*(e_2) = \begin{pmatrix} 2 \\ 4 \end{pmatrix},
     \qquad
     \|s^*(e_1) - s^*(e_2)\|_2 = \sqrt{(5-2)^2 + (0-4)^2} = \mathbf{5.0}.
     $$
   - 不管你是循环 32 遍还是 128 遍，两个题目的语义不仅没有坍缩，反而稳稳停在相距 $5.0$ 的各自专属不动点上！

顺便也能看懂 **Huginn 为什么故意用随机高斯噪声初始化 $s_0 \sim \mathcal{N}(0, \sigma^2 I)$**：既然压缩系统终究会以 $\gamma^T$ 忘掉初值 $s_0$，把 $s_0$ 设成纯随机噪声就能从源头掐死网络“靠 $s_0 = e_x$ 走捷径、偷懒不做循环精炼”的作弊路线，逼着核心块练出**路径无关（Path-Independent）**的稳健收敛动力学。

### 流派 B：非收敛推理轨线与归一化保稳

等等——是不是所有的推理循环都希望赶紧收敛到一个静止不动点？**并不是！**

想象你的模型正在潜空间里跑一个“4 状态循环计数器”（比如做模 4 加法，或者在“提出假设 $\to$ 检验约束 $\to$ 修正假设”几个阶段之间轮转）。如果动力学处处严格压缩（$\gamma < 1$），任何周期振荡都会被迅速阻尼成一潭死水，根本没法维持状态机轨线！

看一个极简的 2 维正交旋转核心：$s_{t+1} = R(\pi/2) s_t$，其中

$$
R(\pi/2) = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}.
$$

它的两个特征值是 $\pm i$，模长 $|\lambda| = 1$（**临界非压缩**）。从 $s_0 = (1, 0)^\top$ 出发，状态依次走过 $(0, 1)^\top \to (-1, 0)^\top \to (0, -1)^\top \to (1, 0)^\top$，永不坍缩，也永不爆炸，精确维持着一条 4 周期的推理轨道。

可真放到深层非线性 Transformer 里，想把雅可比特征值卡死在 $|\lambda| = 1$ 上几乎不可能——只要沿着某个方向稍微飘到 $|\lambda| = 1.05$，循环 64 遍后激活幅值就会乘上 $1.05^{64} \approx \mathbf{22.7}$ 倍，梯度的放大更是灾难级的。

现代循环深度模型（包括 Huginn 的 Sandwich-Norm / Pre-Post RMSNorm 设计）靠的是**残差缩放 + 球面归一化**：

$$
s_{t+1} = \mathrm{RMSNorm}\Big(s_t + \alpha \, \Delta_\theta(s_t, e_x)\Big),
\qquad
\text{其中 } \mathrm{RMSNorm}(u) = \frac{\sqrt{d}}{\|u\|_2 + \varepsilon} u.
$$

把 $\mathrm{RMSNorm}(u)$ 的**精确雅可比矩阵**算出来（取 $\varepsilon \to 0, u \neq 0$，记单位方向向量 $\hat{u} := u / \|u\|_2$），球面保稳的机理立刻变成一行代数定理。利用 $\nabla_u(\|u\|_2^{-1}) = \nabla_u\big((u^\top u)^{-1/2}\big) = -\frac{u}{\|u\|_2^3}$ 与乘积求导法则：

$$
\boxed{
J_{\mathrm{RMS}}(u)
= \frac{\partial\,\mathrm{RMSNorm}(u)}{\partial u}
= \sqrt{d}\left(\frac{1}{\|u\|_2} I - \frac{u u^\top}{\|u\|_2^3}\right)
= \frac{\sqrt{d}}{\|u\|_2}\big(I - \hat{u}\hat{u}^\top\big).
}
$$

这是一个对称秩-$(d-1)$ 矩阵，其中 $P_{\hat{u}^\perp} := I - \hat{u}\hat{u}^\top$ 正是到球面切超平面 $T_{\hat{u}}\mathbb{S}^{d-1}$ 的正交投影算子。直接读出它的全部特征值与特征子空间：
- **径向零空间（1 维，$v = \hat{u}$）**：$J_{\mathrm{RMS}}(u)\hat{u} = \frac{\sqrt{d}}{\|u\|_2}\big(\hat{u} - \hat{u}(\hat{u}^\top\hat{u})\big) = \mathbf{0}$，**特征值严格为 $0$**！任何试图把状态往球外推的径向扰动 $\delta r \cdot \hat{u}$ 都会在一步之内被拍死，彻底掐灭 $1.05^{64}$ 式的范数爆炸（即便乘上可学习缩放 $\mathrm{diag}(\gamma)$，径向零空间 $\hat{u}$ 依然被完全湮灭）；
- **切向自由度（$d-1$ 维，$v \perp \hat{u}$）**：$J_{\mathrm{RMS}}(u)v = \frac{\sqrt{d}}{\|u\|_2} v$，**特征值为 $\frac{\sqrt{d}}{\|u\|_2}$**。当残差更新温和、预归一化范数 $\|u\|_2 \approx \sqrt{d}$ 时，切向增益贴近 $1$，既允许潜状态在简单 token 上迅速滑入某个静止吸引子（不动点），也允许它在复杂逻辑题上沿着半径 $\sqrt{d}$ 的超球面 $\mathbb{S}^{d-1}(\sqrt{d})$ 维持非收敛的周期旋转轨道、极限环或在多个吸引子之间跃迁（这正是 Huginn 论文里对潜空间轨迹做 PCA 可视化时真实观察到的两类动力学共存现象）。

![循环核心动力学相图：输入注入防坍缩 vs RMSNorm 超球面保稳](/notes-assets/ccb70f35c4050ccbffc61442.svg)

---

## 3．不爆显存地训练循环深度：截断 BPTT、随机深度与隐式微分

前向推理循环 $T = 64$ 遍看着很美，一到反向传播训练立刻露出獠牙。

如果老老实实做**完整时间反向传播（Full BPTT）**，自动微分必须把全部 $T$ 次循环里每一层注意力和 MLP 的中间激活全缓存在显存里——显存开销高达 $O(T \cdot L_C \cdot B \cdot S \cdot d)$。哪怕核心只有 $L_C = 4$ 层，循环 $T = 64$ 遍也等于硬扛一张 **256 层**巨兽的激活显存！就算在每次循环边界做梯度检查点（Activation Checkpointing），仍然得存 $O(T)$ 个检查点状态、多花一倍重算时间，而且跨 64 轮连乘雅可比矩阵 $J_{63}\cdots J_0$ 极易把梯度炸飞。

先不跳步把 **Full BPTT 的精确梯度**写出来，后面三种省显存方案就能一眼看穿彼此的血缘关系。

设损失函数只作用在末步状态 $\mathcal{L}(s_T)$（把 Coda 并入 $\mathcal{L}$ 中），记末步状态梯度列向量 $g_T := \nabla_{s_T}\mathcal{L} \in \mathbb{R}^d$，第 $t$ 步的状态雅可比 $J_t := \frac{\partial s_{t+1}}{\partial s_t} \in \mathbb{R}^{d\times d}$，显式参数雅可比 $B_t := \frac{\partial s_{t+1}}{\partial \theta} \in \mathbb{R}^{d\times p}$。因为每一步循环都用到了同一套权重 $\theta$，由多元全导数链式法则，参数 $\theta$ 在第 $t$ 步引入的微小扰动 $B_t \delta\theta$，会依次穿过 $J_{t+1}, \dots, J_{T-1}$ 传到 $s_T$：

$$
\frac{d s_T}{d\theta} = \sum_{t=0}^{T-1} \left(\prod_{m=t+1}^{T-1} J_m\right) B_t
\implies
\nabla_\theta^{\text{full}}\mathcal{L} = \left(\frac{d s_T}{d\theta}\right)^\top g_T
= \sum_{t=0}^{T-1} B_t^\top \left(\prod_{m=t+1}^{T-1} J_m^\top\right) g_T.
$$

为了看得最透彻，考察潜状态已接近平稳区间（$J_m \approx J$，$B_t \approx B$）的情形。做个变量替换 $j = T - 1 - t$（$j$ 表示离末步往回数了多少步），完整梯度直接化成一个漂亮的矩阵等比求和：

$$
\boxed{
\nabla_\theta^{\text{full}}\mathcal{L} = B^\top \left(\sum_{j=0}^{T-1} (J^\top)^j\right) g_T.
}
$$

盯紧中间那个括号 $\sum_{j=0}^{T-1} (J^\top)^j$，三大省显存训练方法全都在对它动刀！

### 方案一：截断 BPTT（$k$-step detach）与精确偏差公式

最工程化、也是 Huginn 主力采用的做法是 **$k$-步截断反向传播（Truncated BPTT）**：
- 前 $T - k$ 步循环放在 `torch.no_grad()` 里纯前向空跑（**零激活缓存**）；
- 对 $s_{T-k}$ 执行 `.detach()` 切断计算图；
- 只对最后 $k$ 步循环（比如 $T = 32$ 时只反传最后 $k = 8$ 步）保留计算图并反向传播。

激活显存立刻从 $O(T \cdot L_C)$ 降成常数 **$O(k \cdot L_C)$**，哪怕前向跑 $T = 128$ 步也不爆显存！

代价是什么？对比上面精确梯度公式，截断 BPTT 只保留了 $j = 0, \dots, k-1$ 这最后 $k$ 项：

$$
\nabla_\theta^{(k)}\mathcal{L} = B^\top \left(\sum_{j=0}^{k-1} (J^\top)^j\right) g_T,
$$

被一刀砍掉的**精确梯度偏差（Truncation Bias）**是：

$$
\boxed{
\mathrm{Bias}_k := \nabla_\theta^{\text{full}}\mathcal{L} - \nabla_\theta^{(k)}\mathcal{L}
= B^\top \left(\sum_{j=k}^{T-1} (J^\top)^j\right) g_T.
}
$$

当 $\|J\|_2 \le \gamma < 1$ 时，直接套三角不等式和等比求和公式，就能框住截断偏差的上界：

$$
\|\mathrm{Bias}_k\|_2 \le \|B\|_2 \|g_T\|_2 \sum_{j=k}^{T-1} \gamma^j
= \frac{\gamma^k - \gamma^T}{1 - \gamma} \|B\|_2 \|g_T\|_2.
$$

相对误差大致按 **$\gamma^k$** 衰减。这里藏着一条实操铁律：
- 如果核心块压缩得够稳（比如 $\gamma = 0.6$），$k = 8$ 时 $0.6^8 \approx 0.017$，只存 8 步显存就能拿到 $98\%$ 以上的精确梯度；
- **反例陷阱**：如果 $\gamma$ 非常接近 $1$（比如 $\gamma = 0.95$），你却贪省事设成 $k = 1$（1-step detach），那 $0.95^1 = 95\%$——你一刀砍掉了将近全部梯度信号！更惨的是在非收敛算法推理里：如果第 1 步写下了一个标记位、第 12 步才读出它，而截断窗口只有 $k = 4$，那反向传播压根摸不到第 1 步，模型学不会跨过 $k$ 步的远距信用分配。

### 方案二：预训练随机循环深度采样（Randomized Recurrence Depth）

就算解决了显存，如果预训练时每次都死板地循环固定 $T_{\text{train}} = 32$ 步，推理时你敢不敢把深度加到 $T_{\text{test}} = 64$？

**大概率直接崩溃！** 原因很现实：固定 $T = 32$ 时，优化器只关心 $s_{32}$ 送进 Coda 后交叉熵低不低，它完全可以把前 31 步当成一个私密的、和 Coda 坐标系毫无对齐的草稿本，专等第 32 步才做一次“卡点翻译”（Phase-Locked Timing）。你提前在第 16 步停，或者多跑一步到第 33 步，Coda 读出来的全是乱码。

Geiping 等人（Huginn）用一个极简的随机技巧彻底打破了这个卡点魔咒：**每个训练 step，都从一个重尾离散分布 $p(r)$ 中随机采样本次循环步数 $r$**——具体采用**对数正态–泊松混合分布（Log-Normal–Poisson）**：

$$
\log \tau \sim \mathcal{N}(\mu, \sigma^2),
\qquad
r \sim \mathrm{Poisson}(\tau) + 1,
\qquad
\mu = \ln \bar{r} - \frac{\sigma^2}{2}.
$$

代入 Huginn 的典型预训练参数 $\bar{r} = 32, \sigma = 0.5$：
- 位置参数 $\mu = \ln 32 - 0.5^2 / 2 = 3.4657 - 0.125 \approx \mathbf{3.341}$，确保 $\mathbb{E}[\tau] = e^{\mu + \sigma^2/2} = 32$；
- 随机步数 $r$ 的精确均值 $\mathbb{E}[r] = \bar{r} + 1 = \mathbf{33.0}$，由全方差公式得标准差 $\mathrm{Std}(r) = \sqrt{\mathbb{E}[\tau] + \mathrm{Var}(\tau)} = \sqrt{32 + 32^2(e^{0.25}-1)} \approx \mathbf{17.97}$；
- **分布分位数（数值积分精确值）**：$\text{P10} = \mathbf{15}$，$\text{P25} = \mathbf{20}$，$\text{P50} = \mathbf{29}$（中位数低于均值，典型的右偏重尾），$\text{P75} = \mathbf{41}$，$\text{P90} = \mathbf{56}$，$\text{P95} = \mathbf{67}$，$\text{P99} = \mathbf{94}$；其中有 $14.2\%$ 的样本落在浅步 $r \le 16$，又有 $6.2\%$ 的重尾样本直接撞上 $r \ge 64$！

在随机停下的第 $r$ 步接上同一个 Coda 算交叉熵损失（配合最后 $k = 8$ 步截断反传），训练目标变成了对随机深度的期望风险：

$$
\boxed{
\mathcal{J}(\theta, \psi) = \mathbb{E}_{r \sim p(r)} \Big[\mathcal{L}\big(C_\psi(s_r)\big)\Big] = \sum_{r=1}^{\infty} p(r)\, \mathcal{L}\big(C_\psi(s_r)\big).
}
$$

为什么这一招能逼出“训练平均深度 32，测试拉到 64/128 依然丝滑外推”的魔力？拆开看它同时施加了两条隐式约束：
1. **随时可停（Anytime Alignment）**：因为 Coda 随时可能在第 $r = 4, 11, 29, 58$ 步敲门验收，核心块不敢把 $s_r$ 拧进乱七八糟的私有空间，每一步都必须把 $s_r$ 稳在 Coda 能直接解码的语义子空间里；
2. **迭代精炼不跑飞（Monotonic Refinement & Stability）**：由于重尾分布 $p(r)$ 会不时抽到 $r = 64$ 甚至更大的步数，如果状态在 $r > 32$ 后过冲发散，期望损失就会吃重罚。最优解被迫长成一台“**给的步数越多、答案越稳越准**”的通用迭代精炼器。

### 方案三：隐式微分（DEQ）与 Neumann 级数的精确统一

前面截断 BPTT 总归还有偏差，能不能**既只花 $O(1)$ 显存，又算出无限深不动点的精确梯度**？

这就是 **深度均衡模型（Deep Equilibrium Models, DEQ, Bai et al., 2019）** 的绝活——它和我们在 [优化与强化学习 04 · 双层优化、Stackelberg 博弈与协同进化动力学](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/04-%E5%8F%8C%E5%B1%82%E4%BC%98%E5%8C%96%E3%80%81Stackelberg-%E5%8D%9A%E5%BC%88%E4%B8%8E%E5%8D%8F%E5%90%8C%E8%BF%9B%E5%8C%96%E5%8A%A8%E5%8A%9B%E5%AD%A6/) 里推过的隐函数定理（IFT）和 Neumann 级数一脉相承！

前向传播时，根本不用记录计算图，随便用什么黑盒求根器（不动点迭代、Anderson 加速或 Broyden 法）在 `no_grad` 下把不动点算出来：

$$
s^*(\theta) = f_\theta\big(s^*(\theta),\, e_x\big).
$$

只要拿到了 $s^*$，对这行不动点恒等式两边关于 $\theta$ 求全导数（零跳步）：

$$
\frac{\partial s^*}{\partial \theta}
= \underbrace{\frac{\partial f_\theta}{\partial s}\Big|_{s^*}}_{=: \, J_{s^*}} \frac{\partial s^*}{\partial \theta}
+ \underbrace{\frac{\partial f_\theta}{\partial \theta}\Big|_{s^*}}_{=: \, B_{s^*}}
\implies
(I - J_{s^*})\frac{\partial s^*}{\partial \theta} = B_{s^*}.
$$

当 $\rho(J_{s^*}) < 1$ 时，$I - J_{s^*}$ 必然可逆，立刻解出隐式灵敏度与精确参数梯度：

$$
\boxed{
\frac{\partial s^*}{\partial \theta} = (I - J_{s^*})^{-1} B_{s^*},
\qquad
\nabla_\theta^{\text{IFT}} \mathcal{L}
= B_{s^*}^\top \big(I - J_{s^*}^\top\big)^{-1} \nabla_{s^*} \mathcal{L}.
}
$$

反向传播时完全不需要展开前向那 100 步历史！只需要在**单个点 $s^*$ 处**解一个线性方程组 $(I - J_{s^*}^\top) q^* = \nabla_{s^*} \mathcal{L}$（每步只需一次向量–雅可比积 VJP，$O(1)$ 显存），再做一次 $B_{s^*}^\top q^*$ 就拿到精确梯度！

#### 大统一：Phantom Gradient = 截断 Neumann 级数 = 不动点上的截断 BPTT！

现在把上面 $\nabla_\theta^{\text{IFT}} \mathcal{L}$ 中间的逆矩阵 $(I - J_{s^*}^\top)^{-1}$ 展开成 **Neumann 级数**（$\rho(J_{s^*}) < 1$ 时严格收敛）：

$$
\big(I - J_{s^*}^\top\big)^{-1} = \sum_{j=0}^{\infty} \big(J_{s^*}^\top\big)^j.
$$

如果觉得精确求逆太贵，把它**截断到前 $k$ 项**（即 DEQ 文献里的 **$k$-步幽灵梯度 Phantom Gradient**，Geng et al., 2021）：

$$
\nabla_\theta^{\text{Neumann-}k} \mathcal{L}
= B_{s^*}^\top \left(\sum_{j=0}^{k-1} \big(J_{s^*}^\top\big)^j\right) \nabla_{s^*} \mathcal{L}.
$$

**停下来对照一下方案一的截断 BPTT 公式：** 在不动点 $s^*$ 附近，做 $k$ 步截断 BPTT（先 `no_grad` 跑收敛再带梯度跑 $k$ 步）算出来的梯度，**在代数上丝毫不差地等于 DEQ 隐式微分的 $k$ 项 Neumann 级数截断！**

特别是当 $k = 1$（**1-step Phantom Gradient / Jacobian-Free Backprop, JFB**）时，直接用 $I$ 替代 $(I - J_{s^*}^\top)^{-1}$。为什么连雅可比逆都扔掉、它往往还能让损失下降？看状态梯度方向 $v := \nabla_{s^*}\mathcal{L}$ 与真方向 $q^* := (I - J_{s^*}^\top)^{-1} v$ 的内积：

$$
v^\top q^* = \big((I - J_{s^*}^\top) q^*\big)^\top q^* = (q^*)^\top (I - J_{s^*}) q^* = \|q^*\|_2^2 - (q^*)^\top J_{s^*} q^*.
$$

只要 $\|J_{s^*}\|_2 \le \gamma < 1$，就有 $|(q^*)^\top J_{s^*} q^*| \le \gamma \|q^*\|_2^2$，从而

$$
v^\top q^* \ge (1 - \gamma)\|q^*\|_2^2 > 0!
$$

也就是说，**只要核心块是压缩的，1-step JFB 在状态空间里的梯度方向与精确隐式梯度的夹角严格小于 $90^\circ$**（同向下降，只是在 $\gamma \to 1$ 时幅度欠估较多）。

#### 手算数值验证：精确隐式微分 vs $k = 1, 2, 4, 8$ 截断 BPTT

拿一个带耦合项的 2 维不动点系统现场对账：

$$
f_\theta(s, x) = W s + \theta x,
\qquad
W = \begin{pmatrix} 0.5 & 0.2 \\ 0 & 0.6 \end{pmatrix},
\qquad
x = \begin{pmatrix} 1 \\ 1 \end{pmatrix},
\qquad
\mathcal{L}(s) = \frac{1}{2}\|s\|_2^2,
$$

在当前标量参数 $\theta = 1$ 处算总导数 $\frac{d\mathcal{L}}{d\theta}$。（先验一下压缩性：$W^\top W$ 的最大特征值仍为 $0.45$，$\|W\|_2 \approx 0.671 < 1$，谱半径 $\rho(W) = 0.6 < 1$。）

1. **精确解（两种算法互验）**：
   - 算 $(I - W)^{-1}$：$I - W = \begin{pmatrix} 0.5 & -0.2 \\ 0 & 0.4 \end{pmatrix}$，行列式 $0.2$，故 $(I - W)^{-1} = \begin{pmatrix} 2 & 1 \\ 0 & 2.5 \end{pmatrix}$。
   - 不动点：$s^*(\theta) = (I - W)^{-1}(\theta x) = \theta \begin{pmatrix} 3 \\ 2.5 \end{pmatrix}$，在 $\theta = 1$ 处 $s^* = (3,\; 2.5)^\top$，且 $g^* = \nabla_{s^*}\mathcal{L} = s^*$。
   - **闭式直接求导**：$\mathcal{L}(s^*(\theta)) = \frac{1}{2}\theta^2(3^2 + 2.5^2) = \frac{15.25}{2}\theta^2 \implies \frac{d\mathcal{L}}{d\theta}\big|_{\theta=1} = \mathbf{15.25}$。
   - **隐式微分公式**：$B_{s^*} = x$，$(I - W^\top)^{-1} = \begin{pmatrix} 2 & 0 \\ 1 & 2.5 \end{pmatrix}$，于是
     $$
     x^\top (I - W^\top)^{-1} s^* = \begin{pmatrix} 1 & 1 \end{pmatrix} \begin{pmatrix} 2 & 0 \\ 1 & 2.5 \end{pmatrix} \begin{pmatrix} 3 \\ 2.5 \end{pmatrix}
     = \begin{pmatrix} 3 & 2.5 \end{pmatrix} \begin{pmatrix} 3 \\ 2.5 \end{pmatrix}
     = 9 + 6.25 = \mathbf{15.25},
     $$
     分毫不差！
2. **逐阶手算 $k$-步截断 BPTT（Neumann 截断）**：
   记递推向量 $u_0 = s^* = (3,\; 2.5)^\top$，$u_{j} = W^\top u_{j-1}$，其中 $W^\top = \begin{pmatrix} 0.5 & 0 \\ 0.2 & 0.6 \end{pmatrix}$，每多保留 1 步就累加一次 $x^\top u_j$：
   - **$k = 1$（1-step JFB）**：$x^\top u_0 = 3 + 2.5 = \mathbf{5.50}$（方向正确，但只捕获了 $36.1\%$，相对误差高达 $63.9\%$）；
   - **$k = 2$**：$u_1 = (1.5,\; 0.6 + 1.5)^\top = (1.5,\; 2.1)^\top \implies x^\top u_1 = 3.60$，累计得 $\mathbf{9.10}$（捕获 $59.7\%$，相对误差 $40.3\%$）；
   - **$k = 4$**：再算两步 $u_2 = (0.75,\; 1.56)^\top$（$x^\top u_2 = 2.31$）和 $u_3 = (0.375,\; 1.086)^\top$（$x^\top u_3 = 1.461$），累计得 $\mathbf{12.871}$（捕获 $84.4\%$，相对误差降到 $15.6\%$）；
   - **$k = 8$**：继续累到 $u_7$ 得 $\mathbf{14.917}$（捕获 **$97.8\%$**，相对误差仅 **$2.2\%$**）！

这组数字直接解释了 Huginn 的工程折中：不用去啃难以调稳的完整 DEQ 线性求解器，也不用傻傻做全量 BPTT，只要配好压缩/归一化动力学，**$k = 8$ 步截断 BPTT 就能用极小显存吃下超过 $97\%$ 的真实梯度。**

### 三大循环深度架构工程设计对照表

把 2025–2026 最具代表性的三条技术路线——**Huginn-3.5B（Recurrent Depth）**、**Ouro / Looped-LLM（如 ByteDance Ouro-1.4B/2.6B 门控循环语言模型）**与 **DEQ（Deep Equilibrium Models）**——摊在同一张工程选型表里，所有关键设计取舍一目了然：

| 设计维度 | Huginn-3.5B（Recurrent Depth） | Ouro / Looped-LLM | DEQ（深度均衡模型） |
| :--- | :--- | :--- | :--- |
| **初态 $s_0$ 初始化** | 随机高斯噪声 $s_0 \sim \mathcal{N}(0, \sigma^2 I)$（强迫路径无关收敛） | 直接由输入嵌入 / Prelude 输出作为初态 $s_0 = e_x$ | 零向量或任意初值（依赖求根器收敛到唯一不动点 $s^*$） |
| **输入注入机制** | 每步拼接融合 `Adapter([s_t; e_x])`（$2d \to d$ 线性投影） | 逐层共享 Transformer 块 + 残差保留 / 门控注入输入上下文 | 显式注入 $s_{t+1} = f_\theta(s_t, e_x)$（常用加性或拼接注入） |
| **归一化与稳定性** | **Sandwich-Norm**（Pre + Post RMSNorm 锁死超球面半径） | 标准 Pre-RMSNorm + QK-Norm / 残差缩放（步数较小 $T \approx 4\text{–}8$） | Spectral / Weight Norm + 显式 Jacobian 范数正则 $\rho(J) < 1$ |
| **反向传播与梯度** | 随机深度 $r \sim \text{LNP}(32, 0.5)$ + 前 $r-k$ 步 `no_grad` + 末 $k=8$ 步截断 BPTT | 完整展开 BPTT（受限小 $T$）+ 每步加权损失 / KL 熵正则停机头 | 隐函数定理 IFT 解线性方程 $(I-J^\top)q=g$ 或 $k$-step Phantom Gradient |
| **自回归 KV-Cache** | 独立 Per-Loop 或**末步共享 Last-Step KV**（实测几乎无损） | Per-Loop 独立 KV（固定小 $T$）或跨循环 KV 共享 / 早退广播 | 收敛到 $s^*$ 后单份静态 KV（前向求根本身难适配流式解码） |
| **测试时早停判据** | **零训练早停**：相邻步状态相对变化或输出 KL 散度 $< \epsilon$ | **可学习停机门控（Exit Gate）**（PonderNet / 熵阈值触发） | 求根器残差 $\|f_\theta(s_t, e_x) - s_t\|_2 < \epsilon$ |

---

## 4．潜空间推理 vs 显式 CoT：通道带宽、叠加态搜索与自适应停机

聊到这里，一定会冒出一个最核心的灵魂拷问：**既然用 o1 / R1 式的显式思维链（Explicit CoT）往外吐几千个 token 也能绕开 $\mathrm{TC}^0$ 天花板，那为什么 2025–2026 的前沿还要折腾 Looped Transformer 和 Coconut（Chain of Continuous Thought）这种潜空间推理？**

别凭感觉吵架，直接算信息论带宽、叠加态几何和 GPU 显存账。

### 通道带宽与叠加态搜索：为什么 Coconut 能做“潜空间 BFS”？

1. **显式 CoT 的离散通道瓶颈**：
   在每一步自回归 CoT 里，模型辛苦算出的 $d$ 维连续隐状态 $h_t \in \mathbb{R}^d$ 必须先投影到词表 $V$（比如 $|V| = 128{,}000$），再**坍缩采样成唯一一个离散 token $w_t \in V$**。按无噪离散通道容量算，每一步往后传递的信息量死死卡在：
   $$
   I_{\text{CoT}} \le \log_2 |V| = \log_2(128{,}000) \approx \mathbf{17.0\text{ bits/step}}.
   $$
   更致命的不是比特数少，而是**强制分支坍缩（Premature Commitment）**：就算模型心里此时对两条证明路线或图上的 5 个相邻节点拿不准，离散采样也逼着它只能选**唯一一个 token** 往下写——本质上是在做**串行深度优先搜索（DFS）**；走死胡同了，就得再吐几百个 token 写“Wait, let me backtrack...”重来。

2. **连续潜空间循环的带宽与叠加态 BFS**：
   Looped Transformer（以及 Meta 的 **Coconut**：直接把上一轮的连续隐向量 $h_{p-1} \in \mathbb{R}^d$ 当作下一步输入嵌入喂回模型，跳过词表离散化）把信息留在连续残差流里。即便按保守有效精度 $b_{\text{eff}} = 4\text{ bits/dim}$、$d = 2048$ 算：
   $$
   I_{\text{latent}} \sim d \cdot b_{\text{eff}} \approx 8{,}192\text{ bits/step},
   $$
   单步带宽比离散 token 宽出将近 **$500$ 倍**！
   真正改变算法范式的，是高维空间里的**近似正交叠加（Superposition）**：在 $\mathbb{R}^d$ 里随机选 $M$ 个单位方向 $v_1, \dots, v_M$，两两内积只有 $|\langle v_i, v_j \rangle| = O(1/\sqrt{d})$。于是单个潜向量可以同时装着 $M$ 个候选路径的加权叠加态：
   $$
   s_t \approx \sum_{m=1}^{M} \alpha_m v_m.
   $$
   当共享核心块 $f_\theta$（线性投影 + 注意力）作用到 $s_t$ 上时，**所有 $M$ 条分支在一次潜循环里被并行向前推进一步**——模型不用提前赌死某一条路，而是在潜空间里天然执行着**广度优先搜索（BFS）**，等哪条分支走通了再一起投影出来！（这正是 Coconut 在多跳图规划基准 ProsQA 上大幅碾压显式 CoT 的底层机理。）

![显式 CoT 与潜空间推理的通道带宽与搜索范式对比](/notes-assets/f65db72ccbb5411e19cee6a2.svg)

   **工程深潜：Coconut 的多阶段课程与 $c + 1$ 次串行连续 BPTT。**
   把“把隐状态喂回输入嵌入”真正写进训练脚本时，立刻会撞上一件标准自回归微调里完全没有的硬骨头：
   - **多阶段课程（Multi-Stage Curriculum）**：直接一步删光全部 CoT 让模型瞎猜连续向量根本训不动。Coconut 按阶段推进：Stage $0$ 用完整显式 CoT 微调；Stage $m$ 把推理链的前 $m$ 个显式步骤替换成 $m \cdot c$ 个连续思考占位符（用特殊标记包成 `<bot> [h_1, …, h_{mc}] <eot>`），只对 `<eot>` 之后剩余的 CoT 步骤和最终答案算交叉熵损失（每进一个新阶段重置优化器动量状态，防止旧步梯度方向把新引入的潜思考位拉偏）；最终阶段全部显式中间步都被压缩进潜向量。
   - **为什么训练必须跑 $c + 1$ 次串行前向？** 标准 Teacher Forcing 能一次并行算完长度为 $S$ 的整条序列，是因为所有位置的输入嵌入全已知。但在 Coconut 的连续思考段里，第 `pos` 个潜思考位的输入嵌入就是前一个位置 `pos - 1` 的末层隐状态 `h[:, pos - 1]`——**这里存在真实的跨位置串行数据依赖**！而且为了让监督损失的梯度能反向穿回每一步连续思考（Continuous BPTT），覆盖写回 `inputs_embeds[:, pos]` 时**绝对不能 `.detach()`**。

```python
def coconut_train_step(model, input_ids, labels, latent_positions):
    """
    input_ids:        [B, S]，包含 <bot> <thought>*c <eot> + 剩余 CoT/答案
    latent_positions: 长度 c 的连续思考位索引列表 [p_1, p_2, ..., p_c]
    注意：有 c 个潜思考位时，必须做 c + 1 次串行前向（复用 prefix KV-Cache）
    """
    # 初始词嵌入副本（clone 避免就地修改破坏 autograd 版本号）
    inputs_embeds = model.embed(input_ids).clone()          # [B, S, d]
    c = len(latent_positions)
    past_kv = None
    start = 0

    # Pass 0 .. c-1：逐个生成潜思考向量并覆写下一步输入嵌入
    for idx in range(c):
        pos = latent_positions[idx]                         # 待覆写的连续思考位置
        # 仅前向 [start, pos) 区间，复用已有 past_kv，保留全部计算图！
        out = model.transformer(
            inputs_embeds=inputs_embeds[:, start:pos, :],   # [B, pos-start, d]
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        last_hidden = out.last_hidden_state[:, -1, :]       # h_{pos-1}: [B, d]，带梯度！

        # 关键一步：把上一步连续隐状态直接写入 pos 位（绝不 detach，打通连续 BPTT）
        inputs_embeds = inputs_embeds.clone()
        inputs_embeds[:, pos, :] = last_hidden              # 梯度将沿 h_c -> ... -> h_1 回传
        start = pos

    # Pass c（第 c+1 次前向）：并行跑完最后一段 [p_c, S) 并仅在可见答案段算 CE Loss
    final_out = model.transformer(
        inputs_embeds=inputs_embeds[:, start:, :],          # [B, S-p_c, d]
        past_key_values=past_kv,
        use_cache=False,
    )
    logits = model.lm_head(final_out.last_hidden_state)     # [B, S-p_c, V]
    loss = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.size(-1)),
        labels[:, start + 1 :].reshape(-1),
        ignore_index=-100,                                  # prompt 与 <thought> 位设为 -100
    )
    return loss
```

   对比一下就懂两者在训练吞吐上的本质差异：**Coconut 是在“序列位置维度”展开连续思考**（每多 1 个思考位就多 1 次串行前向，靠连续 BPTT 打通整条思考链）；**Huginn 是在“同一个 token 的深度维度”做权重共享循环**（整个序列 $S$ 在每步循环内仍可完全并行，只用截断 BPTT 锁死最后 $k$ 步显存）。

3. **硬币的另一面：为什么潜空间循环不可能彻底干掉显式 CoT？**
   - **没有离散纠错，长程会漂移**：叠加 $M$ 个方向时，每个方向读取出来都会混进另外 $M-1$ 个方向的交叉干扰，干扰方差为 $O(M/d)$（信噪比 $\text{SNR} \propto d/M$）。离散 token 虽然窄，但每一步都把连续噪声“吸附回干净的符号网格”上做了一次天然去噪；连续潜向量循环太久、叠加分支太多，浮点漂移和串扰会越滚越大；
   - **工作内存上限是 $O(d)$，不是图灵纸带**：单步潜状态只有固定 $O(d)$ 维；而显式 CoT 每吐一个 token 就在 KV-Cache 里开辟一块新槽位，拼出 $O(L_{\text{cot}} \cdot d)$ 的可扩展外存纸带；
   - **可验证性与工具调用**：离散 token 能直接喂给 Python 解释器、编译器或 Lean 定理证明器拿确定性真值反馈，潜向量对外部验证器完全是个黑箱。

### 自适应停机（ACT、PonderNet KL 停机损失与收敛判据）

既然不同 token 难度天差地别，推理时怎么让简单词循环 2 步就走人、难题自动跑到 32 步？有三条主流停机机制：

1. **ACT（Adaptive Computation Time, Graves 2016）**：
   每轮循环 $t$ 接一个轻量的停机打分头 $h_t = \sigma(w_h^\top s_t + b_h) \in (0, 1)$，维护累积和 $H_t = \sum_{j=1}^t h_j$，一旦首次满足 $H_N \ge 1 - \epsilon$ 就立刻停机；记余量 $R = 1 - \sum_{j=1}^{N-1} h_j$，用加权平均状态 $s_{\text{out}} = \sum_{j=1}^{N-1} h_j s_j + R s_N$ 送去解码，训练时加一个算力惩罚 $\mathcal{L}_{\text{ponder}} = \tau(N + R)$。ACT 直觉好，但 $N$ 的阶跃截断梯度有偏且对 $\tau$ 很敏感。

2. **PonderNet（变分 KL 正则停机，Banino et al., 2021）**：
   把停机步数看成一个严格的概率分布：若前 $t-1$ 步都没停、第 $t$ 步停下，则停机概率为
   $$
   p_t = h_t \prod_{j=1}^{t-1} (1 - h_j) \qquad \left(t = 1, \dots, T_{\max}-1,\;\; p_{T_{\max}} = 1 - \sum_{t=1}^{T_{\max}-1} p_t\right).
   $$
   选一个期望深度为 $1/\lambda$ 的几何先验 $p_{\text{prior}}(t) \propto (1-\lambda)^{t-1}\lambda$，最小化带 KL 正则的期望任务损失：
   $$
   \boxed{
   \mathcal{L}_{\text{Ponder}} = \sum_{t=1}^{T_{\max}} p_t \, \ell_t + \beta \, D_{\mathrm{KL}}\big(p \,\|\, p_{\text{prior}}\big),
   \qquad \ell_t := \mathcal{L}\big(C_\psi(s_t)\big).
   }
   $$
   眼熟吗？把 $\ell_t$ 看成负奖励 $-r_t$，这就跟我们在 [优化与强化学习 01 · Bregman 散度、镜像下降与 KL 正则策略优化](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/) 里手推的 KL 正则闭式解完全是同一个公式！用 3 行拉格朗日 KKT 直接推穿：在概率单纯形约束 $\sum_{t=1}^{T_{\max}} p_t = 1$ 下构造拉格朗日函数：
   $$
   \mathcal{L}_{\mathrm{KKT}}(p, \lambda)
   = \sum_{t=1}^{T_{\max}} p_t \ell_t
   + \beta \sum_{t=1}^{T_{\max}} p_t \ln\frac{p_t}{p_{\text{prior}}(t)}
   + \lambda\left(\sum_{t=1}^{T_{\max}} p_t - 1\right).
   $$
   对每个 $p_t$ 求偏导并令其为 $0$：
   $$
   \frac{\partial \mathcal{L}_{\mathrm{KKT}}}{\partial p_t}
   = \ell_t + \beta\left(\ln\frac{p_t}{p_{\text{prior}}(t)} + 1\right) + \lambda = 0
   \implies
   p_t = p_{\text{prior}}(t)\exp\!\left(-\frac{\ell_t}{\beta}\right)\exp\!\left(-1 - \frac{\lambda}{\beta}\right).
   $$
   因为 KL 散度严格凸且上式自动保证 $p_t > 0$（非负约束严格内点满足），由归一化条件 $\sum_t p_t = 1$ 消去常数项 $\exp(-1 - \lambda/\beta) = 1/Z$，立刻得到唯一全局最优的闭式 Gibbs 停机分布：
   $$
   \boxed{
   p_t^* = \frac{p_{\text{prior}}(t)\exp(-\ell_t / \beta)}{\sum_{j=1}^{T_{\max}} p_{\text{prior}}(j)\exp(-\ell_j / \beta)}.
   }
   $$
   - 对简单 token，$\ell_1$ 就已经接近 $0$，多循环也不会再降损失，几何先验自动把概率全压在 $t = 1, 2$ 上；
   - 对难题，每多循环一步 $\ell_t$ 大幅下降，$\exp(-\ell_t/\beta)$ 的增益盖过先验衰减，自动把算力预算拨给更深的循环步！

3. **零训练测试时早停（Convergence Early-Exit）**：
   对于像 Huginn 这样用随机深度训出来的收敛型循环模型，推理期连停机头都不用额外训，直接监控相邻两步的**相对状态变化**或**输出分布 KL 散度**：
   $$
   \frac{\|s_t - s_{t-1}\|_2}{\|s_t\|_2 + \delta} < \epsilon
   \qquad \text{或} \qquad
   D_{\mathrm{KL}}\big(p(y \mid s_t) \,\|\, p(y \mid s_{t-1})\big) < \epsilon_{\mathrm{KL}}.
   $$
   在压缩态下，由 Banach 后验误差界 $\|s_t - s^*\|_2 \le \frac{\gamma}{1-\gamma}\|s_t - s_{t-1}\|_2$，相对变化跌破 $\epsilon$ 就直接给出了距离无限深不动点 $s^*$ 的严格证书。

### 硬核算账：FLOPs、显存带宽与 KV-Cache 对比

最后把系统账本摊开，别被“参数少就一定快”的直觉忽悠了。把上下文定在 $S = 4096$，BF16 精度（每参数 2 字节），采用相同的 GQA 注意力配置（每层每 token 存 K+V 共 $n_{kv}=8, d_h=128 \implies 8 \times 128 \times 2 \times 2\text{B} = 4\text{ KB/层/token}$），对比**大致同等算力（~31–32 GFLOPs）**下的三种架构处理一道难题的开销：

| 指标（单次推理预算 $\approx 32\text{ GFLOPs}$） | 方案 A：大稠密模型（16B, $L=64$, 吐 1 token） | 方案 B：小稠密 + CoT（2B, $L=16$, 吐 8 token） | 方案 C：Looped（2B: 0.5B P/C + 1.5B Core $L_C=4$, 循环 $T=10$, 吐 1 token） |
| :--- | :--- | :--- | :--- |
| **常驻权重显存（BF16）** | **32.0 GB** | **4.0 GB** | **4.0 GB**（省 $8\times$ 静态显存！） |
| **有效串行深度** | 64 层 | $8 \times 16 = 128$ 层（经 17-bit 离散瓶口） | $4 + 40 = 44$ 层（全程 $d$ 维潜空间） |
| **总前向算力（不含二次注意力）** | $32.0\text{ GFLOPs}$ | $8 \times 4.0 = 32.0\text{ GFLOPs}$ | $2(0.5 + 10\times 1.5) = 31.0\text{ GFLOPs}$ |
| **$B=1$ 单请求 HBM 权重读取** | $32.0\text{ GB}$（H100 3.35 TB/s 约 $9.55\text{ ms}$） | $8 \times 4.0 = 32.0\text{ GB}$ | $1.0 + 10\times 3.0 = 31.0\text{ GB}$（未进 SRAM 时与 A 持平！） |
| **KV-Cache 显存（$S=4096$）** | $64 \times 4\text{KB} \times 4096 = \mathbf{1024\text{ MB}}$ | $16 \times 4\text{KB} \times (4096+K)$（若长 CoT $K=4096$ 则涨到 **512 MB**） | 不共享：44 层 = **704 MB**；跨循环共享 KV：仅 $2+4+2=8$ 层 = **128 MB**（省 $8\times$！） |

这张表里有两条特别值钱、论文摘要里经常一笔带过的系统真相：
1. **单 batch（$B=1$）解码并不是免费午餐**：在 H100 上 L2 缓存只有 ~50 MB，存不下 $3.0\text{ GB}$ 的 Core 权重。所以如果只跑 $B = 1$、固定 $T = 10$，Looped 仍然要从 HBM 把 Core 权重读 10 遍（$31\text{ GB}$），单条延迟并不比 16B 稠密快。它真正的系统杀手锏在两处：**一是静态权重显存小了 $8\times$，能塞进大得多的并发批大小 $B$**，把 GPU 从显存带宽受限推到算力打满；**二是按 token 动态停机**——80% 简单词在 $T=2$ 早退（只读 $7\text{ GB}$），只把 $T=20$ 花在 20% 硬核推理 token 上！
2. **自回归解码的 KV-Cache 机制：Per-Loop 独立 vs Shared Last-Step**（对照第 2 节架构图下半部分）：
   在预填充和逐 token 自回归解码时，循环深度给 KV-Cache 引入了一个标准 Transformer 从未见过的**循环维 $T$**，工程上有两条截然不同的内存布局路线：
   - **路线 1：Per-Loop 独立 KV-Cache，张量形状 `[B, T, L_C, n_kv, S, d_h]`**
     每个循环步 $t \in \{1, \dots, T\}$ 为 $L_C$ 个核心层维护独立槽位，总显存随 $T$ 线性膨胀（上表里 $T=10$ 吃掉 **704 MB**）。更棘手的是**动态早退会直接打破跨循环步的因果对齐**：假设 token 1 简单，在 $t = 2$ 早退停机；而后面的 token 4 较难，跑到 $t = 4$ 时需要 attend 前文所有 token 在 $t = 4$ 的 Key/Value——此时 `(t=4, pos=1)` 的槽位根本没算过！如果不重算 token 1，解码引擎就必须做**末态广播 / 补齐（Last-State Broadcast）**：
     ```python
     # token i 在 t_exit 提前退出时，把末步 KV 广播填满剩余循环步 [t_exit .. T-1]
     kv_cache[:, t_exit:T, :, :, pos_i, :] = kv_cache[:, t_exit - 1 : t_exit, :, :, pos_i, :]
     ```
     这既引入了不规则步数的访存碎片，又没省下任何 $T\times$ 缓存容量。
   - **路线 2：Shared / Last-Step 共享 KV-Cache，张量形状 `[B, L_C, n_kv, S, d_h]`**
     把循环维 $T$ 直接消掉：每个历史 token 只把**停机收敛后的末步状态 $s_{T_i}$** 算出的 K/V 写进唯一一份共享槽位，当前 token 在自己的全部循环步 $t = 1 \dots T$ 中都 attend 这同一份历史 KV。收益是立竿见影的——KV-Cache 瞬间缩水 **$T\times$**（从 704 MB 压到 **128 MB**，只有 16B 大稠密的 $1/8$），任意 per-token 动态早退天然对齐，还能直接复用 vLLM / PagedAttention 的标准分页内存池！
   - **代价与缓解（Train–Inference Mismatch）**：共享 KV 藏着一层隐蔽的**训练–推理分布漂移**——并行预训练时，第 $t$ 步循环里的 token $j$ 看到的是前文在**同一循环步 $t$** 的中间态 $s_t^{(<j)}$；而共享 KV 推理时，token $j$ 刚进第 $t = 1$ 步就看到了前文**已经收敛的末态** $s_T^{(<j)}$。工程上的三条缓解手段：（a）靠 Huginn 的随机深度 + 高斯初态逼出强收敛动力学，让历史状态 $s_t \approx s_T$，Huginn 实测直接切到 Last-Step 共享 KV 困惑度几乎无损；（b）若模型呈强非收敛轨道（$s_t$ 随 $t$ 剧烈旋转），改用**滑动循环窗口缓存**（只保留最近 $w$ 步 KV）或做短程的**缓存对齐微调（Cache-Aligned SFT）**，在训练期按一定概率把历史 KV 替换成末步收敛态来消除漂移。

### 生产落地 3 大静默失效清单（3 Ways This Silently Breaks in Production）

真正把 Looped Transformer 或 Coconut 搬进训练/推理集群，最危险的不是直接报错崩溃，而是**loss 照常下降、评测却在关键维度静默翻车**：

1. **漏掉每步输入注入，或贪省事用 `s_0 = e_x` + 固定 $T$ 训练 $\to$ 深度外推静默崩盘**
   - 去掉 `Adapter([s_t; e_x])` 后，严格压缩核心在 32 步内能把正交题目的潜状态距离压到 $1.58 \times 10^{-7}$（彻底失忆）；保留注入但把 `s_0` 设成 `e_x` 且只训固定 $T=32$，模型会学会“卡点翻译”——测试时把 $T$ 从 32 拉到 64 反而掉点。**防线**：坚持随机重尾深度采样（如 $\text{LNP}(32, 0.5)$，确保 P95 覆盖到 67 步）+ 随机高斯初态 `s_0`，并在验证集监控 $T \in \{8, 16, 32, 64\}$ 的单调精炼曲线。
2. **截断窗口 $k$ 设得过小，或循环边界漏写 `.detach()` $\to$ 信用分配失明 / 重尾随机 OOM**
   - 在非收敛算法题或局部收缩因子 $\gamma \approx 0.95$ 的区间里，把截断步数偷懒压到 $k = 1$（1-step JFB）会直接丢掉 $\gamma^1 = 95\%$ 的梯度幅值，导致超过 $k$ 步的中间状态读写学不会；反过来，若 `with torch.no_grad():` 与 Phase 2 之间漏掉显式 `.detach()`（或 Coconut 覆写 `inputs_embeds` 时原地修改报错/误加 `.detach()`），前者会在重尾抽到 P99 步数 $r = 94$ 时突然爆显存 OOM，后者则会让所有 `<thought>` 槽位静默退化成死参数（梯度为 0）。**防线**：单元测试直接断言 `s_cut.grad_fn is None`（Huginn）与 `last_hidden.grad is not None`（Coconut），并为重尾分布设定显式上截断 `r = min(r, r_max)` 控死峰值步耗时。
3. **动态早退叠加 Per-Loop KV 忘了末态广播，或非收敛模型盲开 Shared KV $\to$ 长上下文静默乱码**
   - 在 Per-Loop KV `[B, T, L_C, n_kv, S, d_h]` 下开启 per-token 早退却漏掉 `kv_cache[:, t_exit:T, ...] = kv_last`，后续深循环 token 会 attend 到未初始化或全零的历史槽位，短 prompt 看不出来，一到多轮长上下文就开始吐胡话；而在轨道持续旋转的非收敛模型上硬开 Shared Last-Step KV，则会因训练（同层 $s_t$）与推理（末层 $s_T$）分布错位导致长程连贯性断崖下跌。**防线**：上线前对固定 prompt 逐 token 核对 **Per-Loop（无早退）vs Shared Last-Step（开早退）** 的最大 logit 差与长上下文 PPL 漂移，确认误差在阈值内再放量。

---

## 5．概念自测题

**题一（固定深度 vs 循环迭代解线性方程）：** 考虑 2 维对角线性系统 $A = \mathrm{diag}(4, 1)$，$b = (4, 1)^\top$（精确解 $s^* = (1, 1)^\top$）。现用单组权重共享的残差循环块执行 $s_{t+1} = s_t - \eta(A s_t - b)$，取步长 $\eta = 0.25$，初值 $s_0 = (0, 0)^\top$。
1. 求迭代矩阵 $M = I - \eta A$ 及其谱半径 $\rho(M)$；
2. 手算 $s_1, s_2$ 以及固定深度 $T = 2$ 时的 $\ell_2$ 误差 $\|s_2 - s^*\|_2$；
3. 若想把 $\ell_2$ 误差严格压到 $0.01$ 以下，至少需要循环多少步 $T$？（可用 $\ln 0.01 \approx -4.6052$，$\ln 0.75 \approx -0.2877$。）

**题二（输入注入缺失导致的状态坍缩）：** 考虑 2 维循环核心 $s_{t+1} = W s_t + B e_x$，其中 $W = \mathrm{diag}(0.5, 0.8)$，两个不同输入的编码为 $e_1 = (1, 0)^\top$ 和 $e_2 = (0, 1)^\top$。
1. 如果去掉输入注入（令 $B = 0$，只在初值放入 $s_0 = e_i$），求循环 $T = 10$ 步后两状态之间的欧氏距离 $\|s_{10}^{(1)} - s_{10}^{(2)}\|_2$（可用 $0.5^{10} \approx 0.000977$，$0.8^{10} \approx 0.107374$）；
2. 如果保留输入注入（令 $B = I$），求两个输入对应的不动点 $s^*(e_1)$ 与 $s^*(e_2)$，以及它们之间的欧氏距离。

**题三（隐式微分与截断 BPTT 的 Neumann 误差）：** 考虑一维标量不动点循环 $s_{t+1} = f_\theta(s_t) = 0.6 s_t + \theta x$，其中 $x = 1$，任务损失 $\mathcal{L}(s) = \frac{1}{2}(s - 10)^2$，当前参数 $\theta = 2$。
1. 求不动点 $s^*$，并分别用“代入闭式直接求导”和“DEQ 隐式微分公式”算出精确总导数 $\frac{d\mathcal{L}}{d\theta}\big|_{\theta=2}$；
2. 分别计算在不动点处做 $k = 1$（1-step Phantom Gradient）与 $k = 3$ 步截断 BPTT 得到的梯度估计值，以及它们相对精确梯度的截断相对误差。

**题四（PonderNet KL 正则停机分布手算）：** 某 token 最多允许循环 $T_{\max} = 3$ 步，截断归一化后的几何停机先验为 $p_{\text{prior}} = (0.5, 0.3, 0.2)$。实测第 $1, 2, 3$ 步循环后 Coda 输出的交叉熵损失分别为 $\ell = (2.0, 0.5, 0.4)$，KL 正则系数 $\beta = 0.5$。请用第 4 节的 Gibbs 闭式解手算最优停机分布 $p^*$ 以及期望循环深度 $\mathbb{E}_{p^*}[t]$（可用 $e^{-4} \approx 0.0183$，$e^{-1} \approx 0.3679$，$e^{-0.8} \approx 0.4493$）。

**题五（潜空间循环 vs 显式 CoT 的互补边界）：** 为什么说在 2026 前沿推理系统里，“潜空间循环推理（如 Looped Transformer / Coconut）”和“显式 CoT”不是替代关系而是互补关系？请从（a）单步通道带宽与并行搜索、（b）误差累积与工作内存容量、（c）外部可验证性三个角度给出有定量依据的对比。

### 参考答案与解题过程

#### 题一解答

1. 代入 $\eta = 0.25$ 与 $A = \mathrm{diag}(4, 1)$：
   $$
   M = I - 0.25\,\mathrm{diag}(4, 1) = \mathrm{diag}(1 - 1,\; 1 - 0.25) = \mathrm{diag}(0,\; 0.75).
   $$
   两个特征值为 $0$ 和 $0.75$，故谱半径 $\rho(M) = \mathbf{0.75} < 1$。
2. 更新公式为 $s_{t+1} = M s_t + \eta b = \mathrm{diag}(0, 0.75) s_t + (1, 0.25)^\top$：
   - $s_1 = (1,\; 0.25)^\top$（第一维一步就撞中精确解 $1$！）；
   - $s_2 = (1,\; 0.75 \times 0.25 + 0.25)^\top = (1,\; 0.4375)^\top$；
   - $T = 2$ 时的 $\ell_2$ 误差：$\|s_2 - s^*\|_2 = |0.4375 - 1| = 0.5625 = 0.75^2$。
3. 对任意 $T \ge 1$，第一维误差恒为 $0$，第二维误差精确为 $0.75^T$。要求 $0.75^T < 0.01$，两边取自然对数（注意 $\ln 0.75 < 0$，不等号变向）：
   $$
   T > \frac{\ln 0.01}{\ln 0.75} \approx \frac{-4.6052}{-0.2877} \approx 16.008.
   $$
   验算：$0.75^{16} \approx 0.010023 > 0.01$（差一点点没达标），$0.75^{17} \approx 0.007517 < 0.01$。因此至少需要循环 **$T = 17$** 步。

#### 题二解答

1. 当 $B = 0$ 时，$s_{10}^{(1)} = W^{10} e_1 = (0.5^{10},\; 0)^\top$，$s_{10}^{(2)} = W^{10} e_2 = (0,\; 0.8^{10})^\top$。欧氏距离为：
   $$
   \|s_{10}^{(1)} - s_{10}^{(2)}\|_2 = \sqrt{(0.5^{10})^2 + (0.8^{10})^2} \approx \sqrt{0.000977^2 + 0.107374^2} \approx \mathbf{0.1074}.
   $$
   （原本间距为 $\sqrt{2} \approx 1.414$，只跑 10 步就缩水了超过 $13$ 倍；跑到 $T \to \infty$ 则彻底坍缩为 $0$。）
2. 当 $B = I$ 时，不动点为 $s^*(e) = (I - W)^{-1} e$。因为 $I - W = \mathrm{diag}(0.5, 0.2)$，其逆为 $(I - W)^{-1} = \mathrm{diag}(2, 5)$：
   - $s^*(e_1) = (2, 0)^\top$，$s^*(e_2) = (0, 5)^\top$；
   - 两不动点间欧氏距离为 $\sqrt{2^2 + 5^2} = \sqrt{29} \approx \mathbf{5.385}$，输入信息永久保留且区分度清晰。

#### 题三解答

1. **求不动点与精确总导数**：
   由 $s^* = 0.6 s^* + \theta \implies 0.4 s^* = \theta \implies s^*(\theta) = 2.5\theta$。在 $\theta = 2$ 处，$s^* = \mathbf{5.0}$，末步状态梯度 $g^* = \mathcal{L}'(s^*) = s^* - 10 = \mathbf{-5.0}$。
   - **闭式直接求导**：$\mathcal{L}(s^*(\theta)) = \frac{1}{2}(2.5\theta - 10)^2 \implies \frac{d\mathcal{L}}{d\theta} = 2.5(2.5\theta - 10)$，代入 $\theta = 2$ 得 $2.5 \times (-5) = \mathbf{-12.5}$；
   - **DEQ 隐式微分**：$J_{s^*} = 0.6$，$B_{s^*} = x = 1$，故
     $$
     \frac{d\mathcal{L}}{d\theta} = B_{s^*}(1 - J_{s^*})^{-1} g^* = 1 \cdot \frac{1}{1 - 0.6} \cdot (-5) = 2.5 \times (-5) = \mathbf{-12.5},
     $$
     两边精确相等。
2. **截断 BPTT（Neumann 级数前 $k$ 项）**：
   - **$k = 1$**：$\hat{g}_1 = g^* \cdot 1 = \mathbf{-5.0}$；截断相对误差 $\frac{|-12.5 - (-5.0)|}{|-12.5|} = \frac{7.5}{12.5} = \mathbf{60.0\%}$（恰好等于 $0.6^1$）；
   - **$k = 3$**：$\hat{g}_3 = g^* (1 + 0.6 + 0.6^2) = (-5.0) \times 1.96 = \mathbf{-9.8}$；截断相对误差 $\frac{|-12.5 - (-9.8)|}{|-12.5|} = \frac{2.7}{12.5} = \mathbf{21.6\%}$（恰好等于 $0.6^3$）。

#### 题四解答

先计算各步的 $-\ell_t / \beta$（$\beta = 0.5$）及未归一化权重 $u_t = p_{\text{prior}}(t)\exp(-\ell_t / \beta)$：
- $t = 1$：$-\ell_1/\beta = -4.0$，$u_1 = 0.5 \times e^{-4} \approx 0.5 \times 0.018316 = 0.009158$；
- $t = 2$：$-\ell_2/\beta = -1.0$，$u_2 = 0.3 \times e^{-1} \approx 0.3 \times 0.367879 = 0.110364$；
- $t = 3$：$-\ell_3/\beta = -0.8$，$u_3 = 0.2 \times e^{-0.8} \approx 0.2 \times 0.449329 = 0.089866$。

配分函数 $Z = 0.009158 + 0.110364 + 0.089866 = 0.209388$。归一化得最优停机分布：

$$
p^* \approx \big(\mathbf{0.044},\;\; \mathbf{0.527},\;\; \mathbf{0.429}\big).
$$

期望循环深度为：

$$
\mathbb{E}_{p^*}[t] = 1 \times 0.0437 + 2 \times 0.5271 + 3 \times 0.4292 \approx \mathbf{2.385}.
$$

直觉完全吻合：第 1 步损失 $2.0$ 太差被直接压到 $4.4\%$；第 2 步损失骤降到 $0.5$ 吃下最大概率 $52.7\%$；第 3 步虽然只再降了 $0.1$，但在 $\beta=0.5$ 下依然值得保留 $42.9\%$ 的概率权重。

#### 题五解答

- **（a）通道带宽与并行搜索**：显式 CoT 每步必须坍缩为单个词表 token，通道容量受限于 $\log_2|V| \approx 17\text{ bits/step}$，天然被迫做串行 DFS 分支提交；而潜空间循环在 $d$ 维连续残差流里传输（有效带宽数千 bits/step，宽出数百倍），能用近似正交叠加态同时推进多条候选路径，擅长高并行、局部多跳的“潜空间 BFS”。
- **（b）误差累积与工作内存**：连续叠加态的交叉干扰方差随分支数 $M$ 按 $O(M/d)$ 增长，缺乏离散符号的“网格去噪”机制，且单步工作内存受限于固定维度 $O(d)$；显式 CoT 每输出一个 token 就在 KV-Cache 里追加新的存储槽位，提供 $O(L_{\text{cot}}\cdot d)$ 的可扩展外部纸带，更适合长程多阶段分解。
- **（c）外部可验证性**：离散 token 可以无缝对接编译器、Python 沙箱、形式化证明器等确定性外部验证工具，而连续潜向量对外部工具不可见、难以直接审查。两者结合（token 内深循环 + token 间 CoT/工具）才能同时拿到高并行推理深度与长程可验证性。

---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [下一章 →](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/02-Test-Time-Training%E3%80%81%E5%BF%AB%E6%9D%83%E9%87%8D%E4%B8%8E%E5%9C%A8%E7%BA%BF%E8%AE%B0%E5%BF%86%E6%9E%B6%E6%9E%84/)
