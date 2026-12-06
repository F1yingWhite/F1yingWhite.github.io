---
title: 前沿深度学习 03｜前沿大模型架构、稀疏 MoE 与高效注意力系统
published: 2026-12-05
description: 零跳步拆解前沿大模型的四大系统级数学创新：MLA 低秩 KV 压缩与解耦 RoPE 矩阵吸收、细粒度 MoE 与无辅助损失动态偏置路由、FlashAttention 在线 Softmax 分块与 Prefill/Decode Roofline 瓶颈，以及 MTP 与无损投机采样的精确分布不变性证明。
image: ""
tags:
  - 深度学习
  - 前沿AI
  - 大模型
  - MoE
  - MLA
category: 深度学习
draft: false
slug: 前沿深度学习/03-前沿大模型架构、稀疏-MoE-与高效注意力系统
lang: zh_CN
---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [← 上一章](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/02-Test-Time-Training%E3%80%81%E5%BF%AB%E6%9D%83%E9%87%8D%E4%B8%8E%E5%9C%A8%E7%BA%BF%E8%AE%B0%E5%BF%86%E6%9E%B6%E6%9E%84/) · [下一章 →](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/04-%E5%89%8D%E6%B2%BF%E6%8E%A8%E7%90%86%E3%80%81RLVR-%E4%B8%8E%E6%B5%8B%E8%AF%95%E6%97%B6%E7%AE%97%E5%8A%9B%E6%89%A9%E5%B1%95/)

## 算力每秒跑一千万亿次，为什么大模型吐字还这么慢？

设想你刚把一台顶配 H100 SXM5（80 GB 显存，HBM3 带宽 $3.35\text{ TB/s}$，BF16 峰值算力 $989\text{ TFLOPS}$）上架，准备跑一个 DeepSeek-V3 量级的 671B 参数模型，上下文拉到 128K（$131{,}072$ 个 token）。还没等用户问完第二个问题，三堵物理硬墙就迎面撞了过来：

1. **显存容量墙（KV-Cache 爆炸）**：要是老老实实用标准多头注意力（MHA，$L = 61$ 层、$n_h = 128$ 个头、每头维度 $d_h = 128$、BF16 占 2 字节），光是**一条** 128K 对话的 KV-Cache 就要吃掉 **$488\text{ GiB}$**——6 张 H100 连一个并发用户的缓存都塞不下，更别提放权重了。
2. **显存带宽墙（Decode 阶段 Tensor Core 躺平）**：即便你靠稀疏激活把每个 token 实际用到的参数压到 $37\text{B}$（BF16 权重占 $74\text{ GB}$），单请求吐 1 个 token 时，GPU 要把这 $74\text{ GB}$ 权重从 HBM 搬进芯片算一遍：搬数据花 $74 / 3350 \approx 22.09\text{ ms}$，而真正做 $2 \times 37\text{B} = 74\text{ GFLOPs}$ 乘加在 $989\text{ TFLOPS}$ 算力下只要 **$0.075\text{ ms}$**！超过 **$99.6\%$ 的算力时间全在干等显存搬砖**。
3. **串行吐字墙（逐 token 自回归）**：每多吐 1 个字，都要重新把全模型权重和历史 KV-Cache 再扫一遍 HBM，延迟和输出长度死死线性绑定。

2025—2026 年前沿大模型架构的四大核心突破，根本不是拍脑袋堆出来的工程奇技淫巧，而是拿数学正面拆这三堵墙的精确手术刀：**MLA** 把 KV-Cache 砍掉 98% 以上；**无辅助损失细粒度 MoE** 把总参数和激活算力彻底解耦；**FlashAttention 与 Roofline 混合注意力**把显存读写压到硬件极限；**MTP 与无损投机采样**把串行吐字变成无损并行验收。

今天这一章不跳步，从矩阵乘法结合律一直推到精确分布不变性定理。

---

## 1．MLA（多头潜在注意力）与解耦 RoPE 的矩阵吸收代数

想给 KV-Cache 瘦身，最朴素的办法是 **GQA（Grouped-Query Attention）**：强行让好几个查询头共享同一份 $K, V$。但这招是在拿模型表达力换显存——KV 头数砍得越狠，不同注意力头能记住的键空间越贫瘠。

DeepSeek-V2 / V3 提出的 **MLA（Multi-Head Latent Attention，多头潜在注意力）** 换了一条彻底不同的数学路线：在 [线性代数 09 · 奇异值分解与 PCA](/posts/%E6%95%B0%E5%AD%A6/%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0%E6%95%99%E7%A8%8B/09-%E5%A5%87%E5%BC%82%E5%80%BC%E5%88%86%E8%A7%A3%E4%B8%8E-PCA/) 里我们知道，高维矩阵只要低秩投影到位，就能用极小的潜在向量兜住绝大部分信息。MLA 干脆**不存所有头的 $K$ 和 $V$，只存一个联合低秩压缩向量 $c_t^{KV}$**，推理时靠矩阵乘法结合律把解压矩阵直接“吸收”进 $Q$ 和 $W^O$ 里。

### 先算硬账：MHA vs GQA vs MLA 的 KV-Cache 账本

对单层、单个 token，BF16 精度下（每元素 2 字节）三种注意力需要缓存的元素个数分别是：
- **标准 MHA**（$n_h$ 个独立 KV 头，每头 $d_h$ 维）：$2 n_h d_h$；
- **GQA**（$n_g$ 组 KV 头，每头 $d_h$ 维）：$2 n_g d_h$；
- **MLA**（压缩潜在维度 $d_c$ + 共享旋转位置键维度 $d_h^R$）：$d_c + d_h^R$。

直接代入 DeepSeek-V3 的真实配置：$L = 61$ 层，$n_h = 128$ 头，$d_h = 128$，$d_c = 512$，$d_h^R = 64$，拉满 128K（$S = 131{,}072$）上下文算一遍总账（按 $1\text{ GiB} = 2^{30}\text{ B}$）：

| 架构方案 | 单层单 token 缓存元素数 | 61 层 BF16 单 token 字节数 | 128K 上下文单请求总显存 | 相比 MHA 压缩率 |
| :--- | :---: | :---: | :---: | :---: |
| 标准 MHA（$n_h = 128, d_h = 128$） | $2 \times 128 \times 128 = 32{,}768$ | $3{,}997{,}696\text{ B} \approx 3.81\text{ MiB}$ | **$488.00\text{ GiB}$** | 基准（$100\%$） |
| 常规 GQA-8（$n_g = 8, d_h = 128$） | $2 \times 8 \times 128 = 2{,}048$ | $249{,}856\text{ B} \approx 0.24\text{ MiB}$ | **$30.50\text{ GiB}$** | 节省 $93.75\%$ |
| **MLA（$d_c = 512, d_h^R = 64$）** | $512 + 64 = 576$ | $70{,}272\text{ B} \approx 0.067\text{ MiB}$ | **$8.58\text{ GiB}$** | **节省 $98.24\%$** |

看这组数字的冲击力：同样保留 128 个独立查询头，MLA 的单请求 KV-Cache 只要 **$8.58\text{ GiB}$**，比同等头数的 MHA 足足砍掉了 **$98.24\%$**（哪怕拿常规 $d_{\text{model}} = 7168$、$2 d_{\text{model}} = 14{,}336$ 元素的标准 MHA 来比，MLA 也省了 **$95.98\%$**）；甚至比只有 8 组 KV 头的 GQA-8 还再省 **$71.88\%$**！而且在表达能力上，每个头都有自己专属的升维解压矩阵，实测困惑度反而胜过同规模 MHA。

### 低秩联合压缩与矩阵吸收代数（Matrix Absorption）

先暂时忘掉位置编码（RoPE），看 MLA 的纯内容分支是怎么运作的。设第 $t$ 个 token 的隐藏状态为 $h_t \in \mathbb{R}^{d_{\text{model}}}$：

1. **联合低秩下投影**：用一个共享矩阵 $W^{DKV} \in \mathbb{R}^{d_c \times d_{\text{model}}}$ 把 $h_t$ 压进 $d_c$ 维潜在空间（训练时也顺手把 $Q$ 压成 $c_t^Q = W^{DQ} h_t \in \mathbb{R}^{d_c'}$ 以省激活显存）：
   $$
   c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}, \qquad c_t^Q = W^{DQ} h_t \in \mathbb{R}^{d_c'}.
   $$
2. **训练时的多头解压视角**：对第 $i$ 个注意力头（$i = 1, \dots, n_h$），用各自独立的上投影矩阵 $W_i^{UK}, W_i^{UV} \in \mathbb{R}^{d_h \times d_c}$ 和 $W_i^{UQ} \in \mathbb{R}^{d_h \times d_c'}$ 恢复出全维度向量：
   $$
   q_{t,i}^C = W_i^{UQ} c_t^Q, \qquad k_{j,i}^C = W_i^{UK} c_j^{KV}, \qquad v_{j,i}^C = W_i^{UV} c_j^{KV}.
   $$

如果推理时傻傻地对历史上每一个 $j \in \{1,\dots,t\}$ 都算一遍 $k_{j,i}^C = W_i^{UK} c_j^{KV}$ 再存下来，那显存一点没省；如果不存而每步临时重算，计算量又会爆炸。**矩阵吸收代数（Matrix Absorption）** 只用了线性代数里最基本的一条律——**矩阵乘法结合律**——就把两头全救了：

**第一步：把 $W_i^{UK}$ 吸收到 Query 侧。** 写出第 $t$ 个查询和第 $j$ 个历史键的内容内积：

$$
(q_{t,i}^C)^\top k_{j,i}^C
= (q_{t,i}^C)^\top \big(W_i^{UK} c_j^{KV}\big)
= \Big((W_i^{UK})^\top q_{t,i}^C\Big)^\top c_j^{KV}
= (\tilde{q}_{t,i}^C)^\top c_j^{KV},
$$

其中 $\tilde{q}_{t,i}^C \triangleq (W_i^{UK})^\top W_i^{UQ} c_t^Q \in \mathbb{R}^{d_c}$。注意看下标：$W_i^{UK}$ 和 $W_i^{UQ}$ 都只乘在**当前单个新 token $t$** 身上，乘完得到一个 $d_c$ 维的等效查询 $\tilde{q}_{t,i}^C$，直接和缓存里所有历史 $c_j^{KV}$ 做点积！历史键矩阵 $K$ 从头到尾根本不需要被解压、也不需要占一字节显存。

**第二步：把 $W_i^{UV}$ 吸收到输出投影 $W^O$ 侧。** 设第 $i$ 个头算出的归一化注意力权重为 $a_{t,j,i} \in [0, 1]$，先把加权求和写开，把与历史位置 $j$ 无关的 $W_i^{UV}$ 提到求和号外面：

$$
o_{t,i} = \sum_{j=1}^t a_{t,j,i}\, v_{j,i}^C
= \sum_{j=1}^t a_{t,j,i}\, \big(W_i^{UV} c_j^{KV}\big)
= W_i^{UV} \underbrace{\left(\sum_{j=1}^t a_{t,j,i}\, c_j^{KV}\right)}_{u_{t,i} \in \mathbb{R}^{d_c}}.
$$

最后把所有头的输出拼接后乘以总输出矩阵 $W^O = \big[W_1^O,\, \dots,\, W_{n_h}^O\big]$（其中 $W_i^O \in \mathbb{R}^{d_{\text{model}} \times d_h}$）：

$$
\boxed{
u_t^{\text{out}} = \sum_{i=1}^{n_h} W_i^O o_{t,i}
= \sum_{i=1}^{n_h} \underbrace{\big(W_i^O W_i^{UV}\big)}_{\tilde{W}_i^O \in \mathbb{R}^{d_{\text{model}} \times d_c}} \left(\sum_{j=1}^t a_{t,j,i}\, c_j^{KV}\right).
}
$$

两步吸收一气呵成！推理时我们在 $d_c = 512$ 维潜在空间里直接用 $\tilde{q}_{t,i}^C$ 查 $c_j^{KV}$、直接对 $c_j^{KV}$ 加权求和得到 $u_{t,i}$，最后乘进预融合好的 $\tilde{W}_i^O = W_i^O W_i^{UV}$。**在硬件视角下，整个 MLA 的 KV-Cache 退化成了只有 1 个头的 $d_c$ 维 MQA；但在数学等价性上，它和拥有 128 套独立 $(K_i, V_i)$ 的多头注意力分毫不差！**

### 为什么朴素 RoPE 会当场砸碎矩阵吸收？

高兴太早了——现代大模型都用 **RoPE（旋转位置编码）**。如果直接把位置 $t$ 和 $j$ 对应的分块正交旋转矩阵 $R_t, R_j \in \mathbb{R}^{d_h \times d_h}$（满足 $R_t^\top R_j = R_{j-t}$）硬套在 $q_{t,i}^C$ 和 $k_{j,i}^C$ 上，内积立刻变成：

$$
\big(R_t q_{t,i}^C\big)^\top \big(R_j k_{j,i}^C\big)
= (c_t^Q)^\top (W_i^{UQ})^\top \underbrace{R_t^\top R_j}_{R_{j-t}} W_i^{UK} c_j^{KV}.
$$

**灾难就藏在中间那个 $R_{j-t}$ 里！**

1. **它依赖历史位置 $j$**：$R_{j-t}$ 卡死在 $(W_i^{UQ})^\top$ 和 $W_i^{UK}$ 正中间，把两个本该提前相乘的常数权重矩阵硬生生劈成两半；
2. **旋转矩阵和一般权重矩阵不交换**：哪怕你想把 $R_{j-t}$ 挪过 $W_i^{UK}$ 凑成 $(W_i^{UQ})^\top W_i^{UK} R_{j-t}$，线性代数直接给你亮红灯。

**手算一个 $2\times 2$ 反例：** 取旋转角 $\theta = \frac{\pi}{2}$ 的旋转矩阵 $R_{\pi/2}$ 和最简单的非各向同性权重 $W = \mathrm{diag}(2, 1)$：

$$
R_{\pi/2} W = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}\begin{pmatrix} 2 & 0 \\ 0 & 1 \end{pmatrix} = \begin{pmatrix} 0 & -1 \\ 2 & 0 \end{pmatrix},
\qquad
W R_{\pi/2} = \begin{pmatrix} 2 & 0 \\ 0 & 1 \end{pmatrix}\begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix} = \begin{pmatrix} 0 & -2 \\ 1 & 0 \end{pmatrix}.
$$

$R_{\pi/2} W \ne W R_{\pi/2}$！只要 $W_i^{UK}$ 不是单位阵的常数倍，你就绝对无法把 $R_{j-t}$ 从中间抽出来。这意味着每生成一个新 token $t$，对历史上全部 $t$ 个旧 token，你都必须重新算一遍 $W_i^{UK} c_j^{KV}$ 再旋转——矩阵吸收彻底失效，推理算力直接退化回灾难级别。

### 解耦 RoPE（Decoupled RoPE）：拆成两条互不干扰的轨道

既然问题出在“内容投影和位置旋转混在同一套维度里”，DeepSeek-V2 / V3 干脆把每个头的 Query 和 Key 硬劈成两段拼接——**一段纯管语义内容（不加 RoPE，全盘吸收），一段纯管相对位置（加 RoPE，所有头共享 Key）**：

$$
q_{t,i} = \big[\, q_{t,i}^C;\; q_{t,i}^R \,\big] \in \mathbb{R}^{d_h + d_h^R},
\qquad
k_{j,i} = \big[\, k_{j,i}^C;\; k_j^R \,\big] \in \mathbb{R}^{d_h + d_h^R},
$$

其中位置子空间只有很小的维度 $d_h^R = 64$，且键向量 $k_j^R$ **跨全部 $n_h$ 个头共享**：

$$
q_{t,i}^R = R_t W_i^{QR} c_t^Q \in \mathbb{R}^{d_h^R},
\qquad
k_j^R = R_j W^{KR} h_j \in \mathbb{R}^{d_h^R}.
$$

拼接向量的内积自动拆成两项干净的和：

$$
\boxed{
q_{t,i}^\top k_{j,i}
= \underbrace{\big((W_i^{UK})^\top W_i^{UQ} c_t^Q\big)^\top c_j^{KV}}_{\text{内容通道：矩阵吸收，只读 } c_j^{KV}}
+ \underbrace{\big(R_t W_i^{QR} c_t^Q\big)^\top k_j^R}_{\text{位置通道：直接读共享旋转键 } k_j^R}.
}
$$

整个 KV-Cache 只需把历史每个 token 的压缩潜在向量和共享旋转键拼起来存一份：$\big[c_j^{KV};\, k_j^R\big] \in \mathbb{R}^{d_c + d_h^R}$（共 $512 + 64 = 576$ 维）。注意 DeepSeek-V3 在缓存 $c_j^{KV}$ 和上投影 $c_t^Q$ 之前，会分别过一层低秩 RMSNorm（即 $c_j^{KV} = \mathrm{RMSNorm}(W^{DKV} h_j)$、$c_t^Q = \mathrm{RMSNorm}(W^{DQ} h_t)$），以稳定压缩潜空间的数值尺度。既保住了完整 RoPE 相对位置建模能力，又一分不差地保住了内容通道的矩阵吸收！

### 解耦 RoPE 的精确缩放系数、YaRN 温度补偿与 Prefill/Decode 算力临界点

写生产级 MLA 推理核时，还有两道极易踩坑的代数细节：

1. **注意力缩放因子必须是 $\frac{1}{\sqrt{d_h^{\text{nope}} + d_h^{\text{rope}}}}$，外加 YaRN $m_{\text{scale}}^2$**：
   由于拼接后的有效查询/键维度是 $d_h^{\text{nope}} + d_h^{\text{rope}} = 128 + 64 = 192$（而不是常见的 $128$！），基础缩放系数为：
   $$
   s_{\text{base}} = \frac{1}{\sqrt{d_h^{\text{nope}} + d_h^{\text{rope}}}} = \frac{1}{\sqrt{192}} \approx \mathbf{0.072169}.
   $$
   如果惯性写成 $1/\sqrt{128} \approx 0.088388$，所有 logits 会被系统性放大 $+22.5\%$，长上下文下直接引发 Softmax 分布过度尖锐。此外，DeepSeek-V3 用 **YaRN** 将原始 4K 窗口外推 $s = 40$ 倍至 128K—160K 时，会在注意力温度上叠加对数补偿因子（`mscale_all_dim = 1.0`）：
   $$
   m_{\text{scale}} = 0.1 \cdot m_{\text{all}} \cdot \ln s + 1 = 0.1 \ln 40 + 1 \approx \mathbf{1.368888},
   \qquad
   s_{\text{YaRN}} = \frac{m_{\text{scale}}^2}{\sqrt{192}} \approx \frac{1.873854}{13.856406} \approx \mathbf{0.135234}.
   $$
   （乘以 $m_{\text{scale}}^2$ 等价于同时给 $q$ 和 $k$ 各乘一个 $m_{\text{scale}}$，在算子实现里直接折进 `softmax_scale` 常数即可。）

2. **为什么 Prefill 必须走“解压模式”，Decode 才走“矩阵吸收模式”？（FLOPs 临界点严格推导）**：
   直觉上大家总以为“矩阵吸收永远更快”，但算一遍精确 FLOPs 就会发现大错特错！设当前查询序列长度为 $S_q$、历史 KV 长度为 $S_{kv}$，记 DeepSeek-V3 的真实维度 $d = 7168, n_h = 128, d_c = 512, d_c' = 1536, d_h^{\text{nope}} = 128, d_h^{\text{rope}} = 64, d_v = 128$。剥离两路完全相同的公共项（$W^{DQ}, W^{DKV}, W^{UQ}$, RoPE 分支与 $W^O$），只比较核心差异项：
   - **解压模式（Materialized）**：把所有 $S_{kv}$ 个潜向量显式解压成 $K^C, V^C$，再在 $128$ 维上做注意力：
     $$
     \text{FLOPs}_{\text{mat}} = \underbrace{2 S_{kv} n_h (d_h^{\text{nope}} + d_v) d_c}_{\text{解压 } K^C, V^C} + \underbrace{2 S_q S_{kv} n_h (d_h^{\text{nope}} + d_v)}_{\text{128 维 } Q^C(K^C)^\top \text{ 与 } PV^C}.
     $$
   - **吸收模式（Absorbed，采用因子化乘法）**：先把 $W^{UK}$ 乘在 $S_q$ 个查询上得到 $\tilde{q}^C \in \mathbb{R}^{512}$，直接在 $d_c = 512$ 维上算 $QK^\top$ 和 $PC^{KV}$，最后把 $W^{UV}$ 乘在 $S_q$ 个输出上还原回 $128$ 维：
     $$
     \text{FLOPs}_{\text{abs}} = \underbrace{2 S_q n_h (d_h^{\text{nope}} + d_v) d_c}_{\text{吸收 } W^{UK}, W^{UV}} + \underbrace{2 S_q S_{kv} n_h (2 d_c)}_{\text{512 维 } \tilde{Q}^C(C^{KV})^\top \text{ 与 } PC^{KV}}.
     $$
   注意核心矛盾：吸收模式把内容注意力的内积维度从 $128$ 拉大到了 **$d_c = 512$（整整 $4\times$！）**。令 $\text{FLOPs}_{\text{abs}} = \text{FLOPs}_{\text{mat}}$，两边同除 $2 n_h$，解出精确的**算力临界点**：
   $$
   \boxed{
   \frac{1}{S_q} - \frac{1}{S_{kv}}
   = \frac{2 d_c - d_h^{\text{nope}} - d_v}{(d_h^{\text{nope}} + d_v)\, d_c}
   = \frac{1024 - 256}{256 \times 512}
   = \frac{3}{512}
   \implies
   S_q^* = \frac{512/3}{1 + \dfrac{512}{3 S_{kv}}} \le \mathbf{170.67}.
   }
   $$
   代入 DeepSeek-V3 单层真实工况一览胜负：

   | 工况（单层、单请求） | $(S_q, S_{kv})$ | 解压模式 FLOPs | 吸收模式 FLOPs | 吸收 / 解压比值 | 生产引擎路由策略 |
   | :--- | :---: | :---: | :---: | :---: | :--- |
   | **Prefill 4K** | $(4096, 4096)$ | $1.237\text{ TFLOPs}$ | $4.535\text{ TFLOPs}$ | **$3.67\times$（更慢）** | 必选 **解压模式**（内容注意力省 $4\times$） |
   | **Prefill 32K** | $(32768, 32768)$ | $71.47\text{ TFLOPs}$ | $282.57\text{ TFLOPs}$ | **$3.95\times$（更慢）** | 必选 **解压模式** |
   | Chunked Prefill 512 @ 32K | $(512, 32768)$ | $2.199\text{ TFLOPs}$ | $4.415\text{ TFLOPs}$ | **$2.01\times$（更慢）** | $S_q = 512 > 171$，走 **解压模式** |
   | 投机验证（$\gamma=4$ @ 128K） | $(5, 131072)$ | $4441.0\text{ GFLOPs}$ | $172.0\text{ GFLOPs}$ | **$0.039\times$（省 $25.8\times$）** | $S_q = 5 \ll 171$，走 **吸收模式** |
   | **单步 Decode 128K** | $(1, 131072)$ | $4406.6\text{ GFLOPs}$ | **$34.39\text{ GFLOPs}$** | **$0.008\times$（省 $128\times$）** | 必选 **吸收模式**（且 KV 读少 $56.9\times$） |

3. **工程细节：为什么不能提前把 $W_i^{UK\top}W_i^{UQ}$ 或 $W_i^O W_i^{UV}$ 真的乘成一个大矩阵？**
   数学上写 $\tilde{W}_i^O = W_i^O W_i^{UV}$ 极其优雅，但代入维度算一遍参数量就会吓一跳：
   - 预乘 $(W_i^{UK})^\top W_i^{UQ} \in \mathbb{R}^{512 \times 1536}$ 在 128 个头上占 $100.66\text{M}$ 参数，而保持因子化依次乘 $W_i^{UQ} \in \mathbb{R}^{128 \times 1536}$ 与 $(W_i^{UK})^\top \in \mathbb{R}^{512 \times 128}$ 仅占 $33.55\text{M}$——**预乘反而让权重显存与乘加量膨胀 $3.00\times$！**
   - 同理，预乘 $W_i^O W_i^{UV} \in \mathbb{R}^{7168 \times 512}$ 占 $469.76\text{M}$ 参数，而因子化依次乘 $W_i^{UV} \in \mathbb{R}^{128 \times 512}$ 与 $W_i^O \in \mathbb{R}^{7168 \times 128}$ 仅占 $125.83\text{M}$——**预乘膨胀 $3.73\times$！**
   因此 SGLang / vLLM / FlashMLA 的标准做法是**保持低秩瓶颈因子化**：吸收解码时只用两次轻量的分头 `bmm/einsum` 完成 `q_nope @ W_UK` 与 `u @ W_UV`，既完全消除了与 $S_{kv}$ 成正比的 KV 解压，又不让权重显存膨胀。

![DeepSeek-V3 MLA 的 Prefill 解压模式与 Decode 矩阵吸收模式张量形状流及算力临界点对比](/notes-assets/3a784f80b671e41ab6fe106f.svg)

### DeepSeek-V3 MLA 生产级双路径实现（Prefill vs 吸收 Decode 完整形状追踪）

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepSeekV3MLA(nn.Module):
    """DeepSeek-V3 真实维度: d=7168, n_h=128, d_c=512, d_c'=1536, d_nope=128, d_rope=64, d_v=128"""
    def __init__(self, d=7168, n_h=128, d_c=512, d_cq=1536, d_nope=128, d_rope=64, d_v=128, yarn_factor=40.0):
        super().__init__()
        self.n_h, self.d_c, self.d_nope, self.d_rope, self.d_v = n_h, d_c, d_nope, d_rope, d_v
        # 低秩压缩 + RMSNorm
        self.w_dq = nn.Linear(d, d_cq, bias=False)
        self.q_norm = nn.RMSNorm(d_cq)
        self.w_dkv_kr = nn.Linear(d, d_c + d_rope, bias=False)  # 融合下投影 [c_kv; k_r_raw]
        self.kv_norm = nn.RMSNorm(d_c)

        # 上投影（按头拆开视图便于吸收 bmm）
        self.w_uq_qr = nn.Linear(d_cq, n_h * (d_nope + d_rope), bias=False)
        self.w_uk_uv = nn.Linear(d_c, n_h * (d_nope + d_v), bias=False)
        self.w_o = nn.Linear(n_h * d_v, d, bias=False)

        # 精确缩放: m^2 / sqrt(128 + 64)
        mscale = 0.1 * math.log(yarn_factor) + 1.0 if yarn_factor > 1.0 else 1.0
        self.softmax_scale = (mscale ** 2) / math.sqrt(d_nope + d_rope)  # ~0.135234 (s=40)

    def _project_and_cache(self, h, kv_cache, pos_ids):
        # h: [B, S_q, 7168]
        B, S_q, _ = h.shape
        c_q = self.q_norm(self.w_dq(h))                                   # [B, S_q, 1536]
        kv_raw = self.w_dkv_kr(h)                                         # [B, S_q, 576]
        c_kv_new = self.kv_norm(kv_raw[..., :self.d_c])                   # [B, S_q, 512]
        k_r_new = apply_rope(kv_raw[..., self.d_c:], pos_ids)             # [B, S_q, 64]
        # 仅将 576 维 [c_kv; k_r] 写入 HBM KV-Cache
        c_kv, k_r = kv_cache.append_and_get(c_kv_new, k_r_new)            # [B, S_kv, 512], [B, S_kv, 64]

        q_all = self.w_uq_qr(c_q).view(B, S_q, self.n_h, self.d_nope + self.d_rope)
        q_nope, q_r = q_all.split([self.d_nope, self.d_rope], dim=-1)     # [B, S_q, 128, 128], [B, S_q, 128, 64]
        q_r = apply_rope(q_r, pos_ids)                                    # [B, S_q, 128, 64]
        return q_nope, q_r, c_kv, k_r

    def forward_prefill(self, h, kv_cache, pos_ids):
        """S_q > 171 时走解压模式：在 192/128 维跑标准 FlashAttention，省 3.7x-4x FLOPs"""
        B, S_q, _ = h.shape
        q_nope, q_r, c_kv, k_r = self._project_and_cache(h, kv_cache, pos_ids)
        S_kv = c_kv.shape[1]

        # 显式解压历史 K^C, V^C
        kv_up = self.w_uk_uv(c_kv).view(B, S_kv, self.n_h, self.d_nope + self.d_v)
        k_nope, v_c = kv_up.split([self.d_nope, self.d_v], dim=-1)        # 各 [B, S_kv, 128, 128]
        k_r_exp = k_r.unsqueeze(2).expand(B, S_kv, self.n_h, self.d_rope) # 共享 RoPE 键广播至 128 头

        Q = torch.cat([q_nope, q_r], dim=-1).transpose(1, 2)              # [B, 128, S_q, 192]
        K = torch.cat([k_nope, k_r_exp], dim=-1).transpose(1, 2)          # [B, 128, S_kv, 192]
        V = v_c.transpose(1, 2)                                           # [B, 128, S_kv, 128]

        O = F.scaled_dot_product_attention(Q, K, V, is_causal=True, scale=self.softmax_scale)
        return self.w_o(O.transpose(1, 2).reshape(B, S_q, self.n_h * self.d_v))  # [B, S_q, 7168]

    def forward_decode_absorbed(self, h, kv_cache, pos_ids):
        """S_q <= 171（Decode / 投机验证）走矩阵吸收：零 KV 解压，直接读 576 维缓存"""
        B, S_q, _ = h.shape
        q_nope, q_r, c_kv, k_r = self._project_and_cache(h, kv_cache, pos_ids)

        # 按头切出 W_UK: [128, 128, 512] 和 W_UV: [128, 128, 512]
        w_uk_uv = self.w_uk_uv.weight.view(self.n_h, self.d_nope + self.d_v, self.d_c)
        w_uk, w_uv = w_uk_uv.split([self.d_nope, self.d_v], dim=1)

        # 1) 因子化吸收 W_UK 到 Q 侧（避免预乘 W_UK^T W_UQ 膨胀 3x）
        q_abs = torch.einsum("bqhd,hdc->bhqc", q_nope, w_uk)              # [B, 128, S_q, 512]
        q_r_t = q_r.transpose(1, 2)                                       # [B, 128, S_q, 64]

        # 2) 在 576 维潜在空间做 MQA 注意力（128 个 Q 头共享 1 份 [c_kv; k_r]）
        scores = (torch.einsum("bhqc,bsc->bhqs", q_abs, c_kv)
                + torch.einsum("bhqr,bsr->bhqs", q_r_t, k_r)) * self.softmax_scale  # [B, 128, S_q, S_kv]
        if S_q > 1:  # 投机验证多步并验时施加因果掩码
            scores = apply_causal_mask(scores)
        attn = F.softmax(scores.float(), dim=-1).to(c_kv.dtype)           # [B, 128, S_q, S_kv]
        u = torch.einsum("bhqs,bsc->bhqc", attn, c_kv)                    # [B, 128, S_q, 512]

        # 3) 因子化还原 V 再过 W_O（避免预乘 W_O W_UV 膨胀 3.73x）
        o = torch.einsum("bhqc,hvc->bqhv", u, w_uv)                       # [B, S_q, 128, 128]
        return self.w_o(o.reshape(B, S_q, self.n_h * self.d_v))           # [B, S_q, 7168]
```

---

## 2．细粒度稀疏 MoE 与无辅助损失动态偏置路由

搞定了注意力层的显存墙，再看 FFN（前馈网络）的参数墙。Dense 模型每把总参数量翻 10 倍，单 token 的训练和推理 FLOPs 也要跟着翻 10 倍；**稀疏 MoE（Mixture of Experts）** 把 FFN 拆成 $E$ 个专家，每个 token 只挑得分最高的 $K$ 个激活，从而把**知识容量（$N_{\text{total}}$）**与**单步算力（$N_{\text{active}}$）**拆开。

### 为什么前沿架构全在转向“细粒度专家 + 共享专家”？

早期 MoE（如 Mixtral 8x7B）走的是粗粒度路线：$E = 8$ 个大专家，每次选 $K = 2$ 个，每个 token 只有 $\binom{8}{2} = \mathbf{28}$ 种专家组合。这会带来两个毛病：一是不同专家被迫重复记住大量通用语法常识（知识冗余）；二是专业分工太粗，很难精细区分“Python 异步代码”和“C++ 模板元编程”。

DeepSeek-V3 走的是**细粒度 + 共享专家（Fine-Grained + Shared Expert）**路线：把同样大的激活算力切碎成 $E = 256$ 个小路由专家、每次选 $K = 8$ 个，外加 $1$ 个永远激活的**共享专家（Shared Expert）**。算一下组合数：

$$
\binom{8}{2} = 28 \qquad \text{vs.} \qquad \binom{256}{8} = 409{,}663{,}695{,}276{,}000 \approx \mathbf{4.10 \times 10^{14}}!
$$

组合特化空间瞬间暴涨 13 个数量级，而总参数 $N_{\text{total}} = 671\text{B}$ 里每个 token 只激活 $N_{\text{active}} = 37\text{B}$（约 $5.5\%$）。共享专家专门把“的、了、括号配对、常见句式”这类通用知识全部兜底，解放出来的 256 个路由专家就能专心长成高度细分的领域专家。

### 经典辅助负载均衡损失的数学推导与“梯度内耗”

稀疏 MoE 最大的噩梦叫**路由坍缩（Routing Collapse）**：训练初期哪几个专家碰巧多吃了几个 token、梯度更新得快了一点，它们的表示就变好一点，路由器就更爱把 token 塞给它们——正反馈一路滚雪球，最后 90% 的 token 挤爆 2 个专家，剩下 254 个专家彻底饿死，并行计算全部卡在最忙的那张卡上。

为了强迫负载均衡，从 GShard / Switch Transformer 开始的标准做法是加一项**负载均衡辅助损失（Auxiliary Load-Balancing Loss）**。设一个 batch 有 $T$ 个 token，对第 $i$ 个专家定义：
- **实际分配比例** $f_i = \frac{1}{K T} \sum_{t=1}^T \mathbb{1}\{i \in \mathrm{TopK}(t)\}$（满足 $\sum_{i=1}^E f_i = 1$）；
- **平均路由概率** $P_i = \frac{1}{T} \sum_{t=1}^T s_{i,t}$（其中 $\sum_{i=1}^E s_{i,t} = 1$，故 $\sum_{i=1}^E P_i = 1$）。

辅助损失写成两者的内积乘以 $E$：

$$
\boxed{
\mathcal{L}_{\text{aux}} = \alpha E \sum_{i=1}^E f_i P_i.
}
$$

**为什么最小化它能逼近均匀分配？两行证明下界 $\sum_{i=1}^E f_i P_i \ge \frac{1}{E}$：**

1. **理想光滑情形（$f_i = P_i$）**：套用 Cauchy–Schwarz 不等式（或对凸函数 $u \mapsto u^2$ 用 Jensen 不等式）：
   $$
   1 = \left(\sum_{i=1}^E P_i \cdot 1\right)^2 \le \left(\sum_{i=1}^E P_i^2\right)\left(\sum_{i=1}^E 1^2\right) = E \sum_{i=1}^E P_i^2
   \implies
   \sum_{i=1}^E P_i^2 \ge \frac{1}{E},
   $$
   当且仅当 $P_1 = \cdots = P_E = \frac{1}{E}$ 时取等号，此时 $E \sum_{i=1}^E P_i^2 = 1$。
2. **真实离散 Top-$K$ 情形（$f_i \ne P_i$）**：由于 Top-$K$ 总是把路由分更高的专家选出来，向量 $(f_1,\dots,f_E)$ 与 $(P_1,\dots,P_E)$ 呈**同序正相关（comonotonic）**。由 **Chebyshev 求和不等式**，任意两组同序排列的实数满足
   $$
   \sum_{i=1}^E f_i P_i \ge \frac{1}{E}\left(\sum_{i=1}^E f_i\right)\left(\sum_{i=1}^E P_i\right) = \frac{1}{E},
   $$
   同样只在所有专家均匀受宠（$f_i \equiv 1/E$ 或 $P_i \equiv 1/E$）时达到最小下界 $1/E$！

**手算一个小例子：** 4 个专家（$E=4$）出现轻度倾斜，$f = (0.64, 0.12, 0.12, 0.12)$，$P = (0.55, 0.15, 0.15, 0.15)$。直接算点积：

$$
\sum_{i=1}^4 f_i P_i = 0.64 \times 0.55 + 3 \times (0.12 \times 0.15) = 0.352 + 0.054 = 0.406,
\qquad
E \sum_{i=1}^4 f_i P_i = 4 \times 0.406 = \mathbf{1.624} > 1.
$$

**问题出在反向传播的梯度上！** 因为 $f_i$ 是不可微的阶跃计数（梯度为 0，只能当成常数权重），总损失对路由器参数 $\theta$ 的梯度变成：

$$
\nabla_\theta \mathcal{L}_{\text{total}} = \nabla_\theta \mathcal{L}_{\text{LM}} + \alpha E \sum_{i=1}^E f_i \nabla_\theta P_i.
$$

看这第二项干了什么好事：因为专家 1 目前比较忙（$f_1 = 0.64$ 远大于 $0.12$），辅助梯度会**不分青红皂白地给 batch 里每一个 token 施加一股向下的拉力**，强迫所有 token 压低对专家 1 的打分 $s_{1,t}$——哪怕某个 token 是极难的微积分符号、专家 1 是全网唯一懂微积分的专家，语言建模梯度 $\nabla_\theta \mathcal{L}_{\text{LM}}$ 拼命想把它送给专家 1，辅助梯度却死活把它往外推！于是超参 $\alpha$ 陷入死胡同：$\alpha$ 太小就坍缩，$\alpha$ 太大模型困惑度明显掉点。

### 无辅助损失动态偏置路由：藏在偏置里的原对偶拉格朗日乘子

DeepSeek-V3 给出的 **Auxiliary-Loss-Free Load Balancing（无辅助损失负载均衡）** 看上去只有三行极其简单的代码，却精准切中了最优化理论的要害。对第 $t$ 个 token 和第 $i$ 个专家，设无偏亲和度打分为 $s_{i,t} = \sigma(u_t^\top e_i)$（DeepSeek-V3 用 Sigmoid 替代 Softmax 让各专家打分独立）：

1. **选谁干活（Routing）看带偏置的分数**：给每个专家配一个动态标量偏置 $b_i$，仅用于决定 Top-$K$ 名单：
   $$
   s'_{i,t} = s_{i,t} + b_i, \qquad \mathcal{S}_t = \mathrm{TopK}\big(\{s'_{i,t}\}_{i=1}^E,\, K\big).
   $$
2. **干活加权（Gating）只用无偏原分**：真正用来加权融合专家输出的门控权重，**绝对不带 $b_i$**：
   $$
   g_{i,t} = \begin{cases} \dfrac{s_{i,t}}{\sum_{j \in \mathcal{S}_t} s_{j,t}}, & i \in \mathcal{S}_t, \\ 0, & i \notin \mathcal{S}_t. \end{cases}
   $$
3. **每步结束后，直接按负载误差改 $b_i$（完全不进反向传播！）**：记本步专家 $i$ 接到的 token 数为 $c_i$，理想均匀负载为 $\bar{c} = \frac{KT}{E}$，用固定小步长 $\gamma$（如 $10^{-3}$）更新：
   $$
   \boxed{
   b_i \leftarrow b_i + \gamma \cdot \mathrm{sign}(\bar{c} - c_i).
   }
   $$

先别把它当成启发式小技巧——**现在零跳步证明：$b_i$ 本质上是负载均衡约束的拉格朗日对偶乘子，而上面这条更新律正是对偶次梯度上升！**（相关约束优化基础可对照 [微积分 09 · 约束优化与向量分析](/posts/%E6%95%B0%E5%AD%A6/%E5%BE%AE%E7%A7%AF%E5%88%86/09-%E7%BA%A6%E6%9D%9F%E4%BC%98%E5%8C%96%E4%B8%8E%E5%90%91%E9%87%8F%E5%88%86%E6%9E%90/)。）

**第 1 步（写出带容量约束的原问题）：** 记路由分配变量 $x_{i,t} \in \{0, 1\}$，可行域 $\mathcal{X} = \big\{x \in \{0,1\}^{E \times T} : \sum_{i=1}^E x_{i,t} = K,\; \forall t\big\}$。我们想在满足**每个专家恰好分到 $\bar{c}$ 个 token** 的硬约束下，最大化全 batch 的总亲和度（等价于最小化负亲和度）：

$$
\min_{x \in \mathcal{X}} \; -\sum_{t=1}^T \sum_{i=1}^E s_{i,t} x_{i,t}
\qquad \text{s.t.} \qquad
c_i(x) \triangleq \sum_{t=1}^T x_{i,t} = \bar{c}, \quad \forall i = 1, \dots, E.
$$

**第 2 步（引入对偶变量 $b_i$ 写拉格朗日函数）：** 给每条等式约束 $\bar{c} - \sum_{t=1}^T x_{i,t} = 0$ 乘上拉格朗日乘子 $b_i \in \mathbb{R}$：

$$
\mathcal{L}(x, b)
= -\sum_{t=1}^T \sum_{i=1}^E s_{i,t} x_{i,t} + \sum_{i=1}^E b_i\left(\bar{c} - \sum_{t=1}^T x_{i,t}\right)
= -\sum_{t=1}^T \sum_{i=1}^E (s_{i,t} + b_i) x_{i,t} + \sum_{i=1}^E b_i \bar{c}.
$$

**第 3 步（固定 $b$ 解原问题，精确吐出带偏置 Top-$K$）：** 给定当前乘子 $b$，求对偶函数 $g(b) = \min_{x \in \mathcal{X}} \mathcal{L}(x, b)$。由于 $\sum_i b_i \bar{c}$ 与 $x$ 无关，最小化 $-\sum_{t,i} (s_{i,t} + b_i) x_{i,t}$ 在 $T$ 个 token 间完全解耦——对每个 token $t$，最优解 $x^*_{i,t}(b)$ **精确就是按 $s'_{i,t} = s_{i,t} + b_i$ 挑出 Top-$K$ 专家**！

**第 4 步（求对偶次梯度，精确吐出动态偏置更新）：** 对偶函数 $g(b)$ 是凹函数（一族仿射函数的逐点下确界），我们需要**最大化 $g(b)$**。由包络定理（Danskin 定理），$g(b)$ 在点 $b$ 处关于 $b_i$ 的一个次梯度就是把最优解 $x^*(b)$ 代入乘子系数：

$$
\frac{\partial g(b)}{\partial b_i} = \bar{c} - \sum_{t=1}^T x^*_{i,t}(b) = \bar{c} - c_i(b).
$$

对凹函数 $g(b)$ 做**对偶次梯度上升（Dual Subgradient Ascent）**，即 $b_i \leftarrow b_i + \gamma (\bar{c} - c_i)$；把步长按符号归一化消除不同 batch 大小和量纲的敏感度，立刻得到一字不差的：

$$
b_i \leftarrow b_i + \gamma \cdot \mathrm{sign}(\bar{c} - c_i). \qquad \square
$$

直觉与数学严丝合缝：专家 $i$ 过载（$c_i > \bar{c}$）时，对偶价码 $b_i$ 往下调（收“拥堵费”），只有真正非它不可、原分 $s_{i,t}$ 极高的 token 才付得起这笔拥堵费留下来，模棱两可的边缘 token 自动分流去空闲专家；专家 $i$ 吃不饱（$c_i < \bar{c}$）时，$b_i$ 往上抬（发“补贴”）吸引边缘 token。**最关键的是，整个过程没有向 $\mathcal{L}_{\text{LM}}$ 注入哪怕一比特的干扰梯度**——路由器权重 $e_i$ 收到的全部梯度 100% 纯净来自语言建模本身！

### 两个不可或缺的工程护栏：单序列微平衡项与节点限制路由

只靠全局 batch 偏置 $b_i$ 跑 671B 超大规模集群，还会立刻撞上两道隐藏的系统暗礁，DeepSeek-V3 分别用两行极其干脆的约束把它们堵死：

1. **为什么还要保留 $\alpha = 10^{-4}$ 的单序列平衡损失（Sequence-Wise Balance Loss）？**
   全局偏置 $b_i$ 盯的是整个 4M-token 大 batch 的平均负载 $c_i \approx \bar{c}$。如果专家 A 专门吃掉 100% 的 Python 代码序列、专家 B 专门吃掉 100% 的古诗序列，在混合语料的大 batch 里两者平均负载完全持平（$b_i$ 根本察觉不到异常！）。但到了线上单请求推理时，用户发来一段长代码，整条序列所有 token 会像洪峰一样全挤进专家 A 所在的那张卡，触发**单序列坍缩（Single-Sequence Collapse）**与严重的 EP 尾延迟！
   为此，对单条长度为 $T_{\text{seq}}$ 的序列额外加一项极微弱（比经典辅助损失小两个数量级，$\alpha = 10^{-4}$）的序列内防极端项：
   $$
   \mathcal{L}_{\text{Bal}}^{\text{seq}} = \alpha \sum_{i=1}^{E} f_i^{\text{seq}} P_i^{\text{seq}},
   \qquad
   f_i^{\text{seq}} = \frac{E}{K T_{\text{seq}}} \sum_{t=1}^{T_{\text{seq}}} \mathbb{1}\{i \in \mathcal{S}_t\},
   \qquad
   P_i^{\text{seq}} = \frac{1}{T_{\text{seq}}} \sum_{t=1}^{T_{\text{seq}}} \frac{s_{i,t}}{\sum_{j=1}^E s_{j,t}}.
   $$
   它平时几乎不影响 PPL，只在某条序列内部出现极端偏科时温柔拉一把。

2. **节点限制路由（Node-Limited Routing，$M = 4 / 8$ 节点封顶跨机流量）**：
   DeepSeek-V3 的 $E = 256$ 个路由专家分布在 $N_{\text{node}} = 8$ 个物理节点（每节点 8 张 H800、承接 $256 / 8 = 32$ 个专家）。如果允许每个 token 的 Top-$K$（$K = 8$）自由飞往任意节点，最坏情况下 1 个 token 要跨 InfiniBand（IB）扇出到全部 8 个节点，IB 带宽瞬间成为瓶颈。
   DeepSeek-V3 把选人拆成两级：
   - **第 1 级（选节点）**：把 256 个专家按物理节点切成 8 组（每组 32 个），每组取**带偏置亲和度 $s'_{i,t} = s_{i,t} + b_i$ 最高的 2 个专家得分之和**作为节点总分 $G_{g,t} = \sum_{i \in \mathrm{Top2}(g)} s'_{i,t}$，只保留总分最高的 **$M = 4$ 个节点**；
   - **第 2 级（选专家）**：仅在留下的 $4 \times 32 = 128$ 个候选专家里挑出带偏置 Top-$K$（$K = 8$）专家，但最终融合权重仍严格使用**无偏原分**归一化并乘缩放系数（DeepSeek-V3 取 `routed_scaling_factor = 2.5`）。
   这样每个 token 的跨节点 IB 扇出被硬性封顶在 $\le 4$ 个节点，最坏跨机通信量直接砍半（$2\times$），恰好能被 DualPipe 的双流计算彻底藏住！

### 无辅助损失 MoE 路由 + 节点限制 + All-to-All 分发 PyTorch 实现

```python
import torch
import torch.nn as nn
import torch.distributed as dist

class DeepSeekV3MoELayer(nn.Module):
    """DeepSeek-V3 MoE: E=256 路由专家 + 1 共享专家, K=8, 8 节点限选 M=4 节点, 无辅助损失动态偏置"""
    def __init__(self, d=7168, E=256, K=8, n_nodes=8, topk_nodes=4,
                 scaling_factor=2.5, bias_lr=1e-3, ep_size=64, ep_group=None):
        super().__init__()
        self.E, self.K, self.n_nodes, self.topk_nodes = E, K, n_nodes, topk_nodes
        self.ep_size = ep_size
        self.experts_per_node = E // n_nodes  # 32
        self.scaling_factor, self.bias_lr, self.ep_group = scaling_factor, bias_lr, ep_group

        self.gate = nn.Linear(d, E, bias=False)                      # 路由器权重 e_i: [256, 7168]
        self.register_buffer("expert_bias", torch.zeros(E))          # 动态对偶偏置 b_i（不参与反传）
        self.shared_expert = SwiGLUFFN(d, hidden=2048)               # 常驻共享专家
        self.local_experts = GroupedSwiGLUFFN(num_local=E // ep_size, d=d, hidden=2048)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: [T, d]（已展平 batch 与序列维）
        T, d = u.shape
        # 1) Sigmoid 独立亲和度 + 偏置选人
        s = torch.sigmoid(self.gate(u).float())                      # [T, 256] 无偏原分
        s_biased = s + self.expert_bias.unsqueeze(0)                 # [T, 256] 仅用于路由选择

        # 2) 节点限制掩码：每节点取 Top-2 偏置亲和度之和 -> 选出 Top-4 节点
        group_scores = s_biased.view(T, self.n_nodes, self.experts_per_node)  # [T, 8, 32]
        node_affinity = group_scores.topk(2, dim=-1).values.sum(dim=-1)       # [T, 8]
        top_nodes = node_affinity.topk(self.topk_nodes, dim=-1).indices       # [T, 4]
        node_mask = torch.zeros_like(node_affinity, dtype=torch.bool).scatter_(1, top_nodes, True)
        expert_mask = node_mask.unsqueeze(-1).expand(-1, -1, self.experts_per_node).reshape(T, self.E)

        # 3) 在存活的 128 个专家里取 Top-8，门控权重严格只用无偏原分 s
        masked_scores = s_biased.masked_fill(~expert_mask, float("-inf"))
        topk_idx = masked_scores.topk(self.K, dim=-1).indices        # [T, 8]
        raw_g = s.gather(1, topk_idx)                                # [T, 8] 不含 b_i！
        gates = (raw_g / (raw_g.sum(dim=-1, keepdim=True) + 1e-20)) * self.scaling_factor

        # 4) Token 重排 + EP All-to-All 分发 -> Grouped GEMM -> 反向回收
        flat_experts = topk_idx.reshape(-1)                          # [T*K]
        perm = torch.argsort(flat_experts, stable=True)              # 按目标专家 ID 排序
        tokens_per_expert = torch.bincount(flat_experts, minlength=self.E)  # [256]
        dispatched_x = u[perm // self.K]                             # [T*K, d] 按专家聚簇

        # 计算每张 EP 卡的发送/接收切分大小，并做 All-to-All（仅跨 <=4 个节点）
        send_splits = tokens_per_expert.view(self.ep_size, -1).sum(dim=1).tolist()
        recv_splits, local_expert_offsets = exchange_ep_metadata(tokens_per_expert, self.ep_size, self.ep_group)
        recv_x = torch.empty((sum(recv_splits), d), dtype=u.dtype, device=u.device)
        dist.all_to_all_single(recv_x, dispatched_x, recv_splits, send_splits, group=self.ep_group)

        # 本地 Grouped GEMM 一次算完本卡承接的全部专家
        local_out = self.local_experts.grouped_forward(recv_x, local_expert_offsets)

        # 逆向 All-to-All 收回结果 -> 逆重排 -> 按无偏门控加权聚合 + 共享专家
        returned = torch.empty_like(dispatched_x)
        dist.all_to_all_single(returned, local_out, send_splits, recv_splits, group=self.ep_group)
        unpermuted = torch.empty_like(returned)
        unpermuted[perm] = returned                                  # 还原回 [T*K, d]
        routed_out = (unpermuted.view(T, self.K, d) * gates.unsqueeze(-1).to(u.dtype)).sum(dim=1)
        out = routed_out + self.shared_expert(u)

        # 5) 训练态脱离计算图做全局对偶次梯度更新 b_i <- b_i + gamma * sign(c_bar - c_i)
        if self.training:
            with torch.no_grad():
                global_counts = tokens_per_expert.to(torch.float32)
                if self.ep_group is not None:
                    dist.all_reduce(global_counts, op=dist.ReduceOp.SUM, group=self.ep_group)
                avg_load = global_counts.mean()                      # 理想均匀负载 c_bar
                self.expert_bias.add_(self.bias_lr * torch.sign(avg_load - global_counts))
        return out
```

---

## 3．FlashAttention 在线 Softmax 分块与 Prefill/Decode Roofline 瓶颈

即使你把权重做稀疏了、KV 压缩了，如果算子实现本身天天在 HBM（慢但大，~80 GB、$3.35\text{ TB/s}$）和片上 SRAM（极快但极小，每 SM 仅数百 KB、带宽 $> 19\text{ TB/s}$）之间来回倒腾大矩阵，GPU 照样卡成幻灯片。

### 标准 Attention 为什么把 HBM 跑爆？

标准注意力 $\mathrm{Attention}(Q, K, V) = \mathrm{softmax}(QK^\top / \sqrt{d_h}) V$ 会先在 HBM 里完整物化 $N \times N$ 的打分矩阵 $S = QK^\top / \sqrt{d_h}$ 和概率矩阵 $P = \mathrm{softmax}(S)$。算一笔账：当序列长度 $N = 128\text{K} = 131{,}072$ 时，**仅仅单个头、单条样本**的 FP16 矩阵 $S$ 就要占 $131{,}072^2 \times 2\text{ B} = \mathbf{32.00\text{ GiB}}$！你根本不可能把 $S$ 塞进片上 SRAM，只能写回 HBM、再读出来算 Softmax、再写回 HBM、再读出来乘 $V$——$O(N^2)$ 次慢速显存读写直接掐死吞吐。

### 零跳步证明：Online Softmax 分块递推（FlashAttention 核心引擎）

FlashAttention（Dao et al.）的核心问题极度干净：**能不能永远不把完整的 $N \times N$ 矩阵写进 HBM，而是把 $K, V$ 切成一小块一小块塞进 SRAM，每读一块就立刻把当前输出 $O$ 修正成精确答案？**

难点在于 Softmax 的归一化分母 $\sum_{j=1}^N e^{s_j - m}$ 依赖**整行全部 $N$ 个元素**的全局最大值 $m = \max_j s_j$（为了防 `exp` 溢出，必须用 Safe Softmax 减去最大值，数值稳定性背景见 [线性代数 10 · 正定、矩阵微分与数值稳定性](/posts/%E6%95%B0%E5%AD%A6/%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0%E6%95%99%E7%A8%8B/10-%E6%AD%A3%E5%AE%9A%E3%80%81%E7%9F%A9%E9%98%B5%E5%BE%AE%E5%88%86%E4%B8%8E%E6%95%B0%E5%80%BC%E7%A8%B3%E5%AE%9A%E6%80%A7/)）。我们看不完后面的块，怎么知道前面的块该减多大的 $m$？

**答案：先拿当前看到的局部最大值算，等下一块来了发现更大的最大值，乘一个指数纠偏因子瞬间无损重缩放！**

用数学归纳法一步步推导。假设我们已经扫完了前面若干块（记下标集合为 $\mathcal{I}_{\text{old}}$），片上 SRAM 里只留了三个极小的滚动统计量：
- 历史最大值：$m_{\text{old}} = \max_{j \in \mathcal{I}_{\text{old}}} s_j$；
- 历史归一化分母：$\ell_{\text{old}} = \sum_{j \in \mathcal{I}_{\text{old}}} e^{s_j - m_{\text{old}}}$；
- 历史精确加权输出：$O_{\text{old}} = \frac{1}{\ell_{\text{old}}} \sum_{j \in \mathcal{I}_{\text{old}}} e^{s_j - m_{\text{old}}} v_j$。

现在新一块（下标集合 $\mathcal{I}_{\text{blk}}$）的分数 $\{s_j\}$ 和值向量 $\{v_j\}$ 搬进了 SRAM。我们在块内只做局部计算：

$$
m_{\text{blk}} = \max_{j \in \mathcal{I}_{\text{blk}}} s_j,
\qquad
\ell_{\text{blk}} = \sum_{j \in \mathcal{I}_{\text{blk}}} e^{s_j - m_{\text{blk}}},
\qquad
\tilde{O}_{\text{blk}} = \sum_{j \in \mathcal{I}_{\text{blk}}} e^{s_j - m_{\text{blk}}} v_j.
$$

接下来把 $\mathcal{I}_{\text{new}} = \mathcal{I}_{\text{old}} \cup \mathcal{I}_{\text{blk}}$ 合并，三行递推直接封神：

1. **更新全局最大值**：
   $$
   m_{\text{new}} = \max(m_{\text{old}},\, m_{\text{blk}}).
   $$
   （注意 $m_{\text{old}} - m_{\text{new}} \le 0$ 且 $m_{\text{blk}} - m_{\text{new}} \le 0$，下面的两个指数重缩放因子一定落在 $(0, 1]$ 内，绝对不会上溢！）
2. **重缩放并合并分母 $\ell_{\text{new}}$**：把全局分母按旧块和新块拆开，利用 $e^{s_j - m_{\text{new}}} = e^{m_{\text{old}} - m_{\text{new}}} e^{s_j - m_{\text{old}}}$：
   $$
   \begin{aligned}
   \ell_{\text{new}}
   &= \sum_{j \in \mathcal{I}_{\text{old}}} e^{s_j - m_{\text{new}}} + \sum_{j \in \mathcal{I}_{\text{blk}}} e^{s_j - m_{\text{new}}} \\
   &= e^{m_{\text{old}} - m_{\text{new}}} \underbrace{\sum_{j \in \mathcal{I}_{\text{old}}} e^{s_j - m_{\text{old}}}}_{\ell_{\text{old}}}
    + e^{m_{\text{blk}} - m_{\text{new}}} \underbrace{\sum_{j \in \mathcal{I}_{\text{blk}}} e^{s_j - m_{\text{blk}}}}_{\ell_{\text{blk}}}
   = e^{m_{\text{old}} - m_{\text{new}}} \ell_{\text{old}} + e^{m_{\text{blk}} - m_{\text{new}}} \ell_{\text{blk}}.
   \end{aligned}
   $$
3. **重缩放并合并输出 $O_{\text{new}}$**：同样把未归一化分子拆成两段，再把旧输出 $O_{\text{old}}$ 先乘回 $\ell_{\text{old}}$ 还原成分子，最后统一除以 $\ell_{\text{new}}$：
   $$
   \begin{aligned}
   O_{\text{new}}
   &= \frac{1}{\ell_{\text{new}}}\left(\sum_{j \in \mathcal{I}_{\text{old}}} e^{s_j - m_{\text{new}}} v_j + \sum_{j \in \mathcal{I}_{\text{blk}}} e^{s_j - m_{\text{new}}} v_j\right) \\
   &= \frac{e^{m_{\text{old}} - m_{\text{new}}} \left(\ell_{\text{old}} O_{\text{old}}\right) + e^{m_{\text{blk}} - m_{\text{new}}} \tilde{O}_{\text{blk}}}{\ell_{\text{new}}}.
   \end{aligned}
   $$

把三条递推装进方框，这就是 FlashAttention 能够以 $O(N)$ 显存精确算完 $O(N^2)$ 注意力的全部数学秘密：

$$
\boxed{
\begin{aligned}
m_{\text{new}} &= \max(m_{\text{old}},\, m_{\text{blk}}), \\
\ell_{\text{new}} &= e^{m_{\text{old}} - m_{\text{new}}} \ell_{\text{old}} + e^{m_{\text{blk}} - m_{\text{new}}} \ell_{\text{blk}}, \\
O_{\text{new}} &= \frac{e^{m_{\text{old}} - m_{\text{new}}} \ell_{\text{old}} O_{\text{old}} + e^{m_{\text{blk}} - m_{\text{new}}} \tilde{O}_{\text{blk}}}{\ell_{\text{new}}}.
\end{aligned}
}
$$

### FlashAttention-2/3 工程落地：161 KiB SRAM 精确预算、因果跳块与 Hadamard FP8 量化

公式写完只是起点，真正决定算子能不能跑到 H100 $75\%\text{–}85\%$ MFU 的是四项硬核硬件设计：

1. **FlashAttention-2 延迟归一化与单 SM 161 KiB 精确 SRAM 预算**：
   FA-2 把外层循环改为遍历 $Q$ 块（每个 Threadblock 独立承包一块 $Q_i$ 并驻留片上，天然无跨块写冲突），同时在循环内直接维护未归一化分子 $\hat{O}_i$，把所有分块全扫完后再做**唯一一次**除法 $O_i = \hat{O}_i / \ell_i$，顺手把 log-sum-exp $L_i = m_i + \ln \ell_i$ 写回 HBM（反向传播靠 $L_i$ 重算局部 $P_{ij}$，从而全程保持 $O(N)$ 显存）。
   取 H100 上最经典的分块配置 $B_r = 128, B_c = 64, d_h = 128$，把片上每一字节算得明明白白：

   | 片上驻留张量 | 形状与精度 | 精确字节数计算 | 占片上容量 | 备注 |
   | :--- | :---: | :---: | :---: | :--- |
   | $Q_i$ 块 | `BF16 [128, 128]` | $128 \times 128 \times 2\text{ B} = 32{,}768\text{ B}$ | **$32\text{ KiB}$** | 外层加载 1 次全程常驻 |
   | $K_j$ 块 | `BF16 [64, 128]` | $64 \times 128 \times 2\text{ B} = 16{,}384\text{ B}$ | **$16\text{ KiB}$** | 内层流式加载 |
   | $V_j$ 块 | `BF16 [64, 128]` | $64 \times 128 \times 2\text{ B} = 16{,}384\text{ B}$ | **$16\text{ KiB}$** | 内层流式加载 |
   | $S_{ij} / P_{ij}$ 块 | `FP32 [128, 64]` | $128 \times 64 \times 4\text{ B} = 32{,}768\text{ B}$ | **$32\text{ KiB}$** | $P_{ij} = \exp(S_{ij}-m)$ 原地覆盖复用 |
   | $\hat{O}_i$ 累加器 | `FP32 [128, 128]` | $128 \times 128 \times 4\text{ B} = 65{,}536\text{ B}$ | **$64\text{ KiB}$** | 必须 FP32 防长序列舍入漂移 |
   | $m_i, \ell_i$ 统计量 | `FP32 [128] × 2` | $2 \times 128 \times 4\text{ B} = 1{,}024\text{ B}$ | **$1\text{ KiB}$** | 行最大值与归一化分母 |
   | **工作集总计** | — | $164{,}864\text{ B}$ | **$161\text{ KiB}$** | **$\le 228\text{ KiB}$ H100 SM SRAM 上限！** |

   总工作集 **$161\text{ KiB}$** 稳稳塞进 H100 单 SM 的 **$228\text{ KiB}$** 可配置 SRAM，还剩 **$67\text{ KiB}$** 安全余量——足够再多开一套 $K/V$ 的 2-Stage TMA 双缓冲（$+32\text{ KiB} \to 193\text{ KiB} \le 228\text{ KiB}$），把 HBM 搬运延迟彻底藏进 Tensor Core 计算背后。

2. **因果掩码分块跳过（Causal Block Skip）**：
   自回归掩码要求 $c \le r$。对第 $i$ 个查询行块 $[i B_r,\, (i+1)B_r - 1]$ 与第 $j$ 个键值列块 $[j B_c,\, (j+1)B_c - 1]$：
   - **严格上三角块**（$j B_c > (i+1)B_r - 1$）：整块全是未来词，直接 `break` **跳过**（零 HBM 加载、零 GEMM、零 `exp`）；
   - **严格下三角满块**（$(j+1)B_c - 1 \le i B_r$）：整块全合法，走**无掩码快路径**，连逐元素比较指令都省了；
   - **对角跨越块**：仅此处做逐元素上三角 $-\infty$ 掩码。
   实算 $N = 4096, B_r = 128, B_c = 64$（共 $T_r = 32, T_c = 64$，总计 $2048$ 块）：满块 $992$ 块、对角块 $64$ 块、**整块跳过 $992$ 块**——直接砍掉 **$48.44\%$** 的算力与 $K, V$ 访存（$N \to \infty$ 时收敛至 $50\%$）！

3. **FlashAttention-3 的 Hopper Warp 专业化与随机 Hadamard 非相干 FP8 量化**：
   在 H100 上，FA-3 一方面把 Warp Group 拆成 **Producer（专职 TMA 异步预取 + `mbarrier` 同步）** 和 **Consumer（专职 `wgmma` 矩阵乘与 SFU `exp2` Softmax 流水线重叠）**，另一方面用**随机 Hadamard 变换（Random Hadamard Transform, RHT）**攻克了 FP8 注意力最大拦路虎——**通道离群值（Channel Outliers）**：
   注意力隐状态里常有极少数通道幅度高达正常通道的几十倍，直接做块级 FP8（E4M3 最大可表示值 $448$）量化时，块缩放因子 $\Delta = \max|x|/448$ 被单个离群值撑爆，导致其余正常通道全被量化成 $0$。FA-3 构造正交变换矩阵 $M = H D \in \mathbb{R}^{d_h \times d_h}$，其中 $H$ 是归一化 Walsh–Hadamard 矩阵（$H^\top H = I, |H_{ij}| = 1/\sqrt{d_h}$）、$D = \mathrm{diag}(\pm 1)$ 为随机 Rademacher 符号阵。由于 $M M^\top = H D^2 H^\top = I$，在 $Q, K$ 右侧同乘 $M$ 保持内积**分毫不差**：
   $$
   \boxed{
   (Q M)(K M)^\top = Q (M M^\top) K^\top = Q K^\top.
   }
   $$
   但离群值的命运彻底改写！拿一个极端 1-稀疏离群向量 $q = (A, 0, \dots, 0)^\top$ 来算：旋转后每个分量的绝对值全部摊平为 $|(Mq)_j| = A / \sqrt{d_h}$——在 $d_h = 128$ 时，峰值离群幅度瞬间压缩 **$\sqrt{128} \approx 11.31\times$**！（实测对含 $30.0$ 离群峰值的高斯激活做 128 维 RHT，峰值立刻从 $30.00$ 降到 $5.07$，压缩 $5.91\times$，内积误差 $< 10^{-12}$。）更妙的是，用快速 Walsh–Hadamard 变换（FWHT）算 $M q$ 只需 $O(d_h \log d_h)$ 次纯寄存器加减法（零乘法！），就能把 FP8 E4M3 的注意力量化均方误差直接砍掉 **$2.6\times$**，把 H100 利用率推上 $75\%\text{–}85\%$。

![FlashAttention-2/3 片上 161 KiB SRAM 预算、在线 Softmax 递推与因果上三角跳块示意图](/notes-assets/85518f8cce00012cfb40e721.svg)

```python
def flash_attention_v2_tiled_forward(Q, K, V, Br=128, Bc=64, causal=True):
    """FlashAttention-2 分块前向核逻辑（单头视角, Q/K/V: [N, 128] BF16）"""
    N, d_h = Q.shape
    scale = d_h ** -0.5
    O = torch.empty_like(Q)                                   # HBM 输出 [N, 128]
    L = torch.empty((N,), dtype=torch.float32, device=Q.device)  # HBM log-sum-exp [N]

    # 外层循环在 GPU 上映射为并行 Threadblock Grid（每 SM 独立算一个 Q_i 块）
    for i in range(0, N, Br):
        r_end = min(i + Br, N)
        # ---- 以下张量全部驻留单 SM 片上 SRAM/RMEM（总计 161 KiB <= 228 KiB） ----
        Q_i = Q[i:r_end]                                      # BF16 [128, 128] = 32 KiB
        O_hat = torch.zeros((r_end - i, d_h), dtype=torch.float32, device=Q.device)  # 64 KiB
        m_i = torch.full((r_end - i, 1), float("-inf"), dtype=torch.float32, device=Q.device)  # 0.5 KiB
        l_i = torch.zeros((r_end - i, 1), dtype=torch.float32, device=Q.device)      # 0.5 KiB

        # 因果跳块上界：严格上三角块 (j >= r_end) 直接整块跳过！
        j_limit = r_end if causal else N
        for j in range(0, j_limit, Bc):
            c_end = min(j + Bc, N)
            K_j = K[j:c_end]                                  # BF16 [64, 128] = 16 KiB
            V_j = V[j:c_end]                                  # BF16 [64, 128] = 16 KiB

            # 1) 片上矩阵乘：S_ij [128, 64] FP32 = 32 KiB
            S_ij = (Q_i @ K_j.T).float() * scale

            # 2) 仅对角跨越块 (c_end > i) 施加因果掩码；满块 (c_end <= i) 零分支直算
            if causal and c_end > i:
                rows = torch.arange(i, r_end, device=Q.device)[:, None]
                cols = torch.arange(j, c_end, device=Q.device)[None, :]
                S_ij = S_ij.masked_fill(cols > rows, float("-inf"))

            # 3) Online Softmax 递推（延迟归一化，全程免除法，P_ij 原地复用 S_ij 缓冲区）
            m_new = torch.maximum(m_i, S_ij.max(dim=-1, keepdim=True).values)
            alpha = torch.exp(m_i - m_new)                    # 必然落在 (0, 1]，绝不上溢
            P_ij = torch.exp(S_ij - m_new)                    # 原地覆盖 S_ij（仍占 32 KiB）
            l_i = alpha * l_i + P_ij.sum(dim=-1, keepdim=True)
            O_hat = alpha * O_hat + (P_ij.to(V_j.dtype) @ V_j).float()
            m_i = m_new

        # 4) 循环结束仅做 1 次除法，将精确输出 O_i 与反向重算锚点 L_i 写回 HBM
        O[i:r_end] = (O_hat / l_i).to(Q.dtype)
        L[i:r_end] = (m_i + torch.log(l_i)).squeeze(-1)
    return O, L
```

### 手算 4 元素、2 分块数值校验：一分不差

取一条 4 token 的打分向量 $s = [1, 3 \;\big|\; 2, 4]$，切成两块，对应标量值 $v = [10, 20 \;\big|\; 30, 40]$（记住 $e^{-1} \approx 0.367879$，$e^{-2} \approx 0.135335$，$e^{-3} \approx 0.049787$）。

**按 Online Softmax 分两块算：**
- **第 1 块** $s^{(1)} = [1, 3],\, v^{(1)} = [10, 20]$：
  - $m_1 = 3$；
  - $\ell_1 = e^{1-3} + e^{3-3} = e^{-2} + 1 \approx 1.135335$；
  - $O_1 = \dfrac{10 e^{-2} + 20 \cdot 1}{1.135335} = \dfrac{21.353353}{1.135335} \approx \mathbf{18.807971}$。
- **第 2 块** $s^{(2)} = [2, 4],\, v^{(2)} = [30, 40]$：
  - $m_{\text{blk}} = 4$；
  - $\ell_{\text{blk}} = e^{2-4} + e^{4-4} = e^{-2} + 1 \approx 1.135335$；
  - $\tilde{O}_{\text{blk}} = 30 e^{-2} + 40 \cdot 1 \approx 44.060058$。
- **合并更新**：
  - $m_{\text{new}} = \max(3, 4) = 4$，重缩放因子为 $e^{3-4} = e^{-1} \approx 0.367879$ 与 $e^{4-4} = 1$；
  - $\ell_{\text{new}} = e^{-1}(1 + e^{-2}) + 1\cdot(1 + e^{-2}) = 1 + e^{-1} + e^{-2} + e^{-3} \approx \mathbf{1.553002}$；
  - 分子 $= e^{-1} \ell_1 O_1 + \tilde{O}_{\text{blk}} = 0.367879 \times 21.353353 + 44.060058 = 7.855460 + 44.060058 = 51.915518$；
  - 最终输出：$O_{\text{new}} = \dfrac{51.915518}{1.553002} \approx \mathbf{33.429142}$。

**拿全局一次性标准 Softmax 核对：** 全局最大值 $m = 4$，权重分母为 $e^{-3} + e^{-1} + e^{-2} + 1 \approx 1.553002$，加权和为 $10 e^{-3} + 20 e^{-1} + 30 e^{-2} + 40 \approx 51.915518$，比值恰好是 **$33.429142$**——与分块在线算法**在解析表达式上恒等、双精度误差为 $0$**！

### Prefill vs Decode 的 Roofline 算术强度剖析

算子写到极致以后，真正统治系统延迟的是硬件本身的 **Roofline 模型**。衡量一个计算任务是“卡算力（Compute-Bound）”还是“卡显存带宽（Memory-Bound）”，唯一硬指标叫**算术强度（Arithmetic Intensity）**：

$$
I = \frac{\text{总浮点运算量（FLOPs）}}{\text{HBM 读写总字节数（Bytes）}}.
$$

GPU 芯片有一个固定的**硬件拐点（Ridge Point）**——峰值算力除以峰值显存带宽。对 H100 SXM5（$F_{\text{peak}} \approx 989\text{ TFLOPS}$ BF16，$B_{\text{HBM}} \approx 3.35\text{ TB/s}$）：

$$
\boxed{
I_{\text{ridge}} = \frac{F_{\text{peak}}}{B_{\text{HBM}}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx \mathbf{295.2\text{ FLOPs/Byte}}.
}
$$

意思是：**你每从 HBM 里搬 1 字节数据进片上，至少要对它做 295 次浮点运算，才能把 Tensor Core 喂饱！** 低于 295，算力就得干等显存。

现在算一遍 Transformer 最核心的 BF16 线性层 $Y = X W$（输入 $X \in \mathbb{R}^{B \times d_{\text{in}}}$，权重 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，BF16 每元素占 2 字节）：
- 乘加总算力：$\text{FLOPs} = 2 B d_{\text{in}} d_{\text{out}}$；
- HBM 总搬运量（读 $W$、读 $X$、写 $Y$）：$\text{Bytes} = 2(d_{\text{in}} d_{\text{out}} + B d_{\text{in}} + B d_{\text{out}})$。

两式相除，系数 $2$ 消掉，得到极其干净的算术强度公式：

$$
\boxed{
I(B) = \frac{2 B d_{\text{in}} d_{\text{out}}}{2(d_{\text{in}} d_{\text{out}} + B d_{\text{in}} + B d_{\text{out}})}
= \frac{B}{1 + \dfrac{B}{d_{\text{out}}} + \dfrac{B}{d_{\text{in}}}}.
}
$$

把 DeepSeek-V3 级别的隐层维度 $d_{\text{in}} = d_{\text{out}} = 7168$ 代进去，立刻看清 Prefill 和 Decode 为什么活在两个平行宇宙里：

| 推理阶段 | 等效批 token 数 $B$ | 算术强度 $I(B)$（FLOPs/Byte） | 相对 H100 拐点（$295.2$） | 瓶颈类型与 Tensor Core 利用率 |
| :--- | :---: | :---: | :---: | :--- |
| **Decode（单请求）** | $B = 1$ | **$1.00$** | 差 $295$ 倍 | 极端 **Memory-Bound**（仅 **$0.34\%$** 利用率！） |
| Decode（小批量） | $B = 32$ | $31.72$ | 差 $9.3$ 倍 | 依然 **Memory-Bound**（$10.74\%$） |
| Decode（大批量） | $B = 295$ | $272.57$ | 接近拐点 | 临近均衡（$92.32\%$） |
| **Prefill（4K 提示词）** | $B = 4096$ | **$1911.47$** | 高出 $6.5$ 倍 | 彻底 **Compute-Bound**（**$100\%$** 打满） |

这一张表直接把 2026 年大模型推理系统的四大核心架构决策全部串成一条线：
1. **Prefill–Decode 分离部署（PD Disaggregation）**：Prefill 渴求算力，Decode 渴求带宽，绑在同一张卡上只会互相拖垮；拆开部署后各自配最合适的硬件和并行策略。
2. **Continuous Batching（连续批处理）**：把几十上百个并发请求的 FFN 线性层攒成一个大 $B$，把矩阵乘从 $I \approx 1$ 推向 $I \approx 295$。
3. **但是 Batching 救不了注意力层的 KV-Cache 读取！** 哪怕你把 $B = 128$ 个不同用户凑成一批，每个用户的历史 KV-Cache 互不共享，注意力核读进 2 字节的 BF16 键值还是只能和对应用户的 1 个查询做 2 次乘加——**注意力 Decode 永远死卡在 $I \approx 1\text{ FLOP/Byte}$！** 这就是为什么我们前面花大力气推 **MLA / GQA**（直接把每步必读的 KV 字节数砍掉 $10\times$—$56\times$）。
4. **混合注意力架构（Hybrid Attention）**：既然长上下文里只有少数层需要做全局远距检索，2025—2026 的新一代长上下文大模型（如 Jamba、MiniMax-01、Qwen3-Next 架构路线）干脆把 **滑动窗口注意力（SWA）/ 线性状态空间注意力（见上一章在线记忆架构）** 和 **周期性全注意力层** 交错混排（比如每 3—7 层线性/滑窗注意力配 1 层全局注意力），把绝大部分层的 KV-Cache 从 $O(S)$ 降成 $O(1)$ 常数级！

---

## 4．多词元预测（MTP）与无损投机采样的精确分布不变性

看刚才那张 Roofline 表，脑子里应该会蹦出一个很叛逆的念头：**既然单请求 Decode 时把 37B 权重从 HBM 搬一遍，算 $B = 1$ 个 token 和一口气并行算 $B = 5$ 个 token 花的几乎是同一份显存搬运时间（$I$ 从 $1$ 涨到 $5$，离 $295$ 还远着呢，多出来的 4 倍算力几乎是白送的！），那我们能不能想办法让大模型“搬一次权重，吐好几个字”？**

这就是 **MTP（Multi-Token Prediction）+ 投机采样（Speculative Decoding）** 联手打出的王炸。

### MTP：训练加密度，推理变内置草稿员

标准自回归训练在位置 $i$ 只预测紧接着的下一个 token $t_{i+1}$，损失函数稀疏，模型容易养成“走一步看一步”的短视习惯。**DeepSeek-V3 的顺序式 MTP（Sequential Multi-Token Prediction）** 在主干输出隐状态 $h_i^0 \in \mathbb{R}^d$ 后面串接 $D$ 个极轻量的单层 MTP 模块。对第 $k \in \{1, \dots, D\}$ 级 MTP 模块（负责在位置 $i$ 预测未来第 $1+k$ 步的 token $t_{i+1+k}$），先把上一级隐状态 $h_i^{k-1}$ 与第 $i+k$ 步的词嵌入 $\mathrm{Emb}(t_{i+k})$ 分别做 RMSNorm 后拼接，经线性投影矩阵 $M_k \in \mathbb{R}^{d \times 2d}$ 压回 $d$ 维，再过 **1 个标准 Transformer Block** $\mathrm{TRM}_k$，最后复用主干**共享**的 `RMSNorm` 与输出头 $W_{\text{lm}} \in \mathbb{R}^{|\mathcal{V}| \times d}$：

$$
\boxed{
\begin{aligned}
h_i^{\prime k} &= M_k \Big[\, \mathrm{RMSNorm}(h_i^{k-1})\;;\; \mathrm{RMSNorm}\big(\mathrm{Emb}(t_{i+k})\big) \,\Big] \in \mathbb{R}^d, \\
h_{1:T-k}^k &= \mathrm{TRM}_k\big(h_{1:T-k}^{\prime k}\big), \qquad
p_{i+1+k}^k = \mathrm{softmax}\big(W_{\text{lm}}\, \mathrm{RMSNorm}(h_i^k)\big).
\end{aligned}
}
$$

对应的多步交叉熵总损失按有效位置对齐求均值（DeepSeek-V3 设 $D = 1$，前 10T tokens 取 $\lambda = 0.3$，后 4.8T tokens 退火至 $\lambda = 0.1$）：

$$
\mathcal{L}_{\text{MTP}}^{(k)} = -\frac{1}{T - k} \sum_{i=1}^{T-k} \log p_{i+1+k}^k(t_{i+1+k}),
\qquad
\mathcal{L}_{\text{MTP}} = \frac{\lambda}{D} \sum_{k=1}^D \mathcal{L}_{\text{MTP}}^{(k)}.
$$

和早期“多个独立头并行乱猜”的 MTP 不同，顺序串接把 $t_{i+k}$ 的上下文因果链完整留了下来，因此**一石二鸟**：
- **训练期**：强迫主干网络的内部表征提前规划未来好几步的语义结构，哪怕推理时把 MTP 模块全扔掉，主干本身的能力也更强；
- **推理期**：不扔！由于每级 MTP 只有 **1 层 Transformer**（对比 DeepSeek-V3 主干 61 层仅占 $\frac{1}{61} \approx 1.64\%$ 权重与延迟）且共享词嵌入和输出头，直接拿它当**零额外小模型维护成本、和主干天然同源的内置草稿员（Draft Head）**，顺次起草未来 $\gamma$ 个候选 token，再打包送进主干模型**一次前向并行验收**！

### 零跳步证明：投机采样的精确分布不变性定理

很多人第一次听投机采样都会犯嘀咕：“用一个小模型 / MTP 头先瞎猜，大模型再验货，输出质量难道不会变差吗？采样分布会不会漂移？”

答案是斩钉截铁的：**只要按下面这套拒绝-重采样协议走，最终输出 token 的概率分布和老老实实单步跑大模型 $p(x)$ 严格逐点恒等——连小数点后第 100 位都不会漂！**

考虑单步采样：目标大模型的真实分布为 $p(x)$，草稿模型的近似分布为 $q(x)$（两者都定义在词表 $\mathcal{V}$ 上，满足 $\sum_{x \in \mathcal{V}} p(x) = \sum_{x \in \mathcal{V}} q(x) = 1$）。投机采样协议分三步：
1. 从草稿分布采样一个候选词：$x \sim q(\cdot)$；
2. 计算接受概率 $A(x) = \min\!\left(1,\, \dfrac{p(x)}{q(x)}\right)$，均匀采样 $u \sim \mathrm{Uniform}(0, 1)$；若 $u \le A(x)$ 则**接受**并输出 $x$；
3. 若被**拒绝**（$u > A(x)$），则从如下**残差分布（Residual Distribution）**中重新采样并输出：
   $$
   p'(x) = \frac{\max\big(0,\, p(x) - q(x)\big)}{\sum_{x' \in \mathcal{V}} \max\big(0,\, p(x') - q(x')\big)}.
   $$

下面一口气零跳步证明三个核心结论（全概率公式基础可回顾 [概率论与统计 01 · 样本空间、条件概率与贝叶斯更新](/posts/%E6%95%B0%E5%AD%A6/%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E7%BB%9F%E8%AE%A1/01-%E6%A0%B7%E6%9C%AC%E7%A9%BA%E9%97%B4%E3%80%81%E6%9D%A1%E4%BB%B6%E6%A6%82%E7%8E%87%E4%B8%8E%E8%B4%9D%E5%8F%B6%E6%96%AF%E6%9B%B4%E6%96%B0/)）。

#### 结论 1：单步接受概率 $\alpha = 1 - \mathrm{TV}(p, q)$

对所有词表里的 $x$ 求接受事件的全概率，注意到 $q(x) \cdot \min\!\left(1, \frac{p(x)}{q(x)}\right) = \min\big(q(x), p(x)\big)$（即使 $q(x)=0$，该项也自然为 $0$）：

$$
\alpha \triangleq \mathbb{P}(\text{accept}) = \sum_{x \in \mathcal{V}} q(x)\,\min\!\left(1,\, \frac{p(x)}{q(x)}\right) = \sum_{x \in \mathcal{V}} \min\big(q(x),\, p(x)\big).
$$

套用初等恒等式 $\min(a, b) = \frac{a + b - |a - b|}{2}$：

$$
\alpha = \sum_{x \in \mathcal{V}} \frac{p(x) + q(x) - |p(x) - q(x)|}{2}
= \frac{1 + 1}{2} - \frac{1}{2}\sum_{x \in \mathcal{V}} |p(x) - q(x)|
= 1 - \mathrm{TV}(p, q),
$$

其中 $\mathrm{TV}(p, q) = \frac{1}{2}\sum_x |p(x) - q(x)|$ 是两个分布的**全变差距离（Total Variation Distance）**。顺手再算一下残差分布 $p'(x)$ 的归一化分母 $Z$，利用恒等式 $a - \min(a, b) = \max(0, a - b)$：

$$
Z \triangleq \sum_{x' \in \mathcal{V}} \max\big(0,\, p(x') - q(x')\big)
= \sum_{x' \in \mathcal{V}} \Big(p(x') - \min\big(p(x'), q(x')\big)\Big)
= 1 - \alpha = \mathbb{P}(\text{reject})!
$$

**拒绝概率 $1 - \alpha$ 和残差分布的分母 $Z$ 居然是同一个数！**

#### 结论 2：精确无损分布不变性 $\mathbb{P}(\text{output} = x) \equiv p(x)$

若 $\alpha = 1$，则 $\mathrm{TV}(p, q) = 0 \implies p \equiv q$，永远不会拒绝，输出天然服从 $q = p$。当 $\alpha < 1$ 时，任意词 $x \in \mathcal{V}$ 被输出只有两条互斥路径——“草稿抽中 $x$ 且被接受”，或者“草稿被拒绝且残差重采样抽中 $x$”。由全概率公式：

$$
\begin{aligned}
\mathbb{P}(\text{output} = x)
&= \mathbb{P}(\text{sample } x \text{ and accept}) + \mathbb{P}(\text{reject}) \cdot p'(x) \\
&= q(x)\,\min\!\left(1,\, \frac{p(x)}{q(x)}\right) + (1 - \alpha)\,\frac{\max\big(0,\, p(x) - q(x)\big)}{1 - \alpha} \\
&= \min\big(q(x),\, p(x)\big) + \max\big(0,\, p(x) - q(x)\big).
\end{aligned}
$$

两行分情况核对最后一行：
- 若 $p(x) \le q(x)$：$\min(q(x), p(x)) + 0 = p(x)$；
- 若 $p(x) > q(x)$：$q(x) + \big(p(x) - q(x)\big) = p(x)$。

不论 $p(x)$ 和 $q(x)$ 谁大谁小，两者之和恒等于 $p(x)$：

$$
\boxed{
\mathbb{P}(\text{output} = x) \equiv p(x), \qquad \forall x \in \mathcal{V}.
}
$$

直觉极度透明：**草稿 $q(x)$ 给高了的词，靠接受率 $p(x)/q(x)$ 把多出来的概率削平回 $p(x)$；草稿给低了的词，接受率直接拉满 $100\%$，欠下的缺口 $p(x) - q(x)$ 恰好全部攒进拒绝池里，用 $p'(x)$ 精准补齐！**

#### 结论 3：$\gamma$ 步草稿的期望产出 token 数

现在让草稿模型一口气起草 $\gamma$ 个连续 token $\hat{x}_1, \dots, \hat{x}_\gamma$，打包送给目标大模型一次并行算出 $\gamma + 1$ 个位置上的真实分布 $p_1, \dots, p_{\gamma+1}$。从左到右逐个验货：
- 只要第 $k$ 个草稿被拒绝（$1 \le k \le \gamma$），就立刻停下来，从第 $k$ 位的残差分布 $p'_k$ 重采 1 个合法 token，本轮总共收下 $k$ 个精确 token；
- 如果全部 $\gamma$ 个草稿**通通被接受**，大模型顺手已经把第 $\gamma + 1$ 位的真实分布 $p_{\gamma+1}$ 算出来了，直接再白捡 1 个 bonus token，本轮一共收下 $\gamma + 1$ 个精确 token！

假设每步接受独立发生且接受率均为 $\alpha \in (0, 1)$，记单轮产出 token 数为 $N \in \{1, 2, \dots, \gamma + 1\}$。不用苦算 $\sum k \mathbb{P}(N = k)$，直接用非负整数随机变量的**尾概率求和公式** $\mathbb{E}[N] = \sum_{k=1}^{\gamma+1} \mathbb{P}(N \ge k)$：要至少拿到 $k$ 个 token，当且仅当前 $k - 1$ 个草稿全部通过验收，故 $\mathbb{P}(N \ge k) = \alpha^{k-1}$！一行等比数列直接出答案：

$$
\boxed{
\mathbb{E}[N] = \sum_{k=1}^{\gamma+1} \alpha^{k-1} = 1 + \alpha + \alpha^2 + \cdots + \alpha^\gamma = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}.
}
$$

（当 $\alpha = 1$ 时极限值自然为 $\gamma + 1$。）

### 手算两个小例子：验分布 + 算加速比

**校验 A（3 词表分布不变性）：** 设目标分布 $p = (0.6, 0.3, 0.1)$，草稿分布 $q = (0.4, 0.5, 0.1)$。
- 逐词取最小：$\min(p, q) = (0.4, 0.3, 0.1) \implies$ 接受率 $\alpha = 0.4 + 0.3 + 0.1 = \mathbf{0.80}$，验证全变差距离 $\mathrm{TV}(p, q) = \frac{1}{2}(|0.2| + |-0.2| + 0) = 0.20 = 1 - \alpha$；
- 算残差分子 $\max(0, p - q) = (0.2, 0, 0)$，归一化分母 $Z = 0.2$，故 $p' = (1, 0, 0)$；
- 核对每个词的最终输出概率：
  - 词 1：$0.4 \times 1 + 0.2 \times 1 = \mathbf{0.6} = p_1$；
  - 词 2：$0.5 \times \frac{0.3}{0.5} + 0.2 \times 0 = \mathbf{0.3} = p_2$；
  - 词 3：$0.1 \times 1 + 0.2 \times 0 = \mathbf{0.1} = p_3$。
一模一样。

**校验 B（期望吞吐提速）：**
- DeepSeek-V3 单层 MTP 在真实推理里第 1 步接受率约 $\alpha = 0.85$（$\gamma = 1$）：单次主干前向平均产出 $\mathbb{E}[N] = 1 + 0.85 = \mathbf{1.85}$ 个 token——几乎白赚 $1.8\times$ 的 Decode 提速！
- 若配合更深的多步 MTP / 轻量草稿模型，取 $\gamma = 4$ 且平均单步接受率 $\alpha = 0.80$：
  $$
  \mathbb{E}[N] = \frac{1 - 0.8^5}{1 - 0.8} = \frac{1 - 0.32768}{0.2} = \mathbf{3.3616\text{ tokens/pass}}.
  $$
  只要起草 4 步的额外耗时远小于大模型 1 次验证，Decode 吞吐就能在**数学上 100% 无损**的前提下直接翻三倍。

### 生产级无损投机采样验证循环与精确 KV-Cache 回滚协议

理论证明只管概率分布，工程落地最容易写错的其实是 **KV-Cache 回滚指针（差 1 位就静默污染上下文！）**。明确如下不变量即可彻底杜绝 Off-by-One 错误：
- 每轮开始前，已确认序列为 $x_0, \dots, x_{L-1}$（共 $L$ 个 token），其中目标模型 KV-Cache 存着前 **$L - 1$ 个位置**（槽位 $0 \dots L-2$），`cur_token` 拿着最后一个已确认词 $x_{L-1}$；
- 草稿模型/MTP 串行起草 $\gamma$ 个候选词 $d_1, \dots, d_\gamma$ 及草稿分布 $q_1, \dots, q_\gamma$；
- 目标模型对长度 $\gamma + 1$ 的打包输入 `[x_{L-1}, d_1, ..., d_gamma]` 做**单次并行前向**，同时吐出 $p_1, \dots, p_{\gamma+1}$，此时目标 KV-Cache 暂扩至 $(L - 1) + (\gamma + 1) = L + \gamma$ 槽（覆盖 $x_{0..L-1}$ 与 $d_{1..\gamma}$）；
- **若在第 $k \in \{1, \dots, \gamma\}$ 步拒绝**：$d_1, \dots, d_{k-1}$ 与 $x_{L-1}$ 有效，但 $d_k, \dots, d_\gamma$ 写入的 **$\gamma - k + 1$ 个槽位全部是脏 KV**！必须把目标 KV-Cache 精确截断至 **`new_kv_len = (L - 1) + k`**，输出 $[d_1, \dots, d_{k-1}, x_{\text{corr}}]$，并将下轮起始词设为 `cur_token = x_corr`（下轮自然写入槽位 $(L - 1) + k$）；
- **若全部 $\gamma$ 个草稿均通过**：零槽位回滚（保持 `new_kv_len = (L - 1) + \gamma + 1`），白捡 $x_{\text{bonus}} \sim p_{\gamma+1}$，输出 $[d_1, \dots, d_\gamma, x_{\text{bonus}}]$，设 `cur_token = x_bonus`。

![DeepSeek-V3 顺序式 MTP 起草、目标模型单次并行验收与精确 KV-Cache 回滚指针](/notes-assets/6eefed864180dbff094de5d6.svg)

```python
@torch.no_grad()
def speculative_decode_step(target_model, draft_model, target_kv, draft_kv,
                            cur_token: int, gamma: int = 4, temperature: float = 1.0):
    """单轮无损投机采样（不变量：进入前 target_kv.seq_len == L - 1，cur_token == x_{L-1}）"""
    prefix_kv_len = target_kv.seq_len                         # 记作 L - 1（安全回滚基线）

    # 1) 草稿模型 / MTP 顺序起草 gamma 个候选词，记录对应草稿分布 q_1 .. q_gamma
    draft_tokens, q_probs = [], []
    d_in = cur_token
    for _ in range(gamma):
        logits_q = draft_model.forward_one(d_in, draft_kv) / temperature
        q_k = F.softmax(logits_q.float(), dim=-1)             # [V]（须与目标用相同温度/top-p！）
        d_next = torch.multinomial(q_k, num_samples=1).item()
        draft_tokens.append(d_next)
        q_probs.append(q_k)
        d_in = d_next

    # 2) 目标大模型单次前向并行验收 [x_{L-1}, d_1, ..., d_gamma]（长度 gamma + 1）
    verify_ids = torch.tensor([[cur_token] + draft_tokens], device=target_kv.device)
    logits_p = target_model.forward_batch(verify_ids, target_kv)[0] / temperature  # [gamma+1, V]
    p_probs = F.softmax(logits_p.float(), dim=-1)             # p_probs[k-1] 预测第 k 个草稿 d_k
    # 此时 target_kv.seq_len == prefix_kv_len + (gamma + 1)

    # 3) 从左到右精确拒绝-重采样 + KV-Cache 回滚指针更新
    accepted = []
    for k in range(1, gamma + 1):
        d_k = draft_tokens[k - 1]
        p_k, q_k = p_probs[k - 1], q_probs[k - 1]
        accept_prob = min(1.0, (p_k[d_k] / (q_k[d_k] + 1e-20)).item())

        if torch.rand(1).item() <= accept_prob:
            accepted.append(d_k)                              # 接受 d_k，继续验下一位
        else:
            # 在位置 k 拒绝：从残差分布 p'_k = norm(max(0, p_k - q_k)) 重采修正词
            residual = torch.clamp(p_k - q_k, min=0.0)
            residual = residual / residual.sum()
            x_corr = torch.multinomial(residual, num_samples=1).item()
            accepted.append(x_corr)

            # 精确截断脏 KV：保留 0..L-2, x_{L-1}, d_1..d_{k-1} 共 (L-1)+k 槽，丢弃 gamma-k+1 槽
            new_kv_len = prefix_kv_len + k
            target_kv.truncate(new_kv_len)
            draft_kv.truncate(new_kv_len)
            return accepted, x_corr                           # 共吐 k 词，下轮从 x_corr 续算

    # 4) 全部 gamma 步草稿均通过：零回滚，直接从 p_{gamma+1} 白捡 1 个 bonus token！
    x_bonus = torch.multinomial(p_probs[gamma], num_samples=1).item()
    accepted.append(x_bonus)
    # 补写 d_gamma 进草稿 KV，使 draft_kv 与 target_kv 均精确停在 prefix_kv_len + gamma + 1
    draft_model.forward_one(draft_tokens[-1], draft_kv)
    return accepted, x_bonus                                  # 共吐 gamma + 1 词，下轮从 x_bonus 续算
```

---

## 5．生产环境静默失效清单（Production Failure Modes）

前面四节的每一行代码和公式，在线上集群里都有对应的“不报错、但悄悄掉点或炸延迟”的静默坑。上线前按这三类逐项核对：

1. **MLA 推理与长上下文静默漂移**
   - **缩放系数漏算 $d_h^{\text{rope}}$ 或 YaRN $m^2$**：错用 $1/\sqrt{128}$ 替代 $1/\sqrt{192}$（logits 虚高 $+22.5\%$），或在 128K 外推时漏乘 $m_{\text{scale}}^2 \approx 1.874$，模型短文本看不出异常，上下文拉过 16K 后检索召回断崖下跌。
   - **Prefill 误开吸收模式 / 硬乘融合权重**：长提示词走吸收模式会让内容注意力 FLOPs 暴涨 **$4\times$**；在吸收模式里如果直接把 $W_i^O W_i^{UV}$ 预乘落盘，单层输出投影显存膨胀 **$3.73\times$**（$469.8\text{M}$ vs $125.8\text{M}$）。
   - **缓存 $c_t^{KV}$ 漏过 `kv_a_layernorm`**：把压缩投影原始输出直接塞进 KV-Cache 而不是归一化后的 $c_t^{KV}$，训练/推理分布瞬间撕裂。

2. **无辅助损失 MoE 的隐性负载坍缩**
   - **去掉单序列微平衡项（$\alpha=10^{-4}$）**：监控面板上全局 batch 专家负载曲线笔直完美，但线上遇到纯代码或纯数学长请求时，所有 token 扎堆打爆单卡专家，触发 EP All-to-All 尾延迟雪崩甚至 OOM。
   - **偏置 $b_i$ 污染门控或漏做全集群 `all_reduce`**：错把带偏置分 $s'_{i,t}$ 送进最终门控 $g_{i,t}$ 会让收敛精度静默掉点；或者只在本地 DP rank 上拿局部 `tokens_per_expert` 更新 $b_i$ 而忘了 `all_reduce`，几十步后各副本的 `expert_bias` 彻底分叉，路由决策在不同卡间撕裂。
   - **EP 重排专家映射未同步 `n_nodes=8` 分组边界**：重部署改了每节点专家切分顺序却没重排路由权重矩阵列序，节点限制路由实际选出的是跨 8 个物理节点的散装专家，IB 通信量静默翻倍。

3. **FlashAttention 与投机采样的精度 / 状态静默错误**
   - **Online Softmax 累加器用 BF16 替代 FP32**：把 $\hat{O}_i, \ell_i$ 压成 BF16（尾数仅 7 bit）在 4K 短文本里看似正常，拉到 64K—128K 长上下文时连续重缩放引发严重精度下溢与训练梯度 `NaN`。
   - **投机采样 KV-Cache 回滚指针 Off-by-One**：在步骤 $k$ 拒绝时如果错写成 `truncate(prefix_kv_len + k + 1)`，被拒绝词 $d_k$ 的脏 KV 会永久残留在上下文里，模型照常吐字但暗中触发幻觉或复读机死循环；反过来如果少留 1 槽，则每轮都会重复写覆盖已接受的 $d_{k-1}$。
   - **草稿与目标采样后处理不一致**：草稿 $q_k$ 开了 `top_p=0.9` 而目标 $p_k$ 用原始全词表温度采样（或两者温度不完全相等），会导致 $q_k(x) = 0$ 而 $p_k(x) > 0$ 的支撑集失配，拒绝采样率暴跌且**静默破坏精确分布不变性**。

---

## 6．概念自测题

**题一（MLA KV-Cache 压缩比与矩阵吸收维度追踪）：** 某轻量级 MLA 模型隐藏层维度 $d_{\text{model}} = 2048$，注意力头数 $n_h = 32$，每头内容维度 $d_h = 128$，KV 联合压缩维度 $d_c = 256$，共享 RoPE 键维度 $d_h^R = 64$。
1. 计算单层单 token 下，该 MLA 方案的 KV-Cache 相比同等头数的标准 MHA 以及 GQA-4（$n_g = 4$ 组 KV 头）分别节省了百分之多少？
2. 推理时做完矩阵吸收后，请写出单个头等效查询向量 $\tilde{q}_{t,i}^C$ 与预融合输出矩阵 $\tilde{W}_i^O = W_i^O W_i^{UV}$ 的精确维度。

**题二（MoE 辅助损失与动态偏置更新）：** 某 $E = 4$ 专家 Top-1 MoE 在一个包含 $T = 100$ 个 token 的 batch 里统计到各专家实际分配比例 $f = (0.7, 0.1, 0.1, 0.1)$，平均路由概率 $P = (0.6, 0.15, 0.15, 0.10)$。
1. 计算经典负载均衡辅助损失里的无量纲项 $E \sum_{i=1}^4 f_i P_i$，并与理想均匀分布的下界对比；
2. 若改用 DeepSeek-V3 的无辅助损失动态偏置路由，取步长 $\gamma = 0.001$，写出本步 4 个专家偏置的更新量 $(\Delta b_1, \Delta b_2, \Delta b_3, \Delta b_4)$，并一句话说明它为什么不会像经典辅助损失那样干扰语言建模梯度。

**题三（Online Softmax 分块手算校验）：** 给定 4 个注意力打分分成两块 $s^{(1)} = [0, 2]$ 与 $s^{(2)} = [2, 4]$，对应标量值 $v^{(1)} = [1, 3]$ 与 $v^{(2)} = [5, 7]$。请按 FlashAttention 的 $(m, \ell, O)$ 在线分块递推公式分两步手算最终输出（可用 $e^{-2} \approx 0.135335$，$e^{-4} \approx 0.018316$），并和一次性全局 Softmax 核对结果。

**题四（Roofline 硬件拐点与 Batching 真实算术强度）：** 一块推理加速卡的 BF16 峰值算力为 $400\text{ TFLOPS}$，HBM 显存带宽为 $2.0\text{ TB/s}$。
1. 求该卡的 Roofline 硬件算术强度拐点 $I_{\text{ridge}}$；
2. 考虑一个 $d_{\text{in}} = d_{\text{out}} = 4096$ 的 BF16 线性层，若忽略激活值 $X, Y$ 的读写，恰好打满算力需要多大的 batch size $B$？如果计入激活读写（精确公式 $I(B) = \frac{B}{1 + 2B/d}$），当 $B = 200$ 时真实算术强度是多少？至少要拉到多大的 $B$ 才能真正触达硬件拐点？

**题五（投机采样残差分布与期望吞吐）：** 某 3 词表位置上，目标大模型分布为 $p = (0.5, 0.3, 0.2)$，草稿模型分布为 $q = (0.2, 0.2, 0.6)$。
1. 求单步接受概率 $\alpha$、全变差距离 $\mathrm{TV}(p, q)$ 与残差重采样分布 $p'(x)$，并逐词验证最终输出概率精确等于 $p(x)$；
2. 若草稿模型每轮连续起草 $\gamma = 3$ 个 token，且每步独立保持上述接受率 $\alpha$，求单次目标模型验证的期望产出 token 数 $\mathbb{E}[N]$。

### 参考答案与解题过程

#### 题一解答

1. **单层单 token 缓存元素数对比**：
   - 标准 MHA：$2 n_h d_h = 2 \times 32 \times 128 = 8{,}192$ 个元素；
   - GQA-4：$2 n_g d_h = 2 \times 4 \times 128 = 1{,}024$ 个元素；
   - MLA：$d_c + d_h^R = 256 + 64 = 320$ 个元素。
   
   计算节省比例：
   - 相比标准 MHA：$1 - \frac{320}{8192} = 1 - 0.0390625 = \mathbf{96.09\%}$；
   - 相比 GQA-4：$1 - \frac{320}{1024} = 1 - 0.3125 = \mathbf{68.75\%}$。
2. **吸收后的矩阵维度**：
   - 由于 $W_i^{UK} \in \mathbb{R}^{d_h \times d_c} = \mathbb{R}^{128 \times 256}$、$q_{t,i}^C \in \mathbb{R}^{128}$，所以等效查询向量 $\tilde{q}_{t,i}^C = (W_i^{UK})^\top q_{t,i}^C$ 的维度为 **$\mathbb{R}^{256}$**（与缓存的 $c_j^{KV} \in \mathbb{R}^{256}$ 恰好对齐做点积）；
   - 由于 $W_i^O \in \mathbb{R}^{d_{\text{model}} \times d_h} = \mathbb{R}^{2048 \times 128}$、$W_i^{UV} \in \mathbb{R}^{d_h \times d_c} = \mathbb{R}^{128 \times 256}$，所以预融合输出矩阵 $\tilde{W}_i^O = W_i^O W_i^{UV}$ 的维度为 **$\mathbb{R}^{2048 \times 256}$**。

#### 题二解答

1. **经典辅助损失值**：
   $$
   \sum_{i=1}^4 f_i P_i = 0.7 \times 0.6 + 0.1 \times 0.15 + 0.1 \times 0.15 + 0.1 \times 0.10 = 0.42 + 0.015 + 0.015 + 0.01 = 0.46.
   $$
   乘以 $E = 4$ 得 $E \sum_{i=1}^4 f_i P_i = 4 \times 0.46 = \mathbf{1.84}$，显著高于均匀分配下界 $\mathbf{1.00}$。
2. **动态偏置更新量**：
   - $T = 100$、Top-1（$K = 1$）、$E = 4$，故理想均匀负载 $\bar{c} = \frac{1 \times 100}{4} = 25$ 个 token；
   - 实际负载 $c = T \cdot f = (70, 10, 10, 10)$，误差 $\bar{c} - c = (-45, +15, +15, +15)$；
   - 按 $\Delta b_i = \gamma \cdot \mathrm{sign}(\bar{c} - c_i)$ 得：
     $$
     (\Delta b_1, \Delta b_2, \Delta b_3, \Delta b_4) = \mathbf{(-0.001,\; +0.001,\; +0.001,\; +0.001)}.
     $$
   - **不干扰语言建模的原因**：$b_i$ 只用于离散 Top-$K$ 选人，既不进入最终加权门控 $g_{i,t}$，也不作为惩罚项写进总损失函数，因此反向传播回路由器的梯度 100% 纯净来自 $\mathcal{L}_{\text{LM}}$。

#### 题三解答

**分块在线计算：**
- **第 1 块** $s^{(1)} = [0, 2],\, v^{(1)} = [1, 3]$：
  - $m_1 = 2$；
  - $\ell_1 = e^{0-2} + e^{2-2} = e^{-2} + 1 \approx 1.135335$；
  - $O_1 = \dfrac{1 \cdot e^{-2} + 3 \cdot 1}{1.135335} = \dfrac{3.135335}{1.135335} \approx 2.761594$。
- **第 2 块** $s^{(2)} = [2, 4],\, v^{(2)} = [5, 7]$：
  - $m_{\text{blk}} = 4$；
  - $\ell_{\text{blk}} = e^{2-4} + e^{4-4} = e^{-2} + 1 \approx 1.135335$；
  - $\tilde{O}_{\text{blk}} = 5 e^{-2} + 7 \cdot 1 \approx 7.676676$。
- **合并更新**：
  - $m_{\text{new}} = \max(2, 4) = 4$，重缩放因子 $e^{2-4} = e^{-2} \approx 0.135335$，$e^{4-4} = 1$；
  - $\ell_{\text{new}} = e^{-2}(1 + e^{-2}) + 1 \cdot (1 + e^{-2}) = e^{-4} + 2 e^{-2} + 1 \approx \mathbf{1.288986}$；
  - 分子 $= e^{-2} \ell_1 O_1 + \tilde{O}_{\text{blk}} = 0.135335 \times 3.135335 + 7.676676 = 0.424322 + 7.676676 = 8.100998$；
  - 最终输出：$O_{\text{new}} = \dfrac{8.100998}{1.288986} \approx \mathbf{6.284782}$。

**全局一次性核对：** 最大值为 $4$，未归一化权重为 $[e^{-4}, e^{-2}, e^{-2}, 1]$，分母 $e^{-4} + 2 e^{-2} + 1 \approx 1.288986$，加权分子 $1 \cdot e^{-4} + (3 + 5) e^{-2} + 7 \approx 8.100998$，相除恰好得 **$6.284782$**，完全一致。

#### 题四解答

1. **硬件拐点**：
   $$
   I_{\text{ridge}} = \frac{400 \times 10^{12}}{2.0 \times 10^{12}} = \mathbf{200\text{ FLOPs/Byte}}.
   $$
2. **Batch size 与真实算术强度**：
   - 忽略激活读写时，$I(B) \approx B$，故只需 $B = \mathbf{200}$ 即可名义上达到拐点；
   - 计入激活读写（$d = 4096$），当 $B = 200$ 时：
     $$
     I(200) = \frac{200}{1 + \frac{2 \times 200}{4096}} = \frac{200}{1 + 0.09765625} \approx \mathbf{182.21\text{ FLOPs/Byte}},
     $$
     此时其实尚未完全打满算力（利用率约 $91.1\%$）；
   - 令 $\frac{B}{1 + 2B/4096} = 200$，解得 $B\left(1 - \frac{400}{4096}\right) = 200 \implies B = \frac{200}{0.90234375} \approx 221.65$，因此至少需要 **$B = 222$** 才能真正触达硬件算力拐点。

#### 题五解答

1. **单步接受率、全变差与精确分布核验**：
   - 逐词取最小：$\min(p, q) = (0.2, 0.2, 0.2)$，因此接受概率
     $$
     \alpha = 0.2 + 0.2 + 0.2 = \mathbf{0.60}, \qquad \mathrm{TV}(p, q) = 1 - \alpha = \mathbf{0.40}.
     $$
   - 算残差分子 $\max(0, p - q) = (0.3, 0.1, 0)$，归一化分母 $Z = 0.3 + 0.1 = 0.4$，得残差重采样分布：
     $$
     p' = \left(\frac{0.3}{0.4},\; \frac{0.1}{0.4},\; 0\right) = \mathbf{(0.75,\; 0.25,\; 0)}.
     $$
   - 逐词验证 $\mathbb{P}(\text{output} = x) = \min(q(x), p(x)) + (1 - \alpha) p'(x)$：
     - 词 1：$0.2 + 0.4 \times 0.75 = 0.2 + 0.3 = \mathbf{0.5} = p_1$；
     - 词 2：$0.2 + 0.4 \times 0.25 = 0.2 + 0.1 = \mathbf{0.3} = p_2$；
     - 词 3：$0.2 + 0.4 \times 0 = \mathbf{0.2} = p_3$。
     与目标分布 $p$ 完全一致。
2. **$\gamma = 3$ 步草稿的期望产出 token 数**：
   $$
   \mathbb{E}[N] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha} = \frac{1 - 0.6^4}{1 - 0.6} = \frac{1 - 0.1296}{0.4} = \frac{0.8704}{0.4} = \mathbf{2.176\text{ tokens/pass}}.
   $$

---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [← 上一章](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/02-Test-Time-Training%E3%80%81%E5%BF%AB%E6%9D%83%E9%87%8D%E4%B8%8E%E5%9C%A8%E7%BA%BF%E8%AE%B0%E5%BF%86%E6%9E%B6%E6%9E%84/) · [下一章 →](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/04-%E5%89%8D%E6%B2%BF%E6%8E%A8%E7%90%86%E3%80%81RLVR-%E4%B8%8E%E6%B5%8B%E8%AF%95%E6%97%B6%E7%AE%97%E5%8A%9B%E6%89%A9%E5%B1%95/)
