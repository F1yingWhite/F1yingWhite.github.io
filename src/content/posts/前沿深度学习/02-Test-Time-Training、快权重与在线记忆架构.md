---
title: 前沿深度学习 02｜Test-Time Training、快权重与在线记忆架构
published: 2026-12-05
description: 从线性注意力与快权重的数学对偶出发，零跳步推导 DeltaNet / Gated DeltaNet 的秩一擦写与分块 WY 并行化、TTT 与 Titans 的内循环梯度下降与惊奇度门控，并打通慢权重、快权重与智能体外部记忆的三层记忆谱系。
image: ""
tags:
  - 深度学习
  - 前沿AI
  - TTT
  - 快权重
category: 深度学习
draft: false
slug: 前沿深度学习/02-Test-Time-Training、快权重与在线记忆架构
lang: zh_CN
---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [← 上一章](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/01-Looped-Transformer%E3%80%81%E5%BE%AA%E7%8E%AF%E6%B7%B1%E5%BA%A6%E4%B8%8E%E6%BD%9C%E7%A9%BA%E9%97%B4%E6%8E%A8%E7%90%86/) · [下一章 →](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/03-%E5%89%8D%E6%B2%BF%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%9E%B6%E6%9E%84%E3%80%81%E7%A8%80%E7%96%8F-MoE-%E4%B8%8E%E9%AB%98%E6%95%88%E6%B3%A8%E6%84%8F%E5%8A%9B%E7%B3%BB%E7%BB%9F/)

## 上下文拉到 100 万 token，为什么 KV-Cache 存不下、普通线性注意力又记不准？

先算一笔硬账。假设你正在部署一个 70B 级别的现代大模型：80 层、每层 8 个 GQA KV 头、单头维度 $d_h = 128$、BF16（2 字节）。现在一个代码 Agent 把整个仓库和调试日志塞进上下文，序列长度拉到 $T = 10^6$ token：

1. **精确 Softmax KV-Cache 的账单**：每个 token 要存 $K$ 和 $V$ 两份向量，单 token 占用
   $$
   2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB}.
   $$
   乘上 $10^6$ 个 token，光**单条请求**的 KV-Cache 就要吃掉 **$327.68\text{ GB}$（约 $305.2\text{ GiB}$）显存**！更要命的是解码阶段每吐出 1 个新 token，GPU 都要把这三百多 GB 从 HBM 完整搬运一遍——显存和单步带宽都是 $O(T)$ 线性膨胀。
2. **压缩成定长矩阵状态的账单**：如果把整段历史压进每个头一张 $128 \times 128$ 的状态矩阵 $S_t \in \mathbb{R}^{d_h \times d_h}$，整网 80 层总共只占
   $$
   80 \times 8 \times 128 \times 128 \times 2\text{ B} = 20.97\text{ MB} = 20\text{ MiB}.
   $$
   比 100 万 token 的 KV-Cache 足足小了 **$\frac{2T}{d_h} = 15{,}625$ 倍**，而且哪怕上下文长到一千万 token，单步解码依然是 $O(1)$！

那为什么 2020 年就提出的普通线性注意力（Linear Attention）没能直接干掉 Transformer？原因很骨感：**一块定长矩阵本质上是有损关联记忆。普通线性注意力只会“往里叠、不会擦”，新事实盖不掉旧事实，非正交的键一多直接互相串台，长程精确回忆立刻崩盘。**

这一章顺着一条极干净的演化主线，不跳步把当代在线记忆架构彻底拆穿：**线性注意力与快权重对偶** $\to$ **DeltaNet / Gated DeltaNet 的秩一擦写与分块 WY 并行化** $\to$ **TTT-Linear / TTT-MLP 与 Titans 的测试时梯度下降与惊奇度门控** $\to$ **ICL 隐式梯度下降证明与“慢权重—快权重—外部情景记忆”三层记忆谱系**。

拿出纸笔，每个公式和手算反例我们都当场验算到底。

---

## 1．线性注意力与快权重的数学对偶：为什么“只加不擦”必撞容量墙？

先把 Softmax 拿掉，看最干净的因果无归一化线性注意力（如果你加了核特征映射 $\phi(q), \phi(k)$，只需把下面的 $q_t, k_t$ 理解成映射后的特征向量即可）。设键向量 $k_t \in \mathbb{R}^{d_k}$、查询向量 $q_t \in \mathbb{R}^{d_k}$、值向量 $v_t \in \mathbb{R}^{d_v}$ 都是列向量。在第 $t$ 步，并行注意力的写法是把当前 $q_t$ 去和历史上所有 $k_j$ 做内积，再加权求和 $v_j$：

$$
o_t = \sum_{j=1}^t (q_t^\top k_j)\, v_j.
$$

注意 $q_t^\top k_j = k_j^\top q_t$ 只是一个标量，它可以自由挪到 $v_j$ 右边。再用一次矩阵乘法结合律，把 $q_t$ 提到求和号外面：

$$
o_t
= \sum_{j=1}^t v_j (k_j^\top q_t)
= \left(\sum_{j=1}^t v_j k_j^\top\right) q_t
= S_t q_t.
$$

定义隐藏状态矩阵 $S_t := \sum_{j=1}^t v_j k_j^\top \in \mathbb{R}^{d_v \times d_k}$，立刻得到线性注意力的递推形式：

$$
\boxed{
S_t = S_{t-1} + v_t k_t^\top, \qquad S_0 = 0, \qquad o_t = S_t q_t.
}
$$

### 换一副眼镜：线性注意力 = 测试时在做的 1 步梯度下降！

上面这条公式看着像普通 RNN 递推，但 Schmidhuber 早在 1992 年的**快权重程序员（Fast Weight Programmer）**里就指出过一个极其深刻的等价视角：把状态矩阵 $S_t$ 看成一个**在推理现场实时更新的线性模型权重** $f(q; S) = S q$！

为这个快权重模型定义一个极简的内循环对齐损失（Inner Loss），衡量它在当前键值对 $(k_t, v_t)$ 上的输出与目标值有多贴近：

$$
\ell_{\text{lin}}(S;\, k_t, v_t) = -\langle S k_t,\, v_t \rangle = -v_t^\top S k_t = -\operatorname{tr}(S\, k_t v_t^\top).
$$

用 [线性代数 10 · 正定、矩阵微分与数值稳定性](/posts/%E6%95%B0%E5%AD%A6/%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0%E6%95%99%E7%A8%8B/10-%E6%AD%A3%E5%AE%9A%E3%80%81%E7%9F%A9%E9%98%B5%E5%BE%AE%E5%88%86%E4%B8%8E%E6%95%B0%E5%80%BC%E7%A8%B3%E5%AE%9A%E6%80%A7/) 里的迹微分法则 $\nabla_S \operatorname{tr}(S A) = A^\top$，直接求关于 $S$ 的矩阵梯度：

$$
\nabla_S \ell_{\text{lin}}(S;\, k_t, v_t) = -(k_t v_t^\top)^\top = -v_t k_t^\top.
$$

以步长 $\eta = 1$ 做一步在线梯度下降：

$$
S_t = S_{t-1} - 1 \cdot \nabla_S \ell_{\text{lin}}(S_{t-1};\, k_t, v_t) = S_{t-1} + v_t k_t^\top.
$$

**这一眼直接把黑盒掀开了**：普通线性注意力根本就是最原始的 Hebbian 学习规则，但它的内循环损失 $\ell_{\text{lin}} = -\langle S k_t, v_t \rangle$ 有一个致命缺陷——**梯度 $-v_t k_t^\top$ 里压根不含 $S_{t-1}$**！也就是说，每次往记忆里写新数据时，它完全不看旧记忆里原本存了什么，闭着眼睛直接往上糊一层外积。

### 键干扰与 $N \le d_k$ 容量天花板：2D 手算反例

把 $N$ 对键值存进 $S_N = \sum_{j=1}^N v_j k_j^\top$，现在拿第 $i$ 个键 $k_i$ 去查询它对应的值：

$$
S_N k_i = \|k_i\|_2^2\, v_i + \underbrace{\sum_{j \ne i} (k_j^\top k_i)\, v_j}_{\text{串台干扰项}}.
$$

想要零干扰精确读出 $v_i$，必须要求任意不同键两两正交 $k_j^\top k_i = 0$。可是在 $\mathbb{R}^{d_k}$ 空间里，两两正交的非零向量最多只能有 **$d_k$ 个**！这就是线性关联记忆的硬天花板 $N \le d_k$。

更糟糕的是，哪怕还在 $d_k = 2$ 的小空间里，纯加法更新也会立刻撞上两类灾难性事故。**直接上 2D 数值反例：**

假设初始记忆里已经完美存进了两个正交键值对：
- $t=1$：$k_1 = (1, 0)^\top,\; v_1 = (2, 0)^\top$；
- $t=2$：$k_2 = (0, 1)^\top,\; v_2 = (0, 3)^\top$。

此时记忆矩阵是 $S_2 = v_1 k_1^\top + v_2 k_2^\top = \begin{pmatrix} 2 & 0 \\ 0 & 3 \end{pmatrix}$。查 $S_2 k_1 = (2, 0)^\top$、查 $S_2 k_2 = (0, 3)^\top$，干干净净。现在看第 3 步的两种常见场景：

- **翻车场景 A（覆写同一个键——旧幽灵阴魂不散）**：
  用户在对话后面改了变量值，把同一个键 $k_3 = k_1 = (1, 0)^\top$ 的值更新为 $v_3 = (5, 0)^\top$。
  纯加法线性注意力执行 $S_3^{\text{lin}} = S_2 + v_3 k_1^\top = \begin{pmatrix} 2 & 0 \\ 0 & 3 \end{pmatrix} + \begin{pmatrix} 5 & 0 \\ 0 & 0 \end{pmatrix} = \begin{pmatrix} 7 & 0 \\ 0 & 3 \end{pmatrix}$。
  再去查 $k_1$，读出来的是 **$(7, 0)^\top = v_1 + v_3$**，既不是旧值也不是新值！因为只加不擦，老账永远消不掉。

- **翻车场景 B（塞入第 3 个非正交键——超过容量天花板 $N = 3 > d_k = 2$）**：
  回到 $S_2 = \begin{pmatrix} 2 & 0 \\ 0 & 3 \end{pmatrix}$，现在来了第 3 个单位键 $k_3 = (0.6, 0.8)^\top$（满足 $0.6^2 + 0.8^2 = 1$），对应值 $v_3 = (1, 1)^\top$。
  纯加法线性注意力盲目叠加外积 $v_3 k_3^\top = \begin{pmatrix} 0.6 & 0.8 \\ 0.6 & 0.8 \end{pmatrix}$，得到：
  $$
  S_3^{\text{lin}} = \begin{pmatrix} 2.6 & 0.8 \\ 0.6 & 3.8 \end{pmatrix}.
  $$
  当场验收三个键的回忆结果：
  - 刚写进去的 $k_3$：$S_3^{\text{lin}} k_3 = \begin{pmatrix} 2.6 \times 0.6 + 0.8 \times 0.8 \\ 0.6 \times 0.6 + 3.8 \times 0.8 \end{pmatrix} = \begin{pmatrix} 2.2 \\ 3.4 \end{pmatrix}$，离真值 $(1, 1)^\top$ 差出十万八千里（欧氏误差 $\sqrt{1.2^2 + 2.4^2} = \sqrt{7.2} \approx \mathbf{2.683}$）！
  - 原先好端端的 $k_1$ 也被污染成 $(2.6, 0.6)^\top$，$k_2$ 被污染成 $(0.8, 3.8)^\top$。

病根一清二楚：**内循环损失里缺少“先读一下旧记忆、算算预测误差”的反馈回路。**

---

## 2．Delta Rule、DeltaNet 与 Gated DeltaNet：先擦再写，还能并行打满 GPU

既然普通线性注意力栽在内循环损失太偷懒，那就直接把内循环损失升级成正经的**关联回忆均方误差（Associative Recall MSE）**——这正是经典信号处理里的 Widrow–Hoff / LMS 规则，Schlag 等人（2021）将其引入快权重，Yang 等人（2024/2025）将其工程化为 **DeltaNet** 与 **Gated DeltaNet**。

### 从 MSE 损失零跳步推导出 Delta Rule

把第 $t$ 步的内循环目标写成让快权重 $S$ 预测 $k_t$ 尽量逼近真值 $v_t$：

$$
\ell_{\text{delta}}(S;\, k_t, v_t) = \frac{1}{2}\|S k_t - v_t\|_2^2 = \frac{1}{2}(S k_t - v_t)^\top (S k_t - v_t).
$$

对矩阵 $S$ 取一阶微分 $d\ell_{\text{delta}}$（保持列向量顺序，不跳一步）：

$$
\begin{aligned}
d\ell_{\text{delta}}
&= (S k_t - v_t)^\top (dS\, k_t) \\
&= \operatorname{tr}\!\Big((S k_t - v_t)^\top dS\, k_t\Big) \\
&= \operatorname{tr}\!\Big(k_t (S k_t - v_t)^\top dS\Big).
\end{aligned}
$$

对照迹微分定义 $d\ell = \operatorname{tr}\big((\nabla_S \ell)^\top dS\big)$，立刻读出精确梯度：

$$
\nabla_S \ell_{\text{delta}}(S;\, k_t, v_t) = \Big(k_t (S k_t - v_t)^\top\Big)^\top = (S k_t - v_t) k_t^\top.
$$

现在从旧状态 $S_{t-1}$ 出发，沿着负梯度走一步数据依赖步长 $\beta_t$（由当前 token 动态预测，如 $\beta_t = \sigma(w_\beta^\top x_t)$）：

$$
S_t
= S_{t-1} - \beta_t (S_{t-1} k_t - v_t) k_t^\top
= S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top.
$$

把含 $S_{t-1}$ 的两项合并，就露出 **Delta Rule（DeltaNet）** 著名的双面写法：

$$
\boxed{
S_t
= S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top
= S_{t-1} + \beta_t\big(v_t - S_{t-1} k_t\big) k_t^\top.
}
$$

这两种等价写法各自对应一种极清澈的几何直觉：

1. **右边（残差纠错视角）**：先拿当前的键 $k_t$ 去查旧记忆 $\hat{v}_t = S_{t-1} k_t$，算出缺口 $\Delta v_t = v_t - \hat{v}_t$，只把**还没记准的那部分残差**写进 $k_t$ 方向。如果旧记忆本来就答对了（$S_{t-1} k_t = v_t$），这一步更新量严格为零。
2. **左边（Householder 风格秩一“先擦再写”视角）**：实操中 DeltaNet 强制对键做 $\ell_2$ 归一化（$\|k_t\|_2 = 1$）。回忆 [线性代数 06 · 内积、正交与最近点](/posts/%E6%95%B0%E5%AD%A6/%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0%E6%95%99%E7%A8%8B/06-%E5%86%85%E7%A7%AF%E3%80%81%E6%AD%A3%E4%BA%A4%E4%B8%8E%E6%9C%80%E8%BF%91%E7%82%B9/)，$P_{k_t^\perp} = I - k_t k_t^\top$ 正好是往 $k_t$ 正交补空间投影的算子！
   - 当 $\beta_t = 1$ 时，$S_{t-1}(I - k_t k_t^\top)$ **外科手术般精准擦掉**旧记忆在 $k_t$ 方向的分量，而对任何正交方向 $u \perp k_t$ 有 $(I - k_t k_t^\top)u = u$，**一根汗毛都不动**；紧接着 $+ v_t k_t^\top$ 把新值严丝合缝填进去。
   - **顺带看一眼特征谱**：当 $\|k_t\|_2 = 1$ 时，转移矩阵 $I - \beta_t k_t k_t^\top$ 有 $d_k - 1$ 个特征值等于 $1$（落在 $k_t^\perp$ 上），唯一剩下的特征值落在 $k_t$ 方向，等于 $1 - \beta_t$。只要 $\beta_t \in [0, 2]$，谱范数就恒为 $1$（永不爆炸！）。更有意思的是，如果允许 $\beta_t \in (1, 2]$（例如把 sigmoid 乘 2），特征值 $1 - \beta_t$ 变成**负数**（$\beta_t = 2$ 时就是精确的 **Householder 镜像反射矩阵**）——这让模型能翻转状态符号，轻松拿下奇偶校验、群状态追踪（State Tracking）等传统纯正衰减对角 SSM（如 Mamba-1/2）天生做不动的任务！

### 原地复测同一个 2D 反例：Delta Rule 怎么化险为夷？

拿第 1 节一模一样的初始矩阵 $S_2 = \begin{pmatrix} 2 & 0 \\ 0 & 3 \end{pmatrix}$，把更新规则换成 $\beta_3 = 1$ 的 Delta Rule：

- **复测场景 A（覆写 $k_1 = (1, 0)^\top$ 为 $v_3 = (5, 0)^\top$）**：
  - 先查旧值：$\hat{v}_3 = S_2 k_1 = (2, 0)^\top$；
  - 算残差：$v_3 - \hat{v}_3 = (5, 0)^\top - (2, 0)^\top = (3, 0)^\top$；
  - 更新矩阵：$S_3^{\text{delta}} = \begin{pmatrix} 2 & 0 \\ 0 & 3 \end{pmatrix} + \begin{pmatrix} 3 \\ 0 \end{pmatrix}(1, 0) = \begin{pmatrix} 5 & 0 \\ 0 & 3 \end{pmatrix}$。
  - 验收：$S_3^{\text{delta}} k_1 = \mathbf{(5, 0)^\top}$（旧值 $2$ 彻底清零，精确覆写！），同时 $S_3^{\text{delta}} k_2 = \mathbf{(0, 3)^\top}$（正交键 $k_2$ 零串台！）。

- **复测场景 B（写入第 3 个非正交单位键 $k_3 = (0.6, 0.8)^\top,\; v_3 = (1, 1)^\top$）**：
  - 先查旧值：$\hat{v}_3 = S_2 k_3 = \begin{pmatrix} 2 \times 0.6 \\ 3 \times 0.8 \end{pmatrix} = \begin{pmatrix} 1.2 \\ 2.4 \end{pmatrix}$；
  - 算残差：$v_3 - \hat{v}_3 = \begin{pmatrix} -0.2 \\ -1.4 \end{pmatrix}$；
  - 更新矩阵：
    $$
    S_3^{\text{delta}}
    = \begin{pmatrix} 2 & 0 \\ 0 & 3 \end{pmatrix} + \begin{pmatrix} -0.2 \\ -1.4 \end{pmatrix}(0.6,\; 0.8)
    = \begin{pmatrix} 2 - 0.12 & -0.16 \\ -0.84 & 3 - 1.12 \end{pmatrix}
    = \begin{pmatrix} 1.88 & -0.16 \\ -0.84 & 1.88 \end{pmatrix}.
    $$
  - 验收刚写进来的 $k_3$：
    $$
    S_3^{\text{delta}} k_3 = \begin{pmatrix} 1.88 \times 0.6 - 0.16 \times 0.8 \\ -0.84 \times 0.6 + 1.88 \times 0.8 \end{pmatrix} = \begin{pmatrix} 1.128 - 0.128 \\ -0.504 + 1.504 \end{pmatrix} = \begin{pmatrix} 1 \\ 1 \end{pmatrix}!
    $$
    误差从线性注意力的 $2.683$ 直接砸到 **$0$**！
  - 再验正交补方向 $k_3^\perp = (-0.8, 0.6)^\top$：更新前 $S_2 k_3^\perp = (-1.6, 1.8)^\top$，更新后 $S_3^{\text{delta}} k_3^\perp = (-1.504 - 0.096,\; 0.672 + 1.128)^\top = (-1.6, 1.8)^\top$——**原封不动**！
  - 当然，线性代数铁律没法打破：$2 \times 2$ 矩阵的自由度就那么多，硬塞 3 个互不兼容的线性约束，$S_3^{\text{delta}} k_1 = (1.88, -0.84)^\top$ 与 $S_3^{\text{delta}} k_2 = (-0.16, 1.88)^\top$ 必然要为 $k_3$ 让出一部分空间。但相比纯加法的失控爆炸，Delta Rule 做的恰好是**最小改动范数的在线正交投影**（几何上等价于 Kaczmarz 迭代法）。

![Hebbian 纯加法线性注意力与 DeltaNet 秩一先擦再写的 2D 几何对比：写入非正交单位键 k₃=(0.6,0.8)ᵀ 与目标 v₃=(1,1)ᵀ 时，Hebbian 串台导致误差 2.683，而 DeltaNet 沿 k₃ 残差修正零误差命中且保持正交补 k₃⊥ 方向 (-1.6,1.8)ᵀ 原封不动](/notes-assets/4a320ca8e9de83668259cc09.svg)

### Gated DeltaNet：为什么光有“秩一手术刀”还不够？

设想对话聊到一半，用户突然切话题——刚调试完一段 Python 异步代码，下一句让你改一份合同条款。此时整张 $128 \times 128$ 的记忆矩阵里塞满了旧话题的残留键值对。

纯 DeltaNet 的转移矩阵 $I - \beta_t k_t k_t^\top$ 每次只能擦掉 **1 个方向**（秩一更新）。要把 128 维旧记忆清干净，它得苦苦熬过 128 个互不正交的 token 才擦得完！

**Gated DeltaNet**（Yang et al., ICLR 2025；也是 Qwen3-Next / Qwen3.5 等 2026 前沿混合架构的核心线性层）用最克制的方式补上了这块短板——在 Householder 算子前面乘一个数据依赖的**全局遗忘门 $\alpha_t \in (0, 1)$**：

$$
\boxed{
S_t = \alpha_t S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top.
}
$$

把括号拆开对比一下：

$$
S_t = (\alpha_t S_{t-1}) - \beta_t\Big((\alpha_t S_{t-1}) k_t - v_t\Big) k_t^\top.
$$

它精准等价于**先对快权重做一步强度为 $(1-\alpha_t)$ 的权重衰减（Weight Decay），再对衰减后的状态执行一步 Delta MSE 梯度下降**！两个门各司其职、毫不打架：
- **话题切换 / 文档边界**：把 $\alpha_t$ 压小（如 $\alpha_t \to 0$），1 个 token 就能把整张旧记忆全局清空；
- **同话题内精确改变量**：保持 $\alpha_t \approx 1$、拉开 $\beta_t \in (0, 1]$，退化成外科手术式秩一覆写，不伤及其他无关事实；
- **遇到无信息量填充词**：$\alpha_t \approx 1,\; \beta_t \approx 0$，记忆稳稳锁死不动。

### 分块并行 WY 表示（Chunkwise WY）：如何把非交换递推塞进 GPU Tensor Core？

训练时有个硬骨头：普通线性注意力只是简单前缀和 $S_t = \sum v_j k_j^\top$，天然容易并行；可 DeltaNet 每步右乘的 $(I - \beta_t k_t k_t^\top)$ 彼此**不可交换**（$A_1 A_2 \ne A_2 A_1$）。如果按 token 写 `for t in range(T)` 串行循环，H100/B200 的 Tensor Core 99% 的算力都在空转！

解法直接借用了数值线性代数里经典的 **Householder WY 表示**（Bischof & Van Loan, 1987）。把长度为 $T$ 的序列切成若干大小为 $C$（如 $C = 64$）的块（Chunk）。聚焦单个块内局部编号 $r = 1, \dots, C$，块入口状态记为 $S_{[0]} \in \mathbb{R}^{d_v \times d_k}$。

**零跳步推导（先推纯 DeltaNet $\alpha_r = 1$，再一键挂上 $\alpha_r$）：**

把第 $r$ 步的残差写入向量简记为 $u_r := \beta_r (v_r - S_{r-1} k_r) \in \mathbb{R}^{d_v}$。根据 Delta Rule $S_r = S_{r-1} + u_r k_r^\top$，从 $S_{[0]}$ 逐项累加，立刻有：

$$
S_r = S_{[0]} + \sum_{i=1}^r u_i k_i^\top \qquad (r = 1, \dots, C).
$$

把 $S_{r-1} = S_{[0]} + \sum_{i=1}^{r-1} u_i k_i^\top$ 代回 $u_r$ 的定义里展开：

$$
u_r = \beta_r v_r - \beta_r S_{[0]} k_r - \beta_r \sum_{i=1}^{r-1} (k_i^\top k_r)\, u_i.
$$

把右边含 $u_i$ 的求和全部移到左边！注意 $k_i^\top k_r = k_r^\top k_i$：

$$
u_r + \sum_{i=1}^{r-1} \big(\beta_r k_r^\top k_i\big)\, u_i = \beta_r v_r - S_{[0]}(\beta_r k_r).
$$

**最惊艳的一步来了**：这条关于 $u_1, \dots, u_C$ 的方程是**完全线性**的，而且它的系数矩阵与块入口状态 $S_{[0]}$ 毫无关系！所以把 $u_r$ 线性拆成两半：$u_r = \tilde{u}_r - S_{[0]} w_r$，其中 $\tilde{u}_r \in \mathbb{R}^{d_v}$ 和 $w_r \in \mathbb{R}^{d_k}$ 各自独立满足同一个下三角线性方程组：

$$
\tilde{u}_r + \sum_{i=1}^{r-1} \big(\beta_r k_r^\top k_i\big)\,\tilde{u}_i = \beta_r v_r,
\qquad
w_r + \sum_{i=1}^{r-1} \big(\beta_r k_r^\top k_i\big)\, w_i = \beta_r k_r.
$$

（你可以当场把 $u_i = \tilde{u}_i - S_{[0]} w_i$ 塞回原式验证，左边和右边严丝合缝相等！）

现在把块内所有 token 按行拼成矩阵：$\mathbf{Q}, \mathbf{K}, \mathbf{W} \in \mathbb{R}^{C \times d_k}$，$\mathbf{V}, \tilde{\mathbf{U}}, \mathbf{U} \in \mathbb{R}^{C \times d_v}$（第 $r$ 行分别是 $q_r^\top, k_r^\top, w_r^\top, v_r^\top, \tilde{u}_r^\top, u_r^\top$），定义 $C \times C$ **严格下三角矩阵** $L = \operatorname{strictLower}\!\big(\operatorname{diag}(\beta)\,\mathbf{K}\mathbf{K}^\top\big)$（即 $r > i$ 时 $L_{ri} = \beta_r k_r^\top k_i$，其余为 $0$）。整个方程组压缩成两行极美的矩阵式：

$$
\boxed{
T_{\text{WY}} := (I + L)^{-1}, \qquad
\mathbf{W} = T_{\text{WY}}\big(\operatorname{diag}(\beta)\,\mathbf{K}\big), \qquad
\tilde{\mathbf{U}} = T_{\text{WY}}\big(\operatorname{diag}(\beta)\,\mathbf{V}\big).
}
$$

有了与历史状态完全解耦的 $\mathbf{W}$ 和 $\tilde{\mathbf{U}}$，所有块都可以**全序列同时并行**算完它们！随后每个块拿到入口状态 $S_{[0]}$ 后，只需做两记满载 Tensor Core 的稠密矩阵乘（GEMM）：

1. **修正伪值并更新块末状态**：令 $\mathbf{U} = \tilde{\mathbf{U}} - \mathbf{W} S_{[0]}^\top$（其第 $i$ 行就是 $u_i^\top = \tilde{u}_i^\top - w_i^\top S_{[0]}^\top$），块末状态一步跨过 $C$ 个 token：
   $$
   S_{[C]}
   = S_{[0]} + \mathbf{U}^\top \mathbf{K}
   = S_{[0]}\big(I - \mathbf{W}^\top \mathbf{K}\big) + \tilde{\mathbf{U}}^\top \mathbf{K}.
   $$
   看中间括号里的 $I - \mathbf{W}^\top \mathbf{K}$——它正好就是 $C$ 个秩一转移矩阵的连乘积 $\prod_{j=1}^C (I - \beta_j k_j k_j^\top)$ 的 **WY 压缩表示**！
2. **并行输出块内全部 $C$ 个 token**：由 $o_r = S_r q_r = S_{[0]} q_r + \sum_{i=1}^r (q_r^\top k_i)\, u_i$，写成行向量矩阵就是一条带因果掩码 $\operatorname{Mask}(\cdot)$（保留 $r \ge i$）的伪注意力公式：
   $$
   \boxed{
   \mathbf{O} = \mathbf{Q} S_{[0]}^\top + \Big(\operatorname{Mask}(\mathbf{Q}\mathbf{K}^\top)\Big)\mathbf{U}, \qquad \mathbf{U} = \tilde{\mathbf{U}} - \mathbf{W} S_{[0]}^\top.
   }
   $$

**手算一个小块（$C = 2$）验算 WY 是否与逐 token 递推一分不差：**
取块入口 $S_{[0]} = \begin{pmatrix} 0 & 0 \\ 0 & 3 \end{pmatrix}$（存着 $k_2=(0,1)^\top \mapsto (0,3)^\top$），块内喂入 2 个 token（$\beta_1 = \beta_2 = 1$）：
- Token 1：$k_1 = (1, 0)^\top,\; v_1 = (2, 0)^\top$（做完这步刚好变回前面反例的 $S_2$）；
- Token 2：$k_2 = (0.6, 0.8)^\top,\; v_2 = (1, 1)^\top$（按前面逐 token 算过，终点必须是 $S_3^{\text{delta}} = \begin{pmatrix} 1.88 & -0.16 \\ -0.84 & 1.88 \end{pmatrix}$）。

用 WY 配方一口气算：
1. 算下三角 $L$：唯一非零项 $L_{21} = \beta_2 (k_2^\top k_1) = 1 \times 0.6 = 0.6$，故 $I + L = \begin{pmatrix} 1 & 0 \\ 0.6 & 1 \end{pmatrix}$，求逆得 $T_{\text{WY}} = \begin{pmatrix} 1 & 0 \\ -0.6 & 1 \end{pmatrix}$。
2. 并行算 $\mathbf{W}$ 与 $\tilde{\mathbf{U}}$：
   $$
   \mathbf{W} = \begin{pmatrix} 1 & 0 \\ -0.6 & 1 \end{pmatrix}\begin{pmatrix} 1 & 0 \\ 0.6 & 0.8 \end{pmatrix} = \begin{pmatrix} 1 & 0 \\ 0 & 0.8 \end{pmatrix},
   \qquad
   \tilde{\mathbf{U}} = \begin{pmatrix} 1 & 0 \\ -0.6 & 1 \end{pmatrix}\begin{pmatrix} 2 & 0 \\ 1 & 1 \end{pmatrix} = \begin{pmatrix} 2 & 0 \\ -0.2 & 1 \end{pmatrix}.
   $$
3. 代入入口状态算 $\mathbf{U} = \tilde{\mathbf{U}} - \mathbf{W} S_{[0]}^\top$：
   $$
   \mathbf{W} S_{[0]}^\top = \begin{pmatrix} 1 & 0 \\ 0 & 0.8 \end{pmatrix}\begin{pmatrix} 0 & 0 \\ 0 & 3 \end{pmatrix} = \begin{pmatrix} 0 & 0 \\ 0 & 2.4 \end{pmatrix}
   \implies
   \mathbf{U} = \begin{pmatrix} 2 & 0 \\ -0.2 & -1.4 \end{pmatrix}.
   $$
4. 算块末状态 $S_{[2]} = S_{[0]} + \mathbf{U}^\top \mathbf{K}$：
   $$
   S_{[2]} = \begin{pmatrix} 0 & 0 \\ 0 & 3 \end{pmatrix} + \begin{pmatrix} 2 & -0.2 \\ 0 & -1.4 \end{pmatrix}\begin{pmatrix} 1 & 0 \\ 0.6 & 0.8 \end{pmatrix}
   = \begin{pmatrix} 0 & 0 \\ 0 & 3 \end{pmatrix} + \begin{pmatrix} 1.88 & -0.16 \\ -0.84 & -1.12 \end{pmatrix}
   = \begin{pmatrix} 1.88 & -0.16 \\ -0.84 & 1.88 \end{pmatrix}!
   $$
小数点后无穷位精确一致。

#### 带遗忘门的 Gated DeltaNet 分块 WY 完整推导（Log-Cumsum 稳定版）

现在把全局遗忘门 $\alpha_r \in (0, 1]$ 正式挂回块内递推，绝不跳步。块内第 $r \in \{1, \dots, C\}$ 步的 Gated DeltaNet 递推写成：

$$
S_r = \alpha_r S_{r-1}\big(I - \beta_r k_r k_r^\top\big) + \beta_r v_r k_r^\top
= \alpha_r S_{r-1} + u_r k_r^\top,
\qquad
u_r := \beta_r\big(v_r - \alpha_r S_{r-1} k_r\big).
$$

定义**块内对数累积衰减（Log-Cumsum）**：

$$
\gamma_r := \sum_{m=1}^r \log \alpha_m \le 0 \quad (\gamma_0 := 0),
\qquad
\text{使得} \quad e^{\gamma_r} = \prod_{m=1}^r \alpha_m,
\quad
e^{\gamma_r - \gamma_i} = \prod_{m=i+1}^r \alpha_m \in (0, 1]\;(r \ge i).
$$

将 $S_r = \alpha_r S_{r-1} + u_r k_r^\top$ 从块入口 $S_{[0]}$ 展开：

$$
S_r = e^{\gamma_r} S_{[0]} + \sum_{i=1}^r e^{\gamma_r - \gamma_i}\, u_i k_i^\top.
$$

两边对 $r-1$ 乘以 $\alpha_r = e^{\gamma_r - \gamma_{r-1}}$，立得 $\alpha_r S_{r-1} = e^{\gamma_r} S_{[0]} + \sum_{i=1}^{r-1} e^{\gamma_r - \gamma_i}\, u_i k_i^\top$。代回 $u_r = \beta_r v_r - \beta_r (\alpha_r S_{r-1}) k_r$，并把左侧所有含 $u_i$ 的项移到左边：

$$
u_r + \sum_{i=1}^{r-1} \underbrace{\beta_r e^{\gamma_r - \gamma_i}(k_r^\top k_i)}_{L_{ri}}\, u_i
= \beta_r v_r - S_{[0]}\big(\beta_r e^{\gamma_r} k_r\big).
$$

这依然是与 $S_{[0]}$ 完全解耦的线性下三角方程组！令 $u_r = \tilde{u}_r - S_{[0]} w_r$，定义严格下三角矩阵 $L \in \mathbb{R}^{C \times C}$（$r > i$ 时 $L_{ri} = \beta_r e^{\gamma_r - \gamma_i}(k_r^\top k_i)$，其余为 $0$）及因果衰减矩阵 $\Gamma_{ri} = e^{\gamma_r - \gamma_i}\;(r \ge i)$，整套 **Gated DeltaNet Chunkwise WY** 精确公式如下：

$$
\boxed{
\begin{aligned}
T_{\text{WY}} &:= (I + L)^{-1},
& \mathbf{W} &= T_{\text{WY}}\big(\operatorname{diag}(\beta e^\gamma)\,\mathbf{K}\big),
& \tilde{\mathbf{U}} &= T_{\text{WY}}\big(\operatorname{diag}(\beta)\,\mathbf{V}\big), \\
\mathbf{U} &= \tilde{\mathbf{U}} - \mathbf{W} S_{[0]}^\top,
& S_{[C]} &= e^{\gamma_C} S_{[0]} + \mathbf{U}^\top \operatorname{diag}\!\big(e^{\gamma_C - \gamma}\big)\mathbf{K},
& \mathbf{O} &= \operatorname{diag}(e^\gamma)\mathbf{Q} S_{[0]}^\top + \Big(\operatorname{Mask}\big(\mathbf{Q}\mathbf{K}^\top \odot \mathbf{\Gamma}\big)\Big)\mathbf{U}.
\end{aligned}
}
$$

**为什么必须走对数前缀和 $\gamma_r - \gamma_i$，而绝对不能直接算 $g_r / g_i$？**
- 若直接连乘 $g_r = \prod_{m=1}^r \alpha_m$ 再做除法 $g_r / g_i$，只要话题切换处出现几个极小遗忘门（如 $\alpha_m = 10^{-3}$）或在 $C=64$ 块内持续衰减（如 $0.7^{64} \approx 1.2 \times 10^{-10}$），BF16/FP16 下 $g_r$ 瞬间下溢为 $0.0$，除法 $g_r / g_i = 0 / 0$ 立刻爆出 `NaN`；
- 在 FP32 对数空间里先做前缀和 `gamma = log_alpha.cumsum(-1)`，再取下三角差值 $\gamma_r - \gamma_i \le 0$，**且在取 `exp()` 之前先把上三角掩码置为 $-\infty$**（防止上三角出现 $\gamma_r - \gamma_i \gg 0$ 导致 `exp(+large) = inf`、乘以 $0$ 掩码反手变 `NaN`），即可严格保证所有衰减系数落在 $(0, 1]$，彻底根除下溢与上溢。

**随手验证带衰减的 $C=2$ 数值样例**：沿用上文的 $S_{[0]} = \begin{pmatrix}0 & 0\\ 0 & 3\end{pmatrix}$ 与相同的两组 $(k_r, v_r, \beta_r=1)$，加入遗忘门 $\alpha_1 = \alpha_2 = 0.5$（于是 $e^{\gamma_1}=0.5,\; e^{\gamma_2}=0.25$）：
- $L_{21} = 1 \times \frac{0.25}{0.5} \times 0.6 = 0.3 \implies T_{\text{WY}} = \begin{pmatrix}1 & 0\\ -0.3 & 1\end{pmatrix}$；
- $\mathbf{W} = T_{\text{WY}}\begin{pmatrix}0.5 & 0\\ 0.15 & 0.2\end{pmatrix} = \begin{pmatrix}0.5 & 0\\ 0 & 0.2\end{pmatrix}$，$\tilde{\mathbf{U}} = T_{\text{WY}}\begin{pmatrix}2 & 0\\ 1 & 1\end{pmatrix} = \begin{pmatrix}2 & 0\\ 0.4 & 1\end{pmatrix}$；
- $\mathbf{U} = \tilde{\mathbf{U}} - \mathbf{W} S_{[0]}^\top = \begin{pmatrix}2 & 0\\ 0.4 & 0.4\end{pmatrix}$，$e^{\gamma_2 - \gamma} = (0.5,\; 1.0)^\top$；
- 块末状态 $S_{[2]} = 0.25\begin{pmatrix}0 & 0\\ 0 & 3\end{pmatrix} + \begin{pmatrix}2 & 0.4\\ 0 & 0.4\end{pmatrix}\begin{pmatrix}0.5 & 0\\ 0.6 & 0.8\end{pmatrix} = \begin{pmatrix}1.24 & 0.32\\ 0.24 & 1.07\end{pmatrix}$，与逐 token 递推 $S_1 = \begin{pmatrix}2 & 0\\ 0 & 1.5\end{pmatrix} \to S_2 = \begin{pmatrix}1.24 & 0.32\\ 0.24 & 1.07\end{pmatrix}$ 精确一致。

![Gated DeltaNet 分块并行 WY 计算流架构图：Stage 1 全序列 N=T/C 块并行计算对数累积衰减与下三角求逆得到 W 与 Ũ；Stage 2 仅需 N 步块间 GEMM 更新状态 S；Stage 3 并行合并块间读出与块内因果伪注意力输出](/notes-assets/79b767bccd984d413c8c285d.svg)

#### Gated DeltaNet Chunkwise WY 前向 PyTorch 伪代码（附完整张量形状追踪）

```python
import torch
import torch.nn.functional as F

def gated_deltanet_chunkwise_wy(
    q: torch.Tensor,          # [B, H, T, D_k]
    k: torch.Tensor,          # [B, H, T, D_k] (内部执行 L2 归一化)
    v: torch.Tensor,          # [B, H, T, D_v]
    beta: torch.Tensor,       # [B, H, T], 范围 (0, 2)
    log_alpha: torch.Tensor,  # [B, H, T], 范围 (-inf, 0], log(alpha_t)
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, T, D_k = q.shape
    D_v = v.shape[-1]
    assert T % chunk_size == 0
    N, C = T // chunk_size, chunk_size

    # 1. 键归一化并切块 -> [B, H, N, C, D]
    k = F.normalize(k.float(), p=2, dim=-1)
    q_c = q.float().view(B, H, N, C, D_k)
    k_c = k.view(B, H, N, C, D_k)
    v_c = v.float().view(B, H, N, C, D_v)
    beta_c = beta.float().view(B, H, N, C)
    log_a_c = log_alpha.float().view(B, H, N, C)

    # 2. Stage 1: 全 N 块并行对数前缀和与下三角 WY 求逆（全部 FP32 防下溢）
    gamma = log_a_c.cumsum(dim=-1)                              # [B, H, N, C], <= 0
    gamma_diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)      # [B, H, N, C, C]
    strict_lower = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    causal_mask  = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)

    # 先掩码为 -inf 再 exp，彻底杜绝上三角 exp(+large)*0 = NaN
    decay_strict = torch.where(strict_lower, gamma_diff, float("-inf")).exp()  # [B, H, N, C, C]
    decay_causal = torch.where(causal_mask,  gamma_diff, float("-inf")).exp()  # [B, H, N, C, C]

    kk = torch.matmul(k_c, k_c.transpose(-1, -2))               # [B, H, N, C, C]
    L = beta_c.unsqueeze(-1) * decay_strict * kk                # [B, H, N, C, C]
    A = torch.eye(C, device=q.device, dtype=torch.float32) + L  # 单位下三角阵 (I + L)

    rhs_w = (beta_c * gamma.exp()).unsqueeze(-1) * k_c          # [B, H, N, C, D_k]
    rhs_u = beta_c.unsqueeze(-1) * v_c                          # [B, H, N, C, D_v]
    W       = torch.linalg.solve_triangular(A, rhs_w, upper=False, unitriangular=True)  # [B, H, N, C, D_k]
    U_tilde = torch.linalg.solve_triangular(A, rhs_u, upper=False, unitriangular=True)  # [B, H, N, C, D_v]

    # 3. Stage 2 & 3: 仅 N = T/C 步块间循环，每步全为 Tensor Core GEMM
    S = torch.zeros(B, H, D_v, D_k, device=q.device, dtype=torch.float32)  # [B, H, D_v, D_k]
    out_chunks = []
    for c in range(N):
        q_i, k_i = q_c[:, :, c], k_c[:, :, c]                   # [B, H, C, D_k]
        W_i, Ut_i = W[:, :, c], U_tilde[:, :, c]                # [B, H, C, D_k], [B, H, C, D_v]
        g_i = gamma[:, :, c]                                    # [B, H, C]

        # 伪值修正: U = U_tilde - W S^T
        U_i = Ut_i - torch.matmul(W_i, S.transpose(-1, -2))     # [B, H, C, D_v]

        # 块内并行输出: O = diag(e^gamma) Q S^T + (Q K^T * Gamma) U
        O_inter = g_i.exp().unsqueeze(-1) * torch.matmul(q_i, S.transpose(-1, -2))
        attn_i  = torch.matmul(q_i, k_i.transpose(-1, -2)) * decay_causal[:, :, c]  # [B, H, C, C]
        O_intra = torch.matmul(attn_i, U_i)                     # [B, H, C, D_v]
        out_chunks.append((O_inter + O_intra).to(q.dtype))

        # 块末状态跃迁: S_{[C]} = e^{gamma_C} S_{[0]} + U^T diag(e^{gamma_C - gamma}) K
        g_end = g_i[:, :, -1:]                                  # [B, H, 1]
        k_scaled = (g_end - g_i).exp().unsqueeze(-1) * k_i      # [B, H, C, D_k]
        S = g_end.exp().unsqueeze(-1) * S + torch.matmul(U_i.transpose(-1, -2), k_scaled)

    out = torch.stack(out_chunks, dim=2).reshape(B, H, T, D_v)  # [B, H, T, D_v]
    return out, S
```

这就是 Gated DeltaNet 既保留了线性复杂度、又把训练吞吐打满到接近 FlashAttention 的工程秘密：**把 $T$ 步串行缩减了 $C=64$ 倍，只剩 $T/C$ 次块间 GEMM，块内全是片上 SRAM 里的 $64 \times 64$ 单位下三角求解与稠密矩阵乘（生产实现 FLA / FlashLinearAttention 将块间循环与块内 GEMM 进一步融合为单支 Triton Kernel，省去中间 `W, U_tilde` 往返 HBM 的读写）。**

---

## 3．TTT-Linear / TTT-MLP 与 Titans：把隐藏状态升级为“测试时现场训练的神经网络”

站在第 2 节的肩膀上再退后一步看，一个更激进的念头呼之欲出：

既然普通线性注意力、DeltaNet 都是拿**线性模型** $f(k; S) = S k$ 当隐藏状态，在推理时对它做 1 步在线梯度下降——**那为什么非得把快权重限制成一张线性矩阵？干脆把隐藏状态本身换成一块小型神经网络 $f(\cdot; W_t)$，推理时直接对网络权重 $W_t$ 做梯度下降不就行了？**

这就是 **Test-Time Training（TTT）层**（Sun et al., 2024）与 **Titans 神经长时记忆**（Behrouz et al., 2025）开辟的新赛道。

### TTT-Linear 与 TTT-MLP：内循环小批量梯度下降与对偶并行

在 TTT 层里，模型对每个输入 token $x_t$ 用三组慢权重投影出三个视图：
- **训练输入视图（键）**：$k_t = \theta_K x_t$（相当于自监督任务里的低秩/损坏输入）；
- **训练标签视图（值）**：$v_t = \theta_V x_t$（要重构的目标语义）；
- **测试查询视图**：$q_t = \theta_Q x_t$。

隐藏状态不再是一个无名向量，而是内层小网络 $f(\cdot;\, W_t)$ 的实打实的参数 $W_t$：
- **TTT-Linear**：$f(k; W_t)$ 是一个线性层（工程上常带残差与 LayerNorm）；
- **TTT-MLP**：$f(k; W_t)$ 是一个带非线性激活（如 GELU/SiLU）的两层感知机 $W_t^{(2)} \sigma(W_t^{(1)} k)$！

一旦引入非线性激活，模型就彻底挣脱了第 1 节线性矩阵 $N \le d_k$ 的正交容量天花板——隐藏层神经元能像自适应的非线性特征槽一样把非正交的键切开，在同样字节数的状态下塞下远超线性的复杂关联。

内循环自监督损失仍然是重构均方误差：

$$
\ell(W;\, x_t) = \frac{1}{2}\big\|f(\theta_K x_t;\, W) - \theta_V x_t\big\|_2^2.
$$

推理时每读入数据，就现场执行一步梯度下降并立刻前向读出输出 $z_t$：

$$
\boxed{
W_t = W_{t-1} - \eta_t \nabla_W \ell(W_{t-1};\, x_t), \qquad z_t = f(\theta_Q x_t;\, W_t).
}
$$

**等等——非线性网络没法套用第 2 节的线性 WY 公式，训练时怎么并行？**
TTT 给出的解法非常干脆：**Mini-batch TTT（内循环小批量梯度下降）**。把序列按步长 $b$（如 $b = 16$ 或 $64$）切块，块内所有 $t = 1, \dots, b$ 个 token **共享同一个冻结的块初权重 $W_0$** 来并行计算梯度，再做因果累加更新：

$$
W_t = W_0 - \sum_{i=1}^t \eta_i \nabla_W \ell(W_0;\, x_i) \qquad (t = 1, \dots, b).
$$

拿 TTT-Linear（$f(k; W) = W k$）对比一下第 2 节的 DeltaNet，你能瞬间看穿两者的代数血缘：
- 令块初残差 $e_i := W_0 k_i - v_i$，则块内第 $i$ 步在 $W_0$ 处的梯度就是 $e_i k_i^\top$；
- 因果累加权重 $W_t = W_0 - \sum_{i=1}^t \eta_i e_i k_i^\top$，直接作用在 $q_t$ 上得到输出：
  $$
  z_t = W_t q_t = W_0 q_t - \sum_{i=1}^t \eta_i (q_t^\top k_i)\, e_i.
  $$
- 写成块矩阵（$\mathbf{E} = \mathbf{K} W_0^\top - \mathbf{V}$）：
  $$
  \mathbf{Z} = \mathbf{Q} W_0^\top - \Big(\operatorname{Mask}(\mathbf{Q}\mathbf{K}^\top)\,\operatorname{diag}(\eta)\Big)\mathbf{E},
  \qquad
  W_b = W_0 - \mathbf{E}^\top \operatorname{diag}(\eta)\,\mathbf{K}.
  $$

**对照第 2 节的 WY 公式看这一行**：
- Mini-batch TTT-Linear 块内全部冻结在 $W_0$ 上算梯度，**连 $(I+L)^{-1}$ 都省了**，直接退化成一层标准线性注意力 GEMM；
- 代价是块内后来的 token 看不到块内前面 token 的即时改写（近似小批量 SGD），而 DeltaNet 的 $(I+L)^{-1}$ 则是多花一点 $C \times C$ 三角求逆的成本，把块内**逐 token 实时梯度**精确还原了出来！

#### TTT-MLP 两层非线性网络的小批量对偶形式（Dual Form）零跳步推导

把内层快权重模型升级为带非线性激活 $\sigma$（如 SiLU/GELU）的两层感知机 $f(k; W_1, W_2) = W_2 \sigma(W_1 k)$（其中 $k, v, q \in \mathbb{R}^d$，$W_1 \in \mathbb{R}^{d_m \times d}$，$W_2 \in \mathbb{R}^{d \times d_m}$；工程中常在外部包裹残差与 LayerNorm）。如果直接按**原始形式（Primal Form）**为小批量内每个 $t = 1, \dots, b$ 显式物化一份权重拷贝 $W_1^{(t)}, W_2^{(t)}$，显存张量形状高达 `[B, H, T, d_m, d]`——拿 $B=8,\; H=32,\; T=8192,\; d=128,\; d_m=512$、BF16 算一笔账，光单层中间权重就要吃掉 $8 \times 32 \times 8192 \times 512 \times 128 \times 2\text{ B} = \mathbf{274.9\text{ GB}}$，当场 OOM！

**对偶形式（Dual Form）**用四记因果矩阵乘彻底消灭了中间权重物化：

1. **在冻结的块初权重 $(W_1^{(0)}, W_2^{(0)})$ 上一次性并行跑完块内前向与反向**（按行拼成 $\mathbf{K}, \mathbf{V}, \mathbf{Q} \in \mathbb{R}^{b \times d}$）：
   $$
   \mathbf{Z}_1 = \mathbf{K}(W_1^{(0)})^\top \in \mathbb{R}^{b \times d_m},
   \qquad
   \mathbf{X}_2 = \sigma(\mathbf{Z}_1) \in \mathbb{R}^{b \times d_m},
   \qquad
   \hat{\mathbf{V}} = \mathbf{X}_2 (W_2^{(0)})^\top \in \mathbb{R}^{b \times d}.
   $$
   对逐 token 均方误差 $\ell_i = \frac{1}{2}\|\hat{v}_i - v_i\|_2^2$ 求反向误差信号（每行对应一个 token 的上游梯度）：
   $$
   \mathbf{G}_2 = \hat{\mathbf{V}} - \mathbf{V} \in \mathbb{R}^{b \times d},
   \qquad
   \mathbf{G}_1 = (\mathbf{G}_2 W_2^{(0)}) \odot \sigma'(\mathbf{Z}_1) \in \mathbb{R}^{b \times d_m}.
   $$
   于是第 $i$ 个 token 对两层权重的梯度严格为秩一外积 $\nabla_{W_1}\ell_i = g_{1,i} k_i^\top$ 与 $\nabla_{W_2}\ell_i = g_{2,i} x_{2,i}^\top$，理论上第 $t$ 步的隐藏权重满足：
   $$
   W_1^{(t)} = W_1^{(0)} - \sum_{i=1}^t \eta_i g_{1,i} k_i^\top,
   \qquad
   W_2^{(t)} = W_2^{(0)} - \sum_{i=1}^t \eta_i g_{2,i} x_{2,i}^\top.
   $$
2. **第一层对偶读出（不物化 $W_1^{(t)}$）**：把 $W_1^{(t)}$ 直接作用到查询 $q_t$ 上，再利用标量内积结合律：
   $$
   z_{1,t}^{\text{out}} = W_1^{(t)} q_t = W_1^{(0)} q_t - \sum_{i=1}^t \eta_i (q_t^\top k_i)\, g_{1,i}
   \implies
   \mathbf{Z}_1^{\text{out}} = \mathbf{Q}(W_1^{(0)})^\top - \Big(\operatorname{Mask}(\mathbf{Q}\mathbf{K}^\top)\,\operatorname{diag}(\eta)\Big)\mathbf{G}_1,
   $$
   紧接着过逐元素非线性，得到第二层的测试时隐藏激活 $\mathbf{H}_2^{\text{out}} = \sigma(\mathbf{Z}_1^{\text{out}}) \in \mathbb{R}^{b \times d_m}$（第 $t$ 行为 $h_{2,t}^\top$）。
3. **第二层对偶读出（不物化 $W_2^{(t)}$）**：同样把 $W_2^{(t)}$ 作用到 $h_{2,t}$ 上：
   $$
   z_t = W_2^{(t)} h_{2,t} = W_2^{(0)} h_{2,t} - \sum_{i=1}^t \eta_i (h_{2,t}^\top x_{2,i})\, g_{2,i}
   \implies
   \boxed{
   \mathbf{Z}^{\text{out}} = \mathbf{H}_2^{\text{out}}(W_2^{(0)})^\top - \Big(\operatorname{Mask}\big(\mathbf{H}_2^{\text{out}}\mathbf{X}_2^\top\big)\,\operatorname{diag}(\eta)\Big)\mathbf{G}_2.
   }
   $$
4. **块末一次性提交权重更新**：仅在块尾执行两次 GEMM 推进到下一块：
   $$
   W_1^{(b)} = W_1^{(0)} - \mathbf{G}_1^\top \operatorname{diag}(\eta)\,\mathbf{K},
   \qquad
   W_2^{(b)} = W_2^{(0)} - \mathbf{G}_2^\top \operatorname{diag}(\eta)\,\mathbf{X}_2.
   $$

中间激活显存瞬间从 $O(T d_m d)$ 骤降到 $O(T(d + d_m) + b^2)$，与物化逐 token 权重的原始形式在浮点精度内完全等价！

#### Mini-Batch TTT-Linear 与 TTT-MLP 对偶形式 PyTorch 伪代码

```python
import torch
import torch.nn.functional as F

def ttt_linear_dual_forward(
    q: torch.Tensor,    # [B, H, T, D]
    k: torch.Tensor,    # [B, H, T, D]
    v: torch.Tensor,    # [B, H, T, D]
    eta: torch.Tensor,  # [B, H, T], 内循环学习率
    W0: torch.Tensor,   # [1, H, D, D], 元学习慢权重初值
    b: int = 64,        # mini-batch 块大小
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, T, D = q.shape
    N = T // b
    q_c, k_c, v_c = [x.view(B, H, N, b, D) for x in (q, k, v)]
    eta_c = eta.view(B, H, N, b)
    W = W0.expand(B, H, D, D).clone()                           # [B, H, D, D]

    outs = []
    for c in range(N):
        Q, K, V, e = q_c[:, :, c], k_c[:, :, c], v_c[:, :, c], eta_c[:, :, c]
        E = torch.matmul(K, W.transpose(-1, -2)) - V            # [B, H, b, D] 冻结 W 残差
        M = torch.tril(torch.matmul(Q, K.transpose(-1, -2))) * e.unsqueeze(-2)  # [B, H, b, b]
        Z = torch.matmul(Q, W.transpose(-1, -2)) - torch.matmul(M, E)           # [B, H, b, D]
        outs.append(Z)
        W = W - torch.matmul(E.transpose(-1, -2), e.unsqueeze(-1) * K)          # [B, H, D, D]
    return torch.stack(outs, dim=2).reshape(B, H, T, D), W


def ttt_mlp_dual_forward(
    q: torch.Tensor,    # [B, H, T, D]
    k: torch.Tensor,    # [B, H, T, D]
    v: torch.Tensor,    # [B, H, T, D]
    eta: torch.Tensor,  # [B, H, T]
    W1_0: torch.Tensor, # [1, H, D_m, D] (例如 D_m = 4 * D)
    W2_0: torch.Tensor, # [1, H, D, D_m]
    b: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, D = q.shape
    D_m = W1_0.shape[2]
    N = T // b
    q_c, k_c, v_c = [x.view(B, H, N, b, D) for x in (q, k, v)]
    eta_c = eta.view(B, H, N, b)
    W1 = W1_0.expand(B, H, D_m, D).clone()                      # [B, H, D_m, D]
    W2 = W2_0.expand(B, H, D, D_m).clone()                      # [B, H, D, D_m]

    outs = []
    for c in range(N):
        Q, K, V, e = q_c[:, :, c], k_c[:, :, c], v_c[:, :, c], eta_c[:, :, c]

        # 1. 冻结 (W1, W2) 并行前向 + 反向
        Z1 = torch.matmul(K, W1.transpose(-1, -2))              # [B, H, b, D_m]
        X2 = F.silu(Z1)                                         # [B, H, b, D_m]
        V_hat = torch.matmul(X2, W2.transpose(-1, -2))          # [B, H, b, D]
        G2 = V_hat - V                                          # [B, H, b, D]
        sig = torch.sigmoid(Z1)
        dsilu = sig * (1.0 + Z1 * (1.0 - sig))                  # SiLU 导数
        G1 = torch.matmul(G2, W2) * dsilu                       # [B, H, b, D_m]

        # 2. Layer 1 对偶读出（不物化 b 份 W1）
        M1 = torch.tril(torch.matmul(Q, K.transpose(-1, -2))) * e.unsqueeze(-2)      # [B, H, b, b]
        Z1_out = torch.matmul(Q, W1.transpose(-1, -2)) - torch.matmul(M1, G1)        # [B, H, b, D_m]
        H2_out = F.silu(Z1_out)                                                      # [B, H, b, D_m]

        # 3. Layer 2 对偶读出（不物化 b 份 W2）
        M2 = torch.tril(torch.matmul(H2_out, X2.transpose(-1, -2))) * e.unsqueeze(-2)# [B, H, b, b]
        Z_out = torch.matmul(H2_out, W2.transpose(-1, -2)) - torch.matmul(M2, G2)    # [B, H, b, D]
        outs.append(Z_out)

        # 4. 块末提交权重更新
        W1 = W1 - torch.matmul(G1.transpose(-1, -2), e.unsqueeze(-1) * K)            # [B, H, D_m, D]
        W2 = W2 - torch.matmul(G2.transpose(-1, -2), e.unsqueeze(-1) * X2)           # [B, H, D, D_m]

    return torch.stack(outs, dim=2).reshape(B, H, T, D), W1, W2
```

### Titans 神经长时记忆：把“梯度”升级成带遗忘门的惊奇度动量

纯 1 步 SGD $W_t = W_{t-1} - \eta_t \nabla \ell$ 有个经典短板：现实文本里，一个重要事件（比如一段报错堆栈、一个剧情反转）往往横跨好几个连续 token。如果第 1 个 token 触发了大梯度，紧接着第 2、3 个解释性 token 本身的瞬间梯度可能很小甚至发飘，纯无动量 SGD 立刻“松油门”，结果整件事只记了半截；同时，跑上百万 token 后没有遗忘机制，网络权重也会慢慢过载。

**Titans（Neural Long-Term Memory, LMM）** 给测试时优化器装上了两样标准装备——**动量（Momentum）与自适应权重衰减（Forgetting Gate）**。为了不与前两节的状态矩阵 $S_t$ 混淆，下面按原论文记神经记忆权重为 $M_t$，记**惊奇度动量**为 $S_t$：

$$
\boxed{
\begin{aligned}
S_t &= \eta_t S_{t-1} - \theta_t \nabla_M \ell(M_{t-1};\, x_t), \\
M_t &= (1 - \alpha_t) M_{t-1} + S_t.
\end{aligned}
}
$$

其中 $\eta_t \in [0, 1)$ 控制**历史惊奇度的延续衰减**，$\theta_t > 0$ 控制**当下惊奇度的写入步长**，$\alpha_t \in [0, 1)$ 是**遗忘门（权重衰减）**，三者全都是当前 token $x_t$ 的可学习函数！

为什么 Titans 把负梯度 $-\nabla_M \ell(M_{t-1}; x_t)$ 叫做**惊奇度门控（Surprise Gate）**？看一眼它的大小就全明白了：
- 拿线性特例 $\ell(M; k_t, v_t) = \frac{1}{2}\|M k_t - v_t\|_2^2$ 当镜子：$-\nabla_M \ell(M_{t-1}; x_t) = (v_t - M_{t-1} k_t) k_t^\top$。
- **陈词滥调 / 完全可预测的 token**：当前记忆已经能猜对它（$M_{t-1} k_t \approx v_t$），于是梯度 $\|\nabla_M \ell\| \approx 0$——**零惊奇度**！只要历史动量也平息了，这个 token 几乎不碰记忆权重，省出宝贵容量。
- **反常识 / 关键新事实的 token**：目标值 $v_t$ 狠狠打脸旧预测 $M_{t-1} k_t$，梯度模长瞬间飙升——**高惊奇度**！它不仅当下推着 $S_t$ 往新方向猛冲，而且靠 $\eta_t S_{t-1}$ 把这股写入惯性延续到接下来的几个 token，顺带把围绕这个惊奇事件的上下文一并巩固进记忆。
- **记忆过载或话题切换**：拉高 $\alpha_t$，$(1-\alpha_t) M_{t-1}$ 把陈旧权重整体收缩，腾出空间。

**手算一个 3 步 1D Titans 轨迹，亲眼看“惊奇度 + 动量 + 遗忘门”怎么配合：**
设最简标量记忆 $f(k; M) = M k$，损失 $\ell(M; k, v) = \frac{1}{2}(M k - v)^2$，梯度 $\nabla_M \ell = (M k - v) k$。初始 $M_0 = 0,\; S_0 = 0$，输入全取单位键 $k_t = 1$：

1. **$t = 1$（突发高惊奇事件）**：来了一个大目标 $v_1 = 4$，门控取 $\eta_1 = 0.5,\; \theta_1 = 0.5,\; \alpha_1 = 0$。
   - 梯度 $g_1 = (0 \times 1 - 4) \times 1 = -4$（高惊奇！）；
   - 动量 $S_1 = 0.5 \times 0 - 0.5 \times (-4) = \mathbf{2.0}$；
   - 记忆 $M_1 = (1 - 0) \times 0 + 2.0 = \mathbf{2.0}$。
2. **$t = 2$（瞬间梯度归零，但靠历史惊奇惯性继续巩固）**：设接下来一个 token 满足 $v_2 = 2$（恰好等于 $M_1 k_2 = 2$），门控不变 $\eta_2 = 0.5,\; \theta_2 = 0.5,\; \alpha_2 = 0$。
   - 梯度 $g_2 = (2.0 \times 1 - 2) \times 1 = \mathbf{0}$（当下零惊奇！如果是无动量 SGD，记忆会死死停在 $2.0$，永远追不上 $t=1$ 的真实强度 $4$）；
   - Titans 动量继续流转：$S_2 = 0.5 \times 2.0 - 0.5 \times 0 = \mathbf{1.0}$；
   - 记忆推进到：$M_2 = 2.0 + 1.0 = \mathbf{3.0}$！
3. **$t = 3$（话题切换，拉起遗忘门清空旧账）**：新话题目标掉回 $v_3 = 0$，门控拉高遗忘 $\alpha_3 = 0.5$，取 $\eta_3 = 0.5,\; \theta_3 = 0.25$。
   - 梯度 $g_3 = (3.0 \times 1 - 0) \times 1 = +3.0$；
   - 动量反转：$S_3 = 0.5 \times 1.0 - 0.25 \times 3.0 = 0.5 - 0.75 = \mathbf{-0.25}$；
   - 遗忘 + 动量合力：$M_3 = (1 - 0.5) \times 3.0 + (-0.25) = 1.5 - 0.25 = \mathbf{1.25}$——一步砍掉超过一半旧记忆。

#### Titans 的三大系统架构变体：MAC / MAG / MAL

单靠神经长时记忆（LMM）本身还不够完美：LMM 擅长把百万 token 压缩进动量权重，但缺乏局部精确逐字查表能力，也缺少跨样本通用的任务先验。Titans（Behrouz et al., 2025）为此引入了一组与输入无关的可学习**持久记忆 token（Persistent Memory）** $P \in \mathbb{R}^{N_p \times d}$（用来存任务级结构先验，缓解注意力汇聚效应），并给出三种将 **持久记忆 $P$ + 局部精确注意力（Attention / SWA）+ LMM** 拼接起来的完整架构变体：

1. **MAC（Memory as Context，记忆作上下文）**：将长序列切分成固定长度段 $x^{(t)}$。处理第 $t$ 段时，先用当前段查询**只读的**旧长时记忆 $h_t = M_{t-1}^*(q^{(t)})$（不更新权重），再把三段拼接成增强上下文 $\tilde{x}^{(t)} = [P \,\|\, h_t \,\|\, x^{(t)}]$ 送入段内全量因果 Softmax Attention 得到 $y_t$；随后用 $y_t$ 写回更新 LMM 得到 $M_t$，最终以更新后的记忆读出做门控输出 $o_t = y_t \odot M_t^*(y_t)$。
   - **权衡**：Attention 直接对历史检索槽 $h_t$ 做精确打分，**长程针捞与多跳推理精度最高**；代价是段内注意力的有效长度从 $C$ 拉长到 $N_p + N_h + C$，计算与显存开销偏高。
2. **MAG（Memory as a Gate，记忆作门控）**：在输入前拼上持久记忆 $\tilde{x} = [P \,\|\, x]$，随后分叉为**两条并行分支**——左路走窗口宽度为 $W$ 的精确**滑窗注意力（Sliding Window Attention, SWA）** 负责局部无损查表 $y_{\text{SWA}} = \operatorname{SWA}_W(\tilde{x})$；右路走在线 **LMM** 负责全序列长程压缩 $y_{\text{LMM}} = \operatorname{LMM}(\tilde{x})$；最后通过归一化非线性门控汇合：$o = \operatorname{Norm}(y_{\text{SWA}}) \odot \operatorname{Norm}(y_{\text{LMM}})$。
   - **权衡**：两路完全并行、KV-Cache 严格锁死在常数 $O(W)$，是**吞吐、显存与长程能力的工业甜点**；缺点是 SWA 无法直接对超出窗口 $W$ 的历史槽做二次注意力交互，超长程精确针捞略逊于 MAC。
3. **MAL（Memory as a Layer，记忆作独立层）**：把 LMM 和 SWA 改成最朴素的**串行堆叠**——先过 LMM 将长程历史压进隐藏特征 $y = \operatorname{LMM}([P \,\|\, x])$，再把 $y$ 送入滑窗注意力 $o = \operatorname{SWA}_W(y)$。
   - **权衡**：最容易直接套进现有混合架构（如 Mamba/DeltaNet + SWA 交替堆叠）的基础设施；但由于 SWA 只能看到经过 LMM 有损压缩后的特征流，形成串行信息瓶颈，在 Titans 论文的长上下文消融中精度最弱。

![Titans 神经长时记忆 MAC、MAG、MAL 三大架构变体对比：MAC 将持久记忆与检索结果拼入全注意力上下文，MAG 将滑窗注意力与 LMM 双路门控并联，MAL 将 LMM 与滑窗注意力串行堆叠](/notes-assets/5059bec7847e76cfd26447e7.svg)

### 外循环双层元学习：为什么随便算一步自监督梯度竟然能帮语言建模掉 Loss？

第一次见到 TTT 或 Titans，每个人都会冒出同一个尖锐问题：**内循环只是在拿 $k_t = \theta_K x_t$ 去拟合 $v_t = \theta_V x_t$，这套内部游戏跟预测下一个词（Next-Token Prediction）有什么关系？凭什么走一步内循环梯度，读出来的 $z_t = f(\theta_Q x_t; W_t)$ 就有用？**

答案正是 [优化与强化学习 04 · 双层优化、Stackelberg 博弈与协同进化动力学](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/04-%E5%8F%8C%E5%B1%82%E4%BC%98%E5%8C%96%E3%80%81Stackelberg-%E5%8D%9A%E5%BC%88%E4%B8%8E%E5%8D%8F%E5%90%8C%E8%BF%9B%E5%8C%96%E5%8A%A8%E5%8A%9B%E5%AD%A6/) 拆解过的**双层优化（Bilevel Optimization / 元学习）**！

把所有慢权重打包记为 $\Theta = (W_0,\; \theta_K,\; \theta_V,\; \theta_Q,\; \theta_\eta,\; \theta_\alpha)$，其中 $W_0$ 是每条序列开始时的快权重初始值。预训练阶段外循环真正求解的是一个嵌套双层问题：

$$
\boxed{
\min_{\Theta}\; \mathcal{L}_{\text{LM}}\!\Big(z_1(\Theta),\, \dots,\, z_T(\Theta)\Big)
\qquad \text{s.t.} \qquad
W_t = \mathcal{U}_\Theta\Big(W_{t-1},\, \nabla_W \ell\big(W_{t-1};\, \theta_K x_t, \theta_V x_t\big)\Big),\quad z_t = f(\theta_Q x_t;\, W_t).
}
$$

整个过程在两个时间尺度上咬合运转：
- **内循环（推理现场，毫秒级）**：快权重 $W_t$ 只看当前上下文流，按自监督规则 $\mathcal{U}_\Theta$ 做梯度下降，把长上下文压缩进权重里；
- **外循环（预训练阶段，跨万亿 token）**：对整个展开后的内循环计算图做**高阶反向传播（Gradients-through-Gradients，本质上是展开式双层超梯度）**，直接把下个 token 的交叉熵损失传回 $\Theta$。

#### 显式写出外循环“梯度穿梯度”链式法则：$\frac{d\mathcal{L}_{\text{LM}}}{d\theta_K}$ 里的二阶交叉项

为了不把“高阶反向传播”变成一句黑盒口号，我们直接对步长 $\eta_t$ 的内循环递推 $W_t = W_{t-1} - \eta_t \nabla_W \ell(W_{t-1};\, k_t, v_t)$（其中 $k_t = \theta_K x_t,\; z_t = f(\theta_Q x_t;\, W_t)$）求外循环损失 $\mathcal{L}_{\text{LM}}$ 关于慢权重 $\theta_K$ 的精确全导数。

记第 $t$ 步快权重的总伴随梯度为 $G_{W_t} := \frac{d\mathcal{L}_{\text{LM}}}{d W_t}$。逆时间反向传播时，$W_t$ 既直接决定当前输出 $z_t$，又作为下一步更新 $W_{t+1} = W_t - \eta_{t+1}\nabla_W\ell(W_t;\, k_{t+1}, v_{t+1})$ 的起点，因此 $G_{W_t}$ 满足带**二阶 Hessian–向量积（HVP）**的递推：

$$
G_{W_t}
= \underbrace{\frac{\partial \mathcal{L}_{\text{LM}}}{\partial z_t}\frac{\partial z_t}{\partial W_t}}_{\text{当前步读出梯度}}
+ G_{W_{t+1}}
- \underbrace{\eta_{t+1}\,\nabla^2_{WW}\ell(W_t;\, k_{t+1}, v_{t+1})\big[G_{W_{t+1}}\big]}_{\text{穿越内循环梯度的二阶 HVP 项}}.
$$

再通过全微分链式法则把所有步的伴随梯度汇总到 $\theta_K$，立刻暴露出核心的**混合二阶导数（交叉 Hessian / JVP 项）** $\nabla^2_{W, k}\ell$：

$$
\frac{d\mathcal{L}_{\text{LM}}}{d\theta_K}
= \sum_{t=1}^T \left\langle G_{W_t},\; \frac{\partial W_t}{\partial \theta_K}\right\rangle
= -\sum_{t=1}^T \eta_t \left\langle G_{W_t},\; \nabla^2_{W, k}\ell(W_{t-1};\, k_t, v_t)\,\frac{\partial(\theta_K x_t)}{\partial \theta_K}\right\rangle.
$$

拿 TTT-Linear 的均方损失 $\ell(W; k_t, v_t) = \frac{1}{2}\|W k_t - v_t\|_2^2$（$\nabla_W \ell = (W k_t - v_t) k_t^\top$，记残差 $e_t := W_{t-1} k_t - v_t$）当场把这两个二阶项拆成明牌矩阵乘：
- 伴随递推里的 HVP 项就是 $\nabla^2_{WW}\ell[G] = (G k_{t+1}) k_{t+1}^\top$，所以 $G_{W_t} = \frac{\partial \mathcal{L}_{\text{LM}}}{\partial z_t} q_t^\top + G_{W_{t+1}}\big(I - \eta_{t+1} k_{t+1} k_{t+1}^\top\big)$；
- 对 $d\operatorname{tr}(G_{W_t}^\top W_t) = -\eta_t \operatorname{tr}\!\Big(G_{W_t}^\top \big((W_{t-1}\, dk_t) k_t^\top + e_t\, dk_t^\top\big)\Big)$ 整理迹循环，读出精确的 $\theta_K$ 外循环梯度：

$$
\boxed{
\frac{\partial \mathcal{L}_{\text{LM}}}{\partial k_t}
= -\eta_t\Big(\underbrace{W_{t-1}^\top G_{W_t} k_t}_{\text{经 } W_{t-1}k_t \text{ 的混合二阶 JVP 项}} + \underbrace{G_{W_t}^\top (W_{t-1} k_t - v_t)}_{\text{经外积右因子 } k_t^\top \text{ 的项}}\Big),
\qquad
\frac{d\mathcal{L}_{\text{LM}}}{d\theta_K}
= \sum_{t=1}^T \frac{\partial \mathcal{L}_{\text{LM}}}{\partial k_t}\, x_t^\top.
}
$$

这条显式公式同时揭示了两个关键工程事实：第一，因为反向传播必须穿透内循环的梯度算子，训练时对每个小批量必须做 **Activation Checkpointing（重算块内前向/反向）**，否则保存二阶图会把显存瞬间撑爆；第二，伴随递推中连续乘积 $\prod_t (I - \eta_t \nabla^2_{WW}\ell)$ 一旦遇到未归一化的键或过大的 $\eta_t$，二阶梯度会沿序列长度指数爆炸！

于是外循环在万亿 token 的打磨下，亲手学会了四件“元技能”：
1. **$\theta_K, \theta_V$ 学会挑出什么值得记**——把噪声词过滤掉，只把决定后续预测的实体、变量绑定和逻辑结构编码成键值对；
2. **$\theta_Q$ 学会怎么提问**——构造能精准命中快权重记忆槽的查询；
3. **$W_0$ 学会站到一个“一步就能适配”的元初始化起点**（就像 MAML 一样）；
4. **$\theta_\eta, \theta_\alpha$ 学会控制学习率、动量与遗忘节奏**。

说白了，**TTT / Titans 不是让模型在测试时盲目自学，而是通过双层预训练，把“如何高效测试时自学”这件事本身学进了慢权重里。**

---

## 4．上下文学习（ICL）的隐式梯度下降与前沿 AI 的三层记忆谱系

读到这里，你可能会问：那标准 Transformer 根本没有显式快权重矩阵 $W_t$，为什么它在提示词里看几个例子就能直接学会新任务（In-Context Learning, ICL）？

答案把整张拼图彻底合龙了：**就算你不显式写快权重更新，一层线性自注意力前向传播本身，就已经在数学上精确等价于“对上下文样本做一步梯度下降”！**

### 严格证明：一层线性注意力 = 一步上下文线性回归梯度下降

考虑 von Oswald 等人（ICML 2023）的经典构造。假设提示词里给了 $N$ 个带标签的上下文样本 $(x_1, y_1), \dots, (x_N, y_N)$（其中 $x_i \in \mathbb{R}^d,\; y_i \in \mathbb{R}$），最后跟一个待预测测试点 $x_{\text{test}} \in \mathbb{R}^d$。

先看标准线性回归的**显式梯度下降**：定义上下文均方误差目标

$$
L(w) = \frac{1}{2}\sum_{i=1}^N (w^\top x_i - y_i)^2,
\qquad
\nabla_w L(w) = \sum_{i=1}^N (w^\top x_i - y_i)\, x_i.
$$

从 $w_0 = 0$ 出发，以步长 $\eta > 0$ 做 $l \to l+1$ 步梯度下降：

$$
w_{l+1} = w_l - \eta \sum_{i=1}^N (w_l^\top x_i - y_i)\, x_i.
$$

把任意点 $x_j$（既可以是训练点 $x_1,\dots,x_N$，也可以是测试点 $x_{N+1} := x_{\text{test}}$）的预测值 $w_l^\top x_j$ 写出来。记第 $l$ 步每个 token 对应的预测残差标量为 $u_j^{(l)} := w_l^\top x_j - y_j$（其中测试点规定 $y_{N+1} := 0$，所以 $u_{N+1}^{(l)} = w_l^\top x_{\text{test}}$ 就是我们要的预测值！）。在更新公式两边同时右乘 $x_j$ 并减去 $y_j$：

$$
\begin{aligned}
u_j^{(l+1)}
&= w_{l+1}^\top x_j - y_j \\
&= (w_l^\top x_j - y_j) - \eta \sum_{i=1}^N (w_l^\top x_i - y_i)(x_i^\top x_j) \\
&= u_j^{(l)} - \eta \sum_{i=1}^N (x_j^\top x_i)\, u_i^{(l)}.
\end{aligned}
$$

**现在把它原封不动塞进一层带残差连接的线性自注意力！** 把第 $l$ 层每个 token 拼成 $(d+1)$ 维列向量：

$$
e_i^{(l)} = \begin{pmatrix} x_i \\ u_i^{(l)} \end{pmatrix} \in \mathbb{R}^{d+1} \quad (i = 1, \dots, N),
\qquad
e_{N+1}^{(l)} = \begin{pmatrix} x_{\text{test}} \\ u_{N+1}^{(l)} \end{pmatrix}.
$$

初始输入（$l=0$，对应 $w_0 = 0$）正好就是现成的提示词：$e_i^{(0)} = \begin{pmatrix} x_i \\ -y_i \end{pmatrix}$，$e_{N+1}^{(0)} = \begin{pmatrix} x_{\text{test}} \\ 0 \end{pmatrix}$！

构造一组极其简单的 $(d+1) \times (d+1)$ 分块注意力权重矩阵（只让注意力汇集训练 token $i = 1, \dots, N$，即测试 token 不作为被注意的键）：

$$
W_Q = W_K = \begin{pmatrix} I_d & 0 \\ 0 & 0 \end{pmatrix},
\qquad
W_V = \begin{pmatrix} 0 & 0 \\ 0 & -\eta \end{pmatrix}.
$$

立刻算出查询、键和值：
- $q_j = W_Q e_j^{(l)} = \begin{pmatrix} x_j \\ 0 \end{pmatrix}$；
- $k_i = W_K e_i^{(l)} = \begin{pmatrix} x_i \\ 0 \end{pmatrix}$，于是注意力分数 $q_j^\top k_i = x_j^\top x_i$；
- $v_i = W_V e_i^{(l)} = \begin{pmatrix} 0 \\ -\eta\, u_i^{(l)} \end{pmatrix}$。

过一层带残差连接的线性自注意力：

$$
\boxed{
e_j^{(l+1)}
= e_j^{(l)} + \sum_{i=1}^N (q_j^\top k_i)\, v_i
= \begin{pmatrix} x_j \\ u_j^{(l)} \end{pmatrix} + \begin{pmatrix} 0 \\ -\eta \sum_{i=1}^N (x_j^\top x_i)\, u_i^{(l)} \end{pmatrix}
= \begin{pmatrix} x_j \\ w_{l+1}^\top x_j - y_j \end{pmatrix}.
}
$$

特别看第 1 层（$l=0 \to 1$）的测试 token $j = N+1$：

$$
u_{N+1}^{(1)} = 0 - \eta \sum_{i=1}^N (x_{\text{test}}^\top x_i)(-y_i) = \eta \sum_{i=1}^N y_i (x_i^\top x_{\text{test}}) = w_1^\top x_{\text{test}}.
$$

再进一步，把这一层连着堆叠 $L$ 层（或者直接放进上一章 [01 · Looped Transformer](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/01-Looped-Transformer%E3%80%81%E5%BE%AA%E7%8E%AF%E6%B7%B1%E5%BA%A6%E4%B8%8E%E6%BD%9C%E7%A9%BA%E9%97%B4%E6%8E%A8%E7%90%86/) 里把**同一层循环跑 $L$ 步**），前向传播就丝毫不差地执行了 **$L$ 步上下文梯度下降**！

**手算一个 2 层非正交小例子验证等价性：**
设 $d = 2$，真实权重 $w^* = (2, 3)^\top$，上下文给 2 个非正交样本：
- $x_1 = (1, 0)^\top,\; y_1 = 2$；
- $x_2 = (1, 1)^\top,\; y_2 = 5$；
- 测试查询 $x_{\text{test}} = (2, 1)^\top$（真值 $y_{\text{test}} = w^{*\top} x_{\text{test}} = 7$），取步长 $\eta = 0.5$。

- **路线 A（显式梯度下降 $w_0 = (0, 0)^\top$）**：
  - 第 1 步：$\nabla L(w_0) = (-2)\begin{pmatrix}1\\0\end{pmatrix} + (-5)\begin{pmatrix}1\\1\end{pmatrix} = \begin{pmatrix}-7\\-5\end{pmatrix} \implies w_1 = \begin{pmatrix}3.5\\2.5\end{pmatrix}$，预测 $w_1^\top x_{\text{test}} = 3.5 \times 2 + 2.5 \times 1 = \mathbf{9.5}$（训练集损失从 $14.5$ 骤降到 $1.625$）。
  - 第 2 步：在 $w_1$ 处残差为 $w_1^\top x_1 - y_1 = 1.5$、$w_1^\top x_2 - y_2 = 6 - 5 = 1.0$，故 $\nabla L(w_1) = 1.5\begin{pmatrix}1\\0\end{pmatrix} + 1.0\begin{pmatrix}1\\1\end{pmatrix} = \begin{pmatrix}2.5\\1.0\end{pmatrix} \implies w_2 = \begin{pmatrix}3.5 - 1.25\\2.5 - 0.5\end{pmatrix} = \begin{pmatrix}2.25\\2.0\end{pmatrix}$，预测 $w_2^\top x_{\text{test}} = 2.25 \times 2 + 2.0 \times 1 = \mathbf{6.5}$（损失再降到 $0.3125$，已逼近真值 $7$）。

- **路线 B（两层线性注意力前向，全程不显式存 $w$）**：
  内积矩阵 $x_i^\top x_k = \begin{pmatrix} 1 & 1 \\ 1 & 2 \end{pmatrix}$，测试内积 $(x_{\text{test}}^\top x_1,\; x_{\text{test}}^\top x_2) = (2, 3)$，初值 $u^{(0)} = (-2, -5)^\top,\; u_{\text{test}}^{(0)} = 0$。
  - 第 1 层：
    - $u_1^{(1)} = -2 - 0.5[1(-2) + 1(-5)] = -2 + 3.5 = 1.5$；
    - $u_2^{(1)} = -5 - 0.5[1(-2) + 2(-5)] = -5 + 6.0 = 1.0$；
    - $u_{\text{test}}^{(1)} = 0 - 0.5[2(-2) + 3(-5)] = \mathbf{9.5}$！
  - 第 2 层：
    - $u_{\text{test}}^{(2)} = 9.5 - 0.5[2(1.5) + 3(1.0)] = 9.5 - 3.0 = \mathbf{6.5}$！

两套计算分毫不差。至此，两条看似分道扬镳的路线——**Transformer 的上下文学习**与**快权重 / TTT 的在线优化**——在数学底层彻底汇合：前者把梯度下降藏在激活值与 $O(T^2)$ 注意力矩阵里，后者把梯度下降显式写进 $O(1)$ 尺寸的快权重参数里。

### 硬账横向对决：$d = 4096,\; L = 32,\; S = 128\text{K}$ 下的状态显存、解码带宽与 FLOPs

光谈复杂度符号 $O(1)$ vs $O(S)$ 很容易掩盖常数项差异。下面固定一台典型的 8B 级模型骨架（**隐藏维 $d = 4096$、层数 $L = 32$、注意力头数 $n_h = 32$、单头维 $d_h = 128$、序列长度 $S = 128\text{K} = 131{,}072$、统一按 BF16 = 2 字节/元素计，分块/小批量大小 $C = b = 64$**），把五种主流序列混合器（仅计序列混合核心状态与算子，不含各架构近似相同的线性投影与 FFN）的真实硬账摊到同一张表上：

| 架构与典型配置 | 单层状态尺寸 | 32 层总状态（$S=128\text{K}$） | 解码 HBM 流量/token（32 层状态） | Prefill 混合器 FLOPs（32 层，$128\text{K}$） | Decode 混合器 FLOPs/token（32 层） | 精确针捞与状态追踪特性 |
| --- | --- | --- | --- | --- | --- | --- |
| **Softmax GQA**<br>（$n_q=32,\; n_{\text{kv}}=8,\; d_h=128$） | **$512.0\text{ MiB}$** | **$16.00\text{ GiB}$** | **$16.00\text{ GiB}$**（只读全量 KV） | **$4{,}503.6\text{ TFLOPs}$** | **$68.72\text{ GFLOPs}$** | 无损精确查表；显存与解码带宽随 $S$ 线性爆炸 |
| **Mamba-2 (SSD)**<br>（$d_{\text{inner}}=8192,\; N=128,\; C=64$） | $2.00\text{ MiB}$ | $64.0\text{ MiB}$ | $128.0\text{ MiB}$（读+写） | $19.79\text{ TFLOPs}$ | $167.8\text{ MFLOPs}$ | 极低延迟；标量正衰减限制了非交换状态追踪 |
| **Gated DeltaNet**<br>（$n_h=32,\; d_k=d_v=128,\; C=64$） | **$1.00\text{ MiB}$** | **$32.0\text{ MiB}$** | **$64.0\text{ MiB}$**（读+写） | **$18.69\text{ TFLOPs}$** | **$117.4\text{ MFLOPs}$** | 秩一精确覆写 + 负谱（$\beta \in (1,2]$）强状态追踪；高熵随机串仍受 $32\text{ MiB}$ 熵上限约束 |
| **TTT-MLP**<br>（$n_h=32,\; d_h=128,\; d_m=512,\; b=64$） | $8.00\text{ MiB}$ | $256.0\text{ MiB}$ | $512.0\text{ MiB}$（读+写） | $134.14\text{ TFLOPs}$ | $939.5\text{ MFLOPs}$ | 非线性记忆容量高出线性 $8\times$；解码每 token 需读写 2 层快权重矩阵 |
| **Titans MAG**<br>（SWA $W=4096, n_{\text{kv}}=8$ $\parallel$ LMM 2L-MLP $d_m=256$ + 动量） | $24.00\text{ MiB}$<br>（SWA $16$ + LMM $8$） | $768.0\text{ MiB}$<br>（$0.75\text{ GiB}$） | $1.00\text{ GiB}$<br>（SWA 读 $512$ + LMM 读写 $512\text{ MiB}$） | $358.44\text{ TFLOPs}$<br>（SWA $281.5$ + LMM $77.0$） | $2.68\text{ GFLOPs}$ | $W=4096$ 内无损精确回忆 + 长程动量记忆；仍比 128K GQA 省 **$16\times$** 解码带宽 |

**核对表中核心公式（单层，乘 $L=32$ 即整网）**：
- **Softmax GQA**：状态 $= 2 n_{\text{kv}} S d_h \times 2\text{ B} = 512\text{ MiB}$；因果 Prefill $= 2 S^2 d \approx 140.74\text{ TFLOPs}$；Decode $= 4 S d \approx 2.147\text{ GFLOPs}$。
- **Mamba-2 (SSD)**：状态 $= d_{\text{inner}} N \times 2\text{ B} = 2\text{ MiB}$；Prefill $\approx S d_{\text{inner}}(4N + C) \approx 0.618\text{ TFLOPs}$；Decode $\approx 5 d_{\text{inner}} N \approx 5.24\text{ MFLOPs}$。
- **Gated DeltaNet**：状态 $= n_h d_h^2 \times 2\text{ B} = 1\text{ MiB}$；Chunkwise WY Prefill $\approx S d (6 d_h + 5 C) \approx 0.584\text{ TFLOPs}$；Decode $\approx 7 d d_h \approx 3.67\text{ MFLOPs}$。
- **TTT-MLP**：状态 $= n_h (2 d_m d_h) \times 2\text{ B} = 8\text{ MiB}$；Dual Prefill $\approx S n_h \big(14 d_h d_m + 2b(d_h + d_m)\big) \approx 4.192\text{ TFLOPs}$；Decode $\approx 14 n_h d_h d_m \approx 29.36\text{ MFLOPs}$。
- **Titans MAG**：状态 $= 2 n_{\text{kv}} W d_h \cdot 2\text{ B} + 2 n_h(2 d_m d_h) \cdot 2\text{ B} = 16 + 8 = 24\text{ MiB}$（LMM 同时存权重 $M$ 与同尺寸动量 $S$）；Prefill $\approx 4 S W d + S n_h(16 d_h d_m + 2b(d_h + d_m)) \approx 11.20\text{ TFLOPs}$。
- **精度工程注**：生产系统中 Gated DeltaNet 与 Mamba-2 常将循环状态 $S$ 保持为 **FP32**（状态体积与状态带宽翻倍，例如 Gated DeltaNet 整网变为 $64\text{ MiB}$ 状态 / $128\text{ MiB}$ 读写），即便如此在 $128\text{K}$ 上下文下仍比 BF16 GQA KV-Cache 省下 **$256\times$ 显存与 $128\times$ 解码带宽**！

### 前沿 AI 的三层记忆谱系：为什么 2026 的赢家是“混合架构 + 外部记忆”？

把慢权重、在线快权重和智能体外部存储摆到同一张坐标纸上，整套前沿 AI 记忆体系的分工立刻清澈见底：

| 记忆层级 | 代表机制 | 写入速度 | 推理读取开销 | 容量与精确性特征 | 跨会话持久化 |
| --- | --- | --- | --- | --- | --- |
| **第一层：慢权重（Slow Weights）** | 预训练 + RLVR 固化参数（FFN、投影矩阵） | 极慢（小时/天级离线训练） | $O(1)$ | 极高抽象与世界模型泛化；无法在单次会话中在线写入新事实 | 永久（直到下次训练） |
| **第二层：在线快权重（Fast Weights）** | Gated DeltaNet、TTT-Linear/MLP、Titans LMM | 实时（毫秒级，每 token / mini-batch 梯度更新） | $O(1)$ 显存与单步带宽 | 擅长消化百万 token 长程结构、状态追踪与风格适配；**受限于固定状态比特数，无法无损精确回忆任意高熵随机串** | 仅限当前上下文（除非显式持久化状态快照） |
| **第三层：外部情景与结构化记忆** | 对话日志、记忆笔记、互链 Wiki + 离线 Dreaming | 异步 / 会话间读写 | $O(\log N)$ 检索或按需加载 | 容量近乎无限，支持**逐字引用、溯源校验与纠错**；依赖检索路由与上下文注入管理 | 长期跨会话持久化 |

这张表一举解释了 2026 年大模型与智能体架构的两大工程共识：

1. **为什么前沿基础模型普遍走向“混合注意力（Hybrid Architecture）”？**
   纯快权重模型（哪怕强如 Gated DeltaNet 或 Titans）面对一条信息论铁律无可奈何：**Shannon 熵下界**决定了你不可能把超过状态总比特数的**不可压缩随机信息**（例如 50 万字合同里一串随机的 64 位 API Key 或某一条精确条款编号）无损塞进一个固定 $20\text{ MiB}$ 的压缩矩阵里。
   而全注意力 Softmax KV-Cache 恰恰是**非参数化的无损查表**——它把每个 token 原封不动存着。因此 2026 年的工业界甜点（例如 Qwen3-Next / Qwen3.5 的 3:1 Gated DeltaNet + Full Softmax 混合层，以及 Titans 的 MAC/MAG 将滑窗精确注意力与神经长时记忆并联）选择让 **~75% 的层跑 Gated DeltaNet 负责长程语义压缩与状态追踪，留 ~25% 的层跑全量 Softmax Attention（或稀疏/滑窗注意力）专门托底精确针捞（Exact Needle Retrieval）**。这样既把 KV-Cache 显存硬生生砍掉约 4 倍，又保住了逐字拷贝能力——下一章 [03 · 前沿大模型架构、稀疏 MoE 与高效注意力系统](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/03-%E5%89%8D%E6%B2%BF%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%9E%B6%E6%9E%84%E3%80%81%E7%A8%80%E7%96%8F-MoE-%E4%B8%8E%E9%AB%98%E6%95%88%E6%B3%A8%E6%84%8F%E5%8A%9B%E7%B3%BB%E7%BB%9F/) 会从系统与算子层把这类混合架构拆透。

2. **为什么快权重取代不了智能体外部记忆，反而与 Dreaming 形成完美互补？**
   在站点已有的长文 [智能体记忆的组成部分](/posts/ai/智能体记忆的组成部分/) 中，Anthropic 系统拆解了第三层外部记忆的工程闭环：从原始对话日志（transcript），到会话中按显著性落盘的记忆笔记，再到跨多轮整合出来的互链 Wiki，以及离线空闲期类似人类睡眠重放的 **Dreaming**（对照原始日志修正错记的笔记、构建高密度索引、把关键规则浮升进顶层注入上下文）。
   如果从本章的数学机制往下看，**第二层快权重**和**第三层外部记忆 + Dreaming** 在功能上正好镜像互补：
   - **快权重（第二层）**是在连续参数空间里做**隐式、低延迟的在线梯度压缩**，像大脑皮层的短时突触可塑性——响应快、能吸收高维统计模式，但有损、不可读、一旦写错难以人工审计；
   - **外部记忆 + Dreaming（第三层）**是在离散符号空间里做**显式、可溯源的长期巩固**——像把海马体的事件日志在睡眠期离线重放、查错、重写成新皮层可复用的结构化规则。

### 生产环境中最容易静默翻车的 3 个坑

把上述公式、代码与 $128\text{K}$ 硬账放到真实训练与在线推理集群里，以下三类故障最容易在**不报错或 Loss 看似正常**的情况下静默摧毁效果：

1. **Gated DeltaNet 分块衰减下溢与非规范键触发的谱爆炸**：
   - 对应第 2 节代码中的 `gamma_diff` 与 `solve_triangular`：若图省事在 BF16 下直接连乘 $g_r = \prod \alpha_m$ 做 $g_r / g_i$，或者先对全矩阵 `gamma_diff.exp()` 再乘下三角 $0/1$ 掩码，遇到文档边界急剧遗忘（$\log\alpha_m \ll 0$）时，前者触发 `0/0 = NaN`，后者在上三角出现 `inf * 0 = NaN`；
   - 另一个更隐蔽的坑是忘了对 $k_t$ 做严格 $\ell_2$ 归一化或把 $\beta_t$ 范围放宽到超过 $2$：只要 $\|k_t\|_2^2 \beta_t > 2$，转移矩阵 $I - \beta_t k_t k_t^\top$ 的特征值 $1 - \beta_t \|k_t\|_2^2 < -1$，在短序列（$4\text{K}$）上看似收敛，推理外推到 $128\text{K}$ 时状态范数逐块指数发散，输出突然变成乱码。
2. **TTT-MLP 外循环双层反向的二阶梯度爆炸与 Mini-Batch 陈旧性（Staleness）**：
   - 对应第 3 节的混合二阶梯度 $\frac{d\mathcal{L}_{\text{LM}}}{d\theta_K}$ 与 `ttt_mlp_dual_forward`：内循环学习率 $\eta_t$ 若未按块大小与维度严格截断（如 $\eta_t \le \eta_{\max} / b$），或内层 MLP 缺少 LayerNorm + 残差稳态保护，伴随递推里的连续 HVP 乘积 $\prod (I - \eta_t \nabla^2_{WW}\ell)$ 会在外循环反向传播时拉出尖峰梯度（grad norm 瞬时飙升 $10^3\times$）；
   - 反过来，如果为了打满 GPU Tensor Core 而盲目把 mini-batch 块大小 $b$ 从 $16/64$ 拉大到 $256/512$，块内第 $250$ 个 token 仍在使用 $250$ 步前冻结的 $W_0$ 算梯度，**局部密集键值绑定（如刚定义完的 JSON 字段或代码局部变量）召回率会静默腰斩**，而整体困惑度（PPL）几乎看不出异常。
3. **定长压缩状态的静默覆写与混合架构滑窗盲区**：
   - 对应上表 $128\text{K}$ 硬账：32 层 Gated DeltaNet 整网状态仅 $32\text{ MiB}$（FP32 为 $64\text{ MiB}$），相对 $16\text{ GiB}$ GQA KV-Cache 实现了高达 **$256\times\text{–}512\times$** 的信息压缩。当智能体在 $100\text{K}$ 处粘贴一批高熵随机 UUID、错误行号或 API 凭据时，纯快权重层在继续读入几万 token 后会静默覆写这些高熵细节，模型依然流畅作答（低 PPL），却自信地编造出差了两位字符的假 ID；
   - 同样，Titans MAG/MAL 的 SWA 窗口设为 $W = 4096$ 时，一旦关键“针”滑出最近 $4096$ token，精确查表通道就彻底失明，只能指望压缩后的 LMM 门控补救。工业上线必须在系统架构层保留 **~25% 全量/稀疏精确注意力层**（如 3:1 Hybrid），并将高熵凭据与结构化事实显式卸载到第三层**可检索外部记忆**，绝不能把定长快权重当成无损键值数据库来用。

---

## 5．概念自测题

**题一（线性注意力的键干扰定量计算）：** 在 2D 空间（$d_k = d_v = 2$）中，从 $S_0 = 0$ 出发，依次向纯加法线性注意力写入两个键值对：$k_1 = (1, 0)^\top,\; v_1 = (4, 0)^\top$ 与非正交单位键 $k_2 = (0.6, 0.8)^\top,\; v_2 = (0, 5)^\top$。请手算记忆矩阵 $S_2^{\text{lin}}$、两次回忆结果 $S_2^{\text{lin}} k_1$ 与 $S_2^{\text{lin}} k_2$，并求出 $k_2$ 上的回忆欧氏误差 $\|S_2^{\text{lin}} k_2 - v_2\|_2$。

**题二（Delta Rule 的秩一精确写入与特征谱边界）：** 沿用题一的同一组键值对 $(k_1, v_1)$ 与 $(k_2, v_2)$，改用步长 $\beta_1 = \beta_2 = 1$ 的 Delta Rule（$S_0 = 0$）。
1. 手算 $S_1^{\text{delta}}$ 与 $S_2^{\text{delta}}$，并验证 $S_2^{\text{delta}} k_2$ 是否精确等于 $v_2$；
2. 对任意单位向量 $k$（$\|k\|_2 = 1$），写出转移矩阵 $A(\beta) = I - \beta k k^\top$ 在 $\beta = 0.5,\; 1.0,\; 2.0$ 时的全部特征值，并简述为什么允许 $\beta \in (1, 2]$ 能让模型获得传统纯正衰减 SSM 所缺乏的状态追踪能力。

**题三（分块并行 WY 表示的手算校验）：** 考虑一个长度为 $C = 2$ 的块，入口状态 $S_{[0]} = \begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix}$。块内两个 token 为：
- $r = 1$：$k_1 = (1, 0)^\top,\; v_1 = (3, 0)^\top,\; \beta_1 = 1$；
- $r = 2$：$k_2 = (0.8, 0.6)^\top,\; v_2 = (2, 3)^\top,\; \beta_2 = 0.5$。

请按第 2 节的 Chunkwise WY 算法依次手算 $L$、$T_{\text{WY}} = (I+L)^{-1}$、$\mathbf{W}$、$\tilde{\mathbf{U}}$、$\mathbf{U}$ 以及块末状态 $S_{[2]}$，并用逐 token 递推结果交叉验算。

**题四（Titans 惊奇度动量与遗忘门对比）：** 考虑 1D 标量神经记忆 $f(k; M) = M k$，损失 $\ell(M; k, v) = \frac{1}{2}(M k - v)^2$，初值 $M_0 = 0,\; S_0 = 0$，固定超参数 $\eta = 0.5,\; \theta = 0.5,\; \alpha = 0.2$。连续输入两个 token：$(k_1 = 1, v_1 = 4)$ 与 $(k_2 = 1, v_2 = 1)$。
1. 手算 Titans 的 $S_1, M_1$ 与 $S_2, M_2$；
2. 若把动量关掉（设 $\eta = 0$，保留同样的 $\theta = 0.5, \alpha = 0.2$），重新计算两步后的 $M_2^{(\eta=0)}$，并用这组差值说明“历史惊奇度动量”的具体作用。

**题五（ICL 隐式梯度下降与信息论存储上限）：**
1. 在一维线性回归问题中，给定两个上下文样本 $(x_1 = 1, y_1 = 2),\; (x_2 = 2, y_2 = 4)$ 与测试查询 $x_{\text{test}} = 3$。按第 4 节的线性注意力构造（$\eta = 0.1$），分别手算第 1 层与第 2 层输出的预测值 $u_{\text{test}}^{(1)}, u_{\text{test}}^{(2)}$，并验证它们与从 $w_0 = 0$ 出发对 $L(w) = \frac{1}{2}\sum_{i=1}^2 (w x_i - y_i)^2$ 做 1 步、2 步显式梯度下降的结果完全一致。
2. 某纯快权重模型每层有 8 个头、单头状态矩阵为 $128 \times 128$ 的 BF16 矩阵。如果要求它在读完 50 万 token 的日志后，逐字背出其中出现过的一串随机 64 字符 API Key，请从线性代数秩限制与信息论压缩下界的角度，说明为什么仅靠纯定长快权重层很难保证 100% 精确召回，而需要搭配混合 Softmax 层或外部情景记忆。

### 参考答案与解题过程

#### 题一解答

先分别算两个外积：

$$
v_1 k_1^\top = \begin{pmatrix} 4 \\ 0 \end{pmatrix}(1,\; 0) = \begin{pmatrix} 4 & 0 \\ 0 & 0 \end{pmatrix},
\qquad
v_2 k_2^\top = \begin{pmatrix} 0 \\ 5 \end{pmatrix}(0.6,\; 0.8) = \begin{pmatrix} 0 & 0 \\ 3 & 4 \end{pmatrix}.
$$

相加得线性注意力记忆矩阵：

$$
S_2^{\text{lin}} = \begin{pmatrix} 4 & 0 \\ 3 & 4 \end{pmatrix}.
$$

分别代入两个键计算回忆结果：
- 查 $k_1$：$S_2^{\text{lin}} k_1 = \begin{pmatrix} 4 & 0 \\ 3 & 4 \end{pmatrix}\begin{pmatrix} 1 \\ 0 \end{pmatrix} = \begin{pmatrix} 4 \\ 3 \end{pmatrix}$（本应是 $(4, 0)^\top$，第二维被 $k_2$ 串台污染了 $+3$）；
- 查 $k_2$：$S_2^{\text{lin}} k_2 = \begin{pmatrix} 4 & 0 \\ 3 & 4 \end{pmatrix}\begin{pmatrix} 0.6 \\ 0.8 \end{pmatrix} = \begin{pmatrix} 2.4 \\ 5.0 \end{pmatrix}$（本应是 $(0, 5)^\top$，第一维沾上了 $(k_1^\top k_2) v_1 = 0.6 \times 4 = 2.4$ 的干扰）。

因此 $k_2$ 上的回忆欧氏误差为：

$$
\|S_2^{\text{lin}} k_2 - v_2\|_2 = \left\|\begin{pmatrix} 2.4 \\ 0 \end{pmatrix}\right\|_2 = \mathbf{2.4}.
$$

#### 题二解答

**1. 逐步计算 Delta Rule：**
- 第 1 步（$S_0 = 0, \beta_1 = 1$）：$S_1^{\text{delta}} = 0 + (v_1 - 0) k_1^\top = \begin{pmatrix} 4 & 0 \\ 0 & 0 \end{pmatrix}$。
- 第 2 步（$\beta_2 = 1$）：
  - 先读旧预测：$S_1^{\text{delta}} k_2 = \begin{pmatrix} 4 & 0 \\ 0 & 0 \end{pmatrix}\begin{pmatrix} 0.6 \\ 0.8 \end{pmatrix} = \begin{pmatrix} 2.4 \\ 0 \end{pmatrix}$；
  - 算残差：$v_2 - S_1^{\text{delta}} k_2 = \begin{pmatrix} 0 \\ 5 \end{pmatrix} - \begin{pmatrix} 2.4 \\ 0 \end{pmatrix} = \begin{pmatrix} -2.4 \\ 5 \end{pmatrix}$；
  - 秩一更新：
    $$
    S_2^{\text{delta}}
    = \begin{pmatrix} 4 & 0 \\ 0 & 0 \end{pmatrix} + \begin{pmatrix} -2.4 \\ 5 \end{pmatrix}(0.6,\; 0.8)
    = \begin{pmatrix} 4 - 1.44 & -1.92 \\ 3.0 & 4.0 \end{pmatrix}
    = \begin{pmatrix} 2.56 & -1.92 \\ 3.0 & 4.0 \end{pmatrix}.
    $$
- 验算 $S_2^{\text{delta}} k_2$：
  $$
  S_2^{\text{delta}} k_2 = \begin{pmatrix} 2.56 \times 0.6 - 1.92 \times 0.8 \\ 3.0 \times 0.6 + 4.0 \times 0.8 \end{pmatrix} = \begin{pmatrix} 1.536 - 1.536 \\ 1.8 + 3.2 \end{pmatrix} = \begin{pmatrix} 0 \\ 5 \end{pmatrix} = v_2,
  $$
  精确零误差！（同时 $S_2^{\text{delta}} k_1 = (2.56, 3.0)^\top$。）

**2. 特征谱分析：**
对任意单位向量 $k \in \mathbb{R}^{d_k}$：
- 沿着 $k$ 方向：$A(\beta) k = (I - \beta k k^\top) k = (1 - \beta) k$，特征值为 $1 - \beta$（重数 $1$）；
- 对任意正交向量 $u \perp k$：$A(\beta) u = u$，特征值为 $1$（重数 $d_k - 1$）。

代入三个 $\beta$ 值，特殊特征值分别为：
- $\beta = 0.5$：特征值为 **$0.5$**（重数 1）与 $1$（重数 $d_k - 1$）；
- $\beta = 1.0$：特征值为 **$0$**（精确正交擦除投影）与 $1$（重数 $d_k - 1$）；
- $\beta = 2.0$：特征值为 **$-1$**（正交 Householder 反射）与 $1$（重数 $d_k - 1$）。

传统纯正对角衰减 SSM 的状态转移特征值全落在 $(0, 1)$，乘多少次都无法翻转状态符号，因此连模 2 加法（奇偶校验）或置换群状态追踪都很难外推；当 $\beta \in (1, 2]$ 时，特征值 $1 - \beta \in [-1, 0)$ 引入了负谱且仍保持谱范数 $\le 1$（数值稳定），让单层状态可以直接执行反射与符号翻转，大幅提升状态追踪表达力。

#### 题三解答

**方法 1（Chunkwise WY）：**
1. 算严格下三角矩阵 $L$：
   唯一非零项 $L_{21} = \beta_2 (k_2^\top k_1) = 0.5 \times (0.8 \times 1 + 0.6 \times 0) = 0.4$，故
   $$
   L = \begin{pmatrix} 0 & 0 \\ 0.4 & 0 \end{pmatrix},
   \qquad
   T_{\text{WY}} = (I + L)^{-1} = \begin{pmatrix} 1 & 0 \\ -0.4 & 1 \end{pmatrix}.
   $$
2. 算 $\operatorname{diag}(\beta)\mathbf{K} = \begin{pmatrix} 1 & 0 \\ 0.4 & 0.3 \end{pmatrix}$ 与 $\operatorname{diag}(\beta)\mathbf{V} = \begin{pmatrix} 3 & 0 \\ 1 & 1.5 \end{pmatrix}$，左乘 $T_{\text{WY}}$：
   $$
   \mathbf{W} = \begin{pmatrix} 1 & 0 \\ -0.4 & 1 \end{pmatrix}\begin{pmatrix} 1 & 0 \\ 0.4 & 0.3 \end{pmatrix} = \begin{pmatrix} 1 & 0 \\ 0 & 0.3 \end{pmatrix},
   \qquad
   \tilde{\mathbf{U}} = \begin{pmatrix} 1 & 0 \\ -0.4 & 1 \end{pmatrix}\begin{pmatrix} 3 & 0 \\ 1 & 1.5 \end{pmatrix} = \begin{pmatrix} 3 & 0 \\ -0.2 & 1.5 \end{pmatrix}.
   $$
3. 扣掉入口状态贡献 $\mathbf{W} S_{[0]}^\top = \begin{pmatrix} 1 & 0 \\ 0 & 0.3 \end{pmatrix}\begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix} = \begin{pmatrix} 1 & 0 \\ 0 & 0.6 \end{pmatrix}$：
   $$
   \mathbf{U} = \tilde{\mathbf{U}} - \mathbf{W} S_{[0]}^\top = \begin{pmatrix} 2 & 0 \\ -0.2 & 0.9 \end{pmatrix}.
   $$
4. 块末状态：
   $$
   S_{[2]} = S_{[0]} + \mathbf{U}^\top \mathbf{K}
   = \begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix} + \begin{pmatrix} 2 & -0.2 \\ 0 & 0.9 \end{pmatrix}\begin{pmatrix} 1 & 0 \\ 0.8 & 0.6 \end{pmatrix}
   = \begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix} + \begin{pmatrix} 1.84 & -0.12 \\ 0.72 & 0.54 \end{pmatrix}
   = \begin{pmatrix} 2.84 & -0.12 \\ 0.72 & 2.54 \end{pmatrix}.
   $$

**方法 2（逐 token 递推交叉验算）：**
- $r = 1$：$S_0 k_1 = (1, 0)^\top$，残差 $v_1 - S_0 k_1 = (2, 0)^\top$，故 $S_1 = \begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix} + \begin{pmatrix} 2 & 0 \\ 0 & 0 \end{pmatrix} = \begin{pmatrix} 3 & 0 \\ 0 & 2 \end{pmatrix}$；
- $r = 2$：$S_1 k_2 = (2.4, 1.2)^\top$，残差 $v_2 - S_1 k_2 = (-0.4, 1.8)^\top$，乘 $\beta_2 = 0.5$ 得 $(-0.2, 0.9)^\top$，故
  $$
  S_2 = \begin{pmatrix} 3 & 0 \\ 0 & 2 \end{pmatrix} + \begin{pmatrix} -0.2 \\ 0.9 \end{pmatrix}(0.8,\; 0.6) = \begin{pmatrix} 3 - 0.16 & -0.12 \\ 0.72 & 2 + 0.54 \end{pmatrix} = \begin{pmatrix} 2.84 & -0.12 \\ 0.72 & 2.54 \end{pmatrix}.
  $$
与分块 WY 结果完全一致。

#### 题四解答

**1. Titans（$\eta = 0.5,\; \theta = 0.5,\; \alpha = 0.2$，即 $1 - \alpha = 0.8$）：**
- $t = 1$（$k_1 = 1, v_1 = 4$）：
  - 梯度 $g_1 = (M_0 k_1 - v_1) k_1 = (0 - 4) \times 1 = -4$；
  - $S_1 = 0.5 \times 0 - 0.5 \times (-4) = \mathbf{2.0}$；
  - $M_1 = 0.8 \times 0 + 2.0 = \mathbf{2.0}$。
- $t = 2$（$k_2 = 1, v_2 = 1$）：
  - 梯度 $g_2 = (M_1 k_2 - v_2) k_2 = (2.0 - 1) \times 1 = +1.0$；
  - $S_2 = 0.5 \times 2.0 - 0.5 \times 1.0 = 1.0 - 0.5 = \mathbf{0.5}$；
  - $M_2 = 0.8 \times 2.0 + 0.5 = 1.6 + 0.5 = \mathbf{2.1}$。

**2. 关闭动量（$\eta = 0$）：**
- $t = 1$：$g_1 = -4$，$M_1^{(\eta=0)} = 0.8 \times 0 - 0.5 \times (-4) = \mathbf{2.0}$；
- $t = 2$：$g_2 = (2.0 - 1) \times 1 = +1.0$，$M_2^{(\eta=0)} = 0.8 \times 2.0 - 0.5 \times 1.0 = 1.6 - 0.5 = \mathbf{1.1}$。

**对比洞察**：第 1 步是一个强烈的惊奇信号（$v_1 = 4$），第 2 步出现了一个反向的小幅扰动（$v_2 = 1$）。无动量更新立刻被这一步反向拉回 $1.1$；而 Titans 靠着第 1 步留下的正向惊奇度动量（$0.5 S_1 = +1.0$）压过了第 2 步的小幅反向梯度（$-0.5$），把记忆稳定在了 $2.1$——这就是惊奇度动量**平滑短期噪声、延续重大事件写入惯性**的直觉机理。

#### 题五解答

**1. 1D ICL 线性注意力 vs 显式梯度下降（$\eta = 0.1$）：**

- **线性注意力前向**：初值 $u^{(0)} = (-y_1, -y_2)^\top = (-2, -4)^\top,\; u_{\text{test}}^{(0)} = 0$。
  - **第 1 层**：
    - 测试输出：$u_{\text{test}}^{(1)} = 0 - 0.1\big[(3 \times 1)(-2) + (3 \times 2)(-4)\big] = -0.1(-6 - 24) = \mathbf{3.0}$；
    - 同步更新训练残差：
      $u_1^{(1)} = -2 - 0.1\big[(1 \times 1)(-2) + (1 \times 2)(-4)\big] = -2 + 1.0 = -1.0$；
      $u_2^{(1)} = -4 - 0.1\big[(2 \times 1)(-2) + (2 \times 2)(-4)\big] = -4 + 2.0 = -2.0$。
  - **第 2 层**：
    - 测试输出：$u_{\text{test}}^{(2)} = 3.0 - 0.1\big[(3 \times 1)(-1.0) + (3 \times 2)(-2.0)\big] = 3.0 - 0.1(-3 - 12) = \mathbf{4.5}$。

- **显式梯度下降验算**：$\nabla L(w) = (w x_1 - y_1) x_1 + (w x_2 - y_2) x_2 = 5w - 10$。
  - 第 1 步（$w_0 = 0$）：$\nabla L(0) = -10 \implies w_1 = 0 - 0.1(-10) = 1.0$，预测 $w_1 x_{\text{test}} = 1.0 \times 3 = \mathbf{3.0}$；
  - 第 2 步：$\nabla L(1.0) = 5(1.0) - 10 = -5 \implies w_2 = 1.0 - 0.1(-5) = 1.5$，预测 $w_2 x_{\text{test}} = 1.5 \times 3 = \mathbf{4.5}$。

两层输出完全吻合（且正以公比 $1 - 0.1 \times 5 = 0.5$ 几何收敛向真值 $w^* x_{\text{test}} = 2 \times 3 = 6$）。

**2. 纯定长快权重为何难保 100% 精确召回随机长串：**
- **线性代数维度天花板**：每个头的线性状态矩阵 $S_t \in \mathbb{R}^{128 \times 128}$ 最多无干扰容纳 $d_k = 128$ 个两两正交的键值对；在 50 万 token 的日志里，后续几十万步的持续写入与遗忘门 $\alpha_t$ 衰减必然挤压旧键子空间，造成精度退化。
- **信息论压缩下界**：64 字符随机 API Key 几乎没有统计冗余（接近最大熵随机比特串），而整个快权重层的总存储比特数是常数上界；当 50 万 token 里同时存在大量高熵细节（文件名、行号、ID、哈希）时，总信息熵远超定长状态的物理容量，任何有损在线压缩都不可能无损保留全部精确字串。因此工程上要么靠 **Hybrid Softmax 层**在原始 KV-Cache 里直接做非参数逐字查表，要么由智能体把关键凭据/事实显式落盘到**外部记忆与可检索日志**，按需精确读取。

---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [← 上一章](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/01-Looped-Transformer%E3%80%81%E5%BE%AA%E7%8E%AF%E6%B7%B1%E5%BA%A6%E4%B8%8E%E6%BD%9C%E7%A9%BA%E9%97%B4%E6%8E%A8%E7%90%86/) · [下一章 →](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/03-%E5%89%8D%E6%B2%BF%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%9E%B6%E6%9E%84%E3%80%81%E7%A8%80%E7%96%8F-MoE-%E4%B8%8E%E9%AB%98%E6%95%88%E6%B3%A8%E6%84%8F%E5%8A%9B%E7%B3%BB%E7%BB%9F/)
