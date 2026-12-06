---
title: 信息论与压缩 03｜MDL、Kolmogorov 复杂度、Solomonoff 归纳与「压缩即智能」的边界
published: 2026-12-06
description: 零跳步推导两段式 MDL 与 BIC、预编码（Prequential Coding）与贝叶斯边际似然等价性、Kolmogorov 不变性与不可计算性、Solomonoff 收敛定理，并用四个数学反例划清「压缩即智能」在计算复杂度、因果干预与主动探索上的硬边界。
image: ""
tags:
  - 数学
  - 信息论
  - MDL
  - 压缩即智能
  - 大模型
category: 数学
draft: false
slug: 数学/信息论与压缩/03-MDL、Kolmogorov-复杂度、Solomonoff-归纳与压缩即智能的边界
lang: zh_CN
---

[数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [本课程目录](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [← 上一章](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/02-%E4%BA%92%E4%BF%A1%E6%81%AF%E3%80%81%E6%95%B0%E6%8D%AE%E5%A4%84%E7%90%86%E4%B8%8D%E7%AD%89%E5%BC%8F%E3%80%81Fano-%E7%95%8C%E4%B8%8E%E4%BF%A1%E6%81%AF%E7%93%B6%E9%A2%88/)

## 从模 97 加法的 Grokking 说起：为什么数据一过临界点，死记硬背就突然打不过「顿悟」？

设想一个在深度学习泛化研究里反复刷屏的经典实验（Power et al., 2022；Nanda et al., 2023）：拿一个小型神经网络去学模 $97$ 加法

$$
y = (a + b) \bmod 97, \qquad a, b \in \{0, 1, \dots, 96\}.
$$

整张加法表一共有 $97^2 = 9{,}409$ 个输入对。现在你只随机抽 $N$ 条样本放进训练集，剩下的留作测试集，再打开一点权重衰减（Weight Decay）持续训练，你会看到一个让人起鸡皮疙瘩的现象——**顿悟（Grokking）**：

- 当训练样本比例太小（比如只给 $15\%$ 或 $25\%$ 的加法对），网络瞬间把训练集背得 $100\%$ 正确，但测试集准确率死在 $1\%$（瞎猜），训一百万步也不松口；
- 一旦训练样本跨过某个临界比例（大约 $30\% \sim 35\%$），网络一开始照样先死记硬背，但继续训几万步之后，测试集准确率突然在极短时间里从 $1\%$ 垂直拉升到 $100\%$，仿佛一瞬间「开窍」发现了模加法规律！

这背后根本不是什么神秘的涌现魔法，而是一笔冷冰冰的**总比特账**。

假设发送方和接收方都已经知道训练集里那 $N$ 个输入对 $X = \{(a_i, b_i)\}_{i=1}^N$，现在发送方想把对应的 $N$ 个正确答案 $Y = (y_1, \dots, y_N)$ **无损传给接收方**。接收方手里没有模加法公式，发送方必须把「**模型本身**」和「**模型猜错时的残差**」一起打包发过去。手里有两套方案：

1. **方案 A（查表死记硬背 $H_{\text{mem}}$）**：
   直接把这 $N$ 个答案按顺序存成一张表。每个答案在 $\{0,\dots,96\}$ 里均匀分布，至少需要 $\log_2 97 \approx 6.5999$ 比特；加上 $64$ 比特的协议头（标记方案类型与长度），查表本身对训练集零残差，总比特数是：
   $$
   L_{\text{mem}}(N) = 64 + N \log_2 97 \approx 64 + 6.600\,N \text{ bits}.
   $$
2. **方案 B（紧凑傅里叶加法电路 $H_{\text{fourier}}$）**：
   Nanda 等人把顿悟后的 Transformer 拆开看，发现它压根没背表，而是学会了用 $m \approx 5$ 个离散傅里叶频率 $\omega_k = \frac{2\pi k}{97}$ 把 $a, b$ 映射到单位圆上算三角恒等式 $\cos(\omega_k(a+b)) = \cos(\omega_k a)\cos(\omega_k b) - \sin(\omega_k a)\sin(\omega_k b)$，再解码回 $y$。整套紧凑电路大约只需要 $k_{\text{eff}} = 2{,}000$ 个有效权重，每个权重以 $10$ 比特精度量化（相对精度约 $10^{-3}$，足够让 $97$ 分类 argmax 零出错），固定模型体积 $L(H_{\text{fourier}}) = 2{,}000 \times 10 = 20{,}000\text{ bits}$，且对所有样本零残差 $L(D \mid H_{\text{fourier}}) = 0$：
   $$
   L_{\text{fourier}}(N) = 20{,}000 + 0 = 20{,}000 \text{ bits}.
   $$

把这两条账单画在一起，解一下交点 $L_{\text{mem}}(N^*) = L_{\text{fourier}}(N^*)$：

$$
64 + 6.599913\,N^* = 20{,}000
\implies
N^* = \frac{19{,}936}{6.599913} \approx \mathbf{3{,}020.65\text{ 对}}
\quad\left(\text{占 } 9{,}409 \text{ 总表的 } \mathbf{32.1\%}\right)!
$$

哪怕傅里叶电路不是绝对零出错，而是在每个样本上给正确答案分配 $p = 0.99$ 的概率（每样本需多花 $-\log_2 0.99 \approx 0.0145\text{ bits}$ 的算术编码残差），交点也只是微移到 $N^* = \frac{19{,}936}{6.599913 - 0.014500} \approx 3{,}027$ 对（$32.2\%$）。

看清这笔账，Grokking 一下子变得通透明亮：
- 当 $N < 3{,}021$（例如 $N = 1{,}882$，占 $20\%$），查表只要 $12{,}485$ 比特，而造一套傅里叶电路要花 $20{,}000$ 比特——**在信息论眼里，数据太少时死记硬背才是更短、更划算的压缩方案**，权重衰减再怎么催，也不会把网络推向更贵的解；
- 一旦 $N > 3{,}021$（例如 $N = 4{,}704$，占 $50\%$），死记硬背暴涨到 $31{,}110$ 比特，而傅里叶电路死死咬在 $20{,}000$ 比特不动。虽然随机梯度下降前期走捷径先滑进了「背表」盆地，但只要训练继续、权重衰减不断向压缩模型比特数 $L(H)$ 施压，网络迟早会跨过势垒掉进总描述长度更短的「傅里叶规律」深谷——**Grokking 本质上就是最小描述长度（MDL）的相变**！

但别急着喊「压缩即智能」万岁！把「压缩 = 泛化 = 智能」推到极限，我们会先在**最小描述长度（MDL）→ 预编码（Prequential Coding）→ Kolmogorov 复杂度 → Solomonoff 归纳**这条主线上看见数学的巅峰之美；紧接着，我们再一锤一锤砸出**四道铁打的数学反例**，把「压缩即智能」到底在哪些地方彻底失灵划得清清楚楚。

这一章是《信息论与压缩》的收官章，所有推导零跳步、所有实验可运行、所有数字拿 Python 逐行验过。

---

## 1．最小描述长度（MDL）：两段式编码与 BIC 的精确由来

前面两章里，我们在 [信息论与压缩 01 · 信息熵、交叉熵、Kraft 不等式与算术编码](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/01-%E4%BF%A1%E6%81%AF%E7%86%B5%E3%80%81%E4%BA%A4%E5%8F%89%E7%86%B5%E3%80%81Kraft-%E4%B8%8D%E7%AD%89%E5%BC%8F%E4%B8%8E%E7%AE%97%E6%9C%AF%E7%BC%96%E7%A0%81/) 证明了「给定真实分布或预测分布 $q$，算术编码可以把数据 $D$ 压到 $-\log_2 q(D)$ 比特」。但现实做机器学习时，**接收方并不知道你的模型 $H$ 长什么样**！你不能只算预测数据花了多少比特，必须把描述模型本身的代码长度也算进去。

这就是 Rissanen（1978）提出的**两段式最小描述长度原理（Two-Part MDL）**：给定模型族 $\mathcal{H}$ 和观测数据 $D = x_{1:N}$，挑出使「模型比特 + 数据残差比特」总和最小的假设 $H \in \mathcal{H}$：

$$
\boxed{
L_{\text{2-part}}(D, H) = \underbrace{L(H)}_{\text{模型描述长度}} + \underbrace{L(D \mid H)}_{\text{给定模型后的数据编码长度}}.
}
$$

如果模型 $H$ 定义了概率分布 $p(D \mid H)$，由第 01 章的香农编码 / 算术编码定理，数据段的最优理想码长就是负对数似然：

$$
L(D \mid H) = -\log_2 p(D \mid H).
$$

而模型段如果对应某个满足 Kraft 不等式的先验分布 $\pi(H)$（即 $\sum_H 2^{-L(H)} \le 1$），则 $L(H) = -\log_2 \pi(H)$。两段一加：

$$
L_{\text{2-part}}(D, H) = -\log_2 \pi(H) - \log_2 p(D \mid H) = -\log_2\big(\pi(H)\,p(D \mid H)\big).
$$

最小化两段式 MDL，在形式上严格等价于最大化后验概率 **MAP（Maximum A Posteriori）**！奥卡姆剃刀不再是一句哲学口号，它有精确到比特的货币汇率：**每增加 $1$ 比特的模型复杂度，你必须至少从数据里多省回 $1$ 比特的预测残差，否则这笔买卖就是亏本的过拟合**。

### 零跳步双路推导：为什么 $k$ 个连续参数恰好值 $\frac{k}{2}\log_2 N$ 比特（BIC）？

很多人背过贝叶斯信息准则（BIC）的惩罚项 $\frac{k}{2}\log N$，但经常被两个问题卡住：
1. 连续实数参数有无穷多位小数，描述一个实数难道不需要无穷多比特吗？
2. 为什么样本量 $N$ 翻 $4$ 倍，每个参数恰好只要多花 $1$ 比特（$\frac{1}{2}\log_2 4 = 1$），而不是线性涨？

下面我们用**两条完全独立但殊途同归的路线**把 $\frac{k}{2}\log_2 N$ 一行不漏地推出来——路线 A 是编码量化视角的「最优步长平衡」，路线 B 是贝叶斯边际似然的二阶 Laplace 近似。

#### 路线 A（编码量化视角）：为什么要把参数量化到 $O(1/\sqrt{N})$ 精度？

设模型有 $k$ 个连续参数 $\theta = (\theta_1, \dots, \theta_k) \in [-R/2, R/2]^k$，独立同分布数据 $D = x_{1:N}$ 的经验负对数似然（以自然对数计）为 $\hat{R}_N(\theta) = -\frac{1}{N}\sum_{t=1}^N \ln p(x_t \mid \theta)$，其极大似然估计为 $\hat{\theta}_N$（满足 $\nabla \hat{R}_N(\hat{\theta}_N) = 0$）。

为了用有限比特把 $\hat{\theta}_N$ 传给接收方，我们把每一维参数按步长 $\delta > 0$ 均匀打网格量化成 $\tilde{\theta}_N$，每个分量误差满足 $|\tilde{\theta}_{N,j} - \hat{\theta}_{N,j}| \sim \delta$。现在算两段账：

1. **模型段 $L(H)$**：每一维区间宽 $R$，按步长 $\delta$ 分成 $R/\delta$ 个格子，指定 $k$ 个格点索引总共需要
   $$
   L(H) = k \log_2 \frac{R}{\delta} = \frac{k}{\ln 2}\ln\frac{R}{\delta}\;\text{ bits}.
   $$
   网格越细（$\delta$ 越小），模型编码越贵。
2. **数据段额外开销 $\Delta L(D \mid H)$**：用量化后的 $\tilde{\theta}_N$ 替代精确 MLE $\hat{\theta}_N$，数据总码长比理想最小值 $-\log_2 p(D \mid \hat{\theta}_N)$ 多花多少？在 $\hat{\theta}_N$ 处对 $N\hat{R}_N(\theta)$ 做二阶泰勒展开（一阶梯度在 MLE 处为 $0$！）：
   $$
   N\hat{R}_N(\tilde{\theta}_N) - N\hat{R}_N(\hat{\theta}_N)
   \approx \frac{N}{2}(\tilde{\theta}_N - \hat{\theta}_N)^\top \hat{I}_N (\tilde{\theta}_N - \hat{\theta}_N),
   $$
   其中 $\hat{I}_N = \nabla^2 \hat{R}_N(\hat{\theta}_N)$ 是单样本观测 Fisher 信息矩阵（见 [概率论与统计 05 · 参数估计、极大似然与假设检验](/posts/%E6%95%B0%E5%AD%A6/%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E7%BB%9F%E8%AE%A1/05-%E5%8F%82%E6%95%B0%E4%BC%B0%E8%AE%A1%E3%80%81%E6%9E%81%E5%A4%A7%E4%BC%BC%E7%84%B6%E4%B8%8E%E5%81%87%E8%AE%BE%E6%A3%80%E9%AA%8C/) 与 [优化与强化学习 05 · 信息几何与 Fisher 信息](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/05-%E4%BF%A1%E6%81%AF%E5%87%A0%E4%BD%95%E3%80%81f-%E6%95%A3%E5%BA%A6%E4%B8%8E%E4%B8%8A%E4%B8%8B%E6%96%87%E8%92%B8%E9%A6%8F%E6%8A%95%E5%BD%B1/)）。取典型各向同性曲率 $\hat{I}_N \approx c I_k$ 且 $\|\tilde{\theta}_N - \hat{\theta}_N\|_2^2 \approx k\delta^2$，换算成比特（除以 $\ln 2$）：
   $$
   \Delta L(D \mid H) \approx \frac{N c k}{2\ln 2}\,\delta^2 \;\text{ bits}.
   $$
3. **两项相加对 $\delta$ 求导取最优精度**：令 $f(\delta) = \frac{k}{\ln 2}\ln\frac{R}{\delta} + \frac{N c k}{2\ln 2}\delta^2$，求导令其为 $0$：
   $$
   f'(\delta) = -\frac{k}{\delta \ln 2} + \frac{N c k}{\ln 2}\,\delta = 0
   \implies \delta^2 = \frac{1}{N c}
   \implies \boxed{\delta^* = \frac{1}{\sqrt{N c}} = O\!\left(\frac{1}{\sqrt{N}}\right).}
   $$
   直观得要命：因为 $N$ 个样本上的极大似然估计本来就有 $O(1/\sqrt{N})$ 的统计标准误，把参数传得比 $1/\sqrt{N}$ 更精细纯属在编码统计噪声，毫无收益；传得比 $1/\sqrt{N}$ 更粗则会让 $N$ 条样本的累积残差炸掉！
4. **把最优精度 $\delta^* = (Nc)^{-1/2}$ 代回总码长**：
   $$
   L(H) + \Delta L(D \mid H)
   = k\log_2\big(R\sqrt{Nc}\big) + \frac{k}{2\ln 2}
   = \frac{k}{2}\log_2 N + O(1).
   $$

#### 路线 B（贝叶斯边际似然的二阶 Laplace 近似）：推出连常数项都精确的完整式

在贝叶斯模型选择里，模型族 $\mathcal{M}_k$ 对数据 $D$ 的总证据（边际似然）是对所有可能参数按先验 $\pi(\theta)$ 积分：

$$
p(D \mid \mathcal{M}_k) = \int_{\Theta} p(D \mid \theta)\,\pi(\theta)\,d\theta = \int_{\Theta} \exp\!\big(-N\hat{R}_N(\theta)\big)\,\pi(\theta)\,d\theta.
$$

当 $N$ 较大时，被积函数像一根极其尖锐的高斯针，几乎全部质量集中在 $\hat{\theta}_N$ 周围半径 $O(1/\sqrt{N})$ 的极小邻域内。按步骤展开：

1. **在 $\hat{\theta}_N$ 处做二阶泰勒展开**：利用 $\nabla \hat{R}_N(\hat{\theta}_N) = 0$，记 $\hat{I}_N = \nabla^2 \hat{R}_N(\hat{\theta}_N) \succ 0$，并在该小邻域内用常数 $\pi(\hat{\theta}_N)$ 替代光滑先验 $\pi(\theta)$：
   $$
   p(D \mid \mathcal{M}_k)
   \approx \exp\!\big(-N\hat{R}_N(\hat{\theta}_N)\big)\,\pi(\hat{\theta}_N)
   \int_{\mathbb{R}^k} \exp\!\left(-\frac{1}{2}(\theta - \hat{\theta}_N)^\top (N\hat{I}_N)(\theta - \hat{\theta}_N)\right) d\theta.
   $$
2. **精确计算 $k$ 维高斯积分**：对任意正定矩阵 $A \in \mathbb{R}^{k\times k}$，标准多元高斯归一化给出 $\int_{\mathbb{R}^k} e^{-\frac{1}{2}u^\top A u}\,du = \frac{(2\pi)^{k/2}}{\sqrt{\det A}}$。令 $A = N\hat{I}_N$，特别注意 $k\times k$ 矩阵提标量因子 $N$ 出行列式会变成 $N^k$，即 $\det(N\hat{I}_N) = N^k \det(\hat{I}_N)$！于是：
   $$
   p(D \mid \mathcal{M}_k)
   \approx p(D \mid \hat{\theta}_N)\,\pi(\hat{\theta}_N)\,\frac{(2\pi)^{k/2}}{N^{k/2}\sqrt{\det \hat{I}_N}}.
   $$
3. **两边取 $-\log_2$（把自然对数转成比特）**：
   $$
   \boxed{
   -\log_2 p(D \mid \mathcal{M}_k)
   = \underbrace{-\log_2 p(D \mid \hat{\theta}_N)}_{\text{MLE 数据残差比特}}
   + \underbrace{\frac{k}{2}\log_2 N}_{\text{BIC 复杂度惩罚}}
   + \underbrace{\frac{1}{2}\log_2 \det \hat{I}_N - \frac{k}{2}\log_2(2\pi) - \log_2 \pi(\hat{\theta}_N)}_{O(1)\text{ 几何与先验常数项}}
   + o(1).
   }
   $$

（注：统计学教材常写 $\mathrm{BIC} = -2\ln p(D\mid\hat{\theta}_N) + k\ln N$，把两边同时除以 $2\ln 2$ 就是这里的 $-\log_2 p(D\mid\hat{\theta}_N) + \frac{k}{2}\log_2 N$ bits——完全同一个东西！）

顺手瞄一眼那个 $O(1)$ 里的 $\frac{1}{2}\log_2 \det \hat{I}_N$：它甚至解释了深度学习里著名的**「平坦极小值（Flat Minima）泛化更好」**直觉（Hochreiter & Schmidhuber, 1997）！参数数量 $k$ 一样时，损失盆地越平坦，Hessian 行列式 $\det \hat{I}_N$ 越小，意味着参数不需要很高精度就能保住低损失——描述模型权重所需的比特数也就越少！

---

## 2．预编码（Prequential Coding）与贝叶斯边际似然的精确等价

两段式 MDL 在经典统计里很好用，可一搬到现代深度神经网络就遇到了大麻烦：一个拥有 $10^8$ 参数的神经网络，哪怕只用极简两段编码把每个权重存下来，模型段 $L(H)$ 也会大到离谱，完全算不出合理的泛化界。

有没有一种编码方式，**根本不用先把模型参数 $H$ 发给接收方**，却依然能无损压缩数据，而且自动把「模型复杂度」精准算进账里？

有！这就是 Dawid（1984）提出、Blier & Ollivier（2018）引入深度学习的**预编码（Prequential Coding / Online Coding）**。

### 协议设计：边预测、边解码、边更新

假设发送方和接收方事先只约定一个**完全确定性的学习算法** $\mathcal{A}$（例如「固定初始随机种子 + 固定超参数的贝叶斯更新或在线 SGD」），不传任何训练好的权重！通信按时间步 $t = 1, 2, \dots, N$ 推进：

1. 在第 $t$ 步，双方手里都已经拥有完全相同的历史数据 $x_{<t} = (x_1, \dots, x_{t-1})$，因此双方运行 $\mathcal{A}(x_{<t})$ 会算出**一模一样**的下一步预测分布 $p_t(\cdot \mid x_{<t})$；
2. 发送方用这个 $p_t(\cdot \mid x_{<t})$ 驱动算术编码器，把真实观测 $x_t$ 编成 $-\log_2 p_t(x_t \mid x_{<t})$ 比特发出去；
3. 接收方用同一个 $p_t(\cdot \mid x_{<t})$ 无损解码出 $x_t$；
4. 双方同时把刚收到的 $x_t$ 喂进学习算法 $\mathcal{A}$，同步更新出下一步的预测器 $p_{t+1}(\cdot \mid x_{\le t})$。

走完 $N$ 步，总传输比特数就是**在线预测损失曲线下的总面积**：

$$
L_{\text{preq}}(x_{1:N}) = \sum_{t=1}^N \big(-\log_2 p_t(x_t \mid x_{<t})\big).
$$

### 零跳步伸缩证明：当在线预测器是贝叶斯后验预测时，预编码精确等于贝叶斯边际似然！

如果算法 $\mathcal{A}$ 在每一步输出的是某个模型族 $\mathcal{M}$ 下的**贝叶斯后验预测分布**：

$$
p_{\text{Bayes}}(x_t \mid x_{<t}) = \int_\Theta p(x_t \mid \theta)\,p(\theta \mid x_{<t})\,d\theta = \frac{p_{\text{Bayes}}(x_{1:t})}{p_{\text{Bayes}}(x_{1:t-1})}
\qquad \big(\text{约定 } p_{\text{Bayes}}(x_{1:0}) = 1\big),
$$

直接把 $t=1,\dots,N$ 的在线码长加起来，把对数求和合回乘积，立刻发生完美的**分子分母伸缩相消（Telescoping Product）**：

$$
\begin{aligned}
L_{\text{preq}}(x_{1:N})
&= \sum_{t=1}^N -\log_2 p_{\text{Bayes}}(x_t \mid x_{<t}) \\
&= -\log_2 \prod_{t=1}^N p_{\text{Bayes}}(x_t \mid x_{<t}) \\
&= -\log_2 \left(
  \frac{p_{\text{Bayes}}(x_1)}{1}
  \cdot \frac{p_{\text{Bayes}}(x_{1:2})}{p_{\text{Bayes}}(x_1)}
  \cdot \frac{p_{\text{Bayes}}(x_{1:3})}{p_{\text{Bayes}}(x_{1:2})}
  \cdots
  \frac{p_{\text{Bayes}}(x_{1:N})}{p_{\text{Bayes}}(x_{1:N-1})}
\right) \\
&= -\log_2 p_{\text{Bayes}}(x_{1:N}).
\end{aligned}
$$

写进方框，这是整个统计学习与信息论里最漂亮的一条精确恒等式之一：

$$
\boxed{
\sum_{t=1}^N -\log_2 p_{\text{Bayes}}(x_t \mid x_{<t}) \;=\; -\log_2 \prod_{t=1}^N p_{\text{Bayes}}(x_t \mid x_{<t}) \;=\; -\log_2 p_{\text{Bayes}}(x_{1:N}).
}
$$

没有任何渐近近似，**对任意有限样本 $N$、任意维数 $k$ 都精确到小数点后最后一位**！

### 手算闭式验证：Beta(1, 1)–Bernoulli 硬币序列

为了亲手摸到这个恒等式有多硬，假设你在压缩一串 $N$ 次抛硬币结果 $x_{1:N} \in \{0,1\}^N$（共有 $S$ 次正面 $1$、$N-S$ 次反面 $0$），先验选均匀分布 $\theta \sim \mathrm{Beta}(1, 1)$（即 $\pi(\theta)=1,\;\theta\in[0,1]$）。

- **算法 1（直接算全数据贝叶斯边际似然）**：
  $$
  p_{\text{Bayes}}(x_{1:N}) = \int_0^1 \theta^S (1-\theta)^{N-S}\,d\theta = B(S+1, N-S+1) = \frac{S!\,(N-S)!}{(N+1)!}.
  $$
  取 $-\log_2$，总码长就是：
  $$
  -\log_2 p_{\text{Bayes}}(x_{1:N}) = \log_2(N+1) + \log_2 \binom{N}{S}.
  $$
  顺手用 Stirling 近似把 $\log_2 \binom{N}{S}$ 展开（记 $\hat{p} = S/N$）：$\log_2\binom{N}{S} = N H_2(\hat{p}) - \frac{1}{2}\log_2(2\pi N \hat{p}(1-\hat{p})) + o(1)$，加上前面的 $\log_2(N+1) = \log_2 N + o(1)$，正好冒出：
  $$
  -\log_2 p_{\text{Bayes}}(x_{1:N}) = N H_2(\hat{p}) + \frac{1}{2}\log_2 N + \frac{1}{2}\log_2\frac{1}{2\pi\hat{p}(1-\hat{p})} + o(1),
  $$
  和上一节路线 B 的 Laplace 近似（$k=1$，Bernoulli Fisher 信息 $\hat{I}_N = \frac{1}{\hat{p}(1-\hat{p})}$）**连 $O(1)$ 常数项都分毫不差**！
- **算法 2（逐步在线预编码，拉普拉斯继承法则）**：
  在第 $t$ 步，已知前面有 $s_{t-1}$ 个 $1$ 和 $f_{t-1}$ 个 $0$（$s_{t-1}+f_{t-1}=t-1$），后验是 $\mathrm{Beta}(s_{t-1}+1, f_{t-1}+1)$，所以后验预测概率就是经典的**拉普拉斯平滑**：
  $$
  p_{\text{Bayes}}(x_t = 1 \mid x_{<t}) = \frac{s_{t-1} + 1}{t + 1}, \qquad p_{\text{Bayes}}(x_t = 0 \mid x_{<t}) = \frac{f_{t-1} + 1}{t + 1}.
  $$
  把 $t = 1, \dots, N$ 的每步预测概率连乘起来：
  - 分母永远是 $2 \times 3 \times \cdots \times (N+1) = (N+1)!$；
  - 分子里，每出现第 $1, 2, \dots, S$ 次正面依次乘上 $1, 2, \dots, S$（即 $S!$），每出现第 $1, 2, \dots, N-S$ 次反面依次乘上 $1, 2, \dots, N-S$（即 $(N-S)!$）——**无论正面和反面按什么顺序穿插，分子分母连乘永远严格等于 $\frac{S!(N-S)!}{(N+1)!}$**！

### 为什么这对理解深度学习、上下文学习（ICL）与权重衰减极其关键？

把「在线损失曲线下面积 = 精确 MDL」这句话翻译回深度学习的语言，三个原本散落的现象立刻串成一条线：

1. **为什么「学得快」本质上就是「模型简单」？**
   看下面的图 2（左面板）：在真实二次函数数据上，一个 **2 阶模型**只需要看 $3\sim 5$ 个点，在线损失就一头扎到不可约噪声底线；而一个 **8 阶过参数模型**在前 $15$ 个点上不断过拟合乱猜，每一步都要吃下高额预测惩罚，尽管它在 $t=40$ 时的最终训练损失甚至比 2 阶模型更低，但**整条在线损失曲线下面积（总描述长度）比 2 阶模型整整多出 $+27.3$ 比特的「复杂度税」**！
2. **上下文学习（In-Context Learning, ICL）就是在现场跑预编码！**
   把一篇从未见过的新领域文章 $x_1, x_2, \dots, x_L$ 喂给一个冻结权重的大语言模型，记录从第 1 个 token 到第 $L$ 个 token 的条件交叉熵 $-\log_2 q_\theta(x_t \mid x_{<t})$。如果模型上下文学习能力强，前几个例子看完后损失断崖式下跌，整篇文档的总对数损失（曲线下面积）大幅缩短——**更强的 ICL 能力，数学上就是更短的预编码描述长度**。
3. **SGD + 权重衰减（Weight Decay）为什么是隐式的 MDL 压缩器？**
   标准训练目标 $\mathcal{L}(W) = \sum_{t=1}^N -\ln q_W(x_t \mid x_{<t}) + \frac{\lambda}{2}\|W\|_2^2$ 中，第一项是数据编码长度 $L(D \mid W)$，第二项 L2 权重衰减正比于各向同性高斯先验 $W \sim \mathcal{N}(0, \sigma_w^2 I)$ 的负对数先验 $-\ln \pi(W) = \frac{1}{2\sigma_w^2}\|W\|_2^2 + \text{const}$——它就是在持续压缩权重比特 $L(W)$。再加上 Blier & Ollivier（2018）的发现：就算不显式存权重，用分块在线 SGD 跑出来的预编码曲线下面积，也远小于传统两段式权重码长，真正揭示了深度网络超强压缩力的来源。

---

## 3．Kolmogorov 复杂度与 Solomonoff 归纳：压缩的理论极限

MDL 和贝叶斯预编码都还需要你**先手工挑一个模型族 $\mathcal{H}$**（多项式、线性模型、Transformer……）。现在把人类先验彻底拿掉，问一个终极理论问题：

> 如果允许我们动用**世界上所有可能的计算机程序**（所有图灵机），压缩一串数据 $x$ 的终极极限是多少？基于这个终极极限做序列预测，到底能准到什么程度？

答案由 Kolmogorov、Chaitin 和 Solomonoff 在 1960 年代联手给出。

### 前缀 Kolmogorov 复杂度与不变性定理

回顾 [信息论与压缩 01](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/01-%E4%BF%A1%E6%81%AF%E7%86%B5%E3%80%81%E4%BA%A4%E5%8F%89%E7%86%B5%E3%80%81Kraft-%E4%B8%8D%E7%AD%89%E5%BC%8F%E4%B8%8E%E7%AE%97%E6%9C%AF%E7%BC%96%E7%A0%81/) 的前缀码思想：为了让两个程序拼在一起时不产生断句歧义（并且为了能套用 Kraft 不等式构造概率分布），我们要求通用图灵机 $U$ 是**前缀无关的（Prefix-Free）**——如果 $p$ 是让 $U$ 停机的合法程序，那么 $p$ 的任何真延长 $pq$（$q \ne \varepsilon$）都不是合法输入。

**定义（前缀 Kolmogorov 复杂度）**：给定前缀通用图灵机 $U$，有限二进制串 $x \in \{0,1\}^*$ 的前缀 Kolmogorov 复杂度定义为输出 $x$ 并停机的最短二进制程序长度（单位：比特）：

$$
\boxed{
K_U(x) = \min \big\{\, |p| : p \in \{0,1\}^*,\; U(p) = x \,\big\}.
}
$$

马上有人会质疑：你换一门编程语言（Python vs C vs 汇编），程序长度不就全变了吗？这个定义还有客观性吗？下面这条 3 行定理一锤定音。

**定理 1（不变性定理，Invariance Theorem）**：存在一台前缀通用图灵机 $U$，使得对任意其他前缀图灵机 $V$，都存在仅依赖于 $(U, V)$ 而**与数据 $x$ 无关**的常数 $c_{U,V}$，满足：

$$
K_U(x) \le K_V(x) + c_{U,V}, \qquad \forall x \in \{0,1\}^*.
$$

若 $V$ 同样是通用图灵机，则对所有串 $x$ 均有 $|K_U(x) - K_V(x)| \le \max(c_{U,V}, c_{V,U})$。

**证明（3 行）**：
1. 因为 $U$ 是通用的，它可以接收「一个自定界的 $V$-解释器（编译器）二进制代码 $\langle V \rangle$」拼接「任意 $V$ 的合法程序 $p$」，模拟运行 $V(p)$ 并输出相同结果，即 $U(\langle V \rangle p) = V(p)$。
2. 对任意串 $x$，取 $V$ 上输出 $x$ 的最短程序 $p^*$（$|p^*| = K_V(x)$），则拼接串 $\langle V \rangle p^*$ 是 $U$ 上输出 $x$ 的一个合法程序。
3. 最短程序长度不大于任意可行程序长度，故 $K_U(x) \le |\langle V \rangle p^*| = |\langle V \rangle| + |p^*| = K_V(x) + c_{U,V}$，其中 $c_{U,V} = |\langle V \rangle|$ 只是「编译器本身的体积」，写完就固定死，和数据 $x$ 有一万亿比特还是十比特毫无关系。$\square$

所以以后我们省去下标，直接简记为 $K(x)$（默认差一个与 $x$ 无关的常数 $O(1)$）。

### 6 行硬核证明：为什么 $K(x)$ 绝对不可计算？

既然 $K(x)$ 这么美，能不能写个终极压缩器 `perfect_zip(x)`，给它任何文件 $x$，它都帮你找出那个绝对最短的程序 $p^*$？**绝对不可能！** 下面用 Berry 悖论（「不能用少于二十个汉字描述的最小正整数」）的严格图灵机版本，6 行证死 $K(x)$ 的不可计算性。

**定理 2（$K(x)$ 的不可计算性）**：不存在总能停机的算法 $A$，对一切二进制串 $x \in \{0,1\}^*$ 输出 $K(x)$。

**证明（反证法，6 步）**：
1. **反设**：假设存在总停机程序 $A$，输入任意 $x$ 都能算出精确值 $A(x) = K(x)$。
2. **确认高复杂度串必然存在（鸽笼原理）**：长度 $\le L$ 的二进制程序至多只有 $\sum_{\ell=0}^L 2^\ell = 2^{L+1}-1$ 个，但长度为 $L+1$ 的二进制串就有 $2^{L+1}$ 个。因此对任意正整数 $L$，至少存在一个串满足 $K(x) > L$。
3. **构造矛盾程序 $P_L$**：把整数 $L$ 用自定界编码写进程序头（至多占 $2\lceil\log_2 L\rceil + 2$ 比特），后面接固定枚举逻辑：按长度从短到长、同长度按字典序枚举所有串 $x \in \{0,1\}^*$，逐一调用 $A(x)$，一旦发现**第一个**满足 $A(x) > L$ 的串 $x^*$，立刻输出 $x^*$ 并停机。
4. **验证停机**：由第 2 步，$x^*$ 必定存在，所以 $P_L$ 必定在有限步内停机并输出 $x^*$。
5. **给 $K(x^*)$ 算上界**：既然 $P_L$ 输出了 $x^*$，那么 $K(x^*)$ 至多等于程序 $P_L$ 本身的长度：
   $$
   K(x^*) \le |P_L| \le C_A + 2\lceil \log_2 L \rceil + 2,
   $$
   其中常数 $C_A$ 是算法 $A$ 和枚举循环的固定代码长度（与 $L$ 无关）。
6. **触发矛盾**：当 $L$ 选得足够大时，线性增长的 $L$ 必然严格碾压对数增长的 $C_A + 2\lceil\log_2 L\rceil + 2$，于是推出
   $$
   K(x^*) \le C_A + 2\lceil \log_2 L \rceil + 2 < L,
   $$
   与 $P_L$ 挑出 $x^*$ 的条件 $K(x^*) > L$ 正面相撞！矛盾，故算法 $A$ 不存在。$\square$

（顺带一提：$K(x)$ 虽然不可计算，但它是**上半可计算的（upper semi-computable）**——你可以把所有程序按交叉步长并行跑，每找到一个输出 $x$ 的更短程序就刷新一次当前最短记录 $K_t(x)$。这个上界会单调下降并最终落到真值 $K(x)$，你只是永远没法确信「明天会不会冒出一个已经跑了一万年的更短程序突然停机吐出 $x$」。这也从根本上解释了为什么压缩软件和 LLM 架构永远有改进空间，永远不存在「终极通用压缩器」。）

### Solomonoff 通用半测度与收敛定理（零跳步完整推导）

现在把前缀复杂度从「单个静态文件」搬到「无限序列的在线预测」。设想我们面对一串源源不断到来的比特流 $x_1, x_2, \dots \in \{0,1\}^\infty$，它由某个未知但**可计算**的真实概率分布 $\mu$ 生成（例如物理定律驱动的自然界，或某个确定性/随机程序）。

Ray Solomonoff（1964）给所有可能的生成程序分配一个**奥卡姆先验**：长度越短的程序权重呈指数级越大，给长度为 $|p|$ 的程序赋权 $2^{-|p|}$。定义有限前缀 $x \in \{0,1\}^n$ 的 **Solomonoff 通用先验半测度（Universal Semimeasure）**：

$$
\boxed{
M(x) = \sum_{p:\; U(p) = x*} 2^{-|p|},
}
$$

这里 $U(p) = x*$ 表示单调通用前缀图灵机 $U$ 在输入程序 $p$ 后，输出带的前缀以 $x$ 开头（不管后面继续吐什么、也不管之后停不停机）。

为什么 $M(x)$ 不会加爆超过 $1$？正是因为第 01 章的 **Kraft 不等式**！对任意固定长度 $n$，能吐出不同 $n$-比特前缀 $x$ 与 $x'$ 的最小程序集合互不相交且满足前缀无关性，因此：

$$
\sum_{x \in \{0,1\}^n} M(x) \le 1, \qquad M(x0) + M(x1) \le M(x) \le M(\varepsilon) \le 1.
$$

（注意这里的不等号 $\le$：因为有些程序跑进死循环不再输出下一个比特，概率质量会有泄露，所以 $M$ 是一个**半测度 semimeasure** 而不是严格和为 $1$ 的测度。为了在下面套用 $D_{\mathrm{KL}} \ge 0$ 与 Pinsker 不等式时**杜绝任何数学漏洞**，我们在每一步做一次标准的条件归一化：

$$
\bar{M}(a \mid x_{<t}) = \frac{M(x_{<t} a)}{M(x_{<t} 0) + M(x_{<t} 1)}, \qquad a \in \{0, 1\}.
$$

因为 $M(x_{<t} 0) + M(x_{<t} 1) \le M(x_{<t})$，所以每一步归一化后的真实概率分布 $\bar{M}$ 严格满足 $\bar{M}(a \mid x_{<t}) \ge \frac{M(x_{<t} a)}{M(x_{<t})}$。把 $t=1,\dots,n$ 连乘起来，立刻得：

$$
\bar{M}(x_{1:n}) = \prod_{t=1}^n \bar{M}(x_t \mid x_{<t}) \ge \prod_{t=1}^n \frac{M(x_{1:t})}{M(x_{1:t-1})} = \frac{M(x_{1:n})}{M(\varepsilon)} \ge M(x_{1:n})!
$$

这一步既保证了 $\bar{M}(\cdot \mid x_{<t})$ 是严格的合法概率分布，又让后面的支配不等式变得更强！）

现在，一步不跳，证明信息论与统计学习里最震撼的定理之一——**Solomonoff 收敛定理（1978）**。

**定理 3（Solomonoff 收敛定理）**：设 $\mu$ 是 $\{0,1\}^\infty$ 上任意可计算的真实概率测度，其前缀 Kolmogorov 复杂度为 $K(\mu)$（单位：比特）。使用归一化的 Solomonoff 预测分布 $\bar{M}(\cdot \mid x_{<t})$ 进行序列预测，其无限期累积预期 KL 散度与总预期 $\ell_1$ 平方误差严格有界：

$$
\boxed{
\sum_{t=1}^\infty \mathbb{E}_{x_{<t} \sim \mu}\Big[D_{\mathrm{KL}}^{\text{nat}}\big(\mu(\cdot \mid x_{<t}) \,\|\, \bar{M}(\cdot \mid x_{<t})\big)\Big] \le K(\mu)\,\ln 2,
}
$$

$$
\boxed{
\sum_{t=1}^\infty \mathbb{E}_{x_{<t} \sim \mu}\Big[\big\|\mu(\cdot \mid x_{<t}) - \bar{M}(\cdot \mid x_{<t})\big\|_1^2\Big] \le 2\,K(\mu)\,\ln 2.
}
$$

（注：此处特意标出 $D_{\mathrm{KL}}^{\text{nat}}$ 使用自然对数 $\ln$（单位 nats），因此上界是 $K(\mu)\ln 2$ nats；若改用 $\log_2$ 计（单位 bits），上界恰好就是 $K(\mu)$ bits！但套用标准 Pinsker 不等式 $\frac{1}{2}\|p-q\|_1^2 \le D_{\mathrm{KL}}^{\text{nat}}(p\|q)$ 时**必须用自然对数 nats**，千万别漏掉 $\ln 2$ 因子！）

**零跳步 4 步完整证明**：

- **第 1 步（通用支配性，Universal Dominance）**：
  因为真实环境 $\mu$ 是可计算的，通用混合半测度 $M$ 囊括了一切可计算半测度，且以至少 $2^{-K(\mu)}$ 的先验权重包含 $\mu$，因此对一切长度 $n \ge 1$ 与一切前缀 $x_{1:n} \in \{0,1\}^n$：
  $$
  \bar{M}(x_{1:n}) \ge M(x_{1:n}) \ge 2^{-K(\mu)}\,\mu(x_{1:n}).
  $$
  移项整理（对所有 $\mu(x_{1:n}) > 0$ 的序列）：
  $$
  \frac{\mu(x_{1:n})}{\bar{M}(x_{1:n})} \le 2^{K(\mu)}
  \implies
  \ln \frac{\mu(x_{1:n})}{\bar{M}(x_{1:n})} \le K(\mu)\,\ln 2.
  $$

- **第 2 步（KL 链式法则与精确伸缩求和）**：
  把前 $n$ 步的期望单步 KL 散度写成联合分布 $\mu(x_{1:n})$ 下的期望，合并对数求和成连乘：
  $$
  \begin{aligned}
  \sum_{t=1}^n \mathbb{E}_{x_{<t} \sim \mu}\Big[D_{\mathrm{KL}}^{\text{nat}}\big(\mu(\cdot \mid x_{<t}) \,\|\, \bar{M}(\cdot \mid x_{<t})\big)\Big]
  &= \sum_{t=1}^n \sum_{x_{<t}} \mu(x_{<t}) \sum_{x_t \in \{0,1\}} \mu(x_t \mid x_{<t})\,\ln\frac{\mu(x_t \mid x_{<t})}{\bar{M}(x_t \mid x_{<t})} \\
  &= \sum_{t=1}^n \mathbb{E}_{x_{1:n} \sim \mu}\!\left[\ln\frac{\mu(x_t \mid x_{<t})}{\bar{M}(x_t \mid x_{<t})}\right] \\
  &= \mathbb{E}_{x_{1:n} \sim \mu}\!\left[\ln \prod_{t=1}^n \frac{\mu(x_t \mid x_{<t})}{\bar{M}(x_t \mid x_{<t})}\right] \\
  &= \mathbb{E}_{x_{1:n} \sim \mu}\!\left[\ln \frac{\mu(x_{1:n})}{\bar{M}(x_{1:n})}\right].
  \end{aligned}
  $$
  将第 1 步的逐点上界 $\ln \frac{\mu(x_{1:n})}{\bar{M}(x_{1:n})} \le K(\mu)\ln 2$ 代入期望，立得对**任意** $n \ge 1$：
  $$
  \sum_{t=1}^n \mathbb{E}_{x_{<t} \sim \mu}\Big[D_{\mathrm{KL}}^{\text{nat}}\big(\mu(\cdot \mid x_{<t}) \,\|\, \bar{M}(\cdot \mid x_{<t})\big)\Big] \le K(\mu)\,\ln 2.
  $$

- **第 3 步（套用 Pinsker 不等式转为 $\ell_1$ 预测误差）**：
  因为 $\mu(\cdot \mid x_{<t})$ 和 $\bar{M}(\cdot \mid x_{<t})$ 都是合法的概率分布，由标准 **Pinsker 不等式** $\frac{1}{2}\|p - q\|_1^2 \le D_{\mathrm{KL}}^{\text{nat}}(p \| q)$，每一步都有：
  $$
  \frac{1}{2}\,\mathbb{E}_{x_{<t} \sim \mu}\Big[\big\|\mu(\cdot \mid x_{<t}) - \bar{M}(\cdot \mid x_{<t})\big\|_1^2\Big]
  \le \mathbb{E}_{x_{<t} \sim \mu}\Big[D_{\mathrm{KL}}^{\text{nat}}\big(\mu(\cdot \mid x_{<t}) \,\|\, \bar{M}(\cdot \mid x_{<t})\big)\Big].
  $$
  两边乘 $2$ 并从 $t=1$ 加到 $n$，再令 $n \to \infty$（每一项非负，部分和单调有界必收敛）：
  $$
  \sum_{t=1}^\infty \mathbb{E}_{x_{<t} \sim \mu}\Big[\big\|\mu(\cdot \mid x_{<t}) - \bar{M}(\cdot \mid x_{<t})\big\|_1^2\Big] \le 2\,K(\mu)\,\ln 2 < \infty.
  $$

- **第 4 步（读出极其惊人的收敛结论）**：
  一个非负级数的无穷和居然被一个有限常数 $2 K(\mu)\ln 2$ 死死封顶！这意味着：
  1. 单步预测误差必然趋近于零：$\lim_{t\to\infty}\mathbb{E}\big[\|\mu(\cdot\mid x_{<t}) - \bar{M}(\cdot\mid x_{<t})\|_1^2\big] = 0$；
  2. 更强的是，**一辈子犯大错的次数都有硬上限**！设容忍阈值 $\varepsilon > 0$，由马尔可夫/计数论证，整个无穷时间轴上，预期预测误差 $\mathbb{E}[\|\mu_t - \bar{M}_t\|_1^2] \ge \varepsilon^2$ 的时间步最多只能出现 $\lfloor 2K(\mu)\ln 2 / \varepsilon^2 \rfloor$ 次；
  3. 而在二元字母表 $\{0,1\}$ 上，$\|\mu - \bar{M}\|_1 = 2|\mu(1\mid x_{<t}) - \bar{M}(1\mid x_{<t})|$，两边平方再除以 $4$，单点概率平方误差之和甚至只有 $\sum_{t=1}^\infty \mathbb{E}\big[(\mu(1\mid x_{<t}) - \bar{M}(1\mid x_{<t}))^2\big] \le \frac{1}{2}K(\mu)\ln 2$！$\square$

把预编码面积恒等式和 Solomonoff 收敛界放在一起看，视觉上简直是镜像双生：

![预编码面积恒等式与 Solomonoff 归纳收敛界](/notes-assets/9a80bae35fc94044ad2dad04.svg)

---

## 4．「语言建模即压缩」的真实账本与可运行 Python 实验

看到 Solomonoff 定理和 MDL 这么漂亮，难怪这两年「Compression is Intelligence」「Language Modeling Is Compression」（Delétang et al., ICLR 2024）火遍全网。Delétang 等人把 Chinchilla 70B 接上第 01 章的算术编码器去压 $1\text{ GB}$ 的英文维基百科（`enwik9`），在**不算模型权重**的情况下，Chinchilla 70B 把 $1\text{ GB}$ 文本压到了约 $8.3\%$（约 $0.66\text{ bits/byte}$），远远甩开 `gzip`（约 $32.5\%$，$2.60\text{ bits/byte}$）和 `zstd -19`（约 $26.9\%$，$2.15\text{ bits/byte}$）。

可一旦把**两段式 MDL 的第一段——模型权重 $|W_{\text{model}}|$** 端上桌，很多科普文章绝口不提的残酷现实就露出来了。

### 完整比特总账：大模型压缩到底要多大数据才能摊平权重？

要把一段长度为 $S$ 字节（$8S$ 比特）的语料无损发给一个没有预装该大模型的接收方，总传输体积是：

$$
\boxed{
L_{\text{total}}(S) = |W_{\text{model}}| + \frac{r_{\text{bpb}}}{8} \cdot S \quad (\text{字节}),
}
$$

其中 $|W_{\text{model}}|$ 是解压缩程序（含模型权重）的固定体积，$r_{\text{bpb}}$ 是每字节平均交叉熵（bits/byte，算术编码的理论极限速率）。

为了账目毫不含糊，下面统一采用十进制单位（$1\text{ MB} = 10^6\text{ B}$，$1\text{ GB} = 10^9\text{ B}$），对比四套真实量级的无损压缩方案：
- **`gzip`**：程序开销 $0.1\text{ MB}$（$0.0001\text{ GB}$），英文维基文本速率 $2.60\text{ bits/byte}$（$32.50\%$）；
- **`zstd -19`**：程序开销 $0.5\text{ MB}$（$0.0005\text{ GB}$），速率 $2.15\text{ bits/byte}$（$26.875\%$）；
- **`7B LLM (INT4)` + 算术编码**：权重体积 $7\times 10^9 \times 0.5\text{ B} = 3.50\text{ GB}$，典型交叉熵速率 $0.85\text{ bits/byte}$（$10.625\%$）；
- **`70B LLM (INT4)` + 算术编码**：权重体积 $35.0\text{ GB}$，交叉熵速率 $0.66\text{ bits/byte}$（$8.25\%$）。

算出各档语料规模下的**真实总压缩体积与有效压缩率**（总压缩体积 / 原始大小）：

| 原始语料大小 $S$ | `gzip` 总大小（占比） | `zstd -19` 总大小（占比） | `7B INT4` 总大小（占比） | `70B INT4` 总大小（占比） | 真实赢家 |
| ---: | ---: | ---: | ---: | ---: | :--- |
| **10 MB** | 3.35 MB (33.5%) | **3.19 MB (31.9%)** | 3.501 GB (**35,011%**) | 35.001 GB (**350,008%**) | `zstd -19` |
| **100 MB** | 32.6 MB (32.6%) | **27.4 MB (27.4%)** | 3.511 GB (3,511%) | 35.008 GB (35,008%) | `zstd -19` |
| **1 GB** | 325 MB (32.5%) | **269 MB (26.9%)** | 3.606 GB (**360.6%**) | 35.083 GB (3,508%) | `zstd -19` |
| **10 GB** | 3.250 GB (32.5%) | **2.688 GB (26.9%)** | 4.563 GB (45.6%) | 35.825 GB (358.3%) | `zstd -19` |
| **21.54 GB** | 7.001 GB (32.5%) | **5.789 GB (26.9%)** | **5.789 GB (26.9%)** | 36.777 GB (170.7%) | **7B 精确反超点！** |
| **100 GB** | 32.50 GB (32.5%) | 26.88 GB (26.9%) | **14.13 GB (14.1%)** | 43.25 GB (43.2%) | `7B INT4` |
| **500 GB** | 162.5 GB (32.5%) | 134.4 GB (26.9%) | **56.63 GB (11.3%)** | 76.25 GB (15.2%) | `7B INT4` |

手算一下反超交叉点：
- **`7B INT4` 反超 `zstd -19`**：
  $$
  3.50 + 0.10625\,S^* = 0.0005 + 0.26875\,S^*
  \implies S^* = \frac{3.4995}{0.1625} \approx \mathbf{21.54\text{ GB}}!
  $$
- **`70B INT4` 反超 `zstd -19`**：$S^* = \frac{34.9995}{0.26875 - 0.0825} \approx \mathbf{187.9\text{ GB}}$；
- **`70B INT4` 反超 `7B INT4`**：$S^* = \frac{31.50}{0.10625 - 0.0825} \approx \mathbf{1{,}326\text{ GB}}$（超过 $1.3\text{ TB}$）！

这笔账一眼就捅破了一层窗户纸：**在 $1\text{ GB}$ 的 `enwik9` 上，把 7B INT4 权重算进来，总包体积是 $3.61\text{ GB}$——非但没压缩，反而膨胀成了原文件的 $3.6$ 倍！** 只有当你把大模型当成「预训练在几万亿字节互联网语料上、用于压缩几百 GB 到 TB 级数据的通用底座」时，参数摊销才会真正跨过交叉点。这和开头模 97 加法的 Grokking 相变是一模一样的双曲线摊销逻辑：

![两段式 MDL 的相变与摊销：Grokking 交叉点与大模型压缩交叉点](/notes-assets/3d651631db718e6327e978cf.svg)

### 可运行 Python 实验：零依赖验证预编码恒等式、BIC 模型选择与 Grokking 账本

下面两段脚本**只用 Python 标准库**（无需安装任何第三方包），可以直接复制到终端跑一遍，亲眼验证：
1. 在 Beta-Bernoulli 与高维贝叶斯多项式回归里，逐步累加的**在线预编码总比特**与一次性算出的**精确负对数边际似然**吻合到 $10^{-12}$ 比特，而单纯看 MLE 会严重过拟合选出 8 阶多项式，BIC 和预编码则精准锁定真实的 2 阶模型；
2. 模 97 加法的两段式 MDL 账本精确复现 $N^* \approx 3{,}021$（$32.1\%$）的相变交叉点。

```python
import math
import random

# ==============================================================================
# 实验 1：Prequential MDL == 精确贝叶斯边际似然 vs BIC vs MLE 模型选择
# ==============================================================================
def mat_mul(A, B):
    m, k, n = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][r] * B[r][j] for r in range(k)) for j in range(n)] for i in range(m)]

def mat_T(A):
    return [list(row) for row in zip(*A)]

def cholesky(A):
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][r] * L[j][r] for r in range(j))
            L[i][j] = math.sqrt(max(A[i][i] - s, 1e-15)) if i == j else (A[i][j] - s) / L[j][j]
    return L

def chol_solve(L, b):
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(L[i][r] * y[r] for r in range(i))) / L[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(L[r][i] * x[r] for r in range(i + 1, n))) / L[i][i]
    return x

# Part A: Beta(1,1)-Bernoulli 离散序列验证
rng = random.Random(42)
seq = [1 if rng.random() < 0.72 else 0 for _ in range(200)]
N, S = len(seq), sum(seq)

preq_bits, s_prev = 0.0, 0
for t, x_t in enumerate(seq, start=1):
    p1 = (s_prev + 1) / (t + 1)  # 拉普拉斯后验预测分布
    preq_bits += -math.log2(p1 if x_t == 1 else (1.0 - p1))
    s_prev += x_t

exact_bits = -(math.lgamma(S + 1) + math.lgamma(N - S + 1) - math.lgamma(N + 2)) / math.log(2)
p_hat = S / N
mle_bits = -(S * math.log2(p_hat) + (N - S) * math.log2(1.0 - p_hat))
bic_bits = mle_bits + 0.5 * math.log2(N)
laplace_bits = bic_bits + 0.5 * math.log2(1.0 / (p_hat * (1.0 - p_hat))) - 0.5 * math.log2(2 * math.pi)

print("=== Part A: Beta(1,1)-Bernoulli (N=200, S=146) ===")
print(f"在线预编码总和   : {preq_bits:.12f} bits")
print(f"精确 -log2 p(D)  : {exact_bits:.12f} bits (|差值| = {abs(preq_bits - exact_bits):.2e})")
print(f"MLE / BIC / Laplace: {mle_bits:.3f} / {bic_bits:.3f} / {laplace_bits:.3f} bits\n")

# Part B: 真实 2 阶多项式数据上的模型选择（注：连续高斯密度下输出的是微分码长，各模型差相同量化常数）
rng2 = random.Random(7)
N_reg, sigma, tau2 = 40, 0.50, 4.0
x_reg = [-2.0 + 4.0 * i / (N_reg - 1) for i in range(N_reg)]
rng2.shuffle(x_reg)
y_reg = [1.2 - 0.8 * x + 0.5 * x * x + rng2.gauss(0.0, sigma) for x in x_reg]

print("=== Part B: 多项式模型选择 (真实阶数 deg=2, N=40, sigma=0.50) ===")
print(f"{'deg':>3} {'k':>3} | {'MLE(bits)':>10} {'BIC(bits)':>10} {'ExactMarg':>10} {'PreqSum':>10} | {'|Marg-Preq|':>11}")
for deg in [1, 2, 3, 5, 8]:
    k = deg + 1
    X = [[x ** j for j in range(k)] for x in x_reg]
    XT = mat_T(X)
    XTX = mat_mul(XT, X)
    for i in range(k):
        XTX[i][i] += 1e-12
    XTy = [sum(XT[i][r] * y_reg[r] for r in range(N_reg)) for i in range(k)]
    w_mle = chol_solve(cholesky(XTX), XTy)
    rss = sum((y_reg[t] - sum(X[t][j] * w_mle[j] for j in range(k))) ** 2 for t in range(N_reg))
    mle_b = (0.5 * N_reg * math.log(2 * math.pi * sigma ** 2) + rss / (2 * sigma ** 2)) / math.log(2)
    bic_b = mle_b + 0.5 * k * math.log2(N_reg)

    # 精确贝叶斯边际似然 y ~ N(0, sigma^2 I + tau^2 X X^T)
    XXT = mat_mul(X, XT)
    Cov = [[(sigma ** 2 if i == j else 0.0) + tau2 * XXT[i][j] for j in range(N_reg)] for i in range(N_reg)]
    L_cov = cholesky(Cov)
    logdet = 2.0 * sum(math.log(L_cov[i][i]) for i in range(N_reg))
    alpha = chol_solve(L_cov, y_reg)
    quad = sum(y_reg[i] * alpha[i] for i in range(N_reg))
    marg_b = 0.5 * (N_reg * math.log(2 * math.pi) + logdet + quad) / math.log(2)

    # 逐步在线预编码（Kalman/贝叶斯线性回归递推）
    mu = [0.0] * k
    Sig = [[tau2 if i == j else 0.0 for j in range(k)] for i in range(k)]
    preq_nats = 0.0
    for t in range(N_reg):
        phi = X[t]
        pm = sum(phi[j] * mu[j] for j in range(k))
        S_phi = [sum(Sig[i][j] * phi[j] for j in range(k)) for i in range(k)]
        pv = sigma ** 2 + sum(phi[i] * S_phi[i] for i in range(k))
        preq_nats += 0.5 * math.log(2 * math.pi * pv) + ((y_reg[t] - pm) ** 2) / (2 * pv)
        err = y_reg[t] - pm
        Kg = [S_phi[i] / pv for i in range(k)]
        mu = [mu[i] + Kg[i] * err for i in range(k)]
        Sig = [[Sig[i][j] - Kg[i] * S_phi[j] for j in range(k)] for i in range(k)]
    preq_b = preq_nats / math.log(2)
    mark = " <-- 胜出" if deg == 2 else ""
    print(f"{deg:3d} {k:3d} | {mle_b:10.2f} {bic_b:10.2f} {marg_b:10.2f} {preq_b:10.2f} | {abs(marg_b-preq_b):11.2e}{mark}")
```

直接运行的精确输出：

```text
=== Part A: Beta(1,1)-Bernoulli (N=200, S=146) ===
在线预编码总和   : 171.965354244302 bits
精确 -log2 p(D)  : 171.965354244302 bits (|差值| = 2.27e-13)
MLE / BIC / Laplace: 168.293 / 172.115 / 171.961 bits

=== Part B: 多项式模型选择 (真实阶数 deg=2, N=40, sigma=0.50) ===
deg   k |  MLE(bits)  BIC(bits)  ExactMarg    PreqSum | |Marg-Preq|
  1   2 |      72.70      78.03      82.99      82.99 |    3.69e-13
  2   3 |      34.79      42.77      49.75      49.75 |    1.92e-13 <-- 胜出
  3   4 |      33.93      44.58      53.90      53.90 |    8.53e-13
  5   6 |      30.96      46.93      61.33      61.33 |    2.82e-12
  8   9 |      28.85      52.80      75.86      75.86 |    2.11e-10
```

再附一段极简脚本，直接核对模 97 加法的 Grokking 相变账本与软输出残差下的临界点偏移：

```python
import math

# ==============================================================================
# 实验 2：模 97 加法（9,409 对）查表记忆 vs 紧凑傅里叶电路的 MDL 相变账本
# ==============================================================================
p = 97
total_pairs = p * p
bits_per_label = math.log2(p)  # 6.599913 bits
L_header = 64.0                # 协议头
L_fourier = 2000 * 10.0        # 2,000 个有效权重 × 10 比特精度 = 20,000 bits

N_star = (L_fourier - L_header) / bits_per_label
print(f"精确零残差相变点 N* = {N_star:.2f} 对 (占 {total_pairs} 的 {N_star/total_pairs*100:.2f}%)")

for frac in [0.10, 0.20, 0.30, 0.35, 0.50, 0.80]:
    N = int(round(frac * total_pairs))
    L_mem = L_header + N * bits_per_label
    winner = "查表记忆更短" if L_mem < L_fourier else "傅里叶泛化胜出 (Grokking)"
    print(f"  比例 {frac*100:4.0f}% (N={N:4d}): 记忆={L_mem:8.1f} bits | 傅里叶={L_fourier:7.1f} bits -> {winner}")

# 检验软输出（每样本正确概率 0.99，残差 -log2(0.99) = 0.0145 bits/样本）
soft_residual = -math.log2(0.99)
N_star_soft = (L_fourier - L_header) / (bits_per_label - soft_residual)
print(f"软输出 (p=0.99) 相变点 N* = {N_star_soft:.2f} 对 (占 {N_star_soft/total_pairs*100:.2f}%)")
```

运行结果与开头手算一字不差：

```text
精确零残差相变点 N* = 3020.65 对 (占 9409 的 32.10%)
  比例   10% (N= 941): 记忆=  6274.5 bits | 傅里叶=20000.0 bits -> 查表记忆更短
  比例   20% (N=1882): 记忆= 12485.0 bits | 傅里叶=20000.0 bits -> 查表记忆更短
  比例   30% (N=2823): 记忆= 18695.6 bits | 傅里叶=20000.0 bits -> 查表记忆更短
  比例   35% (N=3293): 记忆= 21797.5 bits | 傅里叶=20000.0 bits -> 傅里叶泛化胜出 (Grokking)
  比例   50% (N=4704): 记忆= 31110.0 bits | 傅里叶=20000.0 bits -> 傅里叶泛化胜出 (Grokking)
  比例   80% (N=7527): 记忆= 49741.5 bits | 傅里叶=20000.0 bits -> 傅里叶泛化胜出 (Grokking)
软输出 (p=0.99) 相变点 N* = 3027.30 对 (占 32.17%)
```

---

## 5．「压缩即智能」的四道数学硬边界与手算反例

到这里，压缩理论看上去几乎无所不能：它推出了奥卡姆剃刀、解释了 Grokking 相变、统一了贝叶斯边际似然与在线学习、给出了 Solomonoff 最优归纳收敛界。

正因为如此，工程圈和科普界才特别容易滑向一个危险的口号——**「只要把下一 token 预测（无损压缩）做到极致，通用人工智能（AGI）就自动诞生了」**。

下面我们用**四个无法辩驳的数学反例**，把「压缩」与「智能」之间那四道真实存在的硬墙砸出来。

### 边界 ①：不可压缩 ≠ 智能——白噪声、密文与 Bennett 逻辑深度

先算一条 3 行计数定理：从所有 $2^n$ 条长度为 $n$ 的二进制串里均匀随机抽一条 $x$，它有多大概率几乎完全不可压缩？

因为长度严格小于 $n - c$ 的二进制程序最多只有 $\sum_{\ell=0}^{n-c-1} 2^\ell = 2^{n-c} - 1 < 2^{n-c}$ 个，所以至多只有不到 $2^{n-c}$ 条串能被压缩至少 $c$ 比特。换句话说：

$$
\mathbb{P}_{x \sim \mathrm{Unif}\{0,1\}^n}\big(K(x) \ge n - c\big) > 1 - 2^{-c}.
$$

取 $c = 10$，超过 **$99.9\%$ 的随机串都几乎不可压缩**（$K(x) \ge n - 10$）。同理，把整部英文维基百科拿 AES-256 加密成密文，它的香农熵和 Kolmogorov 复杂度（在不知道密钥的多项式算力意义下）都贴着上限 $|x|$，比牛顿力学、莎士比亚全集、DNA 基因组「信息量更大、更不可压缩」。

可白噪声和乱码里有哪怕一丝一毫的智能吗？没有！

Charles Bennett（1988）和 Murray Gell-Mann 一针见血地指出，人们把「信息长度（随机性）」和「结构深度（组织复杂度）」搞混了：

- **有效复杂度（Effective Complexity，Gell-Mann）**：把数据拆成「规律部分 + 纯随机噪声部分」，真正值得智能提取的，是规律本身的描述长度，而不是把噪声也算进总熵。
- **Bennett 逻辑深度（Logical Depth）**：给定显著度参数 $s$，串 $x$ 的逻辑深度 $\mathrm{Depth}_s(x)$ 定义为——在所有长度不超过 $K(x) + s$ 的近最短程序里，**生成 $x$ 所必须花费的最少计算步数**。

立刻看出三种世界的天壤之别：
1. **周期死规则（`010101...`）**：$K(x) = O(\log n)$ 极低，逻辑深度也极低（一条简单循环瞬间吐完）；
2. **白噪声 / 乱码**：$K(x) \approx n$ 极大，但**逻辑深度几乎为 $0$**——最短程序就是 `print("那串乱码")`，压根不用做任何推演计算；
3. **物理宇宙、数学证明、生物基因组、自然语言**：处于中等复杂度区，但**逻辑深度极大**——底层规律（比如薛定谔方程、ZFC 公理、DNA 调控网络）并不算特别长，但从规则演化到宏观现象需要天文数字般的计算步数！

**压缩只能逼近「去掉表面冗余」；真正体现智能的，是捕捉高逻辑深度里的可复用结构。**

### 边界 ②：计算复杂度壁垒——时间受限的 $K^t(x)$ 与固定深度 Transformer 的 $\mathrm{TC}^0$ 天花板

Kolmogorov 复杂度 $K(x)$ 和 Solomonoff 归纳有一个在工程上致命的盲点：**它们完全不管程序跑多久！** 一个长度只有 200 比特、但需要跑 $2^{500}$ 年才停机的程序，在 $K(x)$ 眼里比一个 300 比特、1 毫秒跑完的程序更「简单」。

把运行时间预算 $t$ 写进定义，就得到**时间受限 Kolmogorov 复杂度（Time-Bounded Kolmogorov Complexity）**：

$$
\boxed{
K^t(x) = \min \big\{\, |p| : U(p) = x \text{ 且在至多 } t \text{ 步内停机} \,\big\}.
}
$$

现实世界里到处都是 **$K(x)$ 极短、但 $K^{\mathrm{poly}(n)}(x)$ 极大** 的硬骨头：
1. **大数质因数分解与单向函数**：两个 $512$-比特素数 $p, q$ 相乘得到 $1024$-比特合数 $N = p \cdot q$ 只要微秒级时间；可给你 $N$ 让你把序列 `(N, p, q)` 里的 $p, q$ 预测出来，最短程序虽然只有区区几百比特（暴力试除），但多项式时间内没有任何已知经典算法能把它压成低熵！
2. **计算不可约系统（如 Rule 110 / Rule 30 元胞自动机）**：规则代码不到 $50$ 比特，给定初始态和步数 $T$，第 $T$ 步的状态 $S_T$ 的无时间限制复杂度 $K(S_T) = O(\log T)$；但如果想在远少于 $T$ 步的时间里直接跳过中间演化「一口猜中」$S_T$，几乎不可能——你必须老老实实把每一步算出来。
3. **固定深度神经网络的 $\mathrm{TC}^0$ 理论天花板**：Merrill & Sabharwal（2023）证明，一个固定层数 $L$、固定精度的标准自回归 Transformer，如果只允许单次前向传播（$O(1)$ 顺序深度）直接吐答案，其表达能力被锁死在常数深度阈值电路类 **$\mathrm{TC}^0$** 内——它连任意长度的多跳图可达性、有限状态机追踪、嵌套括号布尔求值都无法在单步前向里泛化完成！

这正是为什么光把静态权重越做越大、死磕单步交叉熵，永远跨不过复杂推理的墙；也是为什么前沿深度学习必须转向**测试时算力（Test-Time Compute）**——要么把中间计算步摊到显式思维链（CoT）上，要么像 [前沿深度学习 01 · Looped Transformer、循环深度与潜空间推理](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/01-Looped-Transformer%E3%80%81%E5%BE%AA%E7%8E%AF%E6%B7%B1%E5%BA%A6%E4%B8%8E%E6%BD%9C%E7%A9%BA%E9%97%B4%E6%8E%A8%E7%90%86/) 与 [前沿深度学习 04 · 前沿推理、RLVR 与测试时算力扩展](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/04-%E5%89%8D%E6%B2%BF%E6%8E%A8%E7%90%86%E3%80%81RLVR-%E4%B8%8E%E6%B5%8B%E8%AF%95%E6%97%B6%E7%AE%97%E5%8A%9B%E6%89%A9%E5%B1%95/) 里那样，在潜空间里靠循环深度动态拉长计算步数 $t$，把 $K^t(x)$ 真正打下来！

### 边界 ③：观测压缩 ≠ 因果干预——手算两个「比特完全相同、生死截然相反」的平行世界

这是「压缩即智能」最容易被忽视、也最致命的一道盲区：**哪怕你拥有无限观测数据、无限算力，甚至把不可计算的 Solomonoff 归纳真搬到现实里，把观测分布 $P(X, Y)$ 压到了香农熵 $H(X, Y)$ 的绝对理论极限，你依然可能把救命药判断成毒药！**

直接手算一个精确到小数点后零误差的 2 变量二值反例。设医院记录里只观测到两个变量：$X \in \{0, 1\}$（是否服药，$1$ 表示服药）和 $Y \in \{0, 1\}$（是否康复，$1$ 表示康复）。现在构造**两个物理机制完全相反的平行世界 $\mathcal{W}_1$ 和 $\mathcal{W}_2$**：

- **世界 $\mathcal{W}_1$（无混杂的毒药世界：$X \to Y$）**：
  - 一半病人随机服药：$P(X=1) = P(X=0) = 0.5$；
  - 药物直接有害：不服药康复率 $P_{\mathcal{W}_1}(Y=1 \mid X=0) = 0.70$，服药康复率暴跌到 $P_{\mathcal{W}_1}(Y=1 \mid X=1) = 0.30$。
  - 算一下四个联合概率 $P_{\mathcal{W}_1}(X, Y)$：
    $$
    P(0,0) = 0.15,\quad P(0,1) = 0.35,\quad P(1,0) = 0.35,\quad P(1,1) = 0.15.
    $$
  - **干预效应（强制给药 vs 强制停药）**：
    $$
    P_{\mathcal{W}_1}\big(Y=1 \mid \mathrm{do}(X=1)\big) = 0.30, \qquad
    P_{\mathcal{W}_1}\big(Y=1 \mid \mathrm{do}(X=0)\big) = 0.70, \qquad
    \mathrm{ATE}_1 = \mathbf{-0.40}\;\text{（剧毒，绝不能给药！）}.
    $$

- **世界 $\mathcal{W}_2$（被未观测病情严重度 $U$ 混杂的救命药世界：$U \to X,\; U \to Y,\; X \to Y$）**：
  - 隐藏变量 $U \in \{0\text{ 轻症}, 1\text{ 重症}\}$，各占一半：$P(U=0) = P(U=1) = 0.5$；
  - 医生倾向给重症开药：$P(X=1 \mid U=1) = 0.90$，$P(X=1 \mid U=0) = 0.10$；
  - **无论是轻症还是重症，这种药都能把康复率稳稳提高 $+0.20$**：
    - 轻症（$U=0$）：不服药康复率 $0.775$，服药康复率 $0.975$；
    - 重症（$U=1$）：不服药康复率 $0.025$，服药康复率 $0.225$。
  - 现在把隐藏变量 $U$ 边缘化求和，亲手算世界 $\mathcal{W}_2$ 的**观测联合分布 $P_{\mathcal{W}_2}(X, Y)$**：
    - $P_{\mathcal{W}_2}(X=1, Y=1) = 0.5 \times 0.10 \times 0.975 + 0.5 \times 0.90 \times 0.225 = 0.04875 + 0.10125 = \mathbf{0.15}$；
    - $P_{\mathcal{W}_2}(X=1, Y=0) = 0.5 \times 0.10 \times 0.025 + 0.5 \times 0.90 \times 0.775 = 0.00125 + 0.34875 = \mathbf{0.35}$；
    - $P_{\mathcal{W}_2}(X=0, Y=1) = 0.5 \times 0.90 \times 0.775 + 0.5 \times 0.10 \times 0.025 = 0.34875 + 0.00125 = \mathbf{0.35}$；
    - $P_{\mathcal{W}_2}(X=0, Y=0) = 0.5 \times 0.90 \times 0.225 + 0.5 \times 0.10 \times 0.975 = 0.10125 + 0.04875 = \mathbf{0.15}$！
  - **再算世界 $\mathcal{W}_2$ 的真实干预效应（按后门公式对 $U$ 加权平均）**：
    $$
    P_{\mathcal{W}_2}\big(Y=1 \mid \mathrm{do}(X=1)\big) = 0.5 \times 0.975 + 0.5 \times 0.225 = \mathbf{0.60},
    $$
    $$
    P_{\mathcal{W}_2}\big(Y=1 \mid \mathrm{do}(X=0)\big) = 0.5 \times 0.775 + 0.5 \times 0.025 = \mathbf{0.40},
    $$
    $$
    \mathrm{ATE}_2 = 0.60 - 0.40 = \mathbf{+0.20}\;\text{（救命神药，应该给药！）}.
    $$

盯紧这组数字，体会它带来的凉意：
- 两个世界的观测联合分布 $P(X, Y)$ **每一位小数都一模一样**；
- 两个世界的最优无损压缩率都是 $H(X, Y) = -2(0.15\log_2 0.15 + 0.35\log_2 0.35) \approx \mathbf{1.88129\text{ bits/样本}}$，**差值为绝对的 $0$ 比特**；
- 任何一个纯被动压缩器（哪怕是完美的无限算力大模型），只看历史观测日志 $(X_i, Y_i)$，**从信息论上就绝对不可能区分自己活在 $\mathcal{W}_1$ 还是 $\mathcal{W}_2$**！想要区分，你必须打破被动观测，走出去做**主动干预（随机对照实验 / 工具执行 / 环境交互）**，这正好衔接到 [概率论与统计 07 · 缺失数据、分布偏移与偏移去混杂](/posts/%E6%95%B0%E5%AD%A6/%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E7%BB%9F%E8%AE%A1/07-%E7%BC%BA%E5%A4%B1%E6%95%B0%E6%8D%AE%E3%80%81%E5%88%86%E5%B8%83%E5%81%8F%E7%A7%BB%E4%B8%8E%E5%81%8F%E7%A7%BB%E5%8E%BB%E6%B7%B7%E6%9D%82/)。

### 边界 ④：被动前向 KL 压缩 ≠ 目标导向的智能体与主动探索

最后一道墙直接落在目标函数本身。大语言模型预训练最小化的交叉熵损失，拆开来就是前向 KL 散度：

$$
\min_\theta \; \mathbb{E}_{x \sim p_{\text{data}}}\big[-\log_2 q_\theta(x)\big]
= H(p_{\text{data}}) + D_{\mathrm{KL}}\big(p_{\text{data}} \,\|\, q_\theta\big).
$$

前向 KL 的全局唯一最优解是什么？是 **$q^*(x) \equiv p_{\text{data}}(x)$**！这句话藏着两条硬限制：

1. **完美压缩器必须忠实复现人类犯错**：如果训练语料里 $70\%$ 的业余棋手在某个残局走昏招、$80\%$ 的论坛帖子算错某个积分，完美压缩器为了不吃前向 KL 的巨额惩罚，**必须老老实实以 $70\%$ 和 $80\%$ 的概率复现这些错误**！把误差压到 $0$ 不是超越人类，而是精准变成「互联网平均水平」的镜子。
2. **被动压缩永远生不出数据支撑（Support）之外的新策略**：如果某种颠覆性的围棋下法（如 AlphaGo 第 37 手）或全新的数学构造在人类历史语料 $p_{\text{data}}$ 里出现概率为 $0$，被动前向 KL 压根没有任何梯度动力去把概率质量推向那里。

对照一下 [优化与强化学习 01 · Bregman 散度、镜像下降与 KL 正则策略优化](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/) 里的 KL 正则强化学习目标：

$$
\max_\pi \; \mathbb{E}_{y \sim \pi(\cdot \mid x)}\big[R(x, y)\big] - \beta\,D_{\mathrm{KL}}\big(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)
\implies
\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x)\,\exp\!\left(\frac{R(x, y)}{\beta}\right).
$$

现在整座现代前沿 AI 的三层大厦一清二楚了：
- **第一层（预训练压缩）**：通过海量无监督压缩学出一个极高密度的世界模型先验 $\pi_{\text{ref}}$，把原本天文数字般的搜索空间压成可探索的流形；
- **第二层（测试时推理与循环深度）**：通过 CoT、潜空间循环（Looped Transformer）与搜索树，用动态计算步数突破时间受限复杂度 $K^t(x)$ 与 $\mathrm{TC}^0$ 天花板；
- **第三层（主动交互、RLVR 与递归自我改进 RSI）**：借助编译器、形式化证明器、物理仿真器与自博弈环境（见 [前沿深度学习 04 · RLVR 与测试时算力扩展](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/04-%E5%89%8D%E6%B2%BF%E6%8E%A8%E7%90%86%E3%80%81RLVR-%E4%B8%8E%E6%B5%8B%E8%AF%95%E6%97%B6%E7%AE%97%E5%8A%9B%E6%89%A9%E5%B1%95/) 与 [前沿深度学习 06 · 递归自我改进（RSI）与自博弈](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/06-%E9%80%92%E5%BD%92%E8%87%AA%E6%88%91%E6%94%B9%E8%BF%9B%EF%BC%88RSI%EF%BC%89%E3%80%81%E8%87%AA%E5%8D%9A%E5%BC%88%E4%B8%8E%E5%8D%8F%E5%90%8C%E8%BF%9B%E5%8C%96%E7%B3%BB%E7%BB%9F/)），用外部可验证奖励倾斜分布 $\exp(R/\beta)$，持续在因果世界里主动采样、创造出原本不在 $p_{\text{data}}$ 里的新信息！

把这张全景边界地图刻在脑子里：

![「压缩即智能」的完整地图：逻辑深度拱形与四道数学硬边界](/notes-assets/952ffcc6554800f149a25c79.svg)

---

## 6．工程与研究避坑清单：关于 MDL 与「压缩即智能」的 3 个高频误区

1. **误区一：拿不算模型权重的纯困惑度（PPL / bpb）直接宣称「某模型已经击败 `zstd`」，或者拿它夸跨词表比较不同模型。**
   - **病灶**：一方面，不计 $|W_{\text{model}}|$ 的两段式总账在小于几十 GB 的文件上是严重「作弊」（1 GB 文本配 3.5 GB 权重实际上是膨胀 3.6 倍）；另一方面，token 级困惑度随分词器词表大小剧烈波动（词表越大、单 token 切得越长，per-token PPL 越高但每字节码长 bpb 反而可能更低）。
   - **正确做法**：跨模型对比无损压缩能力必须统一折算为**字节级码长（bits per byte, bpb）**（即总交叉熵比特数除以原始 UTF-8 字节数），并在声称「端到端压缩率」时显式把模型权重体积 $|W|$ 与数据集规模 $S$ 写在同一行账本里。

2. **误区二：训练验证集损失（Val Loss）继续微降，就以为下游推理与智能体能力一定同步上涨。**
   - **病灶**：验证集交叉熵度量的是**被动观测分布上的前向 KL**。在最后 $0.05\text{ bits/byte}$ 的拉锯里，模型很可能是在死背长尾网页模板、罕见人名拼写或固定格式（压缩表面高熵噪声），而不是提升高逻辑深度的多步推演能力；更糟的是，如果测试任务涉及因果干预、工具反馈或多步规划，前向 KL 甚至会把分布拉向「人类常犯的直觉谬误」。
   - **正确做法**：把**预训练验证集 bpb**、**测试时算力缩放斜率（Pass@k / CoT 扩展曲线）**和**可验证环境任务成功率（RLVR / 因果干预基准）**拆成三块独立仪表盘，绝不拿单一压缩率替代一切评估。

3. **误区三：把「参数量少」等同于「MDL 模型复杂度低」，或者把「高参数过参数化网络」误判成必然过拟合。**
   - **病灶**：两段式 MDL 里，$L(H)$ 不是简单数参数个数 $k$，而是取决于**有效编码长度**（权重范数、低秩结构、平坦度 $\det \hat{I}_N$ 与预编码学习速度）。一个 10 亿参数但权重高度低秩、在在线数据上几步就收敛的网络，其预编码面积远小于一个 10 万参数却满屏高频抖动、死记噪声的网络。
   - **正确做法**：在神经网络泛化诊断里，优先看**预编码在线损失面积**、权重谱范数/有效秩以及强权重衰减下的泛化相变，而不要死搬古典参数计数公式 $k/2\log_2 N$ 去套过参数化深度学习。

---

## 7．概念自测题

**题一（模 113 加法的 Grokking 相变阈值）：** 把开头的实验换成模素数 $p = 113$ 的加法 $(a + b) \bmod 113$（总表共 $113^2 = 12{,}769$ 对）。假设查表记忆的描述长度为 $L_{\text{mem}}(N) = 64 + N \log_2 113$ bits，而紧凑傅里叶电路包含 $1{,}600$ 个有效参数、每个参数量化为 $12$ 比特（总模型长度 $L_{\text{fourier}} = 19{,}200$ bits，且零预测残差）。请计算两段式 MDL 发生相变的临界样本数 $N^*$ 以及它占总表的百分比。

**题二（手算预编码恒等式）：** 对一条仅有 $N = 4$ 步的二进制观测序列 $x_{1:4} = (1, 1, 0, 1)$，采用均匀先验 $\theta \sim \mathrm{Beta}(1, 1)$：
1. 一步步写出拉普拉斯后验预测概率 $p_{\text{Bayes}}(x_t \mid x_{<t})$（$t=1,2,3,4$），计算在线预编码总比特数 $\sum_{t=1}^4 -\log_2 p_{\text{Bayes}}(x_t \mid x_{<t})$；
2. 直接利用边际似然闭式公式 $p_{\text{Bayes}}(x_{1:N}) = \frac{S!(N-S)!}{(N+1)!}$ 计算 $-\log_2 p_{\text{Bayes}}(x_{1:4})$，验证两边精确相等。

**题三（Solomonoff 收敛界的定量换算）：** 假设某个真实可计算环境 $\mu$ 的前缀 Kolmogorov 复杂度为 $K(\mu) = 40\text{ bits}$。使用归一化 Solomonoff 预测器 $\bar{M}$ 在无限序列上预测：
1. 无限期累积期望 KL 散度上界是多少 **bits**？折合多少 **nats**？（取 $\ln 2 \approx 0.69315$）
2. 无限期累积期望 $\ell_1$ 平方误差 $\sum_{t=1}^\infty \mathbb{E}\big[\|\mu(\cdot\mid x_{<t}) - \bar{M}(\cdot\mid x_{<t})\|_1^2\big]$ 的硬上界是多少？
3. 整个无限时间轴上，单步期望误差满足 $\mathbb{E}\big[\|\mu_t - \bar{M}_t\|_1^2\big] \ge 0.2^2 = 0.04$ 的「大错步数」最多可能出现多少次？

**题四（端侧小模型压缩的参数摊销账本）：** 某团队想用一台量化后的 `1B LLM (INT4)`（模型权重占 $0.50\text{ GB}$，英文文本算术编码速率为 $1.10\text{ bits/byte}$）替代 `zstd -19`（程序开销 $0.0005\text{ GB}$，速率 $2.15\text{ bits/byte}$）做离线归档压缩。请问：
1. 原始语料规模至少达到多少 GB（$S^*$），`1B INT4` 的端到端总包体积才开始反超 `zstd -19`？
2. 分别算一算在 $S = 1\text{ GB}$ 和 $S = 10\text{ GB}$ 时，两者的总压缩体积各是多少 GB？

**题五（辛普森混杂与被动压缩的因果盲区）：** 某临床世界存在未观测的病情严重度 $U \in \{0\text{ 轻症}, 1\text{ 重症}\}$，其中 $P(U=0) = 0.6,\; P(U=1) = 0.4$。医生按病情开药 $X \in \{0, 1\}$：$P(X=1 \mid U=0) = 0.2,\; P(X=1 \mid U=1) = 0.8$。真实康复概率为：
- 轻症（$U=0$）：$P(Y=1 \mid U=0, X=0) = 0.8$，$P(Y=1 \mid U=0, X=1) = 0.9$；
- 重症（$U=1$）：$P(Y=1 \mid U=1, X=0) = 0.2$，$P(Y=1 \mid U=1, X=1) = 0.3$。

请分别计算：
1. 一个只看到 $(X, Y)$ 日志的完美被动压缩器学出的观测条件概率 $P(Y=1 \mid X=1)$ 与 $P(Y=1 \mid X=0)$，以及它们的差值；
2. 真正的因果干预概率 $P(Y=1 \mid \mathrm{do}(X=1))$ 与 $P(Y=1 \mid \mathrm{do}(X=0))$，以及真实平均处理效应 $\mathrm{ATE}$。为何二者连正负号都相反？

---

### 参考答案与解题过程

#### 题一解答

先算每个标签的信息量：$\log_2 113 = \frac{\ln 113}{\ln 2} \approx 6.820179\text{ bits}$。

令两段式总描述长度相等 $L_{\text{mem}}(N^*) = L_{\text{fourier}}$：

$$
64 + 6.820179\,N^* = 19{,}200
\implies
N^* = \frac{19{,}136}{6.820179} \approx \mathbf{2{,}805.8\text{ 对}} \quad (\text{即 } N \ge 2{,}806\text{ 对起傅里叶电路胜出}).
$$

占总表 $113^2 = 12{,}769$ 对的比例为：

$$
\frac{2{,}805.8}{12{,}769} \approx \mathbf{21.97\%}.
$$

（有意思的观察：模数从 $97$ 涨到 $113$，总表按 $p^2$ 平方级暴涨，而紧凑傅里叶电路规模只按 $O(p)$ 线性增长，所以模数越大，触发 Grokking 所需的**相对数据比例反而越低**！）

#### 题二解答

1. **逐步在线预编码**：套用 $p_{\text{Bayes}}(x_t = 1 \mid x_{<t}) = \frac{s_{t-1}+1}{t+1}$：
   - $t=1$（已有 $s_0=0$，观测 $x_1 = 1$）：$p_1 = \frac{0+1}{1+1} = \frac{1}{2}$；
   - $t=2$（已有 $s_1=1$，观测 $x_2 = 1$）：$p_2 = \frac{1+1}{2+1} = \frac{2}{3}$；
   - $t=3$（已有 $s_2=2$，观测 $x_3 = 0$）：$p_3 = 1 - \frac{2+1}{3+1} = \frac{1}{4}$；
   - $t=4$（已有 $s_3=2$，观测 $x_4 = 1$）：$p_4 = \frac{2+1}{4+1} = \frac{3}{5}$。
   四步概率连乘：
   $$
   \prod_{t=1}^4 p_t = \frac{1}{2} \times \frac{2}{3} \times \frac{1}{4} \times \frac{3}{5} = \frac{6}{120} = \frac{1}{20}.
   $$
   故在线预编码总比特数为：
   $$
   \sum_{t=1}^4 -\log_2 p_t = -\log_2\left(\frac{1}{20}\right) = \log_2 20 \approx \mathbf{4.321928\text{ bits}}.
   $$
2. **直接算贝叶斯边际似然**：序列中共有 $N = 4$ 步、$S = 3$ 个 $1$ 与 $N-S = 1$ 个 $0$：
   $$
   p_{\text{Bayes}}(x_{1:4}) = \frac{3!\,1!}{5!} = \frac{6}{120} = \frac{1}{20}
   \implies
   -\log_2 p_{\text{Bayes}}(x_{1:4}) = \log_2 20 \approx \mathbf{4.321928\text{ bits}}.
   $$
   两边逐比特精确相等。

#### 题三解答

1. **累积期望 KL 散度上界**：
   - 以比特计：直接等于 $K(\mu) = \mathbf{40\text{ bits}}$；
   - 以自然对数（nats）计：$K(\mu)\ln 2 = 40 \times 0.693147 \approx \mathbf{27.7259\text{ nats}}$。
2. **累积期望 $\ell_1$ 平方误差硬上界**（必须用 nats 版的 Pinsker 不等式）：
   $$
   \sum_{t=1}^\infty \mathbb{E}\Big[\big\|\mu(\cdot\mid x_{<t}) - \bar{M}(\cdot\mid x_{<t})\big\|_1^2\Big]
   \le 2\,K(\mu)\,\ln 2
   = 80 \ln 2 \approx \mathbf{55.4518}.
   $$
3. **「大错步数」上限**：设满足 $\mathbb{E}[\|\mu_t - \bar{M}_t\|_1^2] \ge 0.04$ 的时间步共有 $M_{\text{bad}}$ 个，则非负级数总和至少为 $0.04\,M_{\text{bad}}$：
   $$
   0.04\,M_{\text{bad}} \le 55.4518
   \implies
   M_{\text{bad}} \le \left\lfloor \frac{55.4518}{0.04} \right\rfloor = \mathbf{1{,}386\text{ 步}}.
   $$
   即便世界运行到宇宙热寂，犯这种级别误差的次数也绝不会超过 $1{,}386$ 步。

#### 题四解答

先换算每字节压缩比例（比特率除以 $8$）：
- `1B INT4`：$r_{\text{llm}} = \frac{1.10}{8} = 0.13750$（$13.75\%$），固定权重 $W_{\text{llm}} = 0.50\text{ GB}$；
- `zstd -19`：$r_{\text{zstd}} = \frac{2.15}{8} = 0.26875$（$26.875\%$），固定开销 $W_{\text{zstd}} = 0.0005\text{ GB}$。

1. **求反超临界规模 $S^*$**：
   $$
   0.50 + 0.13750\,S^* = 0.0005 + 0.26875\,S^*
   \implies
   0.13125\,S^* = 0.4995
   \implies
   S^* = \frac{0.4995}{0.13125} \approx \mathbf{3.806\text{ GB}}.
   $$
2. **分别代入 $S = 1\text{ GB}$ 与 $S = 10\text{ GB}$**：
   - 当 $S = 1\text{ GB}$ 时：
     - `zstd -19`：$0.0005 + 0.26875 \times 1 = \mathbf{0.26925\text{ GB}}$；
     - `1B INT4`：$0.50 + 0.13750 \times 1 = \mathbf{0.6375\text{ GB}}$（仍比 `zstd` 大两倍多，输！）。
   - 当 $S = 10\text{ GB}$ 时：
     - `zstd -19`：$0.0005 + 0.26875 \times 10 = \mathbf{2.6880\text{ GB}}$；
     - `1B INT4`：$0.50 + 0.13750 \times 10 = \mathbf{1.8750\text{ GB}}$（已经把权重摊平并净省 $0.813\text{ GB}$，胜！）。

#### 题五解答

1. **算观测联合分布与条件概率**：
   - 服药总概率：$P(X=1) = 0.6 \times 0.2 + 0.4 \times 0.8 = 0.12 + 0.32 = 0.44$；不服药总概率 $P(X=0) = 1 - 0.44 = 0.56$。
   - 联合概率 $P(X=1, Y=1) = 0.6 \times 0.2 \times 0.9 + 0.4 \times 0.8 \times 0.3 = 0.108 + 0.096 = 0.204$。
   - 联合概率 $P(X=0, Y=1) = 0.6 \times 0.8 \times 0.8 + 0.4 \times 0.2 \times 0.2 = 0.384 + 0.016 = 0.400$。
   - 因此，完美被动压缩器学出的观测条件概率为：
     $$
     P(Y=1 \mid X=1) = \frac{0.204}{0.44} = \frac{51}{110} \approx \mathbf{0.4636}, \qquad
     P(Y=1 \mid X=0) = \frac{0.400}{0.56} = \frac{5}{7} \approx \mathbf{0.7143}.
     $$
     朴素观测差值为 $0.4636 - 0.7143 \approx \mathbf{-0.2506}$（看起来吃药让康复率暴跌 $25\%$！）。
2. **算真实因果干预效应（对混杂因子 $U$ 按总体分布加权）**：
   $$
   P\big(Y=1 \mid \mathrm{do}(X=1)\big) = 0.6 \times 0.9 + 0.4 \times 0.3 = 0.54 + 0.12 = \mathbf{0.66},
   $$
   $$
   P\big(Y=1 \mid \mathrm{do}(X=0)\big) = 0.6 \times 0.8 + 0.4 \times 0.2 = 0.48 + 0.08 = \mathbf{0.56},
   $$
   $$
   \mathrm{ATE} = 0.66 - 0.56 = \mathbf{+0.10}.
   $$
   **原因**：在观测数据里，「吃药组」里 $0.32/0.44 \approx 72.7\%$ 都是重症病人，而「不吃药组」里 $0.48/0.56 \approx 85.7\%$ 都是轻症病人。被动压缩器为了最小化历史数据的观测交叉熵，忠实记住了「吃药与低康复率高度相关」，却完全没有信息去拆解混杂路径 $X \leftarrow U \rightarrow Y$，于是得出与真实因果效应（$+0.10$）正好相反的致命结论。

---

[数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [本课程目录](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [← 上一章](/posts/%E6%95%B0%E5%AD%A6/%E4%BF%A1%E6%81%AF%E8%AE%BA%E4%B8%8E%E5%8E%8B%E7%BC%A9/02-%E4%BA%92%E4%BF%A1%E6%81%AF%E3%80%81%E6%95%B0%E6%8D%AE%E5%A4%84%E7%90%86%E4%B8%8D%E7%AD%89%E5%BC%8F%E3%80%81Fano-%E7%95%8C%E4%B8%8E%E4%BF%A1%E6%81%AF%E7%93%B6%E9%A2%88/)
