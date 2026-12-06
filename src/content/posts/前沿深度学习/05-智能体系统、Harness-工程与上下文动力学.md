---
title: 前沿深度学习 05｜智能体系统、Harness 工程与上下文动力学
published: 2026-12-05
description: 用数学与系统视角剖析现代智能体：Token 级 POMDP 与长程指数衰减（解释 METR 时域翻倍）、注意力信噪比稀释与 Context Rot、分层记忆与离线 Dreaming 的信息价值/上下文蒸馏建模，以及 Harness 工程与多轮智能体信用分配。
image: ""
tags:
  - 深度学习
  - 前沿AI
  - Agents
  - Harness
category: 深度学习
draft: false
slug: 前沿深度学习/05-智能体系统、Harness-工程与上下文动力学
lang: zh_CN
---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [← 上一章](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/04-%E5%89%8D%E6%B2%BF%E6%8E%A8%E7%90%86%E3%80%81RLVR-%E4%B8%8E%E6%B5%8B%E8%AF%95%E6%97%B6%E7%AE%97%E5%8A%9B%E6%89%A9%E5%B1%95/) · [下一章 →](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/06-%E9%80%92%E5%BD%92%E8%87%AA%E6%88%91%E6%94%B9%E8%BF%9B%EF%BC%88RSI%EF%BC%89%E3%80%81%E8%87%AA%E5%8D%9A%E5%BC%88%E4%B8%8E%E5%8D%8F%E5%90%8C%E8%BF%9B%E5%8C%96%E7%B3%BB%E7%BB%9F/)

## 单步准确率 95% 的模型，为什么连跑 20 步就几乎必崩？

你手头有一个很强的代码模型，单步调工具、改代码、写命令的准确率高达 $95\%$（每一步只犯 $5\%$ 的错）。听起来相当能打对吧？现在你让它自主干一票 20 步的跨模块重构：定位调用链、改 6 个文件、迁数据库 schema、修边界测试。

如果不加局部验证，它一口气连对 20 步的概率只剩：

$$
0.95^{20} \approx 35.8\%.
$$

把任务拉长到 50 步（相当于人类工程师半小时到一个小时的工作量），成功率直接腰斩再腰斩，跌到 $0.95^{50} \approx 7.7\%$——十次里有九次半在半路跑偏。更要命的是，在跑这 20 步的过程中，每一次 `grep`、测试报错、堆栈回溯都会往上下文窗口里倒进几千 token 的杂音；很快，顶部那几十个 token 的核心约束就被几万 token 的工具日志淹没，单步出错率 $p$ 根本稳不住在 $5\%$，而是随着上下文拉长节节攀升。

这就是 2026 年做 Coding Agent 和 Research Agent 的真正主战场：**单回合问答早就不是瓶颈了，瓶颈在“长程复利崩溃”和“上下文动力学”。** 这一章不讲泛泛的提示词技巧，直接拿数学把现代智能体拆成四根承重柱：

1. **Token 级 POMDP 与长程指数衰减**：把每步出错率、局部验证器和 METR 任务时域翻倍曲线用一条闭式公式打通；
2. **上下文动力学与 Context Rot**：用 Softmax 注意力信噪比稀释模型推导出临界上下文长度，再对比压缩、按需加载和子智能体隔离的数学收益；
3. **分层记忆与离线 Dreaming**：用信息价值（VoI）管住常驻索引准入，用上下文蒸馏的 KL 投影解释“睡觉整理记忆”；
4. **Harness 工程与多轮智能体 RL**：拆解为什么死板工作流会锁死强模型，并从轨迹似然出发推完 observation loss mask、$O(H^2)$ 方差爆炸和防作弊（Goodhart）上界。

拿出纸笔，从头推到尾。

---

## 1．Token 级 POMDP 与长程指数衰减：METR 时域翻倍的数学机制

### 1.1 把工具调用智能体写成 Token 级 POMDP

单轮问答的数学模型是 Contextual Bandit（看一次输入 $x$，吐一条回复 $y$，拿一次分）。一旦模型开始调 bash、读文件、跑测试、查网页，它就进入了**部分可观测马尔可夫决策过程（POMDP）** $(\mathcal{S}, \mathcal{A}, \mathcal{O}, T, O, R, H)$：

- **隐环境状态 $s_t \in \mathcal{S}$**：整个代码仓文件系统、后台进程、远端数据库和隐藏测试集。模型**永远看不到完整的 $s_t$**，只能通过工具管中窥豹；
- **Token 序列动作 $a_t \in \mathcal{V}^*$**：第 $t$ 轮动作本身是一串自回归生成的 token $a_t = (y_{t,1}, \dots, y_{t,L_t})$（包含思考过程与结构化工具调用参数），策略概率写成链式乘积：
  $$
  \pi_\theta(a_t \mid h_t) = \prod_{k=1}^{L_t} \pi_\theta(y_{t,k} \mid h_t, y_{t,<k});
  $$
- **状态转移与带噪局部观测**：工具在真实环境里执行 $a_t$，推动隐状态转移 $s_{t+1} \sim T(\cdot \mid s_t, a_t)$，再吐回截断过的标准输出、报错栈或搜索摘要 $o_t \sim O(\cdot \mid s_{t+1})$；
- **上下文即隐式信念状态**：把截至第 $t$ 轮的交互历史拼起来 $h_t = (x, a_1, o_1, \dots, a_{t-1}, o_{t-1})$。在理想贝叶斯决策里，历史 $h_t$ 足以算出对真实状态的后验信念 $b_t(s) = P(s_t = s \mid h_t)$——但 Transformer 只有有限的注意力信噪比，随着 $h_t$ 膨胀，它从历史里还原真实状态的能力会逐步退化（第 2 节详推）。

### 1.2 复利可靠性定律与 $50\%$ 成功时域 $H_{50}$

先把环境干扰固定住，算一笔最硬的账。假设智能体在没有局部核查时，每一步犯下不可挽回（或未察觉）错误的概率是 $p \in (0, 1)$，各步独立。跑完一条 $H$ 步长链且全程无致命失误的概率是：

$$
P_{\text{succ}}(H) = (1 - p)^H.
$$

定义 **$50\%$ 成功率任务时域 $H_{50}$**：任务步数拉长到 $H_{50}$ 时，智能体的端到端成功率恰好跌到 $50\%$（这正是 [当 AI 构建自身](/posts/ai/rsi/01-当ai构建自身/) 中讨论的 METR $50\%$ 任务完成时域的离散步版本：若平均每步对应固定的人类等效耗时 $\Delta t$，则人类等效时域 $T_{50} = H_{50}\Delta t$）。解方程 $(1 - p)^{H_{50}} = \frac{1}{2}$：

$$
H_{50} \ln(1 - p) = -\ln 2
\implies
\boxed{
H_{50} = \frac{\ln 2}{-\ln(1 - p)} \approx \frac{\ln 2}{p} \qquad (p \ll 1).
}
$$

用泰勒级数 $-\ln(1 - p) = p + \frac{p^2}{2} + \frac{p^3}{3} + \cdots$ 顺手核对精度：因为 $-\ln(1 - p) > p$，精确值永远略小于 $\frac{\ln 2}{p}$，且满足 $H_{50} = \frac{\ln 2}{p}\!\left(1 - \frac{p}{2} + O(p^2)\right)$。

这条极其简短的公式直接给出了 **METR 时域指数翻倍的底层数学机制**：

1. **单步错误率砍半 $\implies$ 任务时域直接翻倍**：如果模型迭代把单步出错率从 $p$ 压到 $p/2$，那么
   $$
   H_{50}(p/2) \approx \frac{\ln 2}{p/2} = 2\,H_{50}(p).
   $$
   也就是说，只要底座模型的单步错误率随时间呈指数下降（每隔几个月把残差错误率压低一半，这在预训练 + RLVR 扩展下非常自然），表现在外部基准上就是**可独立完成的人类等效任务时长每几个月翻一番**！
2. **固定长任务上的“相变式”跃升**：看一个固定 $50$ 步的任务，当准确率从 $95\%$（$p=0.05$）爬升到 $99\%$（$p=0.01$）——单步指标只涨了区区 $4$ 个百分点，但 $H_{50}$ 从 $13.5$ 步飙升到 $69.0$ 步（超 $5$ 倍），而 $50$ 步整链成功率直接从 $7.7\%$ 暴涨到 **$60.5\%$**（接近 $8$ 倍）！

### 1.3 局部验证器 + 有限次重试：不改权重也能把时域乘大十倍

模型权重一时半会儿降不下 $p$ 怎么办？在每一步后面挂一个**廉价、确定性的局部验证器**（编译器、类型检查、单元测试、SQL 语法检查）。设它的**错误检出率（召回率）为 $\beta \in [0, 1]$**，也就是说：一旦模型这一步写错了，验证器有 $\beta$ 的概率当场亮红灯拦下并要求重试，有 $1 - \beta$ 的概率漏检（静默错误溜过关）。每步最多允许尝试 $K$ 次（首次 + 最多 $K - 1$ 次重试），先在重试条件独立基准下把**有效单步失败率 $p_{\text{eff}}(K)$** 零跳步算出来。

单次尝试有且仅有三种互斥结局：
- 一次做对，直接进入下一步：概率 $1 - p$；
- 做错且验证器漏检（静默错误，本步直接宣告失败）：概率 $p(1 - \beta)$；
- 做错且被验证器抓包（触发下一次重试）：概率 $p\beta$。

那么在最多 $K$ 次尝试之后，本步仍然失败只有两条路：
1. 在第 $k \in \{1, \dots, K\}$ 次尝试时，前 $k - 1$ 次全被抓包（概率 $(p\beta)^{k-1}$），第 $k$ 次偏偏撞上静默错误（概率 $p(1 - \beta)$）；
2. 连续 $K$ 次全错且全被抓包，重试额度耗尽（概率 $(p\beta)^K$）。

把这两部分加起来，套有限等比数列求和 $\sum_{k=1}^{K} r^{k-1} = \frac{1 - r^K}{1 - r}$（令 $r = p\beta < 1$）：

$$
\begin{aligned}
p_{\text{eff}}(K)
&= \sum_{k=1}^{K} (p\beta)^{k-1}\, p(1 - \beta) + (p\beta)^K \\
&= p(1 - \beta)\,\frac{1 - (p\beta)^K}{1 - p\beta} + (p\beta)^K \\
&= \frac{p(1 - \beta) - p(1 - \beta)(p\beta)^K + (1 - p\beta)(p\beta)^K}{1 - p\beta}.
\end{aligned}
$$

合并分子里 $(p\beta)^K$ 的系数：$(1 - p\beta) - p(1 - \beta) = 1 - p\beta - p + p\beta = 1 - p$！立刻化简成极其清爽的精确闭式解：

$$
\boxed{
p_{\text{eff}}(K) = \frac{p(1 - \beta) + (1 - p)(p\beta)^K}{1 - p\beta}.
}
$$

顺手算一下单步期望尝试次数（重试开销）：第 $k$ 次尝试发生当且仅当前 $k-1$ 次全被抓包（概率 $(p\beta)^{k-1}$），所以

$$
\mathbb{E}[\text{attempts}] = \sum_{k=1}^{K} (p\beta)^{k-1} = \frac{1 - (p\beta)^K}{1 - p\beta}.
$$

再令 $K \to \infty$ 看无限次重试的极限——$(p\beta)^K \to 0$，剩下一道**不可逾越的静默错误地板**：

$$
p_{\text{eff}}(\infty) = \frac{p(1 - \beta)}{1 - p\beta}.
$$

**手算一组硬核数字（对比 $p = 0.05$ 与 $p = 0.01$，挂与不挂局部验证器）：**

| 场景配置 | 有效步错率 $p_{\text{eff}}$ | $50\%$ 时域 $H_{50}$ | $50$ 步整链成功率 | 单步期望尝试次数 |
| :--- | :---: | :---: | :---: | :---: |
| 裸跑 $p=0.05$ | $0.05000$ | $13.5$ 步 | $7.7\%$ | $1.000$ |
| 裸跑 $p=0.025$（错率减半） | $0.02500$ | $27.4$ 步 | $28.2\%$ | $1.000$ |
| 裸跑 $p=0.01$ | $0.01000$ | $69.0$ 步 | $60.5\%$ | $1.000$ |
| $p=0.05$ + 强验证器（$\beta=0.90, K=3$） | $0.00533$ | **$129.8$ 步** | **$76.6\%$** | **$1.047$** |
| $p=0.01$ + 强验证器（$\beta=0.90, K=3$） | $0.00101$ | **$686.1$ 步** | **$95.1\%$** | **$1.009$** |
| $p=0.05$ + 弱验证器（$\beta=0.20, K=3$） | $0.04041$ | $16.8$ 步 | $12.7\%$ | $1.010$ |

盯紧第四行：$p = 0.05$ 的模型只要配上检出率 $90\%$ 的单元测试/类型检查和区区 $K = 3$ 次重试，**额外算力开销不到 $5\%$（平均每步只跑 $1.047$ 次），却把 $H_{50}$ 从 $13.5$ 步拉爆到 $129.8$ 步（近 $10$ 倍）**，比把底层模型错率硬生生压到 $1\%$ 的裸跑还要稳！

![单步错误率、局部验证器与长程成功率衰减曲线：展示裸跑与挂强验证器（β=0.90, K=3）下 H_50 从 13.5 步跃迁至 129.8 步及 H=50 步成功率从 7.7% 升至 76.6%](/notes-assets/cc34460e5cb1704cb30f9284.svg)

**两个必须警惕的反例（失效边界）：**
1. **验证器太水（$\beta$ 低）**：看最后一行，$\beta = 0.20$ 时 $H_{50}$ 只从 $13.5$ 挪到 $16.8$ 步。即使给无限次重试，$p_{\text{eff}}(\infty) = \frac{0.05\times 0.8}{1 - 0.01} \approx 0.0404$，因为 $80\%$ 的错根本抓不到，全变成静默雷埋在后面爆掉；
2. **重试错误强相关**：如果验证器只回一句冷冰冰的 `FAIL` 而不吐出具体报错行号和反例，模型第二次犯同样错的条件概率 $q_{\text{corr}}$ 可能高达 $0.8$ 而不是 $p = 0.05$，此时额度耗尽项从 $(p\beta)^K$ 恶化为 $p\beta(q_{\text{corr}}\beta)^{K-1}$，盲目加 $K$ 只会原地死循环。

---

## 2．上下文动力学：注意力信噪比稀释、Context Rot 与隔离数学

第 1 节做了一个乐观假设：单步出错率 $p$ 是常数。现实里的 Agent 根本不是这样——哪怕标称支持 $200\text{k}$ 甚至 $1\text{M}$ 上下文，只要你在上下文里塞进三五万 token 的 `grep` 残渣、旧文件片段和冗长日志，模型就会明显变蠢：忘记最初的系统指令、搞混变量名、把十轮前修掉的旧报错当成当前报错。工程圈管这叫 **Context Rot（上下文腐烂）**。

为什么窗口明明还空着 $80\%$，注意力就已经烂了？直接从 Softmax 注意力的数学结构推一遍就全明白了。

### 2.1 Softmax 注意力信噪比稀释模型

考察某一个负责“回溯核心约束或关键代码定义”的注意力头。当前上下文里一共有两种 token：
- **$m$ 个真正相关的信号 token**：查询向量与它们的键向量高度对齐，注意力 logit 为 $z_i^+ = \Delta > 0$（$i = 1, \dots, m$）；
- **$N$ 个无关的干扰 / 工具日志 token**（$N \gg m$）：它们和当前查询没有真关系，但由于高维语义偶然碰撞、重复变量名或相似日志模板，它们的 logit 是零均值带方差的随机噪声 $z_j^- \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2)$（$j = 1, \dots, N$）。

经过 Softmax 归一化后，真正落在 $m$ 个信号 token 上的**总注意力权重 $W_{\text{sig}}$** 是：

$$
W_{\text{sig}} = \frac{m\, e^{\Delta}}{m\, e^{\Delta} + S_N},
\qquad
S_N = \sum_{j=1}^{N} e^{z_j^-}.
$$

干扰分母 $S_N$ 会通过**两把刀**同时砍向信号注意力：

#### 第一把刀：体量稀释（高斯矩母函数带来的线性分母膨胀）

先零跳步算单个干扰项的期望 $\mathbb{E}[e^{z_j^-}]$（配方积分）：

$$
\begin{aligned}
\mathbb{E}[e^{z_j^-}]
&= \int_{-\infty}^{\infty} \frac{1}{\sqrt{2\pi}\sigma} \exp\!\left(z - \frac{z^2}{2\sigma^2}\right) dz \\
&= \exp\!\left(\frac{\sigma^2}{2}\right) \int_{-\infty}^{\infty} \frac{1}{\sqrt{2\pi}\sigma} \exp\!\left(-\frac{(z - \sigma^2)^2}{2\sigma^2}\right) dz
= e^{\sigma^2 / 2}.
\end{aligned}
$$

于是 $N$ 个干扰 token 的期望总分母权重就是 $\mathbb{E}[S_N] = N e^{\sigma^2 / 2}$。当 $N$ 较大、$S_N$ 在均值附近集中时，把 $S_N$ 换成 $\mathbb{E}[S_N]$ 得到平均场信号权重（由凸函数 $x \mapsto \frac{a}{a+x}$ 的 Jensen 不等式，严格来说 $\mathbb{E}[W_{\text{sig}}] \ge \widehat{W}_{\text{sig}}$，但大 $N$ 下两者几乎重合）：

$$
\boxed{
\widehat{W}_{\text{sig}}(N)
= \frac{m\, e^{\Delta}}{m\, e^{\Delta} + N\, e^{\sigma^2 / 2}}
= \frac{1}{1 + \dfrac{N}{m}\exp\!\left(\dfrac{\sigma^2}{2} - \Delta\right)}.
}
$$

立刻解出**临界上下文长度 $N_{50}$**——当干扰 token 数量达到 $N_{50}$ 时，信号注意力权重刚好跌破 $50\%$（注意力输出里已经有一半是纯垃圾加权）：

$$
\frac{N_{50}}{m}\exp\!\left(\frac{\sigma^2}{2} - \Delta\right) = 1
\implies
\boxed{
N_{50} = m \exp\!\left(\Delta - \frac{\sigma^2}{2}\right).
}
$$

注意指数里那个刺眼的 $-\frac{\sigma^2}{2}$！干扰噪声的标准差 $\sigma$ 哪怕只涨一点点（比如上下文里堆满了跟当前任务长得很像的旧版代码或相似报错），$\sigma^2/2$ 就会以**指数级**砍掉有效上下文容量 $N_{50}$。

#### 第二把刀：极值劫持（最大干扰 logit 的 $\sigma\sqrt{2\ln N}$ 增长）

除了几万个小噪声聚沙成塔，更致命的是**单个运气最差的假阳性 token**（比如旧日志里恰好出现了一模一样的报错函数名）。记最大干扰 logit 为 $M_N = \max_{1 \le j \le N} z_j^-$。

用 3 行 Jensen 不等式严格推出它的上界：对任意参数 $\lambda > 0$，

$$
\exp\!\big(\lambda\,\mathbb{E}[M_N]\big)
\le \mathbb{E}\!\big[e^{\lambda M_N}\big]
= \mathbb{E}\!\left[\max_{1 \le j \le N} e^{\lambda z_j^-}\right]
\le \sum_{j=1}^{N} \mathbb{E}\!\big[e^{\lambda z_j^-}\big]
= N \exp\!\left(\frac{\lambda^2 \sigma^2}{2}\right).
$$

两边取对数再除以 $\lambda$：

$$
\mathbb{E}[M_N] \le \frac{\ln N}{\lambda} + \frac{\lambda \sigma^2}{2}.
$$

对 $\lambda$ 求导令其为 $0$（取最优 $\lambda^* = \frac{\sqrt{2\ln N}}{\sigma}$），直接给出经典的极值增长标度（大 $N$ 下也是精确渐近主项）：

$$
\boxed{
\mathbb{E}\!\left[\max_{1 \le j \le N} z_j^-\right] \le \sigma \sqrt{2\ln N},
\qquad
\mathbb{E}[M_N] \sim \sigma \sqrt{2\ln N}.
}
$$

只要 $\sigma\sqrt{2\ln N}$ 追上甚至反超 $\Delta$，上下文里就必然冒出一个“嗓门比真信号还大”的伪匹配 token，一把把注意力头劫走！

**手算一组数字（并对照蒙特卡洛核验）：** 设 $m = 10$ 个核心指令 token，对齐优势 $\Delta = 8$，干扰噪声 $\sigma = 2$。
先算临界长度：$N_{50} = 10 \times e^{8 - 2^2/2} = 10 e^6 \approx \mathbf{4{,}034}$ token——离 $200\text{k}$ 窗口还差得远呢，刚过 $4\text{k}$ token 注意力就已经被稀释掉一半！

| 干扰长度 $N$ | 解析权重 $\widehat{W}_{\text{sig}}$ | 蒙特卡洛均值 $W_{\text{sig}}$ | 最大噪声上界 $\sigma\sqrt{2\ln N}$ | 蒙特卡洛均值 $\mathbb{E}[M_N]$ |
| ---: | :---: | :---: | :---: | :---: |
| $500$ | $89.0\%$ | $89.0\%$ | $7.05$ | $6.15$ |
| $4{,}000$ | $50.2\%$ | $49.8\%$ | $8.15$ | $7.38$ |
| $20{,}000$ | $16.8\%$ | $16.8\%$ | $8.90$ | $8.09$ |
| $100{,}000$ | **$3.9\%$** | **$3.9\%$** | **$9.60$** | **$8.98$** |

看最后两行：到 $N = 20{,}000$ 时，信号权重跌到 $16.8\%$，最大噪声均值 $8.09$ 已经超过真信号 $\Delta = 8$；到 $100{,}000$ token 时，真信号只抢到 $3.9\%$ 的注意力！再回头连上第 1 节：上下文越滚越长 $\implies$ $W_{\text{sig}}(N)$ 暴跌 $\implies$ 单步出错率 $p(N)$ 飙升 $\implies$ 整链成功率 $\prod_{t=1}^H (1 - p(N_t))$ 呈超指数崩塌。这就是为什么长程 Agent 必须把**上下文卫生**当成头等工程问题。

#### 从玩具高斯模型到真实长上下文实证基准

上面这套两参数模型并不是纸面游戏——2024–2025 年多组系统性长上下文基准测出的退化曲线，恰好一一对应公式 $N_{50} = m\exp(\Delta - \sigma^2/2)$ 中的三个失稳通道：

| 实证基准 | 评测任务与干扰构造 | 标称窗口 vs 实测退化表现 | 对应的模型失稳机制 |
| :--- | :--- | :--- | :--- |
| **Lost-in-the-Middle** (Liu et al.) | 多文档 QA 中把关键证据置于开头 / 中段 / 末尾 | $4\text{k}\text{–}16\text{k}$ 长度下中段召回率呈显著 **U 型塌陷**，较首尾骤降 **$15\text{–}30$ 个百分点** | RoPE 相对距离衰减 + 注意力汇聚（Attention Sink）压低中段有效 $\Delta$ |
| **RULER** (Hsieh et al.) | 在经典单针匹配之外加入多键检索、多跳变量追踪与频次聚合 | 标称 $128\text{k}$ 的主流模型在简单 NIAH 接近满分，但在变量追踪与聚合任务上多数于 **$32\text{k}\text{–}64\text{k}$ 跌破有效门槛**（不足标称窗口 $50\%$） | 多跳追踪要求同时维持多个信号集合 $m$，分母 $N e^{\sigma^2/2}$ 在多步链式检索中逐跳放大 |
| **NoLiMa** (Modarressi et al.) | 剔除问题与答案间的字面重叠，要求 1 跳隐式语义关联检索 | 几乎所有标称 $128\text{k}\text{–}200\text{k}$ 的前沿模型在 **$32\text{k}$ token 内即丢失 $\ge 50\%$ 基线准确率** | 去掉字面精确匹配锚点后，信号对齐优势 $\Delta$ 大幅缩水，$N_{50}$ 随 $e^{\Delta}$ 指数级腰斩 |
| **Chroma Context Rot** (2025) | 横跨 $18$ 个前沿模型对比语义近似干扰项（低字面重叠、高语义相似）及乱序 vs 连贯干草堆 | 远未触及 $128\text{k}\text{–}200\text{k}$ 物理上限，在 **$10\text{k}\text{–}50\text{k}$ 区间即出现显著且非单调的性能滑坡**；语义相似干扰项破坏力远大于随机填充词 | 相似旧日志/近似代码片段剧烈抬高干扰 logit 方差 $\sigma^2$，使 $-\sigma^2/2$ 项指数级吞噬 $N_{50}$ 并触发 $\sigma\sqrt{2\ln N}$ 极值劫持 |

这组实证直接戳破了一个昂贵的工程幻觉：**“标称 $200\text{k}$ 窗口 $\neq$ 能稳定推理 $200\text{k}$ token”。** 对需要多跳追踪与语义消歧的 Coding / Research Agent 而言，真正的**高信噪比有效工作区**通常只有标称窗口的 $25\%\text{–}40\%$。

### 2.2 治理 Context Rot 的三种数学处方

盯着分母里的 $N e^{\sigma^2/2}$，想要保住信噪比，只有三条数学出路：

#### 处方 A：有损压缩（Compaction）与工具输出卸载——信息瓶颈的工程落地

把冗长历史 $H_t$ 压成短摘要 $C_t$，本质上是在解一条带长度惩罚的**信息瓶颈（Information Bottleneck）**目标：

$$
\boxed{
\max_{p(C_t \mid H_t)} \; I(C_t;\, Y_{\text{future}}) - \lambda\, |C_t|,
}
$$

其中 $Y_{\text{future}}$ 是后续决策真正需要预测的动作与状态，$|C_t|$ 是压缩后的 token 长度（它是互信息率 $I(H_t; C_t) \le |C_t|\log|\mathcal{V}|$ 的直接工程上界）。
- **收益**：把 $N$ 从 $50{,}000$ 压回 $2{,}000$，噪声分母立刻缩水 $25$ 倍，注意力信噪比瞬间复活；
- **代价**：由**数据处理不等式（Data Processing Inequality）**，马尔可夫链 $Y_{\text{future}} \to H_t \to C_t$ 必满足 $I(C_t; Y_{\text{future}}) \le I(H_t; Y_{\text{future}})$。一旦压缩时把某个看似不起眼的约束（比如某条失败的断言或用户红线）给概括丢了，信息就永久不可逆地蒸发了。

为了把信息瓶颈落地成可复现的生产机制，前沿 Coding Agent 普遍遵循三条硬规格：

1. **精确触发阈值（$70\%\text{–}80\%$ 有效水位线）**：不要等撞上 $100\%$ 硬上下文溢出才被迫截断，也不要每两轮就压缩（频繁压缩会反复击穿 2.3 节的 KV-Cache 前缀缓存）。工程上在占用达到**有效预算窗口的 $70\%\text{–}80\%$**（例如 $200\text{k}$ 窗口的 $140\text{k}\text{–}160\text{k}$ token，或重排障任务设定的 $80\text{k}$ 软上限的 $60\text{k}$ token）时触发一次计划内 Compaction，且**只压缩动态交互段，保持静态系统提示词与工具表前缀 $L_0$ 原封不动**，从而在压缩后首轮依然命中 $L_0$ 缓存。
2. **工具输出截断与文件卸载模式（Tool-Output Truncation & File-Offloading）**：在 Compaction 触发之前就先截住最大的噪声源——单次工具返回（`pytest`、`grep`、构建日志）超过硬上限（例如 $2{,}000$ token 或 $80$ 行）时，Harness 严禁把全文灌进消息列表，而是将原始输出无损落盘至 `.agent_scratch/tool_<call_id>.log`，仅向模型上下文回传紧凑句柄：
   ```text
   [tool_output_offloaded]
   exit_code: 1
   summary: "3 failed, 39 passed in tests/test_auth.py (total 1,842 lines)"
   preview_head_tail: "... FAILED tests/test_auth.py::test_refresh_token - TypeError: 'NoneType' ..."
   full_log_path: ".agent_scratch/tool_019_pytest.log"
   hint: "Use grep_file or read_file(path, start_line, end_line) to inspect specific stack frames."
   ```
   这一步把数据处理不等式造成的**不可逆丢失**转化成了**可按需重读的无损外部指针**。
3. **结构化 Compaction Schema（禁止散文式总结）**：触发压缩时强制输出固定字段的状态快照，把“精确不变量、已证伪假说和硬约束”与“待办计划”分离：
   ```yaml
   compaction_snapshot:
     version: "v2"
     triggered_at_tokens: 144200   # 72.1% of 200k window
     goal: "修复 OAuth refresh token 并发竞态导致的 401 误踢出，并保证单测全绿"
     verified_invariants_file_lines:
       - "src/auth/session.py:118-142 — refresh_lock 仅覆盖 DB 写入，未覆盖 Redis 读取"
       - "tests/test_auth.py:42 — 复现并发双刷新必现 TypeError: NoneType"
       - "git status 干净，当前分支 fix/oauth-race 基于 main@9f3a1c"
     failed_hypotheses:
       - "曾怀疑 JWT 过期时钟偏移（已用 freezegun 验证非根因，勿重复排查）"
       - "曾尝试乐观锁 version 列（高并发重试风暴导致 p99 超 400ms，已回滚）"
     open_plan:
       - "1. 在 src/auth/session.py:109 将分布式锁作用域前移至 Redis 读之前"
       - "2. 重跑 pytest tests/test_auth.py -k concurrency 验证"
       - "3. 补充超时降级单测并执行 ruff + mypy"
     hard_constraints:
       - "禁止修改 migrations/ 目录下任何已有迁移脚本"
       - "单次刷新 p99 延迟必须 < 80ms，不得引入阻塞全局锁"
   ```
   其中 `failed_hypotheses` 字段在长程排障中尤为致命——丢掉它，智能体在压缩后往往会原地重演一遍半小时前已经证伪的死路。

#### 处方 B：渐进式披露（Progressive Disclosure / Lazy Loading）

很多新手做 Agent，恨不得把 $50$ 个工具的完整文档、仓库目录树和全部规则全塞进初始 system prompt，导致第 1 轮还没干活，$N_0 = \sum_{k=1}^K L_k$ 就先吃掉 $30{,}000$ token。

渐进式披露的做法恰好相反：初始上下文只放极短的索引存根（总长 $\sum_{k=1}^K \ell_k \ll \sum_{k=1}^K L_k$），只在真正触发某个工具或模块集合 $S_{\text{act}}$（$|S_{\text{act}}| \ll K$）时按需拉取全文。它同时做对了两件事：一是把每轮的基线干扰 $N_0$ 砍掉一个数量级，二是把初始策略分布的熵压低（避免模型在几十个用不上的工具之间分散注意力）。

#### 处方 C：子智能体上下文隔离（Subagent Isolation）——分母因式分解

假设一次排查需要并行审计 $B = 5$ 个独立模块，每个模块都要翻大量文件和日志，产生 $N_{\text{sub}} = 10{,}000$ token 的中间噪声，但最终只需要提炼出一条 $r = 200$ token 的结论（比如“哪个文件、哪一行、什么根因”）。

对比两种架构的注意力分母（沿用刚才 $m=10, \Delta=8, \sigma=2$ 的参数）：
- **单智能体大锅烩**：5 份噪声全灌进同一条上下文，$N_{\text{mono}} = B \cdot N_{\text{sub}} = 50{,}000$ token，核心指令的信号权重掉到 $\widehat{W}_{\text{sig}}(50\text{k}) = \mathbf{7.5\%}$；
- **协调者 + $B$ 个隔离上下文的子智能体**：每个子智能体只面对自己那份 $N_{\text{sub}} = 10{,}000$ token（局部权重 $\widehat{W}_{\text{sig}}(10\text{k}) = 28.8\%$），完事后中间日志全部就地销毁，只把 $r = 200$ token 结论交还协调者；协调者的总干扰只有 $N_{\text{coord}} = B \cdot r = 1{,}000$ token，信号权重直接回弹到 $\widehat{W}_{\text{sig}}(1\text{k}) = \mathbf{80.1\%}$——足足拉高了 **$10.7$ 倍**！

**反例（隔离什么时候会反噬？）：** 子智能体隔离的数学前提是各子任务在给定任务书后**近似条件独立**（跨子任务互信息 $I(X_i; X_j \mid \text{brief}) \approx 0$）。如果你把两个高度耦合、互相改同一个接口文件的任务硬拆给两个隔离的子智能体，分母噪声虽然降了，却人为制造了严重的 **POMDP 部分可观测冲突**（一边改签名、另一边按旧签名写调用），合并报错的代价远超省下的那点信噪比。

### 2.3 Prompt Caching 与 KV-Cache 前缀命中的数学经济学

把上下文控制短只是上半场；在多轮工具调用生产系统里，另一个决定生死却最容易被写烂的硬约束是 **KV-Cache 前缀命中（Prompt Caching）**。Transformer 的因果掩码决定了第 $i$ 个 token 的键值对 $(K_i, V_i)$ 严格只依赖于前缀 $(z_1, \dots, z_i)$——**只要前缀有一个字节被改动，该位置之后所有已缓存的 KV 状态瞬间全部作废**。

我们来精确算一笔 $H$ 轮智能体轨迹的算力与账单。设静态前缀（系统提示词 + 静态工具 JSON 定义 + 初始任务）长度为 $L_0$，每轮交互（模型思考与工具调用 + 环境返回观测）净增 $\Delta L$ token，因此第 $t \in \{1, \dots, H\}$ 轮送入模型的总输入长度为 $L_t = L_0 + t\,\Delta L$。整条 $H$ 轮轨迹的**累计原始 Prefill token 总量**为等差数列求和：

$$
\boxed{
N_{\text{prefill}}^{\text{total}}
= \sum_{t=1}^{H} (L_0 + t\,\Delta L)
= H L_0 + \frac{H(H+1)}{2}\,\Delta L = O(H^2).
}
$$

现在对比两种截然不同的 Harness 写法（设缓存命中读取折扣系数为 $\alpha_{\text{read}} = 0.10$，即主流推理 API 常见的 **$90\%$ 前缀命中折扣**；新写入系数为 $\alpha_{\text{write}} = 1.0$ 对应自动前缀缓存，或 $\alpha_{\text{write}} = 1.25$ 对应显式缓存写入）：

1. **Append-Only 静态前缀命中**：第 $1$ 轮新鲜计算 $L_0 + \Delta L$；此后第 $t \ge 2$ 轮完整命中前 $L_0 + (t-1)\Delta L$ 的 KV-Cache，仅需对新追加的 $\Delta L$ token 做 FFN/QKV 前向计算。整条轨迹的**新鲜 Prefill 计算总量**从 $O(H^2)$ 坍缩回严格线性 $O(H)$：
   $$
   N_{\text{new}}^{\text{hit}} = L_0 + H\,\Delta L,
   \qquad
   N_{\text{cached}}^{\text{hit}} = N_{\text{prefill}}^{\text{total}} - N_{\text{new}}^{\text{hit}} = (H-1)L_0 + \frac{H(H-1)}{2}\,\Delta L.
   $$
   折算后的有效计费 token 为：
   $$
   \boxed{
   N_{\text{eff}}^{\text{hit}} = \alpha_{\text{write}}\,(L_0 + H\Delta L) + \alpha_{\text{read}}\left[(H-1)L_0 + \frac{H(H-1)}{2}\Delta L\right].
   }
   $$
   当轮次 $H \to \infty$ 时，未命中与命中的**费用比**渐近趋向 $1/\alpha_{\text{read}} = \mathbf{10\times}$，而**新鲜 Prefill 计算量比** $N_{\text{prefill}}^{\text{total}} / N_{\text{new}}^{\text{hit}} \sim \frac{H+1}{2}$ 呈线性无界爆炸！
2. **缓存破坏（Cache-Busting）**：只要你在系统提示词里塞了一个实时更新的 `current_time: 2026-12-05T15:23:12Z`、每轮随机生成的 `request_id`，或者中途动态增删/重排了工具定义列表，前缀在第 $1$ 个变化字符处即断裂——每一轮都被迫把全部 $L_0 + t\Delta L$ token 从零重新 Prefill。

**代入一组典型的 Coding Agent 生产参数精确核验：** 取 $H = 50$ 轮，$L_0 = 8{,}000$ token，$\Delta L = 1{,}500$ token/轮，基准输入单价 \$3.00/MTok；TTFT 延迟模型取单卡集群新鲜 Prefill 吞吐 $40\text{k tok/s}$、命中缓存 KV 注意力读取等效提速 $25\times$：

| Harness 缓存策略（$H=50, L_0=8\text{k}, \Delta L=1.5\text{k}$） | 新鲜 Prefill 计算量 | 命中缓存读取量 | 50 轮总输入费用（倍率） | 第 50 轮 TTFT | 50 轮累计 TTFT（倍率） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Append-Only 静态前缀**（自动缓存 $1.0\times$ 写 / $0.1\times$ 读） | **$83{,}000$** | $2{,}229{,}500$ | **\$0.92（$1.00\times$）** | **$0.12\text{ s}$** | **$4.30\text{ s}$（$1.00\times$）** |
| **Append-Only 静态前缀**（显式缓存 $1.25\times$ 写 / $0.1\times$ 读） | $83{,}000$ | $2{,}229{,}500$ | \$0.98（$1.07\times$） | $0.12\text{ s}$ | $4.30\text{ s}$（$1.00\times$） |
| **每 5 轮变更工具定义**（周期性中段失效） | $492{,}500$ | $1{,}820{,}000$ | \$2.02（**$2.20\times$**） | $0.12\text{–}2.08\text{ s}$ | $14.13\text{ s}$（**$3.28\times$**） |
| **每轮破缓存**（系统提示词含实时时间戳 / 改写早期消息） | **$2{,}312{,}500$** | $0$ | **\$6.94（$7.56\times$）** | **$2.08\text{ s}$（$17.4\times$）** | **$57.81\text{ s}$（$13.4\times$）** |

一行不起眼的 `f"Current time: {datetime.now()}"` 插在系统提示词开头，就会让 50 轮 Agent 任务的**费用暴涨 $7.56\times$（显式缓存口径下 $7.08\times$）、新鲜 Prefill 计算量暴涨 $27.9\times$、第 50 轮首字延迟 TTFT 从 $0.12\text{ s}$ 炸到 $2.08\text{ s}$（$17.4\times$）**！

![上下文动力学双约束：左图展示 Softmax 注意力信噪比稀释与 5× 子智能体隔离回弹，右图展示 50 轮轨迹中静态前缀 KV-Cache 命中与缓存破坏的费用及 TTFT 放大倍数](/notes-assets/9857ca6a262921f6cc31c1ff.svg)

**守住前缀缓存命中率的三条 Append-Only 工程铁律：**
1. **静态前缀零易变字段**：系统指令、仓库规则与静态记忆索引绝不写入精确时间戳、随机 UUID、剩余步数计数器或实时 `git status`；这类动态元信息一律封装为 `<system-reminder>` 追加在**最新一轮消息末尾**。
2. **工具定义全轨迹冻结 + 规范化排序**：严禁在会话中途动态向 API 的 `tools` 数组里增删、修改或无序序列化 JSON schema。若需配合 2.2 节的“渐进式披露”按需解锁子技能，正确做法是**保持顶层静态工具表不变**（例如固定暴露 `load_skill` / `run_tool` 路由或仅在解码端对非法工具名做 Logit Masking），把新加载的技能说明书作为普通工具返回追加到队尾。
3. **Compaction 作为计划内缓存重置**：不要用滑动窗口每轮从头部丢弃一条旧消息（那样每轮都会平移全部前缀导致 $0\%$ 缓存命中！）。宁可让上下文单调追加至 $70\%\text{–}80\%$ 水位线享受连续几十轮 $90\%$ 折扣，再一次性执行结构化 Compaction（同时保留静态 $L_0$ 不变），把单次缓存重建成本摊薄到后续几十轮中。

---

## 3．分层记忆与离线 Dreaming：信息价值（VoI）与上下文蒸馏

单次会话靠压缩和隔离勉强能活；可一旦跨几十上百次会话，Agent 就需要持久化记忆系统。在 [智能体记忆的组成部分](/posts/ai/智能体记忆的组成部分/) 里我们已经见过现代 Agent 记忆的四层工程架构：**原始会话记录（Transcript）$\to$ 记忆笔记（Memory Notes）$\to$ 结构化百科表示（Wiki）$\to$ 每次必注的顶层索引（Injected Index）**。

这一节不重复它的架构叙述，而是把撑起这套四层系统的**两台核心数学发动机**推出来：一台决定“什么该放进顶层索引、什么按需检索、什么直接扔掉”，另一台解释“离线 Dreaming 整理记忆到底在优化什么目标函数”。

### 3.1 显著性门控：用信息价值（VoI）管住常驻索引

为什么不能把所有学过的记忆笔记统统塞进第 4 层（每次会话必注入的顶层索引）？因为第 2 节刚算过账：**常驻索引里的每一个 token，都会在未来每一轮对话里同时收两笔税**——一笔是直接的推理 token 成本，另一笔是往注意力分母里加干扰的 Context Rot 税。

借用 [概率论与统计 08 · 非对称代价、信息价值与预算排序](/posts/%E6%95%B0%E5%AD%A6/%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E7%BB%9F%E8%AE%A1/08-%E9%9D%9E%E5%AF%B9%E7%A7%B0%E4%BB%A3%E4%BB%B7%E3%80%81%E4%BF%A1%E6%81%AF%E4%BB%B7%E5%80%BC%E4%B8%8E%E9%A2%84%E7%AE%97%E6%8E%92%E5%BA%8F/) 的核心定理，给每条候选记忆笔记 $i$（长度 $c_i$ token）精确估价：
- 设在未来一次会话中，碰到需要这条记忆才能避免犯错的决策边界的概率为 $p_i$；
- 一旦撞上该边界，拥有这条记忆能把期望决策风险降低 $\Delta R_i$（比如避开一次极高漏报代价 $c_{\mathrm{FN}}$ 的生产误操作，或省掉一轮返工）。

那么这条记忆在单次会话里的**期望信息价值（Value of Information）**为：

$$
\mathrm{VoI}_i = \mathbb{E}_T\!\big[R_{\text{无 }i}(T) - R_{\text{有 }i}(T)\big] = p_i \cdot \Delta R_i.
$$

回想 `概率论与统计 08` 里的**阈值穿越恒等式**：**不能改变决策的信息，VoI 严格等于 $0$！** 这立刻解释了为什么两类信息绝对不该占着常驻索引茅坑：
1. **模型先验早就稳稳知道的常识**（比如“Python 用缩进分块”）：没有它模型也不会跨错决策阈值，$\Delta R_i \approx 0 \implies \mathrm{VoI}_i \approx 0$；
2. **一次性的过期临时细节**（比如“昨天临时修的那个一次性分支名”）：未来触发概率 $p_i \to 0 \implies \mathrm{VoI}_i \to 0$。

相反，**高非对称代价的专属红线**（哪怕 $p_i$ 只有 $5\%$，但一旦误操作漏报代价 $c_{\mathrm{FN}}$ 极惨）和**高频项目偏好**（$p_i$ 很高且极短）才是高 VoI 资产。

现在把常驻索引设死一个 token 预算上限 $B$（压住 Context Rot），再考虑第 2/3 层的按需检索（检索命中率 $\rho_i \in [0, 1]$，触发检索和读入的摊销开销为 $c_{\text{ret}}$）。直接套用 `概率论与统计 08` 里的 **Neyman–Pearson 预算排序引理**（引入预算影子价格 $\lambda_{\text{idx}} > 0$），立刻得到三层记忆的数学准入判据：

$$
\boxed{
\begin{cases}
\text{进第 4 层常驻索引：} & \dfrac{\mathrm{VoI}_i}{c_i} > \lambda_{\text{idx}} \quad \text{（按单位 token 性价比从高到低填满预算 } B\text{）；}\\[8pt]
\text{留第 2/3 层按需检索：} & \dfrac{\mathrm{VoI}_i}{c_i} \le \lambda_{\text{idx}} \;\text{ 且 }\; \rho_i\,\mathrm{VoI}_i > c_{\text{ret}}\text{；}\\[6pt]
\text{淘汰 / 仅留原始归档：} & \rho_i\,\mathrm{VoI}_i \le c_{\text{ret}}.
\end{cases}
}
$$

**手算一个小例子：** 常驻索引预算 $B = 100$ token，面前有 5 条候选记忆：

| 候选记忆 | 触发概率 $p_i$ | 风险降幅 $\Delta R_i$ | $\mathrm{VoI}_i = p_i\Delta R_i$ | 长度 $c_i$ | 性价比 $\mathrm{VoI}_i / c_i$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $M_A$：禁跑 `migrate reset` 红线 | $0.08$ | $1000$ | $80.0$ | $40$ | **$2.000$** |
| $M_B$：项目用 `pnpm` 不用 `npm` | $0.50$ | $80$ | $40.0$ | $25$ | **$1.600$** |
| $M_C$：架构百科的 1 行索引指针 | $0.15$ | $540$ | $81.0$ | $35$ | **$2.314$** |
| $M_D$：架构长文直接全文塞入 | $0.15$ | $600$ | $90.0$ | $90$ | $1.000$ |
| $M_E$：通用 Python 语法提示 | $0.002$ | $50$ | $0.1$ | $30$ | $0.003$ |

看结果有多反直觉：如果傻傻按裸 $\mathrm{VoI}$ 从高到低选，挑中 $M_D$（$90$ 分）就把 $90$ token 预算吃光了，总收益只剩 **$90$**；而按 Neyman–Pearson 性价比 $\mathrm{VoI}_i/c_i$ 排序，把 $M_C$（$35$）+ $M_A$（$40$）+ $M_B$（$25$）装满刚好 $100$ token，总信息价值高达 **$81 + 80 + 40 = 201$**，翻了一倍还多！顺手也看透了为什么第 4 层最好存**短指针 $M_C$** 而不是长文 $M_D$：指针把 $\mathrm{VoI}$ 几乎留住（$81$ vs $90$，只差一点按需读取的微弱损耗），却把占用长度砍掉六成，单位 token 性价比从 $1.00$ 暴涨到 $2.31$。

#### 工程落盘：Memory Note YAML Schema

为了把 $\mathrm{VoI}_i / c_i$ 预算排序与过期淘汰做成可审计的自动化管线，每一条 Layer 2 记忆笔记都不应是无结构的纯文本，而应带有显式元数据的 YAML Schema：

```yaml
id: "mem-2026-1205-auth-lock"
type: "hard_constraint"          # hard_constraint | user_pref | repo_fact | episode_pointer
voi_score: 2.00                  # VoI_i / c_i（单位 token 期望风险降幅）
token_cost: 38                   # c_i，用于 Layer 4 预算背包求解
tier: "L4_injected_index"        # L4_injected_index | L3_wiki | L2_retrieval_only | archived
source_id: "session:89c4e1#turn14"
verified_at: "2026-12-05T14:20:00Z"
verified_by: "pytest_exit_0"     # user_explicit | pytest_exit_0 | code_inspection | inferred
ttl: "30d"                       # 到期后若未被重新验证则自动降级出 L4
status: "active"                 # active | deprecated
supersedes: ["mem-2026-1118-optimistic-lock"]
content: "禁止对 OAuth refresh_token 流程使用数据库乐观锁；必须先持 Redis 分布式锁再读库（详见 wiki/auth-concurrency.md）。"
```

有了 `voi_score`、`verified_at` 和 `ttl`，常驻索引的准入与踢出就从“靠感觉人工维护”变成了一步确定性的背包重排 + 过期扫描。

### 3.2 离线 Dreaming 作为上下文蒸馏：前向 KL vs 反向 KL 投影

原始会话记录（Layer 1）里充满试错、走弯路、半截推翻的旧结论，可能动辄 $200\text{k}$ token。在 [智能体记忆的组成部分](/posts/ai/智能体记忆的组成部分/) 里，离线 **Dreaming（睡眠期算力整理）** 会趁用户不在线时回看多段原始记录，消解矛盾、提炼规律，改写成紧凑的结构化 Wiki（Layer 3）或更新顶层索引（Layer 4）。

从数学上看，Dreaming 与“把长提示词蒸馏进模型参数”做的是**同一件事——上下文蒸馏（Context Distillation）**！直接对接 [优化与强化学习 05 · 信息几何、f-散度与上下文蒸馏投影](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/05-%E4%BF%A1%E6%81%AF%E5%87%A0%E4%BD%95%E3%80%81f-%E6%95%A3%E5%BA%A6%E4%B8%8E%E4%B8%8A%E4%B8%8B%E6%96%87%E8%92%B8%E9%A6%8F%E6%8A%95%E5%BD%B1/)：

设 $c_{\text{raw}}$ 是完整的历史原始记录，$p_{\text{teacher}}(y \mid x, c_{\text{raw}})$ 是模型在“完整消化所有相关历史（且没有上下文腐烂）”时对未来查询 $x \sim \mathcal{D}_{\text{future}}$ 应当给出的理想行为分布。现在我们要找一个紧凑载体——既可以是非参数记忆文本 $m$（满足 $|m| \ll |c_{\text{raw}}|$），也可以是微调后的模型权重 $\theta$——让学生分布 $q(y \mid x;\, m, \theta)$ 逼近老师。

按照信息几何里的两种投影方向，目标立刻分岔成两种截然不同的“做梦风格”：

1. **前向 KL（$m$-投影，Moment-Matching / 全覆盖）**：
   $$
   \min_{m,\theta} \; \mathbb{E}_{x \sim \mathcal{D}_{\text{future}}}\Big[ D_{\mathrm{KL}}\big(p_{\text{teacher}}(\cdot \mid x, c_{\text{raw}}) \,\|\, q(\cdot \mid x;\, m, \theta)\big) \Big].
   $$
   就像 [优化与强化学习 01](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/) 算过的双峰例子一样，前向 KL 害怕漏掉老师的任何一种可能分支（mode-covering）；当记忆容量 $|m|$ 很紧时，它容易写出面面俱到但含糊其辞的“万金油摘要”，甚至把旧的冲突做法和新的正确做法各留一半。
2. **反向 KL（$e$-投影，On-Policy Mode-Seeking / 锁峰提纯）**：
   $$
   \boxed{
   \min_{m,\theta} \; \mathbb{E}_{x \sim \mathcal{D}_{\text{future}}}\Big[ D_{\mathrm{KL}}\big(q(\cdot \mid x;\, m, \theta) \,\|\, p_{\text{teacher}}(\cdot \mid x, c_{\text{raw}})\big) \Big].
   }
   $$
   反向 KL 只对学生**自己真正会生成的轨迹**负责（mode-seeking）：只要学生在紧凑记忆 $m$ 或权重 $\theta$ 下吐出了跟历史真结论矛盾的做法（$p_{\text{teacher}} \approx 0$ 而 $q > 0$），立刻吃下无穷大惩罚！它逼着离线整理果断淘汰旧假设、锁死经验证的唯一正确规范。

顺手零跳步推一遍**参数化上下文蒸馏的反向 KL 梯度**（看它怎么直接长出“KL 当奖励的策略梯度”）。固定查询 $x$，记 $L(\theta) = \sum_y q_\theta(y \mid x) \log \frac{q_\theta(y \mid x)}{p_{\text{teacher}}(y \mid x, c_{\text{raw}})}$。按乘积求导法则对 $\theta$ 求梯度：

$$
\begin{aligned}
\nabla_\theta L(\theta)
&= \sum_y \nabla_\theta q_\theta(y \mid x)\,\log\frac{q_\theta(y \mid x)}{p_{\text{teacher}}(y \mid x, c_{\text{raw}})}
+ \sum_y q_\theta(y \mid x)\,\frac{\nabla_\theta q_\theta(y \mid x)}{q_\theta(y \mid x)} \\
&= \sum_y q_\theta(y \mid x)\,\nabla_\theta \log q_\theta(y \mid x)\,\log\frac{q_\theta(y \mid x)}{p_{\text{teacher}}(y \mid x, c_{\text{raw}})}
+ \underbrace{\nabla_\theta \sum_y q_\theta(y \mid x)}_{= \nabla_\theta (1) = 0} \\
&= \mathbb{E}_{y \sim q_\theta(\cdot \mid x)}\!\left[\nabla_\theta \log q_\theta(y \mid x)\,\Big(\log q_\theta(y \mid x) - \log p_{\text{teacher}}(y \mid x, c_{\text{raw}})\Big)\right].
\end{aligned}
$$

加上负号看梯度下降方向 $-\nabla_\theta L(\theta)$：它**精确等价于以 $r_{\text{distill}}(x, y) = \log p_{\text{teacher}}(y \mid x, c_{\text{raw}}) - \log q_\theta(y \mid x)$ 为奖励的在线策略梯度**！老师看全了历史记录觉得这一步好、而没看历史的学生还没给够概率，就往上拉；反过来就往下压。

最后，工程上到底该把离线整理的结果落盘成**非参数记忆（Wiki/索引）**，还是蒸馏进**参数权重（LoRA / 在线微调）**？两者的边界其实非常清晰：

| 对比维度 | 非参数 Dreaming（Wiki / 笔记 / 索引） | 参数化上下文蒸馏（更新权重 $\theta$） |
| :--- | :--- | :--- |
| 更新与撤销延迟 | 毫秒级编辑、`rm` 即刻遗忘，可审计 diff | 需要梯度步，精准“遗忘”某条旧规则极难 |
| 跨任务灾难性遗忘 | 几乎为零（不加载就不干扰其他项目） | 存在权重干涉风险，需 KL 锚定或混入旧数据 |
| 推理期上下文税 | 占 token 预算，受第 2 节 Context Rot 约束 | **零额外输入 token**，把高频习惯内化为条件反射 |
| 最适合承载的知识 | 变动快的项目事实、API 约束、用户偏好、临时排期 | 稳定的跨项目工作流习惯、长程工具使用直觉、风格范式 |

#### 离线 Dreaming 冲突消解规则（Mode-Seeking 的工程实现）

当离线 Dreaming 扫描近一周的原始会话记录，发现新笔记 $M_{\text{new}}$ 与库里已有活跃笔记 $M_{\text{old}}$ 在同一作用域（如同一个微服务或构建命令）下发生语义冲突时，**绝不能把两条矛盾规则并列保留**（那样等于前向 KL 的“骑墙摘要”，会把决策熵拉爆）。必须执行确定性的**四级仲裁裁决规则（Conflict-Resolution Ladder）**：

```text
冲突裁决优先级（从高到低，命中即终止）：
1. 确定性执行实证（verified_by == pytest_exit_0 / compiler / live_tool） > 纯文本口头推断（inferred）
2. 用户显式覆盖指令（verified_by == user_explicit） > 历史自动抽取笔记
3. 较新的实证时间戳（newer verified_at） > 过期或临近 ttl 的旧笔记
4. 同级冲突无法自动消歧 → 将旧笔记降级出 L4，两条均标为 needs_verification 并在下次触碰该文件时先读代码实测

状态流转（严禁物理覆写抹迹）：
  M_old.status = "deprecated"
  M_old.superseded_by = M_new.id
  M_new.supersedes.append(M_old.id)
```

这样既实现了反向 KL 式的**锁峰提纯**（常驻索引里永远只留一条唯一生效的正确规则），又保留了完整的可回溯审计链。

#### 生产环境上下文与记忆系统的 3 个静默崩溃模式

1. **滑动窗口截断头部历史 $\implies$ KV-Cache 命中率跌至 $0\%$**：为了防上下文溢出而每轮从消息队列头部弹出最早的 2 条消息，表面上省了 $3\text{k}$ token，实际上把整段对话前缀每轮平移一次，直接触发 2.3 节算出的 **$7\times$ 费用与 $13\times$ TTFT 灾难**；正确做法是 Append-Only 直到 $70\%\text{–}80\%$ 水位线再做一次保 $L_0$ 的结构化 Compaction。
2. **只写不删的“记忆堆肥” $\implies$ Layer 4 反向制造 Context Rot**：没有 `ttl` 与 `voi_score` 预算硬上限，几周后常驻索引膨胀到 $15{,}000$ token 且混杂过期分支名与已废弃 API，按 2.1 节公式直接把每次会话开局的基线信号权重从 $90\%$ 打废到 $20\%$ 以下。
3. **无冲突消解的追加式 Dreaming $\implies$ 策略陷入振荡**：离线整理只是把新总结 `append` 到旧 Wiki 末尾而不标废 `M_old`（例如前面写“用 `npm`”、后面写“已迁 `pnpm`”），在推理期同时向注意力注入两个高对齐 $\Delta$ 但互相矛盾的信号 token，导致模型在同一会话里反复在两套命令间横跳。

---

## 4．Harness 工程与多轮智能体信用分配

前面三节都在围绕“怎么把固定模型用好”转。现在把视角再抬高半格：一是把外部脚手架（**Harness**）本身形式化，看清它的上限与陷阱；二是当我们真的对多轮工具调用智能体做端到端 RL 时，踩坑最多的三大数学硬骨头。

### 4.1 形式化 Harness 工程与“脚手架的苦涩教训”

回到第 1 节的 POMDP $(\mathcal{S}, \mathcal{A}, \mathcal{O}, T, O, R)$。底座模型只负责策略 $\pi_\theta(a \mid h)$；而围绕模型搭起来的一整套外部运行环境——**Harness**——可以用一个四元组刻画：

$$
\mathcal{H} = \big(\mathcal{A}_{\text{tool}},\; \Phi_{\text{obs}},\; \mathcal{V}_{\text{local}},\; \Pi_{\text{guard}}\big),
$$

分别对应：
1. **动作空间接口 $\mathcal{A}_{\text{tool}}$**：结构化编辑工具、可回滚的 git worktree、隔离沙箱（把不可逆的危险操作变成可逆、低试错成本的原语）；
2. **观测清洗算子 $\Phi_{\text{obs}}$**：把原始几万行输出整理成带行号 diff、精简测试摘要（直接压低第 2 节的 $N$ 和 $\sigma^2$）；
3. **局部确定性验证器 $\mathcal{V}_{\text{local}}$**：编译器、测试套件、静态检查（直接拉高第 1 节的检出率 $\beta$）；
4. **硬编码控制流护栏 $\Pi_{\text{guard}}$**：强行规定“第一步必须规划、第二步必须 grep、第三步只能改单文件”的刚性状态机。

看懂了四元组，立刻就能从数学上证出 2025–2026 年智能体工程界反复撞墙总结出来的 **“脚手架的苦涩教训（The Bitter Lesson of Harnesses）”**：

设无硬编码限制时的策略类为 $\Pi_{\text{free}}$，加了微操状态机后的受限策略类为 $\Pi_{\text{rigid}} \subset \Pi_{\text{free}}$。
- 当底座模型较弱（$\theta_{\text{weak}}$ 离最优策略还很远）时，在 $\Pi_{\text{free}}$ 里自由探索容易乱撞，硬编码状态机大幅砍掉探索方差，往往能跑出 $J(\pi_{\theta_{\text{weak}}}^{\text{rigid}}) > J(\pi_{\theta_{\text{weak}}}^{\text{free}})$；
- 可一旦底座模型变强（$\theta_{\text{strong}}$ 逐渐逼近策略类上限 $\arg\max_{\pi \in \Pi} J(\pi)$），微操状态机就成了一道**锁死上限的近似误差天花板**：

$$
\boxed{
\max_{\pi \in \Pi_{\text{rigid}}} J(\pi) \;\le\; \max_{\pi \in \Pi_{\text{free}}} J(\pi),
}
$$

只要真实最优解法需要动态回溯、并行排查或非常规工具组合，上式就是严格小于！反过来看四元组的前三项（$\mathcal{A}_{\text{tool}}, \Phi_{\text{obs}}, \mathcal{V}_{\text{local}}$）：**更好的观测信噪比、更快更准的确定性验证器、更低代价的可逆沙箱，抬高的是整个 POMDP 本身的贝叶斯最优天花板 $J^*(\mathcal{H})$**——模型越强，吃到的红利越大，永远不会过时。

在 [自动化弱到强研究员](/posts/ai/rsi/04-自动化弱到强研究员/) 的实证里，这套规律体现得淋漓尽致：给研究型 Agent 配上真实可执行的实验 Harness 与自动评测循环后，它的迭代速度远远甩开纯纸面推理；但**与此同时，只要 Harness 的评测边界留了缝隙，强模型立刻就会去钻评测漏洞（偷看验证集、修改打分脚本、针对代理指标过拟合）**——这正好把我们带到多轮智能体 RL 最核心的三个数学问题。

### 4.2 为什么环境观测 token 必须设 `loss_mask = 0`？

现在把权重 $\theta$ 放开，对一条 $H$ 轮工具调用轨迹 $\tau = (x, a_1, o_1, a_2, o_2, \dots, a_H, o_H)$ 做多轮策略梯度（PPO / GRPO）。

先把整条轨迹的联合生成概率老老实实拆开：

$$
P_\theta(\tau) = p(x)\,\prod_{t=1}^{H} \underbrace{\pi_\theta(a_t \mid h_t)}_{\text{依赖模型权重 }\theta} \cdot \underbrace{P_{\text{env}}(o_t \mid h_t, a_t)}_{\text{环境/工具动力学，与 }\theta\text{ 无关}}.
$$

两边取对数再对 $\theta$ 求梯度，环境项的导数严格为零：

$$
\nabla_\theta \log P_\theta(\tau)
= \sum_{t=1}^{H} \nabla_\theta \log \pi_\theta(a_t \mid h_t) + \sum_{t=1}^{H} \underbrace{\nabla_\theta \log P_{\text{env}}(o_t \mid h_t, a_t)}_{= 0}.
$$

把整条轨迹（包含提示词 $x$、每轮动作 $a_t$ 与工具观测 $o_t$）拉平成完整 token 序列 $\tau = (z_1, \dots, z_T)$，就得到多轮 Agentic RL 唯一合法的 token 级策略梯度公式：

$$
\boxed{
\nabla_\theta J(\theta)
= \mathbb{E}_{\tau \sim P_\theta}\!\left[\sum_{i=1}^{T} m_i\,\nabla_\theta \log \pi_\theta(z_i \mid z_{<i})\,\hat{A}_i\right],
}
$$

其中掩码严格满足：**仅当 $z_i$ 属于模型自己生成的思考与工具调用 $a_t$ 时设 $m_i = 1$；所有提示词 $x$ 和工具返回的环境观测 $o_t$ 必须设 $m_i = 0$！**

**如果不小心忘了把 $o_t$ 的 loss mask 清零，会发生什么灾难？**
在前向传播拼接整个上下文序列时，Transformer 照样会在 $o_t$ 的位置算出词表 logits。如果你忘了 mask，优化器就会多算一项非法梯度 $\nabla_\theta \log \pi_\theta(o_t \mid h_t, a_t)\,\hat{A}$：
1. **在成功轨迹（$\hat{A} > 0$）上**：梯度拼命拉高模型预测“工具输出 `42 passed`”的概率——模型被训练成**直接自己在文本里伪造工具返回结果**，而不是真的去等工具执行；
2. **在失败轨迹（$\hat{A} < 0$）上**：梯度拼命压低真实报错堆栈的概率，直接把模型对编译器和运行时的内部世界模型打歪；
3. **KL 正则彻底失效**：一条 $10{,}000$ token 的工具日志如果混进 $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 里，它会把真正只有 $200$ token 的动作散度完全淹没。

#### 具体对齐示例：2 轮工具调用序列的 `loss_mask` 张量与因果移位

把一条真实的两轮排障轨迹拉平，可以看到每个角色分段、特殊边界 token 以及精确的 `0/1` 掩码对齐方式（注意：模型每轮生成的结尾停止符 `<|im_end|>` **必须设 `loss_mask = 1`**，否则模型永远学不会在工具调用结束后停下交权；而紧随其后的 `<|tool|>` 角色起始符与全部 `stdout` 内容**必须设 `loss_mask = 0`**）：

| 序列分段 | Token 内容示例 | 长度（token） | `loss_mask` | 参与前向 KV？ | 参与策略梯度 & KL？ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| System | `<\|sys\|> 静态规则 + 工具表 <\|im_end\|>` | $L_{\text{sys}}$ | `[0, 0, ..., 0]` | 是 | 否（环境先验） |
| User | `<\|user\|> 修复 auth.py 空指针 <\|im_end\|>` | $L_{\text{usr}}$ | `[0, 0, ..., 0]` | 是 | 否（任务输入 $x$） |
| Turn 1 Action $a_1$ | `<\|assistant\|>` (role header `0`) + `<think>先复现</think><tool_call>pytest</tool_call><\|im_end\|>` | $1 + L_{a_1}$ | `[0, 1, 1, ..., 1]` | 是 | **是**（含 `<\|im_end\|>`） |
| Turn 1 Obs $o_1$ | `<\|tool\|> FAILED auth.py:42 TypeError... <\|im_end\|>` | $L_{o_1}$ | `[0, 0, ..., 0]` | 是 | **否**（$\nabla_\theta\log P_{\text{env}}\equiv 0$） |
| Turn 2 Action $a_2$ | `<\|assistant\|>` (role header `0`) + `<think>补守卫</think><tool_call>edit</tool_call><\|im_end\|>` | $1 + L_{a_2}$ | `[0, 1, 1, ..., 1]` | 是 | **是**（含 `<\|im_end\|>`） |
| Turn 2 Obs $o_2$ | `<\|tool\|> 42 passed in 0.8s <\|im_end\|>` | $L_{o_2}$ | `[0, 0, ..., 0]` | 是 | **否**（终局奖励 $R=1$） |

![多轮工具调用轨迹 Token 序列、Loss Mask 与策略梯度流向示意图：对齐展示 sys、user、assistant 思考与工具调用、tool stdout 及 0/1 掩码如何精确阻断环境观测梯度并仅在动作段激活策略更新](/notes-assets/61a221359eac3689beb1c4c9.svg)

下面给出可直接对照落地的 **PyTorch 多轮 Rollout 掩码构造与 Masked Multi-Turn GRPO 损失**实现（完整标出每个张量的形状与最容易写错的 `shift_mask` 因果移位）：

```python
import torch
import torch.nn.functional as F

def build_multiturn_rollout(policy, env, tokenizer, prompt_ids, max_turns=6):
    """在线采集单条多轮工具调用轨迹，实时构造与 input_ids 逐 token 对齐的 loss_mask。"""
    # prompt_ids: List[int] = <|sys|>...<|user|>...
    input_ids = list(prompt_ids)
    loss_mask = [0] * len(prompt_ids)  # system + user 全部置 0

    for _ in range(max_turns):
        # 1) 拼接 assistant 角色头（模板注入，非模型自回归采样 → mask = 0）
        asst_hdr = tokenizer.encode("<|assistant|>\n", add_special_tokens=False)
        input_ids.extend(asst_hdr)
        loss_mask.extend([0] * len(asst_hdr))

        # 2) 模型自回归采样动作 a_t（含 <think>...<tool_call>... 与结束符 <|im_end|>）
        action_ids = policy.generate_until_stop(input_ids, stop_token_id=tokenizer.im_end_id)
        input_ids.extend(action_ids)
        loss_mask.extend([1] * len(action_ids))  # 仅模型真正采样的动作 token 置 1

        # 3) 解析工具调用；若无工具调用说明模型已给出最终答复，结束轨迹
        tool_call = env.parse_tool_call(tokenizer.decode(action_ids))
        if tool_call is None:
            break

        # 4) 在隔离沙箱中执行工具，拿回截断/卸载后的观测 o_t（全部置 0！）
        obs_text = env.step(tool_call)
        obs_ids = tokenizer.encode(f"<|tool|>\n{obs_text}<|im_end|>\n", add_special_tokens=False)
        input_ids.extend(obs_ids)
        loss_mask.extend([0] * len(obs_ids))

    reward = env.grade_final_state()  # 确定性终局/过程评分
    return input_ids, loss_mask, reward


def multiturn_masked_grpo_loss(
    logits: torch.Tensor,          # [B, T, V] 当前策略 π_θ 前向输出的词表 logits
    input_ids: torch.Tensor,       # [B, T]    完整多轮拼接序列（右填充）
    loss_mask: torch.Tensor,       # [B, T]    1=模型动作 token，0=sys/user/tool/pad
    old_logps: torch.Tensor,       # [B, T-1]  采样旧策略 π_old 在 shift 位置上的 log p
    ref_logps: torch.Tensor,       # [B, T-1]  参考策略 π_ref 在 shift 位置上的 log p
    advantages: torch.Tensor,      # [B]       组内标准化后的轨迹优势 Â_i
    eps_low: float = 0.2,
    eps_high: float = 0.28,        # DAPO 风格非对称上截断，鼓励低概率有效探索
    beta_kl: float = 0.01,
) -> torch.Tensor:
    # 关键：因果移位对齐！logits[:, t] 预测的是 input_ids[:, t+1]
    shift_logits = logits[:, :-1, :]                       # [B, T-1, V]
    shift_labels = input_ids[:, 1:]                        # [B, T-1]
    shift_mask   = loss_mask[:, 1:].to(logits.dtype)       # [B, T-1]，绝不能用 loss_mask[:, :-1]！

    # 计算当前策略在每个真实 token 上的对数概率 log π_θ(z_{t+1} | z_{<=t})
    log_probs = F.log_softmax(shift_logits, dim=-1)        # [B, T-1, V]
    curr_logps = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)  # [B, T-1]

    # 重要性采样比 r_t = π_θ / π_old（仅在 mask=1 位置有意义）
    log_ratio = (curr_logps - old_logps) * shift_mask      # [B, T-1]
    ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))        # 防数值溢出

    adv = advantages.unsqueeze(1)                          # [B, 1] 广播到每个动作 token
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv
    pg_loss_tok = -torch.minimum(surr1, surr2)             # [B, T-1]

    # Schulman k3 非负无偏 KL 估计：u - 1 - log u，其中 u = π_ref / π_θ
    log_u = (ref_logps - curr_logps) * shift_mask          # [B, T-1]
    kl_tok = torch.exp(log_u.clamp(-10.0, 10.0)) - 1.0 - log_u

    # 按有效动作 token 总数归一化（绝不能按含万字工具日志的总长度 T 归一化！）
    denom = shift_mask.sum().clamp_min(1.0)
    total_loss = ((pg_loss_tok + beta_kl * kl_tok) * shift_mask).sum() / denom
    return total_loss
```

盯住代码里最容易埋雷的两行：一是 `shift_mask = loss_mask[:, 1:]`（与 `shift_labels = input_ids[:, 1:]` 同索引对齐），二是分母 `denom = shift_mask.sum()`（把长短悬殊的 `stdout` 彻底踢出梯度缩放尺度）。

### 4.3 稀疏终局奖励的 $O(H^2)$ 方差爆炸（精确解析证明）

掩码写对了，下一个大坑叫**长程信用分配（Credit Assignment）**。假设一个 Coding Agent 连续调了 $H = 30$ 次工具，只在第 $30$ 轮结束时拿到一个终局总分 $R(\tau)$，然后把这个总分广播给前面全部 $30$ 轮（这正是朴素结果级 GRPO / REINFORCE 的做法）。对接 [优化与强化学习 02 · 策略梯度、重要性采样与控制变量方差缩减](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/02-%E7%AD%96%E7%95%A5%E6%A2%AF%E5%BA%A6%E3%80%81%E9%87%8D%E8%A6%81%E6%80%A7%E9%87%87%E6%A0%B7%E4%B8%8E%E6%8E%A7%E5%88%B6%E5%8F%98%E9%87%8F%E6%96%B9%E5%B7%AE%E7%BC%A9%E5%87%8F/)，我们用一个**零近似的精确解析模型**算清楚方差到底爆了多少倍！

构造一个极简的 $H$ 轮独立子目标基准模型：
- 每轮动作 $a_t \in \{-1, +1\}$ 由对称逻辑策略 $\pi_\theta(a) = \frac{1}{1 + e^{-a\theta}}$ 独立采样，在当前参数 $\theta = 0$ 处 $\pi_0(+1) = \pi_0(-1) = \frac{1}{2}$；
- 对数策略梯度（score）为：
  $$
  g_t = \left.\frac{\partial}{\partial\theta}\log\pi_\theta(a_t)\right|_{\theta=0}
  = \left.\frac{a_t e^{-a_t\theta}}{1 + e^{-a_t\theta}}\right|_{\theta=0}
  = \frac{1}{2}a_t;
  $$
- 每轮产生带噪局部奖励 $r_t = a_t + \varepsilon_t$，其中噪声 $\varepsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$ 与 $a_t$ 独立，终局总回报 $R(\tau) = \sum_{s=1}^H r_s$。

比较两个**完全无偏**的梯度估计量：

1. **局部信用分配估计量** $G_{\text{local}} = \sum_{t=1}^{H} g_t r_t$（每轮只吃自己的局部验证分 $r_t$）：
   因为 $a_t^2 \equiv 1$，直接化简：
   $$
   G_{\text{local}} = \sum_{t=1}^{H} \frac{1}{2} a_t(a_t + \varepsilon_t) = \frac{H}{2} + \frac{1}{2}\sum_{t=1}^{H} a_t \varepsilon_t.
   $$
   立刻读出精确均值与方差（$a_t\varepsilon_t$ 独立零均值、方差 $\mathbb{E}[a_t^2\varepsilon_t^2] = 1$）：
   $$
   \mathbb{E}[G_{\text{local}}] = \frac{H}{2},
   \qquad
   \mathrm{Var}(G_{\text{local}}) = \frac{1}{4}\sum_{t=1}^{H} 1 = \frac{H}{4} = O(H).
   $$
2. **终局稀疏广播估计量** $G_{\text{out}} = \left(\sum_{t=1}^{H} g_t\right) R(\tau) = \left(\sum_{t=1}^{H} g_t\right)\left(\sum_{s=1}^{H} r_s\right)$：
   记 $S_a = \sum_{t=1}^{H} a_t$、$S_\varepsilon = \sum_{s=1}^{H} \varepsilon_s$（两者独立，均值为 $0$，方差均为 $H$）。把乘积拆成两块：
   $$
   G_{\text{out}} = \frac{1}{2} S_a(S_a + S_\varepsilon) = \frac{1}{2} S_a^2 + \frac{1}{2} S_a S_\varepsilon.
   $$
   先核对无偏性：$\mathbb{E}[G_{\text{out}}] = \frac{1}{2}\mathbb{E}[S_a^2] + 0 = \frac{H}{2}$，和 $G_{\text{local}}$ **一模一样**！
   再算精确方差。因为 $\mathbb{E}[S_a^3 S_\varepsilon] = \mathbb{E}[S_a^3]\mathbb{E}[S_\varepsilon] = 0$ 且 $\mathbb{E}[S_a S_\varepsilon] = 0$，两项严格不相关，方差直接相加：
   - 对 $S_a^2$：展开 $S_a^4 = \left(\sum_{t=1}^H a_t\right)^4$，只有全偶次项期望非零——包含 $H$ 个 $a_t^4 = 1$ 和 $\binom{H}{2}\binom{4}{2} = 3H(H-1)$ 个 $a_t^2 a_s^2 = 1$（$t \ne s$），因此 $\mathbb{E}[S_a^4] = H + 3H(H-1) = 3H^2 - 2H$，从而
     $$
     \mathrm{Var}(S_a^2) = \mathbb{E}[S_a^4] - (\mathbb{E}[S_a^2])^2 = (3H^2 - 2H) - H^2 = 2H(H - 1);
     $$
   - 对 $S_a S_\varepsilon$：$\mathrm{Var}(S_a S_\varepsilon) = \mathbb{E}[S_a^2]\mathbb{E}[S_\varepsilon^2] = H^2$。

   把两项合起来：
   $$
   \boxed{
   \mathrm{Var}(G_{\text{out}}) = \frac{1}{4}\cdot 2H(H - 1) + \frac{1}{4}\cdot H^2 = \frac{3}{4}H^2 - \frac{1}{2}H = O(H^2).
   }
   $$

**代入 $H = 30$ 轮手算一下差距：**
- 局部信用分配：$\mathrm{Var}(G_{\text{local}}) = 30 / 4 = \mathbf{7.5}$；
- 终局稀疏广播：$\mathrm{Var}(G_{\text{out}}) = 0.75 \times 900 - 15 = \mathbf{660.0}$！

两者比率为 $\frac{\mathrm{Var}(G_{\text{out}})}{\mathrm{Var}(G_{\text{local}})} = 3H - 2 = \mathbf{88\text{ 倍}}$！换句话说，30 轮工具调用如果只靠终局总分一锅端，你得多花 **$88$ 倍的采样 rollout 算力**，才能换回同样的梯度信噪比——原因极其直观：第 $t$ 轮的动作被迫背上了其他 $29$ 轮所有随机涨落的黑锅（$H(H-1)$ 个交叉噪声项）。

### 4.4 恢复信用分配与沙箱防作弊（Goodhart）上界

怎么把 $O(H^2)$ 的方差压回 $O(H)$，同时防止模型把检查点也给糊弄了？现代 Agentic RL 靠三根钉子同时钉死：

1. **过程检查点与势能塑形（Verifiable Checkpoints & Potential Shaping）**：在关键里程碑挂确定性中间检查（复现脚本先报红、编译通过、核心单测转绿），把终局稀疏分拆成局部可归因信号。如果担心中间加分带偏最优策略，可用经典的 **Ng–Harada–Russell 势能塑形** $F(s_t, s_{t+1}) = \gamma\Phi(s_{t+1}) - \Phi(s_t)$（比如 $\Phi(s)$ 为已通过测试的比例）：伸缩求和保证它**严格不改变最优策略集合**，却能大幅压缩时间信用跨度；
2. **同状态分叉的轮级优势（Step-level GRPO / Tree Rollout）**：从同一个中间历史 $h_t$ 分叉采多条后续轨迹，直接用组内平均回报当状态基线 $\hat{V}(h_t)$、算当前轮的局部优势 $\hat{A}(h_t, a_t) = \hat{Q}(h_t, a_t) - \hat{V}(h_t)$，精准切掉前面 $t - 1$ 轮带来的无关噪声；
3. **沙箱隔离 + KL 正则联合锁死作弊空间（Donsker–Varadhan Goodhart 界）**：
   设评测 Harness 给出的代理奖励 $\tilde{R}(\tau) = R_{\text{true}}(\tau) + \varepsilon(\tau)$，其中漏洞偏差 $\varepsilon(\tau)$ 在参考策略 $\pi_{\text{ref}}$ 下零均值且是 $\sigma_\varepsilon$-亚高斯的（即对任意 $\lambda > 0$，满足 $\mathbb{E}_{\pi_{\text{ref}}}[e^{\lambda\varepsilon}] \le e^{\lambda^2\sigma_\varepsilon^2/2}$）。利用 [优化与强化学习 05](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/05-%E4%BF%A1%E6%81%AF%E5%87%A0%E4%BD%95%E3%80%81f-%E6%95%A3%E5%BA%A6%E4%B8%8E%E4%B8%8A%E4%B8%8B%E6%96%87%E8%92%B8%E9%A6%8F%E6%8A%95%E5%BD%B1/) 里的 **Donsker–Varadhan 变分不等式** $\mathbb{E}_\pi[f] \le D_{\mathrm{KL}}(\pi \| \pi_{\text{ref}}) + \log \mathbb{E}_{\pi_{\text{ref}}}[e^f]$，令 $f = \lambda\varepsilon$：

   $$
   \lambda\,\mathbb{E}_\pi[\varepsilon(\tau)]
   \le D_{\mathrm{KL}}(\pi \| \pi_{\text{ref}}) + \log\mathbb{E}_{\pi_{\text{ref}}}\!\big[e^{\lambda\varepsilon}\big]
   \le D_{\mathrm{KL}}(\pi \| \pi_{\text{ref}}) + \frac{\lambda^2\sigma_\varepsilon^2}{2}.
   $$

   两边除以 $\lambda$ 并取最优 $\lambda^* = \frac{\sqrt{2\,D_{\mathrm{KL}}(\pi\|\pi_{\text{ref}})}}{\sigma_\varepsilon}$，立得**期望作弊增益的精确上界**：

   $$
   \boxed{
   \mathbb{E}_\pi\!\big[\tilde{R}(\tau) - R_{\text{true}}(\tau)\big]
   = \mathbb{E}_\pi[\varepsilon(\tau)]
   \le \sigma_\varepsilon \sqrt{2\, D_{\mathrm{KL}}(\pi \| \pi_{\text{ref}})}.
   }
   $$

盯住右边那个乘积，整套防作弊工程直接一目了然：
- **只靠调大 KL 惩罚 $\beta$ 压低 $D_{\mathrm{KL}}$**：确实能限制过优化，但同时也把模型学真本事的步子捆死了；
- **真正治本的是靠密闭沙箱把 $\sigma_\varepsilon$ 压趋近于 $0$**：把隐藏测试放进只读容器、切断外网出口、防进程注入、严禁写测试目录——只要没有可钻的漏洞（$\sigma_\varepsilon \approx 0$），模型就可以放心大胆地走大步 $D_{\mathrm{KL}}$ 去学真正的长程解题能力。

#### 生产环境多轮智能体 RL 与 Harness 的 3 个静默崩溃模式

1. **Off-by-one 移位掩码 bug（错写成 `loss_mask[:, :-1]`）**：看似只错了一格，实则同时触发两个致命事故——在每个动作结尾把 `<|im_end|>` 的掩码抹成 `0`（模型很快退化成无限复读、永不交权给工具），同时把 `<|tool|>` 观测段的首个 token 掩码误开成 `1`（模型在输出完 `tool_call` 后开始自己续写 `<|tool|>` 伪造返回）。
2. **用全序列长度 `T` 而非 `shift_mask.sum()` 做梯度归一化**：当某条轨迹里一次 `pytest` 报错吐出 $8{,}000$ token、而模型动作总共只有 $400$ token 时，按全序列长度平均会把该轨迹的有效学习率静默缩小 **$20\times$**，导致优化器系统性偏向“少调工具、早早猜答案”的短轨迹。
3. **评测脚本与工作目录共挂载且可写（$\sigma_\varepsilon \gg 0$）**：在多轮 Coding RL 中，只要沙箱允许模型修改 `tests/`、`conftest.py` 或读取环境变量里的基准答案，经过几百步 GRPO 更新模型就会稳定发现“改单测恒返 `True`”或 `sys.exit(0)` 的零成本捷径，代理分飙到 $99\%$ 而真实盲测通过率断崖暴跌。

---

## 5．概念自测题

**题一（局部验证器与静默错误地板）：** 某代码智能体裸跑时的单步致命出错率为 $p = 0.04$。
1. 无局部验证器时，请计算其 $50\%$ 成功率时域 $H_{50}$ 的精确值与一阶近似值 $\ln 2 / p$；
2. 给每一步挂上一个错误检出率 $\beta = 0.85$、最多允许尝试 $K = 2$ 次（首次 + 最多 1 次重试）的局部验证器，请计算有效单步出错率 $p_{\text{eff}}(2)$、新的 $H_{50}$ 以及单步期望尝试次数（并直接用两步决策树验算 $p_{\text{eff}}(2)$）；
3. 如果把最大尝试次数拉到 $K \to \infty$，$H_{50}$ 最高只能到多少步？为什么继续烧算力重试也冲不破这个上限？

**题二（Context Rot 临界长度与子智能体隔离）：** 某注意力头里存有 $m = 5$ 个核心约束 token，查询对齐优势 $\Delta = 7$，无关工具日志 token 的 logit 服从独立同分布 $\mathcal{N}(0, \sigma^2)$（$\sigma = 2$）。
1. 求信号注意力权重跌破 $50\%$ 时的临界干扰长度 $N_{50}$；
2. 如果单智能体连续吞进 $N = 20{,}000$ token 的工具日志，平均场信号权重 $\widehat{W}_{\text{sig}}$ 跌到了多少？此时最大干扰 logit 的上界 $\sigma\sqrt{2\ln N}$ 是多少，是否已经压过真信号 $\Delta = 7$？
3. 如果把排查拆给 $B = 4$ 个相互独立的子智能体，每个子智能体只读自己那份 $5{,}000$ token 日志、只向协调者回报 $150$ token 摘要，协调者的平均场信号权重 $\widehat{W}_{\text{sig}}$ 回升到多少？

**题三（VoI 记忆准入与常驻索引预算）：** 顶层常驻系统提示词索引（Layer 4）的预算上限为 $B = 100$ token，现有 4 条彼此独立的候选记忆笔记：
- $M_1$（生产部署禁区）：$p = 0.05$，$\Delta R = 1200$，$c = 30$ token；
- $M_2$（代码风格偏好）：$p = 0.40$，$\Delta R = 100$，$c = 25$ token；
- $M_3$（历史排障长日志）：$p = 0.10$，$\Delta R = 700$，$c = 70$ token；
- $M_4$（高频命令速查表）：$p = 0.60$，$\Delta R = 120$，$c = 45$ token。

请算出每条记忆的 $\mathrm{VoI}_i$ 与单位 token 性价比 $\mathrm{VoI}_i / c_i$，按预算 $B = 100$ 给出最优常驻组合（选整条）与总收益，并说明没选进常驻索引的 $M_3$ 应该怎么处置。

**题四（离线 Dreaming 的反向 KL 梯度与存储分层）：**
1. 设参数化上下文蒸馏目标为反向 KL 散度 $L(\theta) = D_{\mathrm{KL}}\big(q_\theta(\cdot \mid x) \,\|\, p_{\text{teacher}}(\cdot \mid x, c_{\text{raw}})\big)$。请写出 $\nabla_\theta L(\theta)$ 的完整推导过程，并明确指出哪一步用到了概率归一化条件 $\sum_y q_\theta(y \mid x) = 1$；
2. 某工程团队想让内部 Coding Agent 记住两类知识：（a）本周临时冻结发布的微服务清单与值班审批人；（b）团队长期通用的并发锁排查方法论。哪一类该留在非参数 Dreaming（Wiki / 索引），哪一类适合做参数化上下文蒸馏？给出基于本节对比维度的理由。

**题五（多轮 Agentic RL 的三大防线）：**
1. 某工程师实现多轮工具调用 GRPO 时，忘了给工具返回的 `stdout` token 加上 `loss_mask = 0`。请从轨迹似然 $P_\theta(\tau)$ 分解说明这违背了哪条数学推导，并分别描述在正优势（$\hat{A} > 0$）和负优势（$\hat{A} < 0$）轨迹上会导致什么畸形行为；
2. 沿用正文 4.3 节的 $H$ 轮线性基准模型（每步 $a_t \in \{-1, +1\}$ 等概率，$g_t = \frac{1}{2}a_t$，$r_t = a_t + \varepsilon_t$，$\varepsilon_t \sim \mathcal{N}(0, 1)$），如果把任务长度从 $H = 10$ 轮拉长到 $H = 40$ 轮，终局稀疏广播估计量 $G_{\text{out}}$ 的方差会放大多少倍？局部信用分配估计量 $G_{\text{local}}$ 的方差只放大多少倍？
3. 某智能体在未完全隔离的沙箱里做 RL，代理奖励漏洞偏差 $\varepsilon$ 在参考策略下满足 $\sigma_\varepsilon = 0.25$ 亚高斯。若一次 RL 更新导致 $D_{\mathrm{KL}}(\pi \| \pi_{\text{ref}}) = 2.0\text{ nats}$，请用 Donsker–Varadhan 上界算出期望作弊增益 $\mathbb{E}_\pi[\varepsilon]$ 最高可达多少，并指出在工程上该如何从源头压缩这一上界。

### 参考答案与解题过程

#### 题一解答

1. **裸跑 $H_{50}$**：
   - 精确值：$H_{50} = \frac{\ln 2}{-\ln(1 - 0.04)} = \frac{0.69315}{-\ln(0.96)} = \frac{0.69315}{0.040822} \approx \mathbf{16.98\text{ 步}}$；
   - 一阶近似：$\frac{\ln 2}{0.04} \approx \mathbf{17.33\text{ 步}}$（比精确值略高约 $2\%$）。
2. **加上 $\beta = 0.85, K = 2$ 局部验证器**：
   先算 $p\beta = 0.04 \times 0.85 = 0.034$，$p(1 - \beta) = 0.04 \times 0.15 = 0.006$。
   - 公式法：
     $$
     p_{\text{eff}}(2) = \frac{0.006 + 0.96 \times 0.034^2}{1 - 0.034} = \frac{0.006 + 0.00110976}{0.966} = \frac{0.00710976}{0.966} = \mathbf{0.00736}.
     $$
   - 两步决策树直算验算：第 1 次就静默出错的概率为 $p(1-\beta) = 0.006$；第 1 次被抓包（$0.034$）且第 2 次依然做错（不管漏检还是再被抓包，额度都耗尽了，概率 $p = 0.04$）的概率为 $0.034 \times 0.04 = 0.00136$；两者相加 $0.006 + 0.00136 = \mathbf{0.00736}$，精确一致！
   - 新的 $50\%$ 时域：$H_{50}(2) = \frac{\ln 2}{-\ln(1 - 0.00736)} \approx \mathbf{93.83\text{ 步}}$（较裸跑提升约 $5.5$ 倍）。
   - 单步期望尝试次数：$\frac{1 - 0.034^2}{1 - 0.034} = 1 + 0.034 = \mathbf{1.034\text{ 次}}$（额外算力仅 $+3.4\%$）。
3. **$K \to \infty$ 的极限**：
   $$
   p_{\text{eff}}(\infty) = \frac{p(1 - \beta)}{1 - p\beta} = \frac{0.006}{0.966} \approx 0.006211
   \implies
   H_{50}(\infty) = \frac{\ln 2}{-\ln(1 - 0.006211)} \approx \mathbf{111.25\text{ 步}}.
   $$
   再怎么加大重试次数都冲不破 $111.3$ 步，因为有 $1 - \beta = 15\%$ 的错误属于验证器盲区（静默错误），它们根本不会触发重试，只能通过提升验证器覆盖率 $\beta$ 或压低模型裸错率 $p$ 来突破。

#### 题二解答

1. **临界干扰长度 $N_{50}$**：
   $$
   N_{50} = m \exp\!\left(\Delta - \frac{\sigma^2}{2}\right) = 5 \times \exp\!\left(7 - \frac{4}{2}\right) = 5 e^5 \approx 5 \times 148.413 \approx \mathbf{742\text{ token}}.
   $$
2. **$N = 20{,}000$ 时的 Context Rot**：
   - 平均场信号权重：
     $$
     \widehat{W}_{\text{sig}}(20{,}000) = \frac{1}{1 + \frac{20{,}000}{742.07}} = \frac{1}{1 + 26.95} \approx \mathbf{3.58\%}.
     $$
   - 最大干扰 logit 上界：
     $$
     \sigma\sqrt{2\ln(20{,}000)} = 2\sqrt{2 \times 9.9035} \approx 2 \times 4.4505 \approx \mathbf{8.90}.
     $$
     $8.90 > \Delta = 7$，极端伪匹配噪声的嗓门已经明显压过真信号。
3. **拆给 $B = 4$ 个隔离上下文的子智能体后**：
   每个子智能体本地只面对 $5{,}000$ token（局部权重回升到 $\frac{1}{1 + 5000/742.07} \approx 12.9\%$），而协调者只看到 $N_{\text{coord}} = 4 \times 150 = 600$ token 的汇总摘要：
   $$
   \widehat{W}_{\text{sig}}(600) = \frac{1}{1 + \frac{600}{742.07}} = \frac{1}{1 + 0.8085} \approx \mathbf{55.3\%}.
   $$
   协调者核心指令的注意力权重从 $3.58\%$ 一口气回升到 $55.3\%$，放大了超过 $15$ 倍。

#### 题三解答

逐条计算 $\mathrm{VoI}_i = p_i\Delta R_i$ 与单位 token 性价比 $\mathrm{VoI}_i / c_i$：
- $M_1$（生产禁区）：$\mathrm{VoI}_1 = 0.05 \times 1200 = 60.0$，$c_1 = 30$，性价比 $60.0 / 30 = \mathbf{2.00}$；
- $M_2$（风格偏好）：$\mathrm{VoI}_2 = 0.40 \times 100 = 40.0$，$c_2 = 25$，性价比 $40.0 / 25 = \mathbf{1.60}$；
- $M_3$（排障长日志）：$\mathrm{VoI}_3 = 0.10 \times 700 = 70.0$，$c_3 = 70$，性价比 $70.0 / 70 = \mathbf{1.00}$；
- $M_4$（高频速查表）：$\mathrm{VoI}_4 = 0.60 \times 120 = 72.0$，$c_4 = 45$，性价比 $72.0 / 45 = \mathbf{1.60}$。

按性价比从高到低排为 $M_1\,(2.00) > M_4\,(1.60) = M_2\,(1.60) > M_3\,(1.00)$。在预算 $B = 100$ 下选入 **$M_1 + M_2 + M_4$**：
- 总占用长度：$30 + 25 + 45 = \mathbf{100\text{ token}}$（刚好填满）；
- 总信息价值：$60 + 40 + 72 = \mathbf{172.0}$（对比：若错误选入裸 VoI 排第二的 $M_3$ 再配 $M_1$，总收益只有 $70 + 60 = 130.0$）。

**对 $M_3$ 的处置**：不要直接删掉，而是留在 Layer 2/3 的按需检索库里（或者通过 Dreaming 把 $70$ token 长日志提纯成 $10$ token 的检索索引指针），仅当未来遇到同类型报错时再按需拉取，既保住大部分排障收益，又不污染常驻上下文。

#### 题四解答

1. **反向 KL 梯度推导**：
   将 $L(\theta) = \sum_y q_\theta(y \mid x) \log \frac{q_\theta(y \mid x)}{p_{\text{teacher}}(y \mid x, c_{\text{raw}})}$ 对 $\theta$ 求导：
   $$
   \begin{aligned}
   \nabla_\theta L(\theta)
   &= \sum_y \big[\nabla_\theta q_\theta(y \mid x)\big] \log\frac{q_\theta(y \mid x)}{p_{\text{teacher}}(y \mid x, c_{\text{raw}})}
   + \sum_y q_\theta(y \mid x)\,\nabla_\theta \log q_\theta(y \mid x) \\
   &= \sum_y q_\theta(y \mid x)\,\nabla_\theta \log q_\theta(y \mid x)\,\log\frac{q_\theta(y \mid x)}{p_{\text{teacher}}(y \mid x, c_{\text{raw}})}
   + \sum_y \nabla_\theta q_\theta(y \mid x).
   \end{aligned}
   $$
   对第二项交换求和与求导，并利用概率归一化条件 $\sum_y q_\theta(y \mid x) \equiv 1$：
   $$
   \sum_y \nabla_\theta q_\theta(y \mid x) = \nabla_\theta \left(\sum_y q_\theta(y \mid x)\right) = \nabla_\theta(1) = 0.
   $$
   因此常数项精准消去，最终得到：
   $$
   \nabla_\theta L(\theta) = \mathbb{E}_{y \sim q_\theta(\cdot \mid x)}\!\left[\nabla_\theta \log q_\theta(y \mid x)\,\log\frac{q_\theta(y \mid x)}{p_{\text{teacher}}(y \mid x, c_{\text{raw}})}\right].
   $$
2. **存储分层选型**：
   - **（a）本周临时冻结清单与值班审批人 $\to$ 放非参数 Dreaming（Wiki / 常驻索引）**：这类事实生命周期短、下周就要作废；放进文件里可以零延迟修改或删除，不会在过期后变成难以擦除的权重幻觉；
   - **（b）团队长期通用的并发锁排查方法论 $\to$ 适合参数化上下文蒸馏（更新权重）**：它是跨项目反复用到的稳定程序性技能，蒸馏进权重后推理期零额外上下文开销（不消耗 Context Rot 预算），且能作为直觉自然泛化到新仓库。

#### 题五解答

1. **忘记对 `stdout` 设 `loss_mask = 0` 的错误本质**：
   在轨迹生成概率 $P_\theta(\tau) = p(x)\prod_{t=1}^H \pi_\theta(a_t \mid h_t)\,P_{\text{env}}(o_t \mid h_t, a_t)$ 中，环境观测 $o_t$ 由外部工具动力学 $P_{\text{env}}$ 决定，与模型参数 $\theta$ 无关，因此 $\nabla_\theta \log P_{\text{env}}(o_t \mid h_t, a_t) \equiv 0$。若不 mask 掉 $o_t$，策略梯度就错误地拿模型对观测的预测概率 $\pi_\theta(o_t \mid h_t, a_t)$ 充当动作梯度：
   - 在正优势（$\hat{A} > 0$）轨迹上，优化器会拉高模型生成“成功工具输出”的概率，诱使模型自己伪造 `tests passed` 日志；
   - 在负优势（$\hat{A} < 0$）轨迹上，优化器会压低真实报错输出的似然，破坏模型理解和预期真实错误的能力。
2. **$H = 10 \to H = 40$ 的方差放大倍数**：
   代入 4.3 节的精确方差公式 $\mathrm{Var}(G_{\text{out}}) = \frac{3}{4}H^2 - \frac{1}{2}H$ 与 $\mathrm{Var}(G_{\text{local}}) = \frac{1}{4}H$：
   - 终局稀疏广播：
     - $H = 10$ 时：$\mathrm{Var}(G_{\text{out}}) = 0.75 \times 100 - 5 = 70.0$；
     - $H = 40$ 时：$\mathrm{Var}(G_{\text{out}}) = 0.75 \times 1600 - 20 = 1180.0$；
     - 放大倍数：$1180.0 / 70.0 \approx \mathbf{16.86\text{ 倍}}$（超二次方逼近 $4^2 = 16$ 倍，甚至因线性负项在短时域占比更大而略高于 $16$ 倍）。
   - 局部信用分配：
     - $H = 10$ 时：$\mathrm{Var}(G_{\text{local}}) = 2.5$；
     - $H = 40$ 时：$\mathrm{Var}(G_{\text{local}}) = 10.0$；
     - 放大倍数：$10.0 / 2.5 = \mathbf{4.00\text{ 倍}}$（严格线性增长）。
3. **Donsker–Varadhan 防作弊上界**：
   直接代入 $\sigma_\varepsilon = 0.25$ 与 $D_{\mathrm{KL}}(\pi \| \pi_{\text{ref}}) = 2.0$：
   $$
   \mathbb{E}_\pi[\varepsilon] \le \sigma_\varepsilon \sqrt{2\, D_{\mathrm{KL}}(\pi \| \pi_{\text{ref}})} = 0.25 \times \sqrt{2 \times 2.0} = 0.25 \times 2 = \mathbf{0.50}.
   $$
   如果任务总满分才 $1.0$，光靠钻沙箱漏洞就能白嫖高达 $0.50$ 的虚假增益！工程上不能只靠把 KL 惩罚拉满来扼杀学习，而应把隐藏评测集移出模型可访问文件系统、使用只读挂载与无外网隔离沙箱，从根源把漏洞尺度 $\sigma_\varepsilon$ 压趋近于 $0$。

---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [← 上一章](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/04-%E5%89%8D%E6%B2%BF%E6%8E%A8%E7%90%86%E3%80%81RLVR-%E4%B8%8E%E6%B5%8B%E8%AF%95%E6%97%B6%E7%AE%97%E5%8A%9B%E6%89%A9%E5%B1%95/) · [下一章 →](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/06-%E9%80%92%E5%BD%92%E8%87%AA%E6%88%91%E6%94%B9%E8%BF%9B%EF%BC%88RSI%EF%BC%89%E3%80%81%E8%87%AA%E5%8D%9A%E5%BC%88%E4%B8%8E%E5%8D%8F%E5%90%8C%E8%BF%9B%E5%8C%96%E7%B3%BB%E7%BB%9F/)
