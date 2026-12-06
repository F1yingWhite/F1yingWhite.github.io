---
title: 前沿深度学习 04｜前沿推理、RLVR 与测试时算力扩展
published: 2026-12-05
description: 拆解推理大模型的核心数学机制：GRPO / DAPO / Dr. GRPO 的长度与难度偏差反例、RLVR 熵坍缩的协方差恒等式与 Pass@1 vs Pass@k 权衡、Best-of-N 的 KL 成本与 Goodhart 过优化，以及并行与串行测试时算力的最优分配。
image: ""
tags:
  - 深度学习
  - 前沿AI
  - RLVR
  - 测试时算力
category: 深度学习
draft: false
slug: 前沿深度学习/04-前沿推理、RLVR-与测试时算力扩展
lang: zh_CN
---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [← 上一章](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/03-%E5%89%8D%E6%B2%BF%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%9E%B6%E6%9E%84%E3%80%81%E7%A8%80%E7%96%8F-MoE-%E4%B8%8E%E9%AB%98%E6%95%88%E6%B3%A8%E6%84%8F%E5%8A%9B%E7%B3%BB%E7%BB%9F/) · [下一章 →](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/05-%E6%99%BA%E8%83%BD%E4%BD%93%E7%B3%BB%E7%BB%9F%E3%80%81Harness-%E5%B7%A5%E7%A8%8B%E4%B8%8E%E4%B8%8A%E4%B8%8B%E6%96%87%E5%8A%A8%E5%8A%9B%E5%AD%A6/)

## 同一个模型、同一道题，为什么换种“算账方式”推理能力翻倍？

假设你手里有一个 32B 基座模型，正在用数学竞赛题做 **RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习）**——答案对给 $1$ 分，不对给 $0$ 分。你照着论文把原版 **GRPO** 跑了 200 步，很快就会撞上三个诡异现象：

1. **越做错越啰嗦**：模型做对的题思维链（CoT）长度稳在 800 token 左右，可一旦遇到做不出的难题，输出一路狂飙到 4000 token，在草稿纸里原地兜圈子；
2. **`Pass@1` 暴涨，`Pass@64` 反跌**：只抽 1 次的准确率从 $15\%$ 飙升到 $41\%$，可抽 64 次只要对一次的覆盖率反而从 $93\%$ 掉到了 $67\%$——模型变果断了，但也变窄了；
3. **推理预算怎么花全看题型**：上线后每道题给你固定 $16{,}000$ token 的测试时算力预算。遇到中等题，把预算切成 16 条 1000-token 短链并行投票或 Best-of-16，准确率冲到 $99\%$；换成多步压轴题，同样切 16 条短链准确率只有 $7.7\%$，不如把预算全压成 1 条长链慢慢推演。

这三件事背后没有任何玄学“涌现”，全是硬碰硬的数学机制：**无 Critic 群体梯度的归一化偏差**、**策略更新的熵变协方差恒等式**、**Best-of-$N$ 的极值 KL 成本与 Goodhart 过优化**，以及**固定预算下串并行探索的信息率分配**。

这一章不跳步，拿出纸笔就能把四块拼图从头推到底。

---

## 1．RLVR 与无 Critic 群体强化学习：GRPO → DAPO → Dr. GRPO

在传统的 PPO 里，每条轨迹都要配一个和策略网络一样庞大的 Critic（价值网络 $V_\psi$）来算优势函数（详见 [优化与强化学习 02 · 策略梯度、重要性采样与控制变量方差缩减](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/02-%E7%AD%96%E7%95%A5%E6%A2%AF%E5%BA%A6%E3%80%81%E9%87%8D%E8%A6%81%E6%80%A7%E9%87%87%E6%A0%B7%E4%B8%8E%E6%8E%A7%E5%88%B6%E5%8F%98%E9%87%8F%E6%96%B9%E5%B7%AE%E7%BC%A9%E5%87%8F/)）。到了长思维链推理（动辄 8k–32k token）场景，Critic 立刻卡死：
- 显存直接翻倍，训练吞吐腰斩；
- 只有在最后一个 token 吐出答案时才有规则验证器给出 $r \in \{0, 1\}$，让 Critic 在第 3000 个草稿 token 上精确预测几千步后最终答不答得对，噪声大到几乎没法学。

### 原版 GRPO 目标函数与组内相对优势

DeepSeekMath 与 DeepSeek-R1 采用的 **GRPO（Group Relative Policy Optimization）** 干脆扔掉 Critic：对同一道题 $q$，用旧策略 $\pi_{\theta_{\text{old}}}(\cdot \mid q)$ 一口气并行采一组 $G$ 条完整回答 $\{o_1, o_2, \dots, o_G\}$，验证器打分得到 $r_1, \dots, r_G \in \{0, 1\}$。直接用组内均值 $\bar{r} = \frac{1}{G}\sum_{i=1}^G r_i$ 当基线、组内标准差 $\sigma_r = \sqrt{\frac{1}{G}\sum_{i=1}^G (r_i - \bar{r})^2}$ 做标准化，构造组内相对优势，并广播给第 $i$ 条回答里的每一个 token $t \in \{1, \dots, |o_i|\}$：

$$
\boxed{
\hat{A}_{i,t} = \hat{A}_i = \frac{r_i - \bar{r}}{\sigma_r}.
}
$$

定义每个 token 位置上的重要性采样比值 $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$，再接上 PPO 截断和在 [优化与强化学习 01 · Bregman 散度、镜像下降与 KL 正则策略优化](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/) 里推导过的 Schulman `k3` 无偏非负 KL 估计量 $\hat{D}_{k3}(u) = u - 1 - \log u$，就得到原版 GRPO 的目标函数：

$$
\boxed{
\mathcal{J}_{\mathrm{GRPO}}(\theta)
= \mathbb{E}_{q,\, \{o_i\}_{i=1}^G \sim \pi_{\text{old}}}\!\left[
\frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|}
\left(
\min\!\Big(\rho_{i,t}\hat{A}_i,\; \mathrm{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\Big)
- \beta\,\hat{D}_{k3}\!\left(\frac{\pi_{\text{ref}}(o_{i,t}\mid q, o_{i,<t})}{\pi_\theta(o_{i,t}\mid q, o_{i,<t})}\right)
\right)
\right].
}
$$

#### 零跳步证明：Schulman `k3` 的非负无偏性，以及现代 RLVR 为何把 $\beta_{\mathrm{KL}}$ 设为 $0$

先补齐式里 KL 估计量的代数底座。记单步似然比 $u = \frac{\pi_{\text{ref}}(a \mid s)}{\pi_\theta(a \mid s)} > 0$，令 $\delta = \log u$：
1. **严格非负性**：由指数函数凸性（在原点处的切线不等式），对一切 $\delta \in \mathbb{R}$ 恒有 $e^\delta \ge 1 + \delta$（当且仅当 $\delta = 0 \iff u = 1$ 取等），因此
   $$
   \hat{D}_{k3}(u) = u - 1 - \log u = e^\delta - 1 - \delta \ge 0
   $$
   在**每一个单样本**上都非负；而朴素的 `k1` 估计量 $\hat{D}_{k1}(u) = -\log u = -\delta$ 在 $\pi_\theta(a\mid s) < \pi_{\text{ref}}(a\mid s)$ 时会直接变成负数。
2. **严格无偏与控制变量降方差**：只要 $\operatorname{supp}(\pi_{\text{ref}}) \subseteq \operatorname{supp}(\pi_\theta)$（有限 logits 的 softmax 策略自动满足），就有
   $$
   \mathbb{E}_{a \sim \pi_\theta}[u] = \sum_a \pi_\theta(a)\frac{\pi_{\text{ref}}(a)}{\pi_\theta(a)} = \sum_a \pi_{\text{ref}}(a) = 1 \implies \mathbb{E}_{a \sim \pi_\theta}[u - 1] = 0.
   $$
   于是 $u - 1$ 恰好是一个**零均值控制变量**，既保证了 $\mathbb{E}_{\pi_\theta}[\hat{D}_{k3}(u)] = \mathbb{E}_{\pi_\theta}[-\log u] = D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 严格无偏，又在 $\delta \approx 0$ 处把 `k1` 的一阶线性噪声 $-\delta$ 精确抵消，只剩二阶项 $\hat{D}_{k3}(u) = \frac{1}{2}\delta^2 + \frac{1}{6}\delta^3 + \cdots$。
   **手算验算**：设二元词表上 $\pi_\theta = (0.6, 0.4)$、$\pi_{\text{ref}} = (0.5, 0.5)$，真实 $D_{\mathrm{KL}} = 0.020136$，比值 $u = (5/6,\, 5/4)$。`k1` 的两个样本值是 $+0.1823$ 和 $-0.2231$（剧烈震荡且出现负值），方差 $\mathrm{Var}(k_1) = 0.039456$；`k3` 的两个样本值是 $+0.0157$ 和 $+0.0269$（严格为正），均值同为 $0.020136$，但方差暴跌到 $\mathrm{Var}(k_3) = 0.000030$——**单步方差缩减了 $1310$ 倍**！（附带一个微妙的梯度细节：GRPO 直接把 $\hat{D}_{k3}(\pi_{\text{ref}}/\pi_\theta)$ 放进损失对 $\log\pi_\theta$ 求导得 $\frac{\partial \hat{D}_{k3}}{\partial \log\pi_\theta} = 1 - u$，它在 $a \sim \pi_\theta$ 下的期望 $\mathbb{E}_{\pi_\theta}[(1 - \frac{\pi_{\text{ref}}}{\pi_\theta})\nabla_\theta \log\pi_\theta] = \nabla_\theta D_{\mathrm{KL}}(\pi_{\text{ref}} \| \pi_\theta)$ 实际上指向**前向 KL（mode-covering）**的梯度方向，而非反向 KL。）
3. **为什么 2025–2026 的现代 RLVR（DAPO / Dr. GRPO / Open-Reasoner-Zero）普遍设置 $\beta_{\mathrm{KL}} = 0$？**
   - **长思维链需要大幅分布偏移**：基座或 SFT 模型原本的回答长度往往只有几百 token，且缺乏自我验算、回溯与分情况讨论等长 CoT 句法模式。要让策略自发长出 8k–32k token 的深度推理，整条轨迹相对 $\pi_{\text{ref}}$ 的 KL 偏移常超过 $10\text{–}30$ nats；保留 $\beta_{\mathrm{KL}} > 0$ 等于拴了一根强力橡皮筋，每一步都在把模型拽回短平快的旧习惯。
   - **可验证奖励的 Goodhart 噪声极低**：与容易被钻空子的神经网络 RM（第 3 节）不同，数学/代码/形式化证明验证器的代理误差 $\beta_{\text{Goodhart}} \approx 0$，无需靠强 KL 锚定来防 Reward Hacking，单靠 PPO 截断区间（`eps_low, eps_high`）就足以约束单步更新信赖域。
   - **立竿见影的系统收益**：令 $\beta_{\mathrm{KL}} = 0$ 后，训练进程可以直接把冻结的参考模型 $\pi_{\text{ref}}$ 从 GPU HBM 里彻底卸掉，并省去每步 rollout 上一整次前向计算（在标准 GRPO 更新阶段节省约 $20\text{–}25\%$ 显存和约 $1/3$ 前向算力）。

这套公式看着干净利落，可里面悄悄埋着**两颗极其隐蔽的数学暗雷**：一个在 $\frac{1}{|o_i|}$，一个在 $\frac{1}{\sigma_r}$。我们用两个手算反例直接把它们炸出来。

### 数值反例 A：回答长度偏差（Response-Length Bias）

看原版 GRPO 里的外层平均 $\frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|}$。站在刚采样完的同策略起点 $\pi_\theta = \pi_{\theta_{\text{old}}}$ 上（此时 $\rho_{i,t} = 1$、没触发裁剪，先看策略梯度项 $\beta = 0$），因为 $\nabla_\theta \rho_{i,t}\big|_{\theta=\theta_{\text{old}}} = \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})$，第 $i$ 条回答里**单个 token** 拿到的梯度权重是：

$$
w^{\mathrm{GRPO}}_{i,t} = \frac{\hat{A}_i}{G \cdot |o_i|}.
$$

**手算一组数字：** 设组大小 $G = 4$，四条回答的验证奖励为 $r = (1, 1, 0, 0)$，于是 $\bar{r} = 0.5$，$\sigma_r = 0.5$，四条回答的优势正好是 $\hat{A} = (+1, +1, -1, -1)$。但它们的长度差了 10 倍：
- $o_1$（答对、短链）：$|o_1| = 100$，单 token 梯度权重 $= \frac{+1}{4 \times 100} = \mathbf{+0.002500}$；
- $o_2$（答对、长链）：$|o_2| = 1000$，单 token 梯度权重 $= \frac{+1}{4 \times 1000} = \mathbf{+0.000250}$（被稀释成 1/10）；
- $o_3$（答错、短链）：$|o_3| = 100$，单 token 梯度权重 $= \frac{-1}{4 \times 100} = \mathbf{-0.002500}$；
- $o_4$（答错、长链）：$|o_4| = 1000$，单 token 梯度权重 $= \frac{-1}{4 \times 1000} = \mathbf{-0.000250}$（**惩罚也被稀释成了 1/10！**）。

把这四个数摆在一起，优化器实际在教模型什么，一眼看穿：
- **做对时（$\hat{A} > 0$）**：短回答每个 token 吃到的正激励是长回答的 10 倍，鼓励“做对就赶紧收尾”；
- **做错时（$\hat{A} < 0$）**：长错解每个 token 挨的巴掌只有短错解的 $1/10$！于是模型一遇到拿不准的难题，就会自然演化出一种**“拉长废话摊薄负梯度”的偷懒策略**——开篇提到的“越做错越啰嗦”，根源就在这个 $\frac{1}{|o_i|}$！

从策略梯度定理（[优化与强化学习 02](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/02-%E7%AD%96%E7%95%A5%E6%A2%AF%E5%BA%A6%E3%80%81%E9%87%8D%E8%A6%81%E6%80%A7%E9%87%87%E6%A0%B7%E4%B8%8E%E6%8E%A7%E5%88%B6%E5%8F%98%E9%87%8F%E6%96%B9%E5%B7%AE%E7%BC%A9%E5%87%8F/)）反过来核验更清楚：整条轨迹的对数概率梯度是 $\nabla_\theta \log \pi_\theta(o_i \mid q) = \sum_{t=1}^{|o_i|} \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})$，**前面本来就不该有依赖随机变量 $|o_i|$ 的 $\frac{1}{|o_i|}$ 因子**！强行除以 $|o_i|$ 等于给不同长度的轨迹人为乘上了不均等的权重，直接破坏了期望回报梯度的无偏性。

2025 年以来工业界给出两条极干净的解法：
1. **DAPO（Token-Level Policy Gradient Loss）**：把两层平均合并成对组内**所有 token 总数**求平均：
   $$
   \frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|}(\cdots)
   \;\longrightarrow\;
   \frac{1}{\sum_{i=1}^G |o_i|}\sum_{i=1}^G \sum_{t=1}^{|o_i|}(\cdots).
   $$
   代入刚才那组数（总 token 数 $100+1000+100+1000 = 2200$），无论长短，每个 token 的梯度权重大小一律是 $\frac{1}{2200} \approx \mathbf{0.000455}$——长错解里的 1000 个废话 token 每个都老老实实挨满惩罚，彻底堵死“写废话逃罚”的漏洞。
2. **Dr. GRPO（Constant-Length Normalization）**：更进一步，连随机分母 $\sum_i |o_i|$ 都不要，直接除以一个固定超参 $L_{\max}$（最大生成预算，如 $L_{\max} = 2000$）：
   $$
   \frac{1}{G \cdot L_{\max}} \sum_{i=1}^G \sum_{t=1}^{|o_i|} (\cdots).
   $$
   因为 $L_{\max}$ 是与采样无关的常数，这一项在期望上**严格无偏地指向真实序列回报梯度** $\frac{1}{L_{\max}}\nabla_\theta \mathbb{E}[r(o)]$！

### 数值反例 B：题目难度偏差（Question-Difficulty Bias）与动态采样、Clip-Higher

拆完 $\frac{1}{|o_i|}$，再把放大镜挪到第二个暗雷：优势分母里的组内标准差 $\sigma_r$。

对一道通过率为 $p = \mathbb{P}_{\pi_{\text{old}}}(r = 1 \mid q) \in (0, 1)$ 的二值验证题，$r \sim \mathrm{Bernoulli}(p)$，其真实标准差为 $\sigma(p) = \sqrt{p(1-p)}$。真实期望通过率的策略梯度是：

$$
\nabla_\theta p(\theta) = \mathbb{E}_{o \sim \pi_\theta}\!\big[(r(o) - p)\,\nabla_\theta \log \pi_\theta(o \mid q)\big].
$$

可原版 GRPO 把每一项 $(r_i - \bar{r})$ 都除以了组内标准差 $\sigma_r$。在组大小 $G$ 较大时，$\bar{r} \to p$、$\sigma_r \to \sqrt{p(1-p)}$，于是每道题的真实梯度被偷偷乘上了一个依赖难度的权重因子：

$$
\boxed{
\nabla_\theta \mathcal{J}_{\mathrm{GRPO}}(q) \propto w(p)\,\nabla_\theta p(\theta),
\qquad
w(p) = \frac{1}{\sqrt{p(1-p)}}.
}
$$

**手算三类题的隐含权重：**
- **中等题（$p = 0.50$，信息量最大）**：$\sigma = \sqrt{0.25} = 0.5000$，梯度权重 $w(0.50) = \mathbf{2.000}$；
- **极简题（$p = 0.95$）或极难题（$p = 0.05$）**：$\sigma = \sqrt{0.95 \times 0.05} = \sqrt{0.0475} \approx 0.2179$，梯度权重 $w = \frac{1}{0.2179} \approx \mathbf{4.588}$——比中等题高出 **$2.29$ 倍**！
- **更极端的题（$p = 0.99$ 或 $p = 0.01$）**：$\sigma \approx 0.0995$，梯度权重暴涨到 $\mathbf{10.05}$——是中等题的 **$5.03$ 倍**！

落到有限采样组（比如 $G = 16$）里更刺眼：如果一道难题 16 次里只蒙对 1 次（$\hat{p} = 1/16$，$\hat{\sigma} = \frac{\sqrt{15}}{16} \approx 0.2421$），那唯一一条答对的轨迹优势直接飙到 $\hat{A}_+ = \frac{15/16}{\sqrt{15}/16} = \sqrt{15} \approx \mathbf{+3.873}$（而在 8 对 8 错的中等题里每条胜者轨迹优势只有 $+1.000$）。结果是：模型被极简题上的偶发手滑和极难题上的偶发蒙对拽着剧烈震荡，反倒轻视了最该发力的 $p \approx 0.5$ 中等题！

除此之外，原版 GRPO 还有两个工程痛点，正好和 **Dr. GRPO**、**DAPO** 的其余核心改动一一对应：

| 痛点 | 数学成因 | 代表方案与修法 |
| :--- | :--- | :--- |
| 题目难度权重畸变 | 除以 $\sigma_r = \sqrt{p(1-p)}$ 放大 $p \to 0, 1$ 的题目梯度 | **Dr. GRPO**：直接去掉 $\sigma_r$，采用无偏去中心优势 $\hat{A}_i = r_i - \bar{r}$ |
| 全对 / 全错组梯度归零 | 当 $r_1 = \dots = r_G$ 时，$r_i - \bar{r} \equiv 0$，整组算力白烧且有效 batch 缩水 | **DAPO Dynamic Sampling**：在线过滤掉 $\sum_i r_i = 0$ 或 $G$ 的题，继续补采直到凑满有效梯度 batch |
| 低概率探索 token 被截断窒息 | 对称裁剪 $\varepsilon = 0.2$ 下，高概率 token（$\pi_{\text{old}} = 0.80$）可一步涨到 $0.96$（$+0.16$）；而低概率反思词（如 `"Wait,"`，$\pi_{\text{old}} = 0.01$）最多只准涨到 $0.012$（$+0.002$） | **DAPO Clip-Higher**：放宽上界 $\varepsilon_{\text{high}} > \varepsilon_{\text{low}}$（如 $\varepsilon_{\text{low}} = 0.20, \varepsilon_{\text{high}} = 0.28$），给稀有探索 token 留出生长通道 |
| 超长截断注入伪负样本噪声 | 触顶 `max_new_tokens` 被强行截断的合理推演被粗暴判 $r=0$，污染推理步骤的梯度 | **DAPO Overlong Filtering & Soft Shaping**：屏蔽截断轨迹的损失掩码，并对缓冲带内轨迹施加连续软长度惩罚 |

#### DAPO 超长奖励塑形（Overlong Reward Shaping）与截断掩码

长思维链训练里最容易踩的工程暗坑，是如何处置触顶最大长度 $L_{\max}$（未输出 `<eos>` 即被推理引擎强行截断）的 rollout。如果粗暴给所有截断样本贴上 $r = 0$，一条前 1990 token 推导严丝合缝、只差最后一行写答案的优质轨迹，就会被当成彻头彻尾的错误样本施加负梯度——这种**伪负样本噪声（False-Negative Reward Noise）**会迅速把模型的深思能力打残，表现为长度与准确率同步雪崩。

DAPO（Yu et al., 2025）用两招协同解开这个死结：
1. **Overlong Filtering（截断掩码）**：直接将触顶截断轨迹的 `response_mask` 置零，不让它参与策略梯度更新，也避免它污染组内均值与方差统计；
2. **Soft Overlong Punishment（连续软长度惩罚）**：在 $[L_{\max} - L_{\text{cache}},\, L_{\max}]$ 之间划出一段宽 $L_{\text{cache}}$ 的缓冲带（如 $L_{\max} = 20480, L_{\text{cache}} = 4096$），给贴近上限的回答叠加平滑递减的长度塑造项：
   $$
   \boxed{
   R_{\text{length}}(y) = \begin{cases}
   0, & |y| \le L_{\max} - L_{\text{cache}}, \\
   \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max}, \\
   -1, & |y| > L_{\max}.
   \end{cases}
   }
   $$
   这样模型在真正撞墙之前就能收到平滑的收尾梯度，学会在 $L_{\max} - L_{\text{cache}}$ 之前干净利落地总结答案，而不必用悬崖式 $r = 0$ 惩罚去误伤推理过程。

### 8-Rollout 数值基准表：Vanilla GRPO vs DAPO vs Dr. GRPO

把上面全部机制放到同一道题的 $G = 8$ 组真实 rollout 里硬算一遍。设最大生成上限 $L_{\max} = 2000$，DAPO 缓冲带 $L_{\text{cache}} = 400$（软惩罚区间 $[1600, 2000]$）。8 条轨迹包含短/中/长正确、1 条落入缓冲带的擦边长正确 $o_4$（$|o_4| = 1700 \implies R_{\text{length}} = -0.25$，塑形后 $r_4^{\text{DAPO}} = 0.75$）、短/中/长错误，以及 1 条触顶截断轨迹 $o_8$（$|o_8| = 2000$，无 `<eos>`）。

在同策略起点（$\rho_{i,t} = 1$、$\beta_{\mathrm{KL}} = 0$）下，记每条轨迹单个 token 的梯度权重为 $w_{i,t}$，整条轨迹累计梯度权重为 $W_i = |o_i|\cdot w_{i,t}$：
- **Vanilla GRPO**：原始 $r = (1,1,1,1,0,0,0,0)$，$\bar{r}=0.5,\;\sigma_r=0.5$，$w_{i,t} = \hat{A}_i / (8|o_i|)$；
- **DAPO**：屏蔽截断 $o_8$ 后剩余 7 条有效轨迹共 $\sum_{i=1}^7 |o_i| = 6100$ tokens，塑形奖励 $(1,1,1,0.75,0,0,0)$ 得 $\bar{r}=0.5357,\;\sigma_r=0.4711$，$w_{i,t} = \hat{A}_i / 6100$；
- **Dr. GRPO**：不除以 $\sigma_r$，采用 $\hat{A}_i = r_i - \bar{r} = \pm 0.5$ 与常数分母 $G \cdot L_{\max} = 16{,}000$，$w_{i,t} = \hat{A}_i / 16{,}000$。

| 轨迹 | 类型 | $|o_i|$ | 原始 $r_i$ | GRPO $\hat{A}_i$ | GRPO $w_{i,t}$ ($\times 10^{-4}$) | GRPO $W_i$ | DAPO $\hat{A}_i$ | DAPO $w_{i,t}$ ($\times 10^{-4}$) | DAPO $W_i$ | Dr. GRPO $\hat{A}_i$ | Dr. GRPO $w_{i,t}$ ($\times 10^{-4}$) | Dr. GRPO $W_i$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $o_1$ | 短正确 | $200$ | $1$ | $+1.000$ | **$+6.250$** | $+0.125$ | $+0.986$ | $+1.616$ | $+0.032$ | $+0.500$ | $+0.313$ | $+0.006$ |
| $o_2$ | 中正确 | $600$ | $1$ | $+1.000$ | $+2.083$ | $+0.125$ | $+0.986$ | $+1.616$ | $+0.097$ | $+0.500$ | $+0.313$ | $+0.019$ |
| $o_3$ | 长正确 | $1400$ | $1$ | $+1.000$ | $+0.893$ | $+0.125$ | $+0.986$ | $+1.616$ | **$+0.226$** | $+0.500$ | $+0.313$ | $+0.044$ |
| $o_4$ | 擦边长对（缓冲带） | $1700$ | $1$ | $+1.000$ | $+0.735$ | $+0.125$ | **$+0.455$** | $+0.746$ | $+0.127$ | $+0.500$ | $+0.313$ | $+0.053$ |
| $o_5$ | 短错误 | $200$ | $0$ | $-1.000$ | **$-6.250$** | $-0.125$ | $-1.137$ | $-1.864$ | $-0.037$ | $-0.500$ | $-0.313$ | $-0.006$ |
| $o_6$ | 中错误 | $600$ | $0$ | $-1.000$ | $-2.083$ | $-0.125$ | $-1.137$ | $-1.864$ | $-0.112$ | $-0.500$ | $-0.313$ | $-0.019$ |
| $o_7$ | 长错误 | $1400$ | $0$ | $-1.000$ | **$-0.893$** | $-0.125$ | $-1.137$ | **$-1.864$** | **$-0.261$** | $-0.500$ | $-0.313$ | $-0.044$ |
| $o_8$ | 超长截断（无 `<eos>`） | $2000$ | $0$ | $-1.000$ | $-0.625$ | **$-0.125$** | **$0.000$** | **$0.000$** | **$0.000$** | $-0.500$ | $-0.313$ | $-0.063$ |

![8-Rollout 基准对比：Vanilla GRPO、DAPO 与 Dr. GRPO 的单 token 梯度权重与整条序列累计权重对比](/notes-assets/96efd378a5a7677a1842a279.svg)

这张表把三种算法的行为差异剖得一清二楚：
- **Vanilla GRPO**：整条序列总权 $W_i$ 锁死在 $\pm 0.125$，代价是 $1400$-token 长错解 $o_7$ 的单 token 惩罚（$-0.893\times 10^{-4}$）只有短错解 $o_5$ 的 **$1/7$**，且被截断的 $o_8$ 照样吃满 $-0.125$ 的序列负梯度；
- **DAPO**：所有正常错解 token 一视同仁承受 $-1.864\times 10^{-4}$，于是长错解 $o_7$ 的累计罚分高达 **$-0.261$**（$o_5$ 的 $7$ 倍），彻底锁死啰嗦废话；缓冲带里的 $o_4$ 正向优势被软压减半（$+0.986 \to +0.455$），鼓励提前收束；截断轨迹 $o_8$ 被掩码归零，完全不注入噪声；
- **Dr. GRPO**：每个 token 拿到严格一致的 $\pm 0.313\times 10^{-4}$，既无长度稀释也无 $\sigma_r$ 难度畸变（若在工程上把 Dr. GRPO 与 DAPO 的截断掩码组合使用，即可同时享有无偏梯度与无截断噪声）。

### 工程实现对照：Vanilla GRPO vs DAPO vs Dr. GRPO 的 PyTorch 核心损失

下面这段可直接接入 `verl` / `OpenRLHF` 风格训练循环的 PyTorch 代码，把 `response_mask`、Clip-Higher 非对称截断、动态采样过滤、超长软惩罚/截断掩码、以及 $\beta_{\mathrm{KL}} = 0$ 的参考模型免前向路径收拢在同一个函数里（张量形状已逐行标出）：

```python
import torch

def rlvr_group_loss(
    logp: torch.Tensor,            # [G, T] 当前策略 pi_theta 逐 token 对数概率
    old_logp: torch.Tensor,        # [G, T] 采样策略 pi_old 逐 token 对数概率 (detach)
    ref_logp: torch.Tensor | None, # [G, T] 参考策略 pi_ref；kl_coef == 0 时可传 None
    rewards: torch.Tensor,         # [G]    规则验证器原始奖励 r_i in {0.0, 1.0}
    response_mask: torch.Tensor,   # [G, T] 1.0 = 有效回复 token，0.0 = prompt / padding
    is_truncated: torch.Tensor,    # [G]    bool，True 表示触顶 L_max 未生成 <eos>
    variant: str = "dapo",         # "vanilla_grpo" | "dapo" | "dr_grpo"
    eps_low: float = 0.20,
    eps_high: float = 0.28,        # DAPO Clip-Higher 非对称上界；其余变体取 eps_low
    kl_coef: float = 0.0,          # 现代 RLVR 默认 beta_KL = 0，卸掉 pi_ref 省显存与算力
    L_max: int = 2000,
    L_cache: int = 400,
    eps: float = 1e-8,
) -> torch.Tensor | None:
    G = logp.shape[0]
    seq_lens = response_mask.sum(dim=-1)                        # [G]
    mask = response_mask.clone()                                # [G, T]
    shaped_r = rewards.clone()                                  # [G]

    if variant == "dapo":
        # 1) Soft Overlong Punishment：对 (L_max - L_cache, L_max] 施加 [-1, 0] 线性软惩罚
        excess = (seq_lens - (L_max - L_cache)).clamp(min=0.0)  # [G]
        r_len = -(excess / float(L_cache)).clamp(max=1.0)       # [G]
        shaped_r = shaped_r + r_len

        # 2) Overlong Filtering：将触顶截断轨迹从损失掩码中清零，阻断伪负样本噪声
        active = ~is_truncated                                  # [G] bool
        mask = mask * active.unsqueeze(-1).float()              # [G, T]

        # 3) Dynamic Sampling：组内有效样本全对/全错（零方差）时跳过，通知采样器继续补采
        if active.sum() < 2 or shaped_r[active].std(unbiased=False) < 1e-6:
            return None

        r_mean = shaped_r[active].mean()                        # scalar
        r_std = shaped_r[active].std(unbiased=False) + eps      # scalar
        adv = ((shaped_r - r_mean) / r_std) * active.float()    # [G]
    elif variant == "vanilla_grpo":
        # 原版 GRPO：保留截断样本 r=0 并除以组内 std -> 隐含 1/sqrt(p(1-p)) 难度偏差
        r_mean = shaped_r.mean()
        r_std = shaped_r.std(unbiased=False) + eps
        adv = (shaped_r - r_mean) / r_std                       # [G]
    elif variant == "dr_grpo":
        # Dr. GRPO：去掉 std 归一化，直接采用无偏去中心优势 r_i - r_mean
        adv = shaped_r - shaped_r.mean()                        # [G]
    else:
        raise ValueError(f"Unknown variant: {variant}")

    # 4) 重要性采样比与（非）对称 PPO 截断
    ratio = torch.exp(logp - old_logp)                          # [G, T]
    hi = eps_high if variant == "dapo" else eps_low
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + hi)       # [G, T]
    adv_tok = adv.unsqueeze(-1)                                 # [G, 1] 广播至所有回复 token
    pg_obj = torch.minimum(ratio * adv_tok, clipped * adv_tok)  # [G, T]

    # 5) 可选 Schulman k3 KL 正则（beta_KL = 0 时完全跳过 ref_logp 计算）
    if kl_coef > 0.0:
        assert ref_logp is not None, "kl_coef > 0 requires ref_logp"
        log_u = ref_logp - logp                                 # [G, T] = log(pi_ref / pi_theta)
        kl_k3 = torch.exp(log_u) - 1.0 - log_u                  # [G, T] 严格非负无偏
        per_tok_obj = pg_obj - kl_coef * kl_k3                  # [G, T]
    else:
        per_tok_obj = pg_obj                                    # [G, T]

    # 6) 长度归一化分水岭：决定单 token 权重 w_{i,t} 与序列累计权重 W_i
    if variant == "vanilla_grpo":
        seq_obj = (per_tok_obj * mask).sum(dim=-1) / seq_lens.clamp(min=1.0)  # [G]
        return -seq_obj.mean()
    elif variant == "dapo":
        return -(per_tok_obj * mask).sum() / mask.sum().clamp(min=1.0)        # scalar
    else:  # dr_grpo
        return -(per_tok_obj * mask).sum() / float(G * L_max)                 # scalar
```

注意上表里 **Clip-Higher** 触碰到了 RLVR 最深层的一个动力学危机：**为什么对称裁剪叠加策略梯度，会让模型越训越死板、熵一路崩盘？** 下一节我们把熵的变化量写成精确公式。

---

## 2．熵坍缩动力学与 Pass@1 vs Pass@k 悖论

在 RLVR 训练监控面板里，几乎所有团队都会看到同一条曲线：策略熵 $H(\pi_\theta)$ 在前几百步像滑梯一样俯冲，紧接着奖励就卡死在平台期，再也涨不动了。很多人把这归咎于“学习率太大”或者“没加熵正则”，但只要算一遍 softmax 策略的一阶微分，就会发现**熵坍缩是策略梯度天然自带的动力学结构**。

### 零跳步推导：策略梯度下的熵变协方差恒等式

盯住任意一个推理前缀状态 $s = (q, o_{<t})$。模型在该位置输出词表上的 logits 向量 $z = (z_1, \dots, z_V)$，经 softmax 得到动作概率 $\pi(a) = \frac{e^{z_a}}{\sum_b e^{z_b}}$，其香农熵为：

$$
H(\pi) = -\sum_{b=1}^V \pi(b)\log \pi(b) = -\mathbb{E}_{b \sim \pi}[\log \pi(b)].
$$

**第 1 步（求 softmax 对 logit 的雅可比）：** 直接套商的求导法则：

$$
\frac{\partial \pi(b)}{\partial z_a}
= \frac{\delta_{ab} e^{z_b} \sum_c e^{z_c} - e^{z_b} e^{z_a}}{\left(\sum_c e^{z_c}\right)^2}
= \pi(a)\big(\delta_{ab} - \pi(b)\big).
$$

**第 2 步（求熵 $H(\pi)$ 对单个 logit $z_a$ 的偏导）：** 利用 $\frac{d}{dx}(-x\log x) = -(\log x + 1)$ 和链式法则，一步不跳：

$$
\begin{aligned}
\frac{\partial H}{\partial z_a}
&= -\sum_{b=1}^V \frac{\partial \pi(b)}{\partial z_a}\big(\log \pi(b) + 1\big) \\
&= -\sum_{b=1}^V \pi(a)\big(\delta_{ab} - \pi(b)\big)\log \pi(b) - \underbrace{\sum_{b=1}^V \frac{\partial \pi(b)}{\partial z_a}}_{= \frac{\partial}{\partial z_a}(1) = 0} \\
&= -\pi(a)\log \pi(a) + \pi(a)\sum_{b=1}^V \pi(b)\log \pi(b) \\
&= -\pi(a)\big(\log \pi(a) + H(\pi)\big).
\end{aligned}
$$

先验算一下符号：如果动作 $a$ 是当前高概率主流词（$\pi(a)$ 接近 $1$），那么 $\log\pi(a)$ 接近 $0$，而 $H(\pi) > 0$，于是 $\log\pi(a) + H(\pi) > 0 \implies \frac{\partial H}{\partial z_a} < 0$（抬高主流词的 logit，熵**下降**）；反过来，如果 $a$ 是极低概率的探索词，$\log\pi(a) \ll -H(\pi)$，于是 $\frac{\partial H}{\partial z_a} > 0$（抬高冷门词的 logit，熵**上升**）。直觉与代数严丝合缝。

**第 3 步（写出任意微小 logit 更新 $\Delta z_a$ 带来的一阶熵变）：**

$$
\Delta H(\pi)
\approx \sum_{a=1}^V \frac{\partial H}{\partial z_a}\,\Delta z_a
= -\sum_{a=1}^V \pi(a)\Big(\log \pi(a) - \mathbb{E}_{b\sim\pi}[\log \pi(b)]\Big)\,\Delta z_a.
$$

回想协方差的定义：因为 $\log\pi(a) - \mathbb{E}_\pi[\log\pi]$ 已经自动零均值，无论 $\Delta z_a$ 均值是否为零，上面这个期望都**严格等于两者在当前策略 $\pi$ 下的协方差**：

$$
\boxed{
\Delta H(\pi) \approx -\operatorname{Cov}_{a \sim \pi}\!\big(\log \pi(a),\; \Delta z_a\big).
}
$$

现在把两种具体的策略更新规则代进这个通用母公式：
1. **自然梯度 / 镜像上升 / 经自适应优化器归一化后的 token 步长**：在 [优化与强化学习 01](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/) 里见过，KL 镜像上升一步把对数概率直接推 $\Delta z_a = \eta \hat{A}(a)$，立刻给出最核心的**熵变协方差恒等式**：
   $$
   \boxed{
   \Delta H(\pi) \approx -\eta\,\operatorname{Cov}_{a \sim \pi}\!\big(\log \pi(a),\; \hat{A}(a)\big).
   }
   $$
2. **原始无预处理 Softmax 策略梯度**：因为 $\frac{\partial}{\partial z_a}\sum_b \pi(b)\hat{A}(b) = \pi(a)\big(\hat{A}(a) - \mathbb{E}_\pi[\hat{A}]\big) = \pi(a)\hat{A}(a)$，所以 $\Delta z_a = \eta\,\pi(a)\hat{A}(a)$，代入母公式得：
   $$
   \Delta H(\pi) \approx -\eta\,\operatorname{Cov}_{a \sim \pi}\!\big(\log \pi(a),\; \pi(a)\hat{A}(a)\big).
   $$
   注意多出来的那个 $\pi(a)$ 因子反而让**高概率主流词在协方差里权重大增**——这正是 2025 年 Cui 等人实证揭示的机制：只要模型倾向于给高概率词正优势、给低概率词负优势，就有 $\operatorname{Cov}(\log \pi, \hat{A}) > 0$，于是 $\Delta H < 0$，**熵单调坍缩成一条死循环**（越自信 $\to$ 越常采到主流路径 $\to$ 主流路径拿正优势 $\to$ 协方差更正 $\to$ 熵崩得更快）。

### 手算验算：正协方差杀熵，负协方差保探索

设当前某位置有 3 个候选 token，概率 $\pi = (0.70,\, 0.25,\, 0.05)$：
- 先算初始熵：
  $$
  H_0 = -(0.70\log 0.70 + 0.25\log 0.25 + 0.05\log 0.05) \approx -(-0.24967 - 0.34657 - 0.14979) = \mathbf{0.7460}\text{ nats}.
  $$
- 对应中心化对数概率 $\log\pi(a) + H_0$ 分别为：
  - $a_1$: $-0.3567 + 0.7460 = +0.3894$；
  - $a_2$: $-1.3863 + 0.7460 = -0.6403$；
  - $a_3$: $-2.9957 + 0.7460 = -2.2497$。

**情形 1（高概率主流词拿正优势，低概率词拿负优势）：** 设 $\hat{A} = (+0.4,\; -0.8,\; -1.6)$（核验零均值：$0.70\times 0.4 + 0.25\times(-0.8) + 0.05\times(-1.6) = 0.28 - 0.20 - 0.08 = 0$）。
- 计算协方差：
  $$
  \operatorname{Cov}_\pi(\log\pi, \hat{A})
  = 0.70(0.3894)(0.4) + 0.25(-0.6403)(-0.8) + 0.05(-2.2497)(-1.6)
  \approx 0.1090 + 0.1281 + 0.1800 = \mathbf{+0.4170}.
  $$
- 取步长 $\eta = 0.05$ 做一次自然步更新 $\Delta z_a = \eta \hat{A}_a$：
  - 公式一阶预测：$\Delta H_{\text{pred}} = -0.05 \times 0.4170 = \mathbf{-0.02085}$；
  - 精确算新分布 $\pi_1 \propto \pi \cdot e^{\eta \hat{A}} \approx (0.7138,\, 0.2401,\, 0.0461)$，新熵 $H_1 \approx 0.7251$，精确变化 $\Delta H_{\text{exact}} = 0.7251 - 0.7460 = \mathbf{-0.02091}$——吻合到小数点后第四位！
- 如果改用原始 Softmax 梯度 $\Delta z_a = \eta \pi(a)\hat{A}_a$：$\operatorname{Cov}_\pi(\log\pi, \pi\hat{A}) \approx +0.1173$，公式预测 $\Delta H_{\text{pred}} = -0.00587$，精确值 $\Delta H_{\text{exact}} = -0.00590$，照样精准命中。

**情形 2（冷门探索词立功）：** 反转优势为 $\hat{A} = (-0.1,\; -0.2,\; +2.4)$（零均值：$0.7(-0.1)+0.25(-0.2)+0.05(2.4)=0$）。此时高概率词挨罚、低概率词拿高分，$\operatorname{Cov}_\pi(\log\pi, \hat{A}) \approx \mathbf{-0.2652} < 0$。代入公式预测 $\Delta H_{\text{pred}} = \mathbf{+0.01326}$，精确值 $\Delta H_{\text{exact}} = \mathbf{+0.01369}$——**熵不但没掉，反而涨了**！这从第一性原理上解释了为什么 DAPO 的 Clip-Higher 只要放开稀有探索词的上涨空间，就能有效推迟熵坍缩。

### 无偏 `pass@k` 估计量与 `Pass@1` vs `Pass@k` 悖论

熵一旦坍缩，评测指标立刻劈叉：`Pass@1` 节节高升，大 $k$ 时的 `Pass@k` 却可能掉头向下。先严格推导无偏 `pass@k` 估计量，再算一个数字例子把悖论摊开。

对一道题独立采样 $n$ 条回答，其中 $c$ 条通过验证（$0 \le c \le n$）。真实的 $\mathrm{pass@}k = 1 - (1 - p)^k$，其中 $p$ 是单次通过率。

**为什么不能直接把 $\hat{p} = c/n$ 代进去算 $1 - (1 - c/n)^k$？**
因为当 $k \ge 2$ 时，函数 $g(x) = (1 - x)^k$ 对所有 $x \in [0, 1)$ 满足 $g''(x) = k(k-1)(1-x)^{k-2} > 0$，因此在 $[0, 1]$ 上是**严格凸函数**。由 **Jensen 不等式**，只要 $p \in (0, 1)$（从而 $\hat{p}$ 非退化），就有 $\mathbb{E}[(1 - \hat{p})^k] > (1 - \mathbb{E}[\hat{p}])^k = (1 - p)^k$，因此朴素估计量 $1 - (1 - \hat{p})^k$ 会**系统性地低估**真实 $\mathrm{pass@}k$！

**如何构造严格无偏（且最小方差）估计量？**
设想从 $n$ 条独立样本里**不放回**随机抽 $k$ 条。由对称性，这 $k$ 条全错的无条件概率恰好等于 $(1 - p)^k$。如果把全部 $n$ 条里答对的总数 $c$（充分统计量）先固定下来，条件在 $c$ 下，从 $n$ 条里选 $k$ 条全落在 $n - c$ 条错解里的概率是超几何分布的计数比 $\frac{\binom{n-c}{k}}{\binom{n}{k}}$（约定 $n-c < k$ 时组合数为 $0$）。由全期望公式（Rao–Blackwell 定理），立得 Codex 论文中的**无偏 `pass@k` 估计量**：

$$
\boxed{
\widehat{\mathrm{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}
= 1 - \prod_{j=0}^{k-1}\frac{n - c - j}{n - j}.
}
$$

（工程上用后一种连乘或对数求和，能避免大组合数溢出。）

**现在手算一个“边界压缩（Boundary Compression）”反例：**
假设数学评测集有 100 道题，分成两档：
- **55 道常规竞赛题**：基座模型 $\pi_0$ 已经有解题思路，只是容易粗心，单次通过率 $p = 0.25$；
- **45 道拐弯压轴题**：基座模型靠极冷门的冷启动思路偶尔能碰出正确解法，单次通过率 $p = 0.03$。

现在拿过度锐化的 RLVR 训完后，熵大幅坍缩：常规题上模型死死锁住已知的正确套路，单次通过率飙升到 $p = 0.75$；但压轴题上那些冷门探索分支被顺带剪光，单次通过率跌到 $p = 0.005$。分别算一算评测集平均 `Pass@1`、`Pass@8` 和 `Pass@64`：

| 指标 | 基座模型 $\pi_0$ | 过度坍缩的 RLVR 模型 | 变化 |
| :--- | :---: | :---: | :---: |
| `Pass@1` | $0.55\times 0.25 + 0.45\times 0.03 = \mathbf{15.10\%}$ | $0.55\times 0.75 + 0.45\times 0.005 = \mathbf{41.48\%}$ | **+26.38 pp** |
| `Pass@8` | $0.55(1-0.75^8) + 0.45(1-0.97^8) = \mathbf{59.23\%}$ | $0.55(1-0.25^8) + 0.45(1-0.995^8) = \mathbf{56.77\%}$ | **-2.46 pp** |
| `Pass@64` | $0.55(1-0.75^{64}) + 0.45(1-0.97^{64}) = \mathbf{93.59\%}$ | $0.55(1-0.25^{64}) + 0.45(1-0.995^{64}) = \mathbf{67.35\%}$ | **-26.24 pp** |

这就是 2025 年以来推理学界反复争论的核心分水岭（如 Yue et al., 2025）：
- **分布锐化（Sharpening）**：RLVR 把原本藏在基座长尾里的正确轨迹搬到概率峰顶，让 `Pass@1` 脱胎换骨；
- **支撑集扩张（Support Expansion）**：如果训练只顾着压熵，没有通过课程学习、Clip-Higher、弱 KL 锚定或跨题组合泛化把 $p = 0$ 的题真正撬开成 $p > 0$，大 $k$ 时的推理上限（`Pass@64` / `Pass@256`）反而会被熵坍缩吃掉一截。

---

## 3．验证器（ORM vs PRM）、Best-of-N 的 KL 成本与 Goodhart 过优化

既然 `Pass@64` 往往远高于 `Pass@1`，一个极其诱人的想法顺理成章地冒了出来：**干脆在推理时多采 $N$ 条回答，配一个“裁判（Verifier）”帮我把最好的挑出来！**

### 生成器–验证器不对称性与 ORM vs PRM

这条路线之所以在计算上划算，靠的是类似计算复杂性里 $\mathrm{NP}$ 问题的**生成器–验证器不对称性（Generator–Verifier Gap）**：
- **生成（Search）**：从零构造一段 20 步的严谨证明或无 bug 代码补丁，是在指数级分叉树 $O(b^L)$ 里摸黑找路；
- **验证（Verify）**：拿到一段写好的证明或补丁，逐行核对代数恒等式或跑一遍单元测试，往往只需多项式时间 $O(L)$。

工程上常见的验证器分两派：
1. **ORM（Outcome Reward Model / 结果验证器）**：只看整条回答 $y$ 的最终输出打一个总分（代码测试、数学等价判别器、或者学习到的结果打分器）。好处是规则版 ORM 几乎零噪声、不可被钻空子；坏处是**信用分配太稀疏**——一条 15 步推理链在第 3 步算错、第 11 步又负负得正蒙对了答案，ORM 照样给 $1$ 分；或者前 14 步全对、最后一步抄错符号，ORM 直接全盘打 $0$ 分。
2. **PRM（Process Reward Model / 过程奖励模型）**：按推理步骤 $s_1, s_2, \dots, s_T$ 逐段打分，输出每一步正确的概率 $\hat{p}_t = P(\text{第 } t \text{ 步有效} \mid q, s_{\le t})$，整条链的总分常取连乘 $\prod_{t=1}^T \hat{p}_t$ 或短板极小值 $\min_t \hat{p}_t$。PRM 能在第 3 步出错时就立刻剪枝，但代价是**它必须靠模型学习，必然带着估计噪声**——而只要验证器有噪声，过度筛选就会撞上 Goodhart 定律。

在这之前，我们先精确算出“抽 $N$ 选 1”到底把策略推离了原始基座多远。

### 零跳步证明：Best-of-$N$ 的精确 KL 散度公式

设基座策略为 $\pi_0(\cdot \mid x)$，给定打分函数 $r(x, y)$，并假设在 $y \sim \pi_0(\cdot \mid x)$ 下，随机变量 $R = r(x, y)$ 的分布函数 $F(r) = \mathbb{P}_{y\sim\pi_0}(r(x, y) \le r)$ 连续（无打平）。**Best-of-$N$ 策略 $\pi_{\mathrm{BoN}}$** 的定义非常朴素：独立采样 $y_1, \dots, y_N \sim \pi_0(\cdot \mid x)$，返回得分最高的那一条 $y^* = \arg\max_{1 \le i \le N} r(x, y_i)$。

令人拍案叫绝的是，$\pi_{\mathrm{BoN}}$ 与 $\pi_0$ 之间的 KL 散度**与奖励的具体分布形状完全无关**，只取决于 $N$：

$$
\boxed{
D_{\mathrm{KL}}\big(\pi_{\mathrm{BoN}} \,\|\, \pi_0\big) = \log N - \frac{N - 1}{N}.
}
$$

**一步不跳，完整证明：**

**第 1 步（概率积分变换与等值面条件同分布）：** 定义分位数变量 $U = F(r(x, y))$。因为 $F$ 连续，在原分布 $\pi_0$ 下，$U \sim \mathrm{Unif}[0, 1]$（概率密度 $f_0(u) \equiv 1$）。由于 $F$ 在支撑集上严格单调递增，挑奖励最大的 $y^*$ 严格等价于挑最大的顺序统计量 $U_{(N)} = \max(U_1, \dots, U_N)$。

况且，Best-of-$N$ 只看分数 $r(x, y)$ 选人，在同一个分数等值面内部，它并不偏袒任何特定文本——也就是说，条件分布 $\pi_{\mathrm{BoN}}(y \mid U = u) = \pi_0(y \mid U = u)$ 完全相同！因此似然比在原空间和分位数空间里精确相等：

$$
\frac{d\pi_{\mathrm{BoN}}}{d\pi_0}(y) = \frac{f_{(N)}(u)}{f_0(u)} = f_{(N)}(u), \qquad u = F(r(x, y)).
$$

**第 2 步（求最大顺序统计量 $U_{(N)}$ 的密度）：** 独立同分布取最大，全部不超过 $u$ 的概率是：

$$
F_{(N)}(u) = \mathbb{P}(U_1 \le u, \dots, U_N \le u) = u^N, \qquad u \in [0, 1].
$$

对 $u$ 求导，直接得密度函数：

$$
f_{(N)}(u) = \frac{d}{du}(u^N) = N u^{N-1}.
$$

**第 3 步（直接分部积分算 KL 散度）：**

$$
\begin{aligned}
D_{\mathrm{KL}}\big(\pi_{\mathrm{BoN}} \,\|\, \pi_0\big)
&= \int_0^1 f_{(N)}(u)\log\frac{f_{(N)}(u)}{1}\,du \\
&= \int_0^1 N u^{N-1}\log\big(N u^{N-1}\big)\,du \\
&= \log N \int_0^1 N u^{N-1}\,du + (N - 1)\int_0^1 N u^{N-1}\log u\,du.
\end{aligned}
$$

第一项的积分就是 $\big[u^N\big]_0^1 = 1$。第二项用分部积分，令 $dv = N u^{N-1}\,du \implies v = u^N$，$w = \log u \implies dw = \frac{1}{u}\,du$：

$$
\int_0^1 N u^{N-1}\log u\,du
= \Big[u^N \log u\Big]_0^1 - \int_0^1 u^N \cdot \frac{1}{u}\,du
= 0 - \int_0^1 u^{N-1}\,du
= -\left[\frac{u^N}{N}\right]_0^1 = -\frac{1}{N}.
$$

（这里用到了对 $N \ge 1$ 有 $\lim_{u \to 0^+} u^N \log u = 0$。）把两项代回原式：

$$
D_{\mathrm{KL}}\big(\pi_{\mathrm{BoN}} \,\|\, \pi_0\big) = \log N \cdot 1 + (N - 1)\left(-\frac{1}{N}\right) = \log N - \frac{N - 1}{N}. \qquad \square
$$

（注：如果奖励是离散值、存在打平，由数据处理不等式，打平相当于把连续分位数再做粗化，真实 KL 严格满足上界 $D_{\mathrm{KL}}(\pi_{\mathrm{BoN}}\|\pi_0) \le \log N - \frac{N-1}{N}$。）

**抓几个锚点数字印在脑子里：**
- $N = 1$：$\mathrm{KL} = 0$；
- $N = 2$：$\log 2 - 0.5 \approx \mathbf{0.1931}$ nats；
- $N = 16$：$\log 16 - \frac{15}{16} \approx \mathbf{1.8351}$ nats；
- $N = 1000$：$\log 1000 - 0.999 \approx \mathbf{5.9088}$ nats。

哪怕暴抽 $1000$ 条回答选第一名，KL 散度也只涨了不到 $6$ nats（对数级增长 $\approx \log N - 1$）！这也是为什么在同等 KL 预算下，Best-of-$N$ 经常比噪声较大的 RL 拥有更干净的 Reward–KL 前沿。

### Goodhart 定律与代理奖励过优化曲线

既然 KL 只按 $\log N$ 慢悠悠地涨，那我们是不是把 $N$ 拉到一百万、或者把 RL 训到 KL 跑到 $50$ nats，质量就能一路封神？

**只要验证器是带噪声的代理模型（Proxy RM / PRM），答案是惨痛的“不”。** 设代理打分满足 $\hat{r}(y) = r_{\text{true}}(y) + \xi(y)$，其中 $\xi(y)$ 是打分器在分布外文本上的系统误差与估计噪声。当你拼命挑 $\hat{r}(y)$ 最大的极端样本时，挑中的往往不是 $r_{\text{true}}$ 真高，而是撞上了 $\xi(y)$ 极大正误差的**奖励黑客（Reward Hacking）**样本——这就是 **Goodhart 定律**：“当一个代理指标本身变成优化目标时，它就不再是一个好指标。”

Gao, Schulman & Hilton（2023）通过大规模“黄金裁判（Gold RM）vs 代理裁判（Proxy RM）”实验，总结出了著名的**过优化标度律（Over-Optimization Scaling Law）**：记策略偏离基座的平方根 KL 距离为 $d = \sqrt{D_{\mathrm{KL}}(\pi \| \pi_0)}$，真实回报随 $d$ 的变化服从：

$$
\boxed{
R_{\text{true}}(d) = d\big(\alpha - \beta \log d\big), \qquad d = \sqrt{D_{\mathrm{KL}}(\pi \| \pi_0)},\quad \alpha, \beta > 0.
}
$$

这里 $\alpha$ 衡量代理与真实目标的一阶对齐度，$\beta$ 衡量代理模型的估计噪声与可钻空子程度（代理越弱、参数量越小，$\beta$ 越大）。我们用两行微积分直接定死它的峰值与崩盘点：

对 $d > 0$ 求一阶导与二阶导：

$$
R_{\text{true}}'(d) = (\alpha - \beta \log d) + d\left(-\frac{\beta}{d}\right) = \alpha - \beta - \beta \log d,
\qquad
R_{\text{true}}''(d) = -\frac{\beta}{d} < 0.
$$

二阶导恒负，说明曲线严格上凹、有唯一全局峰！令 $R_{\text{true}}'(d^*) = 0$，解得最优偏离距离、最优 KL 预算与真实回报上限：

$$
\boxed{
d^* = \exp\!\left(\frac{\alpha}{\beta} - 1\right),
\qquad
D_{\mathrm{KL}}^* = (d^*)^2 = \exp\!\left(\frac{2\alpha}{\beta} - 2\right),
\qquad
R_{\text{true}}(d^*) = \beta\, d^*.
}
$$

而当 $d_0 = e^{\alpha/\beta} = e \cdot d^*$（即 $D_{\mathrm{KL},0} = e^2 D_{\mathrm{KL}}^* \approx 7.39\, D_{\mathrm{KL}}^*$）时，真实回报跌回 $0$，之前所有的提升全部吐光；再往前推就会变成负收益！

**手算两组代理对比：**
1. **高质量代理（$\alpha = 2.0,\; \beta = 1.0$）**：峰值落在 $d^* = e^{2/1 - 1} = e \approx 2.718$，对应 $D_{\mathrm{KL}}^* = e^2 \approx \mathbf{7.389}$ nats（若换算成 Best-of-$N$，大约在 $\log N - 1 \approx 7.389 \implies N^* \approx \mathbf{4{,}400}$ 附近见顶），峰值真实收益 $R_{\text{true}}(d^*) \approx \mathbf{2.718}$。
2. **弱一点、噪声更大的代理（$\alpha = 2.0,\; \beta = 1.6$）**：峰值瞬间暴跌到 $d^* = e^{2/1.6 - 1} = e^{0.25} \approx 1.284$，对应 $D_{\mathrm{KL}}^* \approx \mathbf{1.649}$ nats——换算成 Best-of-$N$，早在 **$N \approx 13\text{–}14$** 就已经到达天花板（$N = 13$ 时 $\mathrm{KL} = 1.6419$，$R_{\text{true}} \approx \mathbf{2.054}$）！如果你不信邪硬推到 $N = 1000$（$\mathrm{KL} = 5.9088$，$d = 2.4308$），真实回报反而跌回 $2.4308 \times (2.0 - 1.6\log 2.4308) \approx \mathbf{1.407}$，比抽 13 次惨了三成多！

把这条公式和第 1 节拼起来，就彻底懂了为什么 2025–2026 年的推理突破全都押注在 **RLVR（代码执行器、数学符号校验、Lean 证明内核）** 上：因为规则验证器把 $\beta$ 压到了接近 $0$，让 $D_{\mathrm{KL}}^* = \exp(2\alpha/\beta - 2)$ 推向了极远的地方，策略终于可以放开手脚做大规模长程 RL（甚至令 $\beta_{\mathrm{KL}} = 0$）而不会刚起步就被 Reward Hacking 掀翻（当然，弱单元测试仍会留下非零 $\beta$，比如模型学会硬编码通过测试样例）。

![Goodhart 过优化标度律：强代理 RM、弱代理 RM 与可验证 RLVR 随平方根 KL 距离变化的真实回报曲线与 Best-of-N 刻度](/notes-assets/439d70b0a562ccea34b81d2e.svg)

---

## 4．测试时算力扩展（Test-Time Compute Scaling）：并行采样 vs 串行思考的最优分配

过去十年深度学习默认一条法则：想更强，就堆预训练算力 $C_{\text{train}}$。2025–2026 年（从 o1/o3、DeepSeek-R1 到 Snell et al. 的最优测试时算力分配理论）改写了游戏规则：**推理阶段手里握着固定 Token 预算 $B$，把这份算力花在“横向多抽几条（并行）”还是“纵向一条想深（串行）”，准确率能差出好几倍。**

### 并行算力扩展：Majority Voting 与 Best-of-$N$

假设预算 $B$ 切分成 $N = B / L$ 条彼此独立的轨迹，每条长 $L$ tokens，单条做对的概率为 $p(L)$。

1. **有精确验证器（Exact Best-of-$N$）**：只要 $N$ 条里至少有一条通过校验就通关，成功率为：
   $$
   P_{\mathrm{BoN}}(N) = 1 - \big(1 - p(L)\big)^N.
   $$
   利用 $1 - p \le e^{-p}$，失败率以指数速度衰减：$\big(1 - p(L)\big)^N \le \exp\big(-N p(L)\big)$。
2. **无验证器（Self-Consistency / Majority Voting）**：把 $N$ 条回答的最终答案做多数投票。在最经典的二元对决模型里（正确答案概率 $p$，某一个极具迷惑性的常见错解概率 $1 - p$，$N$ 为奇数），多数投票胜出的精确概率是二项分布右尾：
   $$
   P_{\mathrm{MV}}(N) = \sum_{k=(N+1)/2}^{N} \binom{N}{k}\, p^k (1 - p)^{N-k}.
   $$
   借用 [概率论与统计 04 · 大数定律、中心极限定理与尾巴界](/posts/%E6%95%B0%E5%AD%A6/%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E7%BB%9F%E8%AE%A1/04-%E5%A4%A7%E6%95%B0%E5%AE%9A%E5%BE%8B%E3%80%81%E4%B8%AD%E5%BF%83%E6%9E%81%E9%99%90%E5%AE%9A%E7%90%86%E4%B8%8E%E5%B0%BE%E5%B7%B4%E7%95%8C/) 的 Hoeffding 不等式，只要 $p > 0.5$，误判率满足 $1 - P_{\mathrm{MV}}(N) \le \exp\!\big(-2N(p - 0.5)^2\big)$，随 $N$ 指数归零（例如 $p = 0.60$ 时，$N = 7$ 投票正确率升到 $71.0\%$，$N = 15$ 升到 $78.7\%$）。
   **但 Majority Voting 有一条致命红线**：一旦模型存在系统性误区导致 $p < 0.5$（比如 $p = 0.40$，而 $60\%$ 的轨迹都掉进同一个经典陷阱），增大 $N$ 只会让投票正确率反方向奔向 $0$（$N = 15$ 时正确率暴跌到 $21.3\%$）！（注：开放数学题里错误答案常分散在五花八门的数字上，此时只要正确答案的概率大于**最热门单个错误答案**的概率 $p > p_{\text{top-wrong}}$，多数票就仍会收敛到正确答案，而不必强求 $p > 0.5$。）

### 串行算力扩展：长思维链、自验证修正与树搜索

当单条短链 $L$ 根本走不到终点时（$p(L) \approx 0$），再怎么并行也是原地打转，必须把预算压进**串行深度**：
- **单链长 CoT 与自修正（Sequential Refinement）**：把单条轨迹放长到 $L = B$，允许模型在上下文里回溯（`"Wait, let me double check step 2..."`）、举反例证伪自己再换路。若把每轮串行自检建模成一个两态马尔可夫修正过程——对的答案有 $q_{\text{break}}$ 的概率被改错，错的答案有 $q_{\text{fix}}$ 的概率被查出并修对——则第 $m+1$ 轮的正确率递推为：
  $$
  p_{m+1} = p_m (1 - q_{\text{break}}) + (1 - p_m) q_{\text{fix}}.
  $$
  设不动点为 $p_\infty = \frac{q_{\text{fix}}}{q_{\text{fix}} + q_{\text{break}}}$（满足 $p_\infty(1 - q_{\text{break}}) + (1 - p_\infty)q_{\text{fix}} = p_\infty$），两边同减 $p_\infty$ 即得一阶等比递推，直接给出**精确的 $m$ 步闭式轨迹**：
  $$
  \boxed{
  p_{m+1} - p_\infty = (1 - q_{\text{fix}} - q_{\text{break}})(p_m - p_\infty)
  \;\Longrightarrow\;
  p_m = p_\infty + (p_0 - p_\infty)(1 - q_{\text{fix}} - q_{\text{break}})^m.
  }
  $$
  这条闭式解直指**无外部验证器自修正（Intrinsic Self-Correction）的真实失效区**（Huang et al., ICLR 2024）：只有当 $(1 - p_m) q_{\text{fix}} > p_m q_{\text{break}}$（即 $p_0 < p_\infty$）时，多思考几轮才单调涨分；一旦缺乏外部检验信号或 RLVR 内部验证训练导致 $p_m q_{\text{break}} > (1 - p_m) q_{\text{fix}}$（$p_0 > p_\infty$），模型反而会**越反思越把对的改错**！
  **手算两组对比（同起点 $p_0 = 0.60$，同衰减率 $\lambda = 1 - q_{\text{fix}} - q_{\text{break}} = 0.65$）：**
  - **无验证器空反思失效区**（$q_{\text{fix}} = 0.15,\; q_{\text{break}} = 0.20 \implies p_\infty = 0.4286 < p_0$）：准确率一路下滑 $0.600 \to 0.540 \to 0.501 \to 0.476 \to \cdots \to 0.429$；
  - **RLVR 强化内化验算 / 外部验证器引导**（$q_{\text{fix}} = 0.30,\; q_{\text{break}} = 0.05 \implies p_\infty = 0.8571 > p_0$）：准确率稳步爬升 $0.600 \to 0.690 \to 0.749 \to 0.787 \to \cdots \to 0.857$。
- **步级树搜索（MCTS / Beam Search + PRM）**：把并行宽度和串行深度在“每一步”上揉在一起。经典 **PUCT** 选择规则在每个推理节点 $s$ 挑选下一个候选思路 $a$：
  $$
  \boxed{
  a^* = \arg\max_a \left(Q(s, a) + c_{\text{puct}}\, \pi_\theta(a \mid s)\,\frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)}\right).
  }
  $$
  前半项 $Q(s, a)$ 由 PRM 打分或叶节点验证回传更新，负责**利用已知好分支**；后半项按先验概率 $\pi_\theta(a \mid s)$ 加权、随访问次数 $N(s, a)$ 衰减，负责**逼迫搜索去试探还没深挖的冷门分支**。

#### 3 轮 PRM + MCTS-PUCT 数值搜索追踪（从高先验陷阱回溯到正确分支）

光看 PUCT 公式容易觉得抽象，我们拿一道经典的**定义域陷阱题**手走 3 轮完整搜索（Selection $\to$ Expansion $\to$ PRM Eval $\to$ Backprop），亲眼看树搜索如何把模型从高概率错枝拽回正确路径：
- **题目 $s_0$**：求函数 $f(x) = x + \frac{4}{x}$ 在闭区间 $x \in [3, 6]$ 上的最小值。
- **根节点先验分支（$c_{\text{puct}} = 1.5$）**：
  - $a_1$（**高先验陷阱**，$\pi_\theta(a_1 \mid s_0) = \mathbf{0.70}$）：“直接套均值不等式 $x + \frac{4}{x} \ge 2\sqrt{x\cdot\frac{4}{x}} = 4$”（忽略了取等点 $x = 2 \notin [3, 6]$！）；
  - $a_2$（**低先验正解**，$\pi_\theta(a_2 \mid s_0) = \mathbf{0.30}$）：“先求导 $f'(x) = 1 - \frac{4}{x^2}$，检验在 $[3, 6]$ 上的单调性”。
- 初始统计：$N(s_0, a_1) = N(s_0, a_2) = 0$，$Q(s_0, a_1) = Q(s_0, a_2) = 0$。路径价值取 PRM 短板极小值 $v = \min_t \hat{p}_t$。

| 迭代轮次 | 选择前 $\sum_b N$ | $\mathrm{PUCT}(s_0, a_1)$ 计算 | $\mathrm{PUCT}(s_0, a_2)$ 计算 | Selection 动作 | Expansion 与 PRM 打分 $v$ | Backprop 后 $(N, Q)$ 更新 |
| :---: | :---: | :--- | :--- | :---: | :--- | :--- |
| **Iter 1** | $0$ | 无访问记录，按最大先验破平（$\pi_1 = 0.70$） | $\pi_2 = 0.30$ | 选 **$a_1$** | 展开 $s_1$（写出 AM-GM 取等 $x=2$）；PRM 警觉定义域越界，打分 $v_1 = \mathbf{0.18}$ | $N(a_1)=1,\; Q(a_1)=\mathbf{0.1800}$；$N(a_2)=0,\; Q(a_2)=0$ |
| **Iter 2** | $1$ | $0.18 + 1.5(0.70)\frac{\sqrt{1}}{1+1} = \mathbf{0.7050}$ | $0 + 1.5(0.30)\frac{\sqrt{1}}{1+0} = 0.4500$ | 仍选 **$a_1$** | 沿 $s_1$ 展开子步 $s_{1a}$（惯性断言“最小值为 $4$”）；PRM 判死路 $\hat{p}(s_{1a})=0.06 \implies v_2 = \mathbf{0.06}$ | $N(a_1)=2,\; Q(a_1)=\frac{0.18+0.06}{2}=\mathbf{0.1200}$；$N(a_2)=0$ |
| **Iter 3** | $2$ | $0.12 + 1.5(0.70)\frac{\sqrt{2}}{1+2} = 0.6150$ | $0 + 1.5(0.30)\frac{\sqrt{2}}{1+0} = \mathbf{0.6364}$ | **回溯选 $a_2$！** | 展开 $s_2$（“$x\in[3,6]\Rightarrow f'(x)\ge\frac{5}{9}>0$ 严格递增，故 $f_{\min}=f(3)=\frac{13}{3}$”）；PRM 打分 $v_3 = \mathbf{0.94}$ | $N(a_2)=1,\; Q(a_2)=\mathbf{0.9400}$；$N(a_1)=2,\; Q(a_1)=0.1200$ |

看懂第 2 轮到第 3 轮的临界翻转，就真正吃透了 MCTS + PRM 的威力：
- **Iter 2** 里，尽管 $a_1$ 第一步只拿到 $0.18$ 的低分，但因为它的策略先验高达 $0.70$，探索项 $0.5250$ 仍让它以 $0.7050 > 0.4500$ 获得一次复查机会；
- **Iter 3** 里，$a_1$ 再次吃下 $0.06$ 的低分后，不仅 $Q(a_1)$ 被拉低到 $0.12$，访问分母 $1 + N(a_1)$ 也涨到 $3$，而未访问枝 $a_2$ 的探索项随 $\sqrt{2}$ 放大到 $0.6364 > 0.6150$，触发**干净的数学回溯**！Iter 3 回传后，下一步预览 $\mathrm{PUCT}(s_0, a_2) = 0.94 + 1.5(0.30)\frac{\sqrt{3}}{2} = \mathbf{1.3297} \gg \mathrm{PUCT}(s_0, a_1) = 0.12 + 1.5(0.70)\frac{\sqrt{3}}{3} = \mathbf{0.7262}$，搜索树从此牢牢锁定正确分支。

### 固定 Token 预算 $B$ 下的最优分配准则与手算分界实验

回到开篇最实际的问题：手里有固定测试时预算 $B$ tokens（配合精确验证器），可以在不同单链深度 $L$（对应并行条数 $N = B / L$）之间自由切分。到底该选纯并行、纯串行，还是折中混搭？

把总成功率写成 $L$ 的函数并取负对数：

$$
P(L) = 1 - \big(1 - p(L)\big)^{B / L}
\;\Longleftrightarrow\;
-\log\big(1 - P(L)\big) = B \cdot \frac{-\log\big(1 - p(L)\big)}{L}.
$$

盯住等号右边——**总预算 $B$ 居然整个被提到了外面，成了一个公共正因子！** 因此，最大化总通过率**严格等价于最大化每 token 的“风险率（Hazard Rate per Token）”**：

$$
\boxed{
L^* = \arg\max_{L \le B} \frac{-\log\big(1 - p(L)\big)}{L}
\;\approx\; \arg\max_{L \le B} \frac{p(L)}{L} \quad \big(\text{当 } p(L) \ll 1\big).
}
$$

这条判据一把切开了串并行的黄金分界线：
- 只要拉长思考深度 $L$ 时，单链信息率 $-\log(1 - p(L))$ 增长得**比 $L$ 更快（超线性爬坡区）**，就应该继续把预算压给串行深度；
- 一旦 $p(L)$ 进入边际递减区（多想 4 倍 token，通过率翻不了 4 倍），每 token 风险率立刻掉头往下，此时**必须果断停在峰值 $L^*$，把剩下的预算全部拿去铺并行条数 $N = B / L^*$！**

**手算固定预算 $B = 16{,}000$ tokens 在三档难度下的真实胜负：**

| 题目难度档 | 切分方案 $(N, L)$ | 单链通过率 $p(L)$ | 每千 token 风险率 $\frac{-\log(1-p(L))}{L/1000}$ | 总通过率 $1-(1-p)^N$ | 胜出策略 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **A. 中等题**（短链已能跑通，长链边际递减） | 纯并行 $(16,\, 1000)$ | $0.250$ | **0.2877** | **99.00%** | **纯并行胜** |
| | 混搭 $(4,\, 4000)$ | $0.500$ | 0.1733 | 93.75% | |
| | 纯串行 $(1,\, 16000)$ | $0.650$ | 0.0656 | 65.00% | |
| **B1. 难题**（短链不够深，中链跨过门槛） | 纯并行 $(16,\, 1000)$ | $0.005$ | 0.0050 | 7.71% | |
| | 混搭 $(4,\, 4000)$ | $0.150$ | **0.0406** | **47.80%** | **串并行混搭胜** |
| | 纯串行 $(1,\, 16000)$ | $0.450$ | 0.0374 | 45.00% | |
| **B2. 压轴多步题**（非长链回溯不可解） | 纯并行 $(16,\, 1000)$ | $0.005$ | 0.0050 | 7.71% | |
| | 混搭 $(4,\, 4000)$ | $0.050$ | 0.0128 | 18.55% | |
| | 纯串行 $(1,\, 16000)$ | $0.400$ | **0.0319** | **40.00%** | **纯串行胜** |

盯着表格里的三组数字，一切瞬间通透：
- **中等题（A 档）**：1000 token 已经够把题解完，只是容易粗心，所以 $p(1000) = 0.25$ 已经站上高台。拿 16 倍 token 硬想一条只把准确率推到 $65\%$，不如铺 16 条独立短链让验证器兜底，直接干到 **$99.0\%$**；
- **难题（B1 档）**：1000 token 连引理都推不完（$p = 0.005$），16 条盲猜凑在一起也只有 $7.7\%$；把单链深度拉到 4000 token 后跨过了认知门槛（$p$ 暴涨 30 倍到 $0.15$），再配 4 条并行分摊单次推理方差，以 **$47.8\%$** 同时击败纯并行和纯串行；
- **压轴多步题（B2 档）**：直到 16000 token 深度才真正完成多轮试错回溯（$p$ 从 $0.05$ 跳升 8 倍到 $0.40$），每千 token 风险率在 $L = 16000$ 处达到最高，**纯串行深思（$40.0\%$）** 彻底碾压一切并行方案。

![固定预算 B=16,000 tokens 下的测试时算力最优分配：中等题、难题与压轴题的总通过率 P(L) 与每千 token 风险率 h(L) 对照](/notes-assets/d20d31726896ba94d7eea8a8.svg)

### 生产环境中 RLVR 与测试时算力系统静默失效的 3 种典型方式

把前面四节的公式、代码和数值连成一张排障清单——在真实集群上线后，系统往往不会直接报 NaN 崩溃，而是沿着下面三条路径**静默掉点**：

1. **损失掩码与长度归一化错配引发“越训越废话”或“深度截断雪崩”**：
   - 在 `rlvr_group_loss` 里若沿用原版 GRPO 的 `seq_obj = (...).sum(-1) / seq_lens` 且忘做 `active = ~is_truncated` 掩码，从 8-Rollout 基准表可见两重静默破坏会同时发生：1400-token 长错解的单 token 罚分被压成短错解的 $1/7$（诱发废话膨胀），而一旦响应撞上 `L_max`，被强行截断的合理推演又吃满 $-0.125$ 的伪负样本梯度，最终在监控曲线上表现为**平均生成长度剧烈震荡、长难验证集正确率不升反降**。
   - 排查硬指标：分别监控 **正确轨迹平均长度 vs 错误轨迹平均长度** 以及 **截断率（truncation rate）**；正常 DAPO/Dr. GRPO 运行时两者应同步温和收敛，而非错误轨迹长度显著甩开正确轨迹。
2. **对称裁剪叠加高学习率导致静默熵坍缩与 `Pass@k` 倒挂**：
   - 训练日志里只盯 `Pass@1` 和 `train_reward` 一片飘红，实则由第 2 节协方差恒等式 $\Delta H \approx -\eta\operatorname{Cov}(\log\pi, \hat{A})$ 驱动，对称 `eps_high = 0.20` 扼死了低概率反思词的生长，策略熵早早跌穿 $0.1$ nats，离线评测才发现 `Pass@64` 较基座反跌 20+ 个百分点（第 2 节边界压缩反例）。
   - 排查硬指标：把 **token 级平均熵 $H(\pi_\theta)$**、**上界裁剪触发率（clip-high fraction）** 与周期性 **无偏 `Pass@16 / Pass@64`** 挂在同一块看板上；若熵在 200 步内俯冲到底，优先开启 Clip-Higher（`eps_high = 0.28`）、确认 Dynamic Sampling 未因过滤过严导致有效 batch 畸变，并核查 $\beta_{\mathrm{KL}} = 0$ 时是否学习率过大。
3. **带噪验证器（弱 PRM / 漏洞单测）上的过度测试时搜索反噬（Goodhart 反超）**：
   - 线上为了冲高分把 Best-of-$N$ 从 $N = 16$ 盲目堆到 $N = 1000$，或把 MCTS 预算拉大 10 倍却沿用噪声较大的弱 PRM（$\beta = 1.6$）。按第 3 节公式，弱代理在 $N^* \approx 13$（$D_{\mathrm{KL}}^* = 1.65$ nats）就已见顶，硬拉到 $N = 1000$ 真实回报反而暴跌三成；在 MCTS-PUCT 里则表现为 PRM 给某个高先验错误陷阱错打高分（如给第 4 节的 $a_1$ 误打 $0.85$），导致 PUCT 永远不触发回溯、把全部测试时预算白烧在错枝上。
   - 排查硬指标：线上扩容 $N$ 或树搜索宽度前，务必在**独立盲测集（Blind Holdout）**上画出真实的 `Pass@1(BoN)` 随 $\log N$ 变化曲线——只要曲线出现拐点就立刻停止加宽 $N$，优先升级规则/执行器校验（压低 $\beta$）或改走单链深度 $L$ 扩展。

---

## 5．概念自测题

**题一（GRPO 长度偏差与难度偏差手算）：** 某道题在 GRPO 中采样组大小 $G = 4$，奖励为 $r = (1, 0, 0, 0)$，四条回答的长度分别为 $|o| = (200, 200, 800, 800)$。
1. 请计算组内均值 $\bar{r}$、标准差 $\sigma_r$、标准化优势 $\hat{A}_i$，以及在同策略点 $\rho_{i,t} = 1$ 处，**原版 GRPO** 与 **DAPO（Token-Level Loss）** 给四条回答中每个 token 分配的梯度权重（保留到小数点后六位）。比较 $o_2$ 与 $o_3$ 的惩罚权重，说明原版 GRPO 为什么诱发长错解。
2. 如果采用 **Dr. GRPO**（去掉 $\sigma_r$ 并用固定最大长度 $L_{\max} = 1000$ 归一化），四条回答每个 token 的梯度权重又分别是多少？
3. 在题目层面，通过率 $p = 0.95$ 的简单题在原版 GRPO 下的梯度权重 $w(p) = 1/\sqrt{p(1-p)}$ 是 $p = 0.50$ 中等题的多少倍？

**题二（熵变协方差恒等式手算验算）：** 某位置 3 动作策略为 $\pi = (0.6, 0.3, 0.1)$，对应零均值优势为 $\hat{A} = (+0.5, -0.5, -1.5)$。
1. 先验证 $\mathbb{E}_\pi[\hat{A}] = 0$，计算初始香农熵 $H(\pi)$（自然对数）与协方差 $\operatorname{Cov}_\pi(\log\pi, \hat{A})$；
2. 若做一次步长 $\eta = 0.1$ 的自然对数步更新 $\Delta z_a = \eta \hat{A}_a$，用一阶熵变公式预测 $\Delta H_{\text{pred}}$；
3. 手算更新后的精确概率分布 $\pi'$ 与新熵 $H(\pi')$，对比精确变化 $\Delta H_{\text{exact}}$ 与一阶预测值。

**题三（无偏 `pass@k` 估计量与 Jensen 偏差）：** 某道编程题独立采样 $n = 5$ 次，其中有 $c = 2$ 次通过全部单元测试。
1. 分别计算 $k = 2$ 时的**无偏估计量** $\widehat{\mathrm{pass@}2} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$ 和**朴素代入估计量** $1 - (1 - c/n)^2$（给出精确分数与小数）；
2. 用凸函数与 Jensen 不等式解释：为什么对任意 $k \ge 2$，朴素代入估计量都会系统性地偏向哪一侧？

**题四（Best-of-$N$ 的 KL 散度与 Goodhart 最优停止点）：**
1. 用精确公式计算 $N = 8$ 时（连续无打平奖励下）的 $D_{\mathrm{KL}}(\pi_{\mathrm{BoN}} \| \pi_0)$；
2. 假设某代理奖励模型的真实回报满足 Goodhart 过优化曲线 $R_{\text{true}}(d) = d(3.0 - 1.5\log d)$，其中 $d = \sqrt{D_{\mathrm{KL}}(\pi \| \pi_0)}$。请用求导精确算出最优距离 $d^*$、最优 KL 预算 $D_{\mathrm{KL}}^*$、最高真实回报 $R_{\text{true}}(d^*)$，并估算对应的 Best-of-$N$ 最优采样数 $N^*$。

**题五（固定 Token 预算下的串并行最优切分）：** 在精确验证器与固定推理预算 $B = 12{,}000$ tokens 下，某道难题有三种可选单链深度及其对应的单链通过率：
- 方案甲：$L = 1{,}000$，$p(L) = 0.02$（并行 $N = 12$ 条）；
- 方案乙：$L = 3{,}000$，$p(L) = 0.20$（并行 $N = 4$ 条）；
- 方案丙：$L = 12{,}000$，$p(L) = 0.50$（纯串行 $N = 1$ 条）。
请分别计算三个方案的**每千 token 风险率** $\frac{-\log(1 - p(L))}{L/1000}$ 与**总通过率** $1 - (1 - p(L))^{B/L}$，选出最优分配并解释它为什么击败另外两个方案。

### 参考答案与解题过程

#### 题一解答

1. **均值、标准差与优势**：
   - $\bar{r} = \frac{1 + 0 + 0 + 0}{4} = 0.25$；
   - $\sigma_r = \sqrt{0.25 \times 0.75} = \frac{\sqrt{3}}{4} \approx 0.4330$；
   - 标准化优势：$\hat{A}_1 = \frac{0.75}{\sqrt{3}/4} = \sqrt{3} \approx +1.7321$，$\hat{A}_2 = \hat{A}_3 = \hat{A}_4 = \frac{-0.25}{\sqrt{3}/4} = -\frac{\sqrt{3}}{3} \approx -0.5774$。
   - **原版 GRPO 单 token 权重** $\frac{\hat{A}_i}{4 |o_i|}$：
     - $o_1$（对，200）：$\frac{+1.7321}{800} \approx \mathbf{+0.002165}$；
     - $o_2$（错，200）：$\frac{-0.5774}{800} \approx \mathbf{-0.000722}$；
     - $o_3, o_4$（错，800）：$\frac{-0.5774}{3200} \approx \mathbf{-0.000180}$。
   - **DAPO 单 token 权重** $\frac{\hat{A}_i}{\sum_j |o_j|}$（总 token 数 $200+200+800+800 = 2000$）：
     - $o_1$：$\frac{+1.7321}{2000} \approx \mathbf{+0.000866}$；
     - $o_2, o_3, o_4$：$\frac{-0.5774}{2000} \approx \mathbf{-0.000289}$。
   - 对比可见：同为错解，原版 GRPO 给 800-token 长错解 $o_3$ 的单 token 惩罚只有 200-token 短错解 $o_2$ 的 **$1/4$**，导致模型靠拉长废话逃避惩罚；DAPO 则让每个错解 token 承受完全一致的惩罚 $-0.000289$。
2. **Dr. GRPO 单 token 权重** $\frac{r_i - \bar{r}}{G \cdot L_{\max}}$（$G = 4, L_{\max} = 1000$）：
   - $o_1$：$\frac{+0.75}{4000} = \mathbf{+0.0001875}$；
   - $o_2, o_3, o_4$：$\frac{-0.25}{4000} = \mathbf{-0.0000625}$。
3. **难度权重比**：
   $$
   \frac{w(0.95)}{w(0.50)} = \frac{1/\sqrt{0.95 \times 0.05}}{1/\sqrt{0.50 \times 0.50}} = \frac{0.50}{\sqrt{0.0475}} \approx \frac{0.50}{0.2179} \approx \mathbf{2.294}\text{ 倍}.
   $$

#### 题二解答

1. **零均值、初始熵与协方差**：
   - 验证零均值：$\mathbb{E}_\pi[\hat{A}] = 0.6(0.5) + 0.3(-0.5) + 0.1(-1.5) = 0.30 - 0.15 - 0.15 = 0$。
   - 取自然对数：$\log 0.6 \approx -0.5108$，$\log 0.3 \approx -1.2040$，$\log 0.1 \approx -2.3026$。
   - 初始熵：
     $$
     H(\pi) = -(0.6\times(-0.51083) + 0.3\times(-1.20397) + 0.1\times(-2.30259))
     \approx 0.30650 + 0.36119 + 0.23026 = \mathbf{0.8979}\text{ nats}.
     $$
   - 中心化项 $\log\pi(a) + H(\pi)$ 分别为：$+0.3871$、$-0.3060$、$-1.4046$。
   - 协方差：
     $$
     \operatorname{Cov}_\pi(\log\pi, \hat{A})
     = 0.6(0.3871)(0.5) + 0.3(-0.3060)(-0.5) + 0.1(-1.4046)(-1.5)
     \approx 0.1161 + 0.0459 + 0.2107 = \mathbf{+0.3727}.
     $$
2. **一阶预测熵变**：
   $$
   \Delta H_{\text{pred}} = -\eta\,\operatorname{Cov}_\pi(\log\pi, \hat{A}) = -0.1 \times 0.3727 = \mathbf{-0.0373}\text{ nats}.
   $$
3. **精确更新与对比**：
   - 未归一化权重 $\pi(a)e^{0.1 \hat{A}_a}$：
     - $a_1$: $0.6 \times e^{+0.05} \approx 0.6 \times 1.05127 = 0.63076$；
     - $a_2$: $0.3 \times e^{-0.05} \approx 0.3 \times 0.95123 = 0.28537$；
     - $a_3$: $0.1 \times e^{-0.15} \approx 0.1 \times 0.86071 = 0.08607$。
   - 归一化分母 $Z \approx 0.63076 + 0.28537 + 0.08607 = 1.00220$，得新分布 $\pi' \approx (0.6294,\, 0.2847,\, 0.0859)$。
   - 新熵 $H(\pi') \approx \mathbf{0.8599}$ nats，精确熵变 $\Delta H_{\text{exact}} = 0.8599 - 0.8979 = \mathbf{-0.0380}$ nats，与一阶公式预测的 $-0.0373$ 误差不到 $0.001$ nats。

#### 题三解答

1. **数值计算**：
   - **无偏估计量**：
     $$
     \widehat{\mathrm{pass@}2} = 1 - \frac{\binom{5-2}{2}}{\binom{5}{2}} = 1 - \frac{\binom{3}{2}}{\binom{5}{2}} = 1 - \frac{3}{10} = \mathbf{\frac{7}{10} = 0.70}.
     $$
   - **朴素代入估计量**（$\hat{p} = 2/5 = 0.4$）：
     $$
     1 - (1 - 0.4)^2 = 1 - 0.36 = \mathbf{\frac{16}{25} = 0.64}.
     $$
2. **偏差方向证明**：对任意 $k \ge 2$，函数 $g(x) = (1 - x)^k$ 在 $[0, 1)$ 上二阶导 $g''(x) = k(k-1)(1-x)^{k-2} > 0$，故在 $[0, 1]$ 上严格凸。因为 $\hat{p} = c/n$ 是以真实通过率 $p \in (0, 1)$ 为均值的非退化随机变量，由 **Jensen 不等式**，$\mathbb{E}[(1 - \hat{p})^k] > (1 - \mathbb{E}[\hat{p}])^k = (1 - p)^k$，两边取负加 $1$ 立即得到：
   $$
   \mathbb{E}\!\left[1 - (1 - \hat{p})^k\right] < 1 - (1 - p)^k = \mathrm{pass@}k.
   $$
   也就是说，朴素代入估计量**系统性地向下低估**真实 `pass@k`（在上面例子里直接低估了整整 6 个百分点）。

#### 题四解答

1. **Best-of-8 的精确 KL 散度**：
   $$
   D_{\mathrm{KL}}(\pi_{\mathrm{Bo8}} \| \pi_0) = \log 8 - \frac{7}{8} \approx 2.0794 - 0.8750 = \mathbf{1.2044}\text{ nats}.
   $$
2. **Goodhart 峰值求解**：这里 $\alpha = 3.0, \beta = 1.5$。对 $R_{\text{true}}(d) = d(3.0 - 1.5\log d)$ 求导并令其为 $0$：
   $$
   R_{\text{true}}'(d) = 3.0 - 1.5 - 1.5\log d = 1.5(1 - \log d) = 0 \implies \log d^* = 1 \implies d^* = e \approx \mathbf{2.7183}.
   $$
   - 最优 KL 预算：$D_{\mathrm{KL}}^* = (d^*)^2 = e^2 \approx \mathbf{7.3891}$ nats；
   - 最高真实回报：$R_{\text{true}}(d^*) = \beta d^* = 1.5 e \approx \mathbf{4.0774}$；
   - 对应的最优 Best-of-$N$ 采样数：由 $\log N^* - \frac{N^*-1}{N^*} = e^2$，由于 $N^*$ 很大时 $\frac{N^*-1}{N^*} \approx 1$，故 $\log N^* \approx e^2 + 1 \approx 8.3891 \implies N^* \approx e^{8.3891} \approx \mathbf{4{,}399}$。再往上砸更多采样，反而会因为过度迎合代理打分器噪声而掉分。

#### 题五解答

利用公式 $P_{\mathrm{BoN}} = 1 - (1 - p(L))^{B/L}$ 与每千 token 风险率 $h(L) = \frac{-\log(1 - p(L))}{L / 1000}$，逐项计算：
- **方案甲（$L = 1{,}000, N = 12, p = 0.02$）**：
  - 风险率：$h(1000) = \frac{-\log(0.98)}{1} \approx \mathbf{0.0202}$；
  - 总通过率：$1 - 0.98^{12} \approx \mathbf{21.53\%}$。
- **方案乙（$L = 3{,}000, N = 4, p = 0.20$）**：
  - 风险率：$h(3000) = \frac{-\log(0.80)}{3} \approx \frac{0.2231}{3} \approx \mathbf{0.0744}$（最高！）；
  - 总通过率：$1 - 0.80^4 = 1 - 0.4096 = \mathbf{59.04\%}$。
- **方案丙（$L = 12{,}000, N = 1, p = 0.50$）**：
  - 风险率：$h(12000) = \frac{-\log(0.50)}{12} \approx \frac{0.6931}{12} \approx \mathbf{0.0578}$；
  - 总通过率：$1 - 0.50^1 = \mathbf{50.00\%}$。

**结论：方案乙（混搭 $N = 4, L = 3{,}000$）最优，以 $59.04\%$ 胜出。**
原因一目了然：从 $1{,}000$ 拉长到 $3{,}000$ tokens 时，预算只翻了 3 倍，但单链信息量 $-\log(1-p)$ 暴涨了 **11 倍**（跨过了短链解不出题的深度门槛）；而再从 $3{,}000$ 拉长到 $12{,}000$ tokens 时，预算翻了 4 倍，单链信息量只涨了 $0.6931 / 0.2231 \approx 3.11$ 倍，已经进入边际递减区——所以把剩下的 4 倍预算用来跑 4 条独立 3000-token 轨迹，比死磕 1 条 12000-token 长链多赚了整整 9 个百分点。

---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [← 上一章](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/03-%E5%89%8D%E6%B2%BF%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%9E%B6%E6%9E%84%E3%80%81%E7%A8%80%E7%96%8F-MoE-%E4%B8%8E%E9%AB%98%E6%95%88%E6%B3%A8%E6%84%8F%E5%8A%9B%E7%B3%BB%E7%BB%9F/) · [下一章 →](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/05-%E6%99%BA%E8%83%BD%E4%BD%93%E7%B3%BB%E7%BB%9F%E3%80%81Harness-%E5%B7%A5%E7%A8%8B%E4%B8%8E%E4%B8%8A%E4%B8%8B%E6%96%87%E5%8A%A8%E5%8A%9B%E5%AD%A6/)
