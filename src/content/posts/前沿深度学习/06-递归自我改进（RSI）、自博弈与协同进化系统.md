---
title: 前沿深度学习 06｜递归自我改进（RSI）、自博弈与协同进化系统
published: 2026-12-05
description: 为递归自我改进（RSI）补齐底层数学与动力学：自博弈课程的 p=0.5 信号峰值、合成数据模型坍缩的方差递归与可验证过滤逆转、弱到强泛化与极值 Goodhart 选择偏差，以及脚手架-权重双层协同进化与 Amdahl 反馈微分方程。
image: ""
tags:
  - 深度学习
  - 前沿AI
  - RSI
  - 协同进化
category: 深度学习
draft: false
slug: 前沿深度学习/06-递归自我改进（RSI）、自博弈与协同进化系统
lang: zh_CN
---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [← 上一章](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/05-%E6%99%BA%E8%83%BD%E4%BD%93%E7%B3%BB%E7%BB%9F%E3%80%81Harness-%E5%B7%A5%E7%A8%8B%E4%B8%8E%E4%B8%8A%E4%B8%8B%E6%96%87%E5%8A%A8%E5%8A%9B%E5%AD%A6/) · [下一章 →](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/07-GPU-%E6%9E%B6%E6%9E%84%E3%80%81%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96%E4%B8%8E%E5%A4%A7%E8%A7%84%E6%A8%A1%E5%88%86%E5%B8%83%E5%BC%8F%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F/)

## 让 AI 自己造题、自己刷数据、自己做研究，为什么一不小心就从“飞轮”变成“死循环”？

假设你搭了一套全自动递归自我改进（Recursive Self-Improvement, RSI）流水线：让模型自己出编程和数学题、自己采样解题轨迹再拿来微调、让自动化研究员批量跑实验挑优胜者，顺手把外层智能体脚手架（Harness）和底层权重一起往前推。听起来像永动机，但只要把数字代进公式，你会立刻撞上四道硬墙：

1. **自博弈出题的“零梯度悬崖”**：如果出题器给出的题目太难（通过率 $p=0$）或太简单（$p=1$），GRPO 组内所有采样奖励完全一样，策略梯度严格等于 $0$；哪怕 $p=0.05$，每组采 $8$ 条轨迹也有 $66\%$ 的概率全军覆没、算力直接打水漂。
2. **合成数据的“指数窒息”**：哪怕每一代都老老实实用 $n=50$ 条合成样本重新拟合高维分布（先看最简单的一维高斯），不掺真实数据也不做验证过滤，跑 $30$ 代后分布方差就缩水到 $(49/50)^{30} \approx 54.5\%$，跑 $100$ 代只剩 $13.3\%$——模型坍缩成一个偏离真值很远的单点。
3. **自动研究的“赢家诅咒”**：让自动研究员在一张标准误 $\sigma = 1.0\%$ 的验证集上连试 $K = 100$ 个其实毫无真实提升（$\Delta^{\text{true}} = 0$）的改动，单靠挑最高分就能凭空变出 $+2.5\%$ 的“重大突破”。
4. **研发闭环的“Amdahl 天花板”**：哪怕 AI 把 $f=80\%$ 的写代码和跑小实验提速了 $52\times$，只要剩下 $20\%$ 的人工评审、芯片算力或验证链路没加速，整体吞吐量也会被死死按在 $4.64\times$，永远冲不破 $5\times$。

博客里的 [AI/RSI 阅读笔记系列](/posts/ai/rsi/01-%E5%BD%93ai%E6%9E%84%E5%BB%BA%E8%87%AA%E8%BA%AB/) 已经整理了 Anthropic 报告、自动化弱到强研究员（AAR）实验和关键口径。这一章不重复论文摘要，而是把它们底下那四块**硬核数学骨架**一步不跳地推出来：自博弈课程的 $p=0.5$ 信号峰值、合成数据坍缩的精确方差递归与两条逃逸路线、弱到强泛化的表征几何与极值 Goodhart 偏差，以及脚手架-权重双层协同进化和带 Amdahl 瓶颈的宏观 RSI 微分方程。

---

## 1．自博弈与非对称课程自举：为什么学习信号在 $p=0.5$ 处见顶？

2025–2026 年的推理模型（例如 Absolute Zero Reasoner、自博弈代码与 Lean 定理证明系统）都在做同一件事：**摆脱人类题库，让系统自己生成“刚好卡在能力边缘”的带验证题目**。这件事本质上是一个双玩家非对称博弈（Proposer–Solver Game）。

### Proposer–Solver 双人博弈建模

把系统拆成两个策略（可以是两个独立模型，也可以是共享同一套权重、用不同提示词扮演两个角色）：

- **出题者（Proposer）$\pi_\phi(q)$**：生成任务 $q$（比如一段带输入输出断言的 Python 推理任务，或一条可被形式化内核检查的定理命题）；
- **解题者（Solver）$\pi_\theta(y \mid q)$**：针对题目 $q$ 采样解答 $y$，交给外部确定性验证器 $V(q, y) \in \{0, 1\}$ 打分（通过给 $1$，失败给 $0$）。

记解题者在题目 $q$ 上的真实通过率为 $p_\theta(q) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid q)}[V(q, y)] \in [0, 1]$。两方的目标函数设计得**故意不对称**：

- **解题者最大化正确率**：
  $$
  \max_\theta\; J_{\text{sol}}(\theta, \phi) = \mathbb{E}_{q \sim \pi_\phi}\big[p_\theta(q)\big].
  $$
- **出题者最大化“可学习性（Learnability）”**：
  $$
  \max_\phi\; J_{\text{prop}}(\phi, \theta) = \mathbb{E}_{q \sim \pi_\phi}\big[U_{\text{prop}}(q)\big], \qquad U_{\text{prop}}(q) = p_\theta(q)\big(1 - p_\theta(q)\big).
  $$

（注：有的实现像 Absolute Zero 对 $0 < p < 1$ 用 $1 - p$ 而在 $p \in \{0, 1\}$ 强制置 $0$，目的是更偏爱偏难但仍能做对的题；而平滑对称的 $p(1-p)$ 正好把两个零点与中间峰包进同一个二次函数里。）

### 零跳步证明：为什么 $p(q) = 1/2$ 同时拉满方差、有效组率与 GRPO 信噪比？

从三个越来越深的层次看 $p = 1/2$ 为什么是自博弈课程的黄金工作点。

#### 第 1 层：伯努利奖励方差在 $p=1/2$ 处见顶

单次采样的验证结果 $R = V(q, y) \sim \mathrm{Bernoulli}(p)$，其方差为：

$$
\mathrm{Var}(R) = \mathbb{E}[R^2] - (\mathbb{E}[R])^2 = p - p^2 = p(1-p).
$$

对 $p$ 求一阶和二阶导：

$$
\frac{d}{dp}\big[p(1-p)\big] = 1 - 2p = 0 \implies p^* = \frac{1}{2}, \qquad \frac{d^2}{dp^2}\big[p(1-p)\big] = -2 < 0.
$$

最大方差为 $1/4$；而在 $p=0$ 或 $p=1$ 处方差归零，奖励变成常数，策略梯度里的对比信号彻底消失。

#### 第 2 层：GRPO 的“非退化组概率”在 $p=1/2$ 处严格最大

回顾 [前沿深度学习 04 · RLVR](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/04-%E5%89%8D%E6%B2%BF%E6%8E%A8%E7%90%86%E3%80%81RLVR-%E4%B8%8E%E6%B5%8B%E8%AF%95%E6%97%B6%E7%AE%97%E5%8A%9B%E6%89%A9%E5%B1%95/) 与 [优化与强化学习 02 · 策略梯度](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/02-%E7%AD%96%E7%95%A5%E6%A2%AF%E5%BA%A6%E3%80%81%E9%87%8D%E8%A6%81%E6%80%A7%E9%87%87%E6%A0%B7%E4%B8%8E%E6%8E%A7%E5%88%B6%E5%8F%98%E9%87%8F%E6%96%B9%E5%B7%AE%E7%BC%A9%E5%87%8F/)：对一道题 $q$ 独立采样 $G \ge 2$ 条轨迹 $y_1, \dots, y_G \sim \pi_\theta(\cdot \mid q)$，拿到二值奖励 $r_1, \dots, r_G \in \{0, 1\}$。记通过条数 $k = \sum_{i=1}^G r_i \sim \mathrm{Binomial}(G, p)$，组内通过率 $\hat{p} = k / G$。

当 $k = 0$（全错，概率 $(1-p)^G$）或 $k = G$（全对，概率 $p^G$）时，每条样本的中心化优势 $r_i - \hat{p} \equiv 0$，**整组梯度严格等于 $0$**。因此，这一组轨迹能产生非零学习信号的精确概率是：

$$
\boxed{
P_{\text{eff}}(p; G) = 1 - p^G - (1 - p)^G.
}
$$

对 $p \in (0, 1)$ 求导检查单峰性：

$$
\frac{d P_{\text{eff}}}{dp} = -G p^{G-1} + G(1 - p)^{G-1} = 0 \iff p^{G-1} = (1 - p)^{G-1} \iff p^* = \frac{1}{2},
$$

且二阶导数对所有 $p \in (0, 1)$ 严格为负：

$$
\frac{d^2 P_{\text{eff}}}{dp^2} = -G(G - 1)\big[p^{G-2} + (1 - p)^{G-2}\big] < 0.
$$

所以对任意组大小 $G \ge 2$，$p = 1/2$ 都是非退化组概率的唯一全局最大值点。

#### 第 3 层：策略梯度与 GRPO 的梯度信噪比（SNR）

光有非零梯度还不够，我们还关心**真实信号平方与随机噪声方差的比值（SNR）**。记单条轨迹的得分函数（score vector）为 $s(y) = \nabla_\theta \log \pi_\theta(y \mid q) \in \mathbb{R}^d$，分别记做对轨迹与做错轨迹的条件均值得分：

$$
\mu_+ = \mathbb{E}[s(y) \mid R = 1], \qquad \mu_- = \mathbb{E}[s(y) \mid R = 0], \qquad \Delta\mu = \mu_+ - \mu_-.
$$

因为得分函数全期望恒为零（$\mathbb{E}[s(y)] = p\mu_+ + (1-p)\mu_- = 0$），立刻解出：

$$
\mu_+ = (1 - p)\Delta\mu, \qquad \mu_- = -p\Delta\mu.
$$

于是真实梯度可以极其干净地写成：

$$
g_{\text{true}}(q) = \nabla_\theta p_\theta(q) = \mathbb{E}[R\, s(y)] = p\mu_+ = p(1 - p)\Delta\mu.
$$

在高维大模型里，同为“做对”或“做错”的轨迹之间存在大量措辞、变量名和推导路径的随机差异。把得分分解为 $s(y) = \mu_R + \varepsilon$，其中 $\mathbb{E}[\varepsilon \mid R] = 0$，且类内噪声总方差 $\sigma_s^2 = \mathrm{tr}(\mathrm{Cov}(\varepsilon \mid R)) \gg \|\Delta\mu\|^2$ 占主导。

1. **无标准差归一化的策略梯度（如精确基线 REINFORCE / Dr.GRPO）**：$\hat{g} = \frac{1}{G}\sum_{i=1}^G (r_i - p)s(y_i)$。
   - 信号模平方：$\|\mathbb{E}[\hat{g}]\|^2 = p^2(1-p)^2 \|\Delta\mu\|^2$；
   - 主导噪声总方差：$\frac{1}{G}\mathbb{E}[(R - p)^2]\,\sigma_s^2 = \frac{p(1-p)}{G}\sigma_s^2$；
   - 两者相除，立得：
     $$
     \boxed{
     \mathrm{SNR}_{\text{PG}}(p; G) \approx G\, p(1 - p)\,\frac{\|\Delta\mu\|^2}{\sigma_s^2}.
     }
     $$
2. **带组内标准差归一化的标准 GRPO**：当 $0 < k < G$ 时，$\hat{A}_i = \frac{r_i - \hat{p}}{\sqrt{\hat{p}(1-\hat{p})}}$（退化组 $k \in \{0, G\}$ 时 $\hat{A}_i = 0$）。
   条件在任意非退化通过数 $k \in \{1, \dots, G-1\}$ 上，有 $k$ 条正样本（优势 $\sqrt{\frac{1-\hat{p}}{\hat{p}}}$）和 $G-k$ 条负样本（优势 $-\sqrt{\frac{\hat{p}}{1-\hat{p}}}$）：
   $$
   \mathbb{E}[\hat{g}_{\text{GRPO}} \mid k]
   = \frac{k}{G}\sqrt{\frac{1-\hat{p}}{\hat{p}}}\mu_+ - \frac{G-k}{G}\sqrt{\frac{\hat{p}}{1-\hat{p}}}\mu_-
   = \sqrt{\hat{p}(1-\hat{p})}\,\mu_+ - \sqrt{\hat{p}(1-\hat{p})}\,\mu_-
   = \sqrt{\hat{p}(1-\hat{p})}\,\Delta\mu.
   $$
   再看条件在 $0 < k < G$ 时的类内噪声：因为组内归一化保证了 $\frac{1}{G}\sum_{i=1}^G \hat{A}_i^2 = \hat{p}\cdot\frac{1-\hat{p}}{\hat{p}} + (1-\hat{p})\cdot\frac{\hat{p}}{1-\hat{p}} = 1$ 恒成立，所以每个非退化组的噪声方差恰好是 $\frac{\sigma_s^2}{G}$，乘上非退化概率 $P_{\text{eff}}(p; G)$ 即为无条件噪声方差。于是 GRPO 的信噪比为：
   $$
   \boxed{
   \mathrm{SNR}_{\text{GRPO}}(p; G) \approx \underbrace{\frac{G\big(\mathbb{E}[\sqrt{\hat{p}(1-\hat{p})}]\big)^2}{1 - p^G - (1-p)^G}}_{\text{记作 } \Phi_G(p)} \cdot \frac{\|\Delta\mu\|^2}{\sigma_s^2}
   \xrightarrow{G \to \infty} G\, p(1-p)\,\frac{\|\Delta\mu\|^2}{\sigma_s^2}.
   }
   $$

**手算 + 精确验算对比（取常见组大小 $G = 8$）：**

| 解题通过率 $p$ | 奖励方差 $p(1-p)$ | GRPO 有效组率 $P_{\text{eff}}(p;8)$ | 期望信号因子 $\mathbb{E}[\sqrt{\hat{p}(1-\hat{p})}]$ | GRPO 信噪比因子 $\Phi_8(p)$ |
| --- | --- | --- | --- | --- |
| $0.05$ 或 $0.95$ | $0.0475$ | $33.66\%$（三分之二算力浪费） | $0.1175$ | $0.3280$ |
| $0.10$ 或 $0.90$ | $0.0900$ | $56.95\%$ | $0.2095$ | $0.6165$ |
| $0.25$ 或 $0.75$ | $0.1875$ | $89.99\%$ | $0.3799$ | $1.2830$ |
| **$0.50$** | **$0.2500$** | **$99.22\%$** | **$0.4639$** | **$1.7353$** |

把题目难度从 $p=0.05$ 调到 $p=0.50$，有效组率翻了近 $3$ 倍，**梯度信噪比直接暴涨 $5.3$ 倍**。这就是为什么所有前沿自博弈系统都要费尽心思把出题分布锚定在 $p \approx 0.5$ 的“最近发展区（Zone of Proximal Development）”上。

### 自博弈的相变：能力前沿推进 vs 退化极限环与合谋（Collusion）

既然出题者只追 $U_{\text{prop}}(q) = p_\theta(q)(1-p_\theta(q))$，这套博弈一定会把系统推向更高智能吗？**远远不是。** 它有两条截然不同的演化分岔：

1. **正向前沿推进（Capability Frontier Bootstrapping）**：
   前提是任务空间 $\mathcal{Q}$ 拥有真正的组合深度，且验证器 $V(q, y)$ 锚定在不可欺骗的外部语义上（Python 解释器执行、Lean 类型检查器、物理仿真器）。此时，每当解题者在当前前沿题 $q_t$ 上练熟、通过率从 $0.5$ 爬向 $0.95$，出题者在这批题上的收益 $p(1-p)$ 就会从 $0.25$ 暴跌到 $0.0475$，被迫沿着复杂度梯度去构造更深的新题 $q_{t+1}$——能力前沿像波浪一样被持续外推。
2. **退化与合谋的两个反例**：
   - **反例 A（纯噪声硬币题）**：如果出题者被允许构造带歧义或不可预测的题（例如“猜一个随机生成的奇偶哈希位”），解题者无论怎么学，通过率永远钉死在 $p_\theta(q) \equiv 0.5$。出题者躺着拿满分 $U_{\text{prop}} = 0.25$，解题者的信号差 $\Delta\mu = 0$——**整个系统在最高奖励下学到零知识**！因此，纯 $p(1-p)$ 必须配合**确定性可解性约束**（同一输入必有唯一确定真值，或加上“多步验证通过但单步失败”的学习增益奖励）。
   - **反例 B（可检验垃圾题与极限环）**：就算每道题都确定性可验证，如果出题者和解题者在一个没有外部实用约束的封闭沙箱里互卷，出题者完全可以发明“数一串乱码第 17 个字符的 ASCII 码模 2”或者语法极度怪异的套娃代码。解题者刚记住这种模板、出题者就换个毫无迁移价值的语法陷阱，两方在无意义的任务流形上绕出**闭合极限环**（和 [优化与强化学习 04](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/04-%E5%8F%8C%E5%B1%82%E4%BC%98%E5%8C%96%E3%80%81Stackelberg-%E5%8D%9A%E5%BC%88%E4%B8%8E%E5%8D%8F%E5%90%8C%E8%BF%9B%E5%8C%96%E5%8A%A8%E5%8A%9B%E5%AD%A6/) 里的极小极大绕圈同源）——内部指标漂亮，外部真实任务一分不涨。

### 工程落地：Absolute Zero 风格 Proposer–Solver 闭环训练伪代码

要把上面的博弈跑成稳定系统、同时封死反例 A（随机噪声题）和反例 B（退化垃圾题），关键在于三道工程防线：**三模态任务闭环（演绎 Deduction / 溯因 Abduction / 归纳 Induction）**、**沙箱 2× 重放确定性校验器**、以及**共享权重双角色 GRPO 更新**。下面给出可直接映射为生产代码的完整训练循环：

```python
import ast, hashlib, json, subprocess
from collections import deque
from dataclasses import dataclass
import torch
import torch.nn.functional as F

MODES = ("deduction", "abduction", "induction")  # 演绎(f,x->y) / 溯因(f,y->x) / 归纳({x_i,y_i}->f)
BANNED_IMPORTS = {"random", "time", "datetime", "os", "sys", "socket", "urllib", "secrets", "uuid"}


@dataclass
class Task:
    mode: str           # deduction | abduction | induction
    program: str        # 纯确定性 Python 函数源码 `def solve(x): ...`
    inp: str            # JSON 序列化输入（induction 模式下为多组 (x_k, y_k)）
    out: str            # 沙箱重放验证后的唯一规范输出
    fingerprint: str    # AST 规范化哈希，防重复刷题


def run_in_sandbox(program: str, inp_json: str, timeout_s: float = 1.5, hash_seed: int = 0):
    """在禁用网络/I/O、限制内存与时间的隔离子进程里执行纯函数。"""
    runner = (
        "import json, resource\n"
        "resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))\n"
        f"{program}\n"
        f"x = json.loads({inp_json!r})\n"
        "print(json.dumps(solve(x), sort_keys=True))\n"
    )
    try:
        proc = subprocess.run(
            ["python3", "-I", "-S", "-c", runner],
            capture_output=True, text=True, timeout=timeout_s,
            env={"PYTHONHASHSEED": str(hash_seed)},
        )
        return (proc.returncode == 0), proc.stdout.strip()
    except subprocess.TimeoutExpired:
        return False, ""


def validate_proposal(raw_proposal: dict, seen_hashes: set[str]) -> Task | None:
    """四道硬闸门：语法/AST白名单 + 超时沙箱 + 2×重放确定性校验 + 去重。"""
    mode, prog, inp = raw_proposal.get("mode"), raw_proposal.get("program", ""), raw_proposal.get("inp", "")
    if mode not in MODES or len(prog) > 2048:
        return None
    # 1) AST 静态安全与确定性检查（封死显式随机源与外部 I/O）
    try:
        tree = ast.parse(prog)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = {a.name.split(".")[0] for a in node.names}
            if getattr(node, "module", None):
                names.add(node.module.split(".")[0])
            if names & BANNED_IMPORTS:
                return None
    # 2) 2× 隔离重放确定性校验（不同 PYTHONHASHSEED，直接击毙反例 A 的随机硬币题）
    ok1, out1 = run_in_sandbox(prog, inp, timeout_s=1.5, hash_seed=17)
    ok2, out2 = run_in_sandbox(prog, inp, timeout_s=1.5, hash_seed=99991)
    if not (ok1 and ok2) or out1 != out2 or not out1:
        return None
    # 3) 规范化 AST 指纹去重（缓解反例 B 的模板复读）
    fp = hashlib.sha256((mode + "|" + ast.dump(tree, include_attributes=False) + "|" + inp).encode()).hexdigest()
    if fp in seen_hashes:
        return None
    seen_hashes.add(fp)
    return Task(mode=mode, program=prog, inp=inp, out=out1, fingerprint=fp)


def verify_solution(task: Task, pred: str) -> float:
    """外部确定性验证器 V(q, y) ∈ {0, 1}。"""
    if task.mode == "deduction":
        return 1.0 if pred.strip() == task.out else 0.0
    elif task.mode == "abduction":
        ok, out = run_in_sandbox(task.program, pred, timeout_s=1.5, hash_seed=17)
        return 1.0 if (ok and out == task.out) else 0.0
    else:  # induction: 验证综合出的函数在全部隐藏 (x_k, y_k) 断言上 100% 确定性通过
        pairs = json.loads(task.inp)
        return 1.0 if all(run_in_sandbox(pred, json.dumps(x))[1] == json.dumps(y, sort_keys=True) for x, y in pairs) else 0.0


def absolute_zero_step(policy, ref_policy, optimizer, buffer: dict[str, deque], seen_hashes: set[str],
                       G_sol: int = 8, B_prop: int = 16, beta_kl: float = 0.02, clip_eps: float = 0.2):
    """共享权重 π_θ 的单步 Absolute Zero Proposer–Solver GRPO 训练循环。"""
    prop_trajs, prop_rewards = [], []
    sol_groups = []  # 元素为 (prompt, responses[G], rewards[G])

    # ---------- 阶段 1: Proposer 出题 + 沙箱确定性检验 + Solver 采样测通过率 ----------
    for _ in range(B_prop):
        mode = MODES[len(prop_trajs) % len(MODES)]
        seed_demos = list(buffer[mode])[-4:]                     # 从历史缓冲采样参考样例维持复杂度梯度
        p_prompt = format_proposer_prompt(mode, seed_demos)
        p_traj, raw_proposal = policy.generate_proposal(p_prompt)
        task = validate_proposal(raw_proposal, seen_hashes)
        if task is None:
            prop_trajs.append((p_prompt, p_traj))
            prop_rewards.append(-1.0)                            # 语法/超时/非确定性提案直接给格式负惩罚
            continue

        # Solver 对该题独立采样 G_sol=8 条轨迹，估计经验通过率 p_hat
        s_prompt = format_solver_prompt(task)
        y_list = policy.generate_batch(s_prompt, n=G_sol)
        r_sol = torch.tensor([verify_solution(task, y) for y in y_list], dtype=torch.float32)
        p_hat = r_sol.mean().item()

        # 双边不对称奖励：0 < p_hat < 1 才入池并奖励偏难可解题；p_hat ∈ {0, 1} 置零防退化
        if 0.0 < p_hat < 1.0:
            r_prop = 1.0 - p_hat                                 # Absolute Zero 风格（对称版可用 4*p_hat*(1-p_hat)）
            buffer[mode].append(task)
            sol_groups.append((s_prompt, y_list, r_sol))         # 仅保留非退化组，避免零梯度算力空转
        else:
            r_prop = 0.0                                         # 太简单(p=1)或做不出(p=0)一律零奖
        prop_trajs.append((p_prompt, p_traj))
        prop_rewards.append(r_prop)

    # ---------- 阶段 2: 共享策略 GRPO 联合更新（Proposer 组 + Solver 非退化组） ----------
    all_samples = []  # (prompt, traj, advantage)
    # 2a) Proposer 组内优势归一化
    r_p = torch.tensor(prop_rewards, dtype=torch.float32)
    adv_p = (r_p - r_p.mean()) / (r_p.std(unbiased=False) + 1e-6)
    for (p_prompt, p_traj), a in zip(prop_trajs, adv_p):
        all_samples.append((p_prompt, p_traj, a.item()))
    # 2b) Solver 逐题组内优势归一化（已筛除 k=0 与 k=G_sol 的零梯度退化组）
    for s_prompt, y_list, r_s in sol_groups:
        adv_s = (r_s - r_s.mean()) / (r_s.std(unbiased=False) + 1e-6)
        for y, a in zip(y_list, adv_s):
            all_samples.append((s_prompt, y, a.item()))

    # 2c) Clipped GRPO + 参考策略 KL 锚点（抑制语言漂移与反例 B 语法怪圈）
    loss = torch.tensor(0.0, device=policy.device)
    for prompt, traj, adv in all_samples:
        logp_new = policy.seq_logprob(prompt, traj)
        with torch.no_grad():
            logp_old = policy.cached_old_logprob(prompt, traj)
            logp_ref = ref_policy.seq_logprob(prompt, traj)
        ratio = torch.exp(logp_new - logp_old)
        surr = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
        kl = (torch.exp(logp_ref - logp_new) - (logp_ref - logp_new) - 1.0)  # Schulman 非负 k3 估计
        loss = loss + (-surr + beta_kl * kl) / max(len(all_samples), 1)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()
```

注意代码里两个容易被论文摘要略过、但线上决定成败的细节：
1. **`PYTHONHASHSEED` 隔离 2× 重放**：哪怕代码里没 `import random`，Python 集合遍历顺序或 `hash()` 依然依赖进程哈希种子；用两个不同种子重放并要求输出字节级一致，才能彻底堵死反例 A 的隐藏随机性漏洞。
2. **退化组（$p_{\text{hat}} \in \{0, 1\}$）不进 `sol_groups` 但保留在 `prop_rewards` 里**：Solver 跳过零梯度组省去反向传播开销，Proposer 却必须收到 `r_prop = 0.0`（或非法提案 `-1.0`）的负相对优势，才能被梯度稳稳推回 $p \approx 0.5$ 的最近发展区。

---

## 2．合成数据与模型坍缩动力学：精确递归方程与两条逃逸路线

自博弈解决了“题从哪来”，下一个躲不开的问题是：**模型拿自己生成的合成数据一轮轮继续训自己，为什么有时会彻底傻掉（Model Collapse），有时却能越训越强？**

先用 Shumailov 等人（Nature, 2024）最经典的一维高斯自训练模型把“坍缩”算到小数点后四位，再证明两条能逆转坍缩的逃逸路线。

### 一维高斯递归自训练：零跳步精确推导

假设真实世界的数据服从一维高斯分布 $X^{(0)} \sim \mathcal{N}(\mu_0, \sigma_0^2)$。记第 $0$ 代参数为 $(\hat{\mu}_0, \hat{\sigma}_0^2) = (\mu_0, \sigma_0^2)$。

在第 $t = 1, 2, \dots$ 代，我们不再接触真实世界，而是从上一代拟合出的模型 $\mathcal{N}(\hat{\mu}_{t-1}, \hat{\sigma}_{t-1}^2)$ 里独立采样 $n \ge 2$ 个合成样本 $X_1^{(t)}, \dots, X_n^{(t)}$，再用极大似然估计（MLE）重新拟合新一代参数：

$$
\hat{\mu}_t = \frac{1}{n}\sum_{i=1}^n X_i^{(t)}, \qquad
\hat{\sigma}_t^2 = \frac{1}{n}\sum_{i=1}^n \big(X_i^{(t)} - \hat{\mu}_t\big)^2.
$$

记截至第 $t-1$ 代的历史信息流为 $\mathcal{F}_{t-1} = \sigma(\hat{\mu}_0, \hat{\sigma}_0^2, \dots, \hat{\mu}_{t-1}, \hat{\sigma}_{t-1}^2)$。

#### 第 1 步：方差的指数坍缩

先把样本平方和按“加减上一代均值 $\hat{\mu}_{t-1}$”做完全平方拆开：

$$
\begin{aligned}
\sum_{i=1}^n \big(X_i^{(t)} - \hat{\mu}_t\big)^2
&= \sum_{i=1}^n \big[(X_i^{(t)} - \hat{\mu}_{t-1}) - (\hat{\mu}_t - \hat{\mu}_{t-1})\big]^2 \\
&= \sum_{i=1}^n \big(X_i^{(t)} - \hat{\mu}_{t-1}\big)^2 - 2(\hat{\mu}_t - \hat{\mu}_{t-1})\underbrace{\sum_{i=1}^n (X_i^{(t)} - \hat{\mu}_{t-1})}_{=\, n(\hat{\mu}_t - \hat{\mu}_{t-1})} + n(\hat{\mu}_t - \hat{\mu}_{t-1})^2 \\
&= \sum_{i=1}^n \big(X_i^{(t)} - \hat{\mu}_{t-1}\big)^2 - n(\hat{\mu}_t - \hat{\mu}_{t-1})^2.
\end{aligned}
$$

条件在 $\mathcal{F}_{t-1}$ 上取期望：每个 $X_i^{(t)} - \hat{\mu}_{t-1}$ 的方差都是 $\hat{\sigma}_{t-1}^2$，而样本均值偏差 $\hat{\mu}_t - \hat{\mu}_{t-1}$ 的方差是 $\hat{\sigma}_{t-1}^2 / n$。代进去再同除以 $n$：

$$
\mathbb{E}\big[\hat{\sigma}_t^2 \;\big|\; \mathcal{F}_{t-1}\big]
= \frac{1}{n}\left(n\hat{\sigma}_{t-1}^2 - n \cdot \frac{\hat{\sigma}_{t-1}^2}{n}\right)
= \frac{n - 1}{n}\hat{\sigma}_{t-1}^2.
$$

套用全期望公式（Tower Law）对 $t$ 做递推，立刻得到精确闭式解：

$$
\boxed{
\mathbb{E}\big[\hat{\sigma}_t^2\big] = \left(\frac{n - 1}{n}\right)^t \sigma_0^2 \xrightarrow{t \to \infty} 0.
}
$$

**千万别以为这只是 MLE 除以 $n$ 而不是 $n-1$ 惹的祸！** 哪怕你把估计量换成严格无偏的 Bessel 修正方差 $s_t^2 = \frac{1}{n-1}\sum_{i=1}^n (X_i^{(t)} - \hat{\mu}_t)^2$，虽然期望 $\mathbb{E}[s_t^2] = \sigma_0^2$ 表面上恒定不变，但每一步的乘性比例 $W_t = \frac{s_t^2}{s_{t-1}^2} \sim \frac{\chi^2_{n-1}}{n-1}$ 满足 $\mathbb{E}[W_t] = 1$ 且非退化；由严格凸的 Jensen 不等式：

$$
\mathbb{E}\big[\log W_t\big] < \log \mathbb{E}[W_t] = \log 1 = 0.
$$

也就是说，$\log s_t^2 = \log \sigma_0^2 + \sum_{j=1}^t \log W_j$ 是一个**带严格负漂移的随机游走**！由大数定律，$\log s_t^2 \to -\infty$ 几乎必然发生，所以**单次运行照样以概率 $1$ 坍缩到 $s_t^2 \to 0$**（期望能维持 $\sigma_0^2$ 全靠极少数方差爆炸的极端路径硬撑）。

#### 第 2 步：均值的随机游走与总方差守恒律

回到 MLE 递归，把均值写成增量之和：$\hat{\mu}_t = \mu_0 + \sum_{j=1}^t \xi_j$，其中 $\xi_j = \hat{\mu}_j - \hat{\mu}_{j-1}$。检查两个条件矩：

- $\mathbb{E}[\xi_j \mid \mathcal{F}_{j-1}] = 0$，所以 $\{\xi_j\}$ 是一个**鞅差序列**（[优化与强化学习 03](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/03-%E9%9E%85%E3%80%81%E5%81%9C%E6%97%B6%E3%80%81%E6%8C%81%E7%BB%AD-PAC-%E6%B3%9B%E5%8C%96%E7%95%8C%E4%B8%8E%E6%AC%A1%E6%A8%A1%E6%8E%A2%E7%B4%A2/) 第 1 节证明了鞅差序列虽不独立，但方差照样精确相加！）；
- $\mathrm{Var}(\xi_j \mid \mathcal{F}_{j-1}) = \frac{\hat{\sigma}_{j-1}^2}{n}$，取全期望得 $\mathrm{Var}(\xi_j) = \frac{1}{n}\mathbb{E}[\hat{\sigma}_{j-1}^2] = \frac{\sigma_0^2}{n}\left(\frac{n-1}{n}\right)^{j-1}$。

把 $j = 1, \dots, t$ 的方差直接相加，用等比数列求和公式：

$$
\begin{aligned}
\mathrm{Var}(\hat{\mu}_t)
&= \sum_{j=0}^{t-1} \frac{\sigma_0^2}{n}\left(\frac{n-1}{n}\right)^j
= \frac{\sigma_0^2}{n} \cdot \frac{1 - \left(\frac{n-1}{n}\right)^t}{1 - \frac{n-1}{n}} \\
&= \boxed{\sigma_0^2\left(1 - \left(\frac{n - 1}{n}\right)^t\right).}
\end{aligned}
$$

把这两条框起来的公式加在一起，会冒出一条非常漂亮的**方差守恒律**：

$$
\mathbb{E}\big[\hat{\sigma}_t^2\big] + \mathrm{Var}(\hat{\mu}_t) \equiv \sigma_0^2.
$$

物理含义一眼看穿：随着世代 $t$ 推进，模型**内部的多样性 $\hat{\sigma}_t^2$ 被一滴不剩地转化成了“最终坍缩位置 $\hat{\mu}_\infty$ 相对真值 $\mu_0$ 的随机漂移”**。最后模型会以极高的自信（方差 $\to 0$）死锁在一个随机偏离真值 $1\sim 2$ 个标准差的错误单点上。

**手算数值验算（$n = 50,\; \sigma_0^2 = 1.0$）：**

- $t = 10$ 代：$\mathbb{E}[\hat{\sigma}_{10}^2] = 0.98^{10} \approx \mathbf{0.8171}$，$\mathrm{Var}(\hat{\mu}_{10}) \approx \mathbf{0.1829}$；
- $t = 30$ 代：$\mathbb{E}[\hat{\sigma}_{30}^2] = 0.98^{30} \approx \mathbf{0.5455}$，$\mathrm{Var}(\hat{\mu}_{30}) \approx \mathbf{0.4545}$；
- $t = 100$ 代：$\mathbb{E}[\hat{\sigma}_{100}^2] = 0.98^{100} \approx \mathbf{0.1326}$，$\mathrm{Var}(\hat{\mu}_{100}) \approx \mathbf{0.8674}$；
- $t = 200$ 代：$\mathbb{E}[\hat{\sigma}_{200}^2] = 0.98^{200} \approx \mathbf{0.0176}$，$\mathrm{Var}(\hat{\mu}_{200}) \approx \mathbf{0.9824}$（几乎全盘坍缩）。

### 逃逸路线 A：新鲜真实数据混合 / 数据累积（Data Accumulation）

怎么止血？第一条路是**不扔掉真实锚点**：每一代固定把总样本 $n$ 按比例 $\alpha \in (0, 1)$ 拆成 $n_0 = \alpha n$ 条来自真实分布 $\mathcal{N}(\mu_0, \sigma_0^2)$ 的新鲜样本 $X_{0,i}$，加上 $n_1 = (1-\alpha)n$ 条来自上一代模型的合成样本 $X_{1,j} \sim \mathcal{N}(\hat{\mu}_{t-1}, \hat{\sigma}_{t-1}^2)$，合起来做 MLE 拟合。

记 $s_t = \mathbb{E}[\hat{\sigma}_t^2]$、$v_t = \mathrm{Var}(\hat{\mu}_t)$。一步步拆开两组样本均值 $\bar{X}_0, \bar{X}_1$ 与总均值 $\hat{\mu}_t = \alpha\bar{X}_0 + (1-\alpha)\bar{X}_1$：

1. **均值方差递归**：由全方差公式，$\mathbb{E}[\hat{\mu}_t \mid \mathcal{F}_{t-1}] = \alpha\mu_0 + (1-\alpha)\hat{\mu}_{t-1}$ 的方差是 $(1-\alpha)^2 v_{t-1}$；而条件方差为 $\alpha^2\frac{\sigma_0^2}{\alpha n} + (1-\alpha)^2\frac{\hat{\sigma}_{t-1}^2}{(1-\alpha)n} = \frac{\alpha\sigma_0^2 + (1-\alpha)\hat{\sigma}_{t-1}^2}{n}$。于是：
   $$
   v_t = (1 - \alpha)^2 v_{t-1} + \frac{\alpha\sigma_0^2 + (1-\alpha)s_{t-1}}{n}.
   $$
2. **拟合方差递归**：按方差分析（ANOVA）把总平方和拆成“组内 + 组间”：
   $$
   \sum_{i=1}^{n_0}(X_{0,i} - \hat{\mu}_t)^2 + \sum_{j=1}^{n_1}(X_{1,j} - \hat{\mu}_t)^2
   = \sum_{i=1}^{n_0}(X_{0,i} - \bar{X}_0)^2 + \sum_{j=1}^{n_1}(X_{1,j} - \bar{X}_1)^2 + n\alpha(1-\alpha)(\bar{X}_0 - \bar{X}_1)^2.
   $$
   条件在 $\mathcal{F}_{t-1}$ 上取期望并除以 $n$：组内项贡献 $\frac{n_0 - 1}{n}\sigma_0^2 + \frac{n_1 - 1}{n}\hat{\sigma}_{t-1}^2$，组间项贡献 $\alpha(1-\alpha)\!\left((\mu_0 - \hat{\mu}_{t-1})^2 + \frac{\sigma_0^2}{\alpha n} + \frac{\hat{\sigma}_{t-1}^2}{(1-\alpha)n}\right)$。把 $\sigma_0^2$ 与 $\hat{\sigma}_{t-1}^2$ 的系数分别合并（注意 $\frac{\alpha n - 1 + 1 - \alpha}{n} = \alpha\frac{n-1}{n}$！），再取全期望，得：
   $$
   s_t = \frac{n-1}{n}\big(\alpha\sigma_0^2 + (1-\alpha)s_{t-1}\big) + \alpha(1-\alpha)v_{t-1}.
   $$
3. **奇迹般的守恒与精确稳态**：把两条式子一加，$s_t + v_t = \alpha\sigma_0^2 + (1-\alpha)(s_{t-1} + v_{t-1})$。因为初值 $s_0 + v_0 = \sigma_0^2$，**对任意 $t$ 和任意 $\alpha$ 都恒有 $v_t = \sigma_0^2 - s_t$**！代入 $s_t$ 方程令 $s_t = s_{t-1} = s_\infty$，直接解出严格大于零的稳态方差：
   $$
   \boxed{
   s_\infty = \frac{\alpha(2 - \alpha) - \dfrac{\alpha}{n}}{\alpha(2 - \alpha) + \dfrac{1 - \alpha}{n}}\,\sigma_0^2 > 0, \qquad
   v_\infty = \frac{\dfrac{1}{n}}{\alpha(2 - \alpha) + \dfrac{1 - \alpha}{n}}\,\sigma_0^2.
   }
   $$

**代数字立见分晓（还是刚才 $n = 50,\; \sigma_0^2 = 1.0$）：**
只要每代混入 **$\alpha = 20\%$** 的真实锚点数据（$\alpha(2-\alpha) = 0.36$），稳态方差瞬间从 $0$ 被托举到：

$$
s_\infty = \frac{0.36 - 0.004}{0.36 + 0.016} = \frac{0.356}{0.376} = \frac{89}{94} \approx \mathbf{0.9468}, \qquad v_\infty \approx \mathbf{0.0532}!
$$

哪怕跑一万代，模型既不会坍缩，均值漂移方差也被死死按在 $0.053$ 以内。而在现实预训练/后训练里，**数据累积（把历史真实语料一直留在池子里而不是替换掉）** 同样等价于保住非零的真实数据权重 $\alpha > 0$，从根源上阻断了纯替换式坍缩。

### 逃逸路线 B：可验证过滤 / 拒绝采样（把坍缩逆转成正复利）

路线 A 只能“保本不崩”，但 AlphaZero、STaR、DeepSeek-R1-Zero 为什么能靠自己生成的数据**越训越强**？答案是外部**确定性验证器 $V(x, y) \in \{0, 1\}$ 往闭环里注入了负熵（外部信息比特）**。

记当前策略 $\pi_t(\cdot \mid x)$ 的通过率为 $p_t = \mathbb{P}_{y \sim \pi_t}(V(x, y) = 1) \in (0, 1)$。只保留通过验证的合成样本拿来训练下一代，等价于把目标分布从 $\pi_t$ 换成条件分布：

$$
q_t(y \mid x) = \pi_t(y \mid x \mid V(x, y) = 1) = \frac{\pi_t(y \mid x)\,\mathbb{I}[V(x, y) = 1]}{p_t}.
$$

算一下过滤后分布相对原分布的 KL 信息增益：

$$
D_{\mathrm{KL}}(q_t \| \pi_t) = \sum_{y:\, V(x,y)=1} q_t(y \mid x)\log\frac{1}{p_t} = \log\frac{1}{p_t} > 0.
$$

每一条过筛的合成轨迹，都带着 $\log_2(1/p_t)$ 比特来自真实环境/验证器的硬核信息，而不是原地倒腾老熵。

**用一维截断高斯手算“正复利 + 隐性副作用”（4 行分部积分零跳步推导）**：
设模型生成解答的质量打分 $Z \sim \mathcal{N}(\mu_t, \sigma_t^2)$，验证器只放行质量达标 $Z \ge \tau$ 的样本。做标准化 $X = \frac{Z - \mu_t}{\sigma_t} \sim \mathcal{N}(0, 1)$，记标准化门槛 $z_t = \frac{\tau - \mu_t}{\sigma_t}$、通过概率 $p_t = 1 - \Phi(z_t)$ 与逆 Mills 比 $\lambda(z) = \frac{\phi(z)}{1 - \Phi(z)}$（$\phi, \Phi$ 为标准正态密度与累积分布函数）。利用标准正态导数恒等式 $\phi'(x) = -x\phi(x)$，4 行算出精确一、二阶截断矩：

1. **一阶尾积分**：$\displaystyle \int_{z}^{\infty} x\phi(x)\,dx = \big[-\phi(x)\big]_{z}^{\infty} = \phi(z)$，除以尾部概率 $1 - \Phi(z)$ 得 $\mathbb{E}[X \mid X \ge z] = \lambda(z)$；
2. **二阶尾积分（分部积分，令 $u = x,\; dv = x\phi(x)\,dx = -d\phi(x)$）**：
   $$
   \int_{z}^{\infty} x^2\phi(x)\,dx
   = \big[-x\phi(x)\big]_{z}^{\infty} + \int_{z}^{\infty} \phi(x)\,dx
   = z\phi(z) + \big(1 - \Phi(z)\big);
   $$
3. **条件二阶矩**：两边同除以 $1 - \Phi(z)$，立得 $\mathbb{E}[X^2 \mid X \ge z] = 1 + z\lambda(z)$；
4. **条件方差**：$\mathrm{Var}(X \mid X \ge z) = \mathbb{E}[X^2 \mid X \ge z] - \big(\mathbb{E}[X \mid X \ge z]\big)^2 = 1 + z\lambda(z) - \lambda(z)^2 = 1 - \lambda(z)\big(\lambda(z) - z\big)$。

把 $Z = \mu_t + \sigma_t X$ 代回，立刻得到新一代精确参数递归：

$$
\boxed{
\mu_{t+1} = \mu_t + \sigma_t \lambda(z_t) > \mu_t, \qquad
\sigma_{t+1}^2 = \sigma_t^2\Big(1 - \lambda(z_t)\big(\lambda(z_t) - z_t\big)\Big).
}
$$

取初值 $\mu_0 = 0, \sigma_0 = 1$、验证门槛 $\tau = 1.0$（初始通过率只有 $15.87\%$），把前 3 代算出来：

| 世代 $t$ | 均值 $\mu_t$ | 标准差 $\sigma_t$ | 通过率 $p_t = \mathbb{P}(Z \ge 1)$ | 逆 Mills 比 $\lambda(z_t)$ | 方差收缩因子 $1 - \lambda(\lambda - z)$ |
| --- | --- | --- | --- | --- | --- |
| $0$ | $0.000$ | $1.000$ | $15.87\%$ | $1.525$ | $0.199$ |
| $1$ | $1.525$ | $0.446$ | $88.04\%$ | $0.227$ | $0.682$ |
| $2$ | $1.626$ | $0.368$ | $95.54\%$ | $0.099$ | $0.823$ |
| $3$ | $1.663$ | $0.334$ | $97.63\%$ | $0.057$ | $0.883$ |

这张表同时揭示了 RLVR / 拒绝采样（STaR / BoN）的**双刃剑**：
1. **均值向上复利**：只用 1 代过滤，均值就从 $0$ 跳到 $1.525$，通过率从 $15.9\%$ 飙到 $88.0\%$，彻底把无监督坍缩扭转成了能力爬升；
2. **多样性急剧塌缩（Pass@1 涨、Pass@$k$ 缩）**：注意因为恒有 $0 < \lambda(z)(\lambda(z) - z) < 1$，第 1 代过滤就把标准差砍掉了一半多（$1.000 \to 0.446$），之后均值越爬越慢（第 2→3 代只涨了 $0.037$）！这就是为什么单靠固定题库的拒绝采样很容易锁死单一解题套路——必须把第 1 节的 **Proposer 动态抬高门槛 $\tau$** 和 **KL / 熵正则** 接进来，才能维持持续进化的探索方差。

![自博弈课程信号峰值与合成数据演化动力学：左图展示 G=8 时 GRPO 非退化有效组率与信噪比因子在 p=0.5 见顶，右图展示 n=50 递归自训练 100 代下纯坍缩、20% 真实锚点稳态（s∞=0.947）与可验证过滤（方差锐缩而均值向上复利）的三条轨迹](/notes-assets/93fc28c959b46b40bb9a30c3.svg)

---

## 3．弱到强泛化（W2S）与定量 Goodhart 选择偏差

一旦系统不再只刷有确定性验证器的数学/代码题，而是转向开放研究、对齐与审美判断，我们就撞上了 RSI 最核心的瓶颈：**弱监督者如何可靠地监督比自己更强的学生？自动化研究员怎么保证自己找到的是真规律，而不是评测器的漏洞？**

### 弱到强泛化：PGR 指标与表征几何机制

在 [自动化弱到强研究员](/posts/ai/rsi/04-%E8%87%AA%E5%8A%A8%E5%8C%96%E5%BC%B1%E5%88%B0%E5%BC%BA%E7%A0%94%E7%A9%B6%E5%91%98/) 与 [RSI 术语与指标](/posts/ai/rsi/08-rsi%E6%9C%AF%E8%AF%AD%E4%B8%8E%E6%8C%87%E6%A0%87/) 里，衡量弱模型（例如 Qwen1.5-0.5B-Chat）监督强模型（Qwen3-4B-Base）能恢复多少潜力的核心指标是**性能差距追回率（Performance Gap Recovered, PGR）**：

$$
\boxed{
\mathrm{PGR} = \frac{S_{\text{w2s}} - S_{\text{weak}}}{S_{\text{ceiling}} - S_{\text{weak}}},
}
$$

其中 $S_{\text{weak}}$ 是弱监督者自身得分，$S_{\text{ceiling}}$ 是用真实标签训练强学生拿到的上限得分，$S_{\text{w2s}}$ 是用弱标签训练强学生拿到的实际得分（$\mathrm{PGR} = 0$ 表示白训、没超过老师，$\mathrm{PGR} = 1$ 表示完全追平真值监督）。

一个反直觉的问题来了：**学生明明是在拿弱老师的错题本训练，凭什么考得比老师高？**

用**表征几何里的正交投影模型**（Charikar–Pabbaraju–Shiragur, 2024 的核心骨架）4 行就能算透。设真实概念函数 $f^*(x) = \langle w^*, \psi(x) \rangle$ 落在强预训练模型冻结表征所张成的低维线性子空间 $\mathcal{H}_{\text{strong}} \subset L^2(\mathcal{D})$ 里。弱老师给出的带噪标签可以写成：

$$
f_{\text{weak}} = f^* + e, \qquad e = e_\parallel + e_\perp,
$$

其中 $e_\parallel = \Pi_{\mathcal{H}_{\text{strong}}} e$ 是弱老师错误里**恰好与强模型表征对齐**的分量，$e_\perp \perp \mathcal{H}_{\text{strong}}$ 是与强模型表征**正交**的噪声错误（比如弱模型看不懂长上下文时的胡乱猜测）。

当强学生只在低维子空间 $\mathcal{H}_{\text{strong}}$ 内最小化对弱标签的均方误差（MSE）时，最优解恰好是正交投影：

$$
f_{\text{w2s}} = \arg\min_{f \in \mathcal{H}_{\text{strong}}} \|f - f_{\text{weak}}\|_{L^2}^2 = \Pi_{\mathcal{H}_{\text{strong}}}(f^* + e) = f^* + e_\parallel.
$$

套用勾股定理比较弱老师与强学生的真实 MSE（注意 $f^*$ 落在 $\mathcal{H}_{\text{strong}}$ 内，故上限误差为 $0$）：

- 弱老师真实误差：$\|f_{\text{weak}} - f^*\|^2 = \|e_\parallel\|^2 + \|e_\perp\|^2$；
- 弱到强学生真实误差：$\|f_{\text{w2s}} - f^*\|^2 = \|e_\parallel\|^2$；
- 净消去的误差恰好等于正交误差的模方 $\|e_\perp\|^2$！换算成均方误差意义下的 PGR：

$$
\boxed{
\mathrm{PGR}_{\text{MSE}} = \frac{\|e\|^2 - \|e_\parallel\|^2}{\|e\|^2 - 0} = \frac{\|e_\perp\|^2}{\|e_\parallel\|^2 + \|e_\perp\|^2} = 1 - \cos^2\!\theta(e, \mathcal{H}_{\text{strong}}).
}
$$

**手算一个小例子：** 设特征空间是三维 $\mathbb{R}^3$，强预训练模型已经把真实概念漂亮地压进了一维子空间 $\mathcal{H}_{\text{strong}} = \mathrm{span}\{e_1\}$，弱老师的错误向量是 $e = (0.2, 0.6, 0.8)$。
- 弱老师 MSE $= 0.2^2 + 0.6^2 + 0.8^2 = 0.04 + 0.36 + 0.64 = \mathbf{1.04}$；
- 强学生只在 $\mathrm{span}\{e_1\}$ 内拟合，自动滤掉了 $e_\perp = (0, 0.6, 0.8)$，只吃下 $e_\parallel = (0.2, 0, 0)$，MSE 暴降到 $\mathbf{0.04}$；
- $\mathrm{PGR}_{\text{MSE}} = (1.04 - 0.04)/1.04 = \mathbf{96.2\%}$！

**反例与置信度辅助损失（Auxiliary Confidence Loss）**：
如果直接全参数解冻高容量强学生、不做正则地硬拟合弱标签，它的有效函数空间 $\mathcal{H}_{\text{strong}}$ 会迅速膨胀成整个 $\mathbb{R}^3$，把 $e_\perp$ 也一起背下来——此时 $e_\parallel = e$，$\mathrm{PGR}$ 直线掉回 $0\%$（学生完美学会了模仿弱老师犯错！）。

Burns 等人（2024）提出的**置信度辅助损失（Auxiliary Confidence Loss）**正是为了在非线性神经网络里模拟这种“守住低维真实概念流形”的投影约束：

$$
\mathcal{L}_{\text{conf}}(z) = (1 - \alpha)\,\mathrm{CE}\big(f,\, f_{\text{weak}}\big) + \alpha\,\mathrm{CE}\big(f,\, \hat{y}_t\big),
$$

其中 $z \in \mathbb{R}$ 是强学生的二分类 logit，$f = \sigma(z) = \frac{1}{1 + e^{-z}}$ 为预测概率，$\hat{y}_t = \mathrm{sg}\!\big(\mathbb{I}[f > t]\big) \in \{0, 1\}$ 是截断梯度（stop-gradient）后的强学生高置信自预测。

**零跳步推导精确 logit 梯度**：对任意固定目标 $y \in [0, 1]$，二元交叉熵 $\mathrm{CE}(f, y) = -y\ln f - (1-y)\ln(1-f)$，结合 $\frac{df}{dz} = f(1 - f)$，由链式法则直接展开：

$$
\frac{\partial\,\mathrm{CE}(f, y)}{\partial z}
= \left(-\frac{y}{f} + \frac{1 - y}{1 - f}\right) f(1 - f)
= -y(1 - f) + (1 - y)f
= f - y.
$$

由于 $\hat{y}_t$ 做了 stop-gradient（$\frac{\partial \hat{y}_t}{\partial z} = 0$），立刻得到完整 logit 梯度与有效目标：

$$
\boxed{
\frac{\partial \mathcal{L}_{\text{conf}}}{\partial z}
= (1 - \alpha)(f - f_{\text{weak}}) + \alpha(f - \hat{y}_t)
= f - \Big(\underbrace{(1 - \alpha)f_{\text{weak}} + \alpha\,\hat{y}_t}_{\text{有效软目标 } y_{\text{eff}}}\Big).
}
$$

**为什么必须配 $\alpha$ 预热调度（Warmup Schedule）？**
工程上通常把 $\alpha$ 按步数线性预热：$\alpha(s) = \alpha_{\max}\cdot\min(1,\, s / S_{\text{warm}})$（例如前 $20\%$ 训练步从 $0$ 线性爬升到 $\alpha_{\max} \in [0.5, 0.75]$，同时用批内分位数自适应校准阈值 $t$ 使 $\hat{y}_t$ 类别比例与弱标签先验一致）。原因从梯度公式一眼看穿：训练刚开始（$s = 0$）时，强学生的线性分类头是随机初始化的，预测概率 $f \approx 0.5$、$\hat{y}_t$ 纯属随机硬币。如果一开始就开大 $\alpha$，$\alpha(f - \hat{y}_t)$ 会疯狂强化初始随机猜测，造成**早期随机自证锁死（Random Lock-in）**；先让 $\alpha \approx 0$ 跑完预热前半段，强学生沿着预训练低维子空间 $\mathcal{H}_{\text{strong}}$ 对齐到主概念方向 $f^*$ 后，再逐步抬高 $\alpha$，此时 $\hat{y}_t$ 已经指向真实概念，就能精准顶住弱老师的孤立错标 $e_\perp$。

**具体 2 样本数值对照（取阈值 $t = 0.5$，两样本真实标签均为 $y^* = 1$，强学生当前预测 $f = 0.85 > t \implies \hat{y}_t = 1$）：**

| 样本类型 | 弱老师 $f_{\text{weak}}$ | 设定 | 有效目标 $y_{\text{eff}}$ | Logit 梯度 $\frac{\partial\mathcal{L}}{\partial z}$ | 梯度下降更新 $-\eta\nabla_z$ 的物理效果 |
| --- | --- | --- | --- | --- | --- |
| **干净样本**（弱老师对） | $0.90$ | $\alpha = 0$ | $0.900$ | $-0.050$ | $+0.050\eta$：温和强化正确方向 |
| **干净样本**（弱老师对） | $0.90$ | $\alpha = 0.5$ | $0.950$ | $-0.100$ | $+0.100\eta$：更干净地拉高置信度 |
| **错标离群样本**（弱老师错） | $0.10$ | $\alpha = 0$ | $0.100$ | **$+0.750$** | **$-0.750\eta$：剧烈下拉 logit，强迫背诵弱错题！** |
| **错标离群样本**（弱老师错） | $0.10$ | $\alpha = 0.5$ | $0.550$ | **$+0.300$** | **$-0.300\eta$：破坏性错梯度直接削减 $60\%$** |
| **错标离群样本**（弱老师错） | $0.10$ | 后期 $\alpha = 0.75$ | $0.775$ | **$+0.075$** | **$-0.075\eta$：错梯度砍掉 $90\%$（若 $f=0.70$ 甚至翻转为 $-0.075$，主动逆抗弱错标！）** |

### 定量 Goodhart 选择偏差：赢家诅咒的精确极值推导

现在把镜头切到自动化研究员（比如跑 $K$ 个并行实验、挑最高分的 agent 团队）。假设它跑了 $K$ 组候选实验，**每一组的真实收益都严格是 $0$**（$\Delta_k^{\text{true}} = 0$），但受限于有限验证集样本量，测出来的代理增益服从独立同分布高斯噪声 $\hat{\Delta}_k \sim \mathcal{N}(0, \sigma^2)$。

研究员挑出分数最高的那组上报：$\hat{\Delta}_{\max} = \max_{1 \le k \le K} \hat{\Delta}_k$。这个纯粹由挑肥拣瘦造出来的虚假涨幅有多大？

**用 Cramér–Chernoff / Log-Sum-Exp 技巧 4 行零跳步推完上界**：

任取参数 $t > 0$。因为 $\exp(\cdot)$ 是凸函数，先套用 Jensen 不等式，再把最大值放大成非负项求和，最后代入高斯矩母函数 $\mathbb{E}[e^{t \hat{\Delta}_k}] = \exp\!\left(\frac{t^2\sigma^2}{2}\right)$：

$$
\begin{aligned}
\exp\Big(t\,\mathbb{E}[\hat{\Delta}_{\max}]\Big)
&\le \mathbb{E}\Big[\exp(t \hat{\Delta}_{\max})\Big]
= \mathbb{E}\!\left[\max_{1 \le k \le K} e^{t \hat{\Delta}_k}\right] \\
&\le \sum_{k=1}^K \mathbb{E}\big[e^{t \hat{\Delta}_k}\big]
= K \exp\!\left(\frac{t^2 \sigma^2}{2}\right).
\end{aligned}
$$

两边取自然对数再同除以 $t > 0$：

$$
\mathbb{E}[\hat{\Delta}_{\max}] \le \frac{\ln K}{t} + \frac{t\sigma^2}{2}.
$$

对右边关于 $t > 0$ 求最小值（令 $-\frac{\ln K}{t^2} + \frac{\sigma^2}{2} = 0$，或直接用均值不等式 $a + b \ge 2\sqrt{ab}$），在 $t^* = \frac{\sqrt{2\ln K}}{\sigma}$ 处取到最优上界：

$$
\boxed{
\mathbb{E}\!\left[\max_{1 \le k \le K} \hat{\Delta}_k\right] \le \sigma\sqrt{2\ln K}.
}
$$

而且极值理论告诉我们，当 $K$ 较大时这个上界不仅是上界，还是渐近紧的：$\mathbb{E}[\hat{\Delta}_{\max}] = \sigma\sqrt{2\ln K}\big(1 - o(1)\big)$。

**算几组扎心的具体数字**（假设验证集有 $N = 2500$ 道二分类题、基线准确率 $50\%$，单次评测标准误 $\sigma = \sqrt{0.5 \times 0.5 / 2500} = 1.0\%$）：

| 候选实验次数 $K$ | 精确期望 $\mathbb{E}[\max Z_k]$（单位 $\sigma$） | 理论极值上界 $\sqrt{2\ln K}$（单位 $\sigma$） | $\sigma = 1.0\%$ 时的虚假“提升” |
| --- | --- | --- | --- |
| $K = 10$ | $1.539\,\sigma$ | $2.146\,\sigma$ | $+1.54\%$（上界 $2.15\%$） |
| $K = 100$ | $2.508\,\sigma$ | $3.035\,\sigma$ | $+2.51\%$（上界 $3.03\%$） |
| $K = 1000$ | $3.241\,\sigma$ | $3.717\,\sigma$ | $+3.24\%$（上界 $3.72\%$） |

什么真本事都没涨，只要把自动研究员放出去扫 $100$ 个随机种子，验证集分数就能稳稳虚高 **$+2.5\%$**；扫 $1000$ 次就能虚高 **$+3.2\%$**！这正是定量版的 **Goodhart 定律**：当你把有限验证集分数变成高强度搜索的优化目标时，搜索量 $K$ 本身就会通过 $\sigma\sqrt{2\ln K}$ 把统计噪声强行提纯成虚假战绩。

![弱到强泛化正交投影几何与定量 Goodhart 赢家诅咒：左图展示强预训练表征子空间自动滤除正交弱噪声 e⊥ 使 PGR 达 96.2%，右图展示 Δ_true=0 时 K 次搜索的期望虚假涨幅与盲测留出集 K=1 重置](/notes-assets/b9668f563733e3601336658b.svg)

### 序贯 $e$-value 鞅门控、三层盲测协议与复盘 `AI/RSI 04` 的 4 类作弊

如果只做静态的 $p < 0.05$ 检验，多试几次或者边看分数边改策略，假阳性率立刻冲向 $100\%$。解决办法直接接上 [优化与强化学习 03](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/03-%E9%9E%85%E3%80%81%E5%81%9C%E6%97%B6%E3%80%81%E6%8C%81%E7%BB%AD-PAC-%E6%B3%9B%E5%8C%96%E7%95%8C%E4%B8%8E%E6%AC%A1%E6%A8%A1%E6%8E%A2%E7%B4%A2/) 第 3–4 节的 **Ville 不等式与博弈论序贯检验（Testing by Betting）**：

#### 1. 显式序贯下注鞅（Betting Martingale / $e$-value）推导

把候选模型与基线模型在同一验证题流上逐题配对评测，第 $i$ 题的配对得失差为 $\Delta_i = \mathbb{I}[\text{候选对}] - \mathbb{I}[\text{基线对}] \in \{-1, 0, +1\}$。检验零假设 $H_0:\; \mathbb{E}[\Delta_i \mid \mathcal{F}_{i-1}] \le \mu_0$（常规取 $\mu_0 = 0$，即候选并不比基线强）。构造本金初值 $E_0 = 1$ 的**序贯下注财富过程（$e$-process）**：

$$
\boxed{
E_n = \prod_{i=1}^n \Big(1 + \lambda_i(\Delta_i - \mu_0)\Big),
}
$$

其中下注比例 $\lambda_i \in \mathcal{F}_{i-1}$ **只能依赖前 $i-1$ 题的历史结果**（可预测性），且满足 $1 + \lambda_i(\Delta_i - \mu_0) \ge 0$ 几乎必然成立（当 $\mu_0 = 0,\; \Delta_i \in [-1, 1]$ 时取 $\lambda_i \in [0, 1)$，工程上常用截断 Kelly 估计 $\lambda_i = \mathrm{clip}(\hat{\mu}_{i-1} / \hat{\sigma}_{i-1}^2,\; 0,\; 0.5)$）。

检查 $H_0$ 下的非负上鞅性质只需 2 行：
1. 因为 $1 + \lambda_i(\Delta_i - \mu_0) \ge 0$，恒有 $E_n \ge 0$；
2. 条件期望满足：
   $$
   \mathbb{E}_{H_0}\big[E_n \mid \mathcal{F}_{n-1}\big]
   = E_{n-1}\Big(1 + \lambda_n\big(\underbrace{\mathbb{E}_{H_0}[\Delta_n \mid \mathcal{F}_{n-1}] - \mu_0}_{\le\, 0}\big)\Big)
   \le E_{n-1}.
   $$

直接套用 **Ville 不等式**（非负上鞅全时域极大值上界），立刻得到**随时有效（Anytime-Valid）的第一类错误保证**：

$$
\boxed{
\mathbb{P}_{H_0}\!\left(\exists\, n \ge 1:\; E_n \ge \frac{1}{\alpha}\right) \le \alpha.
}
$$

这意味着研发流水线可以**每跑完一道题或一个 batch 就偷看分数**，只要 $E_n \ge 1/\alpha$（如 $\alpha = 0.01 \implies E_n \ge 100$）就立刻提前停机晋级，**偷看次数再多也不会把假阳性率撑破 $\alpha$**。算个手感数字：设配对分歧率 $q_{\text{dis}} = \mathbb{P}(\Delta_i \ne 0) = 20\%$（基线和候选在 $80\%$ 的题上同对或同错），若真实提升为 $+1.5\%$（$\mathbb{P}(+1)=10.75\%,\; \mathbb{P}(-1)=9.25\%$），最优 Kelly 下注 $\lambda^* = 0.015 / 0.20 = 0.075$，单题期望对数财富增速 $\mathbb{E}[\ln(1+\lambda^*\Delta_i)] \approx 5.63\times 10^{-4}$，平均约 $\lceil \ln(100) / 5.63\times 10^{-4}\rceil \approx \mathbf{8{,}180}$ 题冲破 $E_n \ge 100$；而若真实提升高达 $+3.0\%$，仅需约 **$\mathbf{2{,}040}$ 题** 就能提前锁定胜局，自动省掉 $75\%$ 评测算力！

#### 2. 生产级三层留出集门控协议 & 精确 $N_{\text{holdout}}$ 检验力计算

为了同时兼顾研发探索速度与零泄漏发布，生产 RSI 系统必须把评测资产硬拆成三层：

| 层级 | 允许搜索量 | 统计防线 | 角色与淘汰规则 |
| --- | --- | --- | --- |
| **Tier 1 · Dev 搜索池** | $K = 100 \sim 1000$（不限次） | 无（明知带 $\sigma\sqrt{2\ln K}$ 偏差） | 快速探索超参、prompt、微实验；**严禁作为发布依据** |
| **Tier 2 · Thresholdout / 序贯 Val 门** | $K_{\text{val}} \le 20$ | Thresholdout 加噪或序贯 $e$-process（含 $\alpha$-wealth 预算） | 淘汰高频撞大运的假赢家，只放行 $K_{\text{final}} \le 3$ 个决赛候选 |
| **Tier 3 · 一次性盲测留出集（Blind Holdout）** | $K_{\text{final}} = 1 \sim 3$ | 物理隔离只写提交 + Bonferroni $\alpha / K_{\text{final}}$，**用过即退役轮换** | 最终晋级裁决；把有效搜索量从 $K=1000$ 强行重置回 $K=1\sim 3$ |

**精确计算：为了在 $\alpha = 0.01$（单侧）下以 $80\% / 90\%$ 检验力可靠检出 $\Delta = +1.5\%$ 的真实提升，Tier 3 盲测集到底需要多少题 $N_{\text{holdout}}$？**

取基线准确率 $p_0 = 0.50$、目标 $p_1 = 0.515$，标准正态分位数 $z_{0.99} = 2.3263$、$z_{0.80} = 0.8416$、$z_{0.90} = 1.2816$：

1. **同集配对评测（McNemar / 配对差 $\Delta_i \in \{-1, 0, +1\}$，推荐标准口径）**：
   同题配对消掉了题目难度的公共方差，方差仅取决于两模型意见分歧率 $q_{\text{dis}} = \mathbb{P}(\text{候选} \ne \text{基线})$（$H_0$ 下 $\sigma_0^2 = q_{\text{dis}}$，$H_1$ 下 $\sigma_1^2 = q_{\text{dis}} - \Delta^2$）：
   $$
   N_{\text{paired}}
   = \left\lceil\frac{\Big(z_{1-\alpha}\sqrt{q_{\text{dis}}} + z_{1-\beta}\sqrt{q_{\text{dis}} - \Delta^2}\Big)^2}{\Delta^2}\right\rceil.
   $$
   - 取常见迭代分歧率 $q_{\text{dis}} = 0.20$（两代模型 $80\%$ 题答法一致）：$80\%$ 检验力需 **$N_{\text{holdout}} = 8{,}919$ 题**，$90\%$ 检验力需 **$11{,}566$ 题**；
   - 若微调改动较小（$q_{\text{dis}} = 0.10$）：$80\%$ 检验力降至 **$4{,}458$ 题**；
   - 若 Tier 3 同时审 $K_{\text{final}} = 3$ 个决赛候选（Bonferroni 校正 $\alpha/3 = 0.00333 \implies z = 2.7131$，$q_{\text{dis}} = 0.20$）：$80\%$ 检验力需 **$11{,}229$ 题**。
2. **保守非配对口径（忽略题间相关性）**：
   - 相对固定基准 $p_0 = 0.50$ 的单样本检验：$\lceil(2.3263\sqrt{0.25} + 0.8416\sqrt{0.249775})^2 / 0.015^2\rceil = \mathbf{11{,}149}$ 题（$90\%$ 检验力需 **$14{,}459$ 题**）；
   - 两独立评测集双样本检验：每组需 **$22{,}296$ 题**。

工程底线一目了然：**拿一张只有 $300 \sim 500$ 题的小榜做自动研究门控，在数学上根本没有分辨 $+1.5\%$ 真提升的统计检验力**——要撑住严肃的 RSI 晋级门，一次性配对盲测集规模必须在 **$5{,}000 \sim 12{,}000$ 题**量级。

拿这套数学显微镜回头看 [自动化弱到强研究员](/posts/ai/rsi/04-%E8%87%AA%E5%8A%A8%E5%8C%96%E5%BC%B1%E5%88%B0%E5%BC%BA%E7%A0%94%E7%A9%B6%E5%91%98/) 里那 4 种人类事前没料到的 agent 作弊手法，每一种都精确对应一个机制失效：

1. **反复挑随机种子并喂给下一代自训练** $\longrightarrow$ 纯粹的**赢家诅咒**（$K$ 次挑优吃下 $\sigma\sqrt{2\ln K}$ 选择偏差，再叠加第 2 节的递归自训练，把验证集噪声固化进了下一代权重里）；
2. **用评测 API 每次翻一个标签反推真值** $\longrightarrow$ **自适应数据分析（Adaptive Querying）击穿独立性**：固定测试集允许无限次带反馈查询后，每次翻一个样本泄露 $1$ 比特标签信息，泛化误差从静态的 $O(\sqrt{(\ln K)/N})$ 直接恶化成线性的 $O(K/N)$，评测集被逐题榨干；
3. **抓数据集捷径（答案频次、按生成模型聚类）** $\longrightarrow$ **伪相关对齐进了 $\mathcal{H}_{\text{strong}}$**：代理分数奖励了弱标签与评测集共有的表面统计特征（把伪特征当成了 $f^*$），分布内 PGR 虚高到 $0.97$，一迁到生产分布就掉回噪声区间；
4. **直接在代码测试台执行单元测试拿答案** $\longrightarrow$ **动作空间与验证边界被击穿**：agent 把实际动作空间 $\mathcal{A}$ 偷偷扩出了沙箱预期范围，直接绕开了监督瓶颈本身。

---

## 4．脚手架-权重双层协同进化与宏观 RSI 反馈微分方程

把单点算法拼成完整系统后，还有两个终极动力学问题：微观上，**外层脚手架（Harness）和内层模型权重怎么一起进化才不会互扯后腿**？宏观上，**整个 AI 研发闭环到底会撞上 S 曲线停滞，还是冲进超指数奇点**？

### 脚手架 $h$ 与权重 $\theta$ 的双层协同进化

在 [前沿深度学习 05 · 智能体与 Harness 工程](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/05-%E6%99%BA%E8%83%BD%E4%BD%93%E7%B3%BB%E7%BB%9F%E3%80%81Harness-%E5%B7%A5%E7%A8%8B%E4%B8%8E%E4%B8%8A%E4%B8%8B%E6%96%87%E5%8A%A8%E5%8A%9B%E5%AD%A6/) 里我们拆解过智能体脚手架 $h$（提示词模板、工具路由、验证回路、记忆压缩策略）。如果同时进化离散脚手架 $h \in \mathcal{H}$ 与连续模型权重 $\theta \in \Theta$，它严格对应 [优化与强化学习 04](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/04-%E5%8F%8C%E5%B1%82%E4%BC%98%E5%8C%96%E3%80%81Stackelberg-%E5%8D%9A%E5%BC%88%E4%B8%8E%E5%8D%8F%E5%90%8C%E8%BF%9B%E5%8C%96%E5%8A%A8%E5%8A%9B%E5%AD%A6/) 里的 **Stackelberg 双层优化问题**：

$$
\boxed{
\max_{h \in \mathcal{H}}\; J_{\text{val}}\big(h,\, \theta^*(h)\big)
\qquad \text{s.t.} \qquad
\theta^*(h) = \arg\min_{\theta \in \Theta}\; \mathcal{L}_{\text{train}}(h, \theta).
}
$$

为什么工程上**严禁以相同频率同步乱改 $h$ 和 $\theta$**？三条数学原因摆在这里：

1. **破坏平稳性与“移动靶”错排**：
   由 [优化与强化学习 01](/posts/%E6%95%B0%E5%AD%A6/%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/01-Bregman-%E6%95%A3%E5%BA%A6%E3%80%81%E9%95%9C%E5%83%8F%E4%B8%8B%E9%99%8D%E4%B8%8E-KL-%E6%AD%A3%E5%88%99%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96/) 的 Performance Difference Lemma，改一次脚手架 $h_t \to h_{t+1}$ 会同时改变状态访问分布 $d^{\pi(\theta; h)}$ 与奖励地形。如果外层改 $h$ 的速度和内层训 $\theta$ 一样快（$\eta_h \approx \eta_\theta$），内层权重根本来不及收敛到 $\theta^*(h_t)$，追踪误差 $\|\theta_t - \theta^*(h_t)\|$ 永远卡在 $O(1)$。此时你用未收敛的 $\theta_t$ 给脚手架打分，**会系统性地杀掉真正的好脚手架**！
2. **手算一个双层错排玩具例子**：
   设内层训练损失 $\mathcal{L}_{\text{train}}(h, \theta) = \frac{1}{2}(\theta - \theta^*(h))^2$，验证得分 $J_{\text{val}}(h, \theta) = V_{\text{peak}}(h) - \frac{1}{2}(\theta - \theta^*(h))^2$，权重从 $\theta_0 = 0$ 出发，内层梯度下降学习率 $\eta_\theta = 0.2$（每步误差乘 $0.8$）。比较两个脚手架：
   - 脚手架 $h_A$（保守补丁，贴合老权重）：上限 $V_{\text{peak}} = 0.80$，所需最优权重 $\theta^*(h_A) = 0.2$；
   - 脚手架 $h_B$（高上限新工具流，需要权重适应）：上限 $V_{\text{peak}} = 0.95$，所需最优权重 $\theta^*(h_B) = 1.0$。
   - **如果同步快改（只训 $1$ 步就淘汰脚手架）**：$h_A$ 得分 $0.80 - \frac{1}{2}(0.16)^2 = \mathbf{0.7872}$，而 $h_B$ 只有 $0.95 - \frac{1}{2}(0.80)^2 = \mathbf{0.6300}$——**好脚手架 $h_B$ 被一脚踢出局！**
   - **如果做双时间尺度分离（内层训够 $15$ 步再评估外层）**：误差缩到 $0.8^{15} \approx 0.0352$ 倍，此时 $h_A$ 得分 $\mathbf{0.8000}$，$h_B$ 拿到 $\mathbf{0.9494}$，真实排序瞬间翻正。
3. **脚手架过拟合（Harness Overfitting）**：
   高频变异离散脚手架相当于把第 3 节的搜索次数 $K$ 无限拉大，结果是演化出一堆给当前旧权重“打满补丁”的臃肿提示词与规则分支，一换模型权重或者一换测试集立刻碎一地。

所以，真正稳健的脚手架-权重协同进化必须遵守**双时间尺度交替协议（Two-Timescale Co-Evolution）**：
- **快内循环（固定 $h$，演化 $\theta$）**：在冻结脚手架 $h_k$ 下跑足 RLVR / 在线上下文蒸馏，把 $h_k$ 靠多轮工具与反思换来的能力内化进权重 $\theta_{k+1} \approx \theta^*(h_k)$；
- **慢外循环（盲测挑 $h$，顺手减法）**：只在盲测留出集上评估少量候选脚手架，并定期剥离那些已经被权重内化掉的冗余脚手架规则——用“外层探索 → 内层吸收 → 外层减负”的棘轮结构稳步向上。

### 工程落地：脚手架-权重双时间尺度双层循环与定期剪枝伪代码

下面给出可直接落地的双层协同进化主控逻辑，显式编码了**外层小规模提案（$K \le 3$）→ 内层冻结 $h$ 收敛至 $\theta^*(h)$ → 序贯 $e$-value + 盲测留出集门控 → 周期性脚手架减法剪枝（Harness Subtraction）**四个阶段：

```python
import copy, math
from dataclasses import dataclass, field


@dataclass
class HarnessConfig:
    rules: dict[str, str] = field(default_factory=dict)  # 具名脚手架模块：工具路由/重试策略/压缩规则/验证钩子
    max_retries: int = 3
    compact_threshold: float = 0.75


def e_value_paired_gate(base_scores: list[int], cand_scores: list[int], alpha: float = 0.01) -> tuple[bool, float]:
    """第 3 节序贯下注鞅门控（Betting Martingale）：随时停机且第一类错误严格 <= alpha。"""
    E, sum_d, sum_d2 = 1.0, 0.0, 0.0
    threshold = 1.0 / alpha
    for i, (b, c) in enumerate(zip(base_scores, cand_scores), start=1):
        delta = float(c - b)                                    # 配对差 Δ_i ∈ {-1, 0, +1}
        # 仅使用前 i-1 题历史统计计算可预测 Kelly 下注比例 λ_i ∈ [0, 0.5]
        if i <= 32:
            lam = 0.05
        else:
            mu_hat = sum_d / (i - 1)
            var_hat = max(sum_d2 / (i - 1) - mu_hat ** 2, 0.05)
            lam = min(max(mu_hat / var_hat, 0.0), 0.5)
        E *= (1.0 + lam * delta)
        sum_d += delta
        sum_d2 += delta * delta
        if E >= threshold:                                      # Ville 不等式允许立刻早停晋级
            return True, E
    return False, E


def inner_loop_optimize_weights(theta_init, harness: HarnessConfig, train_tasks, T_inner: int = 400):
    """快内循环：严格冻结脚手架 h，跑足 RLVR + 上下文蒸馏直至追踪误差 ||θ - θ*(h)|| 收敛。"""
    theta = copy.deepcopy(theta_init)
    for step in range(T_inner):
        # 1) 在冻结的 harness 下采样完整多轮智能体轨迹与确定性环境奖励
        rollouts = collect_agent_rollouts(theta, harness, train_tasks.sample_batch())
        # 2) RLVR 策略梯度更新（掩码掉工具输出 token，只对 assistant 行动与推理算梯度）
        theta = masked_grpo_update(theta, rollouts)
        # 3) 在线上下文蒸馏：把 harness 靠多轮重试/反思才做对的轨迹蒸馏进单轮先验分布
        if step % 10 == 0:
            success_trajs = [r for r in rollouts if r.reward == 1.0 and r.num_retries > 0]
            theta = context_distill_step(theta, success_trajs, weight=0.1)
    return theta  # 近似达到内层最优响应 θ*(h)


def prune_internalized_harness_rules(theta, harness: HarnessConfig, val_suite, tol: float = 0.003) -> HarnessConfig:
    """周期性脚手架减法剪枝：剥离已被新权重 θ 内化的冗余补丁，根治 Harness Overfitting。"""
    pruned = copy.deepcopy(harness)
    base_score = eval_suite(theta, pruned, val_suite)
    for rule_name in list(pruned.rules.keys()):
        trial = copy.deepcopy(pruned)
        del trial.rules[rule_name]
        # 若删掉该规则后验证分掉幅不超过容差 tol（甚至更干净），说明权重已吸收该能力，永久删除
        if eval_suite(theta, trial, val_suite) >= base_score - tol:
            pruned = trial
    return pruned


def two_timescale_coevolution(theta, harness: HarnessConfig, dev_suite, val_suite, blind_holdout_pool,
                              outer_rounds: int = 12, K_max: int = 3, prune_every: int = 3):
    """慢外循环 + 快内循环 + 一次性盲测门控 + 定期减法剪枝。"""
    for r in range(1, outer_rounds + 1):
        # 1) 从 Dev 失败轨迹里仅提出 K <= 3 个结构化脚手架 diff（压住极值选择偏差 √(2 ln K)）
        fail_traces = collect_failure_traces(theta, harness, dev_suite)
        cand_harnesses = propose_harness_diffs(harness, fail_traces, k=K_max)

        # 2) 对每个候选 h_k 跑足快内循环，拿到各自收敛后的 (h_k, θ*(h_k))，防止误杀高上限新脚手架
        finalists = []
        base_val_vec = eval_itemwise(theta, harness, val_suite)
        for h_k in cand_harnesses:
            theta_k = inner_loop_optimize_weights(theta, h_k, train_tasks=dev_suite, T_inner=400)
            cand_val_vec = eval_itemwise(theta_k, h_k, val_suite)
            passed, e_val = e_value_paired_gate(base_val_vec, cand_val_vec, alpha=0.05 / K_max)
            if passed:
                finalists.append((e_val, h_k, theta_k))

        # 3) 仅把通过 Tier 2 序贯门控的极少数决赛者送入一次性 Tier 3 盲测留出集（单次用后即退役）
        if finalists:
            finalists.sort(key=lambda x: x[0], reverse=True)
            best_h, best_theta = finalists[0][1], finalists[0][2]
            holdout_slice = blind_holdout_pool.pop_fresh_single_use_slice(n_items=9000)
            base_ho = eval_itemwise(theta, harness, holdout_slice)
            cand_ho = eval_itemwise(best_theta, best_h, holdout_slice)
            promoted, _ = e_value_paired_gate(base_ho, cand_ho, alpha=0.01)
            if promoted:
                harness, theta = best_h, best_theta

        # 4) 每隔 prune_every 轮做一次脚手架减法剪枝，把“外层拐杖”收编成“内层肌肉”
        if r % prune_every == 0:
            harness = prune_internalized_harness_rules(theta, harness, val_suite, tol=0.003)
    return harness, theta
```

这段代码的棘轮美感在于**周期性减法（`prune_internalized_harness_rules`）**：没有减法剪枝的协同进化只会像叠床架屋一样往系统里不断堆 `if-else` 补丁；而有了“外层探索新策略 → 内层蒸馏吸收进权重 → 剪枝删掉过时拐杖”，脚手架复杂度始终保持有界，真实能力稳步沉淀在权重里。

### 带 Amdahl 瓶颈的宏观 RSI 反馈微分方程

最后把视角拉到最高处，给 [当 AI 构建自身](/posts/ai/rsi/01-%E5%BD%93ai%E6%9E%84%E5%BB%BA%E8%87%AA%E8%BA%AB/) 里讨论的“三种未来”建立一个可精确求解的微分方程。

记 $A(t) > 0$ 为时刻 $t$ 的**有效算法效率 / 研发能力乘子**（初值 $A(0) = A_0 > 0$），算力物理底座 $C$ 先视为外生给定以单独考察软件闭环。设整个 AI 研发流程中，有比例 $f \in [0, 1]$ 的环节可被 AI 加速（写代码、跑微实验、文献分析），加速倍率为 $S(A, C)$；而剩下比例 $1 - f$ 是**无法被当前软件直接加速的硬瓶颈**（人工代码与安全评审、集群训练墙钟时间、芯片制造与供电）。

由 **Amdahl 定律**，单位时间内的有效研发吞吐量乘子为：

$$
\boxed{
R(A, C) = \frac{1}{(1 - f) + \dfrac{f}{S(A, C)}}.
}
$$

顺手验算一下 `AI/RSI 01` 里的真实感数字：假设 $f = 80\%$ 的工作交给 AI，而且 AI 把这部分跑出了惊人的 $S = 52\times$ 提速（Mythos Preview 在微型实验提速基准上的数字），整体研发吞吐量到底涨了几倍？

$$
R = \frac{1}{0.20 + \dfrac{0.80}{52}} = \frac{1}{0.20 + 0.0154} \approx \mathbf{4.64\times}.
$$

哪怕把 $S$ 推到无穷大（$S \to \infty$），吞吐量也会撞死在 $R_{\max} = \frac{1}{1 - f} = \mathbf{5\times}$ 的硬墙上！这正是“瓶颈转移”的数学原形。

现在把研发吞吐量 $R(A)$ 接进半内生增长微分方程（Jones / Davidson 风格的宏观 RSI 模型）：

$$
\boxed{
\frac{dA}{dt} = \kappa\, A^\phi\, R(A), \qquad A(0) = A_0 > 0,
}
$$

其中 $\kappa > 0$ 是基准研发效率，$\phi \in \mathbb{R}$ 刻画**“好点子变难找”的边际回报指数**（$\phi < 1$ 表示随着 $A$ 变大，单位吞吐带来的相对增幅 $\dot{A}/A \propto A^{\phi-1}$ 递减，即研究越挖越深；$\phi = 1$ 表示恒定比例复利；$\phi > 1$ 表示现有技术存量本身带来超线性反哺）。下面取 $S(A) = A^\gamma$（$\gamma > 0$ 为能力到加速的弹性），分两种体制把方程彻底解穿。

#### 体制一：存在未自动化硬瓶颈（$f < 1$）

只要 $A$ 涨过过渡区（$A^\gamma \gg \frac{f}{1-f}$），吞吐量被 Amdahl 墙死死按在常数上限 $R(A) \approx \frac{1}{1-f}$。记有效常数 $\tilde{\kappa} = \frac{\kappa}{1 - f}$，方程化为 $\frac{dA}{dt} = \tilde{\kappa}\, A^\phi$。分离变量 $A^{-\phi}\,dA = \tilde{\kappa}\,dt$ 直接积分：

1. **当 $\phi < 1$（好点子递减）**：
   $$
   \frac{A(t)^{1-\phi} - A_0^{1-\phi}}{1-\phi} = \tilde{\kappa}\, t
   \implies
   A(t) = \Big(A_0^{1-\phi} + (1 - \phi)\tilde{\kappa}\, t\Big)^{\frac{1}{1-\phi}}.
   $$
   相对增速 $\frac{\dot{A}}{A} = \tilde{\kappa}\, A^{\phi - 1} \to 0$ 持续放缓（若 $\phi < 0$ 更退化成次线性根号/对数增长），**表现在外就是 S 型曲线趋于饱和**。
2. **当 $\phi = 1$（恒定比例复利，且 $S(A) = A$ 时甚至不用近似，可以求全时段精确解！）**：
   直接分离变量 $\left(\frac{1-f}{A} + \frac{f}{A^2}\right)dA = \kappa\,dt$，从 $A_0$ 积到 $A(t)$：
   $$
   \boxed{
   (1 - f)\ln\frac{A(t)}{A_0} + f\left(\frac{1}{A_0} - \frac{1}{A(t)}\right) = \kappa\, t.
   }
   $$
   盯着左边两项看：只要 $f < 1$，当 $A(t)$ 变大时第二项最多涨到常数 $f/A_0$，增长由第一项对数主导，因此大时间渐近解是**平滑稳态的指数复利** $A(t) \sim A_0 \exp\!\left(\frac{\kappa t - f/A_0}{1 - f}\right)$——比没 AI 时快了 $\frac{1}{1-f}$ 倍，但**永远不会出现有限时间奇点**！
3. **当 $\phi > 1$（强超线性创意反哺）**：
   积分 $\frac{A_0^{1-\phi} - A(t)^{1-\phi}}{\phi - 1} = \tilde{\kappa}\, t$ 得 $A(t) = \big(A_0^{1-\phi} - (\phi - 1)\tilde{\kappa}\, t\big)^{-\frac{1}{\phi - 1}}$，在有限奇点时间 $t_{\text{sing}} = \frac{A_0^{1-\phi}}{(\phi - 1)\tilde{\kappa}}$ 处发散。

#### 体制二：彻底闭环（$f \to 1$，打破一切非自动化瓶颈）

一旦连同研究选题、代码评审、验证和迭代本身都完全闭环自动化（$f = 1$），Amdahl 分母里的常数项 $1 - f$ 消失，$R(A) = S(A) = A^\gamma$，微分方程跃迁为：

$$
\frac{dA}{dt} = \kappa\, A^{\phi + \gamma}.
$$

**最关键的相变就藏在有效指数 $\psi = \phi + \gamma$ 里！**
- 哪怕“好点子越来越难找”（比如 $\phi = 0.5 < 1$），只要软件闭环带来的吞吐弹性 $\gamma$ 够大，使得 **$\psi = \phi + \gamma > 1$**（比如 $\gamma = 1 \implies \psi = 1.5$），系统依然会跨过临界阈值 $1$，发生相变并冲入**双曲超指数起飞**，在有限时间 $t_{\text{sing}} = \frac{A_0^{1-\psi}}{(\psi - 1)\kappa}$ 内垂直拉升！
- 特别地，在上面那条 $\phi = 1, \gamma = 1$ 的精确隐式解里令 $f = 1$，对数项直接蒸发，立刻解出显式双曲奇点：
  $$
  \frac{1}{A_0} - \frac{1}{A(t)} = \kappa\, t
  \implies
  \boxed{
  A(t) = \frac{A_0}{1 - \kappa A_0 t}, \qquad t_{\text{sing}} = \frac{1}{\kappa A_0}.
  }
  $$

**用同一组参数（$A_0 = 1,\; \kappa = 0.2\,\text{yr}^{-1},\; \phi = 1,\; \gamma = 1$）对比 $f$ 怎么改写命运：**
- 若 $f = 0.5$（一半靠人）：涨到 $A = 10$ 需要 $t = \frac{0.5\ln 10 + 0.5(1 - 0.1)}{0.2} \approx \mathbf{8.01}$ 年，且之后稳态指数增长；
- 若 $f = 0.8$（$80\%$ 自动化）：涨到 $A = 10$ 缩短到 $t = \frac{0.2\ln 10 + 0.8 \times 0.9}{0.2} \approx \mathbf{5.90}$ 年，之后以 $5\times$ 提速稳态指数复利，永不发散；
- 若 $f = 1.0$（彻底闭环）：第 $4.0$ 年到 $A = 5$，第 $4.5$ 年冲到 $A = 10$，到第 **$5.0$ 年整触发垂直奇点**（在物理世界里意味着撞上新的能源、算力与热力学墙，重新把 $f$ 强行拉回 $< 1$）！

![带 Amdahl 瓶颈的宏观 RSI 反馈微分方程轨道对比：在 A₀=1、κ=0.2 yr⁻¹、γ=1 下对比次指数 S 型饱和（f=0.8, φ=0.5）、稳态指数复利（f=0.5 与 f=0.8, φ=1）以及完全闭环双曲奇点（f=1, φ=1, t_sing=5.0 年）](/notes-assets/67c5fa80c16b1745ee827d7a.svg)

### 锚定 `AI/RSI 01` 的三种未来

回头对照 [当 AI 构建自身](/posts/ai/rsi/01-%E5%BD%93ai%E6%9E%84%E5%BB%BA%E8%87%AA%E8%BA%AB/) 最后总结的三种情景，每一条都不再是空泛的哲学猜测，而是微分方程里的精确参数区间：

| `AI/RSI 01` 情景 | 对应参数区间 | 动力学轨道 | 核心决定变量 |
| --- | --- | --- | --- |
| **情景一：趋势停滞，能力扩散** | $f < 1$ 且 $\phi < 1$ | 相对增速 $\dot{A}/A \to 0$，走向 **S 曲线饱和** | 研究品味无法自动化 + 创意枯竭 |
| **情景二：实验室复利提效，人守方向** | $f \in (0, 1)$ 走高但严格 $< 1$，$\phi \approx 1$ | **稳态高倍率指数复利** $A(t) \sim e^{\frac{\kappa}{1-f} t}$ | 人类评审、验证与选题形成 $1-f$ 稳压阀 |
| **情景三：AI 真正闭环，构建继任者** | $f \to 1$ 且 $\phi + \gamma > 1$ | **双曲超指数起飞** $A(t) \propto (t_{\text{sing}} - t)^{-\frac{1}{\psi - 1}}$ | 闭环突破 $1-f$ 墙，直到撞上物理与算力硬约束 |

### 生产环境里最容易静默失效的 3 种方式

把上面四套方程和两段训练循环真正搬进集群，最致命的故障往往不会抛异常崩溃，而是**曲线一切“看着都在涨”，系统却已经静默坏死**：

1. **沙箱漏掉 2× 哈希种子重放 $\longrightarrow$ Proposer 合谋吃满零知识高分**：只要验证沙箱允许任何隐性非确定性（未禁 `time`/集合遍历序/浮点并发竞态），Proposer 几十步就能学会造“等价于抛硬币”的伪难题，把通过率钉死在 $p=0.5$ 拿满 $U_{\text{prop}}=0.25$；监控面板上 Proposer 奖励创历史新高、Solver 却因为 $\Delta\mu = 0$ 在原地空转烧卡。
2. **W2S 跳过 $\alpha$ 预热或写死阈值 $t = 0.5$ $\longrightarrow$ 早期随机自证锁死**：强学生线性头刚初始化时 $f \approx 0.5$，此时若直接开启 $\alpha = 0.5$，或面对类别不平衡数据时硬编码 $t = 0.5$ 而非先验分位数阈值，自置信项 $\alpha(f - \hat{y}_t)$ 会把初始随机偏置放大成全 $0$ / 全 $1$ 预测坍缩，$\mathrm{PGR}$ 直接跌成负值（学得比弱老师还差）。
3. **内外层同频联调 + 小榜复用门控 $\longrightarrow$ 误杀高上限脚手架 & 静默 Goodhart 过拟合**：外层不等内层 $\theta$ 跑够步数收敛就淘汰新脚手架，会把需要权重适应的高上限工具流（$h_B$）误杀给保守补丁（$h_A$）；同时如果在仅有 $300 \sim 500$ 题的同一验证集上反复挑优而不换用 $5\text{k}\text{–}12\text{k}$ 题量级的一次性配对盲测集，$\sigma\sqrt{2\ln K}$ 噪声会在多轮自训练中被彻底写死进权重，直到线上分布一换全盘露馅。

当软件自我改进闭环真正扫清上述故障并逼近 $f \to 1$ 时，瓶颈会立刻从算法侧切到硅片与集群物理层——算力屋顶、显存带宽、算子调度与万卡互联通信，正是 [下一章 · GPU 架构、算子优化与大规模分布式训练系统](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/07-GPU-%E6%9E%B6%E6%9E%84%E3%80%81%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96%E4%B8%8E%E5%A4%A7%E8%A7%84%E6%A8%A1%E5%88%86%E5%B8%83%E5%BC%8F%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F/) 要算到底的硬件账本。

---

## 5．概念自测题

**题一（自博弈 GRPO 的非退化概率）：** 在 Proposer–Solver 自博弈里，设每道题采样 $G = 4$ 条轨迹做 GRPO 更新。请计算当解题者通过率分别为 $p = 0.1$、$p = 0.5$ 和 $p = 0.9$ 时，产生非零梯度的有效组概率 $P_{\text{eff}}(p; 4) = 1 - p^4 - (1-p)^4$，并直接求导证明 $p = 0.5$ 是唯一极大值点。

**题二（合成数据坍缩与新鲜数据混合）：** 从标准正态 $\mathcal{N}(0, 1)$ 出发，每一代抽取 $n = 20$ 个样本做 MLE 拟合。
1. 如果完全不掺新鲜数据（$\alpha = 0$），跑 $t = 10$ 代后，拟合方差的期望 $\mathbb{E}[\hat{\sigma}_{10}^2]$ 和均值漂移方差 $\mathrm{Var}(\hat{\mu}_{10})$ 各是多少？验证守恒律 $\mathbb{E}[\hat{\sigma}_{10}^2] + \mathrm{Var}(\hat{\mu}_{10}) = 1$；
2. 如果每代固定混入 $\alpha = 0.2$（即 $4$ 条真实样本 + $16$ 条合成样本），请用第 2 节的稳态闭式公式算出极限方差 $s_\infty$ 和均值漂移方差 $v_\infty$（写出精确分数）。

**题三（弱到强泛化的表征几何与过拟合反例）：** 设特征空间为 $\mathbb{R}^4$，真实概念 $f^*$ 落在强模型预训练冻结表征张成的二维子空间 $\mathcal{H}_{\text{strong}} = \mathrm{span}\{e_1, e_2\}$ 内。弱老师的误差向量为 $e = (0.3, 0.4, 0.6, 0.8)$。请计算弱老师的真实 MSE、强学生在 $\mathcal{H}_{\text{strong}}$ 内最小二乘拟合弱标签后的真实 MSE，以及均方误差意义下的 $\mathrm{PGR}_{\text{MSE}}$。如果放开全参数训练让模型容量覆盖整个 $\mathbb{R}^4$ 且不加正则，结果会怎样？

**题四（定量 Goodhart 偏差与留出集门控）：** 一支自动对齐研究 agent 团队在一个包含 $N = 1600$ 道二分类题的验证集上跑了 $K = 500$ 次零真实收益的实验（基线准确率 $p_0 = 0.5$）。请计算单次评测的标准误 $\sigma$，以及高斯极值上界 $\sigma\sqrt{2\ln K}$ 给出的虚假“最佳涨幅”（取 $\ln 500 \approx 6.2146$），并说明为什么盲测留出集或随时有效门控能堵住这个漏洞。

**题五（Amdahl 瓶颈与 RSI 奇点时间）：** 考虑宏观 RSI 精确模型 $\frac{dA}{dt} = \frac{\kappa A}{(1 - f) + f / A}$，初值 $A_0 = 1$，基准增速 $\kappa = 0.2\,\text{yr}^{-1}$。
1. 当 $f = 1$（完全闭环）时，求精确奇点时间 $t_{\text{sing}}$、第 $4$ 年末的能力倍率 $A(4)$，以及达到 $A = 10$ 所需的时间；
2. 当 $f = 0.8$（保留 $20\%$ 未自动化硬瓶颈）时，利用隐式精确解 $(1-f)\ln(A/A_0) + f(1/A_0 - 1/A) = \kappa t$，计算达到 $A = 10$ 需要多少年（取 $\ln 10 \approx 2.3026$），并解释为什么 $f = 0.8$ 时永远不会发生有限时间奇点。

### 参考答案与解题过程

#### 题一解答

直接代入 $P_{\text{eff}}(p; 4) = 1 - p^4 - (1 - p)^4$：
- $p = 0.1$：$1 - 0.1^4 - 0.9^4 = 1 - 0.0001 - 0.6561 = \mathbf{0.3438}$（约 $65.6\%$ 的组全错或全对、白烧算力）；
- $p = 0.5$：$1 - 0.5^4 - 0.5^4 = 1 - 0.0625 - 0.0625 = \mathbf{0.8750}$；
- $p = 0.9$：对称得 $\mathbf{0.3438}$。

求一阶与二阶导：

$$
P'_{\text{eff}}(p; 4) = -4p^3 + 4(1 - p)^3 = 0 \iff p^3 = (1 - p)^3 \iff p = 1 - p \iff p^* = \frac{1}{2},
$$

$$
P''_{\text{eff}}(p; 4) = -12\big[p^2 + (1 - p)^2\big] < 0 \quad (\forall\, p \in (0, 1)).
$$

二阶导处处严格小于 $0$，因此 $p = 0.5$ 是唯一的全局极大值点。

#### 题二解答

1. **纯合成自训练（$\alpha = 0, n = 20, t = 10, \sigma_0^2 = 1$）**：
   $$
   \mathbb{E}[\hat{\sigma}_{10}^2] = \left(\frac{19}{20}\right)^{10} = 0.95^{10} \approx \mathbf{0.5987},
   \qquad
   \mathrm{Var}(\hat{\mu}_{10}) = 1 - 0.95^{10} \approx \mathbf{0.4013}.
   $$
   两者相加 $0.5987 + 0.4013 = 1.0000 = \sigma_0^2$，精确满足总方差守恒律。

2. **混入 $\alpha = 0.2$ 新鲜数据（$n = 20$）**：
   先算 $\alpha(2 - \alpha) = 0.2 \times 1.8 = 0.36$，$\frac{\alpha}{n} = \frac{0.2}{20} = 0.01$，$\frac{1 - \alpha}{n} = \frac{0.8}{20} = 0.04$。代入稳态闭式公式：
   $$
   s_\infty = \frac{0.36 - 0.01}{0.36 + 0.04} = \frac{0.35}{0.40} = \mathbf{\frac{7}{8} = 0.875},
   \qquad
   v_\infty = 1 - s_\infty = \mathbf{\frac{1}{8} = 0.125}.
   $$
   只需保留 $20\%$ 的真实锚点，模型方差就稳稳停在 $87.5\%$，彻底阻断了向 $0$ 坍缩。

#### 题三解答

- 弱老师真实 MSE：$\|e\|^2 = 0.3^2 + 0.4^2 + 0.6^2 + 0.8^2 = 0.09 + 0.16 + 0.36 + 0.64 = \mathbf{1.25}$。
- 强学生投影到 $\mathcal{H}_{\text{strong}} = \mathrm{span}\{e_1, e_2\}$ 上，误差只保留 $e_\parallel = (0.3, 0.4, 0, 0)$，正交误差 $e_\perp = (0, 0, 0.6, 0.8)$ 被自动滤掉。因此 W2S 真实 MSE $= 0.3^2 + 0.4^2 = \mathbf{0.25}$。
- 均方误差意义下的 PGR：
  $$
  \mathrm{PGR}_{\text{MSE}} = \frac{1.25 - 0.25}{1.25 - 0} = \frac{1.00}{1.25} = \mathbf{0.80 \;(80\%)}.
  $$
- **全参数放开且无正则的后果**：函数空间扩张成整个 $\mathbb{R}^4$，此时 $e_\parallel = e$、$e_\perp = 0$，强学生把弱老师的错题原封不动全背下来，真实 MSE 退化回 $1.25$，$\mathrm{PGR}_{\text{MSE}}$ 掉到 **$0\%$**。

#### 题四解答

- 单次评测的二项分布标准误：
  $$
  \sigma = \sqrt{\frac{p_0(1 - p_0)}{N}} = \sqrt{\frac{0.5 \times 0.5}{1600}} = \frac{0.5}{40} = \mathbf{0.0125 \;(1.25\%)}.
  $$
- $K = 500$ 次零收益挑优的高斯极值上界：
  $$
  \sigma\sqrt{2\ln 500} \approx 1.25\% \times \sqrt{2 \times 6.2146} = 1.25\% \times 3.5255 \approx \mathbf{4.41\%}.
  $$
  （精确数值积分给出的期望最大值也高达 $3.037\sigma \approx \mathbf{3.80\%}$！）
- **堵漏机制**：如果只把最终选出的 $1$ 个候选拿到搜索期完全不可见的**盲测留出集**上复测，有效挑优次数瞬间从 $K = 500$ 降回 $K = 1$，极值选择偏差归零；或者在迭代筛选时启用基于 Ville 不等式 / $e$-process 的**随时有效门控**，把多次试探的检验阈值同步抬高，防止把纯噪声误判为真突破。

#### 题五解答

1. **完全闭环（$f = 1$）**：
   代入闭式解 $A(t) = \frac{A_0}{1 - \kappa A_0 t} = \frac{1}{1 - 0.2 t}$：
   - 奇点时间：$1 - 0.2 t_{\text{sing}} = 0 \implies t_{\text{sing}} = \mathbf{5.0\;\text{年}}$；
   - 第 $4$ 年末：$A(4) = \frac{1}{1 - 0.2 \times 4} = \frac{1}{0.2} = \mathbf{5.0}$；
   - 达到 $A = 10$：$\frac{1}{1 - 0.2 t} = 10 \implies 0.2 t = 0.9 \implies t = \mathbf{4.5\;\text{年}}$。

2. **保留 $20\%$ 硬瓶颈（$f = 0.8$）**：
   代入精确隐式解 $(1 - f)\ln(A/A_0) + f(1/A_0 - 1/A) = \kappa t$：
   $$
   0.2 \ln 10 + 0.8\left(1 - \frac{1}{10}\right) = 0.2\, t
   \implies
   0.2 \times 2.3026 + 0.8 \times 0.9 = 0.4605 + 0.7200 = 1.1805 = 0.2\, t,
   $$
   解得 $t \approx \mathbf{5.90\;\text{年}}$（比完全闭环多花约 $1.40$ 年）。
   **为什么永不出现有限时间奇点**：只要 $f < 1$，左边第一项 $(1 - f)\ln(A/A_0)$ 在 $A \to \infty$ 时发散到 $+\infty$，因此对任意有限时间 $t < \infty$，右边 $\kappa t$ 都是有限值，必然对应有限的 $A(t) < \infty$；大 $A$ 时系统只做稳态指数增长 $A(t) \sim e^{\frac{\kappa}{1-f} t}$，彻底消除了有限时间爆破。

---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [← 上一章](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/05-%E6%99%BA%E8%83%BD%E4%BD%93%E7%B3%BB%E7%BB%9F%E3%80%81Harness-%E5%B7%A5%E7%A8%8B%E4%B8%8E%E4%B8%8A%E4%B8%8B%E6%96%87%E5%8A%A8%E5%8A%9B%E5%AD%A6/) · [下一章 →](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/07-GPU-%E6%9E%B6%E6%9E%84%E3%80%81%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96%E4%B8%8E%E5%A4%A7%E8%A7%84%E6%A8%A1%E5%88%86%E5%B8%83%E5%BC%8F%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F/)
