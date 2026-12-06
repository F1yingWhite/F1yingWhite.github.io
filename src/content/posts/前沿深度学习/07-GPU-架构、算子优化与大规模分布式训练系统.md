---
title: 前沿深度学习 07｜GPU 架构、算子优化与大规模分布式训练系统
published: 2026-12-05
description: 从 GPU 存储层级与 Roofline 模型出发，零跳步拆解算子融合、分块 GEMM 与 Tensor Core/Bank Conflict、BF16/FP8 低精度数值陷阱，以及 ZeRO/FSDP、张量/流水线/上下文/专家并行（5D 并行）的显存、通信量与 MFU 账本。
image: ""
tags:
  - 深度学习
  - 前沿AI
  - GPU
  - 算子优化
  - 分布式训练
category: 深度学习
draft: false
slug: 前沿深度学习/07-GPU-架构、算子优化与大规模分布式训练系统
lang: zh_CN
---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [← 上一章](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/06-%E9%80%92%E5%BD%92%E8%87%AA%E6%88%91%E6%94%B9%E8%BF%9B%EF%BC%88RSI%EF%BC%89%E3%80%81%E8%87%AA%E5%8D%9A%E5%BC%88%E4%B8%8E%E5%8D%8F%E5%90%8C%E8%BF%9B%E5%8C%96%E7%B3%BB%E7%BB%9F/)

## 买了 989 TFLOPS 的 H100，为什么跑起模型来算力连 5% 都没吃满？

假设你刚租了一台 8 卡 NVIDIA H100 SXM 机器，账面参数看着赏心悦目：单卡 BF16 稠密 Tensor Core 峰值算力 **989 TFLOPS**，HBM3 显存 **80 GB**、带宽 **3.35 TB/s**。结果真把代码丢上去一跑，立刻撞上三个让人血压飙升的现场：

1. **单卡推理发呆**：你用单请求（batch = 1）跑一个 70B 模型的 Decode，一打 Profile，Tensor Core 利用率只有 **0.34%**——近一千 TFLOPS 的算力，有 99.6% 的时间全在干等显存搬数据；
2. **训练精度莫名卡死**：你想省显存，把权重和优化器全改成纯 BF16，跑了几百步 Loss 纹丝不动——检查梯度全是正常的 $10^{-3}$，结果权重自己把更新吞成了零；
3. **千卡集群越堆越慢**：把 70B 模型扩到 1024 张 H100 上训练，单卡吞吐死活上不去，MFU 卡在 30% 多，你根本不知道时间到底是被跨机 InfiniBand 通信吃掉了，还是死在流水线气泡、激活重计算，或者单卡算子本身没写好。

算法论文里的“计算量 $O(N)$”只是理想国的草稿，真落到硅片和千卡集群上，决定训练能不能跑完、推理贵不贵的，全是一笔笔冷酷的**硬件存储账、精度误差账与通信拓扑账**。这一章不跳步，从单颗 SM 里的寄存器和 Shared Memory Bank 出发，一路算到分块 GEMM、FP8 细粒度缩放，最后落到 5D 分布式并行和千卡 MFU 诊断。

---

## 1．GPU 硬件解剖、存储层级与 Roofline 铁律

### SM、Warp、SIMT 与存储金字塔

CPU 的设计哲学是把大部分晶体管花在超大的缓存和复杂的分支预测器上，让**单条线程跑得飞快（低延迟）**；GPU 反其道而行之，把硅片铺满成百上千个算术单元，靠同时挂起成千上万条线程来掩盖访存延迟，追求**总吞吐最大化**。

以 2026 年主流训练集群里的 **NVIDIA H100 SXM5** 为解剖样本（新一代 Blackwell B200 在同一套硬件哲学下把 BF16 峰值推到 ~2250 TFLOPS、FP8 推到 ~4500 TFLOPS、HBM3e 带宽推到 8 TB/s）：

- **SM（Streaming Multiprocessor，流多处理器）**：H100 共有 **132 个 SM**。每个 SM 里配 4 个 Warp 调度器、128 个 FP32 CUDA Core 和 4 个第四代 Hopper Tensor Core（专门一口气吞下小矩阵乘加）。
- **Warp（线程束）与 SIMT**：GPU 硬件**从来不单独调度一条线程**，而是把连续 **32 条线程** 打包成一个 **Warp**，共享同一个指令发射逻辑（SIMT，单指令多线程）。
  - **分支发散（Warp Divergence）的代价**：如果一个 Warp 里的 32 条线程碰上 `if (tid < 16) A(); else B();`，硬件没法两条路同时跑，只能先屏蔽后 16 条线程跑完 `A()`，再屏蔽前 16 条线程跑完 `B()`——有效吞吐直接腰斩！
  - **延迟隐藏（Latency Hiding）**：访问一次 HBM 显存要等 400–600 个时钟周期。SM 怎么不傻等？只要片上常驻的活跃 Warp 足够多（即足够高的 **Occupancy**），Warp 0 一发访存指令被卡住，调度器在 **0 周期切换开销** 下立刻切去执行 Warp 1、Warp 2……靠海量线程把长延迟盖得严严实实。

真正左右算子生死的，是下面这张逐级变大、但带宽断崖式暴跌的**存储与互联金字塔**（以单卡 H100 SXM5 计）：

| 层级 | 典型容量 | 延迟量级 | 带宽量级 | 谁来管 / 干什么用 |
| :--- | :--- | :--- | :--- | :--- |
| **Register File（寄存器）** | **256 KB / SM**（65,536 个 32-bit） | ~1 cycle | >100 TB/s（全片汇总） | 线程私有，放累加器与局部标量 |
| **Shared Memory / SRAM** | 最高 **228 KB / SM**（全片 ~30 MB） | ~20–30 cycles | ~33 TB/s（全片汇总） | 线程块（CTA）共享，分块复用的核心战场 |
| **L2 Cache** | **50 MB**（全片共享） | ~200 cycles | ~12 TB/s | 硬件缓存，跨 SM 复用矩阵块 |
| **HBM3（显存）** | **80 GB** | ~400–600 cycles | **3.35 TB/s** | 存权重、梯度、优化器与激活的主仓库 |
| **NVLink 4.0（机内 8 卡）** | 节点内直连 | ~1–2 $\mu$s | **900 GB/s 双向**（单向 450 GB/s） | 张量并行（TP）与机内集合通信 |
| **InfiniBand NDR（跨机）** | 机间网络 | ~2–5 $\mu$s | **400 Gb/s = 50 GB/s** 单向/卡 | 数据并行（DP）、PP、跨机 EP |

盯紧表里两个最悬殊的倍数：
1. **片上 SRAM 比 HBM 快 10 倍，但容量小了 2600 多倍**（30 MB vs 80 GB）——这就是第 2 节算子融合与分块 Tiling 存在的全部理由；
2. **机内 NVLink 单向带宽（450 GB/s）是跨机单卡 InfiniBand（50 GB/s）的 9 倍**——这就是第 4 节张量并行为什么死死锁在单机 8 卡以内的物理铁律。

### Roofline 模型推导：算力天花板与带宽斜坡

任意一个算子（Kernel），只需看两个硬指标：总浮点计算量 $W$（单位 FLOPs），以及从 HBM 读写搬运的总数据量 $Q$（单位 Bytes）。两者的比值叫做**算术强度（Arithmetic Intensity）**：

$$
I = \frac{W}{Q}\quad (\text{FLOPs/Byte}).
$$

假设 GPU 的峰值计算吞吐是 $P_{\text{peak}}$（FLOPs/s），HBM 峰值带宽是 $\mathrm{BW}$（Bytes/s）。算子做完计算最少花时间 $T_{\text{comp}} = W / P_{\text{peak}}$，搬完数据最少花时间 $T_{\text{mem}} = Q / \mathrm{BW}$。就算硬件神通广大、把计算和搬运做到 $100\%$ 重叠，总耗时也绝不可能短于两者的较大值：$T \ge \max(T_{\text{comp}},\, T_{\text{mem}})$。把总计算量 $W$ 除以耗时下界，立得 **Roofline（屋顶线）性能上界**：

$$
\boxed{
\mathrm{Perf}(I) = \frac{W}{\max\!\big(W / P_{\text{peak}},\; Q / \mathrm{BW}\big)} = \min\!\big(P_{\text{peak}},\; I \cdot \mathrm{BW}\big).
}
$$

斜坡 $I \cdot \mathrm{BW}$ 与平屋顶 $P_{\text{peak}}$ 相交的横坐标，叫**屋脊点 / 算力拐点（Ridge Point）**：

$$
\boxed{
I^* = \frac{P_{\text{peak}}}{\mathrm{BW}}.
}
$$

- 当 $I < I^*$ 时，算子落在斜坡上，是 **Memory-Bound（带宽受限）**：此时你哪怕把 Tensor Core 算力再翻十倍，运行时间也一毫秒都不会变快，唯一出路是**减少 HBM 搬运量 $Q$**；
- 当 $I \ge I^*$ 时，算子爬上平屋顶，进入 **Compute-Bound（算力受限）**：数据复用足够充分，终于开始吃满 Tensor Core。

**手算 H100 SXM5 的屋脊点：**
- **BF16 稠密 Tensor Core**：$P_{\text{peak}} = 989\text{ TFLOPS}$，$\mathrm{BW} = 3.35\text{ TB/s}$，所以
  $$
  I^*_{\text{BF16}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx \mathbf{295.2}\text{ FLOPs/Byte}.
  $$
- **FP8 稠密 Tensor Core**：算力直接翻倍到 $1979\text{ TFLOPS}$，但 HBM 带宽没变，拐点飙升到
  $$
  I^*_{\text{FP8}} = \frac{1979}{3.35} \approx \mathbf{590.7}\text{ FLOPs/Byte}!
  $$

这意味着在 H100 上，每从 HBM 搬来 **1 个字节**，你至少要在片上做 **295 次 BF16 浮点运算**（开 FP8 时甚至要 **591 次**），才算不浪费那张昂贵的卡。

### 两类经典算子的算术强度对比：为什么 Decode 天生撞墙？

#### 算子 A：逐元素算子（Elementwise，如残差加、SiLU、RMSNorm）

最简单的 BF16 向量相加 $z_i = x_i + y_i$（长度 $n$）：读 $x, y$ 写 $z$ 共搬 $3 \times 2n = 6n$ Bytes，只算 $n$ 次加法，$I = \frac{n}{6n} = \mathbf{0.17}$ FLOPs/Byte。就算算上乘方、开根号和缩放的 RMSNorm 或 SwiGLU 激活，每个元素也就做 $5\text{–}10$ 次浮点运算、读写 $4\text{–}6$ Bytes，算术强度停在 **$I \approx 0.5\text{–}2$ FLOPs/Byte**——离 $295.2$ 差了上百倍，铁定是 **Memory-Bound**。

#### 算子 B：矩阵乘法 GEMM（$C_{M\times N} = A_{M\times K} B_{K\times N}$，BF16）

每个输出元素要做 $K$ 次乘加（$2K$ FLOPs），总计算量 $W = 2MNK$。在最理想的下界下，矩阵 $A, B$ 各从 HBM 读一次、结果 $C$ 写一次，每元素 2 Bytes，最低搬运量 $Q = 2(MK + KN + MN)$ Bytes。于是 BF16 GEMM 的理论算术强度上界是：

$$
\boxed{
I_{\text{GEMM}} = \frac{2MNK}{2(MK + KN + MN)} = \frac{MNK}{MK + KN + MN}\quad (\text{BF16}).
}
$$

**手算同一个 70B 线性层权重（$K = N = 8192$）在两种场景下的天壤之别：**
1. **训练 / Prefill（大批量，$M = 4096$ tokens）**：
   $$
   I = \frac{4096 \times 8192 \times 8192}{4096\times 8192 + 8192^2 + 4096\times 8192} = \frac{4096 \times 8192}{16384} = \mathbf{2048}\text{ FLOPs/Byte} \gg 295.2.
   $$
   稳稳站在 Compute-Bound 屋顶上，只要底层分块写对，H100 就能轰出接近峰值的算力。
2. **单请求 Decode（矩阵-向量乘 GEMV，$M = 1$ token）**：
   $$
   I = \frac{1 \times 8192 \times 8192}{8192 + 8192^2 + 8192} = \frac{8192}{8194} \approx \mathbf{0.9998}\text{ FLOPs/Byte}!
   $$
   代入 Roofline：可达算力上限 $\mathrm{Perf} = 0.9998 \times 3.35 \approx \mathbf{3.35\text{ TFLOPS}}$，仅占 989 TFLOPS 峰值的 **$0.34\%$**！我们把 $134\text{ MB}$ 的权重矩阵整块从 HBM 扛进片上，辛辛苦苦只算了一个 token 就把它扔掉了。

那 Decode 的批量 $M$ 得攒到多大，才能刚刚爬上屋脊点？令 $\frac{M K N}{M(K+N) + KN} = 295.22$，代入 $K = N = 8192$ 解得：

$$
M^* = \frac{295.22 \times 8192^2}{8192^2 - 295.22 \times 16384} \approx \mathbf{318.2}\text{ tokens}.
$$

这正好接上了我们在 [前沿深度学习 03 · 前沿大模型架构、稀疏 MoE 与高效注意力系统](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/03-%E5%89%8D%E6%B2%BF%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%9E%B6%E6%9E%84%E3%80%81%E7%A8%80%E7%96%8F-MoE-%E4%B8%8E%E9%AB%98%E6%95%88%E6%B3%A8%E6%84%8F%E5%8A%9B%E7%B3%BB%E7%BB%9F/) 里讲的推理解法：Continuous Batching（硬凑大 $M$）、投机采样（一次并行验证 $\gamma+1$ 个 token，相当于把单请求的 $M$ 放大 $\gamma+1$ 倍）和低比特权重量化（把权重字节数从 2B 砍成 0.5B，让同样 $M$ 下的 $I$ 直接翻 4 倍），本质全都是在跟这条 Roofline 斜坡死磕。

![NVIDIA H100 SXM5 BF16（989 TFLOPS）与 FP8（1979 TFLOPS）对数-对数 Roofline 模型，标注朴素 GEMM、融合 RMSNorm、单请求 Decode GEMV、无/有 L2 Swizzle 的 Tiled GEMM 与 Prefill GEMM 六类算子的算术强度与性能上限](/notes-assets/4dc20bf888a87e85c03baedf.svg)

---

## 2．算子优化：算子融合、分块 GEMM 与 Tensor Core 底层技巧

搞明白 Roofline 之后，所有 GPU 算子优化其实就干两件事：**对 Memory-Bound 算子拼命砍 HBM 读写（算子融合）；对 Compute-Bound 算子把 SRAM/L2 复用榨干并喂饱 Tensor Core（分块、消 Bank Conflict 与异步流水线）。**

### 算子融合（Kernel Fusion）：砍掉中间张量的 HBM 往返

看 Transformer 每层都跑的 **`Residual Add + RMSNorm`** 链路：给定输入 $x, r \in \mathbb{R}^{B\times S\times H}$ 与缩放参数 $\gamma \in \mathbb{R}^H$（均为 BF16，由于 $H \ll BSH$，忽略 $\gamma$ 的微小读写），要算：

$$
h = x + r, \qquad y = \frac{h}{\sqrt{\frac{1}{H}\sum_{j=1}^H h_j^2 + \varepsilon}} \odot \gamma.
$$

我们来算一笔精确的 HBM 流量账（设张量总元素数 $E = BSH$，1 份张量 $= 2E$ Bytes）：

- **PyTorch Eager 分开启动 4 个 Kernel（不融合）**：
  1. `h = x + r`：读 $x, r$，写 $h$ $\to$ **3 份**；
  2. `s = mean(h * h, dim=-1)`：哪怕归约本身不把 `h*h` 落盘，也得重读一遍 $h$ $\to$ **1 份**（若未融合 `h*h` 还要再加 2 份）；
  3. `h_norm = h * rsqrt(s + eps)`：再读 $h$，写 `h_norm` $\to$ **2 份**；
  4. `y = h_norm * gamma`：读 `h_norm`，写 $y$ $\to$ **2 份**。
  保守合计搬运 $3 + 1 + 2 + 2 = \mathbf{8}$ **份张量（$16E$ Bytes）**！中间结果 `h`、`h_norm` 在 HBM 和芯片之间来来回回白跑了好几趟。
- **融合成单 Kernel（SRAM / 寄存器驻留）**：
  一个线程块（CTA）包揽一整行 $h \in \mathbb{R}^H$：一次从 HBM 读入 $x, r$ 到片上寄存器，直接在寄存器里算 `h = x + r`、做片上 Warp Shuffle / SRAM 归约求出均方根、就地乘以 `rsqrt` 和 $\gamma$，最后只把结果 $y$（以及后续残差要用的 $h$）写回 HBM。
  - 若只需写回 $y$：读 $x, r$ 写 $y$，仅 **3 份（$6E$ Bytes）**；
  - 若同时保留 $h$ 给下一段残差：读 $x, r$ 写 $h, y$，仅 **4 份（$8E$ Bytes）**。
  HBM 流量直接砍掉 **$50\%\text{–}62.5\%$**！因为这是纯 Memory-Bound 算子，少搬一半数据就是实打实的 **$2\times\text{–}2.67\times$ 端到端加速**。

顺手算一下紧跟在 MLP 里的 **SwiGLU 激活** `out = (u * sigmoid(u)) * v`（$u, v \in \mathbb{R}^{B\times S\times D_{ff}}$）：不融合要拆成 `sig = sigmoid(u)`（读 1 写 1）、`tmp = u * sig`（读 2 写 1）、`out = tmp * v`（读 2 写 1）共 **8 份**；融合后读 $u, v$ 写 `out` 只要 **3 份**，流量同样直降 $62.5\%$（$2.67\times$ 加速）。这也是为什么 `torch.compile`（TorchInductor）和 Triton 编译器一开，光靠自动融合逐元素和归约链路就能白捡几十个点的训练提速。

#### 实战内核 1：Triton 融合 `Residual-Add + RMSNorm`（含寄存器与带宽核算）

下面是一段可以直接在 H100 上编译运行的生产级 Triton 内核：每个 Program（对应一个 CUDA CTA）包揽一整行 token 向量 $h \in \mathbb{R}^H$，把残差相加、FP32 均方根归约与 $\gamma$ 缩放一次性压缩进单次 HBM 读写：

```python
import triton
import triton.language as tl

@triton.jit
def fused_add_rmsnorm_kernel(
    x_ptr, r_ptr, gamma_ptr, y_ptr, h_out_ptr,
    stride_row, H, eps,
    BLOCK_SIZE: tl.constexpr,   # 须为 >= H 的最小 2 的幂（如 H=8192 -> 8192）
):
    row_idx = tl.program_id(0)                      # 1 个 CTA 负责 1 条 token 行
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < H
    row_offset = row_idx * stride_row + cols

    # 1) 单次 HBM 合并读取（BF16 -> FP32 驻留片上寄存器，避免归约精度丢失）
    x = tl.load(x_ptr + row_offset, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row_offset, mask=mask, other=0.0).to(tl.float32)
    gamma = tl.load(gamma_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # 2) 片上残差加 + FP32 均方根归约（编译器自动降级为 Warp Shuffle + 极小 SRAM 归约）
    h = x + r
    mean_sq = tl.sum(h * h, axis=0) / H
    inv_rms = tl.rsqrt(mean_sq + eps)
    y = h * inv_rms * gamma

    # 3) 仅写回残差流 h（供下一子层复用）与归一化输出 y（BF16）
    tl.store(h_out_ptr + row_offset, h.to(tl.bfloat16), mask=mask)
    tl.store(y_ptr + row_offset, y.to(tl.bfloat16), mask=mask)

def fused_add_rmsnorm(x, r, gamma, eps=1e-6):
    # x, r: [N_rows, H] (BF16), gamma: [H] (BF16)
    N_rows, H = x.shape
    y = x.new_empty((N_rows, H))
    h_out = x.new_empty((N_rows, H))
    BLOCK_SIZE = triton.next_power_of_2(H)
    fused_add_rmsnorm_kernel[(N_rows,)](
        x, r, gamma, y, h_out,
        x.stride(0), H, eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=8,            # 256 线程/CTA
    )
    return y, h_out
```

**按 Llama-3 70B 真实尺寸（$N_{\text{rows}} = BS = 4096,\; H = 8192,\; E = 33{,}554{,}432$）做硬件与带宽核算：**
- **片上寄存器与占用率账本**：`num_warps = 8` 即 256 线程/CTA，每条线程仅分摊 $8192 / 256 = \mathbf{32}$ 个元素。驻留 `h`（32 个 FP32 寄存器）加上加载临时值与地址标量合计约 **$64\text{–}96$ 寄存器/线程**（远低于单线程 255 寄存器硬上限）。单 CTA 最多占 $256 \times 96 \times 4\text{ B} = \mathbf{96\text{ KiB}}$（二进制 $1\text{ KiB} = 1024\text{ B}$），在 H100 单 SM 的 $256\text{ KiB}$ 寄存器文件里可同时驻留 **2 个并发 CTA（16 个活跃 Warp/SM）**，足以彻底盖住 400–600 周期的 HBM 延迟。
- **HBM 流量与理想耗时账本**：每元素约 5 次有效浮点运算（加、平方、归约、乘 `inv_rms`、乘 `gamma`）。
  - 未融合 4 Kernel：搬运 $16E = \mathbf{536.87\text{ MB}}$，在 $3.35\text{ TB/s}$ HBM3 上理论下界 **$160.3\,\mu\text{s}$**；
  - 融合且写回 `y, h`（上面代码）：搬运 $8E = \mathbf{268.44\text{ MB}}$（`gamma` 仅 $16\text{ KB}$ 常驻 L2 可忽略），算术强度 $I = \frac{5E}{8E} = \mathbf{0.625}$ FLOPs/Byte（Roofline 上限 $2.09\text{ TFLOPS}$），理论下界直接砍半到 **$80.1\,\mu\text{s}$**；若无需写回 `h`，搬运 $6E = \mathbf{201.33\text{ MB}}$，理论下界再压至 **$60.1\,\mu\text{s}$**。

### 分块 GEMM（Tiled GEMM）：为什么单靠 SRAM 还不够，还得靠 L2 Swizzle？

上一节算 GEMM 理论算术强度时，我们假设 $A, B$ 只从 HBM 读了一次。但如果你天真地写个朴素 CUDA Kernel——每条线程算一个输出元素 $C_{ij} = \sum_{k=1}^K A_{ik} B_{kj}$ 且不经过 SRAM 缓存：
- 算一个 $C_{ij}$ 就要从 HBM 读 $K$ 个 $A$ 元素和 $K$ 个 $B$ 元素；
- 算完所有 $MN$ 个输出，总 HBM 读取量高达 $2MNK$ 个元素 $= 4MNK$ Bytes（BF16）！
- 此时的实际算术强度暴跌成 $I_{\text{naive}} = \frac{2MNK}{4MNK} = \mathbf{0.5}$ FLOPs/Byte——把好端端的 Compute-Bound 算子硬生生写成了最慢的 Memory-Bound！

**2D 分块（Tiling）的推导：**
把输出矩阵 $C_{M\times N}$ 切成 $\frac{M}{B_M} \times \frac{N}{B_N}$ 个大小为 $B_M \times B_N$ 的输出块，每个 CTA 负责一块，累加器 $C_{\text{tile}}$ 死死驻留在寄存器里。沿着公共维 $K$ 以步长 $B_K$ 循环 $\frac{K}{B_K}$ 轮：
- 每轮把大小为 $B_M \times B_K$ 的 $A$ 子块和 $B_K \times B_N$ 的 $B$ 子块搬进 Shared Memory（SRAM）；
- 在片上用这两个子块一口气算完 $2 B_M B_N B_K$ 次乘加，累加进寄存器里的 $C_{\text{tile}}$；
- 整个 $K$ 循环全跑完，才把 $C_{\text{tile}}$ 一次性写回 HBM。

算一下所有 CTA 合计的输入读取总量（BF16，每元素 2 Bytes）：

$$
\begin{aligned}
Q_{\text{read}}
&= \underbrace{\frac{M}{B_M} \cdot \frac{N}{B_N}}_{\text{CTA 总数}} \cdot \underbrace{\frac{K}{B_K}}_{K\text{ 步数}} \cdot 2\big(B_M B_K + B_K B_N\big) \\
&= \boxed{2MNK\left(\frac{1}{B_N} + \frac{1}{B_M}\right)\text{ Bytes}.}
\end{aligned}
$$

盯紧这条公式里的两个精妙事实：
1. **$B_K$ 居然在总流量里精确消掉了！** 因为 $B_K$ 减半虽然让每步搬的数据减半，但步数正好翻倍（选择 $B_K$ 的真正依据是对齐 Tensor Core 指令形状、填满多级流水线，同时不撑爆 228 KB 的 SRAM 上限）；
2. 忽略最后写回 $C$ 的 $2MN$ 字节（当 $K \gg B_M, B_N$ 时很小），单 CTA 视角的有效算术强度变成：
   $$
   I_{\text{CTA}} = \frac{2MNK}{2MNK\left(\frac{1}{B_M} + \frac{1}{B_N}\right)} = \frac{B_M B_N}{B_M + B_N}.
   $$

**手算检验（经典配置 $B_M = B_N = 128,\; B_K = 64$，BF16）：**
- **每级流水线的 SRAM 占用**：$2 \times (128\times 64 + 64\times 128) = 32{,}768$ Bytes $= \mathbf{32\text{ KB}}$。就算开 4 级流水线缓冲也只占 $128\text{ KB}$，稳稳塞进 H100 单 SM 的 228 KB SRAM；
- **读取流量缩减倍数**：从朴素的 $4MNK$ Bytes 降到 $2MNK(\frac{1}{128} + \frac{1}{128}) = \frac{1}{32}MNK$ Bytes，**足足砍掉了 128 倍**！
- **等一下！检查单 CTA 算术强度**：
  $$
  I_{\text{CTA}} = \frac{128 \times 128}{128 + 128} = \mathbf{64}\text{ FLOPs/Byte}!
  $$

**停下来看这个反直觉的漏洞：** $64$ 明明还远远小于 H100 的屋脊点 $295.2$ FLOPs/Byte！如果每个 CTA 都真傻傻地自己从 HBM 读数据，那 H100 跑分块 GEMM 的算力上限就会被死死卡在 $64 \times 3.35 = 214$ TFLOPS（连四分之一都不到），可现实里 cuBLAS 和写得好的 Triton GEMM 随随便便就能飙到 **800+ TFLOPS**——多出来的复用去哪找的？

答案藏在金字塔的下一层：**50 MB 全片共享 L2 Cache + 块级 Swizzle 调度（Triton 里的 `GROUP_SIZE_M`）**！如果 132 个 SM 按行优先把整行输出块铺开，同一时刻跑的 CTA 共享 $A$ 的同一行、却各读各的 $B$ 列，把 L2 冲刷得一干二净；但如果把调度顺序重排成 $8\times 8$ 的“超块（Super-Tile）”波前推进，同一批 64 个 CTA 只需从 HBM 把对应的 8 块 $A$ 和 8 块 $B$ **各读进 L2 一次**，片上 SM 之间通过 12 TB/s 的 L2 互相复用 $8\times$，HBM 真实算术强度瞬间从 $64$ 乘上 $8$ 冲到 **$512$ FLOPs/Byte $\gg 295.2$**，彻底击穿屋脊点！

#### 实战内核 2：带 L2 Swizzle（`GROUP_SIZE_M`）的 Triton 分块 GEMM 与 SRAM/寄存器占用核算

把上面的数学直接翻译成可读、可运行的 Triton 矩阵乘内核，注意看开头的 `GROUP_SIZE_M` 超块重排与 `tl.dot` 的 FP32 累加器：

```python
@triton.jit
def matmul_l2_swizzle_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,      # 128
    BLOCK_N: tl.constexpr,      # 128
    BLOCK_K: tl.constexpr,      # 64
    GROUP_SIZE_M: tl.constexpr, # 8（按 8 行一组沿 N 推进，放大 L2 复用）
):
    # 1) 1D Program ID -> 2D L2-Swizzle 超块坐标 (pid_m, pid_n)
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # 2) 初始化当前 CTA 负责的 A[BLOCK_M, BLOCK_K] 与 B[BLOCK_K, BLOCK_N] 指针
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # 3) FP32 累加器常驻寄存器（绝不能用 BF16 累加，见第 3 节数值陷阱）
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remaining = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_remaining, other=0.0)
        acc = tl.dot(a, b, acc)                     # 触发 Tensor Core BF16xBF16->FP32 MMA
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # 4) 循环结束一次性 cast 回 BF16 写回 HBM
    c = acc.to(tl.bfloat16)
    cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_mask = (cm[:, None] < M) & (cn[None, :] < N)
    tl.store(c_ptr + cm[:, None] * stride_cm + cn[None, :] * stride_cn, c, mask=c_mask)
```

**精确核算 $B_M = 128,\; B_N = 128,\; B_K = 64$（BF16 输入 / FP32 累加）在 H100 单 SM 上的资源硬天花板：**

| 资源维度 | 精确计算公式（1 KiB = 1024 B） | 占用数值 | H100 单 SM 上限 | 对单 SM 并发 CTA 数的约束 |
| :--- | :--- | :--- | :--- | :--- |
| **单级流水线 SRAM** | $2\text{ B} \times (128\times 64 + 64\times 128)$ | **$32.0\text{ KiB}$** | $228\text{ KiB}$ | 3 级占 $96\text{ KiB}$（最多 2 CTA）；**4 级占 $128\text{ KiB}$（仅容 1 CTA）** |
| **FP32 累加器寄存器** | $128 \times 128 = 16{,}384$ 个 32-bit 寄存器 | **$64.0\text{ KiB}$** | $256\text{ KiB}$ | 仅累加器就吃掉全 SM 寄存器的 $1/4$ |
| **单 CTA 总寄存器（`num_warps=8`）** | 256 线程 ×（64 累加 + ~72 操作数/地址 ≈ 136 regs） | **$136.0\text{ KiB}$** | $256\text{ KiB}$ | $2 \times 136 = 272 > 256 \implies$ **同样锁死 1 CTA/SM**（Warp 占用率 $12.5\%$） |
| **单 CTA 总寄存器（`num_warps=4`）** | 128 线程 ×（128 累加 + ~96 操作数/地址 ≈ 224 regs） | **$112.0\text{ KiB}$** | 255 regs/线程 | 紧贴 255 寄存器悬崖，稍加融合即触发 **Local Memory 溢出** |
| **$8\times 8$ 超块全 $K=8192$ L2 驻留** | $2\text{ B} \times (8\cdot 128\cdot 8192 + 8\cdot 8192\cdot 128)$ | **$33.55\text{ MB}$** | $50\text{ MB}$ L2 | 全程装进 L2，$I_{\text{HBM}}$ 从 $64 \to \mathbf{512}$ FLOPs/Byte |

盯紧表里的第三行：**在大型 GEMM 里，12.5% 的 Warp 占用率（1 CTA/SM）完全不等于低性能！** 因为 1 个 CTA 内的 8 个 Warp 配合 4 级异步预取流水线，就已经把 SM 里全部 4 颗 Tensor Core 喂得严严实实；反而是盲目把 `num_warps` 压成 4 试图凑高并发，会撞穿 255 寄存器/线程红线、把寄存器溢出到 HBM，性能瞬间腰斩。

### Shared Memory Bank Conflict、Swizzling 与 Hopper 异步流水线

数据好不容易搬进 SRAM 了，能不能 1 拍喂进寄存器，还要过 **Bank Conflict（存储体冲突）** 这一关。

GPU 的 Shared Memory 在物理上切成了 **32 个独立并行访问的 Bank**，每个 Bank 宽 **4 字节（32-bit，正好一个 FP32 或两个 BF16）**。字节地址 `addr` 落在哪个 Bank，由极简取模公式决定：

$$
\boxed{
\mathrm{bank}(\text{addr}) = \left\lfloor \frac{\text{addr}}{4} \right\rfloor \bmod 32.
}
$$

当一个 Warp 的 32 条线程同时发起 SRAM 访存时：如果 32 条线程落在 32 个不同的 Bank（或者多条线程读**完全相同的地址**触发硬件广播），1 个周期齐活；但如果 $k$ 条线程同时访问**同一个 Bank 的不同地址**，硬件被迫串行化成 $k$ 次事务（$k$-way Bank Conflict），带宽暴跌成 $1/k$。

**经典 32-way 冲突反例（矩阵转置 / GEMM 读列）：**
把一个 $32 \times 32$ 的 FP32 矩阵按行优先塞进 SRAM，`A[row][col]` 对应的 4 字节字偏移是 $32 \cdot \text{row} + \text{col}$。
- **按行读**（第 $t \in [0, 31]$ 号线程读 `A[0][t]`）：$\mathrm{bank} = t \bmod 32$，32 个 Bank 均匀铺满，**0 冲突**；
- **按列读**（第 $t$ 号线程读 `A[t][0]`）：字偏移是 $32t$，于是
  $$
  \mathrm{bank}(t) = (32 t) \bmod 32 \equiv \mathbf{0}\quad (\forall t = 0,1,\dots,31)!
  $$
  32 条线程全部挤爆 Bank 0，发生最极端的 **32-way Bank Conflict**，吞吐直接掉成 $1/32$！

工程上有两把手术刀：
1. **Padding（行尾补 1 列）**：把数组声明改成 `float A[32][33]`。列读字偏移变成 $33t$，Bank 编号 $(33t) \bmod 32 = (32t + t) \bmod 32 = t \bmod 32$，32 条线程瞬间全部错开！缺点是浪费约 $3\%$ 的珍贵 SRAM，且破坏 128 字节对齐，喂不了 Tensor Core 的宽向量加载指令；
2. **XOR Swizzling（零浪费、Tensor Core 标配）**：不加多余列，而是把逻辑坐标 `(row, col)` 存到物理列 `col_phys = col ^ row`（实际 CUTLASS / Hopper `wgmma` 在 16-byte 向量块粒度上对低比特做异或）。因为异或是群上的双射，无论固定哪一行还是哪一列，另外一维跑遍 $0\dots 31$ 时 `col ^ row` 都恰好是 $0\dots 31$ 的一个**无重复置换**——行读、列读统统 0 冲突，还一字节都不浪费！

**从手写软件流水线到 Hopper 硬件异步（FlashAttention-3 与 Triton）：**
即便解决了 Bank Conflict，传统 CUDA 核函数里线程还得一边搬数据、一边算乘法。到了 Hopper（H100）和 Blackwell 架构，硬件直接祭出了三件套，彻底改写了高性能算子（尤其是 **FlashAttention-3**）的写法：

1. **TMA（Tensor Memory Accelerator）**：芯片自带的异步多维 DMA 引擎。以前要整个 Warp 算索引、发加载指令、占寄存器搬砖；现在只需 **1 条线程** 发一条 TMA 描述符，硬件后台自动把多维张量块从 HBM 搬进 SRAM、顺带自动完成 XOR Swizzle，算力线程完全腾出手；
2. **`wgmma`（Warpgroup MMA）**：由 4 个 Warp（128 条线程）联手驱动的异步 Tensor Core 矩阵指令，直接从 SRAM 读取操作数，吞吐拉满；
3. **Producer–Consumer Warp Specialization（生产者-消费者线程束特化）**：FlashAttention-3 把一个 CTA 里的 3 个 Warpgroup（384 条线程）劈成两班人马，并借助 Hopper 硬件指令 `setmaxnreg` 动态重切 **256 KiB/SM 寄存器文件**：
   - **Producer Warpgroup（WG0，128 线程）**：主动降配到 **40 regs/线程**（仅占 $128 \times 40 \times 4\text{ B} = \mathbf{20\text{ KiB}}$），专职发 TMA 描述符把下一块 $K_t, V_t$ 异步搬进 3 级环形 SRAM 缓冲 `buf[t % 3]`（每级 $32\text{ KiB}$，3 级合计 **$96\text{ KiB} \le 228\text{ KiB}$**），并调用 `mbarrier.arrive.expect_tx` 通知硬件字节数；
   - **Consumer Warpgroups（WG1 + WG2，256 线程）**：顺势升配到 **232 regs/线程**（占 $256 \times 232 \times 4\text{ B} = \mathbf{232\text{ KiB}}$，全 CTA 合计 **$252\text{ KiB} \le 256\text{ KiB/SM}$**，零溢出！），专职轮流在 `mbarrier.wait(full[k])` 就绪后驱动 Tensor Core 跑 `wgmma` 与 SFU 算在线 Softmax，消费完毕再发 `mbarrier.arrive(empty[k])` 归还缓冲槽。

下面用精确的时间轴拆解 **Hopper TMA + `mbarrier` + `wgmma` 3 级软件流水线**如何把三路硬件彻底咬合重叠：

```text
时间拍 (Stage)     |      T0       |      T1       |      T2 (稳态)  |      T3 (稳态)  |      T4 (稳态)
-------------------+---------------+---------------+-----------------+-----------------+----------------
Producer WG0       | TMA Load K0,V0| TMA Load K1,V1| TMA Load K2,V2  | wait empty[0]   | wait empty[1]
(40 regs/th, DMA)  |   -> buf[0]   |   -> buf[1]   |   -> buf[2]     | TMA K3->buf[0]  | TMA K4->buf[1]
                   |               v               v                 v                 v
mbarrier 同步事件   |          [full[0]]       [full[1]]         [full[2]]         [full[0]]
                   |               |               |     ^           |     ^           |
Consumer WG1       | wait full[0]  | wgmma Tile 0  | wgmma Tile 1    | wgmma Tile 2    | wgmma Tile 3
(Tensor Core)      |  (预热空转)    |  读 buf[0]    |  读 buf[1]      |  读 buf[2]      |  读 buf[0]
                   |               |               | arrive empty[0] | arrive empty[1] | arrive empty[2]
Consumer WG2       |  (流水线预热)  |  (流水线预热)  | SFU Softmax 0   | SFU Softmax 1   | SFU Softmax 2
(SFU exp2/rescale) |               |               | (与 wgmma1 并行) | (与 wgmma2 并行) | (与 wgmma3 并行)
```

从 `T2` 进入稳态起，**HBM TMA 搬运、Tensor Core `wgmma` 矩阵乘、SFU 指数归约**三路硬件管线真正做到 $100\%$ 全重叠，这正是 FlashAttention-3 能把 H100 上注意力算力利用率从 FA-2 的 ~35% 一举推到 ~75%（开 FP8 达 ~1.2 PFLOPS）的物理底牌。

![Hopper 架构 Producer–Consumer 3 级 TMA + mbarrier + wgmma + SFU 异步重叠流水线（含 256 KiB 寄存器重分配）与 Shared Memory 32-Bank XOR Swizzling 无冲突映射图](/notes-assets/220d17dfa1d9322ff9c69235.svg)

而在日常研发里，你没必要动不动就手写几千行带 `wgmma` 和 `mbarrier` 的 CUDA/PTX。正如前面两段完整内核所展示的，**Triton** 把编程抽象从“单条线程”抬升到 **Block / Tile 级**：程序员只需按数学分块写出 `tl.load`、`tl.dot`、`tl.store`，编译器后端在 Hopper 目标上会自动降级出合并访存、SRAM XOR Swizzle、多级 TMA 异步流水线与寄存器分配——几十行 Python 就能写出达到 cuBLAS / 手写 CUDA 八九成功力的定制融合算子。

---

## 3．低精度训练的数值账本：FP32 / FP16 / BF16 / FP8 的精度陷阱与破局

前面算过，H100 从 FP32 降到 BF16 再降到 FP8，每降一档显存流量砍一半、Tensor Core 峰值算力翻一倍。既然低精度这么香，为什么不能直接全链路纯 BF16 甚至纯 FP8 裸奔？拆开 IEEE 754 浮点数的比特位就一清二楚。

### 浮点位布局、机器精度与动态范围

任意正规浮点数表示为 $(-1)^s \times 2^{e - \text{bias}} \times (1 + f)$，其中 $s$ 是 1 位符号，$e$ 占 $E$ 位指数决定**动态范围（能表示多大/多小的数）**，尾数 $f$ 占 $M$ 位决定**相对精度（机器精度 $\epsilon = 2^{-M}$，即 $1.0$ 和下一个可表示浮点数之间的间隔）**。五种训练常用格式一张表全摆平：

| 格式 | 位分布 (S-E-M) | Bias | 机器精度 $\epsilon = 2^{-M}$ | 最小正规数 | 最大正规数 | 核心角色 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FP32** | 1 - 8 - 23 | 127 | $2^{-23} \approx 1.19\times 10^{-7}$ | $1.18\times 10^{-38}$ | $3.40\times 10^{38}$ | 主权重、优化器状态、累加器 |
| **FP16** | 1 - 5 - 10 | 15 | $2^{-10} \approx 9.77\times 10^{-4}$ | $6.10\times 10^{-5}$ | **$65{,}504$** | 早期混合精度（须配 Loss Scaling） |
| **BF16** | 1 - 8 - 7 | 127 | $2^{-7} \approx 7.81\times 10^{-3}$ | $1.18\times 10^{-38}$ | $3.40\times 10^{38}$ | 现代混合精度默认主力 |
| **FP8 E4M3** | 1 - 4 - 3 | 7 | $2^{-3} = 0.125$ | $2^{-6} = 0.015625$ | **$448$**（无 $\infty$） | 前向激活/权重（及细粒度全程） |
| **FP8 E5M2** | 1 - 5 - 2 | 15 | $2^{-2} = 0.25$ | $6.10\times 10^{-5}$ | **$57{,}344$** | 传统 FP8 反向梯度 |

（注：OCP / NVIDIA 的 **E4M3** 专门牺牲了 $\pm\infty$ 编码，把全 1 指数里除 `S.1111.111` 作为 NaN 外的位都腾出来表正规数，才把上限从 $240$ 抢救到 $2^{15-7}\times(1 + 6/8) = \mathbf{448}$；而 **E5M2** 沿用 IEEE 规则保留 $\pm\infty$，最大正规数是 $2^{30-15}\times(1 + 3/4) = \mathbf{57{,}344}$。）

### 手算反例：为什么纯 BF16 权重更新会彻底“卡死”？

把数值稳定性的直觉（参考 [线性代数 10 · 正定、矩阵微分与数值稳定性](/posts/%E6%95%B0%E5%AD%A6/%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0%E6%95%99%E7%A8%8B/10-%E6%AD%A3%E5%AE%9A%E3%80%81%E7%9F%A9%E9%98%B5%E5%BE%AE%E5%88%86%E4%B8%8E%E6%95%B0%E5%80%BC%E7%A8%B3%E5%AE%9A%E6%80%A7/)）拉到 BF16 的 7 位尾数上，拿笔算一个极其平常的 SGD/Adam 更新步：

假设某个权重当前值为 $w = 1.0$，学习率 $\eta = 10^{-3}$，梯度 $g = -1.0$，所以期望的更新步是：

$$
w_{\text{new}} = 1.0 + 10^{-3} = 1.001.
$$

看看纯 BF16 执行这次加法会发生什么：
1. 在 $w = 1.0 = 2^0 \times (1.0000000)_2$ 处，BF16 相邻两个可表示数的最小间距（Unit in the Last Place）是：
   $$
   \mathrm{ULP}_{\text{BF16}}(1.0) = 2^{-7} = \frac{1}{128} = \mathbf{0.0078125}.
   $$
2. 按 IEEE 754 就近舍入到偶数（Round-to-Nearest-Even），只有当增量**严格超过半个 ULP**——也就是 $2^{-8} = \mathbf{0.00390625}$——结果才会跳到下一个 BF16 刻度 $1.0078125$。（若是负向更新 $1.0 - \Delta w$，由于跨到指数 $2^{-1}$，下方间距减半为 $2^{-8}$，半个 ULP 为 $2^{-9} \approx 0.001953$，依然比 $0.001$ 大近一倍！）
3. 我们的真实更新量 $0.001$ 远小于 $0.00390625$，于是：
   $$
   \boxed{
   \mathrm{fl}_{\text{BF16}}(1.0 + 10^{-3}) = \mathbf{1.0000000},\qquad
   \mathrm{fl}_{\text{BF16}}(1.0 - 10^{-3}) = \mathbf{1.0000000}!
   }
   $$

**哪怕你连续训练一万步，每步梯度都明明白白指着正确方向，纯 BF16 权重照样被舍入误差死死焊在 $1.0$ 上一动不动（Swamping / 更新停滞）！** 同理，在维度 $K = 8192$ 的内积 $\sum_{k=1}^K a_k b_k$ 里，一旦部分和滚到 $64.0$，BF16 间距就膨胀成 $\mathrm{ULP}_{\text{BF16}}(64) = 64 \times 2^{-7} = \mathbf{0.5}$——后面所有绝对值小于 $0.25$ 的乘积项全被无声吞噬。

这就是现代混合精度训练两条绝对不能破的规矩：
1. **FP32 主权重（Master Weights）+ FP32 累加器**：矩阵乘的输入吃 BF16（省一半带宽、享 2× Tensor Core 算力），但 Tensor Core 内部乘积累加必须用 **FP32**，且优化器永远在 **FP32 主权重** 上做更新（$1.0$ 处 $\mathrm{ULP}_{\text{FP32}} \approx 1.19\times 10^{-7}$，轻松吃下 $10^{-3}$ 甚至 $10^{-6}$ 的细微更新），更新完再 cast 一份 BF16 给下轮前向用；
2. **为什么 FP16 需要动态损失缩放（Dynamic Loss Scaling），而 BF16 不需要？** 回看上面的位布局表：FP16 只有 5 位指数，最小正规数是 $6.1\times 10^{-5}$（最小次正规数 $5.96\times 10^{-8}$），深层网络里大批落在 $10^{-7}\text{–}10^{-5}$ 的反向梯度一进 FP16 就下溢归零，所以必须先把 Loss 乘以一个大数 $S$（如 $2^{16}$）把梯度整体抬高，反传后再除以 $S$，一旦撞穿 $65{,}504$ 冒出 Inf/NaN 就把 $S$ 减半并跳过该步。而 BF16 直接借用了 FP32 完整的 **8 位指数**，动态范围一模一样，彻底省去了 Loss Scaling 的麻烦。

### 前沿破局：FP8 细粒度分块量化（DeepSeek-V3 Tilewise Scaling）

把精度再往下压到 **FP8（E4M3）** 时，动态范围暴缩到 $[-448, 448]$，立刻撞上大模型著名的**离群通道（Outlier Channels）难题**。

**手算离群值怎么毁掉粗粒度 Per-Tensor FP8 量化：**
假设一个激活张量里 $99.9\%$ 的正常元素落在 $[-1, 1]$，唯独某一根离群通道冲到了 $100$。为了不让 $100$ 上溢，整张张量只能选同一个缩放因子：

$$
s_{\text{tensor}} = \frac{100}{448} \approx 0.2232.
$$

看看正常数值被除完之后惨成什么样：
- $x = 0.002$ 缩放后变成 $0.002 / 0.2232 \approx 0.00896$，跌进 E4M3 次正规区间（最小步长 $2^{-9} \approx 0.001953$），反量化后变成 $0.00218$，相对误差瞬间飙到 **$9\%$**；
- 稍微再小一点的 $x = 0.0002$，缩放后只有 $0.000896 < \frac{1}{2}\cdot 2^{-9} = 0.000977$，**直接被量化成精确的 `0.0`**！一根离群通道，毁了整张张量几百万个正常元素的精度。

传统方案（如早期 Transformer Engine）用“前向 E4M3 + 反向 E5M2 + 历史窗口延迟缩放（Delayed Scaling）”勉强维系，但一上万亿参数依然容易发散。**DeepSeek-V3 的 FP8 训练方案**用三刀精准手术彻底打通了大规模 FP8 稳定训练：

1. **细粒度分组缩放（Fine-Grained Tilewise / Blockwise Scaling）**：
   - 激活张量按 **$1 \times 128$**（每条 token 内每 128 个通道配一个独立 FP32 缩放因子 $s_a$）；
   - 权重矩阵按 **$128 \times 128$**（每个 $128\times 128$ 块配一个独立 FP32 缩放因子 $s_w$）。
   这样离群值被死死关在自己那 128 维的小隔间里，其余所有正常块的缩放因子缩小了 $100\times$，精度几乎无损；而且在线实时算当前块的最大值（Online Quantization），不用再赌历史步的统计滞后。
2. **揭秘 Hopper 硬件隐藏坑与定期 FP32 提升（Periodic Promotion）**：
   很多人以为 H100 的 FP8 `wgmma` 累加器是满血 FP32（23 位尾数），其实硬件为了省面积，FP8 `wgmma` 内部累加器的有效尾数精度**只有约 14 位（1 位符号 + 8 位指数 + ~13 位有效尾数）**！当 $K = 8192$ 连续累加时，内部舍入误差会滚到 $1\%\text{–}2\%$。
   DeepSeek-V3 的解法非常巧：恰好借着 $1\times 128$ / $128\times 128$ 的块边界，每在 Tensor Core 里累加完 $N_C = 128$ 步（4 条 `wgmma` 指令），就把局部和拉回 CUDA Core 真正的 23 位尾数 FP32 寄存器里，顺手乘上该块的缩放因子 $s_a \cdot s_w$ 再做外层累加！一次操作同时搞定了“反量化缩放”和“高精度累加”，最终训练 Loss 与 BF16 基线的相对偏差压到了 **$< 0.25\%$**。

---

## 4．大规模分布式训练的 5D 并行、通信量与 MFU 诊断

单卡算子再快，70B 甚至 671B 参数的模型连塞都塞不进一张 80 GB 的 H100。接下来我们把整个分布式训练系统拆成一本透明的**显存账、通信账与 MFU 诊断账**。

### 单卡显存账本：16 Bytes/Param 与激活显存

对一个有 $\Psi$ 个参数的模型，用标准**混合精度 AdamW**（BF16 前后向 + FP32 主权重与优化器）训练，静态模型状态一共要吃多少显存？逐项清点：
- BF16 权重：$2\Psi$ Bytes；
- BF16 梯度：$2\Psi$ Bytes；
- FP32 主权重：$4\Psi$ Bytes；
- FP32 AdamW 一阶矩 $m$：$4\Psi$ Bytes；
- FP32 AdamW 二阶矩 $v$：$4\Psi$ Bytes。

五项相加，得出人手必备的**静态训练显存铁律**：

$$
\boxed{
M_{\text{static}} = (2 + 2 + 4 + 4 + 4)\Psi = 16\Psi\text{ Bytes}.
}
$$

**拿 70B Dense 模型（$\Psi = 7 \times 10^{10}$）算一下（全文容量与带宽统一采用十进制 SI 单位 $1\text{ GB} = 10^9\text{ Bytes}$）：**
仅模型静态状态就要吃掉 $16 \times 70 = \mathbf{1120\text{ GB}}$（合 $1043\text{ GiB}$）——还没算一条训练数据的激活值，就已经塞爆了 **14 张 80 GB 的 H100**！

**再看动态激活显存（Activation Memory）：**
反向传播求导需要暂存前向的中间激活。按照 Megatron-LM 逐算子清点的经典结果，每层 Transformer（BF16，微批大小 $b$、序列长 $s$、隐藏维 $h$、注意力头数 $a$）在不做重计算时，单层激活显存约为：

$$
M_{\text{act/layer}} \approx s b h \left(34 + \frac{5 a s}{h}\right)\text{ Bytes},
$$

其中 $34\,sbh$ 来自各线性层输入、LayerNorm 与激活函数，而 $\frac{5as}{h}\,sbh = 5 a b s^2$ 来自随序列长度**平方爆炸**的注意力打分矩阵与 Softmax/Dropout 掩码。

还是代入 70B 参数（$L = 80,\; h = 8192,\; a = 64,\; b = 1,\; s = 4096$）：
- $sbh = 4096 \times 1 \times 8192 \approx 3.355 \times 10^7$ 个元素；
- 平方注意力系数 $\frac{5 a s}{h} = \frac{5 \times 64 \times 4096}{8192} = \mathbf{160}$，居然比线性项 $34$ 大了近 5 倍！
- 不做重计算时，80 层总激活高达 $80 \times 3.355\times 10^7 \times (34 + 160) \approx \mathbf{520.8\text{ GB}}$！
- 开启 **FlashAttention + 选择性激活重计算（Selective Activation Recomputation）**——只扔掉贵且便宜重算的注意力矩阵（$160$ 这一项直接归零），保留线性层激活——80 层总激活瞬间暴跌 $5.7\times$，缩水到 **$91.3\text{ GB}$**；若开启全量重计算（Full Checkpointing），每层只存输入 $2sbh$ Bytes，代价是多跑一遍前向（约多花 $33\%$ 计算量）。

### DP 与 ZeRO-1/2/3（FSDP）：Ring AllReduce 带宽定理

当卡数 $P$ 增多，最基础的数据并行（DDP）让每张卡各自跑不同数据，反向后用 **AllReduce** 把 $P$ 份梯度求平均。为了算清通信时间，先零跳步推导 **Ring AllReduce** 的精确通信量：

把 $P$ 张卡连成一个逻辑圆环，每张卡手里的梯度向量总大小 $M$ 字节，等切成 $P$ 份（每份 $M/P$ 字节）：
1. **阶段 1（Reduce-Scatter）**：共跑 $P - 1$ 拍。每拍每张卡把自己手里对应的 1 份（$M/P$ 字节）发给右邻居，同时把左邻居发来的 1 份累加到自己本地分片上。$P - 1$ 拍后，第 $r$ 张卡手里正好攒齐了第 $r$ 份**完整的全局归约结果**。每张卡累计发送 $\frac{P-1}{P} M$ 字节；
2. **阶段 2（All-Gather）**：再跑 $P - 1$ 拍。每张卡把自己攒齐的那 1 份完整结果顺着环接力发一圈，覆盖掉其他卡上的半成品。每张卡再发送 $\frac{P-1}{P} M$ 字节。

两阶段相加，每张卡的**精确通信量（发送量 = 接收量）**为：

$$
\boxed{
V_{\text{Ring-AllReduce}} = 2\,\frac{P - 1}{P}\,M \approx 2M\quad (P \gg 1).
}
$$

若链路单向带宽为 $B$、单跳网络延迟为 $\alpha$，总耗时为 $T_{\text{Ring}} = 2(P-1)\alpha + 2\frac{P-1}{P}\frac{M}{B}$。**带宽项居然与卡数 $P$ 无关！** 这叫带宽最优性。

为了把两阶段的接力过程彻底看穿，下表逐拍追踪 **$P = 4$ 张卡（$G_0 \to G_1 \to G_2 \to G_3 \to G_0$）** 的 4 个分片 $[C_0, C_1, C_2, C_3]$ 状态（用 `0+3` 简记 $c_k^{(0)} + c_k^{(3)}$，用 **$\mathbf{S_k}$** 表示集齐 4 卡的完整归约分片 $0+1+2+3$）：

| 阶段 / 拍数 | 本拍各卡向右邻居发送的分片 | $G_0$ 本地分片 $[C_0, C_1, C_2, C_3]$ | $G_1$ 本地分片 | $G_2$ 本地分片 | $G_3$ 本地分片 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **初始状态** | — | `[0, 0, 0, 0]` | `[1, 1, 1, 1]` | `[2, 2, 2, 2]` | `[3, 3, 3, 3]` |
| **RS 第 1 拍** | $G_0\!\to\!C_0,\; G_1\!\to\!C_1,\; G_2\!\to\!C_2,\; G_3\!\to\!C_3$ | `[0, 0, 0, 0+3]` | `[0+1, 1, 1, 1]` | `[2, 1+2, 2, 2]` | `[3, 3, 2+3, 3]` |
| **RS 第 2 拍** | $G_0\!\to\!C_3,\; G_1\!\to\!C_0,\; G_2\!\to\!C_1,\; G_3\!\to\!C_2$ | `[0, 0, 0+2+3, 0+3]` | `[0+1, 1, 1, 0+1+3]` | `[0+1+2, 1+2, 2, 2]` | `[3, 1+2+3, 2+3, 3]` |
| **RS 第 3 拍（RS 终）** | $G_0\!\to\!C_2,\; G_1\!\to\!C_3,\; G_2\!\to\!C_0,\; G_3\!\to\!C_1$ | `[0, `**`S1`**`, 0+2+3, 0+3]` | `[0+1, 1, `**`S2`**`, 0+1+3]` | `[0+1+2, 1+2, 2, `**`S3`**`]` | `[`**`S0`**`, 1+2+3, 2+3, 3]` |
| **AG 第 1 拍** | $G_0\!\to\!\mathbf{S_1},\; G_1\!\to\!\mathbf{S_2},\; G_2\!\to\!\mathbf{S_3},\; G_3\!\to\!\mathbf{S_0}$ | `[`**`S0`**`, `**`S1`**`, 0+2+3, 0+3]` | `[0+1, `**`S1`**`, `**`S2`**`, 0+1+3]` | `[0+1+2, 1+2, `**`S2`**`, `**`S3`**`]` | `[`**`S0`**`, 1+2+3, 2+3, `**`S3`**`]` |
| **AG 第 2 拍** | $G_0\!\to\!\mathbf{S_0},\; G_1\!\to\!\mathbf{S_1},\; G_2\!\to\!\mathbf{S_2},\; G_3\!\to\!\mathbf{S_3}$ | `[`**`S0`**`, `**`S1`**`, 0+2+3, `**`S3`**`]` | `[`**`S0`**`, `**`S1`**`, `**`S2`**`, 0+1+3]` | `[0+1+2, `**`S1`**`, `**`S2`**`, `**`S3`**`]` | `[`**`S0`**`, 1+2+3, `**`S2`**`, `**`S3`**`]` |
| **AG 第 3 拍（完成）** | $G_0\!\to\!\mathbf{S_3},\; G_1\!\to\!\mathbf{S_0},\; G_2\!\to\!\mathbf{S_1},\; G_3\!\to\!\mathbf{S_2}$ | `[`**`S0, S1, S2, S3`**`]` | `[`**`S0, S1, S2, S3`**`]` | `[`**`S0, S1, S2, S3`**`]` | `[`**`S0, S1, S2, S3`**`]` |

#### 精确推导：千卡集群（$P = 1024$）下 Ring vs Double-Binary-Tree 的 $\alpha$–$\beta$ 拐点 $M^*$

Ring 的致命软肋在于延迟项 $2(P-1)\alpha$ 随卡数 $P$ 线性膨胀。NCCL 在千卡规模会引入 **Double-Binary-Tree（双二叉树，DBT）**——用两棵互补二叉树（任意卡在一棵树中做内部节点、在另一棵树中必为叶子节点）把延迟项压成 $O(\log_2 P)$，同时尽量吃满链路带宽 $B$：

$$
T_{\text{Ring}}(M) = 2(P - 1)\alpha + 2\,\frac{P - 1}{P}\,\frac{M}{B}, \qquad
T_{\text{Tree}}(M) = 2\log_2 P \cdot \alpha + 2\,\frac{M}{B}.
$$

令 $T_{\text{Ring}}(M^*) = T_{\text{Tree}}(M^*)$，两边同时消去公共因子 $2$，立得**理想带宽下的精确拐点消息大小**：

$$
\frac{1}{P}\frac{M^*}{B} = \big(P - 1 - \log_2 P\big)\alpha
\;\Longrightarrow\;
\boxed{
M^*_{\text{ideal}} = P\big(P - 1 - \log_2 P\big)\alpha B.
}
$$

**代入千卡 InfiniBand NDR 实战参数（$P = 1024,\; \log_2 P = 10,\; B = 50\text{ GB/s},\; \alpha = 3\,\mu\text{s}$）：**
1. **延迟地板悬殊 102 倍**：Ring 空载起跳延迟高达 $2 \times 1023 \times 3\,\mu\text{s} = \mathbf{6.14\text{ ms}}$，而 DBT 仅 $2 \times 10 \times 3\,\mu\text{s} = \mathbf{0.06\text{ ms}}$；
2. **理论理想拐点惊人地大**：因为理想 DBT 的渐近带宽系数 $2$ 只比 Ring 的 $2\frac{P-1}{P}$ 多了微乎其微的 $\frac{1}{1024}$，所以 $M^*_{\text{ideal}} = 1024 \times 1013 \times (3\times 10^{-6}) \times (50\times 10^9) \approx \mathbf{155.60\text{ GB}}$（$\alpha = 2\,\mu\text{s}$ 时为 $103.73\text{ GB}$，$\alpha = 5\,\mu\text{s}$ 时达 $259.33\text{ GB}$）！
3. **工程实际拐点**：在真实 IB 交换机上，双二叉树因跨层分块流水与网卡争用，有效带宽效率常略低于 Ring（设 $\eta_{\text{tree}} \approx 0.90$，即带宽项为 $\frac{2}{\eta_{\text{tree}}}\frac{M}{B}$）。重新解方程得：
   $$
   M^*_{\text{real}} = \frac{(P - 1 - \log_2 P)\alpha B}{\frac{1}{\eta_{\text{tree}}} - \frac{P - 1}{P}}
   = \frac{1013 \times 3\times 10^{-6} \times 50\times 10^9}{1.1111 - 0.9990} \approx \mathbf{1.36\text{ GB}}.
   $$
   看一眼 $P = 1024$ 时的实测对比：同步 $M = 10\text{ MB}$ 的小张量（如 LayerNorm 梯度），Ring 要 **$6.54\text{ ms}$** 而 DBT 仅 **$0.46\text{ ms}$**（**快 14 倍**）；但当单次梯度桶大到 $M > 1.4\text{ GB}$ 时，Ring 更高的实测带宽效率开始反超。这就是为什么 NCCL 运行时会按消息字节数动态在 Tree 与 Ring 之间自动切档——千卡训练里切忌手贱强行写死 `NCCL_ALGO=Ring`！

**ZeRO（Zero Redundancy Optimizer）/ PyTorch FSDP** 的洞察极其毒辣：DDP 里 $P$ 张卡傻乎乎地存了 $P$ 份一模一样的优化器状态、梯度和权重，而且你看 Ring AllReduce 的第 1 阶段——**Reduce-Scatter 结束那一刻，每张卡手里本来就刚好只留着 $1/P$ 份完整梯度！** 何必急着 All-Gather 完整梯度？直接拿各自手里那 $1/P$ 份梯度，去更新各自保管的那 $1/P$ 份优化器状态和 FP32 主权重，更新完再 All-Gather 新的 BF16 权重不就行了吗？

于是立刻长出三档 ZeRO（以参数量 $\Psi$、BF16 权重/梯度各占 $2\Psi$ Bytes、单卡通信量按 $P \gg 1$ 近似计）：

| 方案 | 切分对象 | 单卡静态显存（Bytes） | 每步单卡总通信量（Bytes） | 通信分解明细 |
| :--- | :--- | :--- | :--- | :--- |
| **DDP** | 无 | $16\Psi$ | $4\Psi$（即 $2\Psi$ 个 BF16 元素） | 梯度 AllReduce（$4\Psi$） |
| **ZeRO-1** | 优化器状态（$12\Psi$） | $4\Psi + \frac{12\Psi}{P}$ | **$4\Psi$（零额外开销！）** | 梯度 RS（$2\Psi$）+ 权重 AG（$2\Psi$） |
| **ZeRO-2** | 优化器 + 梯度（$14\Psi$） | $2\Psi + \frac{14\Psi}{P}$ | **$4\Psi$（零额外开销！）** | 梯度按层 RS（$2\Psi$）+ 权重 AG（$2\Psi$） |
| **ZeRO-3 / FSDP** | 全切（优化器+梯度+权重） | **$\frac{16\Psi}{P}$** | **$6\Psi$（多 $50\%$ 通信）** | 前向权重 AG（$2\Psi$）+ 反向权重 AG（$2\Psi$）+ 梯度 RS（$2\Psi$） |

看清楚 **ZeRO-1 / ZeRO-2 几乎是免费午餐**：一字节通信都没多花，单卡静态显存直接打到近 $1/4$（$P$ 大时从 $16\Psi$ 降到 $2\Psi\text{–}4\Psi$）；而 **ZeRO-3 / FSDP** 用多 $50\%$ 的通信（把前向用完就扔的 BF16 权重在反向前重新 All-Gather 一次，且可通过按层异步预取与计算重叠），换来了彻底的 $1/P$ 显存线性切分。

### TP + SP（张量并行与序列并行，Megatron-LM）

光靠 ZeRO 切静态参数还不够：如果单层权重或激活太大、或者 Batch Size 不够扩那么大 DP，就得把**单个矩阵乘法劈开给 $T$ 张卡并行算**——这就是 Megatron-LM 的 **Tensor Parallelism（TP）**。

看一个两层 MLP：$Y = \sigma(X A) B$。如果两层随便切，中间要反复同步激活；Megatron 的绝妙配对是 **第一层按列切（Column-Parallel），第二层按行切（Row-Parallel）**：

$$
A = \begin{bmatrix} A_1 & A_2 & \cdots & A_T \end{bmatrix}, \qquad
B = \begin{bmatrix} B_1 \\ B_2 \\ \vdots \\ B_T \end{bmatrix}.
$$

1. 每张卡拿到相同的输入 $X$，各自独立算 $Z_i = \sigma(X A_i)$。因为激活函数 $\sigma$ 是逐元素的，完全不需要跟别的卡说话；
2. 每张卡接着独立算局部乘积 $Y_i = Z_i B_i$；
3. 按分块矩阵乘法法则，$Y = \sum_{i=1}^T Z_i B_i = \sum_{i=1}^T Y_i$，只在出口做 **1 次 AllReduce**！

Multi-Head Attention 完全同构：把 $W_Q, W_K, W_V$ 按注意力头维度列切、把输出投影 $W_O$ 按行切，也是出口 **1 次 AllReduce**。

**算清每层 TP 的精确通信量：**
每层 Transformer 前向有 2 次 AllReduce（Attention 1 次 + MLP 1 次），反向传播对偶地也有 2 次 AllReduce，共 **4 次 AllReduce**。每次同步的激活张量是 BF16 格式的 $B S H$ 个元素（即 $2BSH$ Bytes）。套用 Ring AllReduce 公式 $2\frac{T-1}{T} M$，每层 TP 的单卡总通信量（前向+反向）为：

$$
\boxed{
V_{\text{TP/layer}} = 4 \times 2\,\frac{T-1}{T}\,(2BSH) = 16\,\frac{T-1}{T}\,BSH\text{ Bytes}.
}
$$

顺带看一眼 **序列并行（Sequence Parallelism, SP）** 怎么做到“一字节不多传，白省非矩阵层激活显存”：在纯 TP 下，LayerNorm、Dropout 和残差连接在 $T$ 张卡上重复存了 $T$ 份完整的 $BSH$ 激活。SP 只是把原本的 1 次 AllReduce **拆成它天然的两半**——线性层出口只做 **Reduce-Scatter**（顺便按序列维切成 $S/T$），每张卡只在自己的 $S/T$ 片段上做 LayerNorm / Dropout，进下一个线性层之前再做 **All-Gather** 拼回完整序列！因为 $V_{\text{RS}} + V_{\text{AG}} \equiv V_{\text{AR}}$，**总通信量一字节都没变**，却把剩下的激活显存也按 $1/T$ 砍干净了。

**手算为什么 TP 几乎必须锁死在单机 8 卡 NVLink 里：**
取 70B 模型单层参数（$H = 8192,\; BS = 4096,\; T = 8$）：
- 单层 TP 通信量：$V_{\text{TP/layer}} = 16 \times \frac{7}{8} \times 4096 \times 8192 \approx \mathbf{0.470\text{ GB}}$；
- 单层每张卡的线性前后向计算量：70B 共 80 层，每层约 $0.875\text{B}$ 参数，总 FLOPs $\approx 6 \times 0.875\times 10^9 \times 4096 \approx 21.5$ TFLOPs，分给 8 张卡每张约 $2.69$ TFLOPs——在 H100 上以 $70\%$ 效率跑完只要 **$3.88\text{ ms}$**；
- 对比通信耗时：走机内 NVLink（450 GB/s 单向），$0.470 / 450 \approx \mathbf{1.04\text{ ms}}$（还能与部分计算重叠）；如果硬跨机走单卡 InfiniBand（50 GB/s 单向），通信时间瞬间暴涨到 **$9.40\text{ ms}$**——通信比计算本身还长 2.4 倍，整机算力直接雪崩！

### PP、CP（Ring Attention）与 EP（专家并行）

跨出单机 8 卡后，还有三个维度的并行各自解决一个专门的瓶颈，合起来就是现代超大规模训练的 **5D 并行（DP + TP + PP + CP + EP）**：

#### 1. 流水线并行（PP）：气泡率、1F1B、Interleaved 与 DualPipe

把 $L$ 层模型按层顺序切给 $p$ 个阶段（Stages），每阶段跨机点对点（P2P）只传极小的边界激活 $2BSH$ Bytes（比 TP 小一个数量级，极度省跨机带宽）。为了不让其它 $p-1$ 个阶段一直干等，把一个 Global Batch 切成 $m$ 个 Micro-batches 依次塞进流水线。

无论是先做完所有前向再做反向的 **GPipe**，还是稳态阶段“做 1 个前向紧跟 1 个反向”把峰值在途激活从 $m$ 份压到最多 $p$ 份的 **1F1B（One Forward One Backward）**，热身和冷却阶段加起来都会浪费掉 $(p - 1)$ 个前向槽位和 $(p - 1)$ 个反向槽位。于是流水线空闲气泡占比精确为：

$$
\boxed{
f_{\text{bubble}}^{\text{1F1B}} = \frac{(p - 1)(T_F + T_B)}{(m + p - 1)(T_F + T_B)} = \frac{p - 1}{m + p - 1}.
}
$$

为了进一步压缩气泡，工业界演化出两代杀器：
- **Interleaved 1F1B（虚拟阶段 $v$）**：每张卡不放连续的 $L/p$ 层，而是隔着放 $v$ 个更薄的小块（每个块耗时缩为 $1/v$），气泡占比被压成 $\frac{p - 1}{v m + p - 1}$（代价是阶段间 P2P 通信次数增为 $v$ 倍）；
- **DualPipe（DeepSeek-V3 双向流水线）**：把反向传播细拆成**激活梯度反传 $B_{\text{in}}$（$\nabla_X = \nabla_Y W^\top$，在关键路径上必须立刻回传给上游）**与**权重梯度计算 $W$（$\nabla_W = X^\top \nabla_Y$，无上游依赖，可以随时挪进气泡空隙）**，并同时从流水线的**左右两端**反向喂入两路 Micro-batch！在稳态阶段把正反两路组合成 `[F & B]` 双向重叠单元，用一对前向+反向的计算窗口彻底覆盖跨节点 MoE All-to-All 通信。

对比三代流水线的气泡精确公式（记 $F$ 为单块前向耗时，$B = B_{\text{in}} + W$ 为完整反向耗时，$W$ 为权重梯度耗时，$F\&B$ 为重叠单元耗时）：
- **1F1B**：$T_{\text{bubble}}^{\text{1F1B}} = (p - 1)(F + B)$；
- **ZB1P（Zero-Bubble 1F1B）**：$T_{\text{bubble}}^{\text{ZB1P}} = (p - 1)(F + B - 2W)$；
- **DualPipe**：$T_{\text{bubble}}^{\text{DualPipe}} = \left(\frac{p}{2} - 1\right)\big(F\&B + B - 3W\big)$。

当 $F \approx B_{\text{in}} \approx W = 1$（即 $B = 2,\; F\&B = 3$）时，在 DeepSeek-V3 的 $p = 16,\; m = 120$ 配置下，1F1B 气泡占比 $\frac{15\times 3}{120\times 3 + 45} = \mathbf{11.11\%}$，而 DualPipe 被一刀压到 $\frac{7\times 2}{120\times 3 + 14} = \mathbf{3.74\%}$（气泡直降三分之二，仅以对称双副本参数 $2\times$ 为代价——在大 EP=64 切分下几乎无感）。

下面用精确的 **ASCII 调度时间轴** 对照 1F1B（$p = 4, m = 5$，每阶段 10 个有效槽 + 6 个气泡槽）与 DualPipe（$p = 4$ 双向对冲，含 `B_in / W` 拆分与稳态 `[F&B]` 重叠单元解剖）：

```text
[A] 标准 1F1B (p=4, m=5, F=1, B=1; Warmup -> Steady 1F1B -> Cooldown; 峰值激活 <= p = 4 份)
Slot | 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15  | 有效/气泡
-----+-------------------------------------------------+-----------
S0   | F0 F1 F2 F3 .. .. .. B0 F4 B1 .. B2 .. B3 .. B4 | 10 / 6 (峰值存 F0..F3 共 4 份)
S1   | .. F0 F1 F2 F3 .. B0 .. B1 F4 B2 .. B3 .. B4 .. | 10 / 6 (峰值存 3 份)
S2   | .. .. F0 F1 F2 B0 F3 B1 .. B2 F4 B3 .. B4 .. .. | 10 / 6 (峰值存 2 份)
S3   | .. .. .. F0 B0 F1 B1 F2 B2 F3 B3 F4 B4 .. .. .. | 10 / 6 (峰值存 1 份)
       |<Warmup>|        |<Steady 1F1B>|  |<Cooldown>|

[B] DualPipe 双向流水线 (p=4; L->R 用大写 F/B/W, R->L 用小写 f/b/w; [F&B] 为双向重叠稳态块)
Slot |  0    1    2     3     4     5     6     7    8    9   10   11
-----+-----------------------------------------------------------------
R0   |  F    F  [F&B] [F&B] [F&B] [F&B] [F&B] [F&B]  B    B    W    W
R1   |  ..   F  [F&B] [F&B] [F&B] [F&B] [F&B] [F&B] [F&B] B    W    W
R2   |  ..   f  [F&B] [F&B] [F&B] [F&B] [F&B] [F&B] [F&B] b    w    w
R3   |  f    f  [F&B] [F&B] [F&B] [F&B] [F&B] [F&B]  b    b    w    w

[C] 放大单个稳态 [F&B] 重叠单元（计算流 112 SM ∥ 通信流 20 SM，拆出 W 填补尾部空隙）
计算流 (Tensor Core): |  MLA_F  |  MoE_F  |   B_in (激活梯度)   |  W (权重梯度)  |
通信流 (EP IB A2A)  : | Disp_F  | Comb_B  |       Comb_F       |    Disp_B     |
```

![标准 1F1B 与 DeepSeek-V3 DualPipe 双向调度对比（展示 B_in 与 W 拆分隐藏 EP All-to-All），以及 P=4 Ring AllReduce 分块接力与 P=1024 环/树延迟拐点曲线](/notes-assets/149328bc817371ae2d5a8a75.svg)

#### 2. 上下文并行（CP / Ring Attention）：长序列的零暴露通信条件

当上下文拉长到 128K 甚至 1M，哪怕把模型切完了，单卡连一条序列的激活和 Attention 都装不下。**Context Parallelism（Ring Attention）** 把序列 $S$ 沿长度维切给 $C$ 张卡，每张卡持有长度 $L_c = S / C$ 的 $Q_i, K_i, V_i$，排成圆环：每轮用本地 $Q_i$ 和手头的 $(K_j, V_j)$ 跑分块 FlashAttention（靠第 03 章的在线 Softmax 增量累加），**同时异步把 $(K_j, V_j)$ 传给下一张卡**。

什么时候通信能被计算 $100\%$ 盖住？算一下单轮前向的算通比（Batch = $B$，总头维 $H$，GQA 下的 KV 维 $d_{kv} = H / g_{\text{GQA}}$，BF16）：
- 单轮注意力块计算量：$W_{\text{ring}} = 4 B L_c^2 H$ FLOPs（$Q_i K_j^\top$ 和 $P_{ij} V_j$ 各 $2 B L_c^2 H$）；
- 单轮发送一块 $(K_j, V_j)$ 的数据量：$Q_{\text{ring}} = 2 \times (B L_c d_{kv}) \times 2 = 4 B L_c d_{kv}$ Bytes；
- 两者一除，得出极其清爽的**算通比**：
  $$
  \frac{W_{\text{ring}}}{Q_{\text{ring}}} = \frac{S}{C} \cdot \frac{H}{d_{kv}} = L_c \cdot g_{\text{GQA}}\quad (\text{FLOPs/Byte}).
  $$
  拿 70B GQA（$g_{\text{GQA}} = 8$）跑 $S = 128\text{K}$、$C = 8$ 检验：$L_c = 16{,}384$，算通比高达 $16{,}384 \times 8 = \mathbf{131{,}072}$ FLOPs/Byte（即使计入因果掩码只算一半也有 $65{,}536$），远超 H100/NVLink 的算通比（$989\text{T}/450\text{G} \approx 2198$），甚至远超跨机 IB（$989\text{T}/50\text{G} \approx 19{,}780$）——长上下文越长，Ring Attention 的通信就藏得越彻底！

#### 3. 专家并行（EP，MoE 专属）：为什么细粒度专家天生怕跨机通信？

对稀疏 MoE 模型，把 $E$ 个专家分给 $P_E$ 张卡。路由之后必须用 **All-to-All** 把每个 token 的隐藏向量（维数 $H$）发给选中的 top-$k$ 个专家所在卡，算完 SwiGLU（中间维 $D_e$，3 个矩阵共 $6 H D_e$ FLOPs/专家）再 All-to-All 传回来。

算一下最坏情况下（全部路由到远端卡）单 token 每层前向的**算通比**：
- 计算量：$W_{\text{EP,fwd}} = 6 k H D_e$ FLOPs；
- 通信量（发去 + 传回，BF16）：$Q_{\text{EP,fwd}} = 2 \times (2 k H) = 4 k H$ Bytes；
- 两者相除，$k$ 和 $H$ 居然全消掉了：
  $$
  \boxed{
  \frac{W_{\text{EP,fwd}}}{Q_{\text{EP,fwd}}} = \frac{6 k H D_e}{4 k H} = \frac{3}{2} D_e\quad (\text{FLOPs/Byte}).
  }
  $$

这个公式一针见血地揭露了细粒度 MoE 的系统痛点：**专家切得越细（$D_e$ 越小），All-to-All 通信占比越惨！** 以 DeepSeek-V3 为例，单个细粒度专家宽度 $D_e = 2048$，BF16 下算通比只有 $\frac{3}{2}\times 2048 = \mathbf{3072}$ FLOPs/Byte——而 H100 对单卡 50 GB/s InfiniBand 的硬件算通比高达 **$19{,}780$ FLOPs/Byte**！要是朴素裸跑跨机 All-to-All，通信时间会是计算时间的 6 倍多。这就是 DeepSeek-V3 为什么必须同时祭出 **Node-Limited Routing（限制每个 token 最多跨 4 个节点）+ FP8 Dispatch（把通信字节砍半）+ DualPipe 计算通信全重叠** 三板斧的真正数学原因。

### MFU 公式与千卡集群实战诊断

集群跑起来了，怎么衡量一百万美元的算力到底发挥了几成？行业唯一硬通货是 **MFU（Model FLOPs Utilization，模型算力利用率）**。

先从头核对一遍 Transformer 每 token 的精确训练计算量：
1. **线性层（权重参数总量 $N$）**：前向矩阵乘 $Y = XW$ 需要 $2N$ FLOPs/token；反向要算激活梯度 $\nabla_X = \nabla_Y W^\top$（$2N$）和权重梯度 $\nabla_W = X^\top \nabla_Y$（$2N$），共 $4N$ FLOPs/token；前后向合计 **$6N$ FLOPs/token**。（注意：开启激活重计算会多跑一遍前向，让硬件实际干了 $8N$ FLOPs，那叫 **HFU**；MFU 坚持只认数学必需的 $6N$，防止“拿重计算刷高利用率”的自欺欺人。）
2. **长上下文自注意力项（$L$ 层、序列长 $S$、注意力总头维 $H$）**：单层单条序列前向有 2 个矩阵乘（$QK^\top$ 和 $PV$）共 $4 S^2 H$ FLOPs；反向有 4 个矩阵乘（$dO V^\top, P^\top dO, dS K, dS^\top Q$）共 $8 S^2 H$ FLOPs，合计每条序列 $12 L S^2 H$ FLOPs（即每 token $12 L S H$）。因为解码器有因果下三角掩码，精确计算量减半为每条序列 $6 L S^2 H$（每 token **$6 L S H$**）。

把集群总吞吐 $\mathrm{TPS}$（tokens/s）乘上单 token 有效计算量，除以集群理论总峰值算力，即得 **MFU**：

$$
\boxed{
\mathrm{MFU} = \frac{\big(6 N + 6 L S H\big) \cdot \mathrm{TPS}}{N_{\text{GPU}} \cdot P_{\text{peak}}}\qquad (\text{短上下文常简写为 }\frac{6N \cdot \mathrm{TPS}}{N_{\text{GPU}} \cdot P_{\text{peak}}}).
}
$$

#### 实战核算单 A：Llama-3 70B（1024 × H100，$TP=8\text{+SP} \times PP=8\text{ 1F1B} \times DP=16\text{ ZeRO-1}$）

拿一个完全真实的生产配置把整章所有公式串联验收一遍：
- **模型与数据**：70B Dense（$N = 70\times 10^9,\; L = 80,\; H = 8192,\; a = 64$），序列长 $S = 4096$，Global Batch Size $= 1024$ 条序列（$= 4{,}194{,}304$ tokens/step），微批 $b = 1$；
- **集群与切分**：1024 张 H100 SXM（128 节点 × 8 卡，单卡 BF16 峰值 $989$ TFLOPS，NVLink 单向 $450\text{ GB/s}$，IB 单向 $50\text{ GB/s}$），配置 **$TP = 8$（开 SP）$\times\; PP = 8$（1F1B，每阶段 $L/p = 10$ 层）$\times\; DP = 16$（ZeRO-1）**。每条 DP 流水线的 micro-batch 数 $m = \frac{1024}{16 \times 1} = 64$；
- **实测步长**：$T_{\text{step}} = \mathbf{4.600\text{ s}}$。

**第一步：单卡显存封顶证明（严证峰值显存 $< 80\text{ GB}$）**
每张卡持有模型参数的 $\frac{1}{TP \cdot PP} = \frac{1}{64}$，即 $\Psi_{\text{gpu}} = \frac{70\text{B}}{64} = \mathbf{1.09375\text{B}}$ 参数；在 1F1B 调度下，最吃显存的 **Stage 0** 峰值同时滞留 $p = 8$ 份在途 micro-batch 激活（每份跨越 10 层）：

| 显存科目（Stage 0 最坏单卡） | 计算公式与参数代入 | 单卡占用（GB） | 说明与对照 |
| :--- | :--- | :--- | :--- |
| **BF16 权重 + BF16 梯度** | $(2 + 2) \times 1.09375\text{B}$ | **$4.375$** | 本地全持（ZeRO-1 不切权重与梯度） |
| **FP32 主权重 + AdamW $(m, v)$** | $\frac{12 \times 1.09375\text{B}}{DP=16}$ | **$0.820$** | ZeRO-1 沿 $DP=16$ 均匀切片（不切则占 $13.125\text{ GB}$） |
| **静态显存小计** | $4.375 + 0.820$ | **$5.195$** | 仅占 80 GB 显存的 $6.5\%$ |
| **动态激活（TP+SP + 选择性重计算）** | $8_{\text{在途}} \times 10_{\text{层}} \times \frac{34\,sbh}{8}$ | **$11.409$** | 若关 SP 飙至 **$34.90\text{ GB}$**；若关重计算飙至 **$65.10\text{ GB}$（直接 OOM）** |
| **运行时缓冲与碎片** | CUDA 上下文 + NCCL 通信池 + cuBLAS 工作区 + 碎片 | **$\approx 7.500$** | 含词表/Logits 临时缓冲 |
| **单卡峰值总显存** | $5.195 + 11.409 + 7.500$ | **$24.10\text{ GB}$** | **远低于 $80\text{ GB}$ 上限**，甚至留足余量支持 $b=2$ 或长序列 |

**第二步：通信原始耗时与 $4.600\text{ s}$ 步长全量分解账本**
- **每 token 有效计算量与 MFU**：线性项 $6N = 420.0\text{ GFLOPs}$，因果注意力项 $6 L S H = 6\times 80\times 4096\times 8192 = 16.11\text{ GFLOPs}$，合计 **$436.11\text{ GFLOPs/token}$**。集群理论总峰值 $= 1024 \times 989\text{ TFLOPS} = 1012.74\text{ PFLOPS}$，理想 $100\%$ 峰值所需时间 $T_{\text{ideal}} = \frac{436.11\times 10^9 \times 4{,}194{,}304}{1012.74\times 10^{15}} = \mathbf{1.806\text{ s}}$，因此 **完整 MFU** $= \frac{1.806}{4.600} = \mathbf{39.26\%}$（总吞吐 $\mathrm{TPS} = 9.118\times 10^5$ tokens/s，单卡 $890.4$ tokens/s）。
- **三路通信的精确原始账单**：
  1. **TP 机内 NVLink**：每层 $V_{\text{TP/layer}} = 16\times \frac{7}{8}\times 4096\times 8192 = 0.4698\text{ GB}$，每步 10 层 × 64 micro-batches 合计 **$300.65\text{ GB}$**，在 $450\text{ GB/s}$ 单向 NVLink 上原始耗时 **$668.1\text{ ms}$**（与 GEMM 异步重叠约 $42\%$ 后仍暴露 $0.388\text{ s}$）；
  2. **PP 跨机 P2P**：开启 SP 后每 micro-batch 仅传切分激活 $\frac{2sbh}{8} = 8.39\text{ MB}$（不切为 $67.11\text{ MB}$），64 份前后向总原始传输仅 **$21.5\text{ ms}$**（未切为 $171.8\text{ ms}$），计入跨阶段同步抖动共暴露约 $0.060\text{ s}$；
  3. **DP 跨机 IB（ZeRO-1）**：每卡 BF16 梯度 $2.188\text{ GB}$，$DP=16$ Ring RS+AG 总流量 $2\times\frac{15}{16}\times 2.188 = \mathbf{4.102\text{ GB}}$，在 $50\text{ GB/s}$ IB 上原始耗时仅 **$82.0\text{ ms}$**，约 $70\%$ 与尾部 micro-batch 反向重叠，仅暴露 $0.025\text{ s}$！

把上述所有项加总，得到精确闭环到 **$4.600\text{ s}$** 的步长诊断账本：

| 步长耗时组成项 | 耗时（s） | 占 $4.600\text{ s}$ 比例 | 根因与核对说明 |
| :--- | :--- | :--- | :--- |
| **1. 理想模型有效算力**（$6N+6LSH$ @ 989T） | **$1.806$** | **$39.26\%$** | 即最终 **MFU** |
| **2. 单卡 GEMM / FA2 效率折损** | $0.774$ | $16.83\%$ | 700W 功耗墙降频 + 非方阵波量化，实得约 $70\%$ 峰值 |
| **3. 激活重计算额外前向开销** | $0.516$ | $11.22\%$ | 选择性/局部重计算带来约 $20\%$ 额外算力消耗 |
| **4. Memory-Bound 非矩阵算子** | $0.420$ | $9.13\%$ | RMSNorm / RoPE / SwiGLU / Cross-Entropy / Cast |
| **5. TP 机内 NVLink 暴露通信** | $0.388$ | $8.43\%$ | $668.1\text{ ms}$ 原始流量经 $\sim 42\%$ 重叠后的暴露部分 |
| **6. PP 跨机 P2P 暴露与同步** | $0.060$ | $1.30\%$ | SP 切分后原始仅 $21.5\text{ ms}$，含阶段边界同步 |
| *— 流水线活跃计算+通信小计 $T_{\text{active}}$ —* | *$3.964$* | *$86.17\%$* | *对应 $m = 64$ 个 micro-batch 有效工作窗口* |
| **7. PP 1F1B 流水线气泡** | **$0.434$** | **$9.43\%$** | 精确验证：$T_{\text{active}}\times\frac{7}{64} = 0.4336\text{ s}$（占 $T_{\text{pipe}}$ 的 $\frac{7}{71}=9.86\%$） |
| **8. DP 跨机 IB 暴露通信** | $0.025$ | $0.54\%$ | $82.0\text{ ms}$ 原始流量经 $\sim 70\%$ 重叠后几乎可忽略 |
| **9. AdamW 优化器更新 + 全局梯度范数** | $0.055$ | $1.20\%$ | HBM-Bound 参数更新 + ZeRO-1 权重同步 |
| **10. Straggler 慢节点抖动与 Host 调度** | $0.122$ | $2.65\%$ | 千卡同步栅栏的长尾开销 |
| **总步长 $T_{\text{step}}$（完全闭环）** | **$4.600$** | **$100.00\%$** | **核对精确求和 $= 4.600\text{ s}$** |

优化优先级一目了然：跨机 IB 仅暴露 $0.54\%$（绝不要盲目加网卡！）；真正的高杠杆动作是（1）把 1F1B 换成 $v = 4$ 的 **Interleaved 1F1B**，气泡从 $9.86\%$ 砍到 $\frac{7}{4\times 64 + 7} = \mathbf{2.66\%}$；（2）用第 2 节的融合 Triton 算子压低第 4 项 Memory-Bound 开销；（3）切入 **FP8 细粒度量化训练**。

---

#### 实战核算单 B：DeepSeek-V3 671B（2048 × H800，$PP=16\text{ DualPipe} \times EP=64 \times DP=2$，FP8）

再把 2025–2026 最具代表性的超大规模稀疏 MoE 系统完整拆一遍，看清 **H800（NVLink 被砍半至单向 $200\text{ GB/s}$、IB NDR 仍为单向 $50\text{ GB/s}$、FP8 峰值 $1979\text{ TFLOPS}$）** 上如何做到 **$TP = 1$（零张量并行）且跨机 EP 通信 $100\%$ 隐藏**：

- **模型参数解剖**：总参数 **$671\text{B}$**、单 token 激活 **$37\text{B}$**；共 $L = 61$ 层（3 层 Dense + 58 层 MoE），$H = 7168$，MLA 注意力 $128$ 头（单层约 $187.1\text{M}$ 参数），每层 MoE 含 **256 个路由专家**（$D_e = 2048$，top-$k = 8$）+ 1 个共享专家（$D_s = 2048$）。
  - 单个路由专家含 3 个 SwiGLU 矩阵：$3 H D_e = 3\times 7168\times 2048 = \mathbf{44.04\text{M}}$ 参数；
  - 全部路由专家参数 $= 58 \times 256 \times 44.04\text{M} = \mathbf{653.91\text{B}}$（占整模型 **$97.5\%$**！）；
  - 其余稠密层 + MLA + 共享专家 + Embedding/MTP 仅占 **$17.09\text{B}$**。
- **5D 拓扑**：$PP = 16$（DualPipe）$\times\; EP = 64$（跨 8 个节点）$\times\; DP = 2$（ZeRO-1）$= \mathbf{2048}$ 张 H800（256 节点），**$TP = 1$**。对非专家层而言，同一流水阶段内 $EP \times DP = 128$ 张卡跑独立数据，ZeRO-1 沿 128 卡切片；对路由专家而言，每卡仅存 $256 / 64 = 4$ 个专家/层，ZeRO-1 沿 $DP = 2$ 切片。

**1. 单卡显存账本（验证 DualPipe $2\times$ 参数副本下仍稳低于 $80\text{ GB}$）**
DualPipe 为实现双向对冲，每张卡持有对称两份流水段参数（$2\times$ 参数副本）：平均每卡路由专家参数 $2 \times \frac{653.91\text{B}}{16\times 64} = \mathbf{1.277\text{B}}$，非专家参数 $2 \times \frac{17.09\text{B}}{16} = \mathbf{2.136\text{B}}$，本地总参数 **$3.414\text{B}$**。
- **静态显存**（DeepSeek-V3 将 AdamW 一/二阶矩降至 BF16 存储，即每参数 $2\text{B}$ 权重 $+ 2\text{B}$ 梯度 $+$ ZeRO-1 切分的 $[4\text{B FP32 主权重} + 4\text{B BF16 }m,v]$）：
  $$
  M_{\text{static}} = 4 \times 1.277 + \frac{8 \times 1.277}{2} + 4 \times 2.136 + \frac{8 \times 2.136}{128}
  = 5.11 + 5.11 + 8.54 + 0.13 = \mathbf{18.90\text{ GB}}.
  $$
  （即便保守使用全 FP32 AdamW 状态，也仅 **$21.52\text{ GB}$**——这正是大 EP=64 敢为 DualPipe 付出 $2\times$ 参数副本的底气！）
- **动态激活显存**（DualPipe 峰值在途 $PP + 1 = 17$ 个 4 层微批块，$S = 4096, b = 1$；开启 MLA 上投影与 RMSNorm/SwiGLU 重计算，仅以 FP8 缓存线性层输入与 MLA 压缩潜变量 $c_{KV}/c_Q$，每 token 每层约 $75.9\text{ KB}$ $\to 310.9\text{ MB/层}$）：
  $$
  M_{\text{act}} \approx 17 \times 4 \times 0.3109 = \mathbf{21.14\text{ GB}}\quad (\text{若不重算 MoE SwiGLU 则为 }31.41\text{ GB}).
  $$
- **总峰值显存**：$18.90 + 21.14 + 8.0\text{（DeepEP/NCCL 通信池与工作区）} \approx \mathbf{48.0\text{ GB}} < 80\text{ GB}$！

**2. $M = 4$ 节点限流（Node-Limited Routing）+ FP8 Dispatch 的 IB All-to-All 与 DualPipe 全重叠证明**
EP=64 跨越 8 个节点。DeepSeek-V3 强制每个 token 选中的 $k = 8$ 个专家最多落在 **$M = 4$ 个节点**内，且采用分层通信——**跨节点 IB 对每个目标节点最多发 1 份拷贝**，落地后再由机内 NVLink（200 GB/s）转发给该节点内的目标专家卡！
- 均匀路由下，$M = 4$ 个目标节点中落在远端节点的期望数为 $4 \times \frac{7}{8} = \mathbf{3.5}$ 个（最坏情况为 $4.0$ 个）；
- 前向 Dispatch 用 **FP8 + $1\times 128$ FP32 缩放因子**（每元素 $1 + 4/128 = 1.03125\text{ B}$），Combine 为保累加精度用 **BF16**（$2\text{ B}$）；
- **单 token 每 MoE 层前向 IB 流量对比**：
  - 朴素 BF16（无节点限流，$k=8$ 期望 $7$ 次远端发送，Dispatch+Combine 共 $4\text{ B/元素}$）：$7 \times 4 \times 7168 = \mathbf{200.70\text{ KB/tok}}$；
  - DeepSeek-V3（$M=4$ 分层 + FP8 Dispatch + BF16 Combine）：期望 $3.5 \times 3.03125 \times 7168 = \mathbf{76.05\text{ KB/tok}}$（**直砍 $2.64\times$**；最坏 4 节点为 $86.91\text{ KB/tok}$）。
- **单 MoE 层（$S = 4096, b = 1$）计算与 IB 通信时间对决**：
  - H800 共 132 SM，DeepSeek-V3 专划 **20 个 SM 跑 DeepEP 通信内核**，余下 **112 个 SM 跑计算**（FP8 理论峰 $1979\times\frac{112}{132} = 1679.2\text{ TFLOPS}$，按真实 $60\%$ 内核效率计有效算力 **$1007.5\text{ TFLOPS}$**）；
  - 单 MoE 层激活参数 $= 187.1\text{M（MLA）} + 9\times 44.04\text{M（8 路由 + 1 共享）} = 583.5\text{M}$：前向计算量 $= 2\times 583.5\text{M}\times 4096 + 4096^2\times 128\times 320 = \mathbf{5.467\text{ TFLOPs}}$，耗时 **$5.43\text{ ms}$**；反向计算量 $\approx 2\times$ 前向 $= 10.934\text{ TFLOPs}$，耗时 **$10.85\text{ ms}$**；
  - 对比 IB All-to-All（$50\text{ GB/s}$）：
    - 朴素 BF16 前向 IB $= \frac{4096 \times 200.70\text{ KB}}{50\text{ GB/s}} = \mathbf{16.44\text{ ms}}$——是前向计算的 **$3.03\times$**，彻底卡死！
    - DeepSeek-V3 期望前向 IB $= \frac{4096 \times 76.05\text{ KB}}{50\text{ GB/s}} = \mathbf{6.23\text{ ms}}$（仍略超单前向计算 $5.43\text{ ms}$ 的 $114.8\%$！）；期望反向 IB 对称地也为 **$6.23\text{ ms}$**（仅占反向计算 $10.85\text{ ms}$ 的 $57.4\%$，留下 $4.62\text{ ms}$ 富裕窗口！）；
    - **DualPipe `[F & B]` 双向成对重叠**：把一个微批的前向与另一个微批的反向并排配对，总计算窗口 $= 5.43 + 10.85 = \mathbf{16.28\text{ ms}}$，总 IB 通信 $= 6.23 + 6.23 = \mathbf{12.46\text{ ms}}$（占计算的 **$76.5\%$**；即便按最坏 4 个远端节点算，$14.24\text{ ms} < 16.28\text{ ms}$ 依然完全包住！）——**这就是为什么单向重叠仍会漏出通信气泡、而 DualPipe 能把跨节点 EP 通信真正压到零暴露的定量铁证！**

**3. 端到端 MFU 账本（按官方实测 $180{,}000$ H800 GPU-小时 / 1T tokens 反推）**
- 单卡端到端吞吐 $= \frac{10^{12}}{180{,}000 \times 3600} = \mathbf{1543.2\text{ tokens/s/GPU}}$（2048 卡集群总 $\mathrm{TPS} = \mathbf{3.160\text{M tokens/s}}$）；
- 单 token 有效计算量 $= 6\times 37\text{B（线性）} + 30.70\text{G（61 层 MLA 因果注意力）} = \mathbf{252.70\text{ GFLOPs/token}}$；
- 单卡实得有效算力 $= 252.70\text{G} \times 1543.2 = \mathbf{390.0\text{ TFLOPS/GPU}}$；
- **端到端 FP8 MFU（对比 1979T FP8 峰）$= \mathbf{19.71\%}$**（若仅计 $6N_{\text{act}}$ 为 $17.31\%$；折算等效 BF16 MFU 对比 989T 峰高达 **$39.43\%$**）。为什么 $100\%$ 隐藏通信后 FP8 MFU 落在 $\sim 20\%$？拆账立刻透明：20/132 SM 专供通信直接扣除 $15.2\%$ 算力上限，MLA 注意力与量化/反量化/路由本身难以打满 FP8 Tensor Core，再叠上 DualPipe $3.74\%$ 气泡与端到端 Checkpoint/Eval 耗时，正是 2026 稀疏 MoE 集群的工程巅峰水准。

---

### 生产环境最隐蔽的 3 类静默翻车模式（避坑清单）

把整章的代码与账本收束成三条在千卡实战里最容易“不报错、不崩溃、但悄悄吞掉一半算力或毁掉整轮训练”的排查铁律：

1. **Triton 寄存器悄悄溢出到 HBM Local Memory（静默降速 $5\times$）**：写分块 GEMM 或融合算子时，若把 `BLOCK_M=128, BLOCK_N=128` 错配成 `num_warps=4` 或顺手多存一份 FP32 中间张量，单线程寄存器突破 255 硬上限后，编译器不会报错，而是把溢出变量静默换出到慢 100 倍的 HBM Local Memory。**必查指标**：用 `ncu --metrics launch__registers_per_thread,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum` 确认 `local_mem` 读写严格为 `0`。
2. **FP8 粗粒度缩放 + Hopper 14-bit `wgmma` 累加的延迟性 Loss 发散**：早期数千步 Loss 曲线与 BF16 肉眼无异，直到中后期激活离群通道把正常通道梯度量化成 `0.0`，或 $K = 8192$ 连续累加触发 H100 FP8 Tensor Core 14 位有效尾数漂移，导致 Grad Norm 突然毛刺炸毁训练。**必守红线**：强制使用 $1\times 128$ / $128\times 128$ 在线细粒度缩放 + 每 128 步定期提升至 CUDA Core 23 位尾数 FP32 累加。
3. **集合通信拓扑误锁与 MoE 无上限路由击穿重叠窗口**：在千卡规模误设 `NCCL_ALGO=Ring` 会让每次小张量同步吃满 $6.14\text{ ms}$ 延迟地板；MoE 训练若漏开 $M = 4$ Node-Limited Routing 或未用 FP8 Dispatch，单层 IB 流量会从 $76\text{ KB/tok}$ 暴涨至 $201\text{ KB/tok}$（$16.4\text{ ms} \gg 5.4\text{ ms}$ 计算），瞬间击穿 DualPipe 重叠窗口让 MFU 断崖式腰斩。**必查指标**：在 Nsight Systems 时间轴里逐层核对 NCCL/DeepEP 通信核函数的暴露占比与 `ibstat` 链路吞吐。

---

## 5．概念自测题

**题一（Roofline 与 Decode 批大小拐点）：** 在 H100 SXM（BF16 峰值 $989$ TFLOPS，HBM3 带宽 $3.35$ TB/s）上，对一个 BF16 权重矩阵 $W \in \mathbb{R}^{4096 \times 16384}$ 执行线性层 $Y = X W$，输入 $X \in \mathbb{R}^{M \times 4096}$。请分别计算 $M = 1$（单请求 Decode）和 $M = 512$ 时的理论算术强度与可达算力上限，并反解出刚好爬上 Roofline 屋脊点的最小整数批大小 $M^*$。

**题二（分块 GEMM 流量账与 Bank Conflict 排查）：** 对 BF16 矩阵乘 $C_{4096\times 4096} = A_{4096\times 4096} B_{4096\times 4096}$，使用分块尺寸 $B_M = 64,\; B_N = 128,\; B_K = 32$。(1) 不计 L2 复用时，计算所有 CTA 合计的 HBM 读取总字节数、相比朴素实现的流量缩减倍数，以及单 CTA 算术强度；(2) 若把 $32\times 32$ 的 FP32 矩阵按行优先放进 SRAM，采用 `col_phys = col ^ row` 的 XOR Swizzling 后，验证 `row = 0, 1, 2, 3` 读取逻辑列 `col = 5` 时分别落在哪几个 Bank，说明为何消除了列读冲突。

**题三（BF16 更新停滞与 FP8 离群值量化）：** (1) 在纯 BF16 权重更新中，设当前权重为 $w = 5.0$，求 $w = 5.0$ 处的 $\mathrm{ULP}_{\text{BF16}}(5.0)$，并按就近舍入到偶数规则，给出能使 $\mathrm{fl}_{\text{BF16}}(5.0 + \Delta w) \ne 5.0$ 成立的更新量 $|\Delta w|$ 门槛；(2) 若一个 1280 维激活向量中前 1279 维均匀落在 $[-0.5, 0.5]$，但最后一维出现离群值 $64.0$，对比 Per-Tensor FP8（E4M3，最大正规数 $448$）与 $1\times 128$ 分组缩放在正常通道的缩放因子 $s$ 差了多少倍。

**题四（5D 并行显存与流水线气泡）：** 现用 64 张 80 GB H100 训练一个 $32\text{B}$ 参数的 Dense Transformer（混合精度 AdamW）。(1) 求完整模型静态显存，并分别计算纯 DDP、ZeRO-1、ZeRO-2、ZeRO-3（$P = 64$）下的单卡静态显存；(2) 若改用 $TP = 8,\; PP = 4,\; DP = 2$，每条 DP 流水线切出 $m = 12$ 个 Micro-batch，分别计算标准 1F1B 与虚拟阶段 $v = 3$ 的 Interleaved 1F1B 的气泡占比。

**题五（MFU 诊断与 128K 长上下文注意力占比）：** 某 32B Dense 模型（$N = 32\times 10^9,\; L = 64,\; H = 6144$）在 256 张 H100（峰值 $989$ TFLOPS/卡）上训练。(1) 当序列长度 $S = 4096$、实测总吞吐 $\mathrm{TPS} = 5.0 \times 10^5$ tokens/s 时，分别计算每 token 的线性项 $6N$、因果注意力项 $6LSH$，以及完整 MFU；(2) 若模型结构不变、将上下文长度拉到 $S = 131{,}072$（128K），因果注意力 FLOPs 占总 FLOPs 的比例会飙升到多少？此时为什么必须启用 Context Parallelism（Ring Attention）？

### 参考答案与解题过程

#### 题一解答

先求 H100 BF16 屋脊点：$I^* = \frac{989}{3.35} \approx \mathbf{295.22}$ FLOPs/Byte。套用 BF16 GEMM 算术强度公式 $I = \frac{M K N}{M K + K N + M N}$（其中 $K = 4096,\; N = 16384$）：

1. **$M = 1$（单请求 Decode）**：
   $$
   I = \frac{1 \times 4096 \times 16384}{4096 + 4096\times 16384 + 16384} = \frac{67{,}108{,}864}{67{,}129{,}344} \approx \mathbf{0.9997}\text{ FLOPs/Byte}.
   $$
   可达算力上限 $\mathrm{Perf} = 0.9997 \times 3.35 \approx \mathbf{3.35\text{ TFLOPS}}$，仅占峰值的 **$0.34\%$**（严重 Memory-Bound）。
2. **$M = 512$**：
   $$
   I = \frac{512 \times 4096 \times 16384}{512\times 4096 + 4096\times 16384 + 512\times 16384} = \frac{512 \times 67{,}108{,}864}{77{,}594{,}624} \approx \mathbf{442.81}\text{ FLOPs/Byte} > 295.22.
   $$
   已跨过屋脊点，可达算力上限打满平屋顶 **$\mathbf{989\text{ TFLOPS}}$**（Compute-Bound）。
3. **临界批大小 $M^*$**：令 $\frac{M K N}{M(K+N) + KN} = I^* = 295.2239$，解得：
   $$
   M^* = \frac{I^* K N}{K N - I^*(K + N)} = \frac{295.2239 \times 67{,}108{,}864}{67{,}108{,}864 - 295.2239 \times 20{,}480} \approx 324.46.
   $$
   故刚好爬上屋脊点的最小整数批大小为 **$M^* = \mathbf{325}$**。

#### 题二解答

1. **分块 GEMM 流量账**（$M = N = K = 4096$，$B_M = 64,\; B_N = 128,\; B_K = 32$）：
   - 朴素实现的 HBM 读取量：$Q_{\text{naive}} = 4 M N K = 4 \times 4096^3 \approx \mathbf{274.88\text{ GB}}$；
   - 2D 分块后的 HBM 读取量（与 $B_K$ 无关）：
     $$
     Q_{\text{tiled}} = 2 M N K\left(\frac{1}{B_M} + \frac{1}{B_N}\right) = 2 \times 4096^3 \times \left(\frac{1}{64} + \frac{1}{128}\right) = \frac{3}{64} \times 4096^3 \approx \mathbf{3.221\text{ GB}}.
     $$
   - 流量缩减倍数：$\frac{Q_{\text{naive}}}{Q_{\text{tiled}}} = \frac{4}{2(\frac{1}{64} + \frac{1}{128})} = \frac{256}{3} \approx \mathbf{85.33\times}$；
   - 单 CTA 算术强度：$I_{\text{CTA}} = \frac{B_M B_N}{B_M + B_N} = \frac{64 \times 128}{192} = \frac{128}{3} \approx \mathbf{42.67}$ FLOPs/Byte（仍远小于 H100 的 295.2，实际工程还需靠 L2 Cache Swizzle 实现跨 SM 复用）。
2. **XOR Swizzling 验证**：未 Swizzle 时，第 `row` 行的逻辑列 `col = 5` 字偏移为 $32\cdot\text{row} + 5$，全部模 32 得 Bank 5，触发 32-way 冲突。改存到物理列 `col_phys = col ^ row` 后，每个行对应的字偏移为 $32\cdot\text{row} + (5 \oplus \text{row})$，取模 32 就是 $5 \oplus \text{row}$：
   - `row = 0`：$5 \oplus 0 = \mathbf{5}$（Bank 5）；
   - `row = 1`：$5 \oplus 1 = \mathbf{4}$（Bank 4）；
   - `row = 2`：$5 \oplus 2 = \mathbf{7}$（Bank 7）；
   - `row = 3`：$5 \oplus 3 = \mathbf{6}$（Bank 6）。
   四个线程全部错开到不同 Bank；当 `row` 遍历 $0\dots 31$ 时，$5 \oplus \text{row}$ 恰好遍历 $0\dots 31$ 各一次，**列读完全 0 冲突且 0 空间浪费**。

#### 题三解答

1. **BF16 更新门槛**：把 $w = 5.0$ 写成二进制科学计数法：$5.0 = 2^2 \times (1.0100000)_2$，位于区间 $(4, 8)$ 严格内部，指数为 $2^2 = 4$，最低有效尾数位为 `0`（偶数）。因此 $w = 5.0$ 两侧的相邻 BF16 间距对称相等：
   $$
   \mathrm{ULP}_{\text{BF16}}(5.0) = 4 \times 2^{-7} = 2^{-5} = \mathbf{0.03125}.
   $$
   半个 ULP 为 $2^{-6} = \mathbf{0.015625}$。由于 $5.0$ 的尾数最低位是偶数 `0`，正好踩在半程点 $5.0 \pm 0.015625$ 时会按“向偶数舍入”退回 $5.0$。因此，必须满足 **$|\Delta w| > \mathbf{0.015625}$**，权重更新才不会被 BF16 舍入吞掉！（对常见 $10^{-4}\text{–}10^{-3}$ 的微步更新而言，纯 BF16 会彻底卡死。）
2. **Per-Tensor vs $1\times 128$ 分组 E4M3 缩放**：
   - Per-Tensor 缩放受离群值 $64.0$ 绑架：$s_{\text{tensor}} = \frac{64.0}{448} = \frac{1}{7} \approx \mathbf{0.1429}$；
   - $1\times 128$ 分组把 1280 维切成 10 组，前 9 个正常组最大绝对值只有 $0.5$，缩放因子 $s_{\text{block}} = \frac{0.5}{448} = \frac{1}{896} \approx \mathbf{0.001116}$；
   - 两者整整差了 $\frac{64.0}{0.5} = \mathbf{128\text{ 倍}}$！换言之，分组缩放让前 9 个正常组的最小可分辨步长（对应 E4M3 次正规步长 $2^{-9}\cdot s$）从 $2.79\times 10^{-4}$ 精细了 128 倍至 $2.18\times 10^{-6}$，彻底把离群值隔离在最后那 1 组里。

#### 题四解答

1. **32B 模型静态显存（$\Psi = 32\times 10^9$，$P = 64$）**：
   - 完整混合精度 AdamW 静态显存：$16 \times 32 = \mathbf{512\text{ GB}}$；
   - **纯 DDP**：每卡存完整副本，**$\mathbf{512\text{ GB}}$**（80 GB H100 直接 OOM）；
   - **ZeRO-1**（只切 $12\Psi$ 优化器）：$4\times 32 + \frac{12\times 32}{64} = 128 + 6 = \mathbf{134\text{ GB}}$（仍然超单卡 80 GB）；
   - **ZeRO-2**（切 $14\Psi$ 优化器+梯度）：$2\times 32 + \frac{14\times 32}{64} = 64 + 7 = \mathbf{71\text{ GB}}$（勉强塞进 80 GB，但激活空间极紧张）；
   - **ZeRO-3 / FSDP**（全切）：$\frac{512}{64} = \mathbf{8\text{ GB}}$（游刃有余）。
2. **流水线气泡率（$p = 4,\; m = 12$）**：
   - **标准 1F1B**：$f_{\text{bubble}} = \frac{4 - 1}{12 + 4 - 1} = \frac{3}{15} = \mathbf{20.0\%}$；
   - **Interleaved 1F1B（$v = 3$）**：$f_{\text{bubble}} = \frac{4 - 1}{3 \times 12 + 4 - 1} = \frac{3}{39} = \frac{1}{13} \approx \mathbf{7.69\%}$，气泡直接砍掉六成以上。

#### 题五解答

1. **$S = 4096$ 时的 FLOPs 与 MFU**（$N = 32\times 10^9,\; L = 64,\; H = 6144$）：
   - 线性项：$6N = 6 \times 32\times 10^9 = \mathbf{192.0\text{ GFLOPs/token}}$；
   - 因果注意力项：$6 L S H = 6 \times 64 \times 4096 \times 6144 \approx \mathbf{9.66\text{ GFLOPs/token}}$（仅占总计算量的 $4.79\%$）；
   - 每 token 总有效计算量：$192.0 + 9.66 = \mathbf{201.66\text{ GFLOPs/token}}$；
   - 集群总峰值：$256 \times 989\text{ TFLOPS} = 253.184\text{ PFLOPS}$；
   - 实得有效算力：$201.66\times 10^9 \times 5.0\times 10^5 = 100.83\text{ PFLOPS}$；
   - **完整 MFU** $= \frac{100.83}{253.184} \approx \mathbf{39.83\%}$（若忽略注意力项只按 $6N$ 算为 $37.92\%$）。
2. **$S = 131{,}072$（128K）时的质变**：
   - 因果注意力项随 $S$ 线性飙升 32 倍：$6 L S H = 6 \times 64 \times 131{,}072 \times 6144 \approx \mathbf{309.24\text{ GFLOPs/token}}$；
   - 总 FLOPs $= 192.0 + 309.24 = 501.24\text{ GFLOPs/token}$，注意力占比从 $4.79\%$ 猛增到 $\frac{309.24}{501.24} \approx \mathbf{61.69\%}$——**反超所有线性层成为第一大算力大户！**
   - 为什么必须启用 **Context Parallelism（Ring Attention）**？一方面，哪怕开启 FlashAttention，单条 128K 序列跨越 64 层的所有线性层激活（$34\,sbh \cdot L \approx 1.75\text{ TB}$）早已把单卡 80 GB 显存撑爆，必须沿序列维切给多卡；另一方面，长序列下 Ring Attention 的算通比 $\propto (S/C)\cdot g_{\text{GQA}}$ 极其巨大，可以把跨卡传递 KV 块的通信时间完全藏在沉重的注意力矩阵乘后面，既解决 OOM 又几乎零通信损失。

---

[前沿课程目录](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/00-%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF%E4%B8%8E%E7%9B%B4%E8%A7%89%E5%9C%B0%E5%9B%BE/) · [数学总导航](/posts/%E6%95%B0%E5%AD%A6/%E5%AD%A6%E4%B9%A0%E5%AF%BC%E8%88%AA/) · [← 上一章](/posts/%E5%89%8D%E6%B2%BF%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0/06-%E9%80%92%E5%BD%92%E8%87%AA%E6%88%91%E6%94%B9%E8%BF%9B%EF%BC%88RSI%EF%BC%89%E3%80%81%E8%87%AA%E5%8D%9A%E5%BC%88%E4%B8%8E%E5%8D%8F%E5%90%8C%E8%BF%9B%E5%8C%96%E7%B3%BB%E7%BB%9F/)
