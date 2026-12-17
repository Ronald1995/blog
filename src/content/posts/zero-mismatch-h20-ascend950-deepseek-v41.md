---
title: "在 NVIDIA GPU 与 Atlas 950 上实现 DeepSeek-V4.1-Flash 零偏差强化学习"
summary: "在 DeepSeek-V4.1-Flash-1017 上，基于 NVIDIA GPU vLLM 推理采样与 Atlas 950 verl + MindSpeed + Megatron-Core（PP=8）全 40 层 LoRA GRPO 训练，实现连续 50 步（B = 32、156,351 tokens）FP32 对数概率 0 比特差异，且训练奖励稳步提升 21.56%。"
date: 2026-12-17
author: "Rong Liu (Huawei), XiaoXin Wang (Huawei), YongQiang Ma (Huawei), Ao Shen (vLLM Team)"
tags: ["强化学习", "DeepSeek", "异构硬件", "verl", "MindSpeed"]
cover: "images/zero-mismatch-h20-ascend950-deepseek-v41.png"
coverAlt: "NVIDIA GPU 与 Atlas 950 跨芯片 DeepSeek-V4.1-Flash 零偏差强化学习封面图"
featured: false
draft: true
---

在 [Zero Mismatch, Simple Async RL](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl) 一文中，REINFORCE Zero 作者指出，强化学习（RL）中推理采样（rollout）与训练侧（learner）之间的差异可拆解为两种截然不同的现象：**权重滞后（weight lag）**（在常规重要性采样下平滑且可控）与**算子数值偏差（kernel mismatch）**（即便权重完全相同，也会引发尖峰状数值漂移）。通过消除算子数值偏差——使推理采样与训练前向达到严格的比特级一致——团队已在单一厂商的 NVIDIA GPU 与 AMD MI355X 技术栈上实现了简洁、稳定的强化学习。

那么，当 RL 的推理采样与分布式 RL 训练框架运行在**同一闭环内的不同芯片厂商硬件**上时，会发生什么？

本文中，我们将跨芯片厂商的训推比特级对齐进一步推进至完整分布式 RL 框架与多步长周期训练：在 **`DeepSeek-V4.1-Flash-1017`** 模型上，使用 **NVIDIA GPU 运行 `vLLM 0.31.0`** 执行自回归推理采样（rollout），并在 **`8× Atlas 950` 上基于 `verl 0.10.0` + `MindSpeed 0.18.0` + `Megatron-Core 0.18.2`（`PP=8` 流水并行）** 执行全 40 层 GRPO LoRA 强化学习训练。

> **测量范围（零偏差保证的边界）**
> 我们在 **NVIDIA GPU `vLLM 0.31.0` 推理采样引擎** 与 **Atlas 950 `verl + MindSpeed + Megatron-Core`（`PP=8`）训练引擎的全 40 层前向传播**之间，直接建立了采样 token 原始模型对数概率（raw model log-probabilities）的**严格 IEEE-754 FP32 比特级一致**。在全部 50 个 RL 训练步的每次 `optimizer.step()` 之前，每一个采样 token 均满足 `train_new_lp == rollout_lp` 的逐比特相等（`bit_diffs = 0`，更新前原始策略比值精确为 `ratio == 1.0`，`clip_frac = 0.0`，官方 `verl` `rollout_corr` 指标 `kl = 0.0`、`ppl_ratio = 1.0`）。反向梯度通过 GPipe `PP=8` 逆序流水重算全 40 层原生 BF16 雅可比获得（`head → Stage 7 → … → Stage 0`，覆盖全部 `layers 0..39` 共 160 组 LoRA 参数）。

**核心结论（TL;DR）**

- **跨 NVIDIA GPU 与 Atlas 950 的紧致 FP4/FP8 规范算子库**：在保持 `DeepSeek-V4.1-Flash-1017` 的 FP4-E2M1 路由专家、FP8-E4M3FN 稠密权重、`UE8M0` 缩放因子以及 POSIX `mmap` Engram 表原生紧致打包的前提下，全部 **20 / 20** 个规范算子的 SHA-256 摘要（Gate 1）、全部 **40 / 40** 层隐状态的 16 位十六进制 SHA-256 前缀，以及全词表 FP32 logits 与对数概率的完整 SHA-256 摘要（Gate 2）在 NVIDIA GPU 与 Atlas 950 上完全一致，且两侧集群的 Prefill 与 Decode 对比均为 **0** 偏差。
- **完整分布式 RL 框架 50 步全程 0 比特差异（Gate 3，`B = 32`，全 40 层 LoRA）**：在多步难例 GSM8K 128 题训练池上，基于 `verl 0.10.0 + MindSpeed 0.18.0 + Megatron-Core 0.18.2`（`PP=8`）与 `vLLM 0.31.0` 连续完成 **50 个同步 GRPO 训练步**（`8 prompts × 4 completions = 32`，共 **1,600 条轨迹、156,351 个已验证回复 token**），全程 **50 / 50 步实现 0 个 FP32 对数概率失配**（`0 / 156,351`、`logp_max_abs_diff = 0.0`、Schulman `ppo_kl = 0.0`、官方 `verl` `rollout_corr` `kl = 0.0` & `ppl_ratio = 1.0`），并完成 50 轮全 40 层 LoRA（`160` 组、`r = 8`、`9,871,360` FP32 参数、`18.86 MiB` BF16 导出）在线权重同步。
- **训练奖励持续稳步上升**：在严格 `logp diff = 0` 的约束下，策略学习曲线健康收敛——前 10 步均值 **`0.6937`** 提升至后 10 步均值 **`0.9094`**（**+21.56%**）；同一 128 题训练池的逐 Epoch 平均奖励由 **Epoch 1（`0.7402`）→ Epoch 2（`0.8535`）→ Epoch 3（`0.9297`）** 单调攀升，末步 Step 49 达到 **`1.0000`**（32 / 32 全部答对）。
- **开源代码参考**：紧致 FP4/FP8 跨架构规范算子库、非侵入式 `vLLM` GPU 推理插件与核心一致性验证实现可参考 [vllm-project/zero-mismatch-rl#15](https://github.com/vllm-project/zero-mismatch-rl/pull/15)。

---

## 1. 为什么异构芯片会破坏零偏差强化学习

异构后训练部署——例如采用 NVIDIA GPU 执行自回归推理采样，并搭配 Atlas 950 NPU 运行分布式强化学习训练——即使在零权重滞后的同步 RL 中，也会引入跨指令集架构（cross-ISA）的数值漂移。

在单一芯片厂商内部，实现 `logp diff = 0` 就已经需要消除 batch 大小差异、Prefill 与 Decode 算子分叉以及非确定性并行归约。而跨越 CUDA / PTX / NVIDIA Tensor Cores（BF16/FP8/INT8）与 CANN / 毕昇（BiSheng）/ 达芬奇（Da Vinci）Cube & Vector 核心，还会额外引入五类分歧来源：

1. **矩阵乘法累加顺序与内部舍入差异**：NVIDIA Tensor Cores 与达芬奇 Cube 单元对 `K` 维归约的分块（tiling）方式不同，中间浮点累加顺序并不一致。
2. **厂商超越函数与倒数实现差异**：`exp`、`log`、`rsqrt`、`sqrt`、`div` 与 `sigmoid` 等运算在 CUDA 与 CANN 的硬件或基础库实现中并非逐比特一致；微小的单层误差会在深层量化 MoE 与 20 步 Sinkhorn 迭代中不断放大。
3. **隐式 FMA 融合收缩（FMA contraction）**：不同编译器工具链可能生成融合乘加（FMA）指令，或拆分为独立舍入的乘法再加法，导致逐比特分歧。
4. **Prefill/Decode 与变长批处理（ragged batching）路径分叉**：注意力、稀疏索引与 MoE 分发算子通常会随序列长度或 batch 大小的变化而改变归约顺序。
5. **硬件特定的量化权重重排（repacking）**：不同推理引擎会将 FP8 与 FP4 权重重排为各厂商专属布局，并执行依赖后端的在线激活量化。

`DeepSeek-V4.1-Flash-1017` 同时触及了上述全部五类机制与多样化层结构：40 层骨干网络（`hidden_size = 5,120`）、每层 384 个 FP4-E2M1 路由专家（`top-6`、`sqrtsoftplus` 门控、`swiglu_limit = 10.0`）、带 `UE8M0` 缩放因子的 FP8-E4M3FN 稠密注意力与共享专家、超连接（Hyper-Connections，`hc_mult = 4`，20 轮 Sinkhorn 迭代）、三种 KV 压缩模式（第 0–1 层 `compress_ratio = 0` 纯滑窗注意力、第 2–19 层 `compress_ratio = 2`、第 20–39 层 `compress_ratio = 1`）、两级稀疏注意力索引（`index_topk = 512`、`candidate_source_layer_id = 20`、8 个 `index_source` 层），以及位于第 1 层和第 14 层的片外 HBM Engram N-gram 嵌入表。

---

## 2. 统一数值契约与异构 RL 框架闭环

为消除 NVIDIA GPU 推理采样（`vLLM 0.31.0`）与 Atlas 950 分布式训练引擎（`verl + MindSpeed + Megatron-Core PP=8`）之间的跨厂商偏差，两侧共同执行完全一致的规范算子契约（canonical operator contract），并在 8 卡 Atlas 950 上以 `PP=8` 流水并行完成全 40 层反向传播与参数更新。

![异构芯片 DeepSeek-V4.1-Flash 零偏差 RL 闭环架构](./images/zero-mismatch-h20-ascend950-deepseek-v41/architecture.svg)

*图 1：异构芯片 DeepSeek-V4.1-Flash 零偏差 RL 闭环架构。NVIDIA GPU 运行 `vLLM 0.31.0` 执行自回归推理采样（`rollout_lp`），Atlas 950 运行注册至 `verl` 的 `MindspeedXArchEngine`（`MindSpeed 0.18.0 + Megatron-Core 0.18.2 PP=8`）执行全 40 层规范前向（`train_new_lp`）、官方 `verl` GRPO 优势/损失与 off-policy 一致性审计、GPipe 逆序原生 BF16 反向及全局梯度裁剪更新。在连续 50 个 RL 步的每次更新前均强制断言 `train_new_lp == rollout_lp`（`0 / 156,351` FP32 比特差异，精确满足 `ratio == 1.0`）。*

这一数值契约与框架集成由四个核心模块构成：

1. **基于精确 `INT8 × INT8 → INT32` 的三切片 Ozaki-I GEMM**：不同厂商的浮点矩阵引擎存在数值差异，而精确整数矩阵乘（在 INT32 累加范围内，`INT8 × INT8 → INT32`）满足结合律，并且在 NVIDIA `torch._int_mm` 与 Atlas 950 `torch_npu.npu_quant_matmul(..., output_dtype=torch.int32)` 之间逐比特一致。每个操作数按行或按列对齐到最大指数，并拆分为三个有符号 7-bit 幅度切片（`[-127, 127]`，共表示 21 位对齐尾数）。选定的上三角 INT8 部分积在 INT32 中累加，并在两侧设备上按固定 FP32 加法顺序重建。
   - *数值边界说明*：该机制提供的是可复现的跨架构数值契约，而非理想 FP32 点积的精确复刻。三切片表示具有有限动态范围——行内指数跨度较大时低位比特会被截断，且固定顺序的 FP32 重建仍会引入舍入误差。按行缩放消除了一大主要 batch 依赖来源，我们并在目标算子与端到端执行路径上单独验证了 batch 不变性。
2. **显式排序的非线性原语与固定归约树**：各类非线性原语（`rcp`、`rsqrt`、`sqrt`、`exp2`、`exp`、`log`、`sigmoid`、`silu`、`softplus`、`rmsnorm_xarch`、`log_softmax_xarch` 以及 20 步 Hyper-Connections Sinkhorn）均采用显式排序的 IEEE-754 算术与位运算实现，不依赖各厂商专属超越函数库。固定的成对归约树（`tree_sum`、`tree_max`）与 `+0.0` 零值规范化消除了跨架构和跨 batch 形状的归约顺序差异。
3. **基于 `verl + MindSpeed + Megatron-Core` 的 `PP=8` 全 40 层训练引擎（`MindspeedXArchEngine`）**：在 `8× Atlas 950` 上，我们实现并向 `verl.workers.engine.base.EngineRegistry` 注册了 `MindspeedXArchEngine(BaseEngine)`，通过 `mindspeed.megatron_adaptor` 适配与 `megatron.core.parallel_state.initialize_model_parallel(1, 8)` 构建 8 阶段流水并行（每张 NPU 负责连续 5 层，Stage 0 持有 Embedding 与 `L0..4`，Stage 7 持有 `L35..39` 与 `lm_head`）：
   - *GPipe `PP=8` 规范前向（`torch.no_grad()`，`micro_batch = 4`）*：每步将本阶段 5 层的在线 FP32 LoRA 参数经由 CPU 精确转换为 BF16（与导出的 safetensors 逐比特一致）同步至 `XArchLayer`，按 `Stage 0 → Stage 7` 通过 HCCL 点对点通信传递激活值 `(h, pre_mix)` 并通过 Gloo 传递稀疏共享状态，在 Stage 7 产出与 GPU `vLLM` 逐比特一致的 `train_new_lp`。每层的输入激活与去重稀疏上下文异步卸载至主机 CPU 内存，将单卡 NPU HBM 峰值稳定控制在 `40–44 GB / 96 GB`。
   - *官方 `verl` GRPO 目标与 Off-Policy 审计*：Stage 7 直接调用官方 `verl.trainer.ppo.core_algos.compute_grpo_outcome_advantage` 计算组内归一化优势、调用 `verl.trainer.ppo.rollout_corr_helper.compute_offpolicy_metrics` 审计训推 off-policy 指标（`kl`、`k3_kl`、`log_ppl_diff_max`、`ppl_ratio`），并调用 `compute_policy_loss_vanilla` 计算带裁剪的 GRPO 策略梯度 `dLoss/d(train_new_lp)`。
   - *GPipe `PP=8` 逆序变长批原生 BF16 反向与全局更新*：从 `Stage 7 → Stage 0`（`L39 → L0`）逐层重算可微原生 BF16 雅可比，并在单个 micro-batch 内采用变长批处理与融合 `w13`（gate + up 合并反量化）计算路由专家反向，减少重复反量化开销。反向结束后通过 `dist.all_reduce` 在 `PP=8` 通信组内聚合全局梯度范数并执行裁剪（`grad_clip = 1.0`），由每卡 FP32 `AdamW`（配合余弦学习率调度）更新本阶段 LoRA 参数，最后聚合全 40 层 160 组 BF16 LoRA 权重（`18.86 MiB`）导出供 GPU 侧热更新。
4. **统一一致性指标**：在随机采样（`temperature = 0.7`、`top_p = 0.95`）下对比原始模型对数概率，同时记录 FP32 比特模式不相等计数（`bit_diffs`）、`logp_max_abs_diff`、`rollout_probs_diff_max`、非负 Schulman `ppo_kl`、官方 `verl` `rollout_corr` 指标、更新前比值误差、更新前裁剪比例以及全 40 层梯度覆盖率。

---

## 3. 原生紧致量化（FP4/FP8）执行与工程优化

### 实验配置

| 组件 | 配置详情 |
| --- | --- |
| **模型与权重** | `DeepSeek-V4.1-Flash-1017`，原生紧致量化格式（FP4 路由专家 + FP8 稠密层 + `UE8M0` 缩放因子 + `mmap` Engram）；两侧集群基础权重指纹一致 |
| **推理采样集群** | `NVIDIA GPU`（CUDA），`vLLM 0.31.0`（支持单 4-GPU Worker 或 `2×4 GPU` 双 Worker 并行采样），`keep_raw_for_training=False` |
| **训练集群** | `8× Atlas 950`（单卡 `96 GB HBM`），**`verl 0.10.0.dev0` + `MindSpeed 0.18.0` + `Megatron-Core 0.18.2`**（`torch 2.10.0+cpu` + `torch_npu 2.10.0.post7`，`PP=8` HCCL 流水并行），`keep_raw_for_training=True` |
| **全 40 层 LoRA 配置** | **全部 40 个 Transformer 层（`layers 0..39`）**，每层 4 个投影目标（`wq_a`、`wkv`、`wo_b`、`gate`），`rank = 8`、`alpha = 16`、`scale = 2.0`，共 **`160` 组 LoRA = `9,871,360` 个可训练 FP32 参数**；`train_micro_batch = 4`，`lr = 3e-5 → 1e-5`（余弦退火），`grad_clip = 1.0`，导出适配器 `19,771,888 bytes`（`18.86 MiB`） |
| **数据集与采样配置** | 多步难例 GSM8K 训练集（筛选题干长度 ≥ 240 字符且解析长度 ≥ 280 字符的 128 题训练池），**`B = 32`**（`8 prompts × 4 completions`），连续 **50 个 RL 步**（覆盖 3+ 个完整 Epoch），`max_new_tokens = 160`、`max_model_len = 4,096`，随机采样（`temperature = 0.7`、`top_p = 0.95`），按官方 `verl` GSM8K 规则计分 |
| **跨集群传输** | 跨越独立集群网络的原子化文件级 SHA-256 校验中继 |

### 3.1 保持 FP4 与 FP8 权重紧致打包

若将 40 层中每层 384 个 FP4 路由专家全部解压为 BF16，显存占用将远超单节点推理显存预算。因此，推理采样与训练前向均直接基于**紧致打包的 `uint8` FP4/FP8 权重和 `uint8` `UE8M0` 缩放因子**执行计算：

- **保尾数解码（significand-preserving decoding）**：对于有限的 FP4-E2M1（1 位尾数）与 FP8-E4M3FN（3 位尾数）数值，乘以 2 的幂次 `UE8M0` 缩放因子（`2^(e - 127)`）仅平移指数而不改变有效数字。只要缩放后的值落在 BF16 可精确表示范围内（排除上溢、下溢或特殊编码），反量化不会引入额外舍入误差。该性质仅适用于已存储量化权重的解码阶段，并不消除模型本身的量化误差或后续 Ozaki-I GEMM 的近似误差。
- **片外 HBM `mmap` Engram 表**：第 1 层与第 14 层的 FP8+UE8M0 Engram 嵌入表直接通过 POSIX `mmap` 映射自权重分片文件，而非加载进设备 HBM。确定性的 CPU `int64` N-gram 哈希（`NgramHashState`）在 x86_64 与 aarch64 上逐比特一致地仅收集当前 batch 活跃 token 对应的行，随后再传输至加速卡。在第 1 层与第 14 层反向传播时，仅依赖 token ID 的 `engram.wkv` 投影在 `torch.no_grad()` 下执行，有符号平方根门控残差则对隐状态 `h` 保持干净可微。
- **训练侧紧致 FP8 原始权重保留与融合 `w13`**：GPU 推理侧（`keep_raw_for_training=False`）对稠密 FP8 权重仅保留预打包的 Ozaki-I `int8` 切片；Atlas 950 训练侧（`keep_raw_for_training=True`）则额外保留紧凑的 `uint8` FP8 权重、`UE8M0` 缩放因子以及 `ffn.gate.weight`，并在加载时将每个路由专家的 `w1` 与 `w3` 融合存储为 `exp_w13_u8` / `exp_w13_s`，使反向传播按需重算 BF16 矩阵乘而不必常驻完整 BF16 模型副本。

### 3.2 非侵入式推理插件与保真优化

在 NVIDIA GPU 集群上，`vLLM 0.31.0` 通过 `ModelRegistry.register_model("DeepseekV41ForCausalLM", ...)` 非侵入式地加载 `XArchDeepseekV41ForCausalLM`，并通过 patch `Sampler.compute_logprobs` 将对数概率计算路由至规范算子 `log_softmax_xarch`，无需修改 `vllm/` 核心源码文件。

以下五项优化在全部一致性门禁与 50 步训练中均保持 `0` 跨厂商失配，同时大幅提升了 `B = 32` 推理采样与全 40 层训练的吞吐：

1. **稠密层与 `lm_head` 的 Ozaki-I 权重预打包**：在模型加载时一次性将稠密投影（`wq_a`、`wq_b`、`wkv`、`wo_a`、`wo_b`、共享专家、gate、压缩器、索引器、`engram.wkv`）以及 `129,280 × 5,120` 的 `lm_head` 预先打包为 Ozaki-I `int8` 切片。
2. **GPU 侧零 FMA CUDA Triton Ozaki-I 与单次发射分组 FP4-Ozaki MoE 算子**：通过内联 PTX `add.rn.f32` / `mul.rn.f32` 禁用 FMA 融合收缩，使 Triton 与 PyTorch/NPU 的舍入结果逐比特一致；针对 MoE 解码热路径，进一步实现了无分支单次发射的分组 Triton 算子（`_grouped_fp4_ozaki3_fast_kernel`），配合预切片 FP8 激活复用与融合 `w13` 布局，直接从紧致 FP4+UE8M0 解码并完成 Ozaki-I 乘加，在覆盖次正规缩放边界（`s_b = 0, 1`）的严格校验中保持 `0` 比特差异，同时在 `B = 32` 下带来约 `2.27×` 的单层 MoE 解码加速。
3. **推理采样与训练前向统一采用变长批处理（ragged batching）**：将同一调度步中的活跃请求（GPU 侧 `B = 32` 解码；Atlas 950 侧 `micro_batch = 4` 预填充）打包为单个 `[1, T, ...]` token 流，统一执行稠密层、Hyper-Connections、Engram、MoE 与 `lm_head` 计算，同时严格隔离单请求的 KV、压缩器、索引器与 Engram 哈希状态。
4. **向量化稀疏注意力（`sparse_attn_xarch`）**：将逐 token Python 循环替换为按分块（`chunk_t = 4 / 8`）的批量 Ozaki-I `Q @ K^T` GEMM，跨分块复用预打包 KV 权重，并对有效窗口与压缩索引执行确定性、无并列歧义的左对齐紧致打包（tie-free left-packing）。由于在固定树布局下，针对 `+0.0` 规范化数值的成对 `tree_sum` 对尾部 `+0.0` 填充具有不变性，分块向量化的 `tree_sum(probs * V)` 保持了 Prefill 与 Decode 的逐比特一致。
5. **Atlas 950 侧 GPipe `PP=8` 流水并行与变长批融合 `w13` 反向**：将 40 层均衡切分至 8 张 Atlas 950（每卡 5 层）并发流水执行，且反向传播按 micro-batch 聚合同一活跃专家的所有 token，配合融合 `w13` 一次性完成反量化与 SwiGLU 反向，避免了逐轨迹重复解码全部路由专家的开销。

---

## 4. 渐进式验证门禁与 50-Step 全框架 GRPO 实测结果

我们通过三道渐进式门禁系统验证了跨厂商比特级一致与长周期强化学习收敛性：

- **Gate 1（20 / 20 个紧致 FP4/FP8 算子）**：全部 20 个规范算子的 SHA-256 摘要（`dequant_fp8`、`act_quant_fp8`、`linear_fp8`、`dequant_fp4`、`linear_fp4`、`fp4_act_e8m0`、`fp4_act_e4m3`、`rmsnorm_1e20`、`softplus`、`sqrtsoftplus`、`silu`、`sigmoid`、`log_softmax`、`hc_mixes`、`hc_pre`、`hc_post`、`hc_comb`、`rope_fwd`、`rope_inv`、`sparse_attn`）在 NVIDIA GPU 与 Atlas 950 上完全匹配，且稀疏注意力在最终测试位置的 Prefill 与 Decode 差异为 `0`。
- **Gate 2（完整 40 层端到端一致）**：全部 40 层隐状态的 16 位十六进制 SHA-256 前缀在 NVIDIA GPU 与 Atlas 950 上完全匹配；全词表 FP32 logits（`91e657d1…`）与对数概率（`08465fa2…`）的完整 SHA-256 摘要完全一致，两侧集群的 Prefill 与 Decode 对比均为 `0` 失配。
  - *原生保真度说明*：在一条 8-token 贪心解码 GSM8K 冒烟测试（`' Natalia sold 48/2 ='`）中，规范前向完整复现了原生 GPU `vLLM` 的全部 `8 / 8` 个 token ID，但底层对数概率数值本身存在差异（例如第 6 个 token：规范前向为 `−0.380581`，原生 `vLLM` 为 `−0.081684`，`|Δ| = 0.298897`）。该冒烟测试仅验证贪心解码 token 一致性，不代表与原生浮点引擎的对数概率保真一致。
- **Gate 3（50-Step 全框架全 40 层 GRPO，`B = 32`，`verl + MindSpeed + Megatron-Core PP=8` ↔ `vLLM 0.31.0`）**：在多步难例 GSM8K 128 题训练池上连续执行 **50 个同步 GRPO 训练步**（每步 `8 prompts × 4 completions = 32` 条随机采样轨迹，共 **1,600 条轨迹、156,351 个已验证回复 token**，回复长度 34–160 tokens，平均 `97.7` tokens）。GPU 侧以 `B = 32` 变长批解码执行推理采样，Atlas 950 侧以 `PP=8`、`micro_batch = 4` 预填充计算 `train_new_lp` 并更新全部 40 层 LoRA 权重——在 50 轮连续参数演进、跨节点自动容错恢复以及 4 卡 ↔ 8 卡推理 worker 切换的全过程中，均保持严格的 **0 比特差异**。

![50-Step 异构 GRPO 训练奖励曲线与零比特差异验证](./images/zero-mismatch-h20-ascend950-deepseek-v41/reward_curve.svg)

*图 2：DeepSeek-V4.1-Flash 50-Step（`B = 32`）异构 GRPO 训练奖励曲线。淡蓝虚线为每步训练批次平均奖励（`B = 32`），深蓝实线为 5 步滑动均值，背景色块标示同一 128 题训练池的三个完整 Epoch。全周期 50 步 `156,351` 个 token 全部满足 `bit_diffs = 0` 与 `verl kl = 0.0`，奖励由前 10 步均值 `0.6937` 稳步抬升至后 10 步均值 `0.9094`（+21.56%）。*

### 表 1：Gate 3 50-Step 训推比特级对齐与奖励分段汇总（每 10 步统计）

| RL 训练步区间 | 已验证 Token 数 | 训推对数概率失配数 | `verl` `kl` / `ppl_ratio` | 区间平均奖励 / 准确率 | 区间末步 LoRA B L2 范数 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Steps 00–09** | 39,603 | **0** | `0.0` / `1.0` | 0.6937 (69.37%) | 0.23056 |
| **Steps 10–19** | 35,137 | **0** | `0.0` / `1.0` | 0.8250 (82.50%) | 0.36105 |
| **Steps 20–29** | 29,858 | **0** | `0.0` / `1.0` | 0.8406 (84.06%) | 0.44277 |
| **Steps 30–39** | 24,548 | **0** | `0.0` / `1.0` | 0.9437 (94.37%) | 0.47586 |
| **Steps 40–49** | 27,205 | **0** | `0.0` / `1.0` | 0.9094 (90.94%) | 0.49416 |
| **合计（50 步，1,600 条轨迹）** | **156,351** | **0 / 156,351** | **`0.0` / `1.0`** | **+21.56%**（前 10 → 后 10） | `0.05989 → 0.49416` |

*Batch 配置：每步 `B = 32`（`8 prompts × 4 completions`）。全部 50 个训练步均严格满足 `logp_max_abs_diff = 0.0`、`rollout_probs_diff_max = 0.0`、Schulman `ppo_kl = 0.0`、`train_pre_update_ratio_max_abs_err = 0.0`、`train_pre_update_clip_frac = 0.0`，且官方 `verl` `compute_offpolicy_metrics` 返回 `kl = 0.0`、`k3_kl = 0.0`、`log_ppl_diff_max = 0.0`、`ppl_ratio = 1.0`、`chi2_token = 0.0`。*

### 表 2：同一 128 题训练池逐 Epoch 奖励提升与代表性在线权重同步记录

| 阶段 / 代表性训练步 | 活跃 LoRA 指纹（更新前 → 更新后） | 非零梯度层数\* | 全局梯度范数 | LoRA B L2 范数 | 奖励 / 准确率 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Epoch 1 汇总（Steps 00–15）** | `00000000… → babf591d…` | 40 / 40 | — | 0.31313 | **0.7402** |
| **Epoch 2 汇总（Steps 16–31）** | `babf591d… → 7ac98f8d…` | 40 / 40 | — | 0.45243 | **0.8535**（+11.33%） |
| **Epoch 3 汇总（Steps 32–47）** | `7ac98f8d… → aaa74fd2…` | 40 / 40 | — | 0.49079 | **0.9297**（+18.95%） |
| Step 00（初始步） | `00000000… → 2dd9a555…` | 40 / 40 | 0.01257 | 0.05989 | 0.6250 |
| Step 01（首次全 40 层同步后） | `2dd9a555… → c6eaa196…` | 40 / 40 | 0.00804 | 0.09719 | 0.5312 |
| Step 31（Epoch 2 末步） | `054679b8… → 7ac98f8d…` | 40 / 40 | 0.03070 | 0.45243 | 0.9688 |
| Step 47（Epoch 3 末步） | `e1206b5f… → aaa74fd2…` | 40 / 40 | 0.02064 | 0.49079 | 0.9375 |
| Step 49（终步） | `1b73a9ea… → c1b4b025…` | 0 / 40\* | 0.00000\* | 0.49416 | **1.0000** |

*\*全部 50 步中共有 34 步在全 40 / 40 层均记录到非零梯度；其余 16 步（包括 Step 49 全部 32 / 32 条轨迹答对）因同组 4 条采样奖励完全一致，官方 `verl` GRPO 组内归一化优势严格为 `0.0`，当步梯度范数为 `0.00000` 并由 AdamW 动量项平滑推进参数更新。全周期共产生 50 个互异的全 40 层 LoRA SHA-256 指纹并全部经 GPU `vLLM` 校验热更新，且全部 40 层 `lora_B` 均保持活跃非零状态（各典型层梯度明细见[附录 B](#b-全-40-层梯度覆盖明细gate-3)）。*

---

## 5. 当前局限与后续方向

本次验证重点在于在完整分布式 RL 框架（`verl + MindSpeed + Megatron-Core`）与 `vLLM` 推理之间证明长周期（50 步、`B = 32`）严格的跨芯片比特级对数概率对齐与真实奖励收敛，面向大规模生产部署仍有四项关键方向待推进：

1. **直通式（straight-through）原生 BF16 反向雅可比**：训练器在前向传播中实现了 50 步 `0` 失配的规范输出（`train_new_lp == rollout_lp`、`ratio == 1.0`），反向传播则采用变长批融合 `w13` 的原生 BF16 雅可比重算，而非直接对 Ozaki-I 整数切片求导。虽然 50 步 GRPO 已验证奖励稳步提升 +21.56%，但在更长周期（数百至数千步）与更复杂推理任务中评估代理梯度相对完全可微规范反向算子的保真度，仍是值得继续验证的方向。
2. **Atlas 950 侧 Ozaki-I 与 FP4 反量化算子融合**：GPU 推理集群已通过零 FMA CUDA Triton 算子完成 Ozaki-I 重建与单次发射分组 FP4-Ozaki MoE 融合，而 Atlas 950 训练侧当前仍在 eager PyTorch 中执行 FP4 反量化与 Ozaki 切片。将这些算子进一步下沉为 NPU Triton 或融合 CANN 算子，是提升端到端吞吐的首要优化目标。
3. **全 40 层 LoRA 与全参数量化训练闭环**：本次实验在保持紧致 FP4/FP8 基座权重不变的前提下，基于 `verl + MindSpeed PP=8` 训练了全 40 层 rank-8 LoRA 适配器（`9,871,360` 参数）。进一步打通全参数分布式训练与每步在线量化权重导出（FP4/FP8 重打包与同步），将覆盖更大规模的后训练场景。
4. **跨集群文件中继与异步 lag-`N` 流水线**：由于本次 GPU 与 Atlas 950 集群位于彼此隔离的网络中，轨迹数据与 `18.86 MiB` 全 40 层 LoRA 权重通过原子化文件级 SHA-256 中继传输；同机房互联的异构集群可进一步评估直连 RDMA 或跨框架集合通信权重同步，并结合 REINFORCE Zero 的异步 lag-`N` 流水线进一步隐藏推理与训练等待时间。

---

## 附录

### A. 指标定义

- **`bit_diffs`（FP32 对数概率失配数）**：Atlas 950 `verl + MindSpeed PP=8` 训练前向与 GPU `vLLM` 推理采样之间，采样 token 原始模型对数概率的 IEEE-754 `uint32` 比特模式不相等的 token 计数（而非单个不同比特位的总和）。
- **`ppo_kl`**：采用非负 Schulman 估计量 `mean(exp(Δ) - Δ - 1)`，其中 `Δ = logp_train - logp_rollout`。
- **官方 `verl` `rollout_corr` 指标**：直接由 `verl.trainer.ppo.rollout_corr_helper.compute_offpolicy_metrics` 计算，包含 `kl`、`k3_kl`、`log_ppl_diff_max`、`ppl_ratio` 与 `chi2_token`；在全部 50 个训练步中均记录 `kl = 0.0`、`k3_kl = 0.0`、`log_ppl_diff_max = 0.0`、`ppl_ratio = 1.0`、`chi2_token = 0.0`。
- **`train_pre_update_ratio_max_abs_err` 与 `train_pre_update_clip_frac`**：在紧邻 `optimizer.step()` 之前，全部采样 token 上 `|exp(logp_train - logp_rollout) - 1.0|` 的最大值，以及超出 `clip_eps = 0.2` 裁剪范围的 token 比例。在全部 50 个训练步中两项指标均精确等于 `0.0`。
- **原始模型对数概率 vs. 采样分布**：策略比值与一致性指标均基于温度缩放和 top-p 过滤之前的原始模型对数概率计算。它们衡量的是 GRPO 目标函数所使用的模型分数的数值对齐程度，而非变换后随机采样分布的相等性。

### B. 全 40 层梯度覆盖明细（Gate 3）

下表列出 `DeepSeek-V4.1-Flash-1017` 中每类典型结构层在全局梯度裁剪前记录的 LoRA L2 梯度范数（对应 PP 阶段 0、2、4、7，覆盖全模型不同注意力与 Engram 组合）：

| 层号 | 网络结构角色 | Step 0 梯度范数 | Step 1 梯度范数 | Step 47 梯度范数 |
| :--- | :--- | ---: | ---: | ---: |
| `layer_00` | 纯滑窗注意力（`compress_ratio = 0`） | 0.000578 | 0.000342 | 0.002861 |
| `layer_01` | 纯滑窗注意力 + Engram N-gram 表 | 0.000640 | 0.000410 | 0.004417 |
| `layer_14` | 2:1 压缩 KV + 稀疏索引源 + Engram | 0.002333 | 0.001490 | 0.004576 |
| `layer_20` | 1:1 压缩 KV + 候选块源（`candidate_source`） | 0.003159 | 0.001849 | 0.003187 |
| `layer_39` | 末层 RMSNorm 与 `lm_head` 前的最后一层 | 0.001856 | 0.001209 | 0.001481 |

---

## 参考资料

- [Zero Mismatch, Simple Async RL: REINFORCE Zero, DeepSeek-V4.1 and Kimi K3.1 (vLLM Blog, Nov 2026)](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl)
- [vllm-project/zero-mismatch-rl](https://github.com/vllm-project/zero-mismatch-rl)
- [vllm-project/vllm](https://github.com/vllm-project/vllm) & [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend)
- [volcengine/verl](https://github.com/volcengine/verl) & [Ascend/MindSpeed](https://gitee.com/ascend/MindSpeed)
