---
title: "在 NVIDIA H20 与华为昇腾 950DT 上实现 DeepSeek-V4.1-Flash 零偏差强化学习"
summary: "在 DeepSeek-V4.1-Flash-1017 上，实现 NVIDIA H20-3e vLLM 推理采样与华为昇腾 950DT PyTorch NPU GRPO 训练前向之间 FP32 对数概率的严格比特级一致（logp diff = 0，ratio = 1.0），并在在线 LoRA 权重同步更新后依然保持零偏差。"
date: 2026-12-15
author: "Rong Liu (Huawei Ascend), XiaoXin Wang (Huawei Ascend), YongQiang Ma (Huawei Ascend), Ao Shen (Inferact)"
tags: ["强化学习", "DeepSeek", "异构硬件", "vLLM-Ascend"]
cover: "images/zero-mismatch-h20-ascend950-deepseek-v41.png"
coverAlt: "NVIDIA H20-3e 与华为昇腾 950DT 跨芯片 DeepSeek-V4.1-Flash 零偏差强化学习封面图"
featured: false
draft: true
---

在 [Zero Mismatch, Simple Async RL](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl) 一文中，REINFORCE Zero 作者指出，强化学习（RL）中推理采样（rollout）与训练侧（learner）之间的差异可拆解为两种截然不同的现象：**权重滞后（weight lag）**（在常规重要性采样下平滑且可控）与**算子数值偏差（kernel mismatch）**（即便权重完全相同，也会引发尖峰状数值漂移）。通过消除算子数值偏差——使推理采样与训练前向达到严格的比特级一致——团队已在单一厂商的 NVIDIA GPU 与 AMD MI355X 技术栈上实现了简洁、稳定的强化学习。

那么，当 RL 的推理采样与 RL 训练运行在**同一闭环内的不同芯片厂商硬件**上时，会发生什么？

本文中，我们将训推比特级对齐进一步扩展到跨芯片厂商场景：在 **`DeepSeek-V4.1-Flash-1017`** 模型上，使用 **`4× NVIDIA H20-3e` GPU 运行 `vLLM 0.31.0`** 执行推理采样（rollout），并在 **`8× 华为昇腾 950DT` NPU 上使用 PyTorch NPU（`torch_npu`）** 执行 GRPO LoRA 训练。

> **测量范围（零偏差保证的边界）**
> 我们在 **NVIDIA H20-3e `vLLM` 推理采样引擎** 与 **华为昇腾 950DT PyTorch NPU GRPO 训练器的可微前向传播**（`_CanonicalLayerAutograd` + `_CanonicalHeadLogprobAutograd`）之间，直接建立了采样 token 原始模型对数概率（raw model log-probabilities）的**严格 IEEE-754 FP32 比特级一致**。在每次 `optimizer.step()` 之前，每一个采样 token 均满足 `train_new_lp == rollout_lp` 的逐比特相等（`train_vs_rollout_bit_diffs = 0`，更新前原始策略比值精确为 `ratio == 1.0`，`clip_frac = 0.0`）。反向梯度则通过在可训练 LoRA 层上重算原生 BF16 代理雅可比（surrogate native-BF16 Jacobian）获得。
>
> **为何 8 卡昇腾测试框架中出现了 `vLLM-Ascend`**：训练本身运行在 PyTorch NPU 中，而非 `vLLM-Ascend` 内部。由于本次 LoRA 训练器仅更新第 `35..39` 层、保持第 `0..34` 层冻结，8-NPU 测试框架在同机共存的 `vLLM-Ascend`（V2 ModelRunner）进程中托管共享的 40 层 Scheme-1 权重，使训练器能够零拷贝复用这些权重、读取冻结的第 34 层激活值，并同步交叉验证 `vLLM` ↔ `vLLM-Ascend` 的引擎级一致性。独立训练框架（例如 MindSpeed 或 Megatron-LM）可直接调用同一套规范算子库，训练集群无需部署 `vLLM-Ascend`。

**核心结论（TL;DR）**

- **跨 NVIDIA 与昇腾的紧致 Scheme-1 规范算子库**：在保持 `DeepSeek-V4.1-Flash-1017` 的 FP4-E2M1 路由专家、FP8-E4M3FN 稠密权重、`UE8M0` 缩放因子以及 POSIX `mmap` Engram 表原生紧致存储的前提下，全部 **20 / 20** 个规范算子的 SHA-256 摘要（Gate 1）、全部 **40 / 40** 层隐状态的 16 位十六进制 SHA-256 前缀，以及全词表 FP32 logits 与对数概率的完整 SHA-256 摘要（Gate 2）在 `4× H20-3e` 与 `8× 昇腾 950DT` 上完全一致，且两侧集群的 Prefill 与 Decode 对比均为 **0** 偏差。
- **跨在线 LoRA 更新的严格训推零偏差（Gate 4，`B = 32`，`max_new_tokens = 2,048`）**：在 GSM8K 上连续执行两个同步 GRPO 训练步（共 **8,415 个已验证回复 token**，实际生成长度 44–261 tokens），昇腾 950DT PyTorch NPU 训练器的可微前向与 H20-3e `vLLM` 推理采样在 **8,415 / 8,415 个 token 上实现 0 个 FP32 对数概率失配**（`logp_max_abs_diff = 0.0`、`rollout_probs_diff_max = 0.0`、`train_pre_update_ratio_max_abs_err = 0.0`、Schulman `ppo_kl = 0.0`），其中包括 Step 1 在同步更新后的 LoRA 权重（`943da167… → b237210a… → b0d60555…`）之后生成的 **5,090 个 token**。
- **实测开销与待优化方向**：三段实测计算阶段累计耗时分别为 Step 0 的 `51.16 min`（3,325 tokens）与 Step 1 的 `73.61 min`（5,090 tokens）。完整的 5 层昇腾 950DT GRPO 训练（规范前向 + 原生 BF16 反向 + 梯度裁剪 + FP32 AdamW 更新 + 权重导出）耗时分别为 `4.22 min` 与 `6.07 min`（约占单步时间的 8%），而冻结 40 层在昇腾上基于 eager PyTorch 的前向计算占用了 `28.41 min` 与 `38.62 min`。

---

## 1. 为什么异构芯片会破坏零偏差强化学习

异构后训练部署——例如采用大显存 NVIDIA H20-3e GPU 执行自回归推理采样，并搭配华为昇腾 950DT NPU 执行强化学习训练——即使在零权重滞后的同步 RL 中，也会引入跨指令集架构（cross-ISA）的数值漂移。

在单一芯片厂商内部，实现 `logp diff = 0` 就已经需要消除 batch 大小差异、Prefill 与 Decode 算子分叉以及非确定性并行归约。而跨越 CUDA / PTX / Hopper Tensor Cores（BF16/FP8/INT8）与 CANN / 毕昇（BiSheng）/ 达芬奇（Da Vinci）Cube & Vector 核心，还会额外引入五类分歧来源：

1. **矩阵乘法累加顺序与内部舍入差异**：Hopper Tensor Cores 与达芬奇 Cube 单元对 `K` 维归约的分块（tiling）方式不同，中间浮点累加顺序并不一致。
2. **厂商超越函数与倒数实现差异**：`exp`、`log`、`rsqrt`、`sqrt`、`div` 与 `sigmoid` 等运算在 CUDA 与 CANN 的硬件或基础库实现中并非逐比特一致；微小的单层误差会在深层量化 MoE 与 20 步 Sinkhorn 迭代中不断放大。
3. **隐式 FMA 融合收缩（FMA contraction）**：不同编译器工具链可能生成融合乘加（FMA）指令，或拆分为独立舍入的乘法再加法，导致逐比特分歧。
4. **Prefill/Decode 与变长批处理（ragged batching）路径分叉**：注意力、稀疏索引与 MoE 分发算子通常会随序列长度或 batch 大小的变化而改变归约顺序。
5. **硬件特定的量化权重重排（repacking）**：不同推理引擎会将 FP8 与 FP4 权重重排为各厂商专属布局，并执行依赖后端的在线激活量化。

`DeepSeek-V4.1-Flash-1017` 同时触及了上述全部五类机制：40 层骨干网络（`hidden_size = 5,120`）、每层 384 个 FP4-E2M1 路由专家（`top-6`、`sqrtsoftplus` 门控、`swiglu_limit = 10.0`）、带 `UE8M0` 缩放因子的 FP8-E4M3FN 稠密注意力与共享专家、超连接（Hyper-Connections，`hc_mult = 4`，20 轮 Sinkhorn 迭代）、多比例 KV 压缩器（`compress_ratios` 为 `0 / 2 / 1`）、两级稀疏注意力索引（`index_topk = 512`、`candidate_source_layer_id = 20`，其中 `index_source_layer_ids` 包含位于可训练顶层 5 层之内的第 36 层），以及位于第 1 层和第 14 层的片外 HBM Engram N-gram 嵌入表。

---

## 2. 统一数值契约与异构 RL 闭环

为消除 H20-3e 推理采样与昇腾 950DT **可微 GRPO 训练前向**之间的跨厂商偏差，两侧共同执行完全一致的规范算子契约（canonical operator contract），同时在昇腾 950DT 上保持反向传播高效且显存可控。

![异构芯片 DeepSeek-V4.1-Flash 零偏差 RL 闭环架构](./images/zero-mismatch-h20-ascend950-deepseek-v41/architecture.svg)

*图 1：异构芯片 DeepSeek-V4.1-Flash 强化学习闭环。在 H20-3e `vLLM` 推理采样（`rollout_lp`）与昇腾 950DT PyTorch NPU GRPO 训练器的可微前向（`train_new_lp`）之间直接强制执行 FP32 比特级一致门禁（`0` 个对数概率失配），并在 `optimizer.step()` 前显式断言，从而保证更新前原始策略比值精确满足 `ratio == 1.0`。冻结的第 `0..34` 层共享同一份 8-NPU Scheme-1 权重（由同机 `vLLM-Ascend` 托管，同时提供辅助引擎级交叉校验）。*

这一数值契约由四个核心模块构成：

1. **基于精确 `INT8 × INT8 → INT32` 的三切片 Ozaki-I GEMM**：不同厂商的浮点矩阵引擎存在数值差异，而精确整数矩阵乘（在 INT32 累加范围内，`INT8 × INT8 → INT32`）满足结合律，并且在 NVIDIA `torch._int_mm` 与华为昇腾 `torch_npu.npu_quant_matmul(..., output_dtype=torch.int32)` 之间逐比特一致。每个操作数按行或按列对齐到最大指数，并拆分为三个有符号 7-bit 幅度切片（`[-127, 127]`，共表示 21 位对齐尾数）。选定的上三角 INT8 部分积在 INT32 中累加，并在两侧设备上按固定 FP32 加法顺序重建。
   - *数值边界说明*：该机制提供的是可复现的跨架构数值契约，而非理想 FP32 点积的精确复刻。三切片表示具有有限动态范围——行内指数跨度较大时低位比特会被截断，且固定顺序的 FP32 重建仍会引入舍入误差。按行缩放消除了一大主要 batch 依赖来源，我们并在目标算子与端到端执行路径上单独验证了 batch 不变性。
2. **显式排序的非线性原语与固定归约树**：各类非线性原语（`rcp`、`rsqrt`、`sqrt`、`exp2`、`exp`、`log`、`sigmoid`、`silu`、`softplus`、`rmsnorm_xarch`、`log_softmax_xarch` 以及 20 步 Hyper-Connections Sinkhorn）均采用显式排序的 IEEE-754 算术与位运算实现，不依赖各厂商专属超越函数库。固定的成对归约树（`tree_sum`、`tree_max`）与 `+0.0` 零值规范化消除了跨架构和跨 batch 形状的归约顺序差异。
3. **规范前向 / 原生 BF16 反向的可微训练**：为了让 PyTorch NPU 训练器实际的 GRPO 前向（`train_new_lp`）与 H20-3e 推理采样逐比特一致，同时避免为 Ozaki-I 编写自定义整数反向算子，我们用两个自定义 PyTorch `torch.autograd.Function` 封装了可训练层（`35..39`）与语言模型头（`lm_head`）：
   - `_CanonicalLayerAutograd`：在 `forward` 中，将在线 FP32 LoRA 参数经由 CPU 转换为 BF16（与 safetensors 导出结果逐比特一致），并在 `micro_batch = 8` 条轨迹上执行完全一致的变长批 `XArchLayer.forward_batch` 算子。在 `backward` 中，逐条轨迹重算可微的原生 BF16 雅可比（使用冻结紧致 FP4/FP8 线性函数，避免为反向传播常驻完整反量化 BF16 权重），并将梯度累加到上游激活与在线 LoRA 参数中。
   - `_CanonicalHeadLogprobAutograd`：在 `forward` 中，依次执行规范 HC pre-mix、`rmsnorm_xarch`、预打包 Ozaki-I `lm_head` 与 `log_softmax_xarch`。在 `backward` 中，采用分块（`128` token）解析 softmax 与 `lm_head` 梯度计算以控制 logits 显存上限，再反向传播通过末层 RMSNorm 与 HC pre-mix。
4. **统一一致性指标**：我们在随机采样（`temperature = 0.7`、`top_p = 0.95`）下对比原始模型对数概率，并统一报告 FP32 比特模式不相等的数量（`bit_diffs`）、`logp_max_abs_diff`、`rollout_probs_diff_max`、非负 Schulman `ppo_kl`（`mean(exp(Δ) - Δ - 1)`）、更新前比值最大误差（`max |exp(train_new_lp - rollout_lp) - 1.0|`）以及更新前裁剪比例（pre-update clip fraction）。

---

## 3. Scheme-1 原生量化执行与引擎集成

### 实验配置

| 组件 | 配置详情 |
| --- | --- |
| **模型与权重** | `DeepSeek-V4.1-Flash-1017`，Scheme-1 原生量化格式（FP4 路由专家 + FP8 稠密层 + `UE8M0` 缩放因子 + `mmap` Engram）；两侧集群抽样校验的基础权重指纹一致：`8a5fbdd58c580455…` |
| **推理采样集群** | `4× NVIDIA H20-3e`（单卡 `141 GiB HBM3e`），`vLLM 0.31.0`，模型加载耗时 `72.49 s` |
| **训练集群** | `8× 华为昇腾 950DT`（`950DT_9582`，单卡 `96 GiB HBM`），**PyTorch NPU（`torch_npu`）GRPO LoRA 训练器**（第 `35..39` 层、`train_micro_batch = 8`、rank `4`、`alpha = 16`、`20` 组 LoRA = `616,960` 个可训练参数、FP32 AdamW、导出适配器 `1,237,472 bytes` / `1.24 MB`） |
| **共享权重宿主（昇腾侧）** | 同机 `vLLM 0.30.0` + `vLLM-Ascend`（`V2 ModelRunner`，元数据记录版本为 `unknown`，模型加载耗时 `211.75 s`），在 8-NPU 上托管第 `0..34` 层冻结 Scheme-1 权重并执行辅助引擎级交叉校验 |
| **数据集与采样** | GSM8K `train.jsonl`，随机采样（`temperature = 0.7`、`top_p = 0.95`），对比原始模型对数概率 |
| **跨集群传输** | 跨越独立集群网络的原子化文件级 SHA-256 中继（无需反向 SSH 隧道） |

### 3.1 保持 FP4 与 FP8 权重紧致打包

若将 40 层中每层 384 个 FP4 路由专家全部解压为 BF16，显存占用将远超单台 4 卡 H20 节点。因此，推理采样与训练前向均采用 **Scheme 1（原生量化路径）**，直接基于紧致打包的 `uint8` FP4/FP8 权重和 `uint8` `UE8M0` 缩放因子执行计算：

- **保尾数解码（significand-preserving decoding）**：对于有限的 FP4-E2M1（1 位尾数）与 FP8-E4M3FN（3 位尾数）数值，乘以 2 的幂次 `UE8M0` 缩放因子（`2^(e - 127)`）仅平移指数而不改变有效数字。只要缩放后的值落在 BF16 可精确表示范围内（排除上溢、下溢或特殊编码），反量化不会引入额外舍入误差。需要说明的是，该性质仅适用于已存储量化权重的解码阶段，并不消除模型本身的量化误差或后续 Ozaki-I GEMM 的近似误差。
- **片外 HBM `mmap` Engram 表**：第 1 层与第 14 层的 FP8+UE8M0 Engram 嵌入表直接通过 POSIX `mmap` 映射自权重分片文件，而非加载进设备 HBM。确定性的 CPU `int64` N-gram 哈希（`NgramHashState`）在 x86_64 与 aarch64 上逐比特一致地仅收集当前 batch 活跃 token 对应的行，随后再传输至加速卡。
- **完整的第 34 层共享状态交接**：由于第 35 层依赖第 32 层的稀疏 `topk_idxs_raw`，且第 36 层本身作为 `index_source` 层需要读取第 20 层的 `index_k` 与 `candidates`，冻结的 `0..34` 层前向会按轨迹导出全部 6 个第 34 层状态张量（`h`、`pre_mix`、`compress_kv`、`topk_idxs_raw`、`index_k`、`candidates`）。在所有测试轨迹上（Gate 4 中 prompt 加 response 总长度最高达 379 tokens，配置最大模型长度 4,096 tokens），该状态交接均逐比特复现了规范前向数值。

### 3.2 非侵入式集成与保真优化

在 H20-3e 上，`vLLM` 通过 `ModelRegistry.register_model("DeepseekV41ForCausalLM", ...)` 非侵入式地加载 `XArchDeepseekV41ForCausalLM`，并通过 patch `Sampler.compute_logprobs` 将对数概率计算路由至规范算子 `log_softmax_xarch`。同一插件也运行在昇腾 950DT 上（同时 patch V2 的 `compute_token_logprobs`），使 PyTorch NPU 训练器能够零拷贝共享 8-NPU 权重并同步交叉校验引擎级一致性。整个过程不修改 `vllm/` 或 `vllm_ascend/` 核心源码文件。

以下四项优化在全部一致性门禁中均保持 `0` 跨厂商失配，同时使 `B = 32` 推理采样与规范前向训练在工程上切实可行：

1. **稠密层与 `lm_head` 的 Ozaki-I 权重预打包**：在模型加载时一次性将稠密投影（`wq_a`、`wq_b`、`wkv`、`wo_a`、`wo_b`、共享专家、gate、压缩器、索引器、`engram.wkv`）以及 `129,280 × 5,120` 的 `lm_head` 预先打包为 Ozaki-I `int8` 切片。
2. **H20-3e 上的零 FMA CUDA Triton Ozaki-I 与融合 `FP4-to-Ozaki` 算子**：通过内联 PTX `add.rn.f32` / `mul.rn.f32` 禁用 FMA 融合收缩，使 Triton 与 PyTorch/昇腾的舍入结果逐比特一致；同时 `_fp4_to_ozaki3_bcat_t_kernel` 将紧致 FP4+UE8M0 解码直接融合为连续 Ozaki-I 切片，无需物化中间 BF16 权重矩阵。
3. **推理采样与训练前向统一采用变长批处理（ragged batching）**：将同一调度步中的活跃请求（H20-3e 上为 `B = 32` 解码；昇腾 950DT 训练中为 `micro_batch = 8` 预填充）打包为单个 `[1, T, ...]` token 流，统一执行稠密层、Hyper-Connections、Engram、MoE 与 `lm_head` 计算，同时以各请求首个物理 KV 块 ID 隔离单请求的 KV、压缩器、索引器与 Engram 哈希状态。
4. **向量化稀疏注意力（`sparse_attn_xarch`）**：将逐 token Python 循环替换为按 4 个查询位置分块（`chunk_t = 4`）的批量 Ozaki-I `Q @ K^T` GEMM，跨分块复用预打包 KV 权重，并对有效窗口与压缩索引执行确定性、无并列歧义的左对齐紧致打包（tie-free left-packing）。由于在固定树布局下，针对 `+0.0` 规范化数值的成对 `tree_sum` 对尾部 `+0.0` 填充具有不变性，分块向量化的 `tree_sum(probs * V)` 在所测配置中保持了 Prefill 与 Decode 的完全一致。

更多底层集成细节（昇腾侧固定 `ModelRegistry`、V2 对数概率 hook、基于冻结紧致权重的单卡 LoRA 反向以及连续跨卡张量传输）详见[附录 C](#c-引擎集成实践细节vllm-与-vllm-ascend)。

---

## 4. 渐进式验证门禁与 Gate 4 GRPO 实测结果

我们通过四道渐进式门禁验证跨厂商比特级一致（全部 18 份本地运行产物已在 `manifest.json` 中完成 SHA-256 审计）：

- **Gate 1（20 / 20 个 Scheme-1 算子）**：全部 20 个规范算子的 SHA-256 摘要（`dequant_fp8`、`act_quant_fp8`、`linear_fp8`、`dequant_fp4`、`linear_fp4`、`fp4_act_e8m0`、`fp4_act_e4m3`、`rmsnorm_1e20`、`softplus`、`sqrtsoftplus`、`silu`、`sigmoid`、`log_softmax`、`hc_mixes`、`hc_pre`、`hc_post`、`hc_comb`、`rope_fwd`、`rope_inv`、`sparse_attn`）在 H20-3e 与昇腾 950DT 上完全匹配，且稀疏注意力在最终测试位置的 Prefill 与 Decode 差异为 `0`。
- **Gate 2（完整 40 层端到端一致）**：全部 40 层隐状态的 16 位十六进制 SHA-256 前缀在 `4× H20-3e` 与 `8× 昇腾 950DT` 上完全匹配；全词表 FP32 logits（`91e657d1…`）与对数概率（`08465fa2…`）的完整 SHA-256 摘要完全一致，两侧集群的 Prefill 与 Decode 对比均为 `0` 失配。
  - *原生保真度说明*：在一条 8-token 贪心解码 GSM8K 冒烟测试（`' Natalia sold 48/2 ='`）中，规范前向完整复现了 H20 原生 `vLLM` 的全部 `8 / 8` 个 token ID，但底层对数概率数值本身存在差异（例如第 6 个 token：规范前向为 `−0.380581`，原生 `vLLM` 为 `−0.081684`，`|Δ| = 0.298897`）。该冒烟测试仅验证贪心解码 token 一致性，不代表与原生浮点引擎的对数概率保真一致。
- **Gate 3（`B = 4` 冒烟闭环）**：在两个 GRPO 训练步（`2 prompts × 2`，上限 `16` tokens，每步 `64` tokens）中，更新前 Step 0 与 LoRA 更新后 Step 1 均实现 `0` 跨厂商对数概率失配（详见[附录 B](#b-deepseek-v41-flash-gate-3b--4max_new_tokens--16汇总)）。

**Gate 4（`B = 32`，`max_new_tokens = 2,048`，`max_model_len = 4,096`）** 使用我们的**规范前向 / 原生 BF16 反向 PyTorch NPU GRPO 训练器**，在 GSM8K 上运行了两个完整同步 GRPO 训练步（每步 `8 prompts × 4 completions = 32` 条随机采样轨迹）。H20-3e `vLLM` 以 `B = 32` 变长批解码生成轨迹，昇腾 950DT 训练器以 `micro_batch = 8` 预填充计算 `train_new_lp`——在所测 batch 形状和实际序列长度下，同时验证了跨厂商训推一致、batch 不变性、Prefill 与 Decode 一致以及在线 LoRA 权重同步。全部 64 条回复均在远低于 2,048 token 上限时以 `stop` 自然结束（回复长度 44–261 tokens；prompt + response 总长度最高 379 tokens；整体平均回复长度约 131.5 tokens）。

### 表 1：Gate 4 训推比特级对齐结果（昇腾 950DT 训练前向 == H20-3e vLLM Rollout）

| RL 训练步 | Token 数 | 回复长度（最小 / 平均 / 最大） | 训练前向 vs. Rollout 失配数 | 更新前 Ratio 误差 |
| :--- | ---: | ---: | ---: | ---: |
| **Step 0**（LoRA 贡献 = 0） | 3,325 | 44 / 103.9 / 171 | **0** | **0.0** |
| **Step 1**（LoRA 同步后） | 5,090 | 77 / 159.1 / 261 | **0** | **0.0** |
| **合计**（64 条回复） | **8,415** | 44 – 261 | **0 / 8,415** | **0.0** |

*Batch 配置：每步 `B = 32`（`8 prompts × 4 completions`），最大生成上限配置为 `max_new_tokens = 2,048`。两个训练步均满足 `logp_max_abs_diff = 0.0`、`rollout_probs_diff_max = 0.0`、Schulman `ppo_kl = 0.0`、`train_pre_update_clip_frac = 0.0`，且同机 `vLLM-Ascend` 辅助引擎校验同样记录 `0 / 8,415` 失配（`train_vs_verify_bit_diffs = 0`）。*

### 表 2：Gate 4 在线 LoRA 更新与权重同步

| RL 训练步 | 活跃权重指纹（更新前 → 更新后） | 昇腾梯度范数 | 昇腾 LoRA B L2 范数 | 训练批次准确率 / 奖励\* |
| :--- | :--- | ---: | ---: | ---: |
| **Step 0** | `943da167… → b237210a…` | 0.008615 | 0.056461 | 87.50% / 0.9563 |
| **Step 1** | `b237210a… → b0d60555…`† | 0.007781 | 0.087811 | 90.62% / 0.9719 |

*\*Step 0 与 Step 1 采样自不同的 GSM8K 训练题目；训练批次准确率用于确认采样轨迹有效，不代表具备统计显著性的学习收益。†Step 1 在将 Step 0 产出的 `1.24 MB` LoRA 适配器回传至 H20-3e `vLLM` 之后，基于更新后的策略权重 `b237210a…` 执行训练；本次两步实验中，Step 1 更新后的权重状态 `b0d60555…` 不再触发后续 rollout。*

---

## 5. 实测运行耗时与当前局限

### Gate 4（`B = 32`）单步耗时拆解

将三个实测计算阶段相加，Step 0 耗时 **`51.16 min`**（3,325 tokens），Step 1 耗时 **`73.61 min`**（5,090 tokens）：

- **昇腾 950DT 冻结 40 层前向 + 第 34 层状态采集**（`28.41 min` / `38.62 min`，约占总计算阶段耗时的 `53–56%`；汇总吞吐 `1.95–2.20 tok/s`）是当前最大的单一性能瓶颈。
- **H20-3e `vLLM` 规范推理采样**（`18.53 min` / `28.92 min`，约占总计算阶段耗时的 `36–39%`；汇总吞吐 `2.93–2.99 tok/s`），其内部运行了零 FMA CUDA Triton Ozaki-I 与融合 `FP4-to-Ozaki` 算子。
- **昇腾 950DT 5 层 PyTorch NPU GRPO 训练（规范前向 + 原生 BF16 反向 + 梯度裁剪 + FP32 AdamW 更新 + 适配器导出）**（`4.22 min` / `6.07 min`，约占总计算阶段耗时的 `8%`），仅带来较小的额外开销，却彻底消除了训练前向的对数概率偏差。

### 当前局限与后续工作

1. **直通式（straight-through）原生 BF16 反向雅可比**：训练器在前向传播中实现了严格 `0` 失配的规范输出（`train_new_lp == rollout_lp`、`ratio == 1.0`），而反向传播采用重算原生 BF16 雅可比的方式，而非直接对 Ozaki-I 整数切片求导。在长周期强化学习中，评估该代理梯度相对完全可微规范反向算子的梯度保真度，仍有待进一步研究。
2. **昇腾侧算子融合与移除冗余的第 `35..39` 层计算**：H20-3e 已通过零 FMA CUDA Triton 算子完成 Ozaki-I 重建与融合 `FP4-to-Ozaki` 权重切片，而昇腾 950DT 当前仍在 eager PyTorch 中执行 FP4 反量化与 Ozaki 切片。将这些算子迁移至 Ascend Triton 或 AscendC——并在冻结基座前向中于第 34 层提前终止，而不再为辅助引擎校验多跑第 `35..39` 层——是待 profiling 验证的首要优化方向。
3. **轻量级独立 PyTorch NPU LoRA 训练器与全参数分布式 RL 框架（`verl` + `MindSpeed` / `Megatron-LM`）**：本实验使用轻量级独立 PyTorch NPU 训练器，仅更新第 `35..39` 层的 rank-4 LoRA 适配器（`616,960` 个可训练参数），同时保持 Scheme-1 FP4/FP8 基座权重不变。将本套规范算子库集成至全参数分布式训练框架（由 `verl` 编排的 `MindSpeed` / `Megatron-LM`）并实现每步量化权重导出，仍是后续开放工作。
4. **两步同步周期与跨集群文件中继**：由于 H20-3e 与昇腾 950DT 集群位于彼此隔离的网络中，轨迹数据与 `1.24 MB` LoRA 权重通过无需反向 SSH 隧道的原子化文件级 SHA-256 中继传输；同机房互联的异构集群可进一步评估直连 RDMA 或集合通信桥接。更长步数的多步训练以及异步 lag-`N` RL 流水线（如 REINFORCE Zero 所述）亦有待进一步验证。

---

## 6. 开源实现、个人 Fork PR 与复现指引

面向 `DeepSeek-V4.1-Flash-1017` 的全部规范算子库、非侵入式 `vLLM` / `vLLM-Ascend` 插件、规范前向 / 原生 BF16 反向 PyTorch NPU GRPO 训练器、CPU 单元测试以及经审计的产物清单，均已通过**个人 Fork Pull Request** 公开以供审阅（提交上游前）：

| 仓库 | 个人 Fork PR（锁定提交 Commit） | 核心内容 |
| --- | --- | --- |
| **zero-mismatch-rl** | [Ronald1995/zero-mismatch-rl#1](https://github.com/Ronald1995/zero-mismatch-rl/pull/1)（`a645001f`） | DeepSeek-V4.1-Flash 案例研究（`cases/deepseek-v4.1-flash-xarch-h20-ascend950/`）、经审计的 `manifest.json` 及 H20-3e ↔ 昇腾 950DT 编排脚本（`xarch/deepseek_v41/`） |
| **vllm-ascend** | [Ronald1995/vllm-ascend#9](https://github.com/Ronald1995/vllm-ascend/pull/9)（`a683ab88`） | 昇腾 950DT Scheme-1 规范算子、规范前向 PyTorch NPU GRPO 训练器、同机 `vLLM-Ascend` V2 插件/守护进程（`examples/xarch_zero_mismatch/`）及 6 项 CPU 单元测试（`tests/ut/ops/test_xarch_dsv41_ops.py`） |
| **vllm** | [Ronald1995/vllm#24](https://github.com/Ronald1995/vllm/pull/24)（`10836944`） | 树外 `vLLM` 插件（`examples/offline_inference/xarch_zero_mismatch/`）、零 FMA CUDA Triton Ozaki-I 与融合 `FP4-to-Ozaki` 算子及 H20-3e Rollout 守护进程 |

### 快速验证命令

1. **CPU 算子与 Autograd 契约测试（位于 `Ronald1995/vllm-ascend#9`，提交 `a683ab88`；无需 GPU/NPU）：**
   ```bash
   TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/test_xarch_dsv41_ops.py
   # PR #9 实测结果：6 passed, 1 warning in 1.31s
   ```
   验证无 SFU 非线性原语、预打包 Ozaki-I 的 batch 不变性（`B = 6` vs. `B = 1`）、融合 FP4 gate+up 一致性、向量化 `sparse_attn_xarch` 的 Prefill == Decode 一致性、`_CanonicalHeadLogprobAutograd` 的精确比特级前向与 `cos_sim > 0.999` 反向梯度，以及 `_CanonicalLayerAutograd` 的模拟层契约测试（在合成层上验证精确前向一致与非零 LoRA 梯度）。
2. **本地审计产物清单（记录于 `Ronald1995/zero-mismatch-rl#1`，提交 `a645001f`）：**
   - `cases/deepseek-v4.1-flash-xarch-h20-ascend950/manifest.json`：全部 `18 / 18` 项已记录的结果与 checkpoint 产物 SHA-256 摘要均已对照本地运行输出完成核验（包含 Gate 4 的 `8,415`-token 实验）。
   - *可复现性说明*：PR #1 提交了清单文件、案例说明与核心算子/编排代码；原始二进制/JSON rollout 输出与集群专属权重路径保留在本地，若从全新检出环境复现端到端硬件验证或离线重算摘要，需自行提供或配置对应路径。
3. **跨架构算子与端到端脚本（位于 `Ronald1995/zero-mismatch-rl#1`，提交 `a645001f`）：**
   - 算子一致性与 `S = 700` 稀疏注意力检查（在位置 `0`、`50` 与 `699` 校验 Prefill 与 Decode 一致性，并连续运行 32 次单 token 解码调用）：
     ```bash
     python xarch/deepseek_v41/test_fast_ops_2k.py --backend <cuda|npu> --out <output.json>
     ```
   - 端到端两步 DeepSeek-V4.1-Flash GRPO（`B = 32`，`max_new_tokens = 2,048`）：
     在 `4× H20-3e`（`vLLM 0.31.0`）推理采样节点与 `8× 昇腾 950DT`（PyTorch NPU 训练器 + 同机 `vLLM-Ascend` V2 权重宿主）训练节点之间运行 `xarch/deepseek_v41/orchestrate_dsv41_2steps_b32_2k.py`。运行前，需将 DeepSeek-V4.1 的参考实现 `engram.py` 放置于 `xarch/deepseek_v41/ref_inference/engram.py`（提供 `EngramLayout` 与 `NgramHashState`），并按实际环境修改本地 `BASE` 目录与集群路径常量（`H20_CODE`、`H20_WORK`、`H20_CKPT`、`H20_GSM8K`、`N950_CODE`、`N950_WORK`、`N950_CKPT`）。

---

## 附录

### A. 指标定义

- **`bit_diffs`（FP32 对数概率失配数）**：两个阶段之间，采样 token 原始模型对数概率的 IEEE-754 `uint32` 比特模式不相等的样本计数（而非单个不同比特位的总和）。
- **`ppo_kl`**：Gate 4 规范前向训练器（`dsv41_950_trainer.py`）与辅助校验守护进程（`dsv41_950_vllm_trainer_daemon.py`）均采用非负 Schulman 估计量 `mean(exp(Δ) - Δ - 1)`，其中 `Δ = logp_target - logp_rollout`。（已归档的 Gate 3 冒烟运行使用带符号的 `mean(Δ)`，在比特级一致时同样精确等于 `0.0`。）
- **`train_pre_update_ratio_max_abs_err` 与 `train_pre_update_clip_frac`**：在紧邻 `optimizer.step()` 之前，全部采样 token 上 `|exp(train_new_lp - rollout_lp) - 1.0|` 的最大值，以及超出 `clip_eps = 0.2` 裁剪范围的 token 比例。在 Gate 4 的 Step 0 与 Step 1 中，两项指标均精确为 `0.0`。
- **原始模型对数概率 vs. 采样分布**：策略比值与一致性指标均基于温度缩放和 top-p 过滤之前的原始模型对数概率计算。它们衡量的是 GRPO 目标函数所使用的模型分数的数值对齐程度，而非变换后随机采样分布的相等性。

### B. DeepSeek-V4.1-Flash Gate 3（`B = 4`，`max_new_tokens = 16`）汇总

| 训练步 | 回复数 | Token 数 | 活跃权重指纹（更新前 → 更新后） | 对数概率失配数 | 梯度范数 | LoRA B L2 范数 |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| Step 0 | 4 (2 × 2) | 64 | `943da167… → 44e70638…` | **0** | 0.122042 | 0.056212 |
| Step 1 | 4 (2 × 2) | 64 | `44e70638… → e2ef2e15…` | **0** | 0.081187 | 0.087927 |

### C. 引擎集成实践细节（`vLLM` 与 `vLLM-Ascend`）

在 `vLLM`（H20-3e 推理采样）与昇腾 950DT 同机 `vLLM-Ascend` 权重宿主 + PyTorch NPU 训练器上运行 `DeepSeek-V4.1-Flash-1017` 时，有以下四项关键集成实践：

1. **在昇腾侧固定 `ModelRegistry`**：`vllm_ascend` 在引擎初始化期间会触发延迟调用的 `register_model()`，从而覆盖 `ModelRegistry.models["DeepseekV41ForCausalLM"]`。通过包装 `ModelRegistry.register_model` 得以保持 `XArchDeepseekV41ForCausalLM` 注册不被覆盖。
2. **V1 与 V2 对数概率 Hook 差异**：在我们的昇腾 950DT 配置（`VLLM_USE_V2_MODEL_RUNNER=1`）下，`prompt_logprobs` 是在 `vllm_ascend.worker.v2.sample.logprob.compute_token_logprobs` 中计算的，而非 V1 的 `Sampler.compute_logprobs`。同时 patch 两条路径，确保辅助引擎校验始终走规范算子 `log_softmax_xarch`。
3. **基于冻结紧致权重的单卡 LoRA 反向**：将全部 5 个可训练层（`35..39`）、末层 RMSNorm 与 `lm_head` 放置在单张 NPU（`npu:7`）上，通过自定义 `_FrozenFP4Linear` / `_FrozenFP8Linear` autograd 函数（仅为反向保留紧凑的 `uint8` 权重而非 BF16 副本），在重算前克隆缓存的 `inference_mode` 第 34 层激活值，并显式重置 `torch.npu.set_device`，从而避免了反向传播中的跨卡 autograd 死锁与显存溢出（OOM）。
4. **跨卡传输前强制连续化（`.contiguous()`）**：在跨 NPU 执行 `.to(device)` 传输前对切片后的布尔张量（例如第 20 层稀疏索引器的 `candidates`）强制调用 `.contiguous()`，规避了当前昇腾 950DT 软件栈上观察到的传输异常。

---

## 参考资料

- [Zero Mismatch, Simple Async RL: REINFORCE Zero, DeepSeek-V4.1 and Kimi K3.1 (vLLM Blog, Nov 2026)](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl)
- [vllm-project/zero-mismatch-rl](https://github.com/vllm-project/zero-mismatch-rl)
- [vllm-project/vllm](https://github.com/vllm-project/vllm) & [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend)
