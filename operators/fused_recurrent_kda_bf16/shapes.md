# fused_recurrent_kda_bf16 的 shape 从哪来

`shapes.json` 是 vLLM v0.35.0 和 SGLang v1.0.0 在官方 H200 部署下，**decode 这一步**里一个 KDA 层从输入投影的输出到 `o_proj` 的输入之间的全部计算。收录规则：部署取 vLLM recipes 和 SGLang cookbook 给 H200 的推荐，列在 `operators/deployments.toml`；每个部署、每个阶段按估算的每步耗时排序，占比不到 5% 的调用点不收，占比最大的总是收。每个 shape 两个框架都跑，这里写的来源只作说明，报告不显示。

## 这个算子是什么

一次调用 = 一个 KDA 层、一个 decode 步、B 个请求（每个请求 1 个 token、1 个状态槽），顺序做六件事：

1. 宽 4 的因果短卷积更新（对 q、k、v 三段），接 SiLU；卷积状态就地左移；
2. 衰减门 `g = -5 · sigmoid(exp(A_log) · (g_raw + dt_bias))`，逐头逐 K 通道；
3. `beta = sigmoid(b_raw)`；
4. q、k 按头做 L2 归一化（eps 1e-6 在根号内），再给 q 乘 `head_dim^-0.5`；
5. delta rule 递推并就地更新状态：`S *= exp(g)`；`v' = (v − S k) · beta`；`S += v' kᵀ`；`o = S q`；
6. 输出按头做 RMSNorm（eps 1e-5），乘权重，再乘 `sigmoid(onorm_gate)`。

**为什么是整条链，而不是一个 kernel。** 两个引擎切得不一样：vLLM 在 SM90 上永远发三个 kernel（卷积更新 | 递推，含第 2–5 项 | 带门 RMSNorm），SGLang 在条件满足时一个 kernel 做完六项。etude 的规矩是跨厂商只比「框架算子」这一层，一个实现内部调几个 kernel 不管，计的是这一层的总耗时，融合与拆分是实现的自由。

**和 `gated_rms_norm_bf16` / `l2_norm_bf16` 的边界。** vLLM 在 decode 里把带门 RMSNorm 发成单独一个 kernel，那正是 `gated_rms_norm_bf16`；`l2_norm_bf16`同理。decode 这一步它们算在本算子里，不重复收。那两个算子接入时只收它们在本链之外单独出现的调用点（prefill），别把 decode 的再数一遍。

## 收哪些部署

只收**有 decode 步**的部署。六个跑 KDA 的部署里有三个开了投机解码，目标模型每一步跑的是验证步，不是 decode 步（2026-12-12 定，只收 decode）：

| 部署 | 每卡头数 | KDA 层数 | 收不收 | 为什么 |
| --- | --- | --- | --- | --- |
| `glm53flash-vllm` | 8（TP8） | 34 | 收 | 没开投机，decode 步就是一请求一 token |
| `glm53flash-sglang-ht` | 8（TP8） | 34 | 收 | 同上 |
| `kimik3-vllm` | 6（TP16） | 69 | 收 | 同上（`--max-num-seqs 5`，只有 B = 1、4 两档） |
| `glm53flash-sglang-ll` | 8 | 34 | 不收 | EAGLE 6 个草稿 token，目标前向恒为验证步（`python/sglang/srt/speculative/eagle_utils.py:447`） |
| `kimik3-sglang-ll` | 6（TP16） | 69 | 不收 | DSPARK 7 个草稿 token，同上 |
| `kimik3-sglang-ht` | 3（TP32） | 69 | 不收 | 同上 |

验证步归后面的验证算子：它每个请求算好几个 token，还要为回滚保留每个 token 的状态，而两个引擎这件事做法完全不同——GLM 的格子每个草稿 token 写一份完整 fp32 状态快照（每请求每层 6 × 512 KiB，`python/sglang/srt/mem_cache/memory_pool.py:925-940` 分配，`kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py:551-563` 写入），Kimi K3 的两个格子开了 ReplaySSM，快照整个跳过，改写一圈很小的环形缓冲、提交时回放（同上 `:921-925`，注释写明在 K3 上省下约 9 GB），而且它的验证 kernel 根本不碰状态池。同一个算子没法同时要求这两种输出。验证步之后整步一次、跨全部层的提交与回滚 kernel 归 `kda_state_copy_fp32`。

## 几何与状态

两个模型的 `linear_attn_config` 都是 head_dim 128、卷积宽 4、`gate_lower_bound` -5.0；头数 GLM-5.3-Flash 64、Kimi K3 96，按注意力 TP 平分。

| 每卡 | GLM-5.3-Flash（TP8） | Kimi K3（TP16） |
| --- | --- | --- |
| 头数 | 8 | 6 |
| 卷积通道（q\|k\|v 合成一个） | 3072 | 2304 |
| 递推状态（每槽每层） | `[8, 128, 128]` fp32 = 512 KiB | `[6, 128, 128]` fp32 = 384 KiB |
| 卷积状态（每槽每层） | `[3, 3072]` bf16 = 18 KiB | `[3, 2304]` bf16 = 13.5 KiB |

状态布局两个引擎一致：递推状态 `[槽, H, V, K]` fp32、K 连续；卷积状态存的是**卷积前**的输入，最近三个 token。

每次调用读写整份状态，算的 FLOP 却只有几百 K，算术强度 0.84–0.88 FLOP/字节，远低于 H20-3e 的平衡点（31），每个用例都是访存绑定。

## 档位

decode 取 B = 1、4、8、16、32、64（每个注意力副本的请求数），超过部署并发上限的不收：`kimik3-vllm` 的 `--max-num-seqs 5` 只留 1、4；`glm53flash-vllm` 上限 1024、`glm53flash-sglang-ht` 没写上限，两个都到 64。

GLM-5.3-Flash 的两个部署同样是 8 头，所以 6 个 shape 两个部署共用；Kimi K3 另外 2 个。共 **8 个用例**，全部做精度。

## SM90 上走哪些 kernel

| 部署 | decode 这一步每个 KDA 层发起的 kernel | 出处 |
| --- | --- | --- |
| `glm53flash-vllm` | 三个 Triton：`causal_conv1d_update`（第 1 项）→ 融合递推 kernel（第 2–5 项）→ `layer_norm_gated_fwd_kernel`（第 6 项） | `vllm/models/glm5next/common/kda.py:854-869`、`nvidia/ops/third_party/kda/fused_recurrent.py:146-207`、`third_party/flash_linear_attention/ops/kda.py:195-247` |
| `kimik3-vllm` | 也是三个 Triton，但递推用 Kimi K3 自己的：`causal_conv1d_update`（第 1 项）→ `fused_recurrent_kda_packed_decode`（第 2–5 项，直接从打包的卷积输出里读 q、k、v）→ 一次 bf16 拷贝进层的输出缓冲 → `layer_norm_gated_fwd_kernel`（第 6 项）。自带的融合 CUDA kernel 要求本地头数 ∈ {12, 24, 48, 96}，TP16 的 6 头不满足 | `vllm/models/kimi_k3/nvidia/kda.py:180-200`（头数限制）、`:1566-1595`（decode 分支）、`:1612-1619`（拷贝和 norm）；`models/kimi_k3/nvidia/ops/third_party/kda/fused_recurrent.py:582-660` |
| `glm53flash-sglang-ht` | 补齐后的 token 数 < 256 时，JIT CUDA 的 `KdaFusedDecodeKernel` 一个 kernel 做完六项；≥ 256 时退回 Triton 三件套（`causal_conv1d_update` → `fused_recurrent_kda_packed_decode` → `FusedRMSNormGated`） | 上限 `_KDA_FUSED_DECODE_MAX_BLOCKS_SM90 = 2048` ÷ 8 头 = 256（`python/sglang/srt/models/glm5_next.py:149-152, 647-651, 729-735`）；`kernels/ops/attention/kda_fused_decode.py:38-100` |

所以本算子的 6 个 B 档里，SGLang 高吞吐格子在 B ≤ 64 全部走融合 kernel（补齐后仍 < 256）。vLLM 的 FlashInfer 融合 decode 只在 SM100 上走，H20 不走。

被测实现照各自引擎的入口调（`impls/*/*/fused_recurrent_kda_bf16.py`），分派条件跟着引擎走，引擎改了就按改后的测。

## 两个引擎的数学差异

公式完全一致：门控（自然底、下界 -5）、beta、L2 的 eps 1e-6 在根号内、q 缩放在归一化之后、`[H, V, K]` fp32 状态布局、输出 norm 的 eps 1e-5、门用 sigmoid（不是 SiLU）。差别只在取整点和指令选择：

- **vLLM** 在卷积之后把 q、k、v 舍入成 bf16 再进递推，递推输出 `o` 也舍入成 bf16 再进 norm（两处都是跨 kernel 传递）。
- **SGLang 的融合 kernel** 这两处都保持 fp32（在共享内存里），少两次 bf16 舍入；它还用 `__expf` 和 `--use_fast_math`。SGLang 退回的 Triton 链和 vLLM 一样舍入。

所以**同一个 shape 上，SGLang 的融合路径会比 vLLM 的三 kernel 链更接近金标**，两条路径误差不同不代表谁有缺陷，是取整点不同。

判定照统一标准，本算子不设自己的容差，但同精度参考用 `reference.py` 的 `Bench`（`same_precision = "bench"`）：它在上面两处取整点也舍入成 bf16，金标仍由 `Model` 全程 fp64 算。拿不舍入的参考比，三 kernel 的链光凭 kernel 边界的取整就不过（2026-12-12 在 CPU 上用照 vLLM 取整点写的 portable 实现试过，24 组全不过）；拿 `Bench` 比，24 组全过，中间结果留在 fp32 的融合路径也全过。

## 和真实运行的两处简化

1. **状态池只多一个空槽，槽号连续。** 引擎用 `cache_indices` / `state_indices` 从一个大池子里按请求取槽。etude 的池子有 B + 1 个槽，第 i 个请求用 i + 1 号，槽号由 `state_indices` 输入给出；0 号是空槽，因为 vLLM 把 0 号当 null block，递推核见到槽号 ≤ 0 就当填充跳过（SGLang 用 -1 作填充，0 号对它是普通的槽）。空槽调用后必须逐位不变，字节数不算它。读写的字节数和真实服务一样，少的是跨槽随机访问的局部性损失。这是我们自己的取舍，为了可复现；真实服务里槽号随请求生命周期变化，池子也大得多。
2. **一次只算一层。** 真实一步要跑 34 或 69 层，层与层之间状态池不复用缓存；etude 按单次调用计时，每次调用前刷 L2，所以每次调用都从冷 L2 开始，和真实的层间情况一致。

## 不在本算子里的

| 调用 | 归哪个算子 |
| --- | --- |
| 投机解码的验证步（每请求多 token、保留每 token 状态） | 后续的 KDA 验证算子 |
| 验证之后整步一次、跨全部层的提交 / 回滚 kernel，前缀缓存的状态快照 | `kda_state_copy_fp32` |
| prefill 的分块 KDA（FlashKDA 或 Triton chunk 链，分块 64） | `chunk_kda_bf16` |
| prefill 的短卷积（变长，一次算完整段） | `causal_conv1d_bf16` |
| KDA 的输入投影、`o_proj`、`f_b`、`g_b` 这些线性层 | `skinny_gemm_bf16`（decode）、`gemm_bf16`（prefill） |
| 单独出现的门控 cumsum、L2 norm、带门 RMSNorm（prefill 链里） | `kda_gate_cumsum_fp32` / `l2_norm_bf16` / `gated_rms_norm_bf16` |
