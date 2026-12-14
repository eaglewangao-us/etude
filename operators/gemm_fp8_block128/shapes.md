# gemm_fp8_block128 的 shape 从哪来

`shapes.json` 是 vLLM v0.35.0 和 SGLang v1.0.0 在官方 H200 部署下**单独发起**的 FP8 块量化稠密 GEMM 的并集，只收主要的调用点（见文末）。收录规则：部署取 vLLM recipes 和 SGLang cookbook 给 H200 的推荐，列在 `operators/deployments.toml`；每个部署、每个阶段按估算的每步耗时排序，占比不到 5% 的调用点不收，占比最大的总是收。每个 shape 每条代码路径都跑，这里写的来源只作说明，报告不显示。

101 个用例，权重形状 16 个：GLM-5.3 九个、GLM-5.3-Flash 七个。

## 收哪些 GEMM

- **权重在 checkpoint 里就是 FP8 e4m3 + 128×128 块 scale**，即 `quantization_config` 里 `fmt: e4m3`、`weight_block_size: [128, 128]`、`activation_scheme: dynamic`，且这一层不在 `modules_to_not_convert` 里。checkpoint 里是 FP8、框架加载时反量化成 bf16 再算的，归 `gemm_w8a16_fp8`（vLLM 对 GLM-5.3-Flash 的 MLA 投影就是这样）。
- **一个矩阵，单独一个 kernel。** 按专家分组的（MoE 路由专家）、按头批量的（MLA 吸收的 W_UK / W_UV）、和别的计算融成一个 kernel 的，都是别的算子。
- **输入是 bf16 激活，激活量化算在算子里。** 两个框架在 SM90 上都是独立的量化 kernel（vLLM `per_token_group_fp8_quant`、SGLang JIT `per_token_group_quant`），不和上游的 RMSNorm、SiLU*mul 融合；这一步每次调用都要付，因此纳入本算子一并计时，也因此算子不收已量化的激活（见 `operator.toml` 的 notes）。
- **只收行数 ≥ 32 的 decode 档和全部 prefill 档。** vLLM 在 M < 32 时把调用交给 FlashInfer 的 `fp8_blockscale_gemm_sm90`（swapAB，激活量化在 kernel 内部，没有独立的量化 kernel），那是另一个算子 `gemv_fp8_small_m`。SGLang 在 SM90 上所有 M 都走 DeepGEMM、没有这个分界，但两个算子要一一配对，所以它的小 M 行数也等 `gemv_fp8_small_m` 接入时和 FP8 侧一起收。

在 H200（SM90）上两个框架的 kernel：

| | vLLM v0.35.0 | SGLang v1.0.0 |
| --- | --- | --- |
| 激活量化 | 独立 kernel，M ≥ 32 才有；scale 是 fp32 但取值被向上取整成 2 的幂（UE8M0，`VLLM_USE_DEEP_GEMM_E8M0` 默认 1 且不看 SM），列主序 (M, K/128) stride (1, M) | 独立 JIT kernel，所有 M；普通 fp32 scale（SM90 上 `DEEPGEMM_SCALE_UE8M0` 为假），列主序、M 补齐到 4 的倍数 |
| 权重 scale | **加载时被重新量化成 2 的幂**（`requant_weight_ue8m0_inplace`，有损，就地改写权重和 scale） | checkpoint 原样的 fp32 块 scale，不改 |
| GEMM | M < 32：FlashInfer `fp8_blockscale_gemm_sm90`；M ≥ 32：DeepGEMM `fp8_gemm_nt` | 所有 M：DeepGEMM `fp8_gemm_nt` |

两边选 kernel 的条件（输出 bf16、激活组 (1,128)、N % 64 == 0、K % 128 == 0）本算子的 16 个权重全都满足，不会掉到 Cutlass / Triton 回退；GLM-5.3 的 q_a+kv_a 合并权重 N = 2624 = 41×64 虽然不是 128 的整数倍（最后一个块是残块、scale 行数 21），也仍然满足。

## 怎么核实的

**只有静态阅读，没有实跑**（2026-12-12）：vLLM tag v0.35.0（`4cc0dd4`）、SGLang tag v1.0.0（`168f85b3`），逐个部署列出调用点、行数公式和 kernel 分流，每条结论都带 `file:line`。GLM-5.3 的 FP8 全量权重放不进一台 8 卡 H20，所以没有像 `gemm_bf16` 那样用 profiler 抓取复核；`gemm_bf16` 的抓取已经印证了同一批部署的行数规则（序列并行分片、注意力 DP、投机解码的验证步和草稿层），这里沿用。

`shapes.json` 由脚本从静态核对记录生成（GLM-5.3 35 个站点，GLM-5.3-Flash 28 个），不手写。

## 档位

prefill 的一档是**一个请求**的 T 个 token，行数是一张卡上一次调用的行数；decode 的一档是每个注意力副本的请求数 B。

| 部署 | prefill T | decode B |
| --- | --- | --- |
| `glm53-vllm`、`glm53flash-vllm` | 8192；调大上限 16384、32768 | 1…64（默认 `max_num_seqs` 1024） |
| `glm53-sglang-ll`、`glm53flash-sglang-ll` | 8192；调大 16384、32768 | 1…32（开投机解码后上限 48） |
| `glm53flash-sglang-ht` | 8192；调大 16384、32768 | 1…64 |
| `glm53-sglang-ht` | 4096（`--chunked-prefill-size 32768` ÷ 注意力 DP 8），不调大 | 1…32（`--max-running-requests 256` ÷ 8） |

行数不等于档位：`glm53-vllm` 的 q_a+kv_a 在 T ≥ 1024 时走残差序列并行，每卡只算 ⌈T/8⌉ 行；SGLang 的投机解码验证步是 6B（ll）或 2B（ht）行。所以同一个权重会在 1024…32768 之间出现多档行数，`glm53-prefill-qkv-a-t4096` 这一个用例同时来自 vLLM 的 T = 32768（分片后 4096 行）和 ht 的 T = 4096。

## 调用点

[N, K] 是一张卡上的权重：N 输出、K 归约。「每步次数」是一次前向里的调用次数。

### GLM-5.3（78 层，75 个 MoE 层 + 3 个稠密层，21 个 full indexer 层）

| 部署 | 调用点 | [N, K] | 每步次数 | prefill 行数 | decode 行数 |
| --- | --- | --- | --- | --- | --- |
| vLLM | q_a + kv_a 合并（`fused_qkv_a_proj`，残块 N） | [2624, 6144] | 78 | ⌈T/8⌉ | B |
| vLLM | `q_b_proj` | [2048, 2048] | 78 | T | B |
| vLLM | indexer `wq_b` | [4096, 2048] | 21 | T | B |
| vLLM | `o_proj` | [6144, 2048] | 78 | T | B |
| vLLM | 共享专家 gate_up / down | [512, 6144] / [6144, 256] | 各 75 | T | B |
| SGLang ll | 同上四个（目标模型，无序列并行） | 同上 | 同上 | T | 6B |
| SGLang ht | q_a + kv_a 合并 | [2624, 6144] | 78 | T（每卡 ≤ 4096） | 2B |
| SGLang ht | `q_b_proj`、`o_proj`（注意力 DP8 下 attn_tp = 1，每卡持全部 64 头） | [16384, 2048] / [6144, 16384] | 各 78 | T | 2B |
| SGLang ht | 共享专家 gate_up / down（DeepEP 下 replicated） | [4096, 6144] / [6144, 2048] | 各 75 | T | 2B |

- **SGLang ll 的共享专家不在本算子里**：GLM-5.3 在 ll 上开了共享专家融合，加载时被改名成第 256 号专家并进 MoE bank，发起的是 MoE 专家 GEMM。这是静态推断（各个禁用条件都不成立），运行日志里的 "Shared experts fusion optimization enabled" 可以复核。ht 用 DeepEP，融合默认关，共享专家是 replicated 的稠密 GEMM。
- vLLM 的 `q_b_proj` 不走序列并行分片（需要 all2all + 专家并行 + DP > 1，本部署都没有），输入是 q_a 之后 all-gather 回来的完整 T 行。

### GLM-5.3-Flash（45 层，42 个 MoE 层 + 3 个稠密层，11 个 MLA 层，34 个 KDA 层）

| 部署 | 调用点 | [N, K] | 每步次数 | prefill 行数 | decode 行数 |
| --- | --- | --- | --- | --- | --- |
| vLLM、SGLang 两档 | 稠密 MLP gate_up / down（层 0-2） | [3072, 4096] / [4096, 1536] | 各 3 | T | B（ll 为 6B） |
| vLLM、SGLang 两档 | 共享专家 gate_up / down（层 3-44） | [512, 4096] / [4096, 256] | 各 42 | T | B（ll 为 6B） |
| SGLang 两档 | MLA q_a + kv_a 合并、`q_b_proj`、`o_proj`（11 个 MLA 层） | [2048, 4096] / [2048, 1536] / [4096, 2048] | 各 11 | T | B（ll 为 6B） |

**vLLM 的 MLA 投影不在本算子里**：checkpoint 里是 FP8，但 vLLM 用 `DequantLinearMethod` 在加载时反量化成 bf16，发起的是 bf16 GEMM，按规则归 `gemm_w8a16_fp8`。KDA 的全部投影和 indexer 在 checkpoint 里就是 bf16（`modules_to_not_convert` 列了），归 `gemm_bf16`。

## 合并与命名

同一模型、同一阶段、同一行数、同一权重形状的调用合成一个 shape，`source.deployments` 逐条列出每个来源：部署、引擎、调用点、档位、路径（`path`：`draft_extend`、`draft_decode`）、每步调用次数、是不是调大 prefill 上限的档。id 是 `<模型>-<阶段>-<调用点>-t<行数>`，一个调用点在两种并行下宽度不同时加 `-n<N>` 或 `-k<K>`（取能区分开的那一维）。一个权重形状被两个调用点共用时（GLM-5.3 的 [6144, 2048] 在 vLLM / ll 是 `o_proj`、在 ht 是共享专家 down），用估算耗时占比大的那个名字，`source` 里两个站点都列。101 个用例都是默认的精度用例。

行数档位不合并：GEMM 的每个输出都是一条长 K 的点积，行数不改变它，但 DeepGEMM 按 M 选 tile、决定是否 swapAB，累加顺序跟着变。

## 没收的次要调用点

按开头的收录规则，在一个部署、一个阶段里估算耗时占本算子不到 5% 的调用点不收。单次耗时按 `max(5 µs, 2MNK ÷ 264 TFLOPS, 字节数 ÷ 3.3 TB/s)` 估算（264 TFLOPS 取 H200 的 FP8 口径，5 µs 为保守的下发下限），再乘每步次数；代表档取 prefill T = 8192（ht 为 4096）、decode B = 16。

| 部署 | 没收的调用点（prefill / decode 占比） |
| --- | --- |
| `glm53-vllm` | 稠密 MLP gate_up（2.7% / 0.8%）、down（1.4% / 0.7%） |
| `glm53-sglang-ll` | 稠密 MLP（2.0% / 1.8%、1.0% / 0.9%）；MTP 草稿层 draft-extend 的四个线性层（≤ 0.6%）；4 遍草稿 decode 的三个线性层（各 0.9%） |
| `glm53-sglang-ht` | indexer `wq_b`（1.1% / 2.1%）、稠密 MLP（2.9% / 2.2%、1.5% / 1.1%）、MTP 草稿层的六个线性层（≤ 0.6%） |
| `glm53flash-vllm` | 稠密 MLP gate_up / down 的 decode（各 3.3%） |
| `glm53flash-sglang-ht` | 稠密 MLP gate_up（prefill 9.3% 收，decode 2.4% 不收）、down（4.6% / 2.4%） |
| `glm53flash-sglang-ll` | 稠密 MLP down（4.4% / 1.9%）、gate_up 的 decode（3.5%）；MTP 草稿层 draft-extend 的五个线性层（0.2%–1.9%）、4 遍草稿 decode 的五个（各 2.6%） |

**被去掉的只是「这个部署这个阶段的这个调用点」，形状仍在集里**：MTP 草稿层的线性层和目标层是同一个 (N, K)；indexer `wq_b` 在 vLLM 和 ll 是主要的；Flash 的稠密 MLP 在 vLLM prefill 占 20% / 10%。**只在次要站点出现过的 (N, K) 只有 GLM-5.3 稠密 MLP 的 [3072, 6144] 和 [6144, 1536]**，三个部署的两个阶段都低于 5%，不收。

decode 的归类对 5 µs 下限很敏感：下限把所有 M ≤ 64 的调用点都压成 5 µs，占比只剩「次数 ÷ 总次数」。换个下限，归类会变；占比列只作取舍依据，不要当实测耗时。

## 不在本算子里的

| 调用 | 归属 / 原因 |
| --- | --- |
| decode 里 M < 32 的调用（vLLM 走 FlashInfer swapAB） | `gemv_fp8_small_m` |
| MoE 路由专家（含 DeepEP 分发的专家 GEMM）、GLM-5.3 在 SGLang ll 上并进 MoE bank 的共享专家 | `moe_grouped_gemm_fp8_block` 一类 |
| 路由门 `mlp.gate`、indexer `weights_proj`、`lm_head`、MTP `eh_proj`、KDA 全部投影、视觉塔 | checkpoint 里是 bf16（`modules_to_not_convert`），归 `gemm_bf16` / `moe_router_gemm_bf16` |
| GLM-5.3 indexer 的 `wk` | checkpoint 里是 FP8，但两个框架加载时反量化、和 bf16 的 `weights_proj` 拼成一个 bf16 GEMM 发起，归 `gemm_bf16` |
| GLM-5.3-Flash 的 MLA 投影（vLLM） | vLLM 加载时反量化成 bf16，归 `gemm_w8a16_fp8` |
| `kv_b_proj` 作为 GEMM | 条件站点：只在这一步所有序列的 kv 长度都 ≤ 2048 时（vLLM 的 DENSE_MHA、SGLang 的 MHA_ONE_SHOT）才整张发起，本算子的 prefill 档按「一个 T 长的序列」算，不触发；decode 恒走吸收 |
| W_UK / W_UV 吸收 bmm | 按头批量的 bmm，`mla_absorb_uk_bmm_bf16` / `..._uv_...` |
| indexer / 稀疏注意力打分（`fp8_mqa_logits` 等） | 注意力、打分算子 |

## 和上游的出入

- **DeepGEMM 和 FlashInfer 的内部看不到。** 两个包都不在被审计的仓库里，具体 kernel 名、tile、是否 swapAB、SM 占用只能实测。两边钉的 DeepGEMM 也不是同一份（vLLM `44cba7d`，SGLang `sgl-deep-gemm==0.2.9`），小 M 的选路可能不同。
- **vLLM 的权重 scale 在加载时被重新量化成 2 的幂**（有损，SM90 上默认就开），FlashInfer 的 M < 32 分支和 DeepGEMM 分支共用这份改写后的权重。本算子的输入不复现这一步：输入是 checkpoint 原样的 fp32 块 scale（SGLang 跑的就是它），vLLM 实现自己做这步、自己背这份误差，精度照同一道判定判。
- **CUDA graph 的行数补齐没有建模。** decode 按捕获尺寸补齐 batch，vLLM 的 M < 32 判断是对补齐后的行数做的，B 落在 32 前后时实际路径可能和表不同。
- **`glm53-sglang-ht` 稠密 MLP 的行数**是跨 DP 副本 gather 之后的，核对时取 G = 8 为设计点；该站点所有档位都低于 5%，不影响收录。
- **激活 scale 的布局两边不同**（vLLM 不补齐、UE8M0 取值；SGLang 补齐到 4 的倍数、普通 fp32），这是实现内部的事，不进算子的输入契约。
