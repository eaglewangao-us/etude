# chunk_kda_bf16 的 shape 从哪来

`shapes.json` 是 vLLM v0.35.0 和 SGLang v1.0.0 在官方 H200 部署下，**prefill 这一步**里一个 KDA 层的分块核心：从短卷积的输出到带门 RMSNorm 的输入之间的计算。收录规则：部署取 vLLM recipes 和 SGLang cookbook 给 H200 的推荐，列在 `operators/deployments.toml`；每个部署、每个阶段按估算的每步耗时排序，占比不到 5% 的调用点不收，占比最大的总是收。每个 shape 两个框架都跑，这里写的来源只作说明，报告不显示。

## 这个算子是什么

一次调用 = 一个 KDA 层、一个 prefill 步、N 条序列拼成的 T 个 token。每条序列从状态池里自己的槽读初始状态，算完把末态写回去。中间做四件事：

1. 衰减门 `g = -5 · sigmoid(exp(A_log) · (g_raw + dt_bias))`，逐头逐 K 通道；
2. `beta = sigmoid(b_raw)`；
3. q、k 按头做 L2 归一化（eps 1e-6 在根号内），q 再乘 `head_dim^-0.5`；
4. 分块的 delta rule：逐 token 的递推（`S *= exp(g)`；`v' = (v − S k) · beta`；`S += v' kᵀ`；`o = S q`）改写成按块算，块内用矩阵乘，块间顺序传状态。

**边界取两个引擎各自的一次分块 KDA 调用。** vLLM 是 FlashKDA 的一次 `fwd`，前后各一个取初态、写末态的小核；SGLang 是一次 `chunk_kda(...)`，里面 L2 归一化、门控 cumsum、块内、块间、输出共六七个 kernel。两边吃的都是卷积之后的 q、k、v 和原始的 g、beta，吐的都是 norm 之前的输出和末态，所以这一层能对齐。跨厂商只比「框架算子」这一层，内部调几个 kernel 不管，计这一层的总耗时。

**和相邻算子的边界。** prefill 的短卷积（变长，整段一次算完）归 `causal_conv1d_bf16`，输出的带门 RMSNorm 归 `gated_rms_norm_bf16`，这两项在 `fused_recurrent_kda_bf16` 的 shapes.md 里已经这样划过。decode 步的 KDA 归 `fused_recurrent_kda_bf16`。

## 收哪些部署

六个跑 KDA 的部署都有 prefill 步，全收：

| 部署 | 每卡头数 | KDA 层数 | 每步 prefill 上限 | 调大上限 |
| --- | --- | --- | --- | --- |
| `glm53flash-vllm` | 8（TP8） | 34 | 8192 | 16384、32768 |
| `glm53flash-sglang-ll` | 8（TP8） | 34 | 8192 | 16384、32768 |
| `glm53flash-sglang-ht` | 8（TP8） | 34 | 8192 | 16384、32768 |
| `kimik3-vllm` | 6（TP16） | 69 | 4096（`--max-num-batched-tokens 4096`） | 不调大 |
| `kimik3-sglang-ll` | 6（TP16） | 69 | 8192 | 16384、32768 |
| `kimik3-sglang-ht` | 3（TP32） | 69 | 8192 | 16384、32768 |

投机解码只影响 decode 那一步，prefill 一样。

## 几何与状态

两个模型的 `linear_attn_config` 都是 head_dim 128、`gate_lower_bound` -5.0；头数 GLM-5.3-Flash 64、Kimi K3 96，按注意力 TP 平分。递推状态 `[槽, H, V, K]` fp32、K 连续，两个引擎一致；每条序列一个槽，每槽每层 H × 64 KiB（8 头 512 KiB）。

## 档位

prefill 的一档是这一步的 token 预算（和 `rms_norm_bf16/shapes.md` 的数法一样）：8192，允许调大的部署再加 16384、32768；`kimik3-vllm` 只有 4096。每档是**一个请求**的 T 个 token，从池里的状态续算（长 prompt 分块 prefill 的后续块就是这样；新请求只是初态为零）。

**另加一种序列组成。** 分块 delta rule 一条序列里的块只能一个接一个算，只在「序列数 × 头数」上并行，所以同样 T 个 token，拆成几条序列耗时差得多：FlashKDA 的块间 kernel 一个 CTA 管一条序列的一个头（V 劈开时两个），GLM-5.3-Flash 单序列只有 16 个 CTA（FlashKDA `csrc/smxx/fwd_launch.cu:202-277`）。所以每个几何的 8192 档再收一个 8 条 1024 的变长用例，取自 vLLM 的 FlashKDA 自己在 H20 上的 benchmark（`BENCHMARK_H20.md`，「Varlen, seq_lens = 1024 x 8」）。

| 几何 | 用例（T，序列数） |
| --- | --- |
| GLM-5.3-Flash，8 头 | 8192×1、8192 = 8×1024、16384×1、32768×1 |
| Kimi K3，6 头 | 4096×1、8192×1、8192 = 8×1024、16384×1、32768×1 |
| Kimi K3，3 头 | 8192×1、8192 = 8×1024、16384×1、32768×1 |

共 **13 个用例**，全部做精度（CPU 上 32768 个 token 的金标几秒算完）。

**工作量按块长 64 的分块算法计**：张量核的 FLOP 数五个矩阵乘和块内打分、三角求逆，三角形的只计三角；FP32 的 FLOP 数算门控、归一化、衰减因子和块间状态的衰减。每 token 每头约 141 kFLOP 张量核、3 kFLOP FP32，搬一个字节约 102–112 FLOP：高于 H20-3e 的平衡点（31）。主导资源记张量核，是按参照卡 H20-3e 记的；报告按每个用例在每张卡上实测的瓶颈判定，不照这一栏。FlashKDA 用块长 16，实际做的矩阵乘比这少；跨厂商比的是同一个工作量，记法两边一样。

## SM90 上走哪些 kernel

| 部署 | prefill 这一步每个 KDA 层发起的 kernel（本算子内） | 出处 |
| --- | --- | --- |
| `glm53flash-vllm` | Triton `gather_initial_states`（按槽取初态）→ FlashKDA：主机端 beta 转置拷贝 + K1（门控、beta、L2、块内）+ K2（块间状态、输出）→ Triton `scatter_states`（末态写回） | `vllm/models/glm5next/common/kda.py:1344-1407, 688-757`；FlashKDA a32181e（`cmake/external_projects/flashkda.cmake` 固定） |
| `kimik3-vllm` | 同上，末态写回改用 PyTorch `index_put_` | `vllm/models/kimi_k3/nvidia/kda.py:1388-1459, 1562-1564, 399-442` |
| `glm53flash-sglang-*`、`kimik3-sglang-*` | `TritonKDAKernel.extend` → `chunk_kda`：q、k 各一次 `contiguous` 拷贝（后端交来的是打包卷积输出的视图）→ `l2norm_fwd` ×2 → 门控 + 块内 cumsum + beta（一个核）→ 块内求解（`chunk_kda_fwd_intra`，块数 × 头数 ≤ 256 才融合成一个核，这里的用例都不融合）→ 块间状态（`chunk_gated_delta_rule_fwd_h`，末态直接写回池）→ 输出（`chunk_gla_fwd_o_gk`） | `python/sglang/srt/layers/attention/linear/kda_backend.py:1182-1250`；`kernels/kda_triton.py:226-282`；`python/sglang/kernels/ops/attention/fla/kda.py:1044-1211`（拷贝在 `:1196-1198`） |

vLLM 选 FlashKDA 的条件是计算能力主版本 ∈ {9, 10, 12}、head_dim 128、bf16、`lower_bound` 非空（`glm5next/common/kda.py:160-200`），两个部署的命令都没改 `kda_prefill_backend`。SGLang 在 SM90 上的 prefill 后端是 triton，FlashInfer 只在 SM100/103 默认（`kda_backend.py:78-100`），FlashKDA 要显式打开。

**SGLang 的 CUDA graph。** KDA 模型的 prefill 默认不进 SGLang 的 breakable CUDA graph，唯独 GLM-5.3-Flash 例外（`python/sglang/srt/arg_groups/cuda_graph_hook.py:183-192`，注释写明它验证过）。所以 GLM-5.3-Flash 在 8192 个 token 以内的 prefill 默认在图里重放：token 数补到捕获的尺寸、序列数补到 128，补出来的空序列在核里直接返回；16384、32768 超过图的上限，走 eager。Kimi K3 的 prefill 一律 eager。核和算术两条路一样，etude 按 eager 调，用例的尺寸就是实际尺寸（8192 本身就是一个捕获尺寸，不用补）。

**decode 行混不混进来。** vLLM 在含 prefill 的一步里，把运行中请求的 decode 行也当 1 token 的序列送进这条链（SM90 上没有剥离 decode 行的融合路径，整批非投机行一起做卷积、取初态、FlashKDA、写回：`vllm/models/glm5next/common/kda.py:1237-1247, 1344-1407`）；SGLang 的调度器有新的 prefill 批就先跑它，否则才跑 decode（`python/sglang/srt/managers/scheduler.py:4421-4426`），只有 `--enable-mixed-chunk` 才混，它默认关（`python/sglang/srt/arg_groups/fields/schedule.py:218-221`），四个部署都没开。本算子的用例只有 prefill 序列。

被测实现照各自引擎的入口调（`impls/*/*/chunk_kda_bf16.py`），分派条件跟着引擎走，引擎改了就按改后的测。

## 两个引擎的数学差异和精度

公式一致：门控（下界 -5）、beta、L2 的 eps 1e-6 在根号内、q 缩放在归一化之后、`[H, V, K]` fp32 状态。差别在算法的切法和取整点：

- **SGLang（FLA 的 Triton 链）**：块长 64，门控在块内累加后换到以 2 为底；矩阵乘吃 bf16 操作数、fp32 累加，块间状态在 kernel 里是 fp32。
- **vLLM（FlashKDA）**：块长 16，门控也在以 2 为底的域；块内大量逐元素运算按 bf16 一步步舍入；**块间状态进 kernel 时先舍入成 bf16，写回池的末态也只剩 bf16 精度**（FlashKDA `csrc/smxx/fwd_kernel2.cuh:337-373, 962-994`；作者的 Torch 参考写得更直白：「The kernel narrows an fp32 initial state to bf16 on load」，`tests/torch_ref.py:181-183, 247-252`）。vLLM 在含 prefill 的混合步里把 decode 行也当 1 token 的序列送进这条链，所以每个在跑请求的 fp32 状态每个混合步、每层都被截成 bf16 一次。

判定照统一标准，本算子不设自己的容差，同精度参考用 `reference.py` 的 `Bench`（`same_precision = "bench"`）：它就是块长 64 的分块算法，把矩阵乘的操作数舍入成 bf16（包括块内 16 个 token 的子块之间那部分打分：照 FLA 的块内核，用按子块首个 token 分解过的衰减因子乘上 q、k 再做矩阵乘），累加和块间状态留在 fp32；金标仍由 `Model` 全程 fp64 算（fp64 下分块形式就是精确解，`tests/test_kda.py` 拿它和逐 token 递推对过）。

为什么不用逐 token 的 fp32 递推当同精度参考：分块实现单凭矩阵乘的 bf16 操作数就离它太远。2026-12-12 在 H20 上量过（T = 2048、8192，单序列，8 头）：SGLang 的 `chunk_kda` 对它全不过，小值区错误数是它的上千倍；对 `Bench` 全过，误差和 `Bench` 自己几乎重合（对金标 rel_l2 都在 4e-3 左右）。全部 13 个用例 × 3 种分布在 H20 上跑下来（同日），SGLang 对 `Bench` 39 组过 37 组，没过的两组是两个 8×1024 变长用例的 basic 分布，抵消区各有十几个、几个元素超限（13 对 `Bench` 的 3，5 对 1，上限 2 倍），正常区和小值区都过；portable PyTorch 39 组全过。社区的做法是对 fp32 递推卡相对 RMSE：FlashKDA 自己的测试对 FLA 的递推用 `assert_close(..., 0.005)`，末态只告警（`tests/test_fwd.py:365-367`）。

为什么不像 `gemm_bf16`、`skinny_gemm_bf16` 那样改用基线尺子（`same_precision = "baseline"`）：那两个算子改用尺子，是因为 CPU 参考系统性地跟不上张量核（cuBLAS 抵消区错误数是参考的约 40 倍）。这里不是。同一批 H20 记录里 o 的抵消区错误数，SGLang 对 `Bench`（`Bench` 按 SGLang 输出的三区数）：

| 分布 | 13 个用例的错误数（SGLang 对 `Bench`） |
| --- | --- |
| boundary | 每格几万到二十万，SGLang 是 `Bench` 的 1.02–1.03 倍 |
| outlier | 每格几百到一万，0.96–1.17 倍 |
| basic | 13 对 3、11 对 21、7 对 6、5 对 1、1 对 3、1 对 2、1 对 0、0 对 1 两格、0 对 0 四格 |

错误数多的两档 CPU 参考跟得很紧；basic 这一档只有个位数，两边互有高低，没过的两组就落在这里。拿 SGLang 录尺子重判同一批记录（尺子模式只用各输出自己的三区统计，记录里都有，可以精确重算）：SGLang 39 组全过（录尺子的实现按定义全过），FlashKDA 仍是 18 组、一个用例都不合格（boundary 13 组全不过，抵消区是尺子的 2.12–2.76 倍），portable PyTorch 却从 39 组降到 35 组（抵消区 25 对 11，末态正常区 MARE 是尺子的 5.3 和 39.7 倍）。个位数计数的起伏没有消失，只是从录尺子的实现转到了别的实现头上，所以维持 `Bench`，SGLang 那两组照实记「不过」。

FlashKDA 对 `Bench` 不过（同一次测量：o 的小值区错误数是 `Bench` 的 3.2–3.3 倍，上限 2；末态正常区 MERE 是 1.65–1.83 倍，上限 1.5；全部用例跑下来 39 组过 18 组），原因就是上面那条：它把块间状态舍入成了 bf16。`fused_recurrent_kda_bf16` 的 `Bench` 也是这条线——在 kernel 边界按工作精度交接的放行，把状态本身舍入成工作精度的不放行。所以 vLLM 这一路判「不过」是如实的结论，不计入跨卡比较。

## 和真实运行的简化

1. **状态池只多一个空槽，槽号连续。** 池子有 N + 1 个槽，第 i 条序列用 i + 1 号，0 号是 vLLM 的空槽，调用后必须逐位不变，字节数不算它。真实服务里池子大得多、槽号随请求变化。
2. **序列等长。** 变长用例是 8 条 1024，没有长短混排；FlashKDA 的 benchmark 另有一组不等长的（`[1300, 547, 2048, 963, 271, 3063]`），这里没收。
3. **不含前缀缓存的状态快照。** 前缀缓存开着时，有的步要把块边界上的状态另存一份：vLLM 的 FlashKDA 用带检查点的实例，再多一个导出核；SGLang 让块间状态核顺手写一份 `track_state` 快照，前后再加几次拷贝。静态读下来 SGLang 的四个部署默认都开着这种追踪（GLM-5.3-Flash 由模型覆盖钉成 `extra_buffer_lazy`，`python/sglang/srt/arg_groups/model_overrides/glm5_next.py:16-32`；Kimi K3 低延迟解析到 `extra_buffer`，`python/sglang/srt/arg_groups/overrides.py:468-500`；高吞吐命令显式给 `extra_buffer_lazy`）。哪一步要快照取决于请求，量不大（每个被追踪的序列每层多写一份状态），不在本算子里。
4. **一次只算一层。** 真实一步要跑 34 或 69 层；etude 按单次调用计时，每次调用前刷 L2。

## 不在本算子里的

| 调用 | 归哪个算子 |
| --- | --- |
| prefill 的短卷积（变长，整段一次算完，读写卷积状态池） | `causal_conv1d_bf16` |
| 输出的带门 RMSNorm | `gated_rms_norm_bf16` |
| decode 步的 KDA（含混合步里 vLLM 送进本链的 decode 行，它们在 decode 步之外另算） | `fused_recurrent_kda_bf16` |
| 前缀缓存的状态检查点导出 | `kda_state_copy_fp32` |
| KDA 的输入投影、`f_b`、`g_b`、`o_proj` | `gemm_bf16`（prefill） |
