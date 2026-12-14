# skinny_gemm_bf16 的 shape 从哪来

`shapes.json` 是 vLLM v0.35.0 和 SGLang v1.0.0 在官方 H200 部署下，decode 这一步**单独发起**的稠密 bf16 GEMM 的并集，再加上 prefill 这一步只对出 logits 的行做的 `lm_head`。只收主要的调用点（见文末）。收录规则：部署取 vLLM recipes 和 SGLang cookbook 给 H200 的推荐，列在 `operators/deployments.toml`；每个部署、每个阶段按估算的每步耗时排序，占比不到 5% 的调用点不收，占比最大的总是收。每个 shape 两个框架都跑，这里写的来源只作说明，报告不显示。

## 收哪些 GEMM

和 `gemm_bf16` 同一个判据，只是换了一步：

- **权重在 checkpoint 里就是 bf16**（`model.safetensors.index.json` 里不带 `weight_scale_inv`、`scale`、`weight_packed` 这类量化张量）。例外同 `gemm_bf16`：GLM-5.3 索引器的 `wk` 在 checkpoint 里是 FP8，两个框架都把它和 bf16 的 `weights_proj` 拼成一个 bf16 GEMM 发起，收在这里。
- **一个矩阵，单独一个 kernel。** 按专家分组的、按头批量的、和别的计算融成一个 kernel 的，都是别的算子。几个权重在加载时拼成一个、作为一次 GEMM 发起的算一次（GLM-5.3-Flash 的 KDA 输入投影、Kimi K3 SGLang 的 MoE 前段）。
- **输出 bf16，或保留 fp32 累加结果**（`init.out_dtype` 写 `fp32`），写法同 `gemm_bf16`：`torch.mm(x, W.T, out_dtype=torch.float32)`。
- **decode 这一步的全部，不按行数截断（2026-12-12 定）。** `gemm_bf16` 只收 prefill 里行数随 T 增长的调用，decode 这一步整个留在这里。开投机解码的验证步、注意力 DP 汇聚后的 `lm_head`，行数可以到几百（最多 512），也收在这里；「skinny」只是名字，不按 M 截断。
- **prefill 里出 logits 的那几行。** prefill 一步只对每个请求最后一个 token 算 `lm_head`，每个请求 1 行（`gemm_bf16` 的 `shapes.md` 已写明归这里）。

## 怎么核实的

调用点、每步调用次数、decode 行数、SM90 上走的 kernel，全部取自为 `gemm_bf16` 做的静态核对：四个模型各一份，逐调用点列出 `decode_rows`、`kernel_decode`、`share_decode` 并附 `file:line`。当时那份核对就同时读了 prefill 和 decode，这次没有重读源码。

能在一台 8 卡 H20 上跑起来的三个 vLLM 部署（DeepSeek-V4.1-Flash、GLM-5.3、GLM-5.3-Flash）另有当时的实跑抓取：假权重（`load_format=dummy`）、关 CUDA graph、decode 取 B = 16，GLM-5.3 只跑前 8 层（`gemm_bf16` 的 `shapes.md`「怎么核实的」）。抓到的 bf16 GEMM 和静态结论逐项一致，有两点要说明：

- 抓取按 kernel 计次，split-K 的 GEMM 一次调用是两个 kernel：DeepSeek-V4.1-Flash 索引器 `weights_proj` 抓到 16 次（静态 3 + 5 = 8 次），GLM-5.3-Flash 的 `wk_weights_proj` 抓到 22 次（静态 11 次），说的是同一件事。
- GLM-5.3-Flash 的 vLLM 抓取里还有 MLA 的 `fused_qkv_a_proj`（2048 × 4096）、`o_proj`（4096 × 2048）、`q_b_proj`（2048 × 1536），实跑占比 8.6%、7.0%、4.7%。它们在 checkpoint 里是 FP8，vLLM 加载时反量化成 bf16 再算，按 `gemm_bf16` 定的判据归 `gemm_w8a16_fp8` 一类，不收（见文末）。

SGLang 的格子没有实跑，理由同 `gemm_bf16`（首次运行的 JIT 编译一个格子就要半小时以上）；Kimi K3 的 TP16 / TP32 放不进一台 8 卡 H20。这些只有静态结论。

两处 SM90 上的分派另外对着固定版本的源码逐行核过（见「SM90 上走哪个 kernel」）。

## 档位

decode 取 B = 1、4、8、16、32、64（每个注意力副本的请求数），超过部署并发上限的不收：Kimi K3 的 vLLM 命令 5 个，只有 1、4；GLM-5.3 SGLang 高吞吐格子每个 DP 副本 32 个；开投机解码的 SGLang 格子 48 个；其余到 64。

一次调用的行数 = 每个请求的行数 × B：

- 普通 decode：1 行。
- 投机解码的验证步：每个请求验证的 token 数。EAGLE 是 SGLang 的 `speculative_num_draft_tokens`，已经含当前 token：GLM-5.3 / GLM-5.3-Flash 低延迟格子 6 行，GLM-5.3 高吞吐格子 2 行。DSPARK 是 7 个草稿 token 加当前 token，Kimi K3 两个格子都是 8 行。MTP 草稿层在 draft-extend 时，`eh_proj` 跟验证步行数相同（6 行或 2 行），`lm_head` 只算出 logits 的行，每个请求 1 行；之后每一次 draft decode，两者都是每个请求 1 行（EAGLE 5 步，最后一步跳出，共 4 次）。
- 注意力 DP 下汇聚后再算的：GLM-5.3 高吞吐格子（DP8）的 `lm_head` 在 8 个副本汇聚后的行上算，验证步 8 × 2 = 16 行、draft-extend 8 行。

prefill 这一步的 `lm_head` 按一个请求算（prefill 的一档对应一个请求），1 行；GLM-5.3 高吞吐格子是 8 个 DP 副本各一个请求汇聚后的 8 行。

## SM90 上走哪个 kernel

两个框架在 SM90 上大多把这些 GEMM 交给 cuBLAS，和 `gemm_bf16` 一样：vLLM 的 `UnquantizedLinearMethod` → `cuda_unquantized_gemm` → `F.linear`（`vllm/model_executor/layers/utils.py:693-708`），通用的 CuTe skinny 计划只登记了 SM100/103/121（`vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py:479-496`）；SGLang 的 `--bf16-gemm-backend auto` 在 SM90 走 `F.linear`（`python/sglang/srt/layers/quantization/unquant.py:489-495`），`lm_head` 走 `torch.matmul(hidden, lm_head.weight.T)`（`python/sglang/srt/layers/logits_processor.py:1389-1461`）。

有两处按形状和行数换 kernel，写在模型代码里，不在通用线性层里：

- **SGLang，DeepSeek-V4.1-Flash 的索引器。** `weights_proj`（32 × 5120）和 `wk`（128 × 512）在 SM90 及以上、行数 1 到 32 时调 JIT 的 `tiny_gemm_bf16`，否则走线性层（`python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py:188-202` 的 `_tiny_gemm_max_m`，`:261-264` 的 `forward_wk`，`:283-288` 的 `head_weights_raw`）。源码注释写明这样做是为了让 decode 的结果和 tiny GEMM 的归约顺序一致（`:250`）。
- **vLLM，Kimi K3。** 模型加载时调 `enable_kimi_k3_low_latency_gemm`（`vllm/models/kimi_k3/nvidia/model.py:1523`），给每个用 `UnquantizedLinearMethod`、本地 `(N, K)` 在 SM90 实测表里的线性层装上 `KimiK3LowLatencyLinearMethod`（`vllm/models/kimi_k3/nvidia/low_latency_gemm.py:1042-1108`）；它按行数查表，有配置就走 CuTe DSL 的 skinny GEMM 或 `dsv3_fused_a_gemm`，否则回到线性层（`:573-646` 表，`:739-760` `_run_plan`，`:952-990`）。本集合里 TP16 部署用到的：`latent.routed_expert_down_proj`（3584 × 7168）行数 1–3、`kda.o_proj`（7168 × 768）行数 1–2 走 CuTe。`latent.routed_expert_up_proj`（7168 × 3584）表里也有，但 runner 直接对原始权重调 `torch.mm`，不经过线性层（`vllm/models/kimi_k3/nvidia/latent_moe_runner.py:250-284`，`torch.mm` 在 `:273`），走 cuBLAS。

被测实现照这两条走：SGLang 的实现直接调 SGLang 自己的 `_tiny_gemm_max_m` 和 `tiny_gemm_bf16`，vLLM 的实现直接用 vLLM 的表和 `KimiK3LowLatencyLinearMethod`，规则跟着引擎走（`impls/nvidia/*/skinny_gemm_bf16.py`）。

SGLang 的 Kimi K3 也登记了一张小 M 表（`_K3_TGV_M_RANGES`，`python/sglang/srt/models/kimi_k3.py:188-193`），但只有 CuTe DSL 的 bf16 GEMM 会查它；这个后端要 `--bf16-gemm-backend cutedsl`，`auto` 只在 SM100 上换成它，在别的卡上指定还会报错（`unquant.py:489-495, 518-538`）。所以在 SM90 上 Kimi K3 SGLang 的这些 GEMM 都走 cuBLAS，静态核对的结论也是这样。

## 调用点

每步调用次数是一个 decode 步里的次数。`calls_per_step` 和来源部署写在每个用例的 `source.deployments` 里。

### DeepSeek-V4.1-Flash

| 调用点 | 权重 N × K | 输出 | 每步 | 部署 | 出处 |
| --- | --- | --- | --- | --- | --- |
| `lm_head` | 32320 × 5120（vLLM TP4）/ 16160 × 5120（SGLang TP8） | bf16 | 1 | 三个 | vLLM `vllm/models/deepseek_v41/nvidia/model.py:1907-1911`；SGLang `python/sglang/srt/models/deepseek_v4.py:4890-4899` |
| 索引器 `weights_proj` | 32 × 5120 | bf16 | 3（第 2、8、14 层）+ 5（第 20–36 层的 replay-tail） | 三个 | vLLM `vllm/models/deepseek_v41/attention.py:1496-1502, 1085-1092`；SGLang `dsv41_sparse.py:238-247, 283-288` |
| 索引器 `wk` | 128 × 512 | bf16 | 3（vLLM）/ 4（SGLang，含第 20 层） | 三个 | vLLM `attention.py:1519-1530, 1601-1622`；SGLang `dsv41_sparse.py:254-264` |
| 压缩器 kv/score 投影（ratio 2） | 1024 × 5120 | fp32 | 3 | 三个 | vLLM `vllm/models/deepseek_v41/compressor.py:314, 325-336`；SGLang `dsv41_sparse.py:171-177` |

### GLM-5.3

| 调用点 | 权重 N × K | 输出 | 每步 | 部署 | 出处 |
| --- | --- | --- | --- | --- | --- |
| 索引器 `wk` + `weights_proj`（拼成一个） | 160 × 6144 | bf16 | 21 | 三个 | vLLM `vllm/models/deepseek_v32/attention.py:86-87, 341-359`、`vllm/model_executor/layers/sparse_attn_indexer.py:1815-1869`；SGLang `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py:157-215` |
| `lm_head`（目标模型） | 19360 × 6144 | bf16 | 1 | 三个 | vLLM `vllm/model_executor/models/deepseek_v2.py:1852-1857`；SGLang `python/sglang/srt/models/deepseek_v2.py:3415-3421`、`logits_processor.py:1389-1461` |
| MTP 草稿层 `eh_proj` | 6144 × 12288 | bf16 | 1（draft-extend）+ 4（draft decode，低延迟格子） | SGLang 两个 | `python/sglang/srt/models/deepseek_nextn.py:103-105, 205-223` |
| MTP 草稿层 `lm_head` | 19360 × 6144 | bf16 | 1（draft-extend）+ 4（draft decode，低延迟格子） | SGLang 两个 | `deepseek_nextn.py:295-301`；`python/sglang/srt/speculative/eagle_worker_v2.py:881-892`（5 步，最后一步跳出：4 次 draft decode） |

### GLM-5.3-Flash

| 调用点 | 权重 N × K | 输出 | 每步 | 部署 | 出处 |
| --- | --- | --- | --- | --- | --- |
| KDA 输入投影 q,k,v,b,f_a,g_a（拼成一个） | 3336 × 4096 | bf16 | 34 | 三个 | vLLM `vllm/models/glm5next/common/kda.py:475-490, 830`；SGLang `python/sglang/srt/models/glm5_next.py:362-392, 425-447` |
| KDA `o_proj` | 4096 × 1024 | bf16 | 34 | 三个 | vLLM `kda.py:530-536, 871` |
| KDA `f_b_proj`、`g_b_proj` | 1024 × 128 | bf16 | 34 + 34 | vLLM | vLLM `kda.py:492-498, 847`、`:518-524, 850` |
| 索引器 `wq_b` | 4096 × 1536 | bf16 | 11 | 三个 | vLLM `vllm/models/glm5next/common/attention.py:269-276, 343` |
| 索引器 `wk`（vLLM 和 `weights_proj` 拼成 160 × 4096） | 160 × 4096 / 128 × 4096 | bf16 | 11 | vLLM / SGLang 高吞吐 | vLLM `attention.py:205-224, 278-284`；SGLang `python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py:216-222, 676, 696` |
| 索引器 `index_kpool_compress_gate`（直接 `F.linear`） | 128 × 4096 | bf16 | 11 | vLLM / SGLang 高吞吐 | vLLM `attention.py:264-267, 393` |
| `lm_head`（目标模型） | 19360 × 4096 | bf16 | 1 | SGLang 两个 | `logits_processor.py:1389-1461` |
| MTP 草稿层 `eh_proj`、`lm_head`（draft decode） | 4096 × 8192、19360 × 4096 | bf16 | 4 + 4 | SGLang 低延迟 | `deepseek_nextn.py:103-105, 295-301`；`eagle_worker_v2.py:881-892` |

### Kimi K3

| 调用点 | 权重 N × K | 输出 | 每步 | 部署 | 出处 |
| --- | --- | --- | --- | --- | --- |
| KDA 输入投影 q,k,v,g + f_a + beta（vLLM，补齐到 3216） | 3216 × 7168 | bf16 | 69 | vLLM | `vllm/models/kimi_k3/nvidia/kda.py:656-667, 974` |
| KDA `f_b_proj` | 768 × 128 | bf16 | 69 | vLLM | `kda.py:668-675, 985` |
| KDA `o_proj` | 7168 × 768 | bf16 | 69 | vLLM | `kda.py:917-923, 1005` |
| 共享专家 `gate_up_proj`、`down_proj` | 768 × 7168、7168 × 384 | bf16 | 92 + 92 | vLLM | `vllm/models/kimi_k3/nvidia/model.py:244-262, 454-476` |
| latent `routed_expert_down_proj` | 3584 × 7168 | bf16 | 92 | vLLM | `model.py:482-490, 589-640` |
| latent `routed_expert_up_proj`（小批量档，整份复制的权重） | 7168 × 3584 | bf16 | 92 | 三个 | vLLM `latent_moe_runner.py:204-228, 250-284`；SGLang `python/sglang/srt/models/kimi_k3.py:798-805, 1787` |
| KDA q,k,v,g（SGLang，按注意力 TP 切列） | 3072 × 7168（TP16）/ 1536 × 7168（TP32） | bf16 | 69 | SGLang 两个 | `kimi_k3.py:1931-1945, 2469-2544` |
| MoE 前段：[共享专家 gate_up \| 路由门 \| latent down] 拼成一个 | 5248 × 7168（TP16）/ 4864 × 7168（TP32） | fp32 | 92 | SGLang 两个 | `kimi_k3.py:833-891, 904-932` |

### prefill 里的 `lm_head`

每个部署的 prefill 一步都只对出 logits 的行算一次 `lm_head`，权重同上表（Kimi K3 是 10240 × 7168（TP16）/ 5120 × 7168（TP32））。在本算子 prefill 这一步的调用点里它是唯一一个，按「占比最大的总是收」规则收进来。

## 合并与命名

同一模型、同一步、行数相同、权重和输出类型都相同的合并成一个用例，`source.deployments` 列出每个来源（例如 DeepSeek-V4.1-Flash 索引器 `weights_proj` 的目标层和 replay-tail 层；GLM-5.3-Flash 的 `f_b_proj` 和 `g_b_proj`）。用例 id 是 `<模型>-<阶段>-<调用点>-t<行数>`，同一调用点有两种宽度时加 `-n<N>`，fp32 输出加 `-fp32`。共 181 个：decode 174 个，prefill 7 个。所有用例都做精度。

## 没收的次要调用点

在一个部署的 decode 这一步里，估算耗时占本算子不到 5% 的调用点不收。占比是静态核对在 B = 16 下的估算（Kimi K3 的 vLLM 命令上限 5，取 B = 5）；单次耗时的估法同 `gemm_bf16`：max(5 µs, 计算量 ÷ 132 TFLOPS, 字节数 ÷ 3.3 TB/s)。decode 的 GEMM 大多落在 5 µs 下限上，占比基本按调用次数分。B 再小时，下限会把几个小调用点抬过 5%（Kimi K3 SGLang 在 B ≤ 4 时的共享专家 `down_proj`、KDA `[f_a | beta]`、`f_b_proj`），这是估算公式的下限造成的，不是算量变大，所以仍按 B = 16 定。没收的：

- DeepSeek-V4.1-Flash：压缩器第 20 层的 ratio 1 投影（512 × 5120，vLLM 2.8%、SGLang 3.8%）；第 20 层 `wk` 的 replay-tail（vLLM 2.8%）。
- GLM-5.3：MTP 草稿层里的索引器（SGLang 0.5–0.6%，只在 draft-extend）。
- GLM-5.3-Flash：vLLM 的 `lm_head`（4.8%）；SGLang 低延迟格子的索引器 `wk` 和 `index_kpool_compress_gate`（各 3.4%）、draft-extend 的 `eh_proj` 和 `lm_head`（各 3.0%）和草稿层索引器（0.3–0.6%）。
- Kimi K3：vLLM 的 MLA 投影（`fused_qkv_a_g_proj` 3.6% / 2.0%、`q_b_proj` 2.0%、`o_proj` 2.0%）、第 0 层稠密 MLP（0.2–0.3%）、`lm_head`（0.7%）；SGLang 的 KDA `[f_a | beta]`、`f_b_proj`、`o_proj`（1.9–4.0%）、MLA 投影（0.6–4.5%）、共享专家 `down_proj`（2.6–2.9%）、`lm_head`（0.4–0.8%）、DSPARK 草稿模型的各投影（0–3.2%）。

只在 prefill 走 MHA 路径时才有的 `kv_b_proj` 在 decode 不出现（0%）。

## 不在本算子里的

| 调用 | 归哪个算子 |
| --- | --- |
| prefill 里行数随 T 增长的 bf16 GEMM | `gemm_bf16` |
| MoE 路由门 GEMM（单独发起的，输出 fp32；SGLang Kimi K3 拼进 MoE 前段的除外） | `moe_router_gemm_bf16` |
| checkpoint 里是 FP8、直接按 FP8 算的线性层（走 DeepGEMM 等） | `skinny_gemm_fp8` 一类 |
| checkpoint 里是 FP8、vLLM 加载时反量化成 bf16 再算的（GLM-5.3-Flash 的 MLA 投影） | `gemm_w8a16_fp8` 一类，判据同 `gemm_bf16` |
| MLA 吸收的 W_UK / W_UV、DeepSeek 分组 `wo_a` 这类按头批量的乘法 | 注意力一类 |
