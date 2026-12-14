# gemm_bf16 的 shape 从哪来

`shapes.json` 是 vLLM v0.35.0 和 SGLang v1.0.0 在官方 H200 部署下，prefill 这一步**单独发起**的稠密 bf16 GEMM 的并集，只收主要的调用点（见文末）。收录规则：部署取 vLLM recipes 和 SGLang cookbook 给 H200 的推荐，列在 `operators/deployments.toml`；每个部署、每个阶段按估算的每步耗时排序，占比不到 5% 的调用点不收，占比最大的总是收。每个 shape 两个框架都跑，这里写的来源只作说明，报告不显示。

## 收哪些 GEMM

- **权重在 checkpoint 里就是 bf16。** 判据是 `model.safetensors.index.json`：权重张量不带 `weight_scale_inv`、`scale`、`weight_packed` 这类量化张量。checkpoint 里是 FP8、由框架加载时反量化成 bf16 再算的（vLLM 对 DeepSeek-V4.1-Flash 的 MXFP8 稠密层、对 GLM-5.3-Flash 的 MLA 投影就是这样），归 `gemm_w8a16_fp8` 一类。唯一的例外是 GLM-5.3 索引器的 `wk`：checkpoint 里是 FP8，但两个框架都把它和 bf16 的 `weights_proj` 拼成一个 bf16 权重，作为一个 bf16 GEMM 发起（vLLM `vllm/model_executor/layers/sparse_attn_indexer.py:1815-1890`，注释写明「the BF16 linear that runs both as one GEMM」；SGLang `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py:157-215`），所以收在这里。
- **一个矩阵，单独一个 kernel。** 按专家分组的、按头批量的（MLA 吸收的 W_UK / W_UV、DeepSeek 的分组 `wo_a`）、和别的计算融成一个 kernel 的，都是别的算子。
- **输出 bf16，或保留 fp32 累加结果。** 两个框架里 fp32 输出的写法都是 `torch.mm(x, W.T, out_dtype=torch.float32)`（vLLM `vllm/models/deepseek_v4/compressor.py:254-259`；SGLang `python/sglang/kernels/ops/gemm/bf16_fp32.py:106-108`、`python/sglang/srt/models/kimi_k3.py:296-303`），用例的 `init.out_dtype` 写 `fp32`。
- **只收 prefill 里行数随 T 增长的。** decode 这一步的 GEMM 行数小、走的 kernel 不同，归 `skinny_gemm_bf16`；prefill 里只对出 logits 的那一行做的 `lm_head`（每个请求 1 行，是 GEMV，受显存带宽限制）也归它。

在 H200（SM90）上两个框架都把这些 GEMM 交给 cuBLAS：vLLM 的 `UnquantizedLinearMethod` 走 `cuda_unquantized_gemm` → `F.linear`（`vllm/model_executor/layers/utils.py:693-708`），CuTe 的 skinny 计划只登记了 SM100/103/121（`vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py:479-496`）；SGLang 的 `--bf16-gemm-backend auto` 只在 SM100 换成 cutedsl，其余走 `F.linear`（`python/sglang/srt/layers/quantization/unquant.py:489-495`）。

## 怎么核实的

两条路互相印证（2026-12-11）：

1. **静态阅读**两个框架的源码（vLLM tag v0.35.0 = `4cc0dd4`，SGLang tag v1.0.0 = `168f85b3`，与 H20 上镜像记录的构建提交一致），逐个部署列出调用点。
2. **在 H20 上实际跑**放得进一台 8 卡 H20 的部署：假权重（`load_format=dummy`）、不加载 tokenizer、关 CUDA graph，用 torch profiler 记下一步 prefill 里每次调用的模块路径、shape、dtype、kernel 和耗时。H20 和 H200 同是 SM90，两个框架按 SM 版本选 kernel，走的路径相同。GLM-5.3 的 FP8 全量权重放不进 8 张 H20，只跑前 8 层（三种层类型都在里面），调用次数按层类型换算回 78 层。

| 部署 | 核实方式 | 结果 |
| --- | --- | --- |
| `dsv41flash-vllm` | 静态 + 实跑 | 一致；实测占比压缩器 74%、层 20 压缩器 13% |
| `glm53-vllm` | 静态 + 实跑（8 层） | 一致；索引器行数确为 T ÷ 8 |
| `glm53flash-vllm` | 静态 + 实跑 | 一致；实测占比 66% / 20% / 10% |
| SGLang 的 DS、GLM-5.3、GLM-5.3-Flash 格子 | 只有静态 | 没有实跑：SGLang 首次运行的 JIT 编译（MoE、注意力 kernel）一个格子就要半小时以上，三个 vLLM 部署已和静态结论逐项一致 |
| `kimik3-*` | 只有静态 | TP16 / TP32 放不进一台 8 卡 H20 |

实测占比只在本算子收的调用点之间算。

## 档位

prefill 的一档是**一个请求**的 T 个 token；行数是一张卡上一次调用的行数。

| 部署 | prefill T |
| --- | --- |
| DS、GLM-5.3、GLM-5.3-Flash 的 vLLM 和 SGLang 低延迟格子，GLM-5.3-Flash、DS 的高吞吐格子，Kimi K3 的 SGLang 格子 | 8192；调大上限 16384、32768 |
| `kimik3-vllm` | 4096（`--max-num-batched-tokens 4096`），不调大 |
| `glm53-sglang-ht` | 4096（32768 ÷ 注意力 DP 8），不调大 |

## 调用点

[N, K] 是一张卡上的权重：N 输出、K 归约。「每步次数」是一次 prefill 前向里的调用次数。

### DeepSeek-V4.1-Flash

| 部署 | 调用点 | [N, K] | 输出 | 行数 | 每步次数 | 上游位置 |
| --- | --- | --- | --- | --- | --- | --- |
| vLLM、SGLang 两档 | 压缩器 kv / score 投影（ratio 2，层 2、8、14） | [1024, 5120] | fp32 | T | 3 | vLLM `vllm/models/deepseek_v41/compressor.py:314,325-336`；SGLang `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py:143-160` |
| vLLM | 层 20 的 ratio-1 压缩器，`write_kv` 对全部行的那一遍 | [512, 5120] | fp32 | T | 1 | 同上 |
| SGLang 两档 | 层 20 的 ratio-1 压缩器 | [512, 5120] | bf16 | T | 1 | `dsv41_sparse.py:153-157`（普通 `nn.Linear`） |

层 20 的压缩器两个框架输出 dtype 不同，所以是两个 shape。

### GLM-5.3

| 部署 | 调用点 | [N, K] | 行数 | 每步次数 | 上游位置 |
| --- | --- | --- | --- | --- | --- |
| vLLM | 索引器 `wk` + `weights_proj` 拼成的 GEMM（21 个 full 索引器层） | [160, 6144] | ⌈T ÷ 8⌉（T ≥ 1024 时残差序列并行，每卡只算自己那一片） | 21 | `vllm/models/deepseek_v32/attention.py:86-87,341-343`；切分 `vllm/models/deepseek_v32/nvidia/model.py:270-276` |
| SGLang 两档 | 同一个索引器 GEMM | [160, 6144] | T | 21 | `python/sglang/srt/models/deepseek_v2.py:2173-2180`；`python/sglang/srt/layers/attention/dsa/dsa_indexer.py:411-417` |
| SGLang 两档 | MTP 草稿层的 `eh_proj`（draft-extend 那一遍） | [6144, 12288] | T | 1 | `python/sglang/srt/models/deepseek_nextn.py:103-105,205-223` |

### GLM-5.3-Flash

三个部署（vLLM、SGLang 两档）相同：

| 调用点 | [N, K] | 行数 | 每步次数 | 上游位置 |
| --- | --- | --- | --- | --- |
| KDA 合并输入投影（q、k、v、b、f_a、g_a；f_a、g_a 每卡复制） | [3336, 4096] | T | 34 | vLLM `vllm/models/glm5next/common/kda.py:475-490,830`；SGLang `python/sglang/srt/models/glm5_next.py:425-447` |
| KDA `o_proj` | [4096, 1024] | T | 34 | vLLM `kda.py:530-536,871`；SGLang `glm5_next.py:572-580,752-754` |
| 索引器 `wq_b`（11 个 MLA 层） | [4096, 1536] | T | 11 | vLLM `vllm/models/glm5next/common/attention.py:269-276,343`；SGLang `python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py:208-214` |

### Kimi K3

| 部署 | 调用点 | [N, K] | 输出 | 行数 | 每步次数 | 上游位置 |
| --- | --- | --- | --- | --- | --- | --- |
| vLLM（TP16） | latent 下投影（routed expert 的 7168 → 3584，每卡复制） | [3584, 7168] | bf16 | T | 92 | `vllm/models/kimi_k3/nvidia/model.py:482-490,637` |
| vLLM | KDA 合并输入投影 `in_proj_qkvgfab` | [3216, 7168] | bf16 | T | 69 | `vllm/models/kimi_k3/nvidia/kda.py:656-667,974` |
| vLLM | 共享专家 `gate_up_proj` | [768, 7168] | bf16 | T | 92 | `vllm/models/kimi_k3/nvidia/model.py:454-476` |
| vLLM | MLA 合并 `fused_qkv_a_g_proj`（行数 ≥ 512 时才整张发起） | [2880, 7168] | bf16 | T | 24 | `vllm/models/kimi_k3/nvidia/mla.py:226-241,563,587` |
| vLLM | KDA `o_proj` | [7168, 768] | bf16 | T | 69 | `vllm/models/kimi_k3/nvidia/kda.py:917-923,1005` |
| SGLang 低延迟（TP16） / 高吞吐（TP32） | MoE 前端：共享专家 gate_up、路由门 896 行、latent 下投影拼成一张权重 | [5248, 7168] / [4864, 7168] | fp32 | T | 92 | `python/sglang/srt/models/kimi_k3.py:833-891,904-932`；`:296-303` |
| SGLang 两档 | latent 上投影（3584 → 7168，每卡复制） | [7168, 3584] | bf16 | T | 92 | `kimi_k3.py:798-805,1787` |
| SGLang 两档 | KDA 合并 `fused_qkvg_proj` | [3072, 7168] / [1536, 7168] | bf16 | T | 69 | `kimi_k3.py:1931-1945,2469-2544` |

Kimi K3 的 latent 上、下投影和共享专家，在 checkpoint 里只有 `.weight`、没有量化张量，是 bf16（`block_sparse_moe.routed_expert_{up,down}_proj.weight`）。SGLang 的 MoE 前端里有 896 行是路由门，路由门本是 `moe_router_gemm_bf16`；这里按 SGLang 实际发起的那一个 GEMM 收（`SGLANG_K3_FUSED_FRONT` 默认开，`python/sglang/srt/environ.py:2567`）。

## 合并与命名

同一模型、同一行数、同一权重形状、同一输出 dtype 的调用合成一个 shape，`source.deployments` 逐条列出每个来源：部署、调用点、档位、路径（`path`：draft、sp_shard、replay_write_kv）、每步调用次数、是不是调大 prefill 上限的档。id 是 `<模型>-prefill-<调用点>-t<行数>`，同一调用点在两种并行下宽度不同时加 `-n<N>`，fp32 输出加 `-fp32`。48 个用例都是默认的精度用例（`precision: true`）。GEMM 的每个输出都是一条长 K 的点积，行数不改变它；但 cuBLAS 按行数选 kernel（分块大小、拆不拆 K），累加顺序跟着变，只测最少和最多行数的两档会漏掉中间档走的 kernel。成本实测下来不高：H20-3e 上 8 卡并行，48 个用例每个实现约 2.4 分钟，只测 20 个约 1.5 分钟。行数最多的用例在 CPU 上算 fp64 金标要 18 GB 左右内存，8 卡并行时峰值可能上百 GB，内存小的测试机用 `--devices` 少开几张卡。

## 没收的次要调用点

按开头的收录规则：在一个部署的 prefill 这一步里，估算耗时占本算子不到 5% 的调用点不收。单次耗时按 max(5 µs, 计算量 ÷ 132 TFLOPS, 字节数 ÷ 3.3 TB/s) 估算（132 TFLOPS 是 H20-3e 上实测的 bf16 GEMM 峰值，5 µs 为保守的下发下限）；实跑过的部署用实测耗时，结论相同。括号里的占比是把 `lm_head` 算在分母里的原估算；`lm_head` 归 `skinny_gemm_bf16` 后，各项略升，没有哪一项因此超过 5%。

| 部署 | 没收的调用点（估算占比） |
| --- | --- |
| `dsv41flash-vllm` | 索引器 `weights_proj`（层 2、8、14 为 3.0%，层 20 以后的尾部 1.0%）、`wk`（1.0%）、层 20 压缩器的尾部一遍（0.2%） |
| `dsv41flash-sglang-*` | 索引器 `weights_proj`（3.1%、尾部 1.0%）、`wk`（1.3%） |
| `glm53-sglang-ll` | 草稿层的索引器 GEMM（1.0%） |
| `glm53-sglang-ht` | 草稿层的索引器 GEMM（1.0%） |
| `glm53flash-vllm` | 索引器 `wk_weights_proj`（1.0%）、`index_kpool_compress_gate`（0.8%）、KDA `f_b_proj` / `g_b_proj`（各 0.6%） |
| `glm53flash-sglang-*` | 索引器 `wk`、`index_kpool_compress_gate`（各 0.8%）；低延迟格子另有草稿层的 `eh_proj`（4.6%）和草稿层索引器（< 1%） |
| `kimik3-vllm` | 共享专家 `down_proj`（4.2%）、latent 上投影的分片 `addmm_`（2.5%）、MLA `o_proj`（2.2%）及更小的 |
| `kimik3-sglang-ll` | KDA `o_proj`（4.2%）、MLA `fused_qkv_a_proj_with_mqa`（4.0%）、DSPARK 草稿的 `fc`（2.8%）、共享专家 `down_proj`（2.8%）及更小的 |
| `kimik3-sglang-ht` | MLA `fused_qkv_a_proj_with_mqa`（4.8%）、DSPARK 草稿的 `fc`（3.4%）、KDA `o_proj`（2.5%）及更小的 |

## 不在本算子里的

| 调用 | 归属 |
| --- | --- |
| MoE 路由门（单独发起时） | `moe_router_gemm_bf16` |
| prefill 里只算出 logits 那一行的 `lm_head`（`glm53-vllm` 占本算子估算的 18%） | `skinny_gemm_bf16`：M = 1 的 GEMV，和这里 M ≥ 1024 的算力受限 GEMM 不是一类 |
| MLA 吸收的 W_UK / W_UV bmm、按头批量的 bmm | `mla_absorb_uk_bmm_bf16` / `mla_absorb_uv_bmm_bf16` |
| DeepSeek 的分组 `wo_a` | `grouped_o_proj_dsv41flash_bf16` |
| checkpoint 里是 FP8、由框架反量化成 bf16 再算的稠密层 | `gemm_w8a16_fp8` 一类 |
| SGLang 把 GLM-5.3-Flash KDA 的 `f_b`、`g_b` 合成一次 `torch.bmm` | 按头批量，不在这里 |
| GLM-5.3-Flash 索引器头权重的 fp32 输入 GEMM | 输入不是 bf16 |
| GLM-5.3-Flash MLA 的 `kv_b_proj` | 只在这一步所有请求的 kv 长度都 ≤ 2048 时才做 GEMM，8192 起的档位不走 |
| 视觉塔、aligner 的线性层 | 只在图像请求里跑 |

## 和上游的出入

- **cuBLAS 的算法选择。** 两个框架在 SM90 上都只是调 cuBLAS，具体选哪个 kernel 由 cuBLAS 按 shape 决定，和 PyTorch、cuBLAS 的版本有关。H20 实跑看到的是 `nvjet_sm90_*`，小 N 的调用带 split-K。
- **输入的步长。** 上游有的 GEMM 输入是更大张量的切片；本算子的输入是连续张量。
