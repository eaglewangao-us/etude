# rms_norm_bf16 的 shape 从哪来

`shapes.json` 是 vLLM v0.35.0 和 SGLang v1.0.0 在官方 H200 部署下**单独发起**的普通 RMSNorm（不带残差相加、量化、RoPE、all-reduce）的并集，只收主要的调用点（见文末）。收录规则：部署取 vLLM recipes 和 SGLang cookbook 给 H200 的推荐，列在 `operators/deployments.toml`；每个部署、每个阶段按估算的每步耗时排序，占比不到 5% 的调用点不收，占比最大的总是收。每个 shape 两个框架都跑，这里写的来源只作说明，报告不显示。

调用点逐条核对过上游代码（2026-12-10，静态阅读，没有实跑）。下表的代码位置相对各自仓库根目录。

## 档位

| 部署 | decode B | prefill T |
| --- | --- | --- |
| `*-vllm`（DS、GLM-5.3、GLM-5.3-Flash） | 1、4、8、16、32、64 | 8192；调大上限 16384、32768 |
| `kimik3-vllm` | 1、4（`--max-num-seqs 5`） | 4096（`--max-num-batched-tokens 4096`），不调大 |
| `dsv41flash-sglang-*`、`glm53flash-sglang-ht` | 1、4、8、16、32、64 | 8192；调大上限 16384、32768 |
| `glm53-sglang-ll`、`glm53flash-sglang-ll`、`kimik3-sglang-*` | 1、4、8、16、32（开投机解码后并发上限 48） | 8192；调大上限 16384、32768 |
| `glm53-sglang-ht` | 1、4、8、16、32（每个 DP 副本 256 ÷ 8） | 4096（32768 ÷ 注意力 DP 8），不调大 |

B 是每个注意力副本的请求数；prefill 的一档是**一个请求**的 T 个 token。档位都落在两个框架的 CUDA graph 捕获尺寸上，行数没有补齐。

## 调用点

行数是一张卡上一次调用的行数。「验证」指投机解码的验证步，「草稿」指草稿模型。

### DeepSeek-V4.1-Flash（hidden 5120，eps 1e-20）

| 部署 | 调用点 | 维度 | decode 行数 | prefill 行数 | 每步次数 | 上游位置 |
| --- | --- | --- | --- | --- | --- | --- |
| vLLM | 最终 norm | 5120 | B | T | 1 | `vllm/models/deepseek_v41/nvidia/model.py:1407` |
| SGLang（两档相同） | layer 0 注意力输入 | 5120 | B | T | 1 | `python/sglang/srt/models/deepseek_v4_mhc.py:536-537` |
| SGLang | q-LoRA norm | 1280 | B | T（层 0-19）、128（层 20-39） | 40（prefill 各 20） | `python/sglang/srt/models/deepseek_v4.py:1808` |
| SGLang | mHC 子层输入 norm，只在行数 97-4095 时单独发起 | 5120 | —（B ≤ 64 时融合） | 128（层 20-39） | 40 | `deepseek_v4_mhc.py:541-576` |
| SGLang | 最终 norm | 5120 | B | 128 | 1 | `deepseek_v4.py:4768` |

SGLang 默认开 decoder SWA bounded replay，层 20-39 只算每个请求最后不超过 128 行（`python/sglang/srt/arg_groups/deepseek_v4_hook.py:426-479`）。

### GLM-5.3（hidden 6144，eps 1e-5）

| 部署 | 调用点 | 维度 | decode 行数 | prefill 行数 | 每步次数 | 上游位置 |
| --- | --- | --- | --- | --- | --- | --- |
| vLLM | layer 0 输入 norm | 6144 | B | T ÷ 8（T ≥ 1024 时残差序列并行切分） | 1 | `vllm/models/deepseek_v32/nvidia/model.py:133-140`；切分 `:270-275`、`vllm/models/common/ops/sequence_parallel.py:94-102` |
| SGLang 低延迟（EAGLE 5 步） | layer 0 输入 norm、q_a、kv_a | 6144 / 2048 / 512 | 验证 6B | T | 1 / 78 / 78 | `python/sglang/srt/models/deepseek_v2.py:2925`；`.../attention_forward_methods/forward_mla.py:499-505` |
| SGLang 低延迟 | 草稿层的输入 norm、q_a、kv_a | 同上 | B（4 遍）、6B（1 遍） | T（1 遍） | 各 5 / 各 1 | `python/sglang/srt/models/deepseek_nextn.py:225`；`speculative/eagle_worker_v2.py:851-862, 1252-1262` |
| SGLang 高吞吐（EAGLE 1 步，注意力 DP8） | layer 0 输入 norm、q_a、kv_a | 同上 | 验证 2B | T（≤ 4096） | 1 / 78 / 78 | 同上 |
| SGLang 高吞吐 | 草稿层的输入 norm、q_a、kv_a | 同上 | 2B（1 遍） | T（1 遍） | 各 1 | 同上 |

两个框架的最终 norm 都带残差相加（vLLM `model.py:358-361`；SGLang `deepseek_v2.py:3362-3365`），不在这里；vLLM 的 q_a、kv_a 融进 Triton `_fused_norm_rope_kernel`。

### GLM-5.3-Flash（hidden 4096，eps 1e-5）

| 部署 | 调用点 | 维度 | decode 行数 | prefill 行数 | 每步次数 | 上游位置 |
| --- | --- | --- | --- | --- | --- | --- |
| vLLM | 最终 norm | 4096 | B | T | 1 | `vllm/models/glm5next/common/model.py:1045` |
| SGLang 两档 | q_a、kv_a（11 个 MLA 层）、最终 norm | 1536 / 512 / 4096 | 低延迟验证 6B；高吞吐 B | T | 11 / 11 / 1 | `forward_mla.py:499-505`；`python/sglang/srt/models/glm5_next.py:1298-1300` |
| SGLang 低延迟（EAGLE 5 步） | 草稿层的输入 norm、q_a、kv_a | 4096 / 1536 / 512 | B（4 遍）、6B（1 遍） | T（1 遍） | 各 5 / 各 1 | `python/sglang/srt/models/glm5_next_nextn.py:24`、`deepseek_nextn.py:128-136` |

两个框架的层输入、post-attention norm 都融进 mHC kernel；vLLM 的 q_a、kv_a 融进 Triton `FusedQKVRMSNormKernel`。

### Kimi K3（hidden 7168，eps 1e-5）

| 部署 | 调用点 | 维度 | decode 行数 | prefill 行数 | 每步次数 | 上游位置 |
| --- | --- | --- | --- | --- | --- | --- |
| vLLM | latent norm（all-reduce 之后） | 3584 | B | T（≤ 4096） | 92 | `vllm/models/kimi_k3/nvidia/model.py:489-492`；`latent_moe_runner.py:437-438` |
| vLLM | 最终 norm，在 `compute_logits` 里，只作用于出 logits 的行 | 7168 | B | 1（每个请求一行） | 1 | `model.py:1624-1632` |
| SGLang（三档相同，默认开 DSPARK） | AttnRes 输出 norm：layer 0 输入 1 + 输入 92 + post-attention 93 + 最终 1 | 7168 | 验证 8B | T | 187 | `python/sglang/srt/layers/attn_residual.py:281-290`（SM90 不走 TMA 融合，`:45-53`） |
| SGLang | q_a、kv_a（24 个 MLA 层） | 1536 / 512 | 验证 8B | T | 24 / 24 | `forward_mla.py:498-505` |
| SGLang | latent norm | 3584 | 验证 8B | T | 92 | `python/sglang/srt/models/kimi_k3.py:1095-1098` |
| SGLang | DSPARK 草稿：第一层输入 norm、hidden_norm | 7168 | 7B、8B | —、T | 1、1 | `python/sglang/srt/models/dflash.py:1103-1105, 1366` |

vLLM 的 AttnRes norm 融进 Triton `_attn_res_kernel`，q_a、kv_a 融进 `FusedQKVRMSNormKernel`。

## 合并与命名

同一模型、同一阶段里行数和维度都相同的调用合成一个 shape，`source.deployments` 逐条列出每个来源：部署、调用点、档位、路径（`path`：verify、draft、replay_tail、sp_shard、logits_rows）、每步调用次数、是不是调大 prefill 上限的档。id 是 `<模型>-<阶段>-t<行数>`，维度不是模型 hidden 时加 `-h<维度>`。每个（模型、阶段、维度）里行数最小和最大的两个标了 `precision: true`，是默认的精度用例。

## 没收的次要调用点

按开头的收录规则：在一个部署、一个阶段里估算耗时占比不到 5% 的调用点不收。下表是被去掉的部分（括号里是在该部署、该阶段代表档上的估算占比），去掉后每个部署、每个阶段的覆盖率最低是 90.7%（GLM-5.3 的 SGLang 低延迟格子，decode）。

| 部署 | decode | prefill |
| --- | --- | --- |
| `kimik3-vllm` | 最终 norm（1.1%） | 最终 norm（0.2%） |
| `dsv41flash-sglang-*` | layer 0 注意力输入、最终 norm（各 2.4%） | 最终 norm（0.6%） |
| `glm53-sglang-ll` | 草稿层的输入 norm、q_a、kv_a（各 2.9%），验证步的 layer 0 输入 norm（0.6%） | layer 0 输入 norm（2.9%），草稿层的输入 norm（2.9%）、q_a（1.0%）、kv_a（0.2%） |
| `glm53-sglang-ht` | 验证步的 layer 0 输入 norm、草稿层的三个 norm（各 0.6%） | layer 0 输入 norm（2.8%），草稿层的输入 norm（2.8%）、q_a（0.9%）、kv_a（0.3%） |
| `glm53flash-sglang-ll` | 验证步的最终 norm（2.6%） | 草稿层的 q_a（4.7%）、kv_a（1.6%） |
| `glm53flash-sglang-ht` | 最终 norm（4.3%） | — |
| `kimik3-sglang-*` | DSPARK 草稿的两个 norm（各 0.3%） | q_a（2.1%）、kv_a（0.7%）、DSPARK hidden_norm（0.4%） |

同一个形状如果另有部署把它当主要调用点，它仍在 shape 集里，例如 DS 的 [B, 5120] 是 vLLM 的最终 norm。

## 和上游的出入

- **输入的步长。** 上游有几处把带步长的视图直接交给 RMSNorm：q_a、kv_a 的输入是 qkv_a 输出的切片（行步长 2624、2048、2112），DS 的 q-LoRA norm 行步长 1792，DS layer 0 注意力输入行步长 20480。本算子的输入是连续张量，没有覆盖这一点。
- **SGLang 在 SM90 上实际走的 kernel** 是 `sgl_kernel.rmsnorm`，即 FlashInfer 的 rmsnorm（`python/sglang/kernels/aot/python/sgl_kernel/elementwise.py:115-120`）；vLLM 是 `torch.ops._C.rms_norm`（`csrc/layernorm_kernels.cu`），它的 block 大小在 256 行处切换。
