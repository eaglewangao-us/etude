# gemm_w8a8_int8 的 shape 从哪来

这一套 shape 就是 `gemm_fp8_block128` 的那一套，**逐个用例 id 相同**。调用点的推导、档位的取法、
每个部署的并行拆分、没收的次要调用点、不属于本算子的归属，全在
[`../gemm_fp8_block128/shapes.md`](../gemm_fp8_block128/shapes.md) 里，这里只写 INT8 自己的部分。

`shapes.json` 不是手写的，由脚本从 FP8 那份机械转换：
只改三处——描述里的格式字、`W_flops` 的键（`int8`，roofline 因此除以 INT8 峰值）、
`Q_read_bytes`（int8 权重每元素一字节，scale 是每个输出通道一个 fp32，不是每个 128×128 块一个）。
把它写成转换而不是第二个生成器，正是为了让两套 shape 永远逐个对齐——跨格式对比就是按 id 配对的。

## 为什么同一套调用点

厂商发布的 INT8 checkpoint 是**格式变化，不是新部署**：模型结构、并行方式、批次档位
都没变，变的只是权重怎么存、激活怎么量化。所以 shape 沿用已登记的官方部署
（`operators/deployments.toml`，vLLM v0.35.0 / SGLang v1.0.0 的 H200 配方），不为厂商的量化 checkpoint
另建一套部署条目。

两份 checkpoint（`metax-tech/GLM-5.3-W8A8`、`metax-tech/GLM-5.3-Flash-W8A8`）的 `config.json`
已逐项核对过：方案是 compressed-tensors 的 `int-quantized`，`targets: ["Linear"]`，
权重 INT8 per-channel 对称静态、激活 INT8 per-token 对称动态、输出不量化。
它们不量化的层（`compression_config.ignore`）**和 FP8 版的 `modules_to_not_convert` 写法不是同一套**，
但落到稠密 GEMM 上的结论一样：`mlp.gate`（MoE 路由器，不是 GEMM 规模）、`lm_head`、`eh_proj`、
`kv_b_proj`（被吸收进 bmm，不是独立 GEMM）、Flash 的 KDA 层与视觉塔整块、indexer 的一部分——
都是本算子本来就不收的。所以**收的调用点与 FP8 完全相同**，[N, K] 和每步次数直接沿用静态核对的结论。

一处留待确认：GLM-5.3 的 W8A8 版把 indexer 的 `wq_b`、`wk` 和 `kv_b_proj` 都留在 INT8（FP8 版把
`wk` 和 `kv_b_proj` 排除）。`wk` 在 FP8 下被折叠进 indexer 的权重预处理、不作为独立 GEMM 出现；
compressed-tensors 下是否同样折叠还没在卡上核实，所以这里仍然不收它。核实后若它确实是独立 GEMM，
再按 ≥ 5% 的判据决定收不收。

## 格式本身的两点

- **scale 的粒度不同，口径因此不同。** FP8 那套是权重每 128×128 块一个 scale、激活每 128 个数一个；
  这里是权重每个输出通道一个、激活每个 token 一个。所以 `Q_read_bytes` 里 scale 的那一项从
  `4·⌈N/128⌉·⌈K/128⌉` 变成 `4·N`，而激活的量化误差覆盖整行而不是一组 128——
  这也是 W8A8 的 checkpoint 普遍要做 smoothing 的原因，`inputs.py` 的 outlier 档专门压这一点。
- **累加是精确的。** int8 乘积在 int32 累加器里放得下（127·127·16384 < 2^31），所以这个算子的
  全部损失都在量化上，没有一点在累加上。`reference.py` 因此一律走 fp64（能精确表示每个 int32 部分和），
  精度判定先用 CPU 参考当标杆，不像 FP8 那个算子一上来就要基线尺子（`operator.toml` 的 `[precision]`）。

## 哪些卡跑这个算子

主要面向采用 INT8 路径的加速卡：H20 和 H200 原生支持 FP8，运行这两个模型不会退回 INT8，
所以 NVIDIA 卡上这个算子只有 `impls/portable/pytorch`（算力校准基线），厂商实现只有沐曦那条。
跨格式比较的口径：各卡跑各自真实的格式（H20 的 FP8 对 C500 的 INT8），
比出来的数必须带「量化质量未比」的限定。
