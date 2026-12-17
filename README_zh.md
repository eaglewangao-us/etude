# etude

[English](README.md) | **中文**

`etude` 是一个面向异构 AI 加速器的大模型推理算子评测工具。端到端推理吞吐很难区分“算错了”、“硬件规格低”和“kernel 没写好”，`etude` 从真实模型（**DeepSeek-V4.1-Flash**、**GLM-5.3**、**GLM-5.3-Flash**、**Kimi K3**）的 **vLLM** / **SGLang** 官方部署中抽取算子与 shape，让不同芯片跑完全相同的用例并逐项对比。

> [!NOTE]
> 当前为早期开发版（`0.1`，已接入 10 个算子），命令行参数、结果格式和报告样式仍可能调整。每条记录自带工具与 schema 版本，报告页眉标明报告格式版本。

| 命令 | 用途 | 产物 |
| --- | --- | --- |
| `etude spec` | 测设备实测峰值（显存带宽、各精度算力、kernel 下发地板） | 规格记录（`spec.jsonl`） |
| `etude compare` | 对照 CPU `fp64` 金标与同精度参考做数值精度判定 | 逐用例 `pass` / `fail`（`precision.jsonl`） |
| `etude bench` | 测冷 L2 下的设备执行耗时、瓶颈资源与 roofline 效率 | 逐用例耗时与效率（`perf.jsonl`） |
| `etude report` | 生成单卡报告或跨卡/跨实现对比 HTML 报告 | 固定格式 HTML |

跨卡对比同一瓶颈资源时，`etude` 将耗时比拆解为 **`耗时比 = 规格比 × 效率比`**，用来区分硬件峰值差距与 kernel 利用率差距。精度门限、计时配方与有效性检查见 [docs/methodology_zh.md](docs/methodology_zh.md)。

## 快速开始

环境要求：带 GPU 驱动、Docker 和 NVIDIA Container Toolkit 的 Linux 机器（NVIDIA 卡）。`etude` 本身只依赖 Python >=3.10 和 PyTorch >=2.4；下面借用 SGLang 官方镜像演示，以便同时对比 SGLang kernel 和纯 PyTorch。

```bash
git clone https://github.com/eaglewangao-us/etude.git && cd etude

docker run --rm -it --gpus all --ipc=host --pid=host \
  -e ETUDE_CONTAINER_IMAGE=lmsysorg/sglang:v1.0.0 \
  -v "$PWD":/etude -w /etude \
  lmsysorg/sglang:v1.0.0 bash
```

- `--pid=host` 让容器可见宿主机进程，供 `etude` 在测前测后检查设备是否被其他进程占用。
- `ETUDE_CONTAINER_IMAGE` 将镜像名写入结果溯源（使用 `report --public` 时必填）。

在容器内以 `rms_norm_bf16` 为例（如果只想花约 6 分钟快速跑通，可先只执行第 1 步和第 3 步的 `compare`）：

```bash
# 1. 检查设备识别、计时能力及可加载实现
python bin/etude doctor

# 2. 测卡实测峰值（--extended 额外运行专用 Triton 显存读带宽 kernel）
python bin/etude spec --extended --out results/spec.jsonl

# 3. 纯 PyTorch 基线
python bin/etude compare --op rms_norm_bf16 --impl impls/portable/pytorch --device 0 --out results/pytorch/precision.jsonl
python bin/etude bench   --op rms_norm_bf16 --impl impls/portable/pytorch --device 0 --spec results/spec.jsonl --out results/pytorch/perf.jsonl

# 4. 同一张卡上的 SGLang 实现
python bin/etude compare --op rms_norm_bf16 --impl impls/nvidia/sglang --device 0 --out results/sglang/precision.jsonl
python bin/etude bench   --op rms_norm_bf16 --impl impls/nvidia/sglang --device 0 --spec results/spec.jsonl --out results/sglang/perf.jsonl

# 5. 生成单卡报告与对比报告
python bin/etude report html results/sglang/*.jsonl results/spec.jsonl --out results/sglang.html
python bin/etude report compare --ref results/sglang/*.jsonl --vs results/pytorch/*.jsonl --out results/compare.html
```

`compare` 在 NVIDIA H20-3e 上的输出示例（节选；`ratio` 是误差占门限的比例，小于 1 直接通过）：

```text
compare rms_norm_bf16 (reduction) on NVIDIA H20-3e: 44 cases x 3 dists, golden=fp64 on cpu, same-precision reference on cpu
  dsv41flash-decode-t1         basic     pass   ratio=0
  dsv41flash-decode-t64        basic     pass   ratio=0.0677
  dsv41flash-prefill-t32768    basic     pass   ratio=0.1
  ...
wrote 132 precision records to results/pytorch/precision.jsonl
```

在 H20-3e 上整套耗时约 22 分钟（`spec` 约 1 分钟，每次 `compare`/`bench` 各约 5 分钟）。`compare` 默认跑代表子集（`rms_norm_bf16` 为 128 个 shape 中的 44 个），加 `--all-cases` 可跑全量；对比报告只统计两侧精度均通过的用例。

10 个已接入算子在 NVIDIA H20-3e 上的完整示例结果（SGLang / vLLM / PyTorch）：[example/result/H20-3e.md](example/result/H20-3e.md)。

## 已接入算子与支持硬件

每个算子都自带纯 PyTorch 实现（`impls/portable/pytorch/`），下表为各平台推理引擎的生产路径：

| 算子 | 说明 | 来源模型 | NVIDIA | 其他后端 |
| --- | --- | --- | --- | --- |
| `rms_norm_bf16` | RMSNorm | 四个模型 | SGLang、vLLM、vLLM（Inductor） | MetaX SGLang、Iluvatar vLLM |
| `gemm_bf16` | BF16 稠密 GEMM（prefill / 大 M） | 四个模型 | SGLang、vLLM | MetaX SGLang |
| `skinny_gemm_bf16` | BF16 小 M GEMM（decode） | 四个模型 | SGLang、vLLM | MetaX SGLang |
| `gemm_fp8_block128` | FP8 块量化 GEMM（激活 1×128，权重 128×128） | GLM-5.3、GLM-5.3-Flash | SGLang、vLLM | — |
| `gemm_w8a8_int8` | INT8 W8A8 GEMM（按通道权重、动态按 token 激活） | GLM-5.3 / Flash W8A8 | 仅 PyTorch | MetaX SGLang |
| `fused_moe_fp8_block128` | FP8 块量化融合 MoE 专家层（权重 128×128 块、动态激活量化） | GLM-5.3、GLM-5.3-Flash | SGLang、SGLang（DeepGEMM）、vLLM | — |
| `indexer_mqa_logits_fp8` | 稀疏注意力索引器打分（FP8 MQA logits，逐头 relu、门控加权、范围外 -inf） | GLM-5.3、GLM-5.3-Flash | SGLang、vLLM | — |
| `indexer_topk_fp32` | 稀疏注意力索引器选择（每行键范围里打分最高的 `index_topk` 个，给相对范围起点的偏移，不足补 -1） | GLM-5.3、GLM-5.3-Flash | SGLang、vLLM | — |
| `chunk_kda_bf16` | KDA 分块 prefill（门控 delta rule） | GLM-5.3-Flash、Kimi K3 | SGLang、vLLM | MetaX SGLang |
| `fused_recurrent_kda_bf16` | KDA decode 单步（短卷积、门控、L2 归一化、递推、门控 RMSNorm） | GLM-5.3-Flash、Kimi K3 | SGLang、vLLM | MetaX SGLang |

后续计划接入：索引器 top-k 选择（与上面的打分配成一对）、稀疏 MLA/MQA、Kimi K3 稠密 MLA decode、MXFP4 分组 GEMM 与融合 MoE、decode 步 FP8 小 M 与 MXFP8 块 32 GEMM、TP/EP 通信算子。

| 厂商 | 后端 | PyTorch 设备 | 监控工具 | 状态 |
| --- | --- | --- | --- | --- |
| NVIDIA | `nvidia` | `cuda` | NVML | 已验证：H20-3e |
| MetaX 沐曦 | `metax` | `cuda`（兼容接口） | `mx-smi` | 已验证：C500（MACA 3.10.2，torch 2.10） |
| Iluvatar 天数智芯 | `iluvatar` | `cuda`（兼容接口） | `ixsmi` | 已验证：BI-V150（CoreX 5.0.1 / torch 2.13；CoreX 4.4.4 / torch 2.7.1） |
| 壁仞 / 海光 | — | — | — | 待接入 |

后端按设备名自动识别，所有设备调用收口在 `src/maestro_etude/backends/`（由 `tests/test_backend_boundary.py` 检查）。仓库只存放芯片适配代码，不收录非 NVIDIA 加速卡的实测结果。

## 测你自己的实现

被测实现是任意路径下的单个 Python 文件：

```python
class Model(nn.Module):  # 构造参数与 forward 签名同 operators/<算子>/reference.py
    ...


ETUDE_STATE = "native"  # native | emulated | unsupported | shape_adapted
ETUDE_NOTE = "简述实现路径与状态原因"
ETUDE_NAME = "vendor/kernel"  # 可选，默认取文件名
ETUDE_COMPUTE_FORMAT = "int8"  # 可选：fp32 | tf32 | bf16 | fp16 | fp8 | int8


def etude_setup(model, inputs):  # 可选：一次性准备，单独计时不计入 forward
    ...
```

- `ETUDE_STATE`：`native`（原生 kernel）、`emulated`（更高精度或多 kernel 拼接）、`unsupported`（不支持）或 `shape_adapted`（做了补齐/改 shape）。
- `ETUDE_COMPUTE_FORMAT`：当实现实际计算的精度格式不同于算子定义时，用于指定 roofline 效率分母所取的 `spec` 峰值。
- 运行时将 `--impl` 指向该文件即可；仓库内实现统一放在 `impls/<后端|portable>/<代码路径>/<算子>.py`。

## 常用选项与运行环境

- 源码目录直接运行 `python bin/etude ...`（无需设 `PYTHONPATH`），或执行 `pip install -e .` 后直接使用 `etude ...`。
- **可选依赖**：`pynvml`（NVIDIA 遥测）、`triton`（`spec --extended` 读带宽与 INT8 探针）、`jsonschema`（结果格式校验）。生成 HTML 报告不依赖 PyTorch。
- **多算子与多卡并行**：`--op` 支持传入多个算子 id 或 `@ops.txt`，配合目录形式的 `--impl`。`compare` / `bench` 默认使用全部空闲卡，可用 `--devices 0,2,5`、`--devices 0-3` 或 `--device 0` 限定。
- **其他子命令与参数**：`etude list`（列出算子）、`etude check <op>`（算子接纳自检）、`etude bench ... --controls`（增加阴性对照）、`etude report html ... --public`（启用发布门禁）。
- `etude` 不管理驱动、镜像或推理框架安装；新环境建议先运行 `python bin/etude doctor`。

## 延伸文档与仓库结构

- [docs/methodology_zh.md](docs/methodology_zh.md) — 精度三区判定规则、图差分/profiler 计时、有效性检查、roofline 拆解与 `--public` 发布门禁。
- [docs/architecture_zh.md](docs/architecture_zh.md) — 模块分层、多卡并行分发机制与架构图。
- [schema/result.schema.json](schema/result.schema.json) — JSONL 结果记录格式定义。

```text
bin/etude                    命令行入口
src/maestro_etude/           测量、roofline、报告与 backends/ 设备适配
operators/<算子>/             operator.toml、reference.py、inputs.py、shapes.json、shapes.md
operators/deployments.toml   shape 来源的官方 vLLM / SGLang 部署配置
impls/<平台>/<代码路径>/      被测实现
schema/                      结果格式（JSON Schema）
publishable_hardware.toml    `report html --public` 允许发布的硬件名单
docs/                        评测方法与架构文档
example/result/              H20-3e 示例结果
tests/                       单元测试
```

## 参与贡献

欢迎提交被测实现、算子定义和硬件后端。提 PR 前请在装有 PyTorch 的环境中运行测试与检查：

```bash
pip install -e ".[test]"
pytest -q
ruff check . && ruff format --check .
```

- **新增算子**：在 `operators/<算子>/` 下提供 `operator.toml`、`reference.py`、`inputs.py`、`shapes.json`、`shapes.md`，并通过 `etude check <算子>` 自检。
- **新增后端**：在 `src/maestro_etude/backends/<name>.py` 中新增一个 `Backend` 子类（`name = "<name>"`），未在真卡验证的能力明确返回不支持，不做静默猜测。
- **哈希约定**：`operators/` 和 `impls/` 已从 ruff 格式化排除，因为文件 SHA-256 会写入结果记录；改动带 `baseline.json` 算子的 `reference.py` 或 `inputs.py` 后，需在基线卡上用 `etude baseline` 重新录制。

## 参考项目

评测方法参考了以下项目的代码与规则：

- [cann-bench](https://gitcode.com/cann/cann-bench)
- [MLPerf Inference](https://github.com/mlcommons/inference)
- [RSInfer](https://github.com/open-agent-infra/RSInfer)
- atrex-bench

厂商适配代码基于以下开源仓库：

- [MetaX-MACA/sglang](https://github.com/MetaX-MACA/sglang)
- [Deep-Spark/vllm-iluvatar](https://github.com/Deep-Spark/vllm-iluvatar)

## 许可

[Apache-2.0](LICENSE)
