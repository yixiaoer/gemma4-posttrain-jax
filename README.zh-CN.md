# Gemma4 Posttrain JAX

[English](README.md) | **简体中文**

在 TPU 上实现和研究 Gemma 4 后训练的 JAX 项目，涵盖文本模型、文本生成、监督微调（SFT）、GRPO 等强化学习算法，以及训练状态的保存与恢复。主要针对 Gemma 4 E2B 和 TPU v4。

特点：

- 代码易读：模型参数显式传给 JAX 函数，前向计算、概率计算和梯度更新都能在代码里直接看清。
- 文档基于实测：记录实际实验优化过程，提升结果，并解释数值误差、内存占用和运行速度的成因。

## 功能与进度

| 部分 | 当前实现 |
|---|---|
| 文本模型与权重 | Gemma 4 文本模型的纯 JAX 实现和 Hugging Face 权重转换，包含逐层输入嵌入（PLE）、共享 KV、滑窗与全局 attention |
| SFT 与强化学习 | 提供 SFT、GRPO、Dr. GRPO、DAPO、GSPO-token 和 RLOO 训练入口；支持可选 KL 正则、多次更新和 DAPO 动态补采，组合限制见[GRPO 及相关算法](docs/grpo-and-related-algorithms.zh-CN.md) |
| 原生文本生成 | prefill 和 KV cache 解码，滑窗层使用环形缓存；通用采样器支持 greedy、温度采样、top-k 和 top-p。TP 生成支持 greedy 或完整词表采样，可用于训练、恢复和评估 |
| 训练 logprob | 沿 token 和词表分块，在线累计 log-sum-exp，反向重计算；支持显式词表并行，无需保存完整的三维 logits。GRPO 只对回答对应的 hidden 计算 logprob |
| 分片与内存管理 | 单主机 FSDP 风格的参数、梯度和优化器状态分片；FP32 主参数、BF16 计算；支持微批次、可选层重计算（默认 `full`，可通过 `--layer-remat-policy` 选用 `dots_saveable`）和 buffer donation。原生生成可选 replicated、FSDP 或 TP 布局；四芯片 TP 提供归约与归一化等融合算子 |
| LoRA | 实现 attention Q/K/V/O 投影的适配器，接入原生 GRPO 训练、保存、恢复和独立评估 |
| tpu-inference | 实验性生成后端，推荐同进程接入并通过 ICI 向推理芯片同步权重；双进程方案（经主机中转或共用分布式运行时）仅保留为开发对照，区别与配置见[整体设计](docs/design-overview.zh-CN.md) |
| 保存与恢复 | 分块写出设备数组，保存参数、优化器状态及续训所需的随机配置和数据位置；按目标分片加载，提供连续训练与新进程续训的比较脚本 |
| 完整实验 | GSM8K 上 200 步的标准 GRPO 实验：训练前检查数据，连续训练，中途换新进程续训，再独立加载训练结果评估；自动比较续训结果、汇总评估曲线和耗时，可记录到 W&B |
| 数据、评估与诊断 | GSM8K、MATH 数据处理与奖励计算，独立评估和训练期间评估；记录训练指标、概率差异、编译与内存信息，可选接入 W&B |
| Pallas LM-head/logprob | 四芯片 TPU v4、BF16 的可选训练后端；保留原生前向和 hidden 梯度，用 Pallas 计算部分权重梯度，目前仍为实验选项 |
| 单 chip Pallas attention | 针对 TPU v4 的 Splash 前向、反向、双 TensorCore 分工与存储优化；目前是独立实验实现 |

各部分的实现细节见[整体设计](docs/design-overview.zh-CN.md)，各算法的区别见[GRPO 及相关算法](docs/grpo-and-related-algorithms.zh-CN.md)。

**适用范围**

- 主要验证环境是 E2B 和单机 TPU v4-8；E4B 有部分实验。
- 12B LoRA 尚需在真实 TPU 上完成训练与恢复验证。
- 使用原生 JAX 生成时，E2B 已在 GSM8K 上完整运行 200 步：第 100 步由新进程续训，结果与连续训练逐项一致，独立加载 checkpoint 的评估也与训练中相同；dev 准确率从 84.8% 升到 89.1%（单个种子），见[完整实验的结果](examples/e2b_grpo_gsm8k.md)。
- tpu-inference 的 ICI 权重同步已通过 TPU 数组测试，并已用于短程同步训练测速；完整 E2B 保存、恢复和长期训练仍需分别验证。
- 在 B8/N1024、B16/N2048 两组同步 GRPO 实验中，本项目与 Tunix 分别使用原生生成和同一个 tpu-inference 引擎，处理相同的回答。使用原生生成时，本项目吞吐为优化后 Tunix 基线的 **1.69–1.79 倍**；双方使用 tpu-inference 时为 **1.03–1.14 倍**。
- 分块 logprob 和词表并行已用于训练；Pallas LM-head/logprob 需显式启用，长期 GRPO 数值差异尚未解决。Pallas attention 的局部结果仍需在完整模型中验证。

同步测速使用 E2B-it 和同一组四个 TPU v4 芯片。B 是每批问题数，每题生成 4 个回答，N 是回答长度上限；通过固定回答序列保持两边工作量相同。每个框架和生成后端的组合各运行两个独立进程，每个进程取第 7–12 次迭代耗时的中位数计算吞吐比。计时包含权重准备、生成、评分和参数更新，不含初始编译、周期性保存与评估。这些结果反映特定配置下的执行效率，不代表自然采样时的学习质量更好。

**完整迭代对比（固定回答的同步 GRPO）。** 下表单位为秒/完整迭代，每格依次列出两次独立运行的中位数，越小越快。

| 配置 | 本项目＋原生 rollout | Tunix＋原生 rollout | 本项目＋tpu-inference | Tunix＋tpu-inference |
|---|---:|---:|---:|---:|
| B8 / N1024 | **4.095 / 4.098** | 7.177 / 7.350 | 9.754 / 9.623 | 11.084 / 10.825 |
| B16 / N2048 | **15.188 / 15.177** | 25.703 / 25.843 | 25.280 / 25.018 | 26.064 / 25.937 |

对本项目而言，接入 tpu-inference 后的完整迭代耗时在 B8 下是原生路径的 2.35–2.38 倍，在 B16 下是 1.65–1.66 倍；Tunix 在 B16 下则接近持平（约 +0.4%–1.4%）。

上述同步 GRPO 对比运行在固定版本的环境（`JAX/jaxlib 0.11.2`、`libtpu 0.0.48`、`tpu-inference 0.0.0+g3b9743e` / `3b9743e8`、`vllm 0.0.0+g52e8596.tpu` / `52e85961`、`Tunix 9554917b`；上游 `tpu-inference` 后续已继续向 `vllm-jax` 演进），未包含下文的采样过滤优化。引擎配置为 `tensor_parallel_size=4`、`data_parallel_size=1`、`attn_dp_size=1`、`async_scheduling=False`、`enable_prefix_caching=False`、`enable_chunked_prefill=True`、`enforce_eager=True`、`block_size=128`、`num_gpu_blocks_override=512`、`logprobs_mode="raw_logprobs"`、`max_logprobs=1`，以及 TPU v4 实验性 `batched_rpa`（`USE_BATCHED_RPA_KERNEL=1`，attention kernel 内部使用 `DEFAULT` 矩阵乘精度）。在本项目 B16/N2048 的阶段拆解中（两次独立运行第 7–12 次迭代中位数），参数更新（learner）耗时几乎一致（原生 `8.118 / 8.119 s`，tpu-inference `8.146 / 8.149 s`），差距主要来自生成（`6.945 / 6.944 s` 对比 `16.187 / 15.945 s`）和权重准备/同步（`0.022 / 0.022 s` 对比 `0.722 / 0.702 s`）。另外，这组测速使用四芯片交替执行训练与生成的实验适配层，与 `train_grpo.py` 默认的两芯训练、两芯推理布局不同（详见[整体设计 §6.5](docs/design-overview.zh-CN.md#65-当前限制)）。

**后续引擎优化（仅生成阶段）。** 跳过未启用的 top-k 和 top-p 采样过滤后，本项目调用 `LLM.generate` 的耗时降低了 **9.1%–14.1%**（Tunix 同样受益）。下表为两次独立运行中 `LLM.generate` 的稳态中位数耗时（单位：秒，已排除首次编译）：

| 配置 | 框架 | 默认采样 | 条件过滤 | 耗时下降 |
|---|---|---:|---:|---:|
| B8 / N1024 | 本项目 | 7.709 / 7.625 | 6.619 / 6.802 | 14.1% / 10.8% |
| B8 / N1024 | Tunix | 7.561 / 7.432 | 6.885 / 6.685 | 8.9% / 10.1% |
| B16 / N2048 | 本项目 | 10.831 / 10.637 | 9.641 / 9.665 | 11.0% / 9.1% |
| B16 / N2048 | Tunix | 10.733 / 10.747 | 9.793 / 9.903 | 8.8% / 7.9% |

由于上面的固定回答基准采用单独的采样器绕过了这层过滤，该优化尚未体现在完整 GRPO 迭代数据中，目前也暂未合入公开代码。完整对比见[TPU 性能优化](docs/tpu-performance-optimization.zh-CN.md)，引擎优化细节见[tpu-inference 性能分析](docs/tpu-inference-performance.zh-CN.md)。

**已知限制**

- SFT 梯度累积目前按微批次等权平均。各微批次的监督 token 数不同时，结果不等价于整个批次按 token 平均的目标。

**推理后端接入**

除原生 rollout 外，推理后端的接入进度如下：

- tpu-inference：依赖版本固定的引擎环境；质量与成本的完整比较仍在进行。
- SGLang-JAX：已完成接入测试，尚未在完整流程中运行；当前公开版本尚未包含该后端。

## 安装和运行

使用 Python 3.12，在仓库根目录安装：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[tpu,hf,dev]"
.venv/bin/python scripts/check_env.py --backend tpu
```

**CPU（开发环境）**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[hf,dev]"
JAX_PLATFORMS=cpu .venv/bin/python scripts/check_env.py --backend cpu
```

## 运行示例

先按[快速开始](docs/quickstart.zh-CN.md)准备 E2B 的 Hugging Face 模型目录，下文用 `/path/to/e2b-snapshot` 表示。训练示例的第二个参数是新的输出目录。

### 生成回答

```bash
.venv/bin/python scripts/generate.py \
  --model /path/to/e2b-snapshot --chat \
  --prompt "计算3乘4再加2。" --max-new-tokens 64
```

### SFT

用一道内置问答连续训练 4 步（每步由 loss 计算梯度，再用 Adam 更新参数），检查训练流程是否正常。

```bash
bash examples/e2b_sft_smoke.sh /path/to/e2b-snapshot /path/to/new-sft
```

### GRPO 断点续训

训练并保存状态后，启动新进程接着训练，检查结果是否与不间断训练一致。

该示例会生成 3 个完整的状态文件，合计约 94 GiB。运行前请确认输出目录所在磁盘空间充足。

```bash
bash examples/e2b_grpo_recovery.sh /path/to/e2b-snapshot /path/to/new-grpo
```

### GRPO 完整实验

在 GSM8K 上训练 200 步：第 100 步换一个新进程接着训练，最后单独加载训练结果评估，并检查续训是否与连续训练完全一致。在 TPU v4-8 上需要一个多小时，运行中最多同时存在两份完整训练状态（每份约 52 GiB）。

```bash
WANDB_PROJECT=gemma4_posttrain_jax \
  bash examples/e2b_grpo_gsm8k.sh /path/to/e2b-snapshot /path/to/new-run
```

不设置 `WANDB_PROJECT` 就不连接 W&B。配置、检查内容和输出说明见[示例说明](examples/e2b_grpo_gsm8k.md)。

更多参数、保存与恢复命令见[快速开始](docs/quickstart.zh-CN.md)。

## 文档

| 文档 | 阅读后可以了解什么 |
|---|---|
| [快速开始](docs/quickstart.zh-CN.md) | 怎样安装、准备模型、运行生成和训练，以及保存后如何继续 |
| [整体设计](docs/design-overview.zh-CN.md) | 数据如何经过模型、生成与训练，各模块如何管理参数、设备和持久状态 |
| [GRPO 及相关算法](docs/grpo-and-related-algorithms.zh-CN.md) | 奖励怎样变成梯度，概率比裁剪和 Adam 怎样影响参数，各算法具体改了哪一步 |
| [TPU 性能优化](docs/tpu-performance-optimization.zh-CN.md) | 两组同步 GRPO 性能比较，以及怎样从框架、编译器和指令执行继续优化 |
| [tpu-inference 性能分析](docs/tpu-inference-performance.zh-CN.md) | 同步 GRPO 接入 tpu-inference 的耗时拆解与采样优化尝试 |


`gemma4_posttrain_jax/` 是 Python 包，`scripts/` 提供运行命令，`examples/` 组合训练步骤，`tests/` 保存测试。运行生成的数据、日志和编译图保存在使用者指定的输出目录。

源码采用[MIT](LICENSE)。模型、tokenizer、数据集和外部依赖的许可分别适用。
