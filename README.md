<div align="center">
  <img src="assets/logo.svg" alt="JittorInfer" width="400">
</div>

# JittorInfer

**面向华为昇腾 NPU 的高性能 C++ 大模型推理框架。**

JittorInfer 为昇腾部署用户提供 OpenAI 兼容的推理服务，支持 **Qwen3.5 / Qwen3.8（含图像多模态与 DFlash2 投机解码）**、
Qwen3-VL、Qwen3 / Qwen3 MoE、Llama 和 DeepSeek-V2。以 **Forch 计算图框架**为核心，结合
Rust 服务前端与 C++ 推理后端，在保留图执行与批处理能力的同时，
让模型接入、算子优化和服务部署各有清晰的扩展入口。

[快速开始](docs/quick-start.md) · [核心能力](#核心能力) · [支持的模型](#支持的模型) ·
[性能](#性能) · [整体架构](#整体架构) · [开发与文档](#开发与文档)

## 最新动态

- **v0.2.1 发布**：
  - **DFlash2 投机解码（Qwen3.8-27B）**：支持无损 `strict` / `rejection` 验证、按并发档位 1 对 1 绑定的多桶图、独立 2048 滑动窗口 `DraftKVRing` 与三池联合前缀复用/淘汰。
  - **GDN 统一状态块池与可插拔检查点策略**：支持 BF16 融合 GDN 原地更新与写时复制（COW），抽离 `GDNCheckpointPolicy` 接口（`aligned` / `interval` / `prompt_end`）；`prompt_end` 策略下每条请求仅落盘 1 块 GDN 快照。
  - **多模态视觉推理与前缀复用**：支持 `Qwen3-VL`、`Qwen3.5 / Qwen3.8` 图像输入、多档静态画布 `vision_canvases` 及基于像素内容哈希的多模态前缀缓存。
  - **昇腾图编译与算子优化**：支持 BF16 `D=256` 分页 TND 预填充、Prefill `lm_head` 前按槽聚拢隐状态、分页多 query 常因果掩码、多线程并行 GE 图编译与共享 workspace。
  - **配置分层与前端能力完善**：配置整理为 `model`/`model_options`、`engine`、`frontend` 及可选 `transport`/`generation`，启动脚本原生透传 `tool_call_parser`、`reasoning_parser`（Thinking 思考链拆解）与 `default_chat_template_kwargs`。
- **v0.2.0 发布**：引入 Forch 核心计算图框架，重构模型执行与服务架构，直接加载 Hugging Face safetensors 权重，支持 Qwen3.5 / Qwen3.8 与 Qwen MoE、Paged Attention 及 Docker / LiteLLM 部署。
- **2025.08.08**：JittorInfer v0.1.0 发布。

## 快速开始

- [环境准备与运行示例](docs/quick-start.md)：源码安装、模型准备、单卡与 TP 推理，以及旧版迁移。
- [Docker 部署](docs/docker.md)：预构建镜像的独立推理服务。
- [LiteLLM Compose](docker/litellm/README.md)：模型网关与管理页面。

## 核心能力

- **Qwen3.5 / Qwen3.8 混合注意力与多模态推理**：支持 Gated DeltaNet（GDN）线性注意力与 full attention 混合结构，接入融合 ChunkGDR / RecurrentGDR 算子、BF16 统一状态块池原地更新与 `ScatterNdUpdate`；支持文本与图像多模态输入、多档静态画布（`vision_canvases`）及内容感知多模态前缀缓存。
- **DFlash2 投机解码与三池联合缓存**：支持无损 `strict` 与 `rejection` 验证，按 `decode_num_seqs` 分档配置 `(bucket, num_draft)`（高并发可配置较小步数或退回普通 decode）；草稿模型使用独立有界 2048 滑动窗口 `DraftKVRing`，与目标 KV 页池、GDN 状态块池经 `JointCacheCoordinator` 协同前缀复用与级联淘汰。
- **可插拔 GDN 检查点策略**：通过 `GDNCheckpointPolicy` 接口支持 `aligned` / `interval` / `prompt_end` 三种策略；生产示例默认 `prompt_end`，单请求仅在 prompt 尾部完整块边界保存 1 块 GDN 快照，减少长输入对状态池的占用。
- **昇腾 GE 图优化与并行编译**：支持多档 `decode_num_seqs` 与 `prefill_graph_num_tokens`、多线程并行 GE 图编译与共享 workspace；支持 BF16 `D=256` 分页 TND 预填充、Compact Prefill `lm_head` 前按槽聚拢隐状态以及分页多 query 常因果掩码。
- **Qwen MoE & MLA 推理**：支持 Qwen3-30B-A3B、Qwen3.5-35B-A3B（含门控共享专家）的稀疏派发与 GroupedMatmul（TP 切分，不是 EP），以及 DeepSeek-V2 / V2-Lite 的分页 MLA 推理。
- **连续批处理、Paged Attention 与抢占重算**：分阶段执行紧凑分块预填充（chunked prefill）与分桶解码/验证，从预分配分页池按需分配页面并支持完整前缀块共享；页池不足时按最新到达抢占并在排空后重算。
- **单机多卡张量并行（TP）**：通过 HMPI 启动多进程、HCCL 执行图内集合通信，切分注意力、FFN、GDN、草稿模型与词表输出层。
- **直接部署为 OpenAI 兼容服务**：直接 mmap 加载 Hugging Face safetensors，由 Rust 前端提供聊天、补全、流式输出、Thinking 思考链拆解（`reasoning_content`）与 Tool Calling（`tool_calls`）；配套 Docker 镜像与 LiteLLM Compose 部署。

## 支持的模型

| 模型 | 计算结构与特性 |
| --- | --- |
| **Qwen3.5 / Qwen3.8** | Gated DeltaNet 线性注意力 + Full Attention 混合结构；支持图像多模态、GDN 块池前缀复用与 DFlash2 投机解码 |
| **Qwen3.5 MoE** | 混合注意力、路由专家与带门控的共享专家 |
| **Qwen3-VL** | Dense Transformer + 视觉编码器与多模态前缀缓存 |
| **Qwen3 / Qwen3 MoE** | Dense / MoE Transformer |
| **Llama 2 / 3.x** | Dense Transformer |
| **DeepSeek-V2 / V2-Lite** | Multi-head Latent Attention（MLA）与 MoE |

具体模型示例与配置说明见 [快速开始](docs/quick-start.md#模型配置示例) 与 [配置参考](docs/configuration.md)。

## 性能

**测试环境与口径：** Atlas A2 / Ascend 910B3（64 GiB）。在相同硬件与相同标准解码配置（均未开启投机解码）下，使用统一的 `inference-benchmarker`（固定 `min_tokens` 与 `ignore_eos`，`0.00%` 错误率，`0` 抢占）对比 **JittorInfer v0.2.1** 与 **vLLM-Ascend v0.23.0**。多卡测试采用张量并行（TP），未标注的测试默认为单卡 TP=1，吞吐单位均为 **tokens/s**。

| 场景 | 输入长度（tokens） | 输出长度（tokens） | 并发请求数（VUs） |
| --- | --- | --- | --- |
| Decode（短输入） | 64 | 512 | 1 / 4 / 16 / 64 |
| Decode（4K 输入） | 4096 | 512 | 16 |
| Prefill | 1024 / 4096 / 16384 | 1 | 1 |

### Decode

**Qwen3.8-27B（TP2 / TP4 / TP8）：** 在 `I=64, O=512, VUs=64` 下分别达到 `1,001 / 1,533 / 2,024 tok/s`（`1.46× / 1.34× / 1.56×`）；在 `I=4K, O=512, VUs=16` 下分别达到 `205 / 333 / 444 tok/s`（`1.00× / 1.23× / 1.62×`）。

![Qwen3.8-27B TP2/TP4/TP8 标准解码对比](docs/assets/qwen3.8-27B-tp-scaling.png)

**单卡多并发扩展（Qwen3.5 & Qwen3）：** 在 `I=64, O=512` 下，Qwen3.5-0.8B 达 `1.72× – 1.99×`（最高 `5,374 tok/s`），Qwen3.5-2B 达 `1.25× – 1.51×`（最高 `4,515 tok/s`），Qwen3.5-4B 在 `VUs=64` 达 `1.43×`，Qwen3-0.6B 达 `1.45× – 2.33×`（最高 `6,017 tok/s`）。

![单卡多并发 Decode 吞吐对比：Qwen3.5-0.8B / 2B / 4B 与 Qwen3-0.6B](docs/assets/qwen3.5-decode.png)

### Prefill

在 `O=1, VUs=1` 冷输入预填充下，Qwen3.8-27B TP4 达到 `4,992 / 6,890 / 6,709 tok/s`（`2.04× / 1.80× / 1.45×`），TP8 达到 `7,522 / 10,856 / 10,679 tok/s`（`3.23× / 3.04× / 2.54×`），Qwen3.5-0.8B 与 2B 分别达 `2.29× – 3.03×` 与 `1.63× – 2.29×`；Qwen3-0.6B（1K/4K/16K）与 Qwen3-30B-A3B MoE（1K/4K）分别为 `2.59× / 1.72× / 1.08×` 与 `1.74× / 1.34×`。

![Prefill 吞吐对比：Qwen3.8-27B TP4/TP8 与 Qwen3.5-0.8B/2B](docs/assets/prefill-throughput.png)

![Prefill 吞吐对比：Qwen3-0.6B 与 Qwen3-30B-A3B MoE](docs/assets/qwen3-prefill.png)

## 整体架构

```text
OpenAI-compatible clients
             |
             v
Rust frontend: HTTP / tokenizer / chat templates / reasoning & tool parsers
             |
       ZMQ + MessagePack
             |
             v
C++ backend: Transport -> Scheduler -> ModelRunner
                                          |
                     model runners + CacheRunner + CacheParticipants
                     (SlotMap / GdnStatePool / DFlash2 Drafter / JointCache)
                                          |
                                          v
                          Forch: C++20 tensors / ops / graphs
                                          |
                                          v
                              CANN GE / HCCL -> Ascend NPU
```

Rust 前端基于 [vLLM Rust 前端](https://github.com/vllm-project/vllm)，负责 HTTP、
分词、聊天模板、思考链与工具调用解析及流式输出。JittorInfer 的 C++ 后端实现模型执行与请求调度，
使用兼容 vLLM engine-core 的通信协议，**不启动 vLLM Python 推理引擎**。
单卡为两个协作进程；TP 模式为一个 Rust 前端和多个 C++ 后端 rank。

### Forch：面向昇腾的核心计算图框架

Forch 是 JittorInfer v0.2.x 的核心 C++20 张量与计算图框架。模型通过张量运算和神经网络模块描述计算，
由 Forch 将计算图映射到 CANN GE，并行编译、共享 workspace 加载并重复执行。

相较 v0.1.0 在 llama.cpp / ggml 上适配昇腾的方式，v0.2.x 重点优化了
**模型表达、后端对接与扩展的组织方式**：

| 方面 | v0.1.0：ggml 适配 | v0.2.x：Forch 核心框架 |
| --- | --- | --- |
| 模型表达 | 在 llama 图构建与 ggml 后端中适配执行路径 | 使用 C++ 张量与模块接口组合模型，各模型 Runner 管理图与执行 |
| GE 对接 | 在 ggml CANN 后端维护逐算子与 GE 路径 | 由 Forch GE 后端统一处理算子映射、并行图编译、共享 workspace 与运行时资源，隔离 CANN ABI 细节 |
| 异构模型状态 | 扩展既有 llama 执行与缓存体系 | CacheRunner 统一执行与共享寻址，经 `CacheParticipant` 组合 KV、MLA、GDN 状态池与 DFlash2 草稿环形缓存 |
| 权重加载 | 使用 GGUF 模型文件 | 直接加载 Hugging Face safetensors，通过内存映射读取权重 |

这种分层让模型接入不必改动公共调度逻辑，算子优化也可以在 Forch 中独立实现和验证。
例如 Qwen3.5 / 3.8 的 full attention、GDN 状态块池、视觉编码与 DFlash2 草稿模型由同一个模型 Runner 经 `CacheParticipant` 协同编排，
不要求所有模型共享相同的缓存结构。详细设计见 [后端架构](docs/architecture.md)。

## 开发与文档

| 入口 | 内容 |
| --- | --- |
| [backend/models/](backend/models/) | 模型配置、计算图与 Runner；在 [loader.hpp](backend/models/loader.hpp) 注册新模型 |
| [后端架构](docs/architecture.md) | Scheduler / ModelRunner / CacheRunner 分工、请求生命周期与模型扩展 |
| [KV cache 与 attention](docs/kv-cache.md) | 共享寻址、分页存储、GDN 检查点策略、三池联合前缀复用与算子方案 |
| [配置参考](docs/configuration.md) | `model_options` / `engine` / `frontend` / `transport` / `generation` 字段与约束 |
| [测试与验证](docs/testing.md) | 主机回归、NPU 数值检查与完整模型服务验证 |
| [Docker 使用](docs/docker.md) | 预构建镜像的单卡 / TP2 部署、设备挂载与接口验证 |
| [LiteLLM Compose](docker/litellm/README.md) | 网关、管理页面、模型路由、密钥和数据库持久化 |
| [HMPI](docs/hmpi.md) / [Tensor Parallel](docs/model-tp.md) | 多进程环境、设备选择与模型切分 |
| [通信协议](rust-frontend/ENGINE_PROTOCOL.md) | Rust 前端与 C++ 后端的 wire 格式 |
| [Forch](forch/) / [Rust 前端](rust-frontend/) | 核心计算图框架与服务前端子模块 |
| [评测工具](script/benchmark/README.md) | inference-benchmarker 性能测试与 OpenCompass 正确性评测 |

模型接入、算子优化和服务开发分别从模型目录、Forch 和 Rust 前端进入。
后端提供直接驱动 Runner 的模型调试入口，以及分页与前缀缓存、抢占重算、投机采样、attention 和
TP 契约检查；NPU 测试覆盖数值参考与完整模型服务流程。验证方法见 [测试与验证](docs/testing.md)。

## 交流与贡献

欢迎通过 [Issues](https://github.com/Jittor/JittorInfer/issues) 反馈部署问题，
通过 [Pull Requests](https://github.com/Jittor/JittorInfer/pulls) 贡献模型适配、
算子优化、测试与文档。提交问题时请附上硬件型号、CANN 版本、模型与部署配置及相关日志。

感谢所有 [贡献者](https://github.com/Jittor/JittorInfer/graphs/contributors) 对项目的支持。
项目的发展借鉴和使用了 [llama.cpp](https://github.com/ggml-org/llama.cpp)、
[ggml](https://github.com/ggml-org/ggml)、[torchair](https://github.com/Ascend/torchair)、
[vLLM](https://github.com/vllm-project/vllm) 等开源项目的思想与代码。

## 许可证

JittorInfer 使用 [MIT License](LICENSE)。子模块及第三方依赖遵循各自的许可证，
模型权重遵循对应模型的许可条款。
