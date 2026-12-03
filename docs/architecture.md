# 后端架构

JittorInfer 由两个进程组成：Rust 前端（`rust-frontend/`）提供 OpenAI 兼容 HTTP API、
tokenizer 与 chat template；C++ 后端（`backend/`）冒充 vLLM engine core，负责模型、
图编译与批量推理。两者通过 ZMQ + MessagePack 使用 vLLM 的 engine-core 协议通信，
wire 格式以 [`rust-frontend/ENGINE_PROTOCOL.md`](../rust-frontend/ENGINE_PROTOCOL.md)
为准。代码命名空间仍是 `finer::`（项目更名的历史遗留，勿批量改名）。

本文描述后端组件与请求生命周期；KV cache 与 attention 见 [KV cache](kv-cache.md)，
配置字段见 [配置参考](configuration.md)，多卡见 [Tensor Parallel](model-tp.md)。

## 组件与依赖

```
bin/engine_server.cpp            装配：解析配置、MPI、握手、主循环
  │           │
  ▼           ▼
Transport   Scheduler ─────────► ModelRunner（执行接口）          engine/
（wire）    （请求语义）               ▲
                          CacheRunner（公共执行流程）             models/common/runner.hpp
                            Qwen3 / Llama / DeepseekV2 / Qwen35 Runner   models/<name>/
                                 │
                                 ▼
                          SlotMap / AttentionMetadata / 各层 cache   cache/
```

依赖单向：`bin → server → engine`，`models → engine, cache → forch`。
engine 不知道任何具体模型，server/bin 不出现 `forch::Tensor`。

| 组件 | 位置 | 负责 | 不负责 |
|---|---|---|---|
| `Transport` | `server/transport.hpp` | ZMQ DEALER/PUSH、msgpack 编解码、两段握手；TP 时 rank0 收发并广播 | 理解请求含义 |
| `Scheduler` | `server/scheduler.hpp` | 槽状态机、等待队列、选图与 token 分配、抢占与重算、CPU 采样、统计上报 | 张量、图、cache 物理布局 |
| `ModelRunner` | `engine/model-runner.hpp` | scheduler 可见的执行契约：`GraphInfo` 表、`admit_request` / `next_checkpoint` / `can_run` / `step` / `reset_slot` / `kv_cache_info` / `reset_prefix_cache` | 采样、请求策略 |
| `CacheRunner` | `models/common/runner.hpp` | GE backend、图编译与执行、共享 cache 寻址、每步输入准备与 cache 生命周期调用 | 模型数学 |
| 具体 runner | `models/<name>/runner-*.hpp` | 加载权重、建层 cache、声明模型图；特殊设备步骤（如 GDN 槽清零） | 重复实现公共 step 流程 |
| `RunnerLoader` | `models/loader.hpp` | 唯一的 `model_type → runner` 注册表 | |
| `Sampler` | `engine/sampler/` | 温度 → top-k → top-p；使用调用方传入的 RNG | 保存请求 RNG（由 scheduler 持有和播种） |

scheduler 与 runner 只交换纯数据：`GraphInfo`（图名、总 token 预算、每槽上限）、
`SlotStep`（每槽起始位置与本步 token）、`StepOutput`（每槽 top-k `vals` / `indices`），
投机解码另有 `DraftOutput`（候选与相邻对分数）。
scheduler 看不到张量或物理页号。`next_checkpoint(slot)` 返回 cache 策略期望的
下一个 checkpoint 绝对位置（可为空），不接收预算、不分配资源。scheduler 仅在
本步可用预算能到达该位置时截断，否则保持原分配量继续推进。`OutputSink` 抽象输出与 TP 协调，生产实现是
`Transport`，测试使用记录输出的实现。

## 静态形状

每个 runner 在启动时编译固定形状的图，之后不再重建：

- Qwen3（含 MoE 和 VL）、Llama、DeepSeek V2：prefill 容量由
  `engine.prefill_graph_num_tokens` 指定（支持正整数或数组）；decode 图按
  `engine.decode_num_seqs` 各档编译，每槽 1 token，多档时通过紧凑活跃槽映射共享同一页池。
- Qwen3.5/3.8：decode/verify 支持 `decode_num_seqs` 多档；fused GDN prefill 用
  ChunkGDR，支持 `prefill_graph_num_tokens` 多档，每张图内真实 token 按槽紧凑排列，
  共享总预算，无固定每槽上限。FP32 eager GDN 参考路径也编译独立的 prefill 图，每槽每步处理
  1 个真实 token。另有设备槽清零图（以及开启块池原地 decode / 投机解码时的 COW 复制图），
  多模态模型可通过 `vision_canvases` 配置多档视觉图。启用投机解码时按 `decode_num_seqs`
  与 `engine.draft.num_draft` 一一配对编译各档 verify 图与草稿图（`num_draft[i] == 0`
  的档位编译普通单 token decode 图），GDN 直接在统一块池原地更新（开启投机解码要求 `gdn_cache_blocks > 0`），
  无需额外 scratch 池或 commit 图；草稿 KV 使用独立的分页滑动窗口环形池（`DraftKVRing`，
  2048 窗口每槽 18 块 / 2304 行），与目标 `kv_cache.num_pages` 解耦。

容量和档位数量均由 config 决定；框架不规定 4K 上限或自动生成档位。

**Prefill 图的尺寸与 `lm_head` 前置抽取**：prefill 图只按
`prefill_graph_num_tokens` 对总 token 预算 `T` 分档，序列槽维不随
`decode_num_seqs` 小档位分裂，统一固定为槽池上限
`B_max = max(decode_num_seqs)`（TND 为 `B_max + ceil(T / 32)` 条序列，
GDN `ChunkGDR` 按 `B_max` 读写 state/conv）。当 compact prefill 图满足
`T > B_max` 时，`CacheRunner` 会传入 `ForwardInputs::output_indices`
（`INT64 [B_max]`），模型在 `lm_head` 之前通过
`select_output_hidden(hidden, in.output_indices)` 仅抽取每个活跃槽最后一行
隐状态（空闲槽安全取第 0 行并在 `read_topk` 时忽略），使 `lm_head`、
`TopK`（含 TP `all_gather`）和 D2H 只作用在 `[B_max, ...]` 上，避免大词表
模型在宽 prefill 中物化 `[T, vocab]` logits。`T <= B_max` 的小 prefill 图、
decode 图和 verify 图不做抽取；构图期强校验开启抽取的图输出行数必须等于
`B_max`，且保持 `TokenBatch::output_rows` 的原始 `[0..T)` 偏移不变，不影响
多模态和 DFlash2 上下文写入。

每步都填充到图的预算。修改 `n_context`、`decode_num_seqs`、`prefill_graph_num_tokens`
或 KV 配置都需要重启。

## 请求生命周期

```
前端 Add（两帧：类型字节 + msgpack）
  → Request::from_msgpack（wire 解不通 → Error 结束）
  → Scheduler::handle_add：填采样默认值；拒绝空 prompt 和超出 n_context 的 prompt
  → 空闲槽且未在排空 → admit_to_slot，否则进入 waiting_
      admit_to_slot → runner.admit_request → cursor = cache_hint_len（命中的整块前缀）
  → step() 循环：
      1. 游标到达 n_context 的槽以 length 结束
      2. 未在排空时，waiting_ 依次准入空闲槽
      3. 选图（静态图优先）并在总预算内分配每槽 token
      4. runner.can_run 不通过 → 抢占最新请求、重新规划
      5. runner.step → 推进游标 → 采样 → 流式输出或结束
  → 结束：stop | length | abort | error，reset_slot 释放槽和 cache 引用
  → 每次状态变化后上报 scheduler stats（含最后一个请求结束后的归零值）
```

### 预算分配与 continuous batching

每步只执行一个阶段。有待处理的 prefill 时，按槽顺序分配 prefill 图的预算，单槽不超过
剩余 prompt、剩余上下文和图的每槽上限。已有 decode 槽保留状态并暂停。全部进入 decode 后，
每槽推进一个 token，投机解码时每槽验证一个完整块。

### 抢占

`can_run` 是无副作用的容量探测。不通过时，scheduler 抢占到达最晚的活跃请求：保留
请求、已生成 token、RNG 与多模态负载，释放其 cache，把 prompt 加已生成 token 作为
重算历史放回等待队列。之后进入**排空**：在所有存活请求结束前不准入新请求，避免
同一请求反复挂接前缀、反复被抢占。重算期间只有历史的最后一行会采样，RNG 不会被
中间行推进。只剩一个请求仍放不下表示配置不变量被破坏，直接报错。

TP 时各 rank 的容量判断取交集，采样结果以 rank0 为准。

### 采样

图内 TopK（`engine.logits_topk`）裁剪 logits。已生成 token 数小于请求的 `min_tokens`
（默认 0）时，CPU 先屏蔽 EOS 和 stop token，再做温度、请求 top-k 和 top-p（投机验证
各位置按 `已生成数 + j` 同步应用）；达到阈值后恢复正常采样与停止判断。计数不包含
prompt，抢占重算保留计数。`ignore_eos` 不影响最低长度屏蔽，前端通过
`_all_stop_token_ids` 保留 EOS 集合。若图内候选全部被屏蔽，请求以 error 结束；需增大
`engine.logits_topk` 并重启。`max_tokens` 和上下文长度仍是硬上限。`sample_logits`
返回从 `indices` 读出的 vocab token id，不是 `vals` 中的位置。RNG 按请求保存，
普通单 token decode 下不会因批组成或抢占重算额外推进；在候选分数与顺序相同的前提下，
相同 seed 产生相同序列。开启投机解码（尤其是按活跃并发切换 `num_draft` 档位）时，
非 greedy 采样的 RNG 消耗取决于接受轨迹与档位宽度。不同图/批形状可能有浮点误差或
TopK 并列顺序差异，不能承诺任意运行逐 token 相同。

## 投机解码（DFlash2）

配置见 [`engine.draft`](configuration.md#enginedraft投机解码)。没有槽在 prefill 时，
每个 decode 步对每个请求验证固定 N 个草稿 token：

```
plan（decode 槽每槽 N+1 行，只选 verify 图）→ can_run
  → runner.propose：预留本步页面，跑草稿图，返回每槽候选与相邻对分数
  → CPU 选择器游走（请求 RNG），TP 时以 rank0 的草稿为准
  → runner.verify：verify 图跑 [anchor, d1..dN]，每行输出 top-k，提交推迟
  → CPU strict / rejection 验证（`server/speculative.hpp`），rank0 结果为准
  → runner.accept：保留每槽被接受位置对应的统一池块号，释放落选块，
    零拷贝提交 anchor 加被接受的 a 个草稿的 KV 与 GDN 快照；游标前进 a+1，输出 a+1 个 token
```

`GraphInfo::kind` 标记图的用途，Verify 图的块宽为 `max_tokens_per_slot`。`step` 总是立即
提交；投机步走 `propose` / `verify` / `accept`，`verify` 的 `StepOutput::rows` 给出每槽结果
行数，提交推迟到 `accept`。接近 `max_model_len` 时 scheduler 在同一张 Verify 图上用 `step`
每槽跑 1 个 token。

`CacheRunner` 只直接管理 `SlotMap` 与 `AttentionMetadata`；其余每槽状态以
`CacheParticipant`（`models/common/participant.hpp`）按注册顺序参与容量探测、预留与喂输入、
提交、准入（前缀 hash 链 filter）和重置。Qwen3.5 依次注册 `GdnStatePool`（GDN 状态池、
快照块池、reset/COW 图）、DFlash2 `Drafter`（草稿 KV 环形池与草稿图）和
`HybridPrefixCache`（三池协同淘汰与 `[prefix]` 统计，需最后注册以观察同一步各池的发布）。
参与者通过 `RunnerServices` 注册与执行自己的辅助图。

- 草稿模型复用目标的 embedding 与 LM head。草稿 attention 的上下文 K/V 只依赖目标
  第 `target_layer_ids` 层的隐状态，所以目标的 prefill/decode/verify 图顺带计算并写入草稿
  KV pool，隐状态不回传 host。分页融合路径下草稿 KV 由独立的 `DraftKVRing`
  （`models/dflash2/draft-kv-ring.hpp`）管理：每槽只保留尾部滑动窗口内的 `<= 18` 个
  128-token 页（2048 窗口，2304 逻辑行），长 prefill 中落出窗口的旧 token 路由至互不重复的
  padding 行；草稿图使用固定的 `[b, 18]` 块表与 `[b, 1, W, 2304]` 移位掩码（与 `n_context`
  无关）。前缀复用遵循与 GDN 快照一致的联合命中契约：仅当目标 KV、GDN 快照与草稿窗口的
  尾部 16 块全部命中时才跳过前缀，任一草稿窗口块被淘汰则回退冷重算；同时通过
  `JointCacheCoordinator`（`cache/joint-cache.hpp`）协同三池淘汰（任一池淘汰后立即将另两池中
  孤立的无引用块退回 `unused_` 空闲表），并配合 `engine.kv_cache.gdn_checkpoint_interval`
  按固定间隔（如 2048）发布检查点（含投机解码跨界发布）与周期性 `[prefix]` 统计日志。
- GE 会把残差 add 与下一层 RMSNorm 融合成原地更新残差 buffer 的 `InplaceAddRmsNorm`，
  且不保证跨子图分区的读取排在覆盖之前：保留到图末尾再拼接的中间层隐状态会读到更深层的值。
  因此 `fc(cat(h_i))` 按层拆成 `Σ h_i W_iᵀ`，每层隐状态在被覆盖前由自己的矩阵乘消费
  （`DFlash2Model::project_taps`）。新增类似的"抽取中间层"逻辑时要遵守同一约束。
- 草稿 attention 对整个块非因果、带 2048 滑动窗口，由 `DraftKVRing` 生成固定宽度的移位掩码。
- GDN 投机原地更新（`cache/gdn.hpp`）：verify 图直接在统一块池的状态池/卷积池中递推（每活跃槽
  分配 `c-1` 个候选块，分叉已发布快照时触发一次 COW），接受 `n` 行后零拷贝保留胜出块号并释放
  落选块。
- 全注意力 KV 依赖 SlotMap 已有语义：预留 N+1 行、只提交 a+1 行，多出的页面留在槽内。
- 抢占沿用原逻辑。T>0 时投机路径每步消耗的随机数依赖接受情况，抢占重算后的序列仍服从
  目标分布，但不保证与未抢占时逐 token 相同；贪心输出不受影响。

## 多模态

Qwen3-VL 和带视觉编码器的 Qwen3.5 按图片内容和占位区间复用 KV 前缀。
调度器只对与本步相交的图片派发 `encode_vision`。命中点落在图片内部时，runner
重新编码整张图，按绝对 token 位置取出剩余视觉行。Qwen3.5 还需命中同一位置的 GDN 快照。

## 新增模型

1. 在 `backend/models/<name>/` 增加 `config-<name>.hpp`（解析 HF `config.json`）、
   `model-<name>.hpp`（用 `forch::nn` 与 `models/common/` 的 norm、MLP、MoE、RoPE、
   LM head 构图）和 `runner-<name>.hpp`（继承 `CacheRunner`）。
2. 模型 attention 层在投影、norm、RoPE 和 `cache.update` 之后调用
   `full_attention(type, ...)` 或 `mla_attention(type, ...)`，分工见
   [attention 分层](../backend/models/common/attention/README.md)；
   进入 `lm_head` 前必须调用 `select_output_hidden(hidden, in.output_indices)`，
   以遵守宽 compact prefill 图（`T > B_max`）的尾行抽取契约（漏接会在构图期报错）。
3. runner 构造函数：用 `make_owned` 登记 loader 和模型（loader 先登记）；调用
   `create_slot_map`；为每层创建 cache；用 `build_prefill_decode` 或 `build_graph` 建图；
   覆写 `feed_caches`（有设备状态时再覆写 `on_admit`）。
4. 在 `models/loader.hpp` 的 `kRunners` 表加一行。
5. 遵守 `fuse_rope` / `fuse_attention` 和 `n_model_layers`，并保留 eager 参考路径。

## 调试

- `SPDLOG_LEVEL=debug` 打开每请求、每步日志（`[request]`、`[step]`、`[preempt]`）。
- `test_model_forward <config.json> --ids 1,2,3` 不启动前端、直接驱动 runner，
  适合新图冒烟；见 [测试与验证](testing.md)。
- SIGINT 直接 `_Exit(0)`（避免 GE finalize 触发 TBE 子进程错误），SIGTERM 正常退出。

### GE I/O 暂存区

runner 先在调用线程构造各图的 DAG，再由 `engine.graph_build_threads` 个线程
并行构建和编译 GE 图。全部编译完成后，runner 根据 `memory_requirements()` 的最大值
各分配一块共享输入和输出暂存区，随后逐图调用 `load(input, output)`。
主图、GDN reset 和 vision 图串行执行，共用这两块暂存区。
持久 cache 的 Pool 占位符声明为 Device 输入，不占输入暂存区；token、position
及 attention 元数据使用默认 Host 输入，由 Forch 完成 H2D。
`run()` 阻塞返回 Device 输出，runner 在 CPU 采样或读取视觉特征前显式 D2H。
输出在后续图复用暂存区前消费完毕，CPU 保存的数据使用独立 Host 副本。
