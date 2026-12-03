# KV cache 与 attention

本文描述 `backend/cache/` 与 `models/common/` 的 cache、attention 方案和分页前缀
复用。组件关系见 [后端架构](architecture.md)，配置字段见 [配置参考](configuration.md)。

## 分层

token cache 的寻址状态在每个 runner 中只有一份：所有层的 K/V、MLA latent/RoPE
使用同一组物理行号，但各 Pool 的设备数据仍独立存储。GDN state/conv 则使用独立的
槽到状态块映射，不参与 token 页表。默认每槽独占一块；开启快照时由块池管理。

| 层次 | 文件 | 负责 |
|---|---|---|
| `SlotMap` | `cache/slot-map.hpp` | 槽游标、逻辑位置到物理行的映射、padding 落点、块表；分页时持有唯一的 `PageManager`、前缀 hash、引用计数和用量 |
| `AttentionMetadata` | `cache/attention-metadata.hpp` | 每个 token 预算一组图占位符；每步生成一次 scatter 写入行、mask、长度和块表，供所有层共享 |
| `GDNMetadata` | `cache/gdn.hpp` | GDN 层共享的 conv 行映射、padding valid、可选状态读写块号 |
| `GDNSnapshotManager` | `cache/gdn-snapshot-manager/` | 所有 GDN 层共享的快照决策、恢复与读写切换；组合独立 PageManager 管理状态块 |
| `Pool` | `cache/pool.hpp` | 一块设备张量及其占位符，提供 scatter / overwrite / zero_row，不知道寻址 |
| 语义 cache | `cache/full-attention.hpp`、`mla.hpp`、`gdn.hpp` | 每层持有自己的 Pool，按共享写入行写入并返回池视图 |

| 语义 cache | 存储 | 用途 |
|---|---|---|
| `FullAttentionCache` | K、V 两个 Pool（几何可不同） | Qwen3、Llama、Qwen3.5 full 层；DeepSeek eager 参考 |
| `MLACache` | latent、k_pe 两个 Pool | DeepSeek absorbed MLA |
| `GDNCache` | state、conv 两个 Pool，每状态块一行 | Qwen3.5 GDN 层 |

`SlotMap` 有两种实现：

- `DenseSlotMap`：每槽一段连续行。`block_size=0`（eager）时 padding 写到池尾的
  dump 行；`block_size>0` 时每槽对齐到块并留 guard 区，块表是图常量。
- `PagedSlotMap`：物理行为 `[dummy 页 | 数据页 | padding 页]`，数据页按需分配，
  块表每步作为运行时输入。

## 一步的顺序

调度器先通过 `runner.can_run` 探测容量，成功后才调用 `CacheRunner::step`：

```
Scheduler: runner.can_run → SlotMap.can_fit（纯探测，不够则抢占并重新规划）
CacheRunner.step: pack → reserve（分配本步页）
                      → feed（写入行、mask、长度、块表、各层池）→ run → commit
```

mask 和块表读取真实物理映射，必须在 reserve 之后生成；`commit` 推进游标，并且只在
图成功写入之后发布完整块的 hash。`can_fit` 不分配、不 pin 页面，成功后必须执行
同一计划。

## Attention 方案

`cache::AttentionType` 是并列的执行方案。布局、mask 与存储寻址在算子内部耦合，
不再拆分：

| 方案 | Query 排布 | KV 读取 | 输入 | 用途 |
|---|---|---|---|---|
| `Eager` | compact 或按槽排布（Qwen3.5/3.8） | 整个池 | FP32 加性 mask `[T, rows]`，与打包方式一致 | 参考路径 |
| `DenseFIA` | compact，视为一条序列 | 整个池 | INT8 mask `[T, rows]` | 消融对照 |
| `TND` | compact + dummy 序列 | 块表 | 累积 Q 长度、KV 长度、causal 模板 | fused prefill |
| `TokenBSND` | compact，每 token 视作单 query batch | 逐 token 块表 | 每 token KV 长度 `cursor+i+1`，无需 mask | 备选单 query 紧凑 prefill |
| `BSND` | 每槽固定 k 行 | 连续槽视图 | 每槽 KV 长度；k>1 时逐 query mask | dense fused decode / Qwen3.5 |
| `PagedBSND` | 每槽固定 k 行 | 块表 | 每槽 KV 长度；k>1 因果场景使用常量 causal mask，非因果/滑窗显式传 mask | 分页 fused decode / verify / Qwen3.5 |

runner 选择方案：`fuse_attention=false` 时全部 Eager；否则 prefill 用 TND，decode
按存储选择 BSND 或 PagedBSND。Qwen3.5 prefill 紧凑打包，full 层在
`head_dim ∈ {64, 128, 192, 256}` 时使用 TND；decode 仍按槽排布。

模型只调用两个分派入口（`models/common/attention/attention.hpp`）：
`full_attention(type, ...)` 和 `mla_attention(type, ...)`。eager GQA 参考实现在公共
`eager-attention.hpp`；DeepSeek 的展开式 eager MLA 依赖权重，留在模型中。
模型与公共 attention 的分工见 [attention 分层](../backend/models/common/attention/README.md)。

### 布局细节

- 池是 token-major `[rows, N*D]`。TND / PagedBSND 把它 reshape 为
  `[blocks, 128, N*D]`；BSND 视为 `[B, stride, N, D]`。不做每步全池重排。
- 每槽逻辑步长 `stride = (n_context / 128 + 1) * 128`，块表列数为 `stride / 128`，
  其中除法为整数除法；分页存储未分配的列指向 dummy 页 0，dense 块表固定映射到槽区间。
- TND 的序列维固定为 `B_max + ceil(T / 32)`（`B_max = max(decode_num_seqs)`）：
  前 `B_max` 条对应各请求槽，图尾 padding 拆成最多 32 行的 dummy 序列，使累积 Q 长度
  等于图宽度 `T`；dummy 只读块 0，写入落 padding 区。
- 空槽在 BSND 图中仍占行，有效可见 KV 长度为 1。分页读 dummy 页 0，dense 读该槽
  第一行；写入走独立 padding/guard 区，输出丢弃，游标不推进。
- MLA decode：分页时使用独立长度、不加 mask；dense 时用统一 scan 长度加逐槽 mask，
  规避 CANN 的 split/merge 路径。
- BF16 TND 使用 `inner_precise=0` 以进入 CANN910 的 SplitFuse 路径（支持至
  `head_dim=256`）；FP16 TND 保持 `inner_precise=2`，避免 CANN910 默认值在 Llama 上
  生成不存在的 tiling key，编译成功但首次执行失败。

### Qwen3.5 GDN

- fused GDN 的 prefill 使用 ChunkGDR，图宽度为 `T = prefill_graph_num_tokens`，
  序列维固定为槽池上限 `B_max = max(decode_num_seqs)`（不随 `decode_num_seqs` 小档位
  分裂），真实 token 按槽连续排列。单请求可占用剩余总预算，不要求每槽固定 k 行。
- `actual_seq_lengths` 是逐序列长度，尾部 padding 加在最后一个活跃槽的长度上，
  保证长度之和等于图宽度。进入 ChunkGDR 前将 padding 的 Q/K/V、beta、g 清零，
  使 padding 不推进 state。这个长度仅用于算子，游标、KV 和 conv history 仍按
  真实 token 数更新。
- 零长度槽的 ChunkGDR 输出 state 可能被内核清零，写回前用 active mask 选择
  旧 state；conv 写索引在零 token 时也保留原历史。padding 不改变空闲请求状态。
- decode 继续使用 RecurrentGatedDeltaRule，每槽一行。每槽持有一个当前状态块，
  prefill 不再按 token 数复制 state。full-attention 层分别使用 TND prefill
  （BF16 下 `inner_precise=0` 支持至 `head_dim=256`，如 Qwen3.5）和 BSND/PagedBSND
  decode；未开启融合时使用 eager。
- `TokenBSND` 作为备选单 query 方案保留：将 `[T,H,D]` query reshape 成 `[T,1,H,D]`，
  每行复制所属请求的块表并以 `cursor+i+1` 为 KV 长度，不具有多 query prefill 内核的
  块内 KV 复用。
- 写回 scatter 只有注册为图输出才执行，且必须折叠成一个输出（GE 的 OutputCopy
  按输出个数收费）。槽清零图必须在主图之前编译，否则 TBE 编译子进程会崩溃。
- 未命中快照时，state/conv 在新请求准入时清零；释放槽只更新宿主簿记。
- `fused_gdn_attention=false` 时使用 FP32 eager 递推与 FP32 state，只编译每槽
  1 token 的图。

## 分页与前缀复用

`PageManager`（`cache/page-manager/`）管理物理页元数据、引用计数、无 hash 空闲页
和 hash 索引；LRU、LFU、FIFO 各一个文件。有引用的页不能淘汰，无 hash 的空闲页优先
分配。引用归零的页保留 hash，直到真正被复用才删除索引。

- hash 链：SHA-256（`utils/sha256.hpp`）覆盖版本域、父 digest、块大小、token 数和
  token id，固定小端编码。
- 准入：`attach_prefix` 逐块计算链式 hash 并 acquire，首个 miss 即停止。只复用
  prompt 最后一个 token 之前的整块，保证仍有输入产生 logits。
- 发布：`commit` 收到按槽分组的真实 token，补满一块后才 publish；padding 不参与。
- 多模态请求在覆盖图片的块中追加内容摘要和相对偏移；Qwen3.5 仅在开启状态快照时复用。
- 数据页数 `num_pages` 是每个 rank 的共享页编号预算，默认刚好容纳一个最大上下文；
  每层各数据 Pool 都有相应的物理页，共享的是映射而不是不同层的 K/V 内容。

### GDN 前缀快照

Qwen3.5/3.8 的 `engine.kv_cache.gdn_cache_blocks > 0` 启用状态块池。`GDNSnapshotManager`
组合独立的 `PageManager`，复用块分配、引用计数、hash 索引和 LRU/LFU/FIFO
淘汰策略；它与 KV 页池的分配器实例独立。
所有 GDN 层的 state 和 conv history 共用状态块号，一个快照同时覆盖两者。

每步先固定读块号；若读块已发布为快照，就分配新写块，否则允许原地更新私有块。
图中 gather 得到按槽排列的 state/conv，计算后 scatter 到写块。整步成功后才切换
槽映射并发布新 hash。快照保留原地址，不另做保存快照的设备拷贝；每步仍有
读取、写回的 gather/scatter 开销。多个请求可共享一个只读快照，但写块各自独立。
最多同时需要 B 个旧块和 B 个新块，因此总块数至少为 2B；已引用块不能淘汰。

KV 每个完整 token 块都可发布；GDN 只能在一次实际执行结束时得到最终状态。
checkpoint 位置由 `GDNSnapshotManager` 的具体策略决定，runner 通过
`next_checkpoint(slot)` 透传绝对位置。调度器在选图前用 checkpoint 距离限制各槽的可推进长度，
选图和分配共用该上限。无 checkpoint 时正常执行。

检查点落盘由独立的策略接口 `GDNCheckpointPolicy`（`cache/gdn-snapshot-manager/policy.hpp`）决定，
内置三种策略，通过 `engine.kv_cache.gdn_checkpoint_policy` 选择：

- **`aligned`（缺省）**：`AlignedCheckpointPolicy`，prefill 请求对齐到 prompt 最后一个 token 之前的完整 KV 块边界 `last_prefix_position()`，并在每个自然落地的完整 KV 块边界（含 decode / 投机解码）保存快照。
- **`interval`**：`IntervalCheckpointPolicy`，配合正整数 `gdn_checkpoint_interval`（`block_size` 的倍数，省略 policy 但设置了正值 interval 时自动推导），prefill 仅对齐到 `interval` 倍数并在间隔点保存；投机解码单步跨过间隔边界（如 `2046 → 2050` 跨过 `2048`）时，在释放落选块前发布中间位置 `blocks[j]` 的精确状态。
- **`prompt_end`**：`PromptEndCheckpointPolicy`，prefill 对齐到 `last_prefix_position()` 且**仅在该位置保存 1 个快照**；chunked prefill 的中间块边界与 decode / 投机解码跨过的后续块边界均不落盘，将每条请求的 GDN 快照占用稳定在 $O(1)$ 块（1 条 200K 请求仅占 1 块而非 97 块），适合长上下文与多轮会话场景（`example_qwen3_8_dflash2_tp2/tp4.json` 默认采用）。

以 `block_size = 128`、最大 prefill chunk = `2048`、一条 **10,000 token prompt**（`last_prefix_position = 9,984`）+ **600 token decode**（`10,000 → 10,600`）为例，三种策略的落盘行为对比如下：

| 阶段 / 场景 | `aligned` | `interval(2048)` | `prompt_end` |
|---|---|---|---|
| Prefill 中间块（`2048, 4096, 6144, 8192`） | 全部保存（4 块） | 对齐并全部保存（4 块） | 不保存（0 块） |
| Prompt 尾边界 `9984`（`last_prefix_position`） | 对齐并保存（+1 块） | 不对齐、不保存（0 块） | 对齐并保存（+1 块） |
| Decode 阶段（`10000 → 10600`） | 每 128 token 保存：`10112, 10240, 10368, 10496`（+4 块，高频 COW） | 仅跨过 `10240` 时保存（+1 块） | 不保存（0 块） |
| **该条请求总计占用 GDN 块数** | **9 块** | **5 块** | **1 块** |
| 短 Prompt（如 `1,500` token 4-shot） | 在 `1408` 存 1 块（可命中 1,408） | **0 块**（`< 2048`，0 命中） | 在 `1408` 存 1 块（可命中 1,408） |
| 超长 Prompt（如 `128K` / `200K`） | 64+ / 97+ 块（叠加 decode 更多） | 64 / 97 块（易洗空 GDN 池） | **严格 1 块** |
| 跨请求共享公共 System Prompt（后缀不同） | 命中公共前缀边界 | 命中公共前缀内最大 `2048` 倍数 | 未命中（仅缓存完整 prompt 尾） |

准入选择“完整 KV 前缀仍在、且同一 hash 的 GDN 快照（及启用 DFlash2 时草稿 2048 滑动窗口尾部 16 块）仍在”的最深位置。某个中间
KV 块没有 GDN 快照不妨碍命中更深快照；任一池缺失都会回退到较短的联合命中，必要时从头计算。
三池通过 `JointCacheCoordinator`（`cache/joint-cache.hpp`）协同淘汰：任一池淘汰缓存块时，
其余池中不再可复用的无引用块（GDN 快照或孤立草稿窗口块）立即经 `PageManager::discard_unreferenced`
退回 `unused_` 空闲表优先复用，避免死块挤占活跃前缀。`Qwen35Runner` 周期性以 `[prefix]` 打印联合命中率、
GDN/草稿降级次数以及三池淘汰与协同丢弃计数。模型权重与图固定
期间可复用纯文本及具有完整像素负载的单帧图片请求。Qwen 视觉输入层在校验图片与占位区间后，
按图片计算完整像素负载、grid、视觉 token 数、像素 dtype/shape、embedding mask 等
内容摘要，生成 `(offset, length, digest)` 区间。图片摘要不包含请求内绝对位置或
前端 identifier；相同内容使用不同 identifier 也可共享，不同像素使用相同 identifier
不会误命中。缺失像素或不支持的模态不查询、不发布前缀。

`SlotMap` 持有轻量区间副本，查询和提交都调用 `prefix-hash.hpp` 的同一套 hash
逻辑：只有与当前块相交的图片才追加 `(图片摘要, 图片起点 - 块起点)`；跨块图片在
每个相交块中使用同一摘要与不同偏移，偏移可以为负，一块多图时按位置加入多组。
图片之前的完整文本块保持原有 hash，因此可以跨不同图片请求、或与纯文本请求共享。
图片之后的块通过父 hash 继承图片区别。GDN 沿用 KV 的完整 hash，仍要求恢复位置
同时有 KV 和状态快照；PageManager 不处理图片布局。

视觉模型仍须在准入时重建完整请求的 MRoPE 位置；命中图片内部时，为未缓存部分
重新执行视觉编码，命中完整图片之后时可跳过该图片的编码。图片变化只使首个覆盖
该图片的块及后续块失效，不影响此前完整文本/图片块的复用。
这属于公共缓存接口兼容，不会自动给纯文本模型加入视觉编码能力。

`reset_prefix_cache` 在存在已准入请求时返回 `false`；空闲时同时清空 KV 前缀和
状态快照。未开启块池时保留原有按槽存储与不复用前缀的行为。

#### 扩展快照策略

`gdn-snapshot-manager/base.hpp` 定义 runner 使用的抽象接口
`GDNSnapshotManager`；`policy.hpp` 定义纯位置决策策略接口 `GDNCheckpointPolicy`
及内置实现（`AlignedCheckpointPolicy`、`IntervalCheckpointPolicy`、`PromptEndCheckpointPolicy`）；
`aligned.hpp` 的 `AlignedGDNSnapshotManager` 组合 `PageManager` 与 `GDNCheckpointPolicy`，
专注负责准入、不可变快照的 COW 读写切换、投机多块预留与发布/释放；
`gdn-snapshot-manager.hpp` 提供策略工厂与 `make_gdn_snapshot_manager` 入口。

新增不同生命周期或存储方案时，直接实现 `GDNSnapshotManager` 的公共接口并注册工厂。
如果只改变块对齐方案的检查点位置或保存条件，实现 `GDNCheckpointPolicy` 的两个 const 方法并注入 `AlignedGDNSnapshotManager` 即可，无需继承管理器或触碰物理块：

- `next_checkpoint(context)`：返回策略期望的下一个绝对位置或空值；位置必须
  大于已提交游标、对齐 KV 块，且在 prompt 最后一个 token 之前。它不接收预算，
  不产生副作用；调度器可能重复查询。
- `should_save(context)`：决定当前完整执行终点是否保存。上下文包含槽号、
  已提交位置、prompt 长度、KV 块大小和上次保留／恢复的快照位置。

`AlignedGDNSnapshotManager::commit` / `commit_speculative` 检查 KV 游标已按本步 token 数提交；
只有可复用请求的非空执行在完整 KV 边界上才调用 `policy_->should_save(context)`。图执行成功仍是调用方
必须遵守的前置条件。

`GdnStatePool`（`models/qwen3.5/gdn-state-pool.hpp`）以 `CacheParticipant`
身份注册到 `CacheRunner`，持有 `GDNMetadata`、可选的 `GDNSnapshotManager`、
各层 `GDNCache` 及 reset/COW 辅助图，与 full-attention 的 `SlotMap`／
`AttentionMetadata` 同步参与准入、容量探测、预留与喂输入、提交和重置。
每层 `GDNCache` 负责自己的设备 Pool 与 gather/scatter；manager 不持有设备张量。

## 对外报告

- `kv_cache_usage`：被请求引用的页占比（dense 存储按已用 token 折算）。
- `prefix_cache_stats`：自上次上报以来的请求数、查询 token 数和命中 token 数；
  抢占重算计入 `preempted_*`。最后一个请求结束、取消和空闲 reset 之后也会上报。
- `reset_prefix_cache`：分页缓存仍有请求持有页时返回 `false`，无引用时清空所有 hash
  并返回 `true`；dense 路径没有可复用前缀，直接返回 `true`。当前不支持清掉 running
  requests 的变体。HTTP 管理端点需启用 `VLLM_SERVER_DEV_MODE=1`。
- ReadyResponse 的 `num_gpu_blocks` / `block_size` / `kv_cache_size_tokens` 来自
  `SlotMap::info()`。

### 前端统计

后端按现有前端协议发送 `kv_cache_usage`、`prefix_cache_stats` 和
每请求的 `prefill_stats`，不扩展前端字段或指标。
前端 `/metrics` 的 `vllm:kv_cache_usage_perc` 为 `0～1` 的 KV 活跃占用率，
周期日志以百分比展示。现有协议没有独立的 GDN 占用率字段。

前缀命中率保持独立统计。命中率按 token 计：命中 token 数 / 查询
prompt token 数；混合模型只计 KV 与 GDN 能共同恢复的有效前缀，包含正确 hash
匹配的图像区间。抢占重算的 `preempted_*` 不计入普通请求命中率。
日志显示当前统计周期的命中率，Prometheus 可计算滚动窗口：

```promql
sum by (model_name, engine) (rate(vllm:prefix_cache_hits_total[5m]))
/
sum by (model_name, engine) (rate(vllm:prefix_cache_queries_total[5m]))
```

无查询的窗口分母为 0，面板应显示无数据，而非把它解释成未命中。
流式/非流式响应的 `usage.prompt_tokens_details.cached_tokens` 则是该请求
首次准入时实际复用的 token 数，抢占重算不会改写这份原始统计。
