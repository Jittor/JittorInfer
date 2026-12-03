# 配置参考

后端与启动脚本读取同一个 JSON 文件，示例见 `backend/config/`。配置由
`bin::Config` 单点解析，各层只读自己的段；调度上限（`max_model_len`、
`decode_num_seqs`）从 `engine` 段复制，保证与编译出的图一致。
推理图在启动时按这些形状编译一次，任何修改都需要重启。

Qwen3.8-27B 的吞吐参考配置见
[`example_qwen3_8_tp.json`](../backend/config/example_qwen3_8_tp.json)（TP2、64 并发）
与 [`example_qwen3_8_dflash2_tp4.json`](../backend/config/example_qwen3_8_dflash2_tp4.json)
（TP4、128K 上下文 + DFlash2 投机解码）：保留 vision 路径（`vision_canvases=[512]`），开启
paged attention、prefix caching、GDN 块池（`prompt_end` 检查点策略）与多档 `decode_num_seqs` /
`prefill_graph_num_tokens`（`engine.optimization` 默认开启 `gdn_inplace_decode` 与 `scatter_nd_decode`）。
不同并发需相应调整 `decode_num_seqs` 和 `gdn_cache_blocks`（常规至少
`2 * max(decode_num_seqs)`；开启 DFlash2 时至少满足
`gdn_cache_blocks >= max_i(max(decode_num_seqs) + decode_num_seqs[i] * (num_draft[i] + 1))`）。
复现固定长度输出的测速时，请在请求中设置 `ignore_eos=true` 和
`max_tokens`；`ignore_eos` 不是此服务配置文件的字段。

配置顶层按归属清晰分层：

- `model` / `model_options`：模型目录与权重/架构静态特例（如 `gdn_param_dtype`、`vision_canvases`）；
- `engine`：C++ 后端图编译、并发、KV/GDN 池、算子优化与投机解码；
- `frontend`：纯前端 `vllm-rs` 接入参数（由 `script/config.py` + `script/run-server.sh` 消费，后端不读）；
- `transport`（可选）：前后端 ZMQ 握手地址与协议版本；
- `generation`（可选）：后端采样兜底默认值（供离线工具 `test_model_forward` 或直连 ZMQ 使用；经 `vllm-rs` HTTP 接入时由前端预先解析）。

```json
{
  "model": "/path/to/hf-model",
  "model_options": {},
  "engine": {
    "n_context": 8192,
    "decode_num_seqs": [1, 4, 16],
    "prefill_graph_num_tokens": [128, 512, 2048],
    "logits_topk": 128,
    "graph_build_threads": 16,
    "tensor_parallel_size": 1,
    "kv_cache": {
      "paged": true,
      "prefix_caching": true,
      "block_size": 128,
      "num_pages": 0,
      "eviction_policy": "lru"
    },
    "optimization": {
      "ge_precision_mode": "auto_bf16",
      "fuse_rope": true,
      "fuse_attention": true
    }
  },
  "frontend": {
    "served_model_name": "qwen3-0.6b",
    "host": "127.0.0.1",
    "port": 8000,
    "engine_ready_timeout_secs": 1800
  }
}
```

## `engine`

| 字段 | 缺省 | 说明 |
|---|---|---|
| `n_context` | 4096 | 单请求最大 token 数（prompt + 生成），即前端看到的 `max_model_len`；游标到达时以 `length` 结束 |
| `decode_num_seqs` | 4 | Decode/verify 图的序列槽数，支持正整数或正整数数组（如 `[2, 8, 64]`）；最大值为请求池大小 |
| `prefill_graph_num_tokens` | 2048 | Prefill 图的总 token 预算，支持正整数或正整数数组（如 `[128, 512, 2048]`），所有 prefill 槽共享 |
| `graph_build_threads` | 2 | 每个 rank 启动时并行构建和编译 GE 图的最大线程数，必须为正。设为 1 时串行编译 |
| `logits_topk` | 2048 | NPU 侧 TopK 裁剪，必须为正；需要全量 logits 时设为模型 vocab size |
| `tensor_parallel_size` | 1 | TP rank 数，须等于 MPI world size，见 [Tensor Parallel](model-tp.md) |
| `n_model_layers` | -1 | 调试用，正值构建前 N 层（不超过模型层数）；非正值为全部 |

`decode_num_seqs` 和 `prefill_graph_num_tokens` 均支持填正整数（单档）或各不相同的正整数数组（多档，自动按升序排列，最大值为池上限）。迁移旧配置时，将 `max_num_request` 改为 `decode_num_seqs`，将 `max_num_batched_tokens` 与旧字段 `prefill_token_budgets` 合并为 `prefill_graph_num_tokens`。

多档 `decode_num_seqs` 要求同时开启 `kv_cache.paged` 与 `optimization.fuse_attention`（Qwen3.5/3.8 还需开启 `fused_gdn_attention`）。调度器在 decode/verify 阶段自动选取能容纳当前活跃序列数的最小档位，并通过紧凑活跃槽映射共享同一份 KV 与 GDN 存储池。多档 `prefill_graph_num_tokens` 优先处理更多有效 token，同分时选较小档。档位完全由 config 指定，不自动扩展。

Prefill 图只按 `prefill_graph_num_tokens` 对总 token 预算 `T` 分档，其序列槽维固定为 `B_max = max(decode_num_seqs)`，不与 `decode_num_seqs` 各小档位做笛卡尔积。当 compact prefill 图满足 `T > B_max` 时，图内会在 `lm_head` 与 `TopK` 前自动抽取各槽最后一个有效 token 的隐状态（`[T, H] → [B_max, H]`），因此宽 prefill 预算不会物化 `[T, vocab]` logits。静态图分档建议取 3–4 档按约 4× 几何递增（例如 `[128, 512, 2048]` 或加 `4096`），下界对齐 `block_size=128`、上界尽量与 `gdn_checkpoint_interval` 成整倍/约数关系，在 padding 开销与编译耗时、GE 图 workspace 显存之间取得平衡。

### `engine.kv_cache`

| 字段 | 缺省 | 说明 |
|---|---|---|
| `paged` | `true` | 分页存储；仅在 `fuse_attention=true` 时生效，eager 路径使用 dense 存储并告警 |
| `prefix_caching` | `true` | 完整块前缀复用；关闭时仍分页但不查询、不发布 hash。Qwen3.5/3.8 还需设置 `gdn_cache_blocks > 0` 才能复用 |
| `block_size` | 128 | 当前只接受已验证的 128 |
| `num_pages` | 0 | 每个 rank 的共享逻辑页编号预算，各层每个数据 Pool 都分配这么多页；不乘 slot 数。0 表示刚好容纳一个最大上下文，显式值也不得小于它 |
| `eviction_policy` | `lru` | 无引用缓存页的淘汰策略：`lru` / `lfu` / `fifo` |
| `gdn_cache_blocks` | 0 | Qwen3.5/3.8 GDN 状态块池总块数；`0` 使用每槽存储，不复用前缀。开启时须至少为 `2 * max(decode_num_seqs)`，并同时开启 `fused_gdn_attention`、`fuse_attention`、`paged` 和 `prefix_caching`；启用 DFlash2 投机解码时强制要求 `gdn_cache_blocks >= max_i(max(decode_num_seqs) + decode_num_seqs[i] * (num_draft[i] + 1))`。单 rank 的设备占用为 `(块数 + 1) * Σ层(state元素数 * 2 + conv元素数 * 2)` 字节（含 1 行不可分配保护行） |
| `gdn_checkpoint_policy` | `aligned`（或 `interval`） | GDN 前缀检查点落盘策略，支持 `aligned`（每个完整 KV 块及 prompt 末尾边界均保存）、`interval`（固定间隔保存，需配合正整数 `gdn_checkpoint_interval`）和 `prompt_end`（每条请求仅在 prompt 最后一个完整 KV 块边界 `last_prefix_position()` 保存 1 个检查点，中间 chunked prefill 边界与 decode 阶段均不落盘，避免长上下文请求洗空 GDN 状态池）。省略该字段且 `gdn_checkpoint_interval > 0` 时自动推导为 `interval` |
| `gdn_checkpoint_interval` | 0 | `gdn_checkpoint_policy = "interval"` 时的固定步长 GDN 前缀检查点间隔（单位 token），须为正且为 `block_size` 的整数倍（如 `2048`）；选择 `aligned` 或 `prompt_end` 时须为 `0` |

页池放不下本步计划时，scheduler 抢占最新请求并重算，详见
[KV cache](kv-cache.md)。按显存和实际并发上下文总量选择 `num_pages`；
`decode_num_seqs × ceil(n_context / 128)` 是所有槽均跑满且无共享时的最坏情况容量，
不是必须预留的下限。较小池通过共享与抢占运行，但可能付出重算代价。

### `engine.optimization`

| 字段 | 缺省 | 说明 |
|---|---|---|
| `ge_precision_mode` | `origin` | GE 精度模式：`origin` / `auto_fp16` / `auto_bf16` / `force_fp16` |
| `fuse_rope` | `false` | 使用融合 RoPE 算子 |
| `fuse_attention` | `false` | 使用 FusedInferAttention：Qwen3/Llama/DeepSeek 为 TND prefill + BSND/PagedBSND decode；Qwen3.5/3.8 full 层按 head_dim 使用 TND 或 TokenBSND prefill，decode 使用 BSND/PagedBSND。关闭走 eager 参考路径 |
| `fused_gdn_attention` | `true` | Qwen3.5 GDN 使用 ChunkGDR prefill、RecurrentGDR decode 与 BF16 state；关闭时为 FP32 eager 递推，要求 `ge_precision_mode=origin`，并在两个独立图中每槽处理 1 个真实 token |
| `fuse_moe` | `false` | MoE 使用融合路由与 grouped matmul |
| `gdn_inplace_decode` | `true` | 单 token、BF16 原生 recurrent GDN 在 decode 步直接原地更新状态池（省略 state Gather/写回；开 `gdn_cache_blocks` 且发生快照分叉时由 `qwen35_gdn_cow` 先做写时复制） |
| `scatter_nd_decode` | `true` | slot-ordered decode 的 GDN 写回与快照 COW 使用 `ScatterNdUpdate` 替代 `ScatterUpdate` |

### `engine.draft`（投机解码）

可选。存在时启用投机解码：decode 阶段按当前活跃并发选取对应的 `decode_num_seqs` 档位与配对的 `num_draft` 个草稿 token。
目前只支持 DFlash2 草稿模型配合 Qwen3.5/3.8 稠密目标模型（如 Qwen3.8-27B）。

```json
"draft": {
  "arch": "dflash2",
  "model": "/path/to/Qwen3.8-27B-DFlash2",
  "num_draft": [5, 5, 4, 3, 1],
  "policy": "rejection"
}
```

| 字段 | 缺省 | 说明 |
|---|---|---|
| `arch` | 必填 | 只接受 `dflash2` |
| `model` | 必填 | 草稿模型目录（HF `DFlash2DraftModel` 检查点），复用目标模型的 embedding 与 LM head |
| `num_draft` | 必填 | 正整数（1–7，广播至所有 `decode_num_seqs` 档位）或与 `decode_num_seqs` 等长的非负整数数组（每项 0–7、至少一项 > 0，`0` 表示该档位退化为普通单 token decode）；每项均须不超过草稿模型 `block_size - 1` |
| `policy` | `strict` | `strict`：每个位置按请求采样参数从目标分布采样，与草稿相同才接受；`rejection`：标准投机拒绝采样，用选择器在候选上的分布作为 q。两者都保持目标分布；temperature 为 0 时都退化为贪心前缀匹配 |
| `kv_pages` | `0` | 独立草稿滑动窗口 KV 环形池（`DraftKVRing`）的物理页数（每页 128 token，仅分页融合模式生效）。草稿 KV 与目标 `kv_cache.num_pages` 解耦，每槽至多保留 `ceil(sliding_window / 128) + 2` 块（2048 窗口为 18 块 / 2304 行）。设为 `0` 时，不启用前缀复用默认 `B * 18` 页，启用前缀复用默认 `B * 18 + min(B * 8, 512)` 页 |

要求 `fused_gdn_attention=true` 并使用目标的全部层。任一 decode 槽的剩余上下文不足
当前档位 `num_draft + 1` 时，该批次退回普通单 token decode。草稿模型的线性层按目标模型的
方式做 TP 切分。接受率目前只在后端日志中周期性打印（`[spec]`），尚未上报前端。

## `frontend`

以下字段由 `script/config.py` + `script/run-server.sh` 读取并拼装为 `vllm-rs` 启动参数，C++ 后端不读取此段：

| 字段 | 缺省 | 说明 |
|---|---|---|
| `served_model_name` | 模型目录名 | OpenAI API 的 `model` 字段 |
| `host` | `127.0.0.1` | HTTP 监听地址；`0.0.0.0` 监听所有 IPv4 接口，需自行做访问控制 |
| `port` | 8000 | HTTP 端口 |
| `engine_ready_timeout_secs` | 1800 | 前端等待后端 READY 的每阶段超时；大图编译慢时调大 |
| `tool_call_parser` | 空（前端自动探测） | 显式传给 `vllm-rs` 的 `--tool-call-parser`（例如 Qwen3.8 需配 `qwen3_coder`，避免按模型名子串落入旧版 JSON 解析器）；可用环境变量 `TOOL_CALL_PARSER` 覆盖 |
| `reasoning_parser` | 空（前端自动探测） | 显式传给 `vllm-rs` 的 `--reasoning-parser`（例如 `qwen3`）；可用环境变量 `REASONING_PARSER` 覆盖 |
| `default_chat_template_kwargs` | 空（沿用模板默认） | 传给 `vllm-rs` 的 `--default-chat-template-kwargs`（JSON 对象或字符串，如 `{"enable_thinking":false}`）；未配置时不强行关闭 thinking，可用环境变量 `CHAT_TEMPLATE_KWARGS` 覆盖 |

## `transport`（可选）

前后端 ZMQ 通信与握手字段，缺省即可满足常规部署：

| 字段 | 缺省 | 说明 |
|---|---|---|
| `handshake_address` | `tcp://127.0.0.1:29550` | 前后端共用——`script/config.py` 解析端口传给前端 `--handshake-port`，C++ 后端 `Transport` 用来连接前端 |
| `vllm_version` | `finer-engine-0.1` | 后端写入握手 `ReadyResponse` 的协议兼容版本字符串 |

## `generation`（可选）

后端采样兜底默认值：`max_new_tokens`（512）、`temperature`（1.0，0 为 greedy）、`top_p`（0.9）、`top_k`（50）、`seed`（42）。
仅在客户端直接发 ZMQ 且省略采样项 / 传 `max_tokens <= 0`，或运行离线调试工具 `test_model_forward` 时生效；**不是** HTTP 输出上限（经 `vllm-rs` 前端接入的 HTTP 请求会先按 `请求参数 → 模型 generation_config.json → max_model_len - prompt_len` 解析后再下发，因此生产服务配置可省略整段 `generation`）。
请求参数 `min_tokens`（默认 0）指定屏蔽 EOS/stop token 的最低生成长度，达到该长度后恢复正常采样；不包含 prompt，且不覆盖 `max_tokens` 或上下文上限。采样顺序与候选不足的处理见 [架构说明](architecture.md#采样)。`frequency/presence/repetition_penalty` 只解析不实现，非默认值会告警。

## `model_options`（可选）

不透明的模型/权重私有静态元数据，由具体模型解析（通用算子优化开关已统一归入 `engine.optimization`）：

- `vision_canvases`（Qwen3.5 / Qwen3.8 / Qwen3-VL）：视觉图的等效方形边长数组（像素），默认 `[1024]`；每项须为不同的正整数且是 `patch_size * spatial_merge_size` 的倍数（Qwen3-VL 只支持单元素数组）。每张图像按实际 patch 数选择能容纳它的最小档。
- `gdn_param_dtype`（Qwen3.5 / Qwen3.8，`fp32` / `bf16`，默认 `fp32`）：GDN 标量参数在 Qwen3.5 检查点中为 FP32，在 Qwen3.8 系列中为 BF16。

## 握手中报告的 KV 信息

ReadyResponse 的 `num_gpu_blocks`、`block_size`、`kv_cache_size_tokens` 来自实际
存储（dense 存储按 slot 容量折算），不是配置项；`dtype` 是协议兼容值，不控制精度。
