# 测试与验证

测试源码在 `backend/tests/`，默认不构建。CMake 会自动发现目录下所有 `.cpp`，
每个文件一个可执行文件。所有命令都需要先激活 CANN 环境。
配置前应已构建安装 Forch 和第三方库，并加载 MPI 开发环境（见 [HMPI](hmpi.md)）。
下面的命令在仓库根目录执行，测试二进制位于 `build/backend/tests/`，不会自动加入 PATH。

```bash
cmake -S backend -B build/backend -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/forch/install;$PWD/build/third_party/install"
cmake --build build/backend -j8
ctest --test-dir build/backend --output-on-failure
```

## 主机测试（CTest，无需 NPU）

| 测试 | 覆盖 |
|---|---|
| `test_runner_contract` | token 打包与输出行；dense/paged 写入行（96 种布局）；eager/FIA mask；TND/BSND/MLA 长度、mask 与块表；多档 `decode_num_seqs` 配置解析与活跃槽压缩 |
| `test_attention_contract` | 各 attention 方案的输出形状、必需输入、dtype、MLA RoPE、算子属性，dense/paged 存储 |
| `test_prefix_cache` | SHA-256 编码；完整块发布时机；保留最后 token；共享页引用计数；用量；prefix reset 的拒绝与成功；多模态内容身份（每图摘要、跨块偏移、单块多图、命中后续算） |
| `test_gdn_snapshots` | GDN 快照 manager 生命周期、默认／自定义保存策略、不可变快照分叉、取消与提交顺序、多模态隔离、三种淘汰策略下满池推进、KV／状态联合命中 |
| `test_gdn_speculative` | 统一块池的投机预留／提交／取消与 COW、`min_speculative_blocks` 紧确边界、固定间隔检查点（prefill 对齐与跨界发布）、准入期间拒绝 prefix reset |
| `test_draft_kv_ring` | `DraftKVRing` 0→5000 token 环绕、4096 单步 prefill、decode 档位子集、移位块表／掩码，以及与目标 KV 的联合前缀命中与淘汰回退 |
| `test_joint_cache` | 三池（Target KV / GDN / DraftKVRing）协同淘汰：任一池淘汰后回收另两池的孤立块；`JointPrefixStats` 区分 GDN 与草稿降级 |
| `test_speculative_sampling` | strict/rejection 保持目标分布（蒙特卡洛）与接受率；贪心前缀与选择器游走；多档 `(decode_num_seqs, num_draft)` 配对调度与普通贪心一致 |
| `test_sampling` | EOS／ignore_eos／显式 stop token 的判定；`min_tokens` 屏蔽（普通采样与投机验证共用谓词）；scheduler 侧的最小长度、抢占与上限 |
| `test_scheduler_preemption` | 真实 `PagedSlotMap` + 主机递推模型：三种淘汰策略、随机采样下的抢占重算、decode 阶段抢占、取消、超长拒绝、满上下文结束；统计上报与 `reset_prefix_cache`；模型指定的 prefill 终点 |
| `test_model_tp` | Llama/DeepSeek 的 TP 权重切片、局部维度、归约位置、MLA 吸收与 LM head |

## NPU 测试

需要先分配设备（本机通过 SLURM `npu` 分区）。

| 命令 | 覆盖 |
|---|---|
| `test_static_attention [paged \| slot [paged] \| prefix \| long paged]` | full attention 写入 + 计算对照 CPU double 参考：不均匀分配、空槽、padding、容量上限、槽复用、多 query 槽块、共享前缀页、16 槽长上下文 |
| `test_static_mla_attention 128 [paged]` | MLA latent/RoPE 写入与 TND/BSND 计算对照 CPU double 参考 |
| `test_gdn_slot_lifecycle <config>` | Qwen3.5 槽回收与首次使用：其他请求持续运行产生 padding 后，新准入槽输出与干净请求一致 |
| `test_qwen35_prefill <config>` | Qwen3.5 紧凑 ChunkGDR prefill 对照逐 token recurrent：B=3、T≥72、上下文≥72 且 KV 池至少 3 页，不等长长序列、续段、空槽 state 保留与后续 decode；比较 token 对齐的 top-k logits |
| `test_qwen35_prefix <config>` | 整模型冷启动与快照续算 logits 对照：共享前缀分叉、mixed prefill/decode、跨槽复用、空闲后恢复、整块 prompt 和缓存清空。要求 B≥3、T≥256、context≥280、block_size=128、足够 KV 页、`gdn_cache_blocks≥2B`，开启 fused GDN 与 paged prefix caching |
| `test_model_serving <config> <report.json>` | 完整 checkpoint + 生产 scheduler（内存 OutputSink 代替 HTTP）：三条自然语言 smoke、逐请求串行与并发混合生成比较、抢占次数、步数与耗时 |
| `test_model_forward <config> --ids 1,2,3` | 调试入口：不起前端直接驱动 runner；`--graph` 单图冒烟，`--json` 落盘 ids 与每步耗时 |
| `bench_qwen35_decode <config>` | 固定 prompt 的 decode 测速与长程 logits 对照；每个样本重新 prefill，支持回放相同 decode 输入，避免采样分歧干扰数值比较 |
| `test_dflash2_forward <target> <draft> <out.json> [num_draft]` | DFlash2 草稿单独对拍（使用生产 `DraftKVRing`）：合成目标隐状态写上下文 K/V，再出一块草稿；槽覆盖短上下文（23）、跨 2048 窗口（2100）、物理环绕 18 块环形池且 `base_pos=512`（2600）和空闲槽，并将候选集合与对分数落盘到 `<out.json>`。`FINER_HARNESS_FEATURES=<prefix>` 把槽 0 换成真实目标隐状态（`<prefix>.bin` 为 FP32 `[L, 5×hidden]`，`<prefix>.json` 给出 context 与 anchor），`FINER_HARNESS_PRECISION` 覆盖 GE 精度模式。TP 用 `forch/script/forch-ge-run.py` 启动 |
| `test_spec_bench <config> <report.json>` | 投机解码基准：配置 `bench` 段默认单请求串行运行（先做一次热身，支持 `repeat` 测前缀命中），设置 `concurrency > 1` 时并发提交多请求并报告总生成 token、decode 阶段墙钟时间、聚合/单请求 decode tok/s、平均接受长度与中位步耗时；可选 `temperature`、`top_p`、`top_k`、`max_tokens`；MPI 程序，经 `script/mpirun-ge.py` 启动 |

`test_model_serving` 是 MPI 程序，本机单卡也要经 mpirun 启动；TP 配置通过
`script/mpirun-ge.py` 启动（见 [HMPI](hmpi.md)）。

`bench_qwen35_decode` 也使用 MPI，支持开启或关闭 prefix caching（开启时每个样本间
自动重置前缀缓存），需提供能容纳整个 batch prompt 的 prefill 图。在普通模型配置中
添加 `benchmark`：`prompt_file` 指向含 `{"ids": [...]}` 的输入文件，`output` 指向
结果 JSON；`warmup`、`samples`、`decode_steps` 控制重复和连续解码步数。
每个样本仅以第一步 decode 作为固定 context 的耗时，prefill 时间单独记录。

长程正确性检查使用 `warmup=0`、`samples=1`、`decode_steps=1024`，context 至少
为 1100。设置 `trace_output` 逐步输出 JSONL（包括 prefill、输入 token、TopK
ID 和数值）；`diverse_prompts=true` 将各槽 prompt 的最后一个 ID 加上槽号，
使用时需保证修改后的 ID 仍在词表内。将基线 trace 的 `tokens` 行整理为
`{"tokens": [[...], ...]}`，通过 `input_tokens_file` 让候选版本回放同一输入。
逐步比较输出，记录首次 TopK 数值、ID 和 Top1 分歧；不要把 trace 写盘模式
当作性能结果。GDN 写回优化还应分别运行槽生命周期、prefill 和 snapshot 回归。

非 MPI 算子测试可直接交给 SLURM，例如在上述环境激活后运行：

```bash
ASCEND_WORK_PATH="$PWD/build/ascend_work" srun -p npu --gres=gpu:1 \
  --ntasks=1 --cpus-per-task=8 ./build/backend/tests/test_static_attention paged
```

## 本机注意事项

- 本机 HMPI 在 SLURM 下直接启动会崩溃，需要
  `mpirun --bind-to none --mca plm isolated --mca ras ^slurm`，并设置
  `OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,tcp`。
- TP launcher 的 `TMPDIR` 要用短路径（如 `/tmp/<job>`），否则 CANN Python
  multiprocessing 的 AF_UNIX 路径会超长。
- `test_model_serving` 在 `MPI_Finalize` 后直接退出以绕过 GE 异步清理，TBE 子进程
  可能打印清理警告；以报告、断言和退出码判断结果。
- 本机缺少 `libasan` / `libubsan`，sanitizer 构建无法链接。

## 当前验证记录

最近一次完整验证在 2026-11-25，针对参与者化缓存重构（`976e412`）、两阶段 prefix
reset（`2fff922`）与主机测试整理（`1ad07f3`），910B3、CANN 9.1.0.beta3、Release
构建、完整 checkpoint。

- 主机 CTest 11/11 通过（整理后每个文件对应一个组件）。
- NPU TP1（Qwen3.5-0.8B，单卡）4/4 通过：chunk prefill 对照逐 token recurrent
  （关闭与开启 `gdn_cache_blocks` 各一轮）、整模型快照续算、槽生命周期。共享分叉与
  对齐 prompt 的 top-128 logits 按 token ID 对齐后最大绝对差为 0，活跃源请求为
  0.0625（BF16 内核与不同 GEMM batch 的舍入差异）。
- NPU TP2（Qwen3.8-27B，两卡，`num_draft=[5,3]`、`gdn_checkpoint_interval=2048`）
  4/4 通过：

  | 项目 | 投机 | 关闭投机的基线 |
  |---|---:|---:|
  | `test_model_serving` 串行/并发逐 token 一致 | 0 处不一致，抢占 3 次，47 步 | 0 处不一致，抢占 3 次，203 步 |
  | `test_spec_bench` decode 吞吐（单请求，贪心） | 112.9 tok/s（平均接受长度 5.0） | 29.7 tok/s |
  | 3326-token prompt 第二轮前缀命中 | 2048 token，TTFT 0.58 s | — |

  这一轮重点覆盖池喂入的拆分：全注意力层由 runner 喂、GDN 层由 `GdnStatePool` 喂、
  草稿层由 `Drafter` 喂，漏喂任一池 GE 会直接报缺少输入；两卡 16 张图全部正常执行。

参考：`test_qwen35_prefix` 的对齐 prompt 用例断言每个 KV 块都有检查点，因此不能配
非默认的 `gdn_checkpoint_interval`（harness 会在启动时拒绝）；固定间隔的覆盖来自主机
`test_gdn_speculative` 与上表 TP2 的 `interval=2048`。

未覆盖：全量模型质量评测（见 `script/benchmark/`）、多模态整模型回归、TP>2、
sanitizer；未重新构建 Rust 前端。

### 历史记录（2026-11-06，共享 `SlotMap` / `CacheRunner` 重构）

针对共享 `SlotMap` / `CacheRunner` 重构（`bd58cdf`）与统计上报修复（`caf38ee`），910B、CANN 9.1.0.beta3、Release 构建、
完整 checkpoint。

- 主机 CTest 5/5 通过。
- NPU 数值检查 10/10 通过：full/MLA × dense/paged × compact/slot、共享前缀、16 槽
  长上下文 8 个 oracle，以及 fused（容差 0）/eager GDN 槽生命周期。
- 模型配置 24/24 通过：Qwen3-0.6B、Llama-2-7b-chat、DeepSeek-V2-Lite-Chat、
  Qwen3.5-0.8B（TP1）与 Qwen3-30B-A3B、Qwen3.5-35B-A3B、Qwen3.8-27B（TP2）的
  pressure 与 dense；四个 TP1 模型的 eager；Qwen3/Qwen3.5 roomy、Qwen3 no-prefix、
  两个 decode-replay 和 Qwen3 extreme。串行与并发逐 token 一致；与重构前报告比较，
  完整结果、smoke 输出、抢占次数和步数全部相同。extreme 为 751 步、240 次抢占。
- 真实 Rust 前端 + `engine_server` 的 HTTP 检查 8/8 通过：单步请求计数、空闲时
  gauge 归零、前缀命中、空闲 reset 成功、reset 后冷 miss、8 并发长请求与串行一致、流式 `[DONE]`、
  压力后仍可服务。

粗略耗时（不含建图，不作显著性承诺）：

| 配置 | 重构前 mixed | 重构后 mixed |
|---|---:|---:|
| Qwen3 no-prefix，53 步 | 0.550 s | 0.461 s |
| Qwen3.5 roomy，263 步 | 2.543 s | 2.219 s |
| Qwen3 extreme，751 步 | 10.981 s | 8.206 s |

分页相对 dense 的开销在等工作量下约为 Qwen3 +7.5%、Qwen3.5 +1.9%（重构前测量）。
小页池带来的重算是容量换计算的预期代价，不应与宽裕的 dense 总耗时直接比较。

未覆盖：全量模型质量评测（见 `script/benchmark/`）、多模态、sanitizer。
以上是指定配置下的回归结果，不是对所有输入或所有硬件的正确性保证；没有重新构建 Rust 前端。
原始日志与报告在本地 `build/revalidation-bd58cdf/`（不入库）。

### Qwen3.5 紧凑 prefill 回归

`test_qwen35_prefill` 要求 `decode_num_seqs=3`、`prefill_graph_num_tokens>=72`、
`n_context>=72`。短上下文测试需显式配置足够的 KV 页，例如 `n_context=256`、
`prefill_graph_num_tokens=192`、`kv_cache.num_pages=6`；默认页数只保证一个请求的
完整上下文，可能不足以同时运行三个请求。

测试先逐 token recurrent 执行，再清零重跑 compact chunk prefill，使用相同
checkpoint 和同一个 GE session。首段长度为 `[65,3,1]`，随后加入 `[3,0,2]`
和 `[0,1,0]` 续段，再切回 recurrent decode。比较首段末 token 和后续三步的
按 token ID 对齐的 top-k logits。BF16 chunk/recurrent 和 full-attention 的
计算顺序不同，允许小幅数值误差，并检查 top-k 集合重合度与非有限值。

CANN910 的 paged TND FIA 不支持 head_dim=256；此类模型 prefill 中的 full-attention
使用 TokenBSND，GDN 仍为 ChunkGatedDeltaRule，decode 仍为 RecurrentGatedDeltaRule
加 BSND/PagedBSND full-attention。该回归验证计算正确性，不代表吞吐基准。

`test_static_attention token [paged]` 对照 CPU double 参考验证 head_dim=256 的
TokenBSND prefill 与 BSND decode，覆盖不等长、padding、空槽、跨页和槽位复用。
`test_static_attention token-long [paged]` 使用 Qwen3.5-0.8B 的 8 query heads /
2 KV heads，B=16、T=512，分段推进到 4096 token，再测试偏斜长度与复用。


### GDN 状态块池与前缀快照回归

`test_qwen35_prefix` 和 `test_qwen35_prefill` 初始化 MPI，并校验配置中的
`engine.tensor_parallel_size` 等于 MPI world size；TP 配置通过
`script/mpirun-ge.py` 启动，单卡配置可直接启动。所有 rank 执行相同的固定 token
序列，并各自比较 logits；任一 rank 失败会终止整个 MPI 作业。

开启 `engine.kv_cache.gdn_cache_blocks` 后，用 `test_qwen35_prefix` 对照完整模型的
冷执行与快照续算；`test_qwen35_prefill` 则对照 chunk 与逐 token recurrent，
建议分别在开启和关闭块池时运行。前者比较对齐 token ID 后的 top-k logits，要求
重合率至少 95%、相对 L2 不超过 0.02、最大绝对差不超过 0.5，适应 BF16 内核与
不同 GEMM batch 的舍入差异。测试同时断言命中长度、运行中拒绝清空、空闲清空后
必须 miss，以及全部槽位共享快照后可独立续算。

2026-11-17，在 910B / CANN 9.1.0-beta.3 / TP1 / 完整 24 层 checkpoint 上通过：

| 检查 | 配置 | 结果 |
|---|---|---|
| 主机 CTest | 包含状态块池与 scheduler 边界测试 | 7/7 通过 |
| 快照续算 | Qwen3.5-0.8B，B=3、T=512、状态块=12 | 分叉请求与冷参考 top-128 logits 一致；mixed 源请求最大差 0.0625 |
| 快照续算与全槽共享 | Qwen3.5-2B，B=16、T=512、状态块=40 | 分叉请求与冷参考一致；16 槽同时从同一快照分叉最大差 0.0625；整套最大差 0.125 |
| chunk / recurrent 对照 | Qwen3.5-0.8B，B=3、T=512，分别关闭／开启状态块池 | 两种配置均通过；最大差 0.15625 |

`engine_server` 构建通过。以上验证正确性；未测 TP 多卡、长上下文命中率或吞吐／TTFT。

同日引入可扩展 `GDNSnapshotManager` 后，重新
构建并通过 7 项 CTest、2B／16 槽快照续算测试，以及关闭快照的 0.8B chunk／recurrent
对照；`engine_server` 构建通过。主机测试额外覆盖自定义保存策略、非法规划结果、
KV 提交顺序和多模态隔离；整模型回归覆盖恢复／清零决策。

`next_checkpoint` 的主机回归覆盖尾部、逐块和不主动截断三种策略，以及过期、
非对齐和越过 prompt 的非法位置。scheduler 测试以 32-token 预算执行 65-token
prompt，策略依次请求绝对位置 1、10、50、60，第一步选用单 token 图，期望步长为 `[1,9,32,8,10,5]`；
预算不足时保持原分配量，达到检查点后继续推进，最终输出与不请求 checkpoint 的参考一致，
中间步骤不采样。

同日改为 manager 返回绝对 checkpoint 位置、scheduler 仅在预算可达时截断后，
重新通过 7 项 CTest、Qwen3.5-2B／16 槽快照续算（整套最大绝对差 0.125），
以及 `engine_server` 构建和改动 C++ 文件的格式检查。

随后移除 context 包装，由 `CacheRunner` 直接持有 GDN metadata 和快照 manager，
重新通过 7 项 CTest、2B／16 槽快照续算和关闭快照的 0.8B chunk／recurrent 对照；
`engine_server` 构建及改动 C++ 文件的格式检查通过。

### 多模态前缀接口兼容

`test_prefix_cache` 的多模态部分覆盖每张图片的内容摘要、跨块负偏移、单块多图、
图片之前的文本共享、后续图片变化不影响前缀、部分提交和命中后继续发布。
`test_gdn_snapshots` 覆盖相同 identifier 下不同像素隔离、MRoPE grid/图片区间
隔离、GDN/KV 联合恢复，以及不同图片仍可恢复前面的纯文本快照。
`test_qwen35_multimodal_prefix CONFIG` 适用于 Qwen3-VL 和带视觉编码器的 Qwen3.5，按配置中的模型目录加载 runner。
要求 TP1、B≥3、T≥256、context≥280、block_size=128、足够的 KV 页（Qwen3.5 还需要 GDN 块），
以及 `model_options.vision_canvases=[256]`。它使用合成图片验证检查点在图片之前、
内部和之后的续算，对比冷执行的 prefill/decode logits。生成快照的原请求先 reset，
释放像素负载及编码后的 embedding，再由携带图片数据的新请求恢复。64 个视觉 token
分别命中 16／32／48 个，剩余部分重新编码并续算；完全命中的图片不再编码。
相同 identifier 的不同图片只能命中图片之前的快照。单独的纯文本分支不具备视觉
模型，不能用于该整合测试。

2026-11-17（旧请求级 namespace 实现的验证记录）：独立缓存分支通过 7 项主机 CTest 和 `engine_server` 构建；在临时
整合分支与 `feat/qwen35-vision` 合并，无源码冲突，单独构建依赖和后端后，以
Qwen3.5-0.8B 完整 checkpoint、TP1、B=3、T=512、32 个 KV 页、12 个 GDN 块、
vision canvas=256 跑通上述图片回归。图片区间分别为 `[96,160)` 和 `[160,224)`，
命中位置为 128／256；12 组 prefill/decode 对照的 top-128 集合一致，按 token ID
对齐后 logits 最大绝对差为 0。
同 identifier 不同像素必须 miss，完整图片已命中时不再执行视觉编码的断言通过。
该结果验证这两个分支的接口兼容；缓存分支本身没有合入视觉模型实现。未测性能。

2026-11-18：图片身份改为按相交 KV 块加入内容摘要和相对偏移；8 项主机 CTest
全部通过，`engine_server` 和 `test_qwen35_multimodal_prefix` 编译通过。
随后将缓存提交 `9bad49d` 与视觉提交 `098ba2e` 在独立验证分支合并，在 Ascend
910B3 上使用 Qwen3.5-0.8B 完整 checkpoint（24 层）、TP1、B=3、T=512、
32 个 KV 页、12 个 GDN 块、vision canvas=256 验证。图片起点为 112／96／80／160，
恢复位置为 128／256；源请求 embedding 释放后的 24 组 prefill/decode 对照全部
通过，top-128 集合一致，按 token ID 对齐后的 logits 最大绝对差为 0。
临时合并后的 GDN、图片 prefix cache、调度抢占三项主机回归也通过。
验证程序保存在提交 `a37a9d5`；本功能分支同步同一份测试，不包含视觉模型实现。
