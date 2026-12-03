# Qwen3.8-27B TP2 多图基线（2026-11-23）

代码为 Finer `64bbe3b`、Forch `8938613`，使用 CANN 9.1.0.beta3、
两张 Ascend 910B3。保留多模态路径，但负载为纯文本。

本记录早于配置字段重命名：下文的 `max_num_request` 现为 `decode_num_seqs`，
`max_num_batched_tokens` 与 `prefill_token_budgets` 合并为
`prefill_graph_num_tokens`。数值按当时的配置原样保留。

## 配置与方法

`script/benchmark/bench-performance.sh --prefill 64 --decode 512 --vus 64`，
使用脚本的 ShareGPT 数据集。通过本地 HTTP 代理注入 `ignore_eos=true`，
记录服务端 usage。模板处理后实际输入为 75/76 tokens。

两轮均为 `max_num_request=64`、`n_context=1024`、
`max_num_batched_tokens=4096`、`prefill_token_budgets=[128,256,512,1024,2048,4096]`、
`graph_build_threads=4`、`tensor_parallel_size=2`、`prefix_caching=false`，
`gdn_param_dtype=bf16`、`vision_canvases=[512]`。
共九张图：六张 prefill、一张 decode、一张 slot reset、一张 vision。

非分页轮设置 `engine.kv_cache.paged=false`，decode 使用 BSND。
目前 prefill 的 TokenBSND 实现仍通过 block table 读取 KV；不能将本轮理解为
所有 attention 算子均不使用分页接口。

## 结果

| 指标 | paged=true | paged=false |
| --- | ---: | ---: |
| 预热 / 正式测量（秒） | 120 / 120 | 180 / 300 |
| 正式阶段完成请求 | 64 | 256 |
| 每条实际输出 tokens | 512 | 512 |
| 测速工具吞吐（文本重新分词，tokens/s） | 396.89 | 429.12 |
| 服务端 usage 吞吐（tokens/s） | 483.95 | 505.07 |
| 客户端平均 TTFT（秒） | 2.551 | 1.498 |
| 客户端平均端到端耗时（秒） | 65.230 | 64.181 |

工具按返回文本重新分词，计数不同于服务端实际生成的 token 数。
两种吞吐均按已完成请求的时间跨度计算（分别约 67.71 / 259.51 秒），
不是用完整测量窗口作分母；截止时未完成请求的部分输出没有计入。
非分页轮的 256 条完成请求均为 HTTP 200，输出长度均为 512。
分页轮因只有一个完整预热样本，在生成百分位报告时越界，数据从日志恢复；
非分页轮生成报告正常。

非分页轮开启后端 debug 日志。rank 0 正式阶段的 2360 个纯 decode 满批步骤：

| 平均耗时 | ms |
| --- | ---: |
| 调度准备（sel） | 0.092 |
| runner.step（graph） | 118.881 |
| 后处理（post） | 0.153 |
| 整步（total） | 119.142 |

`graph` 包含输入准备、搬运及执行，不等于纯 NPU kernel 时间。
本轮还实际调度了 256、1024、2048 容量的 prefill 图。
两轮时长、日志级别和抽取的请求内容不同，约 4.4% 的 usage 吞吐差异仅供参考，
不能直接作为关闭分页的稳定收益，也未隔离多模态路径的开销。

原始产物保留在实验 worktree 的忽略目录
`local/qwen38-tp2-i64-multigraph/v64/` 和
`local/qwen38-tp2-i64-dense-debug/v64/`：`config.json`、`backend.log`、
`benchmark.log`、`proxy-usage.jsonl`，后者另有 `usage-summary.json` 和
`step-summary.json`。大体积日志不纳入版本控制。
