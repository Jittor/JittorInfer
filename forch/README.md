# 环境配置与构建

建议参考华为官方文档，用 conda/mamba 创建 cann 9.0.0 环境。

在仓库根目录依次执行：

```bash
micromamba activate forch
source $CONDA_PREFIX/Ascend/cann/set_env.sh
bash script/build-es.sh
bash script/build.sh
```

`build-es.sh` 使用当前 CANN 工具包生成 GE 的 ES C API 绑定，默认在
`build/es-build/` 中构建，并将 `lib64/libes_all.so` 和 `include/es_all/`
安装到 `build/es/`。`build.sh` 随后使用这些绑定，以 Debug 模式将 Forch
构建到 `build/`。相同 CANN 版本下可复用已生成的 ES 绑定。

相关环境变量：

| 变量 | 来源或默认值 | 用途 |
| --- | --- | --- |
| `CONDA_PREFIX` | `micromamba activate forch` 设置 | 当前环境的安装根目录；上面的命令从该环境的 `Ascend/cann/` 加载 CANN。若 CANN 安装在其他位置，调整 `source` 路径。 |
| `ASCEND_HOME_PATH` | CANN 的 `set_env.sh` 设置 | 当前 CANN 工具包根目录；ES 生成和 Forch 构建据此查找头文件、库、GE CMake 模块及算子原型。 |
| `PATH`、`LD_LIBRARY_PATH` | 激活环境及加载 `set_env.sh` 时配置 | 分别用于查找命令和运行时动态库；运行 Forch 程序时也应加载 CANN 环境。 |
| `FORCH_ES_BUILD_DIR` | 未设置或为空时为仓库下的 `build/es-build` | `build-es.sh` 的 CMake 构建目录，存放 ES 生成的中间产物；不改变安装位置。 |
| `FORCH_ES_ROOT` | `build.sh` 中未设置或为空时为 `$PWD/build/es` | 已安装 ES 绑定的根目录，应包含 `lib64/libes_all.so` 和 `include/es_all/`，由 `build.sh` 传给 CMake。 |

`build-es.sh` 的可选位置参数指定 ES 安装目录；它不读取 `FORCH_ES_ROOT`。
自定义安装目录时，需要将同一路径传给后续的 Forch 构建，例如：

```bash
FORCH_ES_BUILD_DIR="$PWD/build/es-build-custom" bash script/build-es.sh "$PWD/build/es-custom"
FORCH_ES_ROOT="$PWD/build/es-custom" bash script/build.sh
```

切换 CANN 版本时，使用独立的 ES 构建目录和安装目录，并为 Forch 配置独立的
CMake 构建目录，避免复用旧工具包的缓存和绑定。直接调用 CMake 时，
`FORCH_ES_ROOT` 环境变量仅初始化新缓存；已有缓存可用
`-DFORCH_ES_ROOT=...` 显式更新。`build.sh` 每次都会显式传入该选项，
并固定使用 `-DCMAKE_BUILD_TYPE=Debug`；设置 `CMAKE_BUILD_TYPE` 环境变量
不会改变它的构建类型。Release 构建和测试命令见 [AGENTS.md](AGENTS.md#common-commands)。

# 代码组织

+ include 包含头文件，在保证不引入 backend 相关实现的情况下可以写一些 inline function
+ src 包含实现，src/{backend-name} 包含各个后端的实现。各个后端作为单独的编译单元动态链接。
+ example 包含使用用例，几乎全是 ai 生成。建议都使用 ai 生成，因为如果一个功能 ai 用不好那一定是设计的有问题。
+ src/{backend-name}/tests 包含后端相关的测试，也都是 ai 写的。

# 开发入口

+ [AGENTS.md](AGENTS.md)：工程约束、构建和测试命令，以及按任务读取的 skill 索引。
+ `AGENTS.local.md`：本机环境与资源配置，不纳入版本控制；环境名不同时，替换上面的 `forch`。
+ [forch-ge 算子开发](.agents/skills/forch-ge-operator/SKILL.md)：公共接口、GE 映射、注册、测试与验证流程，供开发者和 agents 共用。

# 设计文档

讲某一块"为什么这么分"，不重复上面的操作流程。

+ [Device 与设备内存](docs/device.md)：逻辑卡绑定、Buffer 所有权、GE 析构后的 Tensor 读回与测试入口。
+ [多卡通信层](docs/collectives.md)：集合通信与 matmul 融合算子的分层、进程初始化的环境契约、多卡启动器。
+ 


### 两段式图加载与 I/O 暂存区

```cpp
graph.compile();
auto sizes = graph.memory_requirements();
auto input = std::make_shared<forch::Device::Buffer>(device.allocate(sizes.input_bytes));
auto output = std::make_shared<forch::Device::Buffer>(device.allocate(sizes.output_bytes));
graph.load(input, output);
auto outputs = graph.run(inputs); // 阻塞，返回 Device Tensor
auto host = outputs.get("output") | forch::to_host(backend);
```

`memory_requirements()` 分别报告 Host 输入暂存区和输出的字节数。
多图可以先全部 compile，分别按最大 input/output 需求分配两块 buffer，
再依次 load 并串行运行。两类 buffer 可独立分组共享：例如 embedding 图共用
一块 output buffer，主图共用另一块。需求为 0 的一侧允许传 `nullptr`。
主图通过 Device 输入直接读取 embedding 结果，调用者保证输入与暂存区写入不重叠。

run 不分配 Device 暂存区。输出固定放在预留的 output 槽位：GE 直接写入时
无需拷贝；若 GE 返回其他地址，Forch 在 run 返回前 D2D 到对应槽位。
OutputBuilder 保持 GE 输出 Tensor 有效直到搬运完成，随后释放其引用。
返回值只借用暂存区，输出在图卸载或其他执行复用该区域后不再保证有效。
需要长期保留结果时显式拷贝；`to_host()` 返回独立的 Host 副本。
静态图和 hybrid 图的激活均由 GE 管理，不纳入 I/O 大小。
持久 Device 输入使用 `op::InputPlacement::Device` 声明，不占 Host 输入暂存区。
完整示例见 [ge-shared-workspace.cpp](example/ge-shared-workspace.cpp)。
