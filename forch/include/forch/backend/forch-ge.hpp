#pragma once

#include "forch/device/ascend.hpp"
#include "forch/distributed.hpp"
#include "forch/graph.hpp"

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace forch {

struct GEBackend : public Backend {
  using Backend::build;

  struct GEGraph : public Backend::Graph {
    struct Impl;

    explicit GEGraph(std::shared_ptr<Impl> impl);
    Impl       *impl();
    const Impl *impl() const;

  protected:
    friend struct GEBackend;
  };

  struct GEBuildOptions {
    enum struct PrecisionMode {
      Origin,
      AutoToFP16,
      AutoToBF16,
      // force all ops that support FP16 to use FP16, use with caution
      ForceFP16,
    } precision_mode = PrecisionMode::Origin;

    enum struct ConstLifecycle {
      // 常量节点按 session 级别存储，session 内多图间同内容常量可复用设备内存
      // （跨图权重共享）
      Session,
      // 常量节点按 graph 级别存储（在线推理默认行为）
      Graph,
    } const_lifecycle = ConstLifecycle::Session;

    // Hybrid GE submodels may renumber inputs without rebasing this global
    // option. Runtime tensors still describe host/device placement when off.
    bool enable_host_input_indexes = true;
  };

  /**
   * How this process configures GE and, when it runs collectives, its
   * peers. Pass it to the constructor; the GE globals behind it exist per
   * process, so it takes effect once, when the first GEBackend is built.
   */
  struct Options {
    /// This process's place in the communicator. world_size == 1 skips HCOM
    /// setup entirely.
    ProcessGroup group;

    /**
     * Required once world_size > 1: HCOM only learns the topology from a rank
     * table passed to GE's global init. Its `device_id` entries are physical
     * card ids. Inline rank tables are not an option -- CANN 9.0.0 has no
     * such init key, and passing one is rejected at graph compile time.
     */
    std::string rank_table_file;

    std::chrono::seconds hccl_timeout{120};

    /// Escape hatch, forwarded verbatim to GEInitializeV2. Use it for keys
    /// this struct does not model; these win over the derived ones.
    std::vector<std::pair<std::string, std::string>> extra_ge_options;

    /**
     * The launcher's half of the contract (see script/forch-ge-run.py):
     * FORCH_RANK_ID, FORCH_WORLD_SIZE, FORCH_GROUP_ID,
     * FORCH_GE_RANK_TABLE_FILE and FORCH_GE_HCCL_TIMEOUT. Unset variables keep
     * the defaults above, so a single-process run needs no environment.
     */
    static Options from_env();
  };

  struct Impl;

  /// Configures this process from the environment, i.e. `Options::from_env()`.
  explicit GEBackend(AscendDevice device);

  /// Configures this process explicitly. Construct exactly one GEBackend: a
  /// second construction throws, even with identical options or after teardown.
  /// Copying a backend handle shares its existing implementation and is safe.
  /// Initialization and teardown must be called from a single thread.
  GEBackend(AscendDevice device, const Options &options);

  explicit GEBackend(std::shared_ptr<Impl> impl);

  GEBackend::GEGraph build(
    const forch::Graph &graph, const GEBuildOptions &ge_options);

  Tensor move_to_device(const Tensor &tensor) const override;

  bool zero_device_region(
    const Tensor &tensor, size_t byte_offset, size_t num_bytes) const override;
  void sync_zero_device() const override;

  /// Convert a Block128 FP8 weight ([N, K] FP8_E4M3) + scale_inv ([N/128, K/128]
  /// BF16/FP32/FP16) into Ascend 950 native MXFP8 ([N, K] FP8_E4M3 + [N, K/64, 2]
  /// FP8_E8M0) directly into NPU HBM with zero persistent Host RAM, returning
  /// lightweight DeviceConstRef tensor handles.
  std::pair<Tensor, Tensor> upload_mxfp8_from_block128(
    const Tensor &w_b128, const Tensor &s_b128);

  /// Convert a 2D BF16 weight ([N, K], K % 64 == 0) into Ascend 950 native
  /// MXFP8 ([N, K] FP8_E4M3 + [N, K/64, 2] FP8_E8M0) in low-RAM row chunks
  /// directly into NPU HBM, returning lightweight DeviceConstRef handles.
  std::pair<Tensor, Tensor> upload_mxfp8_from_bf16(const Tensor &w_bf16);

  /// Upload an arbitrary host buffer directly into NPU HBM as a persistent
  /// DeviceConstRef (zero persistent Host RAM, zero graph-build hashing).
  Tensor upload_device_const(
    const void *data, size_t bytes, Shape shape, DType dtype);

  /// Allocate a single contiguous HBM DeviceConstRef of `total_bytes` and let
  /// `writer` stream chunks directly into HBM via `write_chunk(off, src, len)`.
  Tensor upload_device_const_chunked(size_t total_bytes, Shape shape,
    DType dtype,
    const std::function<void(
      const std::function<void(size_t, const void *, size_t)> &)> &writer);

  /// Convert a 3D Block128 FP8 expert tensor ([E, N, K] FP8_E4M3 +
  /// [E, N/128, K/128] FP32) into Ascend 950 native MXFP8 ([E, N, K] FP8_E4M3 +
  /// [E, N, K/64, 2] FP8_E8M0) directly into NPU HBM in per-expert chunks.
  std::pair<Tensor, Tensor> upload_mxfp8_3d_from_block128(
    const void *w_b128, const void *s_b128_f32, int64_t E, int64_t N, int64_t K);

  Impl       *impl();
  const Impl *impl() const;
};

namespace op {

struct GERuntime;

}

} // namespace forch
