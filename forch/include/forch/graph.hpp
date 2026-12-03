#pragma once

#include "forch/device/device.hpp"
#include "forch/forch.hpp"
#include <memory>
#include <utility>
#include <vector>

namespace forch {

/**
 * General graph for backend-independent optimizations and transformations.
 */
struct Graph {
  Graph(TensorList outputs);

  std::string name() const;
  Graph      &set_name(const std::string &name);

  TensorList outputs() const;

protected:
  struct Impl;
  std::shared_ptr<Impl> _impl;
};

struct Backend {
  /**
   * Interface for backend specific graph, after general optimizations and
   * transformations.
   */
  struct Graph {
    struct Output : private TensorList {
      using TensorList::operator[];
      using TensorList::empty;
      using TensorList::size;
      using TensorList::TensorList;

      explicit Output(TensorList tensors) : TensorList(std::move(tensors)) {}

      TensorList filter_name(const std::string &name) const;
      Tensor     get(const std::string &name) const;
    };

    /**
     * Compile graph to backend-specific executable format. This step may
     * include backend-specific optimizations and transformations.
     */
    Graph &compile();

    struct MemoryRequirements {
      size_t input_bytes;
      size_t output_bytes;
    };
    MemoryRequirements memory_requirements() const;
    // Total input/output staging capacity, known after compile (also for
    // hybrid).
    size_t workspace_size() const;
    // Compile first, allocate input/output buffers separately on the backend's
    // device, then load. The graph retains both buffers. Zero-byte requirements
    // accept nullptr. Sharing is caller-managed: do not overwrite live inputs
    // or outputs. Each buffer starts at offset zero; slots are 32-byte aligned;
    // GE manages activation memory separately. After an execution error,
    // destroy the failed graph before reusing its buffer with another graph.
    // Do not reuse the buffer if stream synchronization failed.
    Graph &load(std::shared_ptr<Device::Buffer> input_buffer,
      std::shared_ptr<Device::Buffer>           output_buffer);

    /**
     * inputs: Tensor with op::Const or op::Runtime
     * outputs: Tensor with op::Runtime
     */
    // Blocks until execution completes and returns Device runtime tensors.
    // Consume outputs or use to_host(backend) before the next graph run;
    // Outputs borrow fixed staging slots, valid until graph unload or another
    // run reuses that buffer. GE outputs at other addresses are copied into
    // these slots before returning. The caller must avoid overlapping live
    // inputs with staging writes when chaining graphs. Host readbacks own
    // independent storage. Calls on the same graph must be serialized.
    Output run(const TensorList &inputs);

  protected:
    struct Impl;
    std::shared_ptr<Impl> _impl;
    Graph(std::shared_ptr<Impl> impl);
  };

  /**
   * convert a forch::Graph to a backend-specific Graph
   */
  Graph build(const forch::Graph &graph);

  /**
   * inputs: const op::Const
   * outputs: Tensor with op::Runtime
   */
  virtual Tensor move_to_device(const Tensor &tensor) const;

  /**
   * inputs: const op::Runtime in Device
   * outputs: Tensor with op::Runtime in Host
   */
  Tensor move_to_host(const Tensor &tensor) const;

protected:
  struct Impl;
  std::shared_ptr<Impl> _impl;
  Backend(std::shared_ptr<Impl> impl);
};

struct ToDevice {
  Backend backend;
  Tensor  operator()(const Tensor &t) const;
};

inline ToDevice to_device(Backend backend) {
  return ToDevice{std::move(backend)};
}

struct ToHost {
  Backend backend;
  Tensor  operator()(const Tensor &t) const;
};

inline ToHost to_host(Backend backend) {
  return ToHost{std::move(backend)};
}

} // namespace forch
