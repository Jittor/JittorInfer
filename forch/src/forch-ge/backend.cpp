// The GEBackend facade, its session and runtime tensors, and the execution
// path. Graph construction lives in graph.cpp.

#include "forch/backend/forch-ge.hpp"
#include "forch/exception.hpp"
#include "forch/forch.hpp"
#include "forch/ops.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/function.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/runtime.hpp"
#include "forch/utils.hpp"

#include "forch-ge-common.hpp"

#include "ge_session_shim.h"
#include "magic_enum.hpp"

#include <acl/acl.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace forch {

namespace {
// One GE backend per process. Copies share Backend::_impl.
bool backend_created = false;

struct RtTensorDeleter {
  void operator()(forch_ge_rt_tensor_t *t) const noexcept {
    forch_ge_rt_tensor_destroy(t);
  }
};
using RtTensorPtr = std::unique_ptr<forch_ge_rt_tensor_t, RtTensorDeleter>;

// Both views borrow storage: the caller must keep its buffer owner alive.
RtTensorPtr make_rt_tensor_from_const(const op::Const *op) {
  const auto              &shape = op->shape();
  const detail::CDtypeDesc desc(op->dtype());
  auto                    *handle =
    forch_ge_rt_tensor_from_ptr(op->buffer(), FORCH_GE_PLACEMENT_HOST,
      shape.data(), static_cast<int64_t>(shape.size()), desc.type, C_FORMAT_ND);
  if (handle == nullptr) {
    throw forch::exception(
      std::string("forch-ge: forch_ge_rt_tensor_from_ptr failed: ")
      + forch_ge_last_error());
  }
  return RtTensorPtr(handle);
}

RtTensorPtr make_rt_tensor_from_device_ptr(
  const void *dev_ptr, const Shape &shape, detail::CDtypeDesc desc) {
  auto *handle =
    forch_ge_rt_tensor_from_ptr(dev_ptr, FORCH_GE_PLACEMENT_DEVICE_HBM,
      shape.data(), static_cast<int64_t>(shape.size()), desc.type, C_FORMAT_ND);
  if (handle == nullptr) {
    throw forch::exception(
      std::string("forch-ge: forch_ge_rt_tensor_from_ptr failed: ")
      + forch_ge_last_error());
  }
  return RtTensorPtr(handle);
}

RtTensorPtr make_rt_tensor_from_host_ptr(
  const void *host_ptr, const Shape &shape, detail::CDtypeDesc desc) {
  auto *handle = forch_ge_rt_tensor_from_ptr(host_ptr, FORCH_GE_PLACEMENT_HOST,
    shape.data(), static_cast<int64_t>(shape.size()), desc.type, C_FORMAT_ND);
  if (handle == nullptr) {
    throw forch::exception(
      std::string("forch-ge: forch_ge_rt_tensor_from_ptr failed: ")
      + forch_ge_last_error());
  }
  return RtTensorPtr(handle);
}

forch_ge_rt_tensor_info_t query(const forch_ge_rt_tensor_t *t) {
  forch_ge_rt_tensor_info_t info;
  detail::shim_check(
    forch_ge_rt_tensor_info(t, &info), "forch_ge_rt_tensor_info");
  return info;
}

void dump_dims(
  std::ostream &os, const int64_t *dims, int64_t rank, const char *label) {
  os << label << "=" << rank << "d(";
  for (int64_t i = 0; i < rank; ++i) {
    os << dims[i];
    if (i != rank - 1) {
      os << ",";
    }
  }
  os << ")";
}

} // namespace

namespace detail {
// Per-loaded-graph stream and reusable input staging. Acquired by load() and
// released after graph removal.
// Retains caller-provided input/output buffers. GE owns activation memory.
struct GEExecution {
  static constexpr size_t external_input_offset =
    std::numeric_limits<size_t>::max();

  aclrtStream                            stream = nullptr;
  std::shared_ptr<Device::Buffer>        input_memory, output_memory;
  GEBackend::GEGraph::Impl::MemoryLayout layout;

  void *input_address(size_t offset) const {
    return input_memory && input_memory->data()
      ? static_cast<uint8_t *>(input_memory->data()) + offset
      : nullptr;
  }
  void *output_address(size_t offset) const {
    return output_memory && output_memory->data()
      ? static_cast<uint8_t *>(output_memory->data()) + offset
      : nullptr;
  }
  bool failed = false;

  GEExecution() {
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
      throw forch::exception("forch-ge: aclrtCreateStream failed");
    }
  }
  ~GEExecution() {
    // Member buffers remain alive while queued work is synchronized here.
    if (stream != nullptr) {
      if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        logger()->error(
          "forch-ge: stream synchronization failed during teardown");
      }
      if (aclrtDestroyStream(stream) != ACL_SUCCESS) {
        logger()->error("forch-ge: stream destruction failed");
      }
    }
  }
};
} // namespace detail

namespace {
size_t tensor_bytes(const Tensor &tensor) {
  size_t bytes = detail::CDtypeDesc(tensor.dtype()).size;
  for (auto dim : tensor.shape()) {
    if (dim < 0
      || ((dim != 0)
        && bytes
          > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim))) {
      throw forch::exception("forch-ge: invalid static tensor byte size");
    }
    bytes *= static_cast<size_t>(dim);
  }
  return bytes;
}
} // namespace

GEBackend::GEGraph::Impl::MemoryLayout
GEBackend::GEGraph::Impl::memory_layout() const {
  MemoryLayout layout;
  size_t       total  = 0;
  auto         append = [&](const Tensor &tensor) {
    const size_t     bytes = tensor_bytes(tensor);
    constexpr size_t max   = std::numeric_limits<size_t>::max();
    if (bytes > max - 31 || total > max - ((bytes + 31) / 32 * 32))
      throw exception("forch-ge: shared layout overflow");
    auto offset = total;
    total += (bytes + 31) / 32 * 32;
    return offset;
  };
  for (const auto &input : input_id_ge_to_forch) {
    const bool host =
      dynamic_cast<const op::Input *>(input.get_op())->placement()
      == op::InputPlacement::Host;
    layout.inputs.push_back(
      host ? append(input) : detail::GEExecution::external_input_offset);
  }
  layout.input_bytes = total;
  total              = 0;
  for (const auto &output : outputs)
    layout.outputs.push_back(append(output));
  layout.output_bytes = total;
  return layout;
}

// Non-owning GE descriptor. The derived Host/Device runtime retains storage;
// output runtimes retain the shared IO buffer, whose contents may be reused.
struct op::GERuntime : op::Runtime {
  RtTensorPtr rt;

  explicit GERuntime(RtTensorPtr t) : rt(std::move(t)) {}

  void        dump(std::ostream &os) const override;
  const void *get_data() const override;
  Shape       shape(const TensorList       &/*unused*/) const override;
  DType       dtype(const TensorList       &/*unused*/) const override;
};

void op::GERuntime::dump(std::ostream &os) const {
  const auto info = query(rt.get());
  os << "op::GERuntime: ";
  dump_dims(os, info.origin_dims, info.origin_rank, "origin_shape");
  os << ", ";
  dump_dims(os, info.storage_dims, info.storage_rank, "storage_shape");
  os << ", origin_format=" << magic_enum::enum_name(info.origin_format);
  os << ", storage_format=" << magic_enum::enum_name(info.storage_format);
}

const void *op::GERuntime::get_data() const {
  return query(rt.get()).data;
}

Shape op::GERuntime::shape(const TensorList & /*unused*/) const {
  const auto info = query(rt.get());
  return {info.storage_dims, info.storage_dims + info.storage_rank};
}

DType op::GERuntime::dtype(const TensorList & /*unused*/) const {
  return detail::c_to_forch_dtype(query(rt.get()).dtype);
}

struct GEDeviceRuntime : op::GERuntime {
  using Buffer = Device::Buffer;
  std::shared_ptr<Buffer> mem;
  explicit GEDeviceRuntime(RtTensorPtr t, std::shared_ptr<Buffer> m)
      : op::GERuntime(std::move(t)), mem(std::move(m)) {}
};

struct GEHostRuntime : op::GERuntime {
  using Buffer = std::vector<uint8_t>;
  std::shared_ptr<Buffer> mem;
  explicit GEHostRuntime(RtTensorPtr t, std::shared_ptr<Buffer> m)
      : op::GERuntime(std::move(t)), mem(std::move(m)) {}
};

GEBackend::Impl::Impl(AscendDevice device, const Options &options)
    : device(std::move(device)) {
  if (std::exchange(backend_created, true)) {
    throw forch::exception(
      "GEBackend: already initialized; construct one backend and share it");
  }
  bool initialized = false;
  try {
    utils::IntervalTimer timer("Initializing GE Backend");
    if (aclrtGetCurrentContext(&context) != ACL_SUCCESS || !context)
      throw exception("forch-ge: cannot capture backend ACL context");
    init_ge(options);
    initialized = true;
    ge_session  = forch_ge_session_create();
    if (ge_session == nullptr) {
      throw forch::exception(
        std::string("forch-ge: forch_ge_session_create failed: ")
        + forch_ge_last_error());
    }
  } catch (...) {
    if (initialized) {
      (void)forch_ge_finalize();
    } else {
      backend_created = false;
    }
    throw;
  }
}

GEBackend::Impl::~Impl() {
  utils::IntervalTimer timer("Finalizing GE Backend");
  forch_ge_session_destroy(ge_session);
  try {
    detail::shim_check(forch_ge_finalize(), "forch_ge_finalize");
  } catch (const std::exception &e) {
    logger()->error("forch_ge_finalize failed: {}", e.what());
  }
}

Backend::Graph GEBackend::Impl::build(
  std::shared_ptr<Backend::Impl> backend_impl, const forch::Graph &graph) {
  return build(std::move(backend_impl), graph, {});
}

Tensor GEBackend::Impl::move_to_device(const Tensor &tensor) const {
  const auto *op = dynamic_cast<const op::Const *>(tensor.get_op());
  if (op == nullptr) {
    throw forch::exception(
      "move_to_device: only op::Const tensors are supported");
  }

  const auto              &shape    = op->shape();
  const detail::CDtypeDesc desc     = detail::CDtypeDesc(op->dtype());
  const void              *host_ptr = op->buffer();

  // Validate before allocating, including the signed shape product GE uses.
  int64_t shape_size = 1;
  for (auto d : shape) {
    if (d < 0) {
      throw forch::exception(
        "move_to_device: Const tensor has negative dimension");
    }
    if (d != 0 && shape_size > std::numeric_limits<int64_t>::max() / d) {
      throw forch::exception(
        "move_to_device: Const tensor element count overflows");
    }
    shape_size *= d;
  }
  if (static_cast<uint64_t>(shape_size)
    > std::numeric_limits<size_t>::max() / desc.size) {
    throw forch::exception("move_to_device: Const tensor byte count overflows");
  }
  const size_t data_size = static_cast<size_t>(shape_size) * desc.size;

  auto device_mem =
    std::make_shared<Device::Buffer>(device.allocate(data_size));
  device.host_to_device(device_mem->data(), host_ptr, data_size);
  auto rt = make_rt_tensor_from_device_ptr(device_mem->data(), shape, desc);

  Tensor out = {{},
    std::make_unique<GEDeviceRuntime>(std::move(rt), std::move(device_mem))};
  out.set_name(tensor.get_name());
  return out;
}

Tensor GEBackend::Impl::move_to_host(const Tensor &tensor) const {
  const auto *op = dynamic_cast<const GEDeviceRuntime *>(tensor.get_op());
  if (op == nullptr) {
    throw forch::exception(
      "GEBackend: move_to_host: only op::GERuntime in device"
      "tensors are supported");
  }

  const auto &info = query(op->rt.get());
  // info.placement == FORCH_GE_PLACEMENT_DEVICE_HBM

  Shape shape = {info.storage_dims, info.storage_dims + info.storage_rank};
  auto  dtype = detail::c_to_forch_dtype(info.dtype);

  auto host_mem = std::make_shared<std::vector<uint8_t>>(info.bytes);
  device.device_to_host(host_mem->data(), info.data, info.bytes);
  auto rt = make_rt_tensor_from_host_ptr(host_mem->data(), shape, dtype);

  Tensor out = {
    {}, std::make_unique<GEHostRuntime>(std::move(rt), std::move(host_mem))};
  out.set_name(tensor.get_name());
  return out;
}

GEBackend::GEBackend(AscendDevice device)
    : GEBackend(std::move(device), Options::from_env()) {}

GEBackend::GEBackend(AscendDevice device, const Options &options)
    : Backend(std::make_shared<Impl>(std::move(device), options)) {}

GEBackend::GEBackend(std::shared_ptr<Impl> impl) : Backend(std::move(impl)) {}

GEBackend::Impl *GEBackend::impl() {
  return static_cast<Impl *>(_impl.get());
}
const GEBackend::Impl *GEBackend::impl() const {
  return static_cast<const Impl *>(_impl.get());
}

GEBackend::GEGraph GEBackend::build(
  const forch::Graph &graph, const GEBuildOptions &ge_options) {
  return impl()->build(_impl, graph, ge_options);
}

Tensor GEBackend::move_to_device(const Tensor &tensor) const {
  return impl()->move_to_device(tensor);
}

void GEBackend::Impl::activate_context() const {
  if (aclrtSetCurrentContext(context) != ACL_SUCCESS)
    throw exception("forch-ge: cannot activate backend ACL context");
}

void GEBackend::Impl::compile_graph(GEBackend::GEGraph::Impl *graph) {
  activate_context();
  if (graph->ge_state != GEBackend::GEGraph::Impl::GEBackendState::ADDED) {
    throw forch::exception(
      "Graph must be added to a backend before compilation");
  }
  detail::shim_check(
    forch_ge_session_compile(ge_session, graph->ge_backend_graph_id),
    "forch_ge_session_compile");
  graph->ge_state = GEBackend::GEGraph::Impl::GEBackendState::COMPILED;
}

void GEBackend::Impl::load_graph(GEBackend::GEGraph::Impl *graph,
  std::shared_ptr<Device::Buffer>                          input_buffer,
  std::shared_ptr<Device::Buffer>                          output_buffer) {
  if (graph->ge_state != GEBackend::GEGraph::Impl::GEBackendState::COMPILED) {
    throw forch::exception("Graph must be compiled before loading");
  }
  auto layout   = graph->memory_layout();
  auto validate = [](const std::shared_ptr<Device::Buffer> &buffer,
                    size_t bytes, const char *name) {
    if (bytes == 0)
      return;
    if (!buffer || !buffer->data() || buffer->size() < bytes)
      throw exception(std::string("forch-ge: ") + name + " buffer too small");
    if (reinterpret_cast<uintptr_t>(buffer->data()) % 32 != 0)
      throw exception(
        std::string("forch-ge: ") + name + " buffer must be 32-byte aligned");
  };
  validate(input_buffer, layout.input_bytes, "input");
  validate(output_buffer, layout.output_bytes, "output");
  auto execution           = std::make_shared<detail::GEExecution>();
  execution->input_memory  = std::move(input_buffer);
  execution->output_memory = std::move(output_buffer);
  execution->layout        = std::move(layout);
  // Even a failed load may leave GE referencing the stream or IO buffers.
  // Keep execution attached until RemoveGraph succeeds.
  graph->execution = execution;
  graph->ge_state  = GEBackend::GEGraph::Impl::GEBackendState::LOADED;
  try {
    const auto status = forch_ge_session_load(
      ge_session, graph->ge_backend_graph_id, execution->stream);
    const auto sync = aclrtSynchronizeStream(execution->stream);
    if (sync != ACL_SUCCESS) {
      throw exception("forch-ge: load stream synchronization failed");
    }
    detail::shim_check(status, "forch_ge_session_load");
  } catch (...) {
    execution->failed = true;
    throw;
  }
  logger()->info(
    "GE graph '{}' execution: RunGraphWithStreamAsync, input: {}, output: {}",
    graph->graph_name, execution->layout.input_bytes,
    execution->layout.output_bytes);
}

void GEBackend::Impl::unload_graph(GEBackend::GEGraph::Impl *graph) {
  if (graph->ge_state != GEBackend::GEGraph::Impl::GEBackendState::LOADED) {
    throw forch::exception("Graph must be loaded before unloading");
  }
  auto &execution = *graph->execution;
  if (aclrtSynchronizeStream(execution.stream) != ACL_SUCCESS) {
    throw exception("forch-ge: unload stream synchronization failed");
  }
  detail::shim_check(
    forch_ge_session_remove(ge_session, graph->ge_backend_graph_id),
    "forch_ge_session_remove");
  if (aclrtSynchronizeStream(execution.stream) != ACL_SUCCESS) {
    throw exception("forch-ge: graph removal stream synchronization failed");
  }
  graph->execution.reset();
  // RemoveGraph removes the compiled graph as well; it cannot be reloaded.
  graph->ge_state = GEBackend::GEGraph::Impl::GEBackendState::NONE;
}

namespace {

/**
 * 从 Forch Tensor 构建用于 GE 图输入的 runtime tensor 句柄。
 * 仅支持 op::Const 和 op::GERuntime 两种来源。
 * Host 输入由 Forch 搬运到 execution 的 staging；Device 输入直接借用。
 * builder 匹配输入名称并校验 shape/dtype，持有输入和临时 GE views，
 * 必须存活到同步和输出收集完成。
 * staging 内存由 GEExecution 持有；外部 Device 输入由原 tensor 持有。
 * inputs_ordered 仅保留 tensor 引用，不复制数据；借用的 Host
 * 数据仍需调用者保活。
 */
struct GERunInputBuilder : public op::Visitor {
  TensorList inputs_ordered;
  // Borrowed handles: either descriptors in temp_tensors or an input GERuntime.
  std::vector<forch_ge_rt_tensor_t *> result;
  std::vector<RtTensorPtr>            temp_tensors;

  std::vector<forch_ge_rt_tensor_t *> build(const Device &device,
    detail::GEExecution &execution, const TensorList &parameters,
    const TensorList &inputs) {
    for (const auto &param : parameters) {
      auto it = std::ranges::find_if(inputs,
        [param](const Tensor &t) { return t.get_name() == param.get_name(); });
      if (it == inputs.end()) {
        throw forch::exception(
          std::string("GEGraph::run missing input tensor: ")
          + param.get_name());
      }
      const auto  actual   = it->shape();
      const auto &expected = param.shape();
      bool        matches =
        actual.size() == expected.size() && it->dtype() == param.dtype();
      for (size_t i = 0; matches && i < actual.size(); ++i) {
        matches =
          actual[i] >= 0 && (expected[i] < 0 || actual[i] == expected[i]);
      }
      if (!matches) {
        throw forch::exception(
          "GEGraph::run input shape/dtype mismatch: " + param.get_name());
      }
      inputs_ordered.push_back(*it);
    }

    for (const auto &input : inputs_ordered) {
      input.get_op()->accept(this, input);
    }

    std::vector<Device::Copy> copies;
    for (size_t i = 0; i < result.size(); ++i) {
      const auto info = query(result[i]);
      const auto placement =
        static_cast<const op::Input *>(parameters[i].get_op())->placement();
      if (placement == op::InputPlacement::Device) {
        if (info.placement != FORCH_GE_PLACEMENT_DEVICE_HBM)
          throw exception("GEGraph::run input must be on Device: "
            + parameters[i].get_name());
        continue;
      }
      if (info.placement != FORCH_GE_PLACEMENT_HOST)
        throw exception(
          "GEGraph::run input must be on Host: " + parameters[i].get_name());
      auto *destination = execution.input_address(execution.layout.inputs[i]);
      if (info.bytes) {
        copies.push_back({destination, info.data, info.bytes});
      }
      temp_tensors.emplace_back(
        make_rt_tensor_from_device_ptr(destination, inputs_ordered[i].shape(),
          detail::CDtypeDesc(inputs_ordered[i].dtype())));
      result[i] = temp_tensors.back().get();
    }
    // Synchronous batched H2D reads the original disjoint Host buffers
    // directly. No CPU packing buffer, and no pending copy survives builder
    // failure.
    device.host_to_device_batch(copies);

    return std::exchange(result, {});
  }

  void visit(const op::Const *op, const Tensor & /*unused*/) override {
    temp_tensors.emplace_back(make_rt_tensor_from_const(op));
    result.push_back(temp_tensors.back().get());
  }

  void visit(const op::Runtime *op, const Tensor & /*unused*/) override {
    const auto *op_gert = dynamic_cast<const op::GERuntime *>(op);
    if (op_gert == nullptr) {
      throw forch::exception(
        "GE Graph only supports op::GERuntime as input data source");
    }
    result.push_back(op_gert->rt.get());
  }

  void visit(const op::Input * /*unused*/, const Tensor & /*unused*/) override {
    throw forch::exception(
      "forch Input Placeholder Tensor is not valid as runtime input data");
  }
  void visit(
    const op::Function * /*unused*/, const Tensor & /*unused*/) override {
    throw forch::exception(
      "forch Function Tensor is not valid as runtime input data");
  }
};

// Offer fixed output slots to GE and copy forwarded results back into them.
// This builder retains GE descriptors until all output transfers complete.
struct GERunOutputBuilder {
  const TensorList        &parameters;
  detail::GEExecution     &execution;
  std::vector<RtTensorPtr> views;

  GERunOutputBuilder(
    const TensorList &parameters, detail::GEExecution &execution)
      : parameters(parameters), execution(execution) {}

  std::vector<forch_ge_rt_tensor_t *> build() {
    std::vector<forch_ge_rt_tensor_t *> ge_outputs;
    views.reserve(parameters.size());
    ge_outputs.reserve(parameters.size());
    for (const auto &output : parameters) {
      auto *address =
        execution.output_address(execution.layout.outputs[views.size()]);
      views.emplace_back(make_rt_tensor_from_device_ptr(
        address, output.shape(), detail::CDtypeDesc(output.dtype())));
      ge_outputs.push_back(views.back().get());
    }
    return ge_outputs;
  }

  // Called only after synchronization. Keep views and the arena alive through
  // collection because GE can forward another output's address.
  TensorList collect() {
    TensorList outputs;
    for (size_t i = 0; i < views.size(); ++i) {
      const auto info = query(views[i].get());
      if (info.placement != FORCH_GE_PLACEMENT_DEVICE_HBM
        || info.storage_format != C_FORMAT_ND
        || Shape(info.storage_dims, info.storage_dims + info.storage_rank)
          != parameters[i].shape()
        || detail::c_to_forch_dtype(info.dtype) != parameters[i].dtype()
        || info.bytes != tensor_bytes(parameters[i])) {
        throw forch::exception("forch-ge: unexpected stream output descriptor");
      }
      auto *destination = execution.output_address(execution.layout.outputs[i]);
      // GE may forward an input/reference address instead of using our slot.
      // Finish the copy before releasing GE's output descriptor and its owner.
      if (info.bytes != 0 && info.data != destination) {
        if (aclrtMemcpy(destination, info.bytes, info.data, info.bytes,
              ACL_MEMCPY_DEVICE_TO_DEVICE)
          != ACL_SUCCESS) {
          throw exception("forch-ge: output staging copy failed");
        }
      }
      auto   rt = make_rt_tensor_from_device_ptr(destination,
          parameters[i].shape(), detail::CDtypeDesc(parameters[i].dtype()));
      Tensor t  = {
        {}, std::make_unique<GEDeviceRuntime>(std::move(rt), nullptr)};
      outputs.push_back(t.set_name(parameters[i].get_name()));
    }

    return outputs;
  }
};

} // namespace

TensorList GEBackend::Impl::run_graph(
  GEBackend::GEGraph::Impl *graph, const TensorList &inputs_unorderd) {
  if (graph->ge_state != GEBackend::GEGraph::Impl::GEBackendState::LOADED) {
    throw forch::exception("Graph must be loaded before running");
  }

  auto &execution = *graph->execution;
  if (execution.failed)
    throw exception(
      "forch-ge: execution failed; destroy this graph before reuse");
  GERunInputBuilder ge_inputs_builder;
  auto              ge_inputs = ge_inputs_builder.build(
    device, execution, graph->input_id_ge_to_forch, inputs_unorderd);
  GERunOutputBuilder ge_outputs_builder{graph->outputs, execution};
  auto               ge_outputs = ge_outputs_builder.build();

  const auto run_status = forch_ge_session_run_stream(ge_session,
    graph->ge_backend_graph_id, execution.stream, ge_inputs.data(),
    ge_inputs.size(), ge_outputs.data(), ge_outputs.size());
  // Submission errors can still leave queued work borrowing these buffers.
  // Keep all owners alive and drain the stream before reporting either error.
  const auto sync_status = aclrtSynchronizeStream(execution.stream);
  if (run_status != 0 || sync_status != ACL_SUCCESS) {
    execution.failed = true;
  }
  detail::shim_check(run_status, "forch_ge_session_run_stream");
  if (sync_status != ACL_SUCCESS) {
    throw forch::exception("forch-ge: aclrtSynchronizeStream failed: "
      + std::to_string(sync_status));
  }

  return ge_outputs_builder.collect();
}

} // namespace forch
