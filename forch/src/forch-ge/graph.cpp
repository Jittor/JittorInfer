// Turning a Forch DAG into a GE graph: the Visitor that emits Es nodes, the
// GEGraph handle, and the build options that go with AddGraph. The backend,
// its session and the execution path live in backend.cpp.

// Forch Header
#include "forch/backend/forch-ge.hpp"
#include "forch/exception.hpp"
#include "forch/forch.hpp"
#include "forch/ops.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/function.hpp"
#include "forch/ops/grouped_mat_mul.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/multi_output.hpp"
#include "forch/ops/mxfp8_ops.hpp"
#include "forch/ops/quant_mat_mul.hpp"
#include "forch/ops/runtime.hpp"

#include "../graph.hpp"

// Forch-ge Header
#include "forch-ge-common.hpp"
#include "op-registry.hpp"

// CANN C-only Header
#include "esb_funcs.h"
#include "ge_session_shim.h"
#include "graph/c_types.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace forch {

namespace {

const char *precision_mode_str(GEBackend::GEBuildOptions::PrecisionMode pm) {
  using PM = GEBackend::GEBuildOptions::PrecisionMode;
  switch (pm) {
  case PM::ForceFP16:
    return "fp16";
  case PM::AutoToFP16:
    return "mixed_float16";
  case PM::AutoToBF16:
    return "mixed_bfloat16";
  case PM::Origin:
    return "origin";
  }
  return "origin";
}

const char *const_lifecycle_str(GEBackend::GEBuildOptions::ConstLifecycle lc) {
  using LC = GEBackend::GEBuildOptions::ConstLifecycle;
  switch (lc) {
  case LC::Session:
    return "session";
  case LC::Graph:
    return "graph";
  }
  return "session";
}

std::string format_host_input_indexes(const std::vector<int64_t> &indexes) {
  std::string result;
  for (size_t i = 0; i < indexes.size(); ++i) {
    if (i > 0) {
      result += ';';
    }
    result += std::to_string(indexes[i]);
  }
  return result;
}

} // namespace

GEBackend::GEGraph::GEGraph(std::shared_ptr<Impl> impl)
    : Backend::Graph(std::move(impl)) {}

GEBackend::GEGraph::Impl *GEBackend::GEGraph::impl() {
  return static_cast<Impl *>(_impl.get());
}

const GEBackend::GEGraph::Impl *GEBackend::GEGraph::impl() const {
  return static_cast<const Impl *>(_impl.get());
}

GEBackend::GEGraph::Impl::~Impl() {
  try {
    if (ge_state == GEBackendState::LOADED) {
      ge_backend.impl()->unload_graph(this);
    }
  } catch (const std::exception &e) {
    logger()->error("Failed to unload GE graph");
  }
}

namespace detail {

struct GEGraphBuilder : public op::Visitor {
  EsCGraphBuilder          *builder;
  GEBackend::GEGraph::Impl *graph;
  std::vector<int64_t>      auto_H2D_copy_input_indexes;

  /// 已物化的多输出节点 → 全部输出 holders。按 node 指针去重,
  /// 保证同一逻辑节点(如同一 TopK)每图只调一次底层建图函数。
  std::map<const op::MultiOutputBase *, std::vector<EsCTensorHolder *>>
    built_multi_;
  std::map<std::string, EsCTensorHolder *> hoisted_in_graph_;
  bool has_quant_matmul_ = false;

  explicit GEGraphBuilder(GEBackend::GEGraph::Impl *graph)
      : builder(EsCreateGraphBuilder(graph->graph_name.c_str())), graph(graph) {
    if (builder == nullptr) {
      throw forch::exception(
        std::string("forch-ge: EsCreateGraphBuilder failed: ")
        + forch_ge_last_error());
    }
  }

  GEGraphBuilder(const GEGraphBuilder &)            = delete;
  GEGraphBuilder &operator=(const GEGraphBuilder &) = delete;
  GEGraphBuilder(GEGraphBuilder &&)                 = delete;
  GEGraphBuilder &operator=(GEGraphBuilder &&)      = delete;

  ~GEGraphBuilder() override {
    if (builder != nullptr) {
      EsDestroyGraphBuilder(builder);
    }
  }

  void visit(const op::Const *op, const Tensor &self) override {
    if (const auto *dref = dynamic_cast<const op::DeviceConstRef *>(op)) {
      if (auto hit = hoisted_in_graph_.find(dref->key);
        hit != hoisted_in_graph_.end()) {
        register_es_tensor(self, hit->second);
        return;
      }
      auto &cache = graph->ge_backend.impl()->device_const_cache;
      auto  it    = cache.find(dref->key);
      if (it == cache.end()) {
        throw forch::exception(
          "forch-ge: missing preloaded DeviceConstRef: " + dref->key);
      }
      auto input_ge_id = static_cast<int64_t>(graph->input_descs.size());
      graph->input_descs.push_back({dref->key, false});
      graph->bound_device_consts.emplace(
        static_cast<size_t>(input_ge_id), it->second);
      const auto      &sh = dref->shape_;
      const CDtypeDesc ddesc(dref->dtype_);
      EsCTensorHolder *holder = EsCreateGraphInputWithDetails(builder,
        input_ge_id, dref->key.c_str(), /*type=*/nullptr, ddesc.type,
        C_FORMAT_ND, sh.data(), static_cast<int64_t>(sh.size()));
      if (holder == nullptr) {
        throw forch::exception(
          std::string("forch-ge: EsCreateGraphInputWithDetails failed for "
                      "DeviceConstRef: ")
          + forch_ge_last_error());
      }
      hoisted_in_graph_.emplace(dref->key, holder);
      register_es_tensor(self, holder);
      return;
    }

    const auto      &shape = op->shape();
    const CDtypeDesc desc  = CDtypeDesc(op->dtype());

    int64_t shape_size = 1;
    for (auto d : shape) {
      shape_size *= d;
    }
    const size_t data_size = static_cast<size_t>(shape_size) * desc.size;

    std::string cname_str;
    auto       &hcache = graph->ge_backend.impl()->const_hash_cache;
    constexpr size_t kHoistConstBytes     = 1ULL << 20;
    constexpr size_t kCacheHashMinBytes   = 16ULL << 20;
    const void      *sample_buf           = nullptr;
    uint64_t         sample_sig0          = 0;
    uint64_t         sample_sig1          = 0;
    if (data_size >= kCacheHashMinBytes) {
      if (const auto *cc = dynamic_cast<const op::ConstConcat *>(op)) {
        if (!cc->parts.empty()) {
          const auto *p0 = dynamic_cast<const op::Const *>(cc->parts[0].get_op());
          sample_buf = p0 ? p0->buffer() : nullptr;
          if (sample_buf && cc->part_bytes[0] >= 16) {
            std::memcpy(&sample_sig0, sample_buf, 8);
            std::memcpy(&sample_sig1,
              static_cast<const uint8_t *>(sample_buf) + cc->part_bytes[0] - 8, 8);
          }
        }
      } else {
        sample_buf = op->buffer();
        if (sample_buf && data_size >= 16) {
          std::memcpy(&sample_sig0, sample_buf, 8);
          std::memcpy(&sample_sig1,
            static_cast<const uint8_t *>(sample_buf) + data_size - 8, 8);
        }
      }
      if (auto hit = hcache.find(static_cast<const void *>(op));
        hit != hcache.end() && hit->second.shape == shape
        && hit->second.dtype == op->dtype() && hit->second.buf == sample_buf
        && hit->second.sig0 == sample_sig0 && hit->second.sig1 == sample_sig1) {
        cname_str = hit->second.cname;
      }
    }
    if (cname_str.empty()) {
      uint64_t h = 1469598103934665603ULL;
      auto     mix64 = [&h](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
          h ^= (v >> (i * 8)) & 0xFFULL;
          h *= 1099511628211ULL;
        }
      };
      mix64(static_cast<uint64_t>(op->dtype()));
      mix64(static_cast<uint64_t>(shape.size()));
      for (auto d : shape) {
        mix64(static_cast<uint64_t>(d));
      }
      auto hash_bytes = [&h](const uint8_t *cbytes, size_t len) {
        uint64_t h0 = h, h1 = h ^ 0x9e3779b97f4a7c15ULL,
                 h2 = h ^ 0xbf58476d1ce4e5b9ULL, h3 = h ^ 0x94d049bb133111ebULL;
        size_t       k   = 0;
        const size_t n32 = len & ~size_t{31};
        for (; k < n32; k += 32) {
          uint64_t w0, w1, w2, w3;
          std::memcpy(&w0, cbytes + k, 8);
          std::memcpy(&w1, cbytes + k + 8, 8);
          std::memcpy(&w2, cbytes + k + 16, 8);
          std::memcpy(&w3, cbytes + k + 24, 8);
          h0 = (h0 ^ w0) * 1099511628211ULL;
          h1 = (h1 ^ w1) * 1099511628211ULL;
          h2 = (h2 ^ w2) * 1099511628211ULL;
          h3 = (h3 ^ w3) * 1099511628211ULL;
        }
        h = h0 ^ (h1 * 0x9e3779b97f4a7c15ULL) ^ (h2 * 0xbf58476d1ce4e5b9ULL)
          ^ (h3 * 0x94d049bb133111ebULL);
        for (; k < len; ++k) {
          h ^= cbytes[k];
          h *= 1099511628211ULL;
        }
      };
      if (const auto *cc = dynamic_cast<const op::ConstConcat *>(op)) {
        for (size_t i = 0; i < cc->parts.size(); ++i) {
          const auto *part_c =
            dynamic_cast<const op::Const *>(cc->parts[i].get_op());
          hash_bytes(
            static_cast<const uint8_t *>(part_c->buffer()), cc->part_bytes[i]);
        }
      } else {
        hash_bytes(static_cast<const uint8_t *>(op->buffer()), data_size);
      }
      char cname_buf[32];
      std::snprintf(cname_buf, sizeof(cname_buf), "cst_%016llx",
        static_cast<unsigned long long>(h));
      cname_str.assign(cname_buf);
      if (data_size >= kCacheHashMinBytes) {
        hcache.insert_or_assign(static_cast<const void *>(op),
          GEBackend::Impl::ConstHashEntry{
            cname_str, shape, op->dtype(), sample_buf, sample_sig0, sample_sig1});
      }
    }
    const char *cname_cstr = cname_str.c_str();

    // Large immutable weights (>= 1 MiB) are hoisted once into NPU HBM and
    // bound as device-resident graph inputs.
    if (data_size >= kHoistConstBytes) {
      if (auto hit = hoisted_in_graph_.find(cname_str);
        hit != hoisted_in_graph_.end()) {
        register_es_tensor(self, hit->second);
        return;
      }
      auto &cache = graph->ge_backend.impl()->device_const_cache;
      auto  it    = cache.find(cname_str);
      if (it == cache.end()) {
        it = cache
               .emplace(cname_str, graph->ge_backend.impl()->move_to_device(self))
               .first;
      }
      auto input_ge_id = static_cast<int64_t>(graph->input_descs.size());
      graph->input_descs.push_back({cname_str, false});
      graph->bound_device_consts.emplace(
        static_cast<size_t>(input_ge_id), it->second);
      EsCTensorHolder *holder = EsCreateGraphInputWithDetails(builder,
        input_ge_id, cname_str.c_str(), /*type=*/nullptr, desc.type,
        C_FORMAT_ND, shape.data(), static_cast<int64_t>(shape.size()));
      if (holder == nullptr) {
        throw forch::exception(
          std::string("forch-ge: EsCreateGraphInputWithDetails failed for "
                      "hoisted Const: ")
          + forch_ge_last_error());
      }
      hoisted_in_graph_.emplace(std::move(cname_str), holder);
      register_es_tensor(self, holder);
      return;
    }

    EsCTensorHolder *value = forch_ge_create_const_named(builder, op->buffer(),
      data_size, shape.data(), shape.size(), desc.type, cname_cstr);
    auto            *holder = value;
    if (holder == nullptr) {
      throw forch::exception(
        std::string("forch-ge: forch_ge_create_const_named failed for Const: ")
        + forch_ge_last_error());
    }
    register_es_tensor(self, holder);
  }

  void visit(const op::Input *op, const Tensor &self) override {
    auto input_ge_id = static_cast<int64_t>(graph->input_descs.size());
    graph->input_descs.push_back(
      {self.get_name(), op->forch_ge_auto_H2D_copy_enabled()});

    if (op->forch_ge_auto_H2D_copy_enabled()) {
      auto_H2D_copy_input_indexes.push_back(input_ge_id);
    }

    const auto      &shape = op->shape();
    const CDtypeDesc desc  = CDtypeDesc(op->dtype());

    EsCTensorHolder *holder = EsCreateGraphInputWithDetails(builder,
      input_ge_id, self.get_name().c_str(), /*type=*/nullptr, desc.type,
      C_FORMAT_ND, shape.data(), static_cast<int64_t>(shape.size()));
    if (holder == nullptr) {
      throw forch::exception(
        std::string("forch-ge: EsCreateGraphInputWithDetails failed: ")
        + forch_ge_last_error());
    }
    register_es_tensor(self, holder);
  }

  /// 物化 self 的全部输入并收集它们的 holder。GEOpContext 只是个视图,所以
  /// 返回值必须活到 emit 调用结束。
  std::vector<EsCTensorHolder *> input_holders(const Tensor &self) {
    std::vector<EsCTensorHolder *> holders;
    holders.reserve(self.get_inputs().size());
    for (const auto &input : self.get_inputs()) {
      holders.push_back(build_es_tensor(input));
    }
    return holders;
  }

  void visit(const op::Function *op, const Tensor &self) override {
    if (dynamic_cast<const op::QuantMatMul *>(op) != nullptr
      || dynamic_cast<const op::QuantGroupedMatMul *>(op) != nullptr) {
      has_quant_matmul_ = true;
    }
    const auto holders = input_holders(self);
    register_es_tensor(
      self, GEOpRegistry::emit({builder, holders, self.get_inputs()}, op));
  }

  void visit(const op::MultiOutputPort *op, const Tensor &self) override {
    // 端口张量的输入 == 多输出节点的输入。
    const auto holders = input_holders(self);

    // 节点只物化一次(按 node 指针去重)。
    const auto *node = op->node.get();
    auto        it   = built_multi_.find(node);
    if (it == built_multi_.end()) {
      it = built_multi_
             .emplace(node,
               GEOpRegistry::emit({builder, holders, self.get_inputs()}, node))
             .first;
    }

    // 本端口按自身 tensor id 注册进 pool,供后续复用 / 图输出。路数与
    // n_outputs() 一致由注册表保证,这里只需防住端口自身的越界。
    if (op->index >= it->second.size()) {
      throw forch::exception("forch-ge: MultiOutputPort index out of range");
    }
    register_es_tensor(self, it->second[op->index]);
  }

  void visit(const op::Runtime * /*unused*/, const Tensor &self) override {
    // 带上张量名：裸 Runtime 混入建图 DAG 时能直接定位是哪个节点
    throw forch::exception("Forch Runtime Tensor ('" + self.get_name()
      + "') cannot be used in GE graph, use Input instead");
  }

  void register_es_tensor(
    const Tensor &tensor, EsCTensorHolder *es_tensor) const {
    graph->pool.emplace(tensor.get_id(), es_tensor);
  }

  // Build or retrieve the GE tensor for the given Forch tensor.
  EsCTensorHolder *build_es_tensor(const Tensor &tensor) {
    auto it = graph->pool.find(tensor.get_id());
    if (it != graph->pool.end()) {
      return it->second;
    }
    tensor.get_op()->accept(this, tensor);
    return graph->pool.at(tensor.get_id());
  }
};

} // namespace detail

GEBackend::GEGraph::Impl::Impl(
  GEBackend ge_backend, TensorList outputs, const std::string &name)
    : outputs(std::move(outputs)),
      graph_name(name.empty() ? std::string("ge-graph") : name),
      ge_backend(std::move(ge_backend)) {}

void GEBackend::GEGraph::Impl::compile() {
  ge_backend.impl()->compile_graph(this);
}

void GEBackend::GEGraph::Impl::load() {
  ge_backend.impl()->load_graph(this);
}

TensorList GEBackend::GEGraph::Impl::run(const TensorList &inputs_unorderd) {
  return ge_backend.impl()->run_graph(this, inputs_unorderd);
}

GEBackend::GEGraph GEBackend::Impl::build(
  std::shared_ptr<Backend::Impl> backend_impl, const forch::Graph &graph,
  const GEBuildOptions &ge_options) {
  auto ge_backend = GEBackend(
    std::static_pointer_cast<GEBackend::Impl>(std::move(backend_impl)));

  std::string graph_name = graph.name();
  if (graph_name.empty()) {
    graph_name = "ge-graph";
  }

  auto ge_graph = GEBackend::GEGraph(std::make_shared<GEBackend::GEGraph::Impl>(
    ge_backend, graph.outputs(), graph_name));
  auto *ge_graph_impl = ge_graph.impl();

  detail::GEGraphBuilder builder(ge_graph_impl);
  int64_t                output_index = 0;
  for (const auto &tensor : ge_graph_impl->outputs) {
    auto    *holder = builder.build_es_tensor(tensor);
    uint32_t rc     = EsSetGraphOutput(holder, output_index++);
    if (rc != 0U) {
      throw forch::exception(
        std::string("forch-ge: EsSetGraphOutput failed: rc=")
        + std::to_string(rc) + " ge_msg=" + forch_ge_get_ge_error_msg()
        + " shim=" + forch_ge_last_error());
    }
  }
  std::string host_input_indexes_str = ge_options.enable_host_input_indexes
    ? format_host_input_indexes(builder.auto_H2D_copy_input_indexes)
    : "";
  auto effective_precision = ge_options.precision_mode;
  if (builder.has_quant_matmul_
    && effective_precision == GEBuildOptions::PrecisionMode::AutoToBF16) {
    logger()->info("forch-ge: graph '{}' uses QuantMatMul; overriding "
                   "precision_mode auto_bf16 -> origin to preserve FP32 "
                   "quantization scales",
      graph_name);
    effective_precision = GEBuildOptions::PrecisionMode::Origin;
  }
  const char *const options[][2] = {
    {"ge.exec.precision_mode_v2", precision_mode_str(effective_precision)},
    {"ge.exec.hostInputIndexes", host_input_indexes_str.c_str()},
    {"ge.constLifecycle", const_lifecycle_str(ge_options.const_lifecycle)}};
  const uint32_t graph_id = graph_cnt++;
  detail::shim_check(
    forch_ge_session_add_graph(ge_session, graph_id, builder.builder, options,
      sizeof(options) / sizeof(options[0])),
    "forch_ge_session_add_graph");
  ge_graph_impl->ge_backend_graph_id = graph_id;
  ge_graph_impl->ge_state = GEBackend::GEGraph::Impl::GEBackendState::ADDED;
  // Release Forch DAG and temporary ES holder pool immediately; runtime only
  // needs output names and compact input_descs.
  ge_graph_impl->output_names.reserve(ge_graph_impl->outputs.size());
  for (const auto &t : ge_graph_impl->outputs) {
    ge_graph_impl->output_names.push_back(t.get_name());
  }
  ge_graph_impl->outputs.clear();
  ge_graph_impl->pool.clear();

  return ge_graph;
}

} // namespace forch
