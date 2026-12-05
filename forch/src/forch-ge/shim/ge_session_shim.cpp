/**
 * forch-ge: GE Session shim implementation.
 *
 * 这是 forch-ge 内部唯一保留 _GLIBCXX_USE_CXX11_ABI=0 + google=ascend_private
 * 的 TU。 所有需要 ge::GeSession / gert::Tensor / std::map<AscendString,...>
 * 的代码都集中在此。
 */
#include "ge_session_shim.h"

#include "ge/compliant_node_builder.h"
#include "ge/es_c_graph_builder.h"
#include "ge/esb_funcs.h"
#include "ge/ge_api_v2.h"

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tensor.h"
#include "exe_graph/runtime/tensor_data.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

thread_local std::string g_last_error; // NOLINT

void set_error(const char *msg) {
  g_last_error.assign((msg != nullptr) ? msg : "");
}

void set_ge_error(ge::Status status, const char *prefix) {
  std::string msg = (prefix != nullptr) ? prefix : "GE call failed";
  msg += ": status=";
  msg += std::to_string(status);
  msg += "\n== GE Error Message ==\n";
  msg += ge::GEGetErrorMsgV3().GetString();
  g_last_error = std::move(msg);
}

enum class InitState { Uninitialized, Active, Finalized };
InitState g_init_state = InitState::Uninitialized;

} // namespace

extern "C" {

struct forch_ge_session {
  ge::GeSession *session;
};

struct forch_ge_rt_tensor {
  gert::Tensor tensor;
};

const char *forch_ge_last_error(void) {
  return g_last_error.c_str();
}

const char *forch_ge_get_ge_error_msg(void) {
  static thread_local std::string last_msg;
  last_msg.assign(ge::GEGetErrorMsgV3().GetString());
  return last_msg.c_str();
}

int forch_ge_init(const char *const (*options)[2], size_t n_options) {
  if (g_init_state != InitState::Uninitialized) {
    set_error("forch_ge_init: GE was already initialized in this process");
    return -1;
  }
  if (n_options > 0 && options == nullptr) {
    set_error("forch_ge_init: null options with non-zero count");
    return -1;
  }
  std::map<ge::AscendString, ge::AscendString> ge_options;
  ge_options.emplace("ge.graphRunMode", "0");
  for (size_t i = 0; i < n_options; ++i) {
    const char *key = options[i][0];
    const char *val = options[i][1];
    if (key == nullptr || val == nullptr) {
      set_error("forch_ge_init: null key or value in options");
      return -1;
    }
    ge_options.insert_or_assign(ge::AscendString(key), ge::AscendString(val));
  }

  auto status = ge::GEInitializeV2(ge_options);
  if (status != ge::SUCCESS) {
    set_ge_error(status, "GEInitializeV2 failed");
    return -1;
  }
  g_init_state = InitState::Active;
  return 0;
}

int forch_ge_finalize(void) {
  if (g_init_state == InitState::Active) {
    auto status  = ge::GEFinalizeV2();
    g_init_state = InitState::Finalized;
    if (status != ge::SUCCESS) {
      set_ge_error(status, "GEFinalizeV2 failed");
      return -1;
    }
  }
  return 0;
}

forch_ge_session_t *forch_ge_session_create(void) {
  auto *handle = new (std::nothrow) forch_ge_session_t();
  if (handle == nullptr) {
    set_error("forch_ge_session_create: out of memory");
    return nullptr;
  }
  std::map<ge::AscendString, ge::AscendString> options;
  handle->session = new (std::nothrow) ge::GeSession(options);
  if (handle->session == nullptr) {
    delete handle;
    set_error("forch_ge_session_create: failed to construct GeSession");
    return nullptr;
  }
  return handle;
}

void forch_ge_session_destroy(forch_ge_session_t *s) {
  if (s == nullptr) {
    return;
  }
  delete s->session;
  delete s;
}

int forch_ge_session_add_graph(forch_ge_session_t *s, uint32_t graph_id,
  EsCGraphBuilder *builder, const char *const (*options)[2], size_t n_options) {
  if (s == nullptr || s->session == nullptr || builder == nullptr) {
    set_error("forch_ge_session_add_graph: null argument");
    return -1;
  }
  if (n_options > 0 && options == nullptr) {
    set_error("forch_ge_session_add_graph: null options with non-zero count");
    return -1;
  }

  // EsBuildGraphAndReset 返回的 EsCGraph* 与 ge::Graph* 是同一对象的两种视图，
  // 参见 es_graph_builder.h 中 GeGraphsToEsCGraphs 的实现。我们只需在 AddGraph
  // 后销毁这个 ge::Graph（GeSession::AddGraph 内部会做注册所需的拷贝）。
  EsCGraph *esc_graph = EsBuildGraphAndReset(builder);
  if (esc_graph == nullptr) {
    set_error("forch_ge_session_add_graph: EsBuildGraphAndReset returned null");
    return -1;
  }
  std::unique_ptr<ge::Graph> ge_graph(reinterpret_cast<ge::Graph *>(esc_graph));

  std::map<ge::AscendString, ge::AscendString> ge_options;
  for (size_t i = 0; i < n_options; ++i) {
    const char *key = options[i][0];
    const char *val = options[i][1];
    if (key == nullptr || val == nullptr) {
      set_error("forch_ge_session_add_graph: null key or value in options");
      return -1;
    }
    ge_options.emplace(key, val);
  }

  auto status = s->session->AddGraph(graph_id, *ge_graph, ge_options);
  if (status != ge::SUCCESS) {
    set_ge_error(status, "GeSession::AddGraph failed");
    return -1;
  }
  return 0;
}

int forch_ge_session_compile(forch_ge_session_t *s, uint32_t graph_id) {
  if (s == nullptr || s->session == nullptr) {
    set_error("forch_ge_session_compile: null session");
    return -1;
  }
  auto status = s->session->CompileGraph(graph_id);
  if (status != ge::SUCCESS) {
    set_ge_error(status, "GeSession::CompileGraph failed");
    return -1;
  }
  return 0;
}

int forch_ge_session_load(forch_ge_session_t *s, uint32_t graph_id) {
  if (s == nullptr || s->session == nullptr) {
    set_error("forch_ge_session_load: null session");
    return -1;
  }
  const std::map<ge::AscendString, ge::AscendString> options;
  auto status = s->session->LoadGraph(graph_id, options, nullptr);
  if (status != ge::SUCCESS) {
    set_ge_error(status, "GeSession::LoadGraph failed");
    return -1;
  }
  return 0;
}

int forch_ge_session_remove(forch_ge_session_t *s, uint32_t graph_id) {
  if (s == nullptr || s->session == nullptr) {
    set_error("forch_ge_session_remove: null session");
    return -1;
  }
  auto status = s->session->RemoveGraph(graph_id);
  if (status != ge::SUCCESS) {
    set_ge_error(status, "GeSession::RemoveGraph failed");
    return -1;
  }
  return 0;
}

namespace {

// 借用一份 gert::Tensor 用于送入 RunGraph：复用 addr，禁用 manager
// 避免重复释放。
gert::Tensor make_view(const gert::Tensor &src) {
  gert::StorageShape ss;
  ss.MutableOriginShape()  = src.GetOriginShape();
  ss.MutableStorageShape() = src.GetStorageShape();

  gert::Tensor     view(ss, src.GetFormat(), src.GetDataType());
  const auto      &td = src.GetTensorData();
  gert::TensorData td_view(
    td.GetAddr(), nullptr, td.GetSize(), td.GetPlacement());
  view.SetData(std::move(td_view));
  return view;
}

} // namespace

int forch_ge_session_run(forch_ge_session_t *s, uint32_t graph_id,
  forch_ge_rt_tensor_t *const *inputs, size_t n_in,
  forch_ge_rt_tensor_t ***outputs_out, size_t *n_out) {
  if (s == nullptr || s->session == nullptr || outputs_out == nullptr
    || n_out == nullptr) {
    set_error("forch_ge_session_run: null argument");
    return -1;
  }
  *outputs_out = nullptr;
  *n_out       = 0;

  std::vector<gert::Tensor> ge_inputs;
  ge_inputs.reserve(n_in);
  for (size_t i = 0; i < n_in; ++i) {
    if (inputs[i] == nullptr) {
      set_error("forch_ge_session_run: null input tensor");
      return -1;
    }
    ge_inputs.emplace_back(make_view(inputs[i]->tensor));
  }

  std::vector<gert::Tensor> ge_outputs;
  auto status = s->session->RunGraph(graph_id, ge_inputs, ge_outputs);
  if (status != ge::SUCCESS) {
    set_ge_error(status, "GeSession::RunGraph failed");
    return -1;
  }

  auto **arr = static_cast<forch_ge_rt_tensor_t **>(
    std::malloc(sizeof(forch_ge_rt_tensor_t *) * ge_outputs.size()));
  if (arr == nullptr && !ge_outputs.empty()) {
    set_error("forch_ge_session_run: out of memory");
    return -1;
  }
  for (size_t i = 0; i < ge_outputs.size(); ++i) {
    arr[i] = new (std::nothrow) forch_ge_rt_tensor_t();
    if (arr[i] == nullptr) {
      for (size_t j = 0; j < i; ++j) {
        delete arr[j];
      }
      std::free(arr);
      set_error("forch_ge_session_run: out of memory");
      return -1;
    }
    arr[i]->tensor = std::move(ge_outputs[i]);
  }

  *outputs_out = arr;
  *n_out       = ge_outputs.size();
  return 0;
}

forch_ge_rt_tensor_t *forch_ge_rt_tensor_from_ptr(const void *data_ptr,
  forch_ge_placement_t placement, const int64_t *dims, int64_t dim_num,
  C_DataType dtype, C_Format format) {
  auto *handle = new (std::nothrow) forch_ge_rt_tensor_t();
  if (handle == nullptr) {
    set_error("forch_ge_rt_tensor_from_ptr: out of memory");
    return nullptr;
  }

  gert::Shape shape;
  shape.SetDimNum(dim_num);
  for (int64_t i = 0; i < dim_num; ++i) {
    shape.SetDim(i, dims[i]);
  }
  gert::StorageShape storage_shape;
  storage_shape.MutableOriginShape()  = shape;
  storage_shape.MutableStorageShape() = shape;
  const gert::StorageFormat storage_format(
    static_cast<ge::Format>(format), static_cast<ge::Format>(format), {});

  gert::Tensor t(
    storage_shape, storage_format, static_cast<ge::DataType>(dtype));

  const size_t elem_size =
    static_cast<size_t>(ge::GetSizeInBytes(1, t.GetDataType()));
  const size_t data_size = static_cast<size_t>(t.GetShapeSize()) * elem_size;

  if (data_ptr == nullptr && data_size > 0) {
    delete handle;
    set_error("forch_ge_rt_tensor_from_ptr: null data_ptr with non-zero size");
    return nullptr;
  }

  gert::TensorData td(const_cast<void *>(data_ptr), nullptr, data_size,
    static_cast<gert::TensorPlacement>(placement));
  t.SetData(std::move(td));
  handle->tensor = std::move(t);
  return handle;
}

void forch_ge_rt_tensor_destroy(forch_ge_rt_tensor_t *t) {
  delete t;
}

int forch_ge_rt_tensor_info(
  const forch_ge_rt_tensor_t *t, forch_ge_rt_tensor_info_t *out) {
  if (t == nullptr || out == nullptr) {
    set_error("forch_ge_rt_tensor_info: null argument");
    return -1;
  }
  const auto &origin  = t->tensor.GetOriginShape();
  const auto &storage = t->tensor.GetStorageShape();

  out->data           = const_cast<void *>(t->tensor.GetAddr());
  out->origin_rank    = static_cast<int64_t>(origin.GetDimNum());
  out->storage_rank   = static_cast<int64_t>(storage.GetDimNum());
  out->origin_dims    = &origin[0];
  out->storage_dims   = &storage[0];
  out->dtype          = static_cast<C_DataType>(t->tensor.GetDataType());
  out->origin_format  = static_cast<C_Format>(t->tensor.GetOriginFormat());
  out->storage_format = static_cast<C_Format>(t->tensor.GetStorageFormat());
  return 0;
}

// 带自定义名字的 Const 节点：镜像 es_graph_builder.h 的 EsConst 模板，
// 但名字由调用方给定（内容寻址），不再走 GenerateNodeName 自动命名。
EsCTensorHolder *forch_ge_create_const_named(EsCGraphBuilder *owner,
  const void *value, size_t data_size, const int64_t *dims, size_t dim_num,
  C_DataType data_type, const char *name) {
  if (owner == nullptr || value == nullptr || name == nullptr) {
    set_error("forch_ge_create_const_named: null owner/value/name");
    return nullptr;
  }
  auto &builder  = *owner;
  auto  ge_graph = builder.GetGraph();

  ge::Shape      shape{std::vector<int64_t>(dims, dims + dim_num)};
  ge::TensorDesc td{shape, ge::FORMAT_ND, static_cast<ge::DataType>(data_type)};
  td.SetOriginShape(shape);
  auto tensor = std::unique_ptr<ge::Tensor>(new (std::nothrow) ge::Tensor(td));
  if (tensor == nullptr) {
    set_error("forch_ge_create_const_named: tensor create failed");
    return nullptr;
  }
  tensor->SetData(reinterpret_cast<const uint8_t *>(value), data_size);
  auto av = ge::AttrValue();
  if (av.SetAttrValue(*tensor) != ge::GRAPH_SUCCESS) {
    set_error("forch_ge_create_const_named: SetAttrValue failed");
    return nullptr;
  }

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("Const")
      .Name(name)
      .IrDefOutputs(
        {{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
      .IrDefAttrs({{"value", ge::es::CompliantNodeBuilder::kEsAttrOptional,
        "VT_TENSOR", av}})
      .InstanceOutputShape("y", tensor->GetTensorDesc().GetShape().GetDims())
      .InstanceOutputDataType("y", static_cast<ge::DataType>(data_type))
      .InstanceOutputFormat("y", ge::FORMAT_ND)
      .Build();
  return builder.GetTensorHolderFromNode(node, 0);
}

EsCTensor *forch_ge_create_tensor(const void *value, size_t data_size,
  const int64_t *dims, size_t dim_num, C_DataType data_type) {
  if (dim_num > 0 && dims == nullptr) {
    set_error("forch_ge_create_tensor: null dims with non-zero dim_num");
    return nullptr;
  }
  if (value == nullptr && data_size > 0) {
    set_error("forch_ge_create_tensor: null value with non-zero data_size");
    return nullptr;
  }
  std::vector<int64_t> dims_vec;
  if (dim_num > 0) {
    dims_vec.assign(dims, dims + dim_num);
  }
  ge::Shape      shape{dims_vec};
  ge::TensorDesc td{shape, ge::FORMAT_ND, static_cast<ge::DataType>(data_type)};
  td.SetOriginShape(shape);

  auto tensor = std::unique_ptr<ge::Tensor>(new (std::nothrow) ge::Tensor(td));
  if (tensor == nullptr) {
    std::string msg = "forch_ge_create_tensor: connot create tensor of type("
      + std::to_string(data_type) + ")";
    set_error(msg.c_str());
    return nullptr;
  }
  tensor->SetData(reinterpret_cast<const uint8_t *>(value), data_size);
  return reinterpret_cast<EsCTensor *>(tensor.release());
}

forch_ge_cgdr_output_t forch_ge_create_chunk_gated_delta_rule(
  EsCGraphBuilder *owner, EsCTensorHolder *query, EsCTensorHolder *key,
  EsCTensorHolder *value, EsCTensorHolder *beta, EsCTensorHolder *initial_state,
  EsCTensorHolder *actual_seq_lengths, EsCTensorHolder *g, float scale_value,
  const int64_t *out_dims, size_t out_dim_num, C_DataType out_dtype,
  const int64_t *state_dims, size_t state_dim_num, C_DataType state_dtype) {
  if (owner == nullptr || query == nullptr || key == nullptr || value == nullptr
    || beta == nullptr || initial_state == nullptr
    || actual_seq_lengths == nullptr) {
    set_error("forch_ge_create_chunk_gated_delta_rule: null required input");
    return {nullptr, nullptr};
  }
  auto &builder  = *owner;
  auto  ge_graph = builder.GetGraph();

  std::vector<int64_t> out_shape(out_dims, out_dims + out_dim_num);
  std::vector<int64_t> state_shape(state_dims, state_dims + state_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("ChunkGatedDeltaRule")
      .Name(builder.GenerateNodeName("ChunkGatedDeltaRule").GetString())
      .IrDefInputs({
        {"query", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"key", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"value", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"beta", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"initial_state", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"actual_seq_lengths", ge::es::CompliantNodeBuilder::kEsIrInputRequired,
          ""},
        {"g", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
      })
      .IrDefOutputs({
        {"out", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        {"final_state", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"scale_value", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFromIfNotEqual(scale_value, static_cast<float>(1.0F))},
      })
      .InstanceOutputShape("out", out_shape)
      .InstanceOutputDataType("out", static_cast<ge::DataType>(out_dtype))
      .InstanceOutputFormat("out", ge::FORMAT_ND)
      .InstanceOutputShape("final_state", state_shape)
      .InstanceOutputDataType(
        "final_state", static_cast<ge::DataType>(state_dtype))
      .InstanceOutputFormat("final_state", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(st, "ChunkGatedDeltaRule AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(query, 0) || !link(key, 1) || !link(value, 2) || !link(beta, 3)
    || !link(initial_state, 4) || !link(actual_seq_lengths, 5)) {
    return {nullptr, nullptr};
  }
  if (g != nullptr && !link(g, 6)) {
    return {nullptr, nullptr};
  }
  return {
    builder.GetTensorHolderFromNode(node, 0),
    builder.GetTensorHolderFromNode(node, 1),
  };
}

forch_ge_causal_conv1d_output_t forch_ge_create_causal_conv1d(
  EsCGraphBuilder *owner, EsCTensorHolder *x, EsCTensorHolder *weight,
  EsCTensorHolder *conv_states, EsCTensorHolder *bias,
  EsCTensorHolder *query_start_loc, EsCTensorHolder *cache_indices,
  EsCTensorHolder *initial_state_mode, EsCTensorHolder *num_accepted_tokens,
  const char *activation_mode, int64_t null_block_id,
  const int64_t *state_dims, size_t state_dim_num, C_DataType state_dtype,
  const int64_t *y_dims, size_t y_dim_num, C_DataType y_dtype) {
  if (owner == nullptr || x == nullptr || weight == nullptr
    || conv_states == nullptr) {
    set_error("forch_ge_create_causal_conv1d: null required input");
    return {nullptr, nullptr};
  }
  auto &builder  = *owner;
  auto  ge_graph = builder.GetGraph();

  std::vector<int64_t> state_shape(state_dims, state_dims + state_dim_num);
  std::vector<int64_t> y_shape(y_dims, y_dims + y_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("CausalConv1d")
      .Name(builder.GenerateNodeName("CausalConv1d").GetString())
      .IrDefInputs({
        {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"weight", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"conv_states", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"bias", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
        {"query_start_loc", ge::es::CompliantNodeBuilder::kEsIrInputOptional,
          ""},
        {"cache_indices", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
        {"initial_state_mode", ge::es::CompliantNodeBuilder::kEsIrInputOptional,
          ""},
        {"num_accepted_tokens",
          ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
      })
      .IrDefOutputs({
        {"conv_states", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        {"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"activation_mode", ge::es::CompliantNodeBuilder::kEsAttrOptional,
          "String", ge::es::CreateFrom(ge::AscendString(activation_mode))},
        {"null_block_id", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(null_block_id)},
      })
      .InstanceOutputShape("conv_states", state_shape)
      .InstanceOutputDataType(
        "conv_states", static_cast<ge::DataType>(state_dtype))
      .InstanceOutputFormat("conv_states", ge::FORMAT_ND)
      .InstanceOutputShape("y", y_shape)
      .InstanceOutputDataType("y", static_cast<ge::DataType>(y_dtype))
      .InstanceOutputFormat("y", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(st, "CausalConv1d AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(x, 0) || !link(weight, 1) || !link(conv_states, 2)) {
    return {nullptr, nullptr};
  }
  if (bias != nullptr && !link(bias, 3))
    return {nullptr, nullptr};
  if (query_start_loc != nullptr && !link(query_start_loc, 4))
    return {nullptr, nullptr};
  if (cache_indices != nullptr && !link(cache_indices, 5))
    return {nullptr, nullptr};
  if (initial_state_mode != nullptr && !link(initial_state_mode, 6))
    return {nullptr, nullptr};
  if (num_accepted_tokens != nullptr && !link(num_accepted_tokens, 7))
    return {nullptr, nullptr};
  return {
    builder.GetTensorHolderFromNode(node, 0),
    builder.GetTensorHolderFromNode(node, 1),
  };
}

forch_ge_swiglu_gq_output_t forch_ge_create_swiglu_group_quant(
  EsCGraphBuilder *owner, EsCTensorHolder *x, int64_t dst_type,
  int64_t quant_mode, int64_t block_size, bool round_scale, float clamp_limit,
  float dst_type_max, bool output_origin, float alpha, float bias,
  const int64_t *y_dims, size_t y_dim_num, C_DataType y_dtype,
  const int64_t *s_dims, size_t s_dim_num, C_DataType s_dtype,
  C_DataType orig_dtype) {
  if (owner == nullptr || x == nullptr) {
    set_error("forch_ge_create_swiglu_group_quant: null required input");
    return {nullptr, nullptr};
  }
  auto &builder  = *owner;
  auto  ge_graph = builder.GetGraph();

  std::vector<int64_t> y_shape(y_dims, y_dims + y_dim_num);
  std::vector<int64_t> s_shape(s_dims, s_dims + s_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("SwigluGroupQuant")
      .Name(builder.GenerateNodeName("SwigluGroupQuant").GetString())
      .IrDefInputs({
        {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"weight", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
        {"group_index", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
        {"scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
      })
      .IrDefOutputs({
        {"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        {"y_scale", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        {"y_origin", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"dst_type", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(dst_type)},
        {"quant_mode", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(quant_mode)},
        {"block_size", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(block_size)},
        {"round_scale", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Bool",
          ge::es::CreateFrom(round_scale)},
        {"clamp_limit", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(clamp_limit)},
        {"dst_type_max", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(dst_type_max)},
        {"output_origin", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Bool",
          ge::es::CreateFrom(output_origin)},
        {"alpha", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(alpha)},
        {"bias", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(bias)},
      })
      .InstanceOutputShape("y", y_shape)
      .InstanceOutputDataType("y", static_cast<ge::DataType>(y_dtype))
      .InstanceOutputFormat("y", ge::FORMAT_ND)
      .InstanceOutputShape("y_scale", s_shape)
      .InstanceOutputDataType("y_scale", static_cast<ge::DataType>(s_dtype))
      .InstanceOutputFormat("y_scale", ge::FORMAT_ND)
      .InstanceOutputShape("y_origin", y_shape)
      .InstanceOutputDataType("y_origin", static_cast<ge::DataType>(orig_dtype))
      .InstanceOutputFormat("y_origin", ge::FORMAT_ND)
      .Build();

  auto st = ge::es::AddEdgeAndUpdatePeerDesc(
    *ge_graph, x->GetProducer(), x->GetOutIndex(), node, 0);
  if (st != ge::GRAPH_SUCCESS) {
    set_ge_error(st, "SwigluGroupQuant AddEdgeAndUpdatePeerDesc failed");
    return {nullptr, nullptr};
  }
  return {
    builder.GetTensorHolderFromNode(node, 0),
    builder.GetTensorHolderFromNode(node, 1),
  };
}

forch_ge_swiglu_gq_output_t forch_ge_create_swiglu_mx_quant(
  EsCGraphBuilder *owner, EsCTensorHolder *x, int64_t activate_dim,
  bool activate_left, int64_t swiglu_mode, float clamp_limit, float glu_alpha,
  float glu_bias, int64_t group_mode, int64_t axis, int64_t dst_type,
  const char *round_mode, int64_t scale_alg, float max_dtype_value,
  const int64_t *y_dims, size_t y_dim_num, C_DataType y_dtype,
  const int64_t *s_dims, size_t s_dim_num, C_DataType s_dtype) {
  if (owner == nullptr || x == nullptr) {
    set_error("forch_ge_create_swiglu_mx_quant: null required input");
    return {nullptr, nullptr};
  }
  auto                &builder  = *owner;
  auto                 ge_graph = builder.GetGraph();
  std::vector<int64_t> y_shape(y_dims, y_dims + y_dim_num);
  std::vector<int64_t> s_shape(s_dims, s_dims + s_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("SwigluMxQuant")
      .Name(builder.GenerateNodeName("SwigluMxQuant").GetString())
      .IrDefInputs({
        {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"group_index", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
      })
      .IrDefOutputs({
        {"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        {"mxscale", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"activate_dim", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(activate_dim)},
        {"activate_left", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Bool",
          ge::es::CreateFrom(activate_left)},
        {"swiglu_mode", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(swiglu_mode)},
        {"clamp_limit", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(clamp_limit)},
        {"glu_alpha", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(glu_alpha)},
        {"glu_bias", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(glu_bias)},
        {"group_mode", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(group_mode)},
        {"axis", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(axis)},
        {"dst_type", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(dst_type)},
        {"round_mode", ge::es::CompliantNodeBuilder::kEsAttrOptional, "String",
          ge::es::CreateFrom(ge::AscendString(round_mode ? round_mode : "rint"))},
        {"scale_alg", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(scale_alg)},
        {"max_dtype_value", ge::es::CompliantNodeBuilder::kEsAttrOptional,
          "Float", ge::es::CreateFrom(max_dtype_value)},
      })
      .InstanceOutputShape("y", y_shape)
      .InstanceOutputDataType("y", static_cast<ge::DataType>(y_dtype))
      .InstanceOutputFormat("y", ge::FORMAT_ND)
      .InstanceOutputShape("mxscale", s_shape)
      .InstanceOutputDataType("mxscale", static_cast<ge::DataType>(s_dtype))
      .InstanceOutputFormat("mxscale", ge::FORMAT_ND)
      .Build();

  auto st = ge::es::AddEdgeAndUpdatePeerDesc(
    *ge_graph, x->GetProducer(), x->GetOutIndex(), node, 0);
  if (st != ge::GRAPH_SUCCESS) {
    set_ge_error(st, "SwigluMxQuant AddEdgeAndUpdatePeerDesc failed");
    return {nullptr, nullptr};
  }
  return {
    builder.GetTensorHolderFromNode(node, 0),
    builder.GetTensorHolderFromNode(node, 1),
  };
}

EsCTensorHolder *forch_ge_create_gdn_decode_fused950(EsCGraphBuilder *owner,
  EsCTensorHolder *mixed_qkv, EsCTensorHolder *ba, EsCTensorHolder *neg_exp_a,
  EsCTensorHolder *dt_bias, EsCTensorHolder *state,
  EsCTensorHolder *actual_seq_lengths, EsCTensorHolder *ssm_state_indices,
  float scale, int64_t nk, int64_t nv, int64_t head_dim, float eps,
  const int64_t *out_dims, size_t out_dim_num, C_DataType out_dtype) {
  if (owner == nullptr || mixed_qkv == nullptr || ba == nullptr
    || neg_exp_a == nullptr || dt_bias == nullptr || state == nullptr
    || actual_seq_lengths == nullptr || ssm_state_indices == nullptr) {
    set_error("forch_ge_create_gdn_decode_fused950: null required input");
    return nullptr;
  }
  auto                &builder  = *owner;
  auto                 ge_graph = builder.GetGraph();
  std::vector<int64_t> out_shape(out_dims, out_dims + out_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("GdnDecodeFused950")
      .Name(builder.GenerateNodeName("GdnDecodeFused950").GetString())
      .IrDefInputs({
        {"mixed_qkv", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"ba", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"neg_exp_a", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"dt_bias", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"state", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"actual_seq_lengths", ge::es::CompliantNodeBuilder::kEsIrInputRequired,
          ""},
        {"ssm_state_indices", ge::es::CompliantNodeBuilder::kEsIrInputRequired,
          ""},
      })
      .IrDefOutputs({
        {"out", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"scale", ge::es::CompliantNodeBuilder::kEsAttrRequired, "Float",
          ge::es::CreateFrom(scale)},
        {"nk", ge::es::CompliantNodeBuilder::kEsAttrRequired, "Int",
          ge::es::CreateFrom(nk)},
        {"nv", ge::es::CompliantNodeBuilder::kEsAttrRequired, "Int",
          ge::es::CreateFrom(nv)},
        {"head_dim", ge::es::CompliantNodeBuilder::kEsAttrRequired, "Int",
          ge::es::CreateFrom(head_dim)},
        {"eps", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(eps)},
      })
      .InstanceOutputShape("out", out_shape)
      .InstanceOutputDataType("out", static_cast<ge::DataType>(out_dtype))
      .InstanceOutputFormat("out", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(st, "GdnDecodeFused950 AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(mixed_qkv, 0) || !link(ba, 1) || !link(neg_exp_a, 2)
    || !link(dt_bias, 3) || !link(state, 4) || !link(actual_seq_lengths, 5)
    || !link(ssm_state_indices, 6)) {
    return nullptr;
  }
  return builder.GetTensorHolderFromNode(node, 0);
}

forch_ge_rmsnorm_gq950_output_t forch_ge_create_rms_norm_gated_block_quant950(
  EsCGraphBuilder *owner, EsCTensorHolder *x, EsCTensorHolder *z,
  EsCTensorHolder *weight, float eps, float dst_type_max,
  const int64_t *y_dims, size_t y_dim_num, C_DataType y_dtype,
  const int64_t *s_dims, size_t s_dim_num, C_DataType s_dtype) {
  if (owner == nullptr || x == nullptr || z == nullptr || weight == nullptr) {
    set_error(
      "forch_ge_create_rms_norm_gated_block_quant950: null required input");
    return {nullptr, nullptr};
  }
  auto                &builder  = *owner;
  auto                 ge_graph = builder.GetGraph();
  std::vector<int64_t> y_shape(y_dims, y_dims + y_dim_num);
  std::vector<int64_t> s_shape(s_dims, s_dims + s_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("RmsNormGatedBlockQuant950")
      .Name(builder.GenerateNodeName("RmsNormGatedBlockQuant950").GetString())
      .IrDefInputs({
        {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"z", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"weight", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
      })
      .IrDefOutputs({
        {"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        {"scale", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"eps", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(eps)},
        {"dst_type_max", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(dst_type_max)},
      })
      .InstanceOutputShape("y", y_shape)
      .InstanceOutputDataType("y", static_cast<ge::DataType>(y_dtype))
      .InstanceOutputFormat("y", ge::FORMAT_ND)
      .InstanceOutputShape("scale", s_shape)
      .InstanceOutputDataType("scale", static_cast<ge::DataType>(s_dtype))
      .InstanceOutputFormat("scale", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(
        st, "RmsNormGatedBlockQuant950 AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(x, 0) || !link(z, 1) || !link(weight, 2)) {
    return {nullptr, nullptr};
  }
  return {
    builder.GetTensorHolderFromNode(node, 0),
    builder.GetTensorHolderFromNode(node, 1),
  };
}

forch_ge_rmsnorm_gq950_output_t forch_ge_create_rms_norm_gated_mx_quant950(
  EsCGraphBuilder *owner, EsCTensorHolder *x, EsCTensorHolder *z,
  EsCTensorHolder *weight, float eps, int64_t gate_type, const int64_t *y_dims,
  size_t y_dim_num, C_DataType y_dtype, const int64_t *s_dims, size_t s_dim_num,
  C_DataType s_dtype) {
  if (owner == nullptr || x == nullptr || z == nullptr || weight == nullptr) {
    set_error(
      "forch_ge_create_rms_norm_gated_mx_quant950: null required input");
    return {nullptr, nullptr};
  }
  auto                &builder  = *owner;
  auto                 ge_graph = builder.GetGraph();
  std::vector<int64_t> y_shape(y_dims, y_dims + y_dim_num);
  std::vector<int64_t> s_shape(s_dims, s_dims + s_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("RmsNormGatedMxQuant950")
      .Name(builder.GenerateNodeName("RmsNormGatedMxQuant950").GetString())
      .IrDefInputs({
        {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"z", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"weight", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
      })
      .IrDefOutputs({
        {"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        {"mxscale", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"eps", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(eps)},
        {"gate_type", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(gate_type)},
      })
      .InstanceOutputShape("y", y_shape)
      .InstanceOutputDataType("y", static_cast<ge::DataType>(y_dtype))
      .InstanceOutputFormat("y", ge::FORMAT_ND)
      .InstanceOutputShape("mxscale", s_shape)
      .InstanceOutputDataType("mxscale", static_cast<ge::DataType>(s_dtype))
      .InstanceOutputFormat("mxscale", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(
        st, "RmsNormGatedMxQuant950 AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(x, 0) || !link(z, 1) || !link(weight, 2)) {
    return {nullptr, nullptr};
  }
  return {
    builder.GetTensorHolderFromNode(node, 0),
    builder.GetTensorHolderFromNode(node, 1),
  };
}

forch_ge_add_rmsnorm_bq950_output_t forch_ge_create_add_rms_norm_block_quant950(
  EsCGraphBuilder *owner, EsCTensorHolder *x, EsCTensorHolder *residual,
  EsCTensorHolder *weight, float eps, float dst_type_max,
  const int64_t *y_dims, size_t y_dim_num, C_DataType y_dtype,
  const int64_t *s_dims, size_t s_dim_num, C_DataType s_dtype,
  const int64_t *r_dims, size_t r_dim_num, C_DataType r_dtype) {
  if (owner == nullptr || x == nullptr || residual == nullptr
    || weight == nullptr) {
    set_error(
      "forch_ge_create_add_rms_norm_block_quant950: null required input");
    return {nullptr, nullptr, nullptr};
  }
  auto                &builder  = *owner;
  auto                 ge_graph = builder.GetGraph();
  std::vector<int64_t> y_shape(y_dims, y_dims + y_dim_num);
  std::vector<int64_t> s_shape(s_dims, s_dims + s_dim_num);
  std::vector<int64_t> r_shape(r_dims, r_dims + r_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("AddRmsNormBlockQuant950")
      .Name(builder.GenerateNodeName("AddRmsNormBlockQuant950").GetString())
      .IrDefInputs({
        {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"residual", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"weight", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
      })
      .IrDefOutputs({
        {"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        {"scale", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        {"res_out", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"eps", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(eps)},
        {"dst_type_max", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(dst_type_max)},
      })
      .InstanceOutputShape("y", y_shape)
      .InstanceOutputDataType("y", static_cast<ge::DataType>(y_dtype))
      .InstanceOutputFormat("y", ge::FORMAT_ND)
      .InstanceOutputShape("scale", s_shape)
      .InstanceOutputDataType("scale", static_cast<ge::DataType>(s_dtype))
      .InstanceOutputFormat("scale", ge::FORMAT_ND)
      .InstanceOutputShape("res_out", r_shape)
      .InstanceOutputDataType("res_out", static_cast<ge::DataType>(r_dtype))
      .InstanceOutputFormat("res_out", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(
        st, "AddRmsNormBlockQuant950 AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(x, 0) || !link(residual, 1) || !link(weight, 2)) {
    return {nullptr, nullptr, nullptr};
  }
  return {
    builder.GetTensorHolderFromNode(node, 0),
    builder.GetTensorHolderFromNode(node, 1),
    builder.GetTensorHolderFromNode(node, 2),
  };
}

EsCTensorHolder *forch_ge_create_causal_conv1d_verify950(
  EsCGraphBuilder *owner, EsCTensorHolder *x, EsCTensorHolder *weight,
  EsCTensorHolder *conv_states, EsCTensorHolder *in_slots,
  EsCTensorHolder *out_sids, int64_t b_slots, const int64_t *y_dims,
  size_t y_dim_num, C_DataType y_dtype) {
  if (owner == nullptr || x == nullptr || weight == nullptr
    || conv_states == nullptr || in_slots == nullptr || out_sids == nullptr) {
    set_error("forch_ge_create_causal_conv1d_verify950: null required input");
    return nullptr;
  }
  auto                &builder  = *owner;
  auto                 ge_graph = builder.GetGraph();
  std::vector<int64_t> y_shape(y_dims, y_dims + y_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("CausalConv1dVerify950")
      .Name(builder.GenerateNodeName("CausalConv1dVerify950").GetString())
      .IrDefInputs({
        {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"weight", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"conv_states", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"in_slots", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"out_sids", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
      })
      .IrDefOutputs({
        {"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"b_slots", ge::es::CompliantNodeBuilder::kEsAttrRequired, "Int",
          ge::es::CreateFrom(b_slots)},
      })
      .InstanceOutputShape("y", y_shape)
      .InstanceOutputDataType("y", static_cast<ge::DataType>(y_dtype))
      .InstanceOutputFormat("y", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(st, "CausalConv1dVerify950 AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(x, 0) || !link(weight, 1) || !link(conv_states, 2)
    || !link(in_slots, 3) || !link(out_sids, 4)) {
    return nullptr;
  }
  return builder.GetTensorHolderFromNode(node, 0);
}

EsCTensorHolder *forch_ge_create_gdn_verify_fused950(EsCGraphBuilder *owner,
  EsCTensorHolder *mixed_qkv, EsCTensorHolder *ba, EsCTensorHolder *neg_exp_a,
  EsCTensorHolder *dt_bias, EsCTensorHolder *state, EsCTensorHolder *replay_buf,
  EsCTensorHolder *in_slots, EsCTensorHolder *out_slots,
  EsCTensorHolder *replay_counts, float scale, int64_t nk, int64_t nv,
  int64_t head_dim, int64_t b_slots, float eps, const int64_t *out_dims,
  size_t out_dim_num, C_DataType out_dtype) {
  if (owner == nullptr || mixed_qkv == nullptr || ba == nullptr
    || neg_exp_a == nullptr || dt_bias == nullptr || state == nullptr
    || replay_buf == nullptr || in_slots == nullptr || out_slots == nullptr
    || replay_counts == nullptr) {
    set_error("forch_ge_create_gdn_verify_fused950: null required input");
    return nullptr;
  }
  auto                &builder  = *owner;
  auto                 ge_graph = builder.GetGraph();
  std::vector<int64_t> out_shape(out_dims, out_dims + out_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("GdnVerifyFused950")
      .Name(builder.GenerateNodeName("GdnVerifyFused950").GetString())
      .IrDefInputs({
        {"mixed_qkv", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"ba", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"neg_exp_a", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"dt_bias", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"state", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"replay_buf", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"in_slots", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"out_slots", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"replay_counts", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
      })
      .IrDefOutputs({
        {"out", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"scale", ge::es::CompliantNodeBuilder::kEsAttrRequired, "Float",
          ge::es::CreateFrom(scale)},
        {"nk", ge::es::CompliantNodeBuilder::kEsAttrRequired, "Int",
          ge::es::CreateFrom(nk)},
        {"nv", ge::es::CompliantNodeBuilder::kEsAttrRequired, "Int",
          ge::es::CreateFrom(nv)},
        {"head_dim", ge::es::CompliantNodeBuilder::kEsAttrRequired, "Int",
          ge::es::CreateFrom(head_dim)},
        {"b_slots", ge::es::CompliantNodeBuilder::kEsAttrRequired, "Int",
          ge::es::CreateFrom(b_slots)},
        {"eps", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(eps)},
      })
      .InstanceOutputShape("out", out_shape)
      .InstanceOutputDataType("out", static_cast<ge::DataType>(out_dtype))
      .InstanceOutputFormat("out", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(st, "GdnVerifyFused950 AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(mixed_qkv, 0) || !link(ba, 1) || !link(neg_exp_a, 2)
    || !link(dt_bias, 3) || !link(state, 4) || !link(replay_buf, 5)
    || !link(in_slots, 6) || !link(out_slots, 7) || !link(replay_counts, 8)) {
    return nullptr;
  }
  return builder.GetTensorHolderFromNode(node, 0);
}

EsCTensorHolder *forch_ge_create_qsa_sparse_attention950(EsCGraphBuilder *owner,
  EsCTensorHolder *q, EsCTensorHolder *k, EsCTensorHolder *v,
  EsCTensorHolder *slots, float softmax_scale, const int64_t *out_dims,
  size_t out_dim_num, C_DataType out_dtype) {
  if (owner == nullptr || q == nullptr || k == nullptr || v == nullptr
    || slots == nullptr) {
    set_error("forch_ge_create_qsa_sparse_attention950: null required input");
    return nullptr;
  }
  auto &builder = *owner;
  auto  ge_graph = builder.GetGraph();
  std::vector<int64_t> out_shape(out_dims, out_dims + out_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("QsaSparseAttention950")
      .Name(builder.GenerateNodeName("QsaSparseAttention950").GetString())
      .IrDefInputs({
        {"q", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"k", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"v", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"slots", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
      })
      .IrDefOutputs({
        {"out", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"softmax_scale", ge::es::CompliantNodeBuilder::kEsAttrOptional,
          "Float", ge::es::CreateFrom(softmax_scale)},
      })
      .InstanceOutputShape("out", out_shape)
      .InstanceOutputDataType("out", static_cast<ge::DataType>(out_dtype))
      .InstanceOutputFormat("out", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(st, "QsaSparseAttention950 AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(q, 0) || !link(k, 1) || !link(v, 2) || !link(slots, 3)) {
    return nullptr;
  }
  return builder.GetTensorHolderFromNode(node, 0);
}

EsCTensorHolder *forch_ge_create_add_argmax950(EsCGraphBuilder *owner,
  EsCTensorHolder *base_logits, EsCTensorHolder *bias, int64_t step_idx,
  const int64_t *out_dims, size_t out_dim_num, C_DataType out_dtype) {
  if (owner == nullptr || base_logits == nullptr || bias == nullptr) {
    set_error("forch_ge_create_add_argmax950: null required input");
    return nullptr;
  }
  auto                &builder  = *owner;
  auto                 ge_graph = builder.GetGraph();
  std::vector<int64_t> out_shape(out_dims, out_dims + out_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("AddArgMax950")
      .Name(builder.GenerateNodeName("AddArgMax950").GetString())
      .IrDefInputs({
        {"base_logits", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"bias", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
      })
      .IrDefOutputs({
        {"out", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"step_idx", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(step_idx)},
      })
      .InstanceOutputShape("out", out_shape)
      .InstanceOutputDataType("out", static_cast<ge::DataType>(out_dtype))
      .InstanceOutputFormat("out", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(st, "AddArgMax950 AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(base_logits, 0) || !link(bias, 1)) {
    return nullptr;
  }
  return builder.GetTensorHolderFromNode(node, 0);
}

EsCTensorHolder *forch_ge_create_ple_gather_fp8950(EsCGraphBuilder *owner,
  EsCTensorHolder *table, EsCTensorHolder *indices, EsCTensorHolder *lut,
  const int64_t *out_dims, size_t out_dim_num, C_DataType out_dtype) {
  if (owner == nullptr || table == nullptr || indices == nullptr
    || lut == nullptr) {
    set_error("forch_ge_create_ple_gather_fp8950: null required input");
    return nullptr;
  }
  auto                &builder  = *owner;
  auto                 ge_graph = builder.GetGraph();
  std::vector<int64_t> out_shape(out_dims, out_dims + out_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("PleGatherFp8950")
      .Name(builder.GenerateNodeName("PleGatherFp8950").GetString())
      .IrDefInputs({
        {"table", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"indices", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"lut", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
      })
      .IrDefOutputs({
        {"out", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .InstanceOutputShape("out", out_shape)
      .InstanceOutputDataType("out", static_cast<ge::DataType>(out_dtype))
      .InstanceOutputFormat("out", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(st, "PleGatherFp8950 AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(table, 0) || !link(indices, 1) || !link(lut, 2)) {
    return nullptr;
  }
  return builder.GetTensorHolderFromNode(node, 0);
}

EsCTensorHolder *forch_ge_create_hc_mix_post950(EsCGraphBuilder *owner,
  EsCTensorHolder *w_logits, EsCTensorHolder *h_norm, int64_t hc_count,
  int64_t hidden_size, const int64_t *out_dims, size_t out_dim_num,
  C_DataType out_dtype) {
  if (owner == nullptr || w_logits == nullptr || h_norm == nullptr) {
    set_error("forch_ge_create_hc_mix_post950: null required input");
    return nullptr;
  }
  auto                &builder  = *owner;
  auto                 ge_graph = builder.GetGraph();
  std::vector<int64_t> out_shape(out_dims, out_dims + out_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("HcMixPost950")
      .Name(builder.GenerateNodeName("HcMixPost950").GetString())
      .IrDefInputs({
        {"w_logits", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"h_norm", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
      })
      .IrDefOutputs({
        {"out", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"hc_count", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(hc_count)},
        {"hidden_size", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(hidden_size)},
      })
      .InstanceOutputShape("out", out_shape)
      .InstanceOutputDataType("out", static_cast<ge::DataType>(out_dtype))
      .InstanceOutputFormat("out", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(st, "HcMixPost950 AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(w_logits, 0) || !link(h_norm, 1)) {
    return nullptr;
  }
  return builder.GetTensorHolderFromNode(node, 0);
}

forch_ge_hc_combine_norm950_output_t forch_ge_create_hc_combine_norm950(
  EsCGraphBuilder *owner, EsCTensorHolder *block_out, EsCTensorHolder *residual,
  EsCTensorHolder *inject_logits, EsCTensorHolder *next_norm_w,
  int64_t hc_count, int64_t hidden_size, float eps, int64_t emit_norm,
  const int64_t *out_dims, size_t out_dim_num, C_DataType out_dtype) {
  if (owner == nullptr || block_out == nullptr || residual == nullptr
    || inject_logits == nullptr || next_norm_w == nullptr) {
    set_error("forch_ge_create_hc_combine_norm950: null required input");
    return {nullptr, nullptr};
  }
  auto                &builder  = *owner;
  auto                 ge_graph = builder.GetGraph();
  std::vector<int64_t> out_shape(out_dims, out_dims + out_dim_num);

  auto node =
    ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("HcCombineNorm950")
      .Name(builder.GenerateNodeName("HcCombineNorm950").GetString())
      .IrDefInputs({
        {"block_out", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"residual", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"inject_logits", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"next_norm_w", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
      })
      .IrDefOutputs({
        {"new_residual", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        {"next_h_norm", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
        {"hc_count", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(hc_count)},
        {"hidden_size", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(hidden_size)},
        {"eps", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Float",
          ge::es::CreateFrom(eps)},
        {"emit_norm", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int",
          ge::es::CreateFrom(emit_norm)},
      })
      .InstanceOutputShape("new_residual", out_shape)
      .InstanceOutputDataType("new_residual", static_cast<ge::DataType>(out_dtype))
      .InstanceOutputFormat("new_residual", ge::FORMAT_ND)
      .InstanceOutputShape("next_h_norm", out_shape)
      .InstanceOutputDataType("next_h_norm", static_cast<ge::DataType>(out_dtype))
      .InstanceOutputFormat("next_h_norm", ge::FORMAT_ND)
      .Build();

  auto link = [&](EsCTensorHolder *src, int dst_idx) -> bool {
    auto st = ge::es::AddEdgeAndUpdatePeerDesc(
      *ge_graph, src->GetProducer(), src->GetOutIndex(), node, dst_idx);
    if (st != ge::GRAPH_SUCCESS) {
      set_ge_error(st, "HcCombineNorm950 AddEdgeAndUpdatePeerDesc failed");
      return false;
    }
    return true;
  };
  if (!link(block_out, 0) || !link(residual, 1) || !link(inject_logits, 2)
    || !link(next_norm_w, 3)) {
    return {nullptr, nullptr};
  }
  return {
    builder.GetTensorHolderFromNode(node, 0),
    builder.GetTensorHolderFromNode(node, 1),
  };
}

} // extern "C"
