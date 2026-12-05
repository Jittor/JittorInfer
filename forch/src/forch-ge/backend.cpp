// The GEBackend facade, its session and runtime tensors, and the execution
// path. Graph construction lives in graph.cpp.

#include "forch/backend/forch-ge.hpp"
#include "forch/exception.hpp"
#include "forch/forch.hpp"
#include "forch/ops.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/function.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/mxfp8_ops.hpp"
#include "forch/ops/runtime.hpp"
#include "forch/utils.hpp"

#include "forch-ge-common.hpp"

#include "ge_session_shim.h"
#include "magic_enum.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <malloc.h>
#include <memory>
#include <ostream>
#include <string>
#include <thread>
#include <unistd.h>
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

struct op::GERuntime : op::Runtime {
  // Reverse destruction order: destroy the borrowed GE view before storage.
  std::shared_ptr<Device::Buffer> device_mem;
  RtTensorPtr                     rt;

  explicit GERuntime(RtTensorPtr t, std::shared_ptr<Device::Buffer> mem = {})
      : device_mem(std::move(mem)), rt(std::move(t)) {}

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
  return Shape(info.storage_dims, info.storage_dims + info.storage_rank);
}

DType op::GERuntime::dtype(const TensorList & /*unused*/) const {
  return detail::c_to_forch_dtype(query(rt.get()).dtype);
}

GEBackend::Impl::Impl(AscendDevice device, const Options &options)
    : device(std::move(device)) {
  if (std::exchange(backend_created, true)) {
    throw forch::exception(
      "GEBackend: already initialized; construct one backend and share it");
  }
  bool initialized = false;
  try {
    // On hosts with <= 40 GiB RAM, limit TBE parallel Python compiler workers
    // (default 8 workers use ~3.5 GiB RAM) so multi-bucket 64L graphs compile
    // without triggering OOM.
    const long pages     = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
      const uint64_t total_gib =
        (static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size)) >> 30;
      if (total_gib <= 40) {
        setenv("TE_PARALLEL_COMPILER", "2", 0);
        setenv("MALLOC_ARENA_MAX", "2", 0);
      }
    }
    utils::IntervalTimer timer("Initializing GE Backend");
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
  device_const_cache.clear();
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
  const auto *op = dynamic_cast<const forch::op::Const *>(tensor.get_op());
  if (op == nullptr) {
    throw forch::exception(
      "move_to_device: only op::Const tensors are supported");
  }

  const auto              &shape = op->shape();
  const detail::CDtypeDesc desc  = detail::CDtypeDesc(op->dtype());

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
  auto         device_mem =
    std::make_shared<Device::Buffer>(device.allocate(data_size));
  if (const auto *cc = dynamic_cast<const forch::op::ConstConcat *>(op)) {
    size_t offset = 0;
    for (size_t i = 0; i < cc->parts.size(); ++i) {
      const auto *part_c =
        dynamic_cast<const forch::op::Const *>(cc->parts[i].get_op());
      device.host_to_device(
        static_cast<uint8_t *>(device_mem->data()) + offset, part_c->buffer(),
        cc->part_bytes[i]);
      offset += cc->part_bytes[i];
    }
  } else {
    device.host_to_device(device_mem->data(), op->buffer(), data_size);
  }
  auto rt = make_rt_tensor_from_device_ptr(device_mem->data(), shape, desc);

  Tensor out = {{},
    std::make_unique<forch::op::GERuntime>(
      std::move(rt), std::move(device_mem))};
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

bool GEBackend::zero_device_region(
  const Tensor &tensor, size_t byte_offset, size_t num_bytes) const {
  const auto *rt = dynamic_cast<const op::GERuntime *>(tensor.get_op());
  if (rt == nullptr || rt->device_mem == nullptr) {
    return false;
  }
  if (byte_offset > rt->device_mem->size()
    || num_bytes > rt->device_mem->size() - byte_offset) {
    throw forch::exception("GEBackend::zero_device_region: range out of bounds");
  }
  if (num_bytes > 0) {
    impl()->device.memset_async(
      static_cast<uint8_t *>(rt->device_mem->data()) + byte_offset, 0,
      num_bytes);
  }
  return true;
}

void GEBackend::sync_zero_device() const {
  impl()->device.sync_memset();
}

std::pair<Tensor, Tensor> GEBackend::upload_mxfp8_from_block128(
  const Tensor &w_b128, const Tensor &s_b128) {
  return impl()->upload_mxfp8_from_block128(w_b128, s_b128);
}

std::pair<Tensor, Tensor> GEBackend::upload_mxfp8_from_bf16(
  const Tensor &w_bf16) {
  return impl()->upload_mxfp8_from_bf16(w_bf16);
}

Tensor GEBackend::upload_device_const(
  const void *data, size_t bytes, Shape shape, DType dtype) {
  return impl()->upload_device_const(data, bytes, std::move(shape), dtype);
}

Tensor GEBackend::upload_device_const_chunked(size_t total_bytes, Shape shape,
  DType dtype,
  const std::function<void(
    const std::function<void(size_t, const void *, size_t)> &)> &writer) {
  return impl()->upload_device_const_chunked(
    total_bytes, std::move(shape), dtype, writer);
}

std::pair<Tensor, Tensor> GEBackend::upload_mxfp8_3d_from_block128(
  const void *w_b128, const void *s_b128_f32, int64_t E, int64_t N, int64_t K) {
  return impl()->upload_mxfp8_3d_from_block128(w_b128, s_b128_f32, E, N, K);
}

namespace {

const float *fp8_e4m3fn_lut() {
  static const std::array<float, 256> lut = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      const int sign = (i >> 7) & 1;
      const int exp  = (i >> 3) & 0xF;
      const int mant = i & 0x7;
      float     v    = 0.0F;
      if (exp == 0xF && mant == 0x7) {
        v = 0.0F;
      } else if (exp == 0) {
        v = std::ldexp(static_cast<float>(mant), -9);
      } else {
        v = std::ldexp(1.0F + static_cast<float>(mant) * 0.125F, exp - 7);
      }
      t[static_cast<size_t>(i)] = sign ? -v : v;
    }
    return t;
  }();
  return lut.data();
}

inline uint8_t f32_to_fp8_e4m3fn(float x) {
  const uint8_t sign = (x < 0.0F) ? 0x80U : 0U;
  const float   ax   = std::fabs(x);
  if (ax >= 448.0F) {
    return sign | 0x7EU;
  }
  if (ax == 0.0F || !(ax == ax)) {
    return sign;
  }
  if (ax < 0.015625F) { // < 2^-6: subnormal
    const float scaled = ax * 512.0F;
    const int   fl     = static_cast<int>(scaled);
    const float rem    = scaled - static_cast<float>(fl);
    int         m      = fl;
    if (rem > 0.5F || (rem == 0.5F && (fl & 1))) {
      ++m;
    }
    if (m >= 8) {
      return sign | 0x08U;
    }
    return sign | static_cast<uint8_t>(m);
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &ax, sizeof(bits));
  int      exp  = static_cast<int>((bits >> 23U) & 0xFFU) - 127;
  uint32_t frac = bits & 0x7FFFFFU;
  uint32_t m3   = frac >> 20U;
  uint32_t rem  = frac & 0xFFFFFU;
  if (rem > 0x80000U || (rem == 0x80000U && (m3 & 1U))) {
    ++m3;
  }
  if (m3 >= 8U) {
    m3 = 0;
    ++exp;
  }
  if (exp > 8 || (exp == 8 && m3 >= 7U)) {
    return sign | 0x7EU;
  }
  return sign | static_cast<uint8_t>(((exp + 7) << 3) | static_cast<int>(m3));
}

inline float load_scale_f32(const uint8_t *ptr, DType dt, size_t idx) {
  if (dt == DType::FP32) {
    float v = 0.0F;
    std::memcpy(&v, ptr + idx * 4, 4);
    return v;
  }
  if (dt == DType::BF16) {
    uint16_t b = 0;
    std::memcpy(&b, ptr + idx * 2, 2);
    uint32_t bits = static_cast<uint32_t>(b) << 16U;
    float    v    = 0.0F;
    std::memcpy(&v, &bits, 4);
    return v;
  }
  throw exception("upload_mxfp8_from_block128: unsupported scale dtype");
}

struct ConstSeg {
  const uint8_t *ptr;
  int64_t        row_begin;
  int64_t        row_end;
  int64_t        row_stride_bytes;
};

std::vector<ConstSeg> flatten_const_rows(const op::Const *c) {
  const auto  &sh      = c->shape();
  const size_t elem_sz = op::const_dtype_bytes(c->dtype());
  int64_t      cols    = 1;
  for (size_t i = 1; i < sh.size(); ++i) {
    cols *= sh[i];
  }
  const int64_t row_bytes = cols * static_cast<int64_t>(elem_sz);
  std::vector<ConstSeg> segs;
  if (const auto *cc = dynamic_cast<const op::ConstConcat *>(c)) {
    int64_t cur = 0;
    for (size_t i = 0; i < cc->parts.size(); ++i) {
      const auto *pc = dynamic_cast<const op::Const *>(cc->parts[i].get_op());
      const int64_t r = pc->shape()[0];
      segs.push_back(
        {static_cast<const uint8_t *>(pc->buffer()), cur, cur + r, row_bytes});
      cur += r;
    }
  } else {
    segs.push_back(
      {static_cast<const uint8_t *>(c->buffer()), 0, sh[0], row_bytes});
  }
  return segs;
}

} // namespace

std::pair<Tensor, Tensor> GEBackend::Impl::upload_mxfp8_from_block128(
  const Tensor &w_b128, const Tensor &s_b128) {
  const auto *wc = dynamic_cast<const op::Const *>(w_b128.get_op());
  const auto *sc = dynamic_cast<const op::Const *>(s_b128.get_op());
  if (!wc || !sc || wc->dtype() != DType::FP8_E4M3 || wc->shape().size() != 2
    || sc->shape().size() != 2) {
    throw exception(
      "upload_mxfp8_from_block128: expects 2D FP8_E4M3 weight and 2D scale");
  }
  const int64_t N   = wc->shape()[0];
  const int64_t K   = wc->shape()[1];
  const int64_t sN  = sc->shape()[0];
  const int64_t sK  = sc->shape()[1];
  if (K % 64 != 0 || N % 128 != 0 || sN != N / 128 || sK != K / 128) {
    throw exception("upload_mxfp8_from_block128: incompatible Block128 shapes");
  }
  const int64_t num_g = K / 32;
  const DType   sdt   = sc->dtype();
  const auto    wsegs = flatten_const_rows(wc);
  const auto    ssegs = flatten_const_rows(sc);
  const float  *lut   = fp8_e4m3fn_lut();

  std::vector<uint8_t> w_mx(static_cast<size_t>(N) * static_cast<size_t>(K));
  std::vector<uint8_t> s_mx(static_cast<size_t>(N) * static_cast<size_t>(num_g));

  const unsigned nthreads =
    std::max(1U, std::min(12U, std::thread::hardware_concurrency()));
  auto worker = [&](int64_t r0, int64_t r1) {
    float vals[32];
    for (int64_t n = r0; n < r1; ++n) {
      // Locate row n in wsegs
      const uint8_t *w_row = nullptr;
      for (const auto &seg : wsegs) {
        if (n >= seg.row_begin && n < seg.row_end) {
          w_row = seg.ptr + (n - seg.row_begin) * seg.row_stride_bytes;
          break;
        }
      }
      const int64_t  sn    = n / 128;
      const uint8_t *s_row = nullptr;
      for (const auto &seg : ssegs) {
        if (sn >= seg.row_begin && sn < seg.row_end) {
          s_row = seg.ptr + (sn - seg.row_begin) * seg.row_stride_bytes;
          break;
        }
      }
      uint8_t *wdst = w_mx.data() + static_cast<size_t>(n) * K;
      uint8_t *sdst = s_mx.data() + static_cast<size_t>(n) * num_g;
      for (int64_t g = 0; g < num_g; ++g) {
        const float    s128 = load_scale_f32(s_row, sdt, static_cast<size_t>(g / 4));
        const uint8_t *src  = w_row + g * 32;
        float          amax = 0.0F;
        for (int j = 0; j < 32; ++j) {
          const float v = lut[src[j]] * s128;
          vals[j]       = v;
          const float a = std::fabs(v);
          if (a > amax) {
            amax = a;
          }
        }
        if (amax == 0.0F) {
          sdst[g] = 0;
          std::memset(wdst + g * 32, 0, 32);
        } else {
          uint32_t bits = 0;
          std::memcpy(&bits, &amax, sizeof(bits));
          int e8 = static_cast<int>((bits >> 23U) & 0xFFU) - 8;
          if (e8 < 0)
            e8 = 0;
          if (e8 > 254)
            e8 = 254;
          sdst[g] = static_cast<uint8_t>(e8);
          const float inv_s = std::ldexp(1.0F, 127 - e8);
          uint8_t    *dst   = wdst + g * 32;
          for (int j = 0; j < 32; ++j) {
            dst[j] = f32_to_fp8_e4m3fn(vals[j] * inv_s);
          }
        }
      }
    }
  };

  if (nthreads <= 1 || N < 256) {
    worker(0, N);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    const int64_t chunk = (N + nthreads - 1) / nthreads;
    for (unsigned t = 0; t < nthreads; ++t) {
      const int64_t r0 = static_cast<int64_t>(t) * chunk;
      const int64_t r1 = std::min(N, r0 + chunk);
      if (r0 < r1) {
        pool.emplace_back(worker, r0, r1);
      }
    }
    for (auto &th : pool) {
      th.join();
    }
  }

  // Upload directly to HBM and cache under unique keys; Host scratch vectors
  // are freed immediately when this function returns!
  const uint64_t id    = mxfp8_id_++;
  const std::string wk = "mxfp8_w_" + std::to_string(id);
  const std::string sk = "mxfp8_s_" + std::to_string(id);
  const Shape       ws{N, K};
  const Shape       ss{N, K / 64, 2};

  auto upload = [&](const std::string &key, const std::vector<uint8_t> &buf,
                  const Shape &sh, DType dt) {
    auto dmem = std::make_shared<Device::Buffer>(device.allocate(buf.size()));
    device.host_to_device(dmem->data(), buf.data(), buf.size());
    auto rt = make_rt_tensor_from_device_ptr(
      dmem->data(), sh, detail::CDtypeDesc(dt));
    Tensor t({}, std::make_unique<op::GERuntime>(std::move(rt), std::move(dmem)));
    t.set_name(key);
    device_const_cache.emplace(key, std::move(t));
  };
  upload(wk, w_mx, ws, DType::FP8_E4M3);
  upload(sk, s_mx, ss, DType::FP8_E8M0);

  return {op::make_device_const_ref(wk, ws, DType::FP8_E4M3),
    op::make_device_const_ref(sk, ss, DType::FP8_E8M0)};
}

std::pair<Tensor, Tensor> GEBackend::Impl::upload_mxfp8_from_bf16(
  const Tensor &w_bf16) {
  const auto *wc = dynamic_cast<const op::Const *>(w_bf16.get_op());
  if (!wc || wc->dtype() != DType::BF16 || wc->shape().size() != 2) {
    throw exception("upload_mxfp8_from_bf16: expects 2D BF16 Const weight");
  }
  const int64_t N = wc->shape()[0];
  const int64_t K = wc->shape()[1];
  if (K <= 0 || K % 64 != 0 || N <= 0) {
    throw exception("upload_mxfp8_from_bf16: K must be positive multiple of 64");
  }
  const int64_t num_g = K / 32;
  const auto    wsegs = flatten_const_rows(wc);

  const size_t total_w_bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
  const size_t total_s_bytes =
    static_cast<size_t>(N) * static_cast<size_t>(num_g);
  auto wdmem = std::make_shared<Device::Buffer>(device.allocate(total_w_bytes));
  auto sdmem = std::make_shared<Device::Buffer>(device.allocate(total_s_bytes));

  // Quantize in bounded row chunks (~40 MiB host scratch) so huge weights like
  // lm_head (248320x5120) never spike host RAM on 31 GiB hosts.
  constexpr int64_t kChunkRows = 8192;
  const int64_t     buf_rows   = std::min(N, kChunkRows);
  std::vector<uint8_t> w_chunk(
    static_cast<size_t>(buf_rows) * static_cast<size_t>(K));
  std::vector<uint8_t> s_chunk(
    static_cast<size_t>(buf_rows) * static_cast<size_t>(num_g));

  const unsigned nthreads =
    std::max(1U, std::min(12U, std::thread::hardware_concurrency()));

  for (int64_t base = 0; base < N; base += kChunkRows) {
    const int64_t cur_rows = std::min(kChunkRows, N - base);
    auto          worker   = [&](int64_t local0, int64_t local1) {
      float vals[32];
      for (int64_t lr = local0; lr < local1; ++lr) {
        const int64_t  n     = base + lr;
        const uint8_t *w_row = nullptr;
        for (const auto &seg : wsegs) {
          if (n >= seg.row_begin && n < seg.row_end) {
            w_row = seg.ptr + (n - seg.row_begin) * seg.row_stride_bytes;
            break;
          }
        }
        const auto *bf_row = reinterpret_cast<const uint16_t *>(w_row);
        uint8_t    *wdst =
          w_chunk.data() + static_cast<size_t>(lr) * static_cast<size_t>(K);
        uint8_t *sdst =
          s_chunk.data() + static_cast<size_t>(lr) * static_cast<size_t>(num_g);
        for (int64_t g = 0; g < num_g; ++g) {
          const uint16_t *src  = bf_row + g * 32;
          float           amax = 0.0F;
          for (int j = 0; j < 32; ++j) {
            const uint32_t u = static_cast<uint32_t>(src[j]) << 16U;
            float          v = 0.0F;
            std::memcpy(&v, &u, sizeof(v));
            vals[j]       = v;
            const float a = std::fabs(v);
            if (a > amax) {
              amax = a;
            }
          }
          if (amax == 0.0F) {
            sdst[g] = 0;
            std::memset(wdst + g * 32, 0, 32);
          } else {
            uint32_t bits = 0;
            std::memcpy(&bits, &amax, sizeof(bits));
            int e8 = static_cast<int>((bits >> 23U) & 0xFFU) - 8;
            if (e8 < 0)
              e8 = 0;
            if (e8 > 254)
              e8 = 254;
            sdst[g]           = static_cast<uint8_t>(e8);
            const float inv_s = std::ldexp(1.0F, 127 - e8);
            uint8_t    *dst   = wdst + g * 32;
            for (int j = 0; j < 32; ++j) {
              dst[j] = f32_to_fp8_e4m3fn(vals[j] * inv_s);
            }
          }
        }
      }
    };

    if (nthreads <= 1 || cur_rows < 256) {
      worker(0, cur_rows);
    } else {
      std::vector<std::thread> pool;
      pool.reserve(nthreads);
      const int64_t stride = (cur_rows + nthreads - 1) / nthreads;
      for (unsigned t = 0; t < nthreads; ++t) {
        const int64_t r0 = static_cast<int64_t>(t) * stride;
        const int64_t r1 = std::min(cur_rows, r0 + stride);
        if (r0 < r1) {
          pool.emplace_back(worker, r0, r1);
        }
      }
      for (auto &th : pool) {
        th.join();
      }
    }

    const size_t w_off = static_cast<size_t>(base) * static_cast<size_t>(K);
    const size_t s_off =
      static_cast<size_t>(base) * static_cast<size_t>(num_g);
    const size_t w_len = static_cast<size_t>(cur_rows) * static_cast<size_t>(K);
    const size_t s_len =
      static_cast<size_t>(cur_rows) * static_cast<size_t>(num_g);
    device.host_to_device(
      static_cast<uint8_t *>(wdmem->data()) + w_off, w_chunk.data(), w_len);
    device.host_to_device(
      static_cast<uint8_t *>(sdmem->data()) + s_off, s_chunk.data(), s_len);
  }

  const uint64_t    id = mxfp8_id_++;
  const std::string wk = "mxfp8_w_" + std::to_string(id);
  const std::string sk = "mxfp8_s_" + std::to_string(id);
  const Shape       ws{N, K};
  const Shape       ss{N, K / 64, 2};

  auto reg = [&](const std::string &key, std::shared_ptr<Device::Buffer> dmem,
               const Shape &sh, DType dt) {
    auto rt = make_rt_tensor_from_device_ptr(
      dmem->data(), sh, detail::CDtypeDesc(dt));
    Tensor t({}, std::make_unique<op::GERuntime>(std::move(rt), std::move(dmem)));
    t.set_name(key);
    device_const_cache.emplace(key, std::move(t));
  };
  reg(wk, std::move(wdmem), ws, DType::FP8_E4M3);
  reg(sk, std::move(sdmem), ss, DType::FP8_E8M0);

  return {op::make_device_const_ref(wk, ws, DType::FP8_E4M3),
    op::make_device_const_ref(sk, ss, DType::FP8_E8M0)};
}

Tensor GEBackend::Impl::upload_device_const(
  const void *data, size_t bytes, Shape shape, DType dtype) {
  const uint64_t    id  = mxfp8_id_++;
  const std::string key = "dev_const_" + std::to_string(id);
  auto dmem = std::make_shared<Device::Buffer>(device.allocate(bytes));
  if (bytes > 0) {
    device.host_to_device(dmem->data(), data, bytes);
  }
  auto rt = make_rt_tensor_from_device_ptr(
    dmem->data(), shape, detail::CDtypeDesc(dtype));
  Tensor t({}, std::make_unique<op::GERuntime>(std::move(rt), std::move(dmem)));
  t.set_name(key);
  device_const_cache.emplace(key, std::move(t));
  return op::make_device_const_ref(key, std::move(shape), dtype);
}

Tensor GEBackend::Impl::upload_device_const_chunked(size_t total_bytes,
  Shape shape, DType dtype,
  const std::function<void(
    const std::function<void(size_t, const void *, size_t)> &)> &writer) {
  const uint64_t    id  = mxfp8_id_++;
  const std::string key = "dev_const_" + std::to_string(id);
  auto dmem = std::make_shared<Device::Buffer>(device.allocate(total_bytes));
  auto write_chunk = [&](size_t byte_offset, const void *src, size_t nbytes) {
    if (byte_offset > total_bytes || nbytes > total_bytes - byte_offset) {
      throw exception("upload_device_const_chunked: chunk out of bounds");
    }
    if (nbytes > 0) {
      device.host_to_device(
        static_cast<uint8_t *>(dmem->data()) + byte_offset, src, nbytes);
    }
  };
  writer(write_chunk);
  auto rt = make_rt_tensor_from_device_ptr(
    dmem->data(), shape, detail::CDtypeDesc(dtype));
  Tensor t({}, std::make_unique<op::GERuntime>(std::move(rt), std::move(dmem)));
  t.set_name(key);
  device_const_cache.emplace(key, std::move(t));
  return op::make_device_const_ref(key, std::move(shape), dtype);
}

std::pair<Tensor, Tensor> GEBackend::Impl::upload_mxfp8_3d_from_block128(
  const void *w_b128, const void *s_b128_f32, int64_t E, int64_t N, int64_t K) {
  if (E <= 0 || N <= 0 || K <= 0 || N % 128 != 0 || K % 128 != 0) {
    throw exception(
      "upload_mxfp8_3d_from_block128: E/N/K must be positive and N,K % 128 == 0");
  }
  const int64_t nb = N / 128;
  const int64_t kb = K / 128;
  const int64_t ng = K / 32;
  const size_t  w_exp_bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
  const size_t  s_exp_bytes = static_cast<size_t>(N) * static_cast<size_t>(ng);
  const size_t  total_w     = static_cast<size_t>(E) * w_exp_bytes;
  const size_t  total_s     = static_cast<size_t>(E) * s_exp_bytes;

  auto wdmem = std::make_shared<Device::Buffer>(device.allocate(total_w));
  auto sdmem = std::make_shared<Device::Buffer>(device.allocate(total_s));

  constexpr int64_t kChunkE = 16;
  const int64_t     buf_e   = std::min(E, kChunkE);
  std::vector<uint8_t> w_chunk(static_cast<size_t>(buf_e) * w_exp_bytes);
  std::vector<uint8_t> s_chunk(static_cast<size_t>(buf_e) * s_exp_bytes);
  const float         *lut  = fp8_e4m3fn_lut();
  const auto          *wsrc = static_cast<const uint8_t *>(w_b128);
  const auto          *ssrc = static_cast<const float *>(s_b128_f32);
  const unsigned       nthreads =
    std::max(1U, std::min(12U, std::thread::hardware_concurrency()));

  for (int64_t e0 = 0; e0 < E; e0 += kChunkE) {
    const int64_t cur_e = std::min(kChunkE, E - e0);
    auto          worker = [&](int64_t le0, int64_t le1) {
      float vals[32];
      for (int64_t le = le0; le < le1; ++le) {
        const int64_t  e    = e0 + le;
        const uint8_t *we   = wsrc + static_cast<size_t>(e) * w_exp_bytes;
        const float   *se   = ssrc + static_cast<size_t>(e) * static_cast<size_t>(nb * kb);
        uint8_t       *wdst = w_chunk.data() + static_cast<size_t>(le) * w_exp_bytes;
        uint8_t       *sdst = s_chunk.data() + static_cast<size_t>(le) * s_exp_bytes;
        for (int64_t n = 0; n < N; ++n) {
          const int64_t  bn = n / 128;
          const uint8_t *wr = we + static_cast<size_t>(n) * static_cast<size_t>(K);
          uint8_t       *dr = wdst + static_cast<size_t>(n) * static_cast<size_t>(K);
          uint8_t       *sr = sdst + static_cast<size_t>(n) * static_cast<size_t>(ng);
          for (int64_t g = 0; g < ng; ++g) {
            const float    sc   = se[bn * kb + (g / 4)];
            const uint8_t *src  = wr + g * 32;
            float          amax = 0.0F;
            for (int j = 0; j < 32; ++j) {
              const float v = lut[src[j]] * sc;
              vals[j]       = v;
              const float a = std::fabs(v);
              if (a > amax)
                amax = a;
            }
            if (amax == 0.0F) {
              sr[g] = 0;
              std::memset(dr + g * 32, 0, 32);
            } else {
              uint32_t bits = 0;
              std::memcpy(&bits, &amax, sizeof(bits));
              int e8 = static_cast<int>((bits >> 23U) & 0xFFU) - 8;
              if (e8 < 0)
                e8 = 0;
              if (e8 > 254)
                e8 = 254;
              sr[g]             = static_cast<uint8_t>(e8);
              const float inv_s = std::ldexp(1.0F, 127 - e8);
              uint8_t    *dst   = dr + g * 32;
              for (int j = 0; j < 32; ++j) {
                dst[j] = f32_to_fp8_e4m3fn(vals[j] * inv_s);
              }
            }
          }
        }
      }
    };
    if (nthreads <= 1 || cur_e < 2) {
      worker(0, cur_e);
    } else {
      std::vector<std::thread> pool;
      const int64_t            stride = (cur_e + nthreads - 1) / nthreads;
      for (unsigned t = 0; t < nthreads; ++t) {
        const int64_t r0 = static_cast<int64_t>(t) * stride;
        const int64_t r1 = std::min(cur_e, r0 + stride);
        if (r0 < r1)
          pool.emplace_back(worker, r0, r1);
      }
      for (auto &th : pool)
        th.join();
    }
    device.host_to_device(
      static_cast<uint8_t *>(wdmem->data()) + static_cast<size_t>(e0) * w_exp_bytes,
      w_chunk.data(), static_cast<size_t>(cur_e) * w_exp_bytes);
    device.host_to_device(
      static_cast<uint8_t *>(sdmem->data()) + static_cast<size_t>(e0) * s_exp_bytes,
      s_chunk.data(), static_cast<size_t>(cur_e) * s_exp_bytes);
  }

  const uint64_t    id = mxfp8_id_++;
  const std::string wk = "mxfp8_3d_w_" + std::to_string(id);
  const std::string sk = "mxfp8_3d_s_" + std::to_string(id);
  const Shape       ws{E, N, K};
  const Shape       ss{E, N, K / 64, 2};
  auto              reg = [&](const std::string &key,
               std::shared_ptr<Device::Buffer> dmem, const Shape &sh, DType dt) {
    auto rt = make_rt_tensor_from_device_ptr(
      dmem->data(), sh, detail::CDtypeDesc(dt));
    Tensor t({}, std::make_unique<op::GERuntime>(std::move(rt), std::move(dmem)));
    t.set_name(key);
    device_const_cache.emplace(key, std::move(t));
  };
  reg(wk, std::move(wdmem), ws, DType::FP8_E4M3);
  reg(sk, std::move(sdmem), ss, DType::FP8_E8M0);
  return {op::make_device_const_ref(wk, ws, DType::FP8_E4M3),
    op::make_device_const_ref(sk, ss, DType::FP8_E8M0)};
}

void GEBackend::Impl::compile_graph(GEBackend::GEGraph::Impl *graph) {
  if (graph->ge_state != GEBackend::GEGraph::Impl::GEBackendState::ADDED) {
    throw forch::exception(
      "Graph must be added to a backend before compilation");
  }
  detail::shim_check(
    forch_ge_session_compile(ge_session, graph->ge_backend_graph_id),
    "forch_ge_session_compile");
  graph->ge_state = GEBackend::GEGraph::Impl::GEBackendState::COMPILED;
  malloc_trim(0);
}

void GEBackend::Impl::load_graph(GEBackend::GEGraph::Impl *graph) {
  if (graph->ge_state != GEBackend::GEGraph::Impl::GEBackendState::COMPILED) {
    throw forch::exception("Graph must be compiled before loading");
  }
  detail::shim_check(
    forch_ge_session_load(ge_session, graph->ge_backend_graph_id),
    "forch_ge_session_load");
  graph->ge_state = GEBackend::GEGraph::Impl::GEBackendState::LOADED;
  malloc_trim(0);
}

void GEBackend::Impl::unload_graph(GEBackend::GEGraph::Impl *graph) {
  if (graph->ge_state != GEBackend::GEGraph::Impl::GEBackendState::LOADED) {
    throw forch::exception("Graph must be loaded before unloading");
  }
  detail::shim_check(
    forch_ge_session_remove(ge_session, graph->ge_backend_graph_id),
    "forch_ge_session_remove");
  graph->ge_state = GEBackend::GEGraph::Impl::GEBackendState::COMPILED;
}

namespace {

/**
 * 从 Forch Tensor 构建用于 GE 图输入的 runtime tensor 句柄。
 * 仅支持 op::Const 和 op::GERuntime 两种来源。
 * 对 op::Const，构造的 RtTensorPtr 由 builder 临时持有。
 */
struct GERunInputBuilder : public op::Visitor {
  std::vector<forch_ge_rt_tensor_t *> result;
  std::vector<RtTensorPtr>            temp_tensors;

  std::vector<forch_ge_rt_tensor_t *> build(const TensorList &inputs) {
    for (const auto &input : inputs) {
      input.get_op()->accept(this, input);
    }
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

} // namespace

TensorList GEBackend::Impl::run_graph(
  GEBackend::GEGraph::Impl *graph, const TensorList &inputs_unorderd) {
  if (graph->ge_state != GEBackend::GEGraph::Impl::GEBackendState::LOADED) {
    throw forch::exception("Graph must be loaded before running");
  }

  TensorList inputs_ordered;
  inputs_ordered.reserve(graph->input_descs.size());
  for (size_t idx = 0; idx < graph->input_descs.size(); ++idx) {
    auto bit = graph->bound_device_consts.find(idx);
    if (bit != graph->bound_device_consts.end()) {
      inputs_ordered.push_back(bit->second);
      continue;
    }
    const auto &desc = graph->input_descs[idx];
    auto it = std::ranges::find_if(inputs_unorderd,
      [&desc](const Tensor &t) { return t.get_name() == desc.name; });
    if (it == inputs_unorderd.end()) {
      throw forch::exception(
        std::string("GEGraph::run missing input tensor: ") + desc.name);
    }
    if (desc.auto_h2d
      && dynamic_cast<const op::GERuntime *>(it->get_op()) != nullptr) {
      throw forch::exception(
        std::string(
          "GEGraph::run auto H2D copy enabled, expected host input, but got: ")
        + desc.name);
    }
    inputs_ordered.push_back(*it);
  }

  GERunInputBuilder ge_inputs_builder;
  auto              ge_inputs = ge_inputs_builder.build(inputs_ordered);

  forch_ge_rt_tensor_t **out_arr = nullptr;
  size_t                 n_out   = 0;
  detail::shim_check(
    forch_ge_session_run(ge_session, graph->ge_backend_graph_id,
      ge_inputs.data(), ge_inputs.size(), &out_arr, &n_out),
    "forch_ge_session_run");

  TensorList outputs;
  outputs.reserve(n_out);
  for (size_t i = 0; i < n_out; ++i) {
    RtTensorPtr rt(out_arr[i]); // 接管所有权
    outputs.push_back(
      Tensor(TensorList{}, std::make_unique<op::GERuntime>(std::move(rt)))
        .set_name(graph->output_names[i]));
  }
  // out_arr 数组本身仍然要释放（其元素已被 RtTensorPtr 接管，传入 nullptr-len
  // 为 0 的语义即可由 free 自然处理）：
  std::free(static_cast<void *>(out_arr));

  return outputs;
}

} // namespace forch
