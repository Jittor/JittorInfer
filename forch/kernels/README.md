# Custom NPU Kernels (`forch/kernels/`)

Custom hardware-optimized operator packages owned by Forch, organized by **target NPU architecture** and **kernel frontend**.

## Directory Structure

```text
forch/
├── kernels/
│   ├── README.md
│   └── ascend950/                      # Ascend 950PR / 950DT (DaVinci v5 / dav-c310)
│       └── ascendc/                    # CANN OPP Ascend C custom operator package (vendor: jittor950)
│           ├── CMakeLists.txt
│           ├── CMakePresets.json
│           ├── build.sh                # Out-of-tree build into <build-dir>/kernels/ascend950/ascendc/
│           ├── framework/              # CANN framework plugins
│           ├── op_host/                # Host-side shape/dtype inference & tiling
│           ├── op_kernel/              # Device-side Ascend C kernels & tiling headers
│           └── spec/                   # msopgen operator prototype specs (JSON)
├── include/forch/ops/custom_ops_950.hpp
├── src/forch-ge/ops/custom_ops_950.cpp
├── src/forch-ge/shim/ge_session_shim.{h,cpp}
└── src/forch-ge/tests/{custom_ops_950,mxfp8}.cpp
```

Future architectures (e.g. `kernels/ascend910b/`) or alternative kernel frontends (e.g. `kernels/ascend950/triton/`, `kernels/ascend950/tilelang/`) follow the same `kernels/<arch>/<frontend>/` hierarchy.

## Ascend 950 Operator Catalog (`vendor: jittor950`)

| Op Name | Purpose | Source (`op_host` / `op_kernel`) | Forch Public API | Primary Use |
| --- | --- | --- | --- | --- |
| `RmsNormGatedMxQuant950` | Fused `RMSNorm(x, w) * SiLU(z)` + per-32 `E8M0`/`E4M3FN` MXFP8 quant | `rms_norm_gated_mx_quant950.{cpp,h}` | `op::rms_norm_gated_mx_quant950` | Qwen3.5/3.8 GDN `out_proj` (MXFP8 default) |
| `GdnVerifyFused950` | `MIX_AIC_1_2` Cube+Dual-AIV WY speculative GDN verify + Lazy-Commit 2-bank replay + batched Q/K L2Norm | `gdn_verify_fused950.{cpp,h}` | `op::gdn_verify_fused950` | Qwen3.5/3.8 MTP speculative verify |
| `CausalConv1dVerify950` | Multi-token speculative causal conv1d + SiLU + conv state snapshot | `causal_conv1d_verify950.{cpp,h}` | `op::causal_conv1d_verify950` | Qwen3.5/3.8 MTP speculative verify |
| `GdnDecodeFused950` | Single-token fused GDN recurrent state update | `gdn_decode_fused950.{cpp,h}` | `op::gdn_decode_fused950` | Qwen3.5/3.8 non-MTP decode |
| `QsaSparseAttention950` | Single-launch `MIX_AIC_1_2` sparse GQA attention (run-coalesced `GM->L1`, Cube QK+PV, in-kernel split-K merge) | `qsa_sparse_attention950.cpp` | `op::qsa_sparse_attention950` | QSA sparse attention (`Flash-Next`, general `Hq:Hkv`) |
| `AddRmsNormBlockQuant950` | Fused residual add + RMSNorm + Block128 FP8 quant | `add_rms_norm_block_quant950.{cpp,h}` | `op::add_rms_norm_block_quant950` | Block128 FP8 fallback (`use_mxfp8: false`) |
| `RmsNormGatedBlockQuant950` | Fused GDN `RMSNorm(x, w) * SiLU(z)` + Block128 FP8 quant | `rms_norm_gated_block_quant950.{cpp,h}` | `op::rms_norm_gated_block_quant950` | Block128 FP8 fallback (`use_mxfp8: false`) |

## Build, Install, and Cache Invalidation

Always source your CANN environment before building.

### Via Forch CMake targets (recommended)

```bash
# Build custom kernels out-of-tree into <build-dir>/kernels/ascend950/ascendc/
cmake --build build/forch --target forch-kernels

# Build, install the custom OPP .run package into CANN, and purge stale GE kernel cache
cmake --build build/forch --target forch-kernels-install
```

(Pass `-DFORCH_KERNEL_ARCH=<arch>` at CMake configure time to select another architecture.)

### Via `forch/script/build-kernels.sh`

```bash
# From the parent JittorInfer root:
bash forch/script/build-kernels.sh --build-dir build/forch --arch ascend950 --install --clean-cache

# From a standalone Forch root:
bash script/build-kernels.sh --arch ascend950 --install --clean-cache
```

### Verification

After installing updated kernels, run the NPU unit tests:

```bash
./build/forch/src/forch-ge/tests/forch-ge-test-custom_ops_950
./build/forch/src/forch-ge/tests/forch-ge-test-mxfp8
```

## Ascend 950 (`dav-c310`) Kernel Engineering Notes

1. **GE kernel cache invalidation is mandatory**: GE caches compiled `.o` binaries for custom OPP operators under `$HOME/atc_data/kernel_cache/<soc>/te_<opname_lower>_*`. Whenever you modify an existing `op_kernel/*.cpp`, always use `forch-kernels-install` (or `--install --clean-cache`); otherwise GE silently loads the previous binary.
2. **FP8 E4M3FN saturation on `dav-c310`**: Hardware `CTRL SPR bit 60` (`FLOAT_OVERFLOW_MODE_CTRL`) defaults to INF/NaN mode, causing `Reg::Cast<fp8_e4m3fn_t, float, Reg::SatMode::SAT>` to emit `0x7F` (NaN) for `|x| > 448`. Call `SetCtrlSpr<60, 60>(0)` in kernel `Init()` before FP8 cast instructions (see `rms_norm_gated_mx_quant950.cpp`).
3. **Keep `kernels/` clean**: All build artifacts, `.run` packages, and `kernel_meta/` outputs belong under `<build-dir>/kernels/<arch>/<frontend>/`, never inside `forch/kernels/`.
