# AGENTS.md

## Local guidance and worktrees

- Read untracked `AGENTS.local.md` before running commands (or the primary checkout's copy via
  `git worktree list --porcelain`). Keep host paths, env names, partitions, and timings out of
  tracked files ([template](AGENTS.local.example.md)).
- **Keep the primary checkout on `master`.** Do edits, commits, tests, and PRs in a task-specific
  linked worktree (e.g. `.worktrees/<task>`) with an isolated `BUILD_DIR`.
- Check `git worktree list --porcelain` and `git status --short --branch` first. Reuse an existing
  PR worktree; never force-checkout an active branch, share build dirs, or reset submodules.
- New worktrees do not inherit submodules, build outputs, or `AGENTS.local.md`; init submodules at
  recorded commits and symlink `AGENTS.local.md` without overwriting. Commit submodule changes in
  their own repo before updating the parent pointer.

## Project and layout

**JittorInfer** is a pre-1.0 LLM inference engine for Huawei Ascend NPUs (APIs/wire formats may
change). The Rust frontend serves OpenAI-compatible HTTP, tokenizes, and renders chat templates;
the C++ backend owns models, compiles Ascend graphs, and runs batched inference over ZMQ +
MessagePack (`vllm-compat` engine-core protocol).

| Path | Role |
| --- | --- |
| `backend/` | C++ inference engine (main code owned by this repo) |
| `forch/` | Submodule: C++20 tensor/graph library targeting Ascend GE |
| `rust-frontend/` | Submodule: Rust HTTP frontend implementing vLLM's engine-core protocol |
| `third_party/libzmq` | Submodule: ZeroMQ |
| `script/` | Build, run, benchmark, and regression-config scripts |
| `docs/` | Architecture, cache, configuration, deployment, and testing docs |

## Build, run, and verify

Activate the environment from `AGENTS.local.md` first. C++ builds need CANN, a C++20 toolchain,
and MPI dev libs (including single-card builds/runs); execution needs an NPU, host CTest does not.
Rust builds need `protoc` + standard `.proto` files via `PROTOC_INCLUDE` (even without gRPC); see
`rust-frontend/rust-toolchain.toml`.

Run from the task worktree root in order: `third_party` -> `forch` -> `backend` (frontend builds
separately). `BUILD_DIR` is a shared root with `third_party`, `es`, `forch`, and `backend` subdirs;
use a fresh `BUILD_DIR` when switching CANN versions. ES caching & ABI/protobuf: [docs/build.md](docs/build.md).

| Task | Entry point |
| --- | --- |
| Server | `bash script/run-server.sh <config.json>`; [config](docs/configuration.md), [Docker](docs/docker.md) |
| Host tests | `BUILD_TESTING=ON`, then `ctest --test-dir build/backend --output-on-failure` |
| NPU verification | [docs/testing.md](docs/testing.md): attention oracles, GDN lifecycle, serving & preemption |
| Model debugging | `test_model_forward` drives a runner directly without HTTP/ZMQ |
| Benchmarks | [script/benchmark/README.md](script/benchmark/README.md) |
| Backend format | `bash script/format.sh` (`clang-format`; CI auto-formats on push) |
| Forch / Rust tests | Follow submodule docs; Rust uses `cargo nextest run` |

**CI can push formatting commits back to the branch.** `script/format.sh` uses
`backend/.clang-format` (2-space indent, 80-col limit, aligned decls); do not hand-align.

## Backend invariants

See [docs/architecture.md](docs/architecture.md) and [docs/kv-cache.md](docs/kv-cache.md).
`backend/cache/`, `engine/`, `server/`, `models/`, and `utils/` are header-only; TUs live in
`bin/` and `tests/`. CMake builds one binary per `bin/*.cpp` linked to `forch_infer` (which
propagates `Threads::Threads`); tests are opt-in, and only explicit targets get `MPI`/`ZMQ`.

```text
bin/ -> server/ -> engine/ <- models/common/runner.hpp <- models/<name>/
                                       |
                                       v
                                    cache/ -> forch
```

- **Config & layering**: `bin/` is the composition root (`bin::Config` -> `EngineConfig` and
  `ServerConfig`; scheduler limits come from `EngineConfig`, never a second parse). `engine/` and
  `server/` are model-agnostic (`ModelRunner` uses `GraphInfo`, `SlotStep`, `StepOutput`).
- **Ownership**: `CacheRunner::make_owned` keeps the mmapped loader, model, and layer caches alive.
  Register loader before model (weights borrow the mapping); unload graphs before reverse release.
- **Tensor Parallel**: `engine_server` initializes MPI, validates world size, and sets
  `EngineConfig::tp` — single source for models and `GEBackend` (never infer from env vars).
  `Transport` owns rank-aware ops; keep the scheduler rank-agnostic ([docs/model-tp.md](docs/model-tp.md)).
- **Graphs & cache**: Graphs compile once at startup and pad every step to their token budget;
  shape/KV changes require a restart. One `SlotMap` and `AttentionMetadata` per runner own
  addressing, masks, lengths, and block tables while each layer owns its `Pool`s. GDN supports
  block-pool snapshots via `gdn_cache_blocks` ([docs/kv-cache.md](docs/kv-cache.md)).
- **Lifecycle & scheduling**: Probe `can_run` / `SlotMap::can_fit` side-effect-free, then run
  `reserve -> feed -> run -> commit` with no intervening capacity ops. Build masks/tables after
  `reserve`; publish prefix blocks only after graph success. Preempt the newest request when full;
  admit no new requests until survivors drain.
- **Attention & sampling**: Dispatch via `full_attention` / `mla_attention` in
  `models/common/attention/attention.hpp`; preserve eager references and the `DenseFIA` ablation
  baseline ([attention README](backend/models/common/attention/README.md)). NPU TopK shrinks
  transfers; CPU sampling applies temperature/top-p, returns vocab IDs from `indices` (never
  positions in `vals`), and preserves RNG state across preemption/replay.
- **Wire protocol**: Frontend binds, backend connects (DEALER requests, PUSH outputs, DEALER
  handshake `HELLO -> INIT -> ReadyResponse -> READY`, 2-byte LE engine ID, 1-byte type frame +
  MessagePack; `ReadyResponse` reflects real KV blocks). **Engine-core envelopes are positional
  arrays; field order is the contract** — read `rust-frontend/ENGINE_PROTOCOL.md` before editing
  `protocol.hpp` and mirror frontend changes without turning nested maps into arrays.
- **Adding models**: Add config, graph, and `CacheRunner` under `models/<name>/`, reuse
  `models/common/`, register in `models/loader.hpp`, honor opt flags and `n_model_layers`, and
  preserve eager references ([docs/architecture.md](docs/architecture.md)).

## Conventions and submodules

- Keep `finer` namespaces and compatibility strings (version string is in the handshake payload).
- `script/run-server.sh` reads `frontend.*` and `transport.handshake_address` via
  `script/config.py` and passes `--handshake-port` to the frontend; `engine_index` is fixed at `0`.
  Coordinate transport changes.
- Use `spdlog` (`info` startup/handshake, `debug` request/step; `SPDLOG_LEVEL`). Docs are Chinese;
  code comments are English.
- `SIGINT` calls `_Exit(0)` to avoid GE cleanup subprocess errors; `SIGTERM` shuts down normally.
  Register signal handlers after GE init (which may overwrite them).
- Submodules: read `forch/AGENTS.md` (PIMPL facades, CANN ABI shim, op registry, weak-symbol link
  order) and `rust-frontend/AGENTS.md` (Rust errors, parsers, snapshots). Separate remotes; never
  bump submodule pointers accidentally.
