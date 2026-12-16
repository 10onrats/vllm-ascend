# KDA Chunked Verify

## Description

- **Function**: Verify GLM KDA speculative tokens without modifying checkpoints, writing the update records Commit consumes.
- **Formula**: With L2-normalized keys `k`, queries `q / sqrt(D)`, sigmoid beta `b` and transformed gate `g`: `prefix_t = exp(cumsum(log_decay)[t])`, `decay_t = exp(log_decay_t)`, `key_pair[s][t] = k_s . k_t * prefix_t / prefix_s`, `query_pair[s][t] = q_s . k_t * prefix_t / prefix_s`, then the triangular recurrence `c_t = b_t * (v_t - Yk_t) - sum_{s<t} key_pair[s][t] * b_t * c_s` and `o_t = Yq_t + sum_{s<=t} query_pair[s][t] * c_s`.
- **Algorithm flow**: `T.Kernel` distributes request/head pairs across AICs. Cube projects the packed decayed-key/decayed-query probes against the checkpoint; the two paired AIVs normalize inputs, build the intra-window Gram and solve the window corrections using `T.SimtVF` and inline Ascend C helpers. Projections stage through global workspace, not `T.dual_copy`.
- **Supported products**: 950PR&950DT Products; other paths retain the existing Triton verifier.

## Parameters

`T`: tokens, `B`: requests, `C`: record capacity, `P`: checkpoint pages, `H`: heads, `D=128`, `W`: window. All tensors reside on the same worker NPU.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `q`, `k`, `v`, `raw_g` | Input | Queries, keys, values, raw gate | BF16 | `[1,T,H,D]` |
| `raw_beta` | Input | Pre-sigmoid update weight | BF16 | `[1,T,H]`, contiguous |
| `A_log`, `dt_bias` | Input | Gate scale and bias | FP32 | `[H]`, `H*D` elements; contiguous |
| `lower_bound` | Attribute | Bounded sigmoid gate; must be in `[-5, 0)` | float | Scalar |
| `checkpoint_state` | Input | Read-only recurrent state | BF16 | `[P,H,D,D]` |
| `correction_cache` | Output | Update corrections | FP32 | `[C,H,W,D]`, contiguous |
| `kg_cache` | Output | Original keys in the first D elements; the second half is untouched | BF16 | `[C,H,W,2*D]`, contiguous |
| `query_start_loc`, `state_indices` | Input | Token offsets and checkpoint pages | int32 | `[B+1]` contiguous, `[B]` strided |
| `spec_query_len` | Attribute | Verify window | int | `3 <= W <= 6` |
| `out` | Output | Optional output buffer; otherwise borrowed until the next Verify in this execution slot | BF16 | `[1,T,H,D]`, contiguous |
| `decay_cache`, `normalized_key_cache` | Output | Required for the optimized path | BF16 | `[C,H,W,D]`, contiguous |

## Constraints

- `1 <= B <= C`, `1 <= H <= 128`, `0 < T <= B*W`. Token offsets start at zero, end at `T`, and describe windows of at most `W`; active page indices are valid checkpoint pages. Null pages produce zero output and leave records untouched.
- Q/K/V/gate use contiguous or packed-QKV layouts with head/dimension strides `(D,1)`. Checkpoint inner dimensions are contiguous; page stride is a multiple of `D`, with signed int32 row addressing.
- `W <= 8` bounds the 16-row projection tiles. Two persistent FP32 workspaces of shape `[2*cube_cores,2,16,D]` and the output buffer are reserved before profiling and reused across layers through the worker workspace manager.
- ACL Graph uses warmed executors; capture misses and unsupported layouts use the existing verifier. Standalone `torch.compile`/FakeTensor registration: N/A (internal GLM helper).
- JIT keys cover batch, packed layout, index/gate strides and gate mode; checkpoint capacity and token count remain dynamic. Warmup registers batches `1..C`, index strides `1`/`W`, unpacked QKV and the production gate mode under the existing `enable_jit_warmup` setting.

## Origin and Differences

- **Origin**: GLM RecoverSSM recurrence and the chunked Verify design in [PR #24619](https://github.com/vllm-project/vllm-ascend/pull/24619).
- **Differences**: TileLang Cube/Vector execution with shared persistent scratch and startup compilation; the public Verify ABI is unchanged. On A3 the Triton chunked path remains the production implementation.

## Test Cases

Independent FP64 recurrence, exact copied-data/write-boundary checks, and the [TileLang accuracy criteria](../../../../docs/source/developer_guide/contribution/contributing_tilelang_operators.md#reference-accuracy-criteria). Validated on 950DT: W6/H64 multilayer replay plus capture-miss fallback; 950PR hardware validation is pending.

```bash
pytest -q tests/e2e/nightly/single_node/ops/tilelang/test_kda_chunked_verify.py
```

## Example

The [production Verify call](../../../models/glm5next/kda.py) passes prepared records, checkpoint state and speculative metadata to `glm_kda_verify`.
