# Qwen4-35B-A3B on an OMEN 4

This source package targets Windows x64, AVX2, 32 GiB of RAM and a 4 GiB GTX 1050 Ti. The CUDA changes are experimental. Full-model tests need local model weights. No model or Windows binaries are bundled.

The [optimization history in Chinese](optimization-history.zh-CN.md) traces the original requirements, implementation changes and test results back to the imported llama.cpp snapshot.

## V13 - Count routed experts by layer

Rebuild the server and its libraries. Set these variables before starting Qwen4Exp. Add `--log-file .\omen-v13.log --log-colors off` to the existing server command. See the [Windows guide](README.zh-CN.md) for a complete example. Use one slot, a fresh context and a representative 40,000-token prompt. Start a separate log for each workload.

```powershell
$env:LLAMA_MOE_STATS_EVERY = '4096'
$env:LLAMA_MOE_STATS_TOP = '16'
$env:LLAMA_MOE_STATS_FULL = '1'
$env:LLAMA_MOE_H2D_STREAM = '0'
$env:LLAMA_MOE_H2D_BUFFER_MIB = '256'
```

`MoE routes` identifies a cumulative snapshot by context, sequence number and phase. `MoE hot` ranks active IDs by count, breaking ties by ascending ID. Identify an expert by its zero-based layer and ID together. `rows` counts executed rows, which can be much smaller in the final layer. For routing to eight experts per row, expect `picks = rows * 8` and `invalid=0`. Each selected ID counts once. `top8`, `top16` and `top32` measure the fraction of picks covered by the most frequent experts. `n50`, `n80` and `n90` give the minimum number of experts needed to cover each percentage.

The server tags prefill and decode separately even in mixed batches. Statistics accumulate across requests and slots in a context. Warmup, sequence probes, shared experts and the extra MTP block are excluded. Cached prompts generate no new picks for reused rows. Recomputations and speculative verification can add picks. The first output token normally comes from prefill. Untagged batches default to decode for one token and prefill otherwise. Random benchmark routing disables counters.

After the request finishes, run `python .\omen4\moe_stats.py .\omen-v13.log` with Python 3. The script uses the standard library and reads UTF-8 or BOM-marked UTF-16. It takes the latest complete `MoE counts` snapshot per phase for the first context. Use `--ctx` to select another context and `--out` to change the default `.\omen-v13-moe` directory.

- `layers.csv` gives concentration, entropy-based effective expert count and how well the prefill top eight cover decode picks. `rank_alpha` and `rank_r2` describe a log-count versus log-rank fit for positive counts. They cannot establish a power law.
- `experts.csv` includes every ID, its rank, count, share of all picks and percentage of rows selecting it.
- `windows.csv` differences consecutive snapshots within each phase. Compare `top8_pct` with `prev_top8_pct` to see whether the previous window's top eight keep their coverage. The first window has no prior sample. For 256 equally frequent experts, eight cover 3.125% of picks. Small samples can inflate the observed top share.

For `compare.cmake` and `check.cmake`, add `-DMOE_STATS_EVERY=4096 -DMOE_STATS_TOP=16 -DMOE_STATS_FULL=ON` before `-P`. Script settings override the environment. Use synthetic input to check collection and real text to choose candidates. Capturing compact IDs adds graph nodes, readbacks, possible synchronization between microbatches and log traffic. Restore `LLAMA_MOE_STATS_EVERY=0` and restart before measuring throughput. Placement and the no-replica policy stay in effect.

Set `LLAMA_MOE_H2D_STREAM=1` to calculate routed experts on the GPU during prefill from a small streamed VRAM bank. Each layer's selected experts are copied from CUDA Host or registered pinned memory with asynchronous host-to-device transfers. The `MUL_MAT_ID` operation reads the bank in VRAM. The bank is shared across GPU layers and uses LRU slots. A miss uploads the selected expert before its matmul. This mode is H2D staging and does not make the kernel read pinned memory with Zero-Copy. `LLAMA_MOE_H2D_BUFFER_MIB` limits the whole bank. Use 128 or 256 MiB first. A 16 MiB bank is close to the minimum for eight experts in one layer of this model. Set `--moe-cache-cpu-share` above zero to compute a share of cache misses on the CPU while the GPU fills and computes the remaining slots during prefill. Decode graphs bypass the cache and pin routed `MUL_MAT_ID` nodes to the CPU, so `op_offload` cannot turn them into implicit H2D work. A mixed prefill/decode ubatch uses the CPU path so decode rows never enter the H2D path. Layers left on the CPU by `-ngl` remain on the CPU.

```powershell
$env:LLAMA_MOE_H2D_STREAM = '1'
$env:LLAMA_MOE_H2D_BUFFER_MIB = '256'
$env:LLAMA_MOE_STATS_EVERY = '0'
$env:LLAMA_MOE_STATS_FULL = '0'

& $server -m $model --lora $lora -ctk q4_0 -ctv q4_0 -fa on `
  -ngl 99 -ot '.ffn_.*_exps.=CPU' --moe-cache-fit -fit on --fit-target 1024 `
  -t 4 -c $ctx -b 2048 -ub 512 -np 1 --host 127.0.0.1 --port 11435 `
  --samplers 'top_k;top_p;min_p;temperature;dry;typ_p;xtc' -lv 4 `
  --log-file .\omen-h2d.log --log-colors off
```

The log reports `MoE H2D stream: enabled buffer=...` and `MoE cache total: mode=h2d_stream` for prefill lookups. `hits` are bank hits, `misses` are selected experts uploaded from host memory, and `uploaded_bytes` is the H2D volume. Decode cache counters stay unchanged because decode bypasses the cache. Compare equal restarts with the switch off and on. Check `QSA sample` `MM_ID`, the cache counters and prompt/decode timing. The available VRAM still has to cover normal layers, KV, QSA and workspace.

Run `python -B omen4/test_moe_stats.py -v` for the analysis tests. Set `BIN_DIR` to a directory containing `llama-bench` and `test-llama-archs` to include the small CPU integration test.

## V12 - CUDA placement for Qwen4Exp

Use `-ngl 99 -ot ".ffn_.*_exps.=CPU" --moe-cache-fit -fit on --fit-target 1024`. On a single CUDA GPU with the memory budget enabled, `LLAMA_QWEN4_CUDA_PRIORITY=1` is the default. The fitter first tries all shared experts, routers, QSA projections including the indexer, and GDN weights. It reduces the ordinary layer count within the requested maximum. If necessary, it retains the shared experts and routers and tests a shorter suffix of attention/GDN blocks. If that also fails, it returns to ordinary layer fitting. Set the switch to `0` to compare the previous policy. Explicit tensor overrides take precedence. Zero GPU layers, multiple devices, tensor parallelism, separate draft models and the extra MTP block do not receive the target's priority plan.

With KV offload enabled, GDN state and QSA hot slots follow the output projection. HC, PLE and the output head keep their existing weight placement. Single-stream hot mode keeps the history and index on the host side. Check the actual `gpu_layers` in `MoE shared`, `Qwen4 router`, `Qwen4 QSA` and `Qwen4 GDN` after loading. Their expected counts for full placement are 40, 40, 10 and 30. `stage=placement` describes the plan before operator compatibility and manual overrides are accounted for in those counts. `Qwen4 priority weights` reports tensor bytes already included in the model buffers. Check `QSA sample` separately for scheduled nodes.

The OMEN 4 log suggests about 1,537 MiB of priority weights, including 128 MiB shared, 80 MiB router, 301 MiB QSA and 1,028 MiB GDN. At the old 27-layer setting this adds about 579 MiB of weights and 53 MiB of state with 16,640 hot slots. Keeping the previous workspace and reserve would exceed the fit budget by about 610 MiB. Use the [Windows guide](README.zh-CN.md) to check the actual GGUF before loading. With `llama-fit-params --fit-print on --moe-cache-fit`, lines prefixed `estimate` describe the proposed buffers. Rebuild the binaries and libraries together.

```powershell
cmake "-DMODEL=$model" "-DLORA=$lora" "-DPROFILES=tier_v11;tier_v12" `
  -DCTX=250112 -DDEPTH=40000 -DGENERATE=128 -DTHREADS=4 -DLAYERS=99 `
  -DBATCH=2048 -DUBATCH=512 -DKV_HOT_ROWS=16640 -DGPU_PINNED_MIB=16384 `
  -DQWEN4_CUDA_PRIORITY=ON -DFIT_TARGET_MIB=1024 -P omen4/compare.cmake
```

Use `"-DPROFILES=tier_v11_40k;tier_v12_40k"` for 40,960 hot rows. The earlier profiles disable CUDA priority for comparison. `cache.csv` records the requested switch, fit target, placement plan and per-group GPU counts and sizes. `check.cmake` keeps fixed layer counts with fitting off. Test results in the [history](optimization-history.zh-CN.md) use synthetic weights and an emulated device. Windows CUDA throughput still needs measurement.

## V11 - Large prompt batches on a small GPU

With QSA hot rows and splitting enabled, `LLAMA_QSA_ACTIVE_BOUND=1` caps the number of distinct row IDs by the padded physical KV range. If that range fits, a prompt can share hot slots across query groups. Otherwise `LLAMA_QSA_MAX_CHUNKS` allows 1 to 64 attention chunks per layer, default 64. A larger plan uses CPU attention. On mixed devices `host_list_slots` reports the CPU maximum separately. `list_slots` and `max_chunk_queries` refer to GPU row attention when available.

Use the [Windows guide](README.zh-CN.md) to build and set `$model` and `$lora`. The first comparison below reserves 250,112 positions to match the observed cache, actually prefills 40,000 synthetic tokens and requests 128 output tokens. All four V11 profiles keep disk paging off. For a 1M capacity trial use `-DCTX=1048576` after checking free RAM.

```powershell
cmake "-DMODEL=$model" "-DLORA=$lora" -DPROFILES=tier_v11_40k `
  -DCTX=250112 -DDEPTH=40000 -DGENERATE=128 -DTHREADS=4 -DLAYERS=99 `
  -DBATCH=2048 -DUBATCH=512 -DGPU_PINNED_MIB=16384 -DQSA_LOG_EVERY=1 `
  -P omen4/compare.cmake
```

- `tier_v11_legacy` uses the old reserved capacity bound and 32 chunks. The pinning policy stays the same across profiles.
- `tier_v11` uses the new settings with 16,640 hot rows by default. Beyond that range, many small uploads can outweigh the benefit of keeping attention on the device.
- `tier_v11_pack` also requests packed uploads. Check `pack=1`, `copies` and `scatters`. Packing adds four bytes per packed row and a shared 4 MiB device buffer.
- `tier_v11_40k` sets 40,960 rows with packing off. Seven Q4_0 layers at 576 bytes per row need about 94 MiB more VRAM than 16,640 rows. Check the effective GPU layer count. Use `"-DPROFILES=tier_v11_legacy;tier_v11_40k"` for two separate runs.

`LLAMA_GPU_PIN_RETRY=1` applies the model pin budget to `-lm dio` even without an explicit pool. An allocation returning a CPU buffer is retried with smaller groups before binding the tensors. Three consecutive single-tensor failures leave the rest in pageable memory. Check `stage=pin_chunks` and `stage=weights`. Set 0 to restore the earlier allocation policy.

`GGML_CPU_MOE_DECODE=1` enables an experimental process-wide CPU path for a single token, at least 16 experts, at most 16 selected experts and at least 64 output rows. Each work item covers up to 64 rows of one selected expert. It keeps the original dot product and creates no expert replicas. `LLAMA_QSA_PROFILE_EVERY=64` samples every 64th single-token graph unless an application eval callback is present. `QSA profile` reports synchronized graph time and timings for routed expert matmuls, Flash Attention, Gated DeltaNet and the indexer. Sampling can change fusion and timing. Both switches default to 0. Disable profiling for throughput comparisons.

The [CPU device simulation](qsa-v11.csv) used an Apple M4, synthetic Qwen4Exp weights with one QSA layer, native four-token blocks, a 2,048-token selection budget, Q4_0 K/V and a 1,048,576-token capacity. Each run fed 40,000 seeded tokens and 128 single-token steps. All 26,496 sampled logits matched V10 byte for byte. The 40,960-row run had no capacity fallback across 78 full 512-token microbatches. Upload counts include the final 64-token batch and all single steps. The device and scatter were simulated on CPU. These counts cannot establish CUDA speed or answer quality.

## Routed experts and CUDA host memory

Use the current master branch for V13. The patch files and older archives cover earlier builds. Rebuild the programs and shared libraries together. See the [Windows build commands and PowerShell configuration](README.zh-CN.md).

Qwen4Exp uses the original routed expert weights. H2D mode uses a small VRAM bank for prefill and honors `--moe-cache-cpu-share` for the CPU share of eligible misses. Decode bypasses the bank and pins routed expert matmuls to the CPU. LoRA remains active. Normal scheduling can still transfer tensors. CPU work and throughput may change.

Keep `-ngl 99 -ot ".ffn_.*_exps.=CPU" --moe-cache-fit -fit on`. On one CUDA GPU the fitter can lower the layer count to fit the model, context, workspace and reserve. Check `stage=placement` for the reduced layer count. Use `-fit off` to keep a fixed request.

Set `$env:LLAMA_GPU_PINNED_MIB = '16384'` or pass `-DGPU_PINNED_MIB=16384` with the budget manager enabled. This caps CUDA host weights and eligible resident CPU state per model. Zero disables this pool. Fixed projections and shared experts have priority over routed experts, followed by the input embedding. Direct loading splits whole tensors between CUDA_Host and CPU. In auto mode mapped weights can be registered in place. Host KV, index and recurrent state use whole buffers when eligible. Tiered KV pages remain pageable. L2 and staging use the separate `LLAMA_KV_PINNED_MIB` limit. The pool excludes compute buffers, driver allocations and adapters. Check `stage=pin` and `stage=weights` for the actual amounts.

[16 synthetic cases](pin-matrix.csv) cover both loader paths, partial capacity, registration failure, fallback and state placement. [40,000-token regressions](direct-regression.csv) compare 17,664 sampled logits per mode against the previous build. These runs used CPU simulation without real CUDA hardware or 35B weights.

## RAM and VRAM budgets


Qwen4Exp defaults to `LLAMA_MEMORY_BUDGET=1`. The manager budgets physical RAM and each discrete GPU independently. L1 consumes VRAM while its backing K/V remains on the host. Windows shared GPU memory consumes RAM. With tiering enabled, device fitting and L1 use the larger of the device's `--fit-target` and `LLAMA_KV_DISK_VRAM_RESERVE_MIB`. On the server with automatic fitting, the defaults give 1024 MiB. Devices share the hot-row count of the most constrained GPU. Model placement remains fixed after initialization. Runtime pressure controls L1, L2 and L3 with `LLAMA_KV_DISK_ENABLE=1`.

When the new cap is unset, `LLAMA_MOE_PIN_MAX_MIB=18432` limits automatic direct loading, mapped expert registration and direct I/O weight pinning with retries enabled. Available RAM, future compute buffers measured during fitting, K/V working sets, existing registrations and backend limits can reduce the eligible amount. On Windows, the mapped registration cap is divided among the backend's participating devices. Zero disables both automatic paths. Explicit `-lm dio` and `-lm none` still request host buffers. Set `LLAMA_MEMORY_BUDGET=0` to restore the previous policy.

Check `Memory budget` logs for fitting, registration and loaded buffer sizes. Mapped buffers and paged history describe address ranges. Check `QSA tier total` for resident K/V. The `MoE shared` line separates shared expert weights from routed expert pin statistics. `-ot ".ffn_.*_exps.=CPU"` matches only the routed expert banks. Shared weights follow CUDA priority when active and ordinary layer placement otherwise. A positive `layers` equal to `gpu_layers` confirms discrete device buffers for all shared layers. Host buffers include CUDA_Host. These are storage locations, independent of individual kernel placement.

Use `"-DPROFILES=tier_v10_legacy_budget;tier_v10"` with the comparison command below. `cache.csv` reports the first GPU and the aggregate shared expert counts. The log lists every GPU. The previous [19 simulated fit cases](budget-fit.csv) exercise separate pressure and limits on a 40-layer synthetic fixture. Cache allocation columns are historical. No full-size host weights were allocated.

Historical data from the dual-budget build. [Four budget regression runs](budget-regression.csv) compared auto and dio loading with an adaptive L3 or a forced 192 MiB cap. A synthetic one-QSA-layer MoE model on CPU simulation processed 732,768 input tokens and 128 single-token steps per run. The fixture used 128-token blocks, Top-3 and no LoRA. The capped runs performed file reads and writes. All four matched the prior pinning build byte for byte on 39,296 sampled logits. The simulated GPU cannot measure Windows throughput or driver residency.

## CUDA host memory and expert loading

The [Windows guide](README.zh-CN.md) includes PowerShell log filters.

For CUDA, keep `--moe-cache-fit` and initially omit `-lm`. On single-stream Qwen4Exp with disk paging and row-list Flash Attention, the loader can now choose direct host buffers when the weights fit alongside the nonpageable context, compute buffers, a K/V working set and a reserve. `LLAMA_MOE_CACHE_FIT_KV_MIB` defaults to 1024 MiB. It only sets the K/V working set for this estimate. Set it to zero to restore full-history accounting. The index stays in the estimate, and the regular memory report retains the full K/V size. Draft and MTP setups retain full-history accounting. The automatic pin estimate reserves the larger of 4096 MiB and the configured RAM reserve, plus the expert guard, the KV pin budget and 128 MiB. Runtime paging still follows available memory and the optional L3 cap.

- `MoE pin fit` reports the proposed RAM requirement and available memory. `MoE pin: load_mode=...` reports unique routed host expert bytes in MiB. Compare `cuda_host_mib + registered_mib` with `host_experts_mib`. The first two cover actual CUDA host buffers and in-place registrations held by this context. WDDM can defer residency until device access. Task Manager shared GPU memory includes other resources.
- With enough RAM, try `-lm dio` to request host buffers while loading GGUF via direct I/O. `-lm none` also requests host buffers and uses buffered reads. Both override the automatic RAM decision. Explicit `-lm auto` keeps automatic mapping and permits in-place registration. `-lm mmap` skips registration. Check `--no-host`, `GGML_CUDA_NO_PINNED` and `GGML_CUDA_REGISTER_HOST` if the counters stay at zero.
- `LLAMA_KV_PINNED_MIB` defaults to 32 MiB per tiered context for KV staging and L2 copies. Check `QSA pinned policy`, `QSA pinned` and `QSA pinned total` separately. Following a complete KV allocation failure the runtime uses pageable memory and retries after 256 microbatches, doubling the interval up to 4096. Explicitly disabled or unsupported buffers skip retries. Model weights keep their load-time placement.
- Compare `"-DPROFILES=tier_v10_fullfit;tier_v10"` using the command below. The first run counts all K/V, the second uses `-DMOE_CACHE_FIT_KV_MIB=1024` by default. `tier_v10_dio` explicitly requests `-lm dio`. Check the expert fields in `cache.csv`, disk read time and both rates. If the runs got the same host buffers they cannot isolate a pinning benefit.

The [fit cases](pin-fit.csv) use a synthetic 40-layer shape with 10 QSA layers and a simulated CUDA backend on Apple M4 CPU. The fit harness supplies a 16384 MiB weight estimate and synthetic available RAM. At 25000 MiB available, the estimated requirement dropped from 27895 to 23831 MiB and the selected mode changed from `auto` to `dio`. These runs only measured the decision. They did not allocate 16 GiB.

Historical data from the pinning release. The [four regression runs](pin-regression.csv) used CPU simulation, a separate synthetic one-QSA-layer MoE model, 1048576 positions, 732768 random input tokens and 128 single-token steps each. The fixture used 128-token blocks, three selected blocks, 16640 hot rows, zero RAM and VRAM reserves, and no LoRA. Each run matched all 39296 sampled logits byte for byte. The first pair injected an initial KV allocation failure. Only the new build retried successfully. The second pair compared failed expert registration and direct host placement with all experts fitting the mock cache. A separate short test with a 6 MiB cache and a CPU share of 0.4 triggered 48 misses, including 18 handled on CPU. These checks cover correctness and counters. They do not measure CUDA bandwidth, storage throughput, retrieval quality or Windows GPU performance.

## 1M context and 40,000 input tokens

For a single run with a LoRA, set the two paths as in the Windows guide and run the following command.

```powershell
cmake "-DMODEL=$model" "-DLORA=$lora" -DCTX=1048576 -DDEPTH=40000 -DPROFILES=tier_v10 -P omen4/compare.cmake
```

Each profile starts a separate process. The default profile is tier_v10. At a steady 30 tokens/s each prefill alone takes about 22 minutes and 13 seconds. The script tokenizes a seed of 260 records and uses `LLAMA_OMEN_PROMPT_TOKENS` in the child process to repeat or truncate the token sequence to exactly `DEPTH`, including a single initial BOS when applicable. `RECORDS` sets the seed size. Use `-DDEPTH=0` for the original record length. A custom `-DPROMPT=...` file always retains its natural length. Synthetic inputs can inflate cache hit rates. Use real documents to test recall.

Check `Synthetic prefill complete` and `prompt eval time` in the log. Both must match the target before the script records a successful synthetic run in rates.csv. The first generated token is sampled from the final prompt logits, so 64 generated tokens normally give 63 timed decode steps. `check.cmake` uses llama-bench with `-c 1048576 -d 40000 -p 0 -n 128 -r 1` and verifies the last sequence position after prefill. The index-only operator check uses its own dimensions.

For one stream, 10 QSA layers and 128-wide index keys, the cache stores one raw key and one pooled slot per position. The Q4_0 row is 256 elements, or 144 bytes. Each layer shares its index key across query heads. The tensor size in bytes is `layers * streams * cells * row_bytes`. The start-up log reports the actual dimensions under `QSA index`. The comparison includes these fields in cache.csv.

| Index type | Bytes per layer per position | Rows for 40,000 positions (MiB) | Reserved tensor at 1,048,576 (MiB) | Tensor plus fixed cell arrays (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Q4_0 | 144 | 54.93 | 1440 | 1492 |
| Q8_0 | 272 | 103.76 | 2720 | 2772 |
| F16 | 512 | 195.31 | 5120 | 5172 |

`tensor_mib` covers the full capacity even after a shorter prefill. A pool size of four gives 10,000 complete summaries at the test depth. Their Q4_0 storage across 10 layers accounts for 6.87 MiB within this allocation. Increasing the pool size reduces the number of scores while the row allocation stays the same. The shared arrays in `cell_arrays_mib` hold positions, shifts, cell extensions and sequence masks. They use 52 MiB at 1M in this build. Dynamic trees, pool layouts, compute buffers, K/V, hot rows, weights and any separate draft context are additional costs. In tiered mode the index stays in host memory outside the disk cache cap. Check `mode=estimate` versus `mode=allocated` and measure process residency separately.

A 40-layer synthetic shape with 10 QSA layers verified the estimates without allocating the weight or KV tensors. The [input length checks](qsa-732768.csv) used a separate 2.84M-parameter synthetic Qwen4Exp MoE fixture with one QSA layer on an Apple M4 CPU. The comparison used a synthetic attention LoRA. These tests cover input counts and index dimensions. They cannot predict the 35B model's speed on Pascal.

The first decode step sees 732,769 tokens including the first generated token. Only the CPU mirror run used active hot slots. Its capacity of 17,408 rows covers eight selections of 2,048 rows plus 127 tail positions each, rounded up to a multiple of 256. For these length checks the tiered runs set RAM and VRAM reserves to zero. No SSD reads occurred. Use the Windows guide's reserves for normal service. In the native four-token run the first decode query selected 512 of 10,000 blocks plus one tail position, or 2,049 rows. The 99.72% skip figure describes logical selection only. It does not measure speedup or retrieval accuracy.

## V10 - Batched QSA disk access

Use the complete ZIP or apply [v9-to-v10.patch](v9-to-v10.patch) to V9 and rebuild. The [Windows guide](README.zh-CN.md) includes the PowerShell configuration. Enable `LLAMA_KV_DISK_ENABLE=1` and use the same single-stream Qwen4Exp setup as V9. Unset paging for models without QSA.

- `LLAMA_KV_DISK_BATCH_KIB=256` groups first evictions into contiguous appends, publishing the slots only after a successful write. Updates reuse existing slots. QSA demand reads deduplicate missing pages, sort them by slot and coalesce adjacent ranges without reading intervening gaps. The limit is 4096 KiB. Use 0 for single-page I/O.
- `LLAMA_KV_DISK_QUEUE_DEPTH=4` allows up to four foreground file ranges per Windows OVERLAPPED group. The supported range is 1 through 16. One selects synchronous I/O. POSIX uses one range at a time. Inference waits for the group. Background promotion retains the V9 rate limits.
- `LLAMA_KV_DISK_MMAP=1` enables a read-only window of up to 64 MiB for foreground reads. It bypasses the explicit read queue while active. The view is released before writes. Mapping creation failure falls back to standard I/O. MSVC also catches in-page errors. POSIX storage faults in mapped memory can raise SIGBUS. Mapping defaults to off.
- The GPU still receives host transfers over PCIe. With CUDA packing and pinned staging available, even a single contiguous pageable source goes through the pinned buffer. `pinned_upload_bytes` counts K/V payload from pinned sources, excluding slot metadata and expansion seeding.

Use `"-DPROFILES=tier_v9;tier_v10;tier_v10_mmap;tier_v10_pack"` with the comparison below. Check `read_pages`, `read_runs`, `write_pages`, `write_calls`, `mmap_bytes`, `queue_peak` and `load_ms` in cache.csv alongside actual rates. The V10 pack profile uses normal file I/O. The mmap profile disables GPU packing. A run with no foreground file reads cannot measure cold-read speed. To force disk pressure for a separate test, use `-DKV_DISK_CACHE_MIB=32 -DKV_PINNED_MIB=0 -DKV_PREFETCH_MIB_S=0`. Return to the automatic budget for normal use.

The [V10 trials](kv-io-v10.csv) used the synthetic V9 fixture, a 4 MiB pageable cap, no pinning or prefetch and three test orders. At the last sample, batching reduced foreground read ranges from 223687 to 90927 and writes from 1158 to 270 with unchanged byte counts. Median cumulative KV lookup and restoration times were 940.19 ms for single pages, 860.58 ms for batching and 878.65 ms with mapping. The samples can include OS cache hits. Each of the nine runs matched all 163840 V9 reference logits. This CPU simulation does not measure Windows queue performance, physical SSD throughput or Pascal CUDA performance.

## V9 - KV promotion and pinned host cache

Use the complete ZIP or apply [v8-to-v9.patch](v8-to-v9.patch) to a V8 tree and rebuild. From V7 at `a761107`, apply [v7-to-v8.patch](v7-to-v8.patch) first. The [Windows guide](README.zh-CN.md) includes the complete PowerShell build, server command and comparison. The [regression script](test-tier.cmake) checks the RAM path, eviction and write failures. Build and run `test-kv-tier` for a standalone test of automatic recovery with a real temporary file and simulated pressure.

Enable this experimental path with `LLAMA_KV_DISK_ENABLE=1` on single-stream Qwen4Exp with Flash Attention row lists. Use a private local SSD directory for `LLAMA_KV_DISK_PATH`. The default is the system temporary directory. The first eviction creates an unencrypted temporary file. Full clear and destruction close it. The V9 profile performs synchronous single-page writes and demand reads. A write failure preserves the RAM page. A failed prefetch stops background reads. A failed demand read fails inference.

| Setting | Default | Behavior |
| --- | ---: | --- |
| `LLAMA_KV_DISK_RAM_RESERVE_MIB` | 4096 | Base available host memory target. |
| `LLAMA_KV_MOE_GUARD_MIB` | 512 | Add up to this much headroom for unpinned mapped experts. Zero removes this allowance. |
| `LLAMA_KV_DISK_VRAM_RESERVE_MIB` | 512 | Target free VRAM. Low VRAM alone shrinks the GPU cache without writing to disk. |
| `LLAMA_KV_DISK_CACHE_MIB` | 0 | Zero follows available RAM. A positive value is a soft cap on pageable QSA K/V only. |
| `LLAMA_KV_PREFETCH_MIB_S` | 32 | Background logical read rate in MiB/s. Zero disables the worker. |
| `LLAMA_KV_PINNED_MIB` | 32 | Budget for pinned transfer staging and hot row copies on the first GPU's host buffer type. Zero disables both. |

The host index remains resident. Every 16 microbatches the runtime checks available memory. GPU misses first try the pinned cache. Rows compete for slots using decaying access counts for groups of 256 adjacent rows. Low RAM releases the pinned cache. The optional worker starts on first eviction. It restores cold pages to RAM when the available headroom exceeds the effective reserve by 128 MiB and the cap permits it. While a microbatch runs and for 250 ms afterwards, it only warms repeated accesses at one quarter of the configured rate. Idle cycles can restore other pages. Each cycle reads at most 8 MiB with a 50 ms delay. Prefetch yields during direct expert reads.

GPU expansion happens between microbatches, after the device has enough space for the requested capacity plus the reserve and 128 MiB of headroom. The inference thread seeds up to one quarter of the new slots, at most 2048 per layer, using recently selected rows in pinned or ordinary RAM. This step reads no files. Pinned allocations can fall back to ordinary memory. Use the tier_disk comparison profile for the V8 demand paging policy. Set `LLAMA_KV_DISK_ENABLE=0` for the V7 examples below.

Compare `"-DPROFILES=tier_disk;tier_prefetch;tier_v9"` using the V7 comparison command below. These runs use demand paging, add prefetch and the expert reserve, then add the pinned layer. Pass the settings above without the `LLAMA_` prefix as CMake options. In `cache.csv`, `read_bytes` counts foreground file reads and `prefetch_bytes` counts successful background reads. OS caching can satisfy either. Check `promoted_bytes`, `useful_pages`, `unused_pages`, `moe_pauses`, `l2_hits` and `seeded_rows` alongside the throughput in `rates.csv`. The GPU and pinned layer counters restart when their caches are recreated.

The [V9 measurements](kvmem-v9.csv) use the synthetic V7 fixture and CPU backend simulation described below. The last sample was at 32993 visible tokens. All 163840 sampled logits matched V8 byte for byte in each run. With a 4 MiB pageable cap, a simulated 1 MiB pinned budget reduced foreground file reads from 1747.55 to 1241.66 MiB. At 6 MiB the combined RAM capacity could hold the approximately 9.06 MiB history. The cap prevented background reads in these trials. At equal combined budgets of 5, 6 and 7 MiB, using pageable memory alone produced fewer reads. The split configurations read 2.8% to 5.8% more. Compare tier_prefetch and tier_v9 on the device to check whether transfer gains justify pinning. Actual SSD traffic, model recall and throughput on a GTX 1050 Ti still require target hardware and weights.

## V7 - Bounded QSA attention and optional packed KV uploads

V7 keeps the original QSA pooling and selection budget by default. The full history stays eligible for retrieval. Set a positive hot row capacity to enable the host history and device cache. The original command with no hot rows still uses ordinary KV placement. The measured capacity fallback below only applies to the tiered path.

The ZIP contains the complete source. If updating an existing V6 checkout, run `git apply --check omen4/v6-to-v7.patch` and then `git apply omen4/v6-to-v7.patch` from its root, with the patch copied there first. For V5 apply `v5-to-v6.patch` first. The separate `changes.patch` is the cumulative engine and test diff against the original archive. Rebuild the executable and libraries together.

### Windows build and comparison

Use CUDA Toolkit 12.x with support for sm_61 and build from this source directory. Reuse a compatible build-cuda directory or configure a fresh one. Leave the server stopped during the comparison so it does not reserve VRAM.

```powershell
cmake -S . -B build-cuda -G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF
cmake --build build-cuda --config Release --parallel 3 --target llama-server llama-completion
$model = '../Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf'
$lora = '../Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf'
cmake "-DMODEL=$model" "-DLORA=$lora" "-DPROFILES=tier_off;tier_v6;tier;tier_pack" -DKV_HOT_ROWS=16640 -DBATCH=128 -DUBATCH=32 -DCTX=1048576 -DDEPTH=40000 -DQSA_LOG_EVERY=32 -P omen4/compare.cmake
```

Use a prompt longer than the requested hot capacity to exercise replacement. Each selected profile prefills 40,000 tokens. Use an explicit smaller DEPTH for a quick startup check. The comparison explicitly sets the split and pack flags per profile and uses 16640 rows when KV_HOT_ROWS is zero for tier trials. Ordinary server launches keep the tier off at zero. All four tier profiles use the same BATCH and UBATCH. Check `rates.csv` for speed and `cache.csv` for the number of sampled microbatches, sampled capacity fallbacks and the last available cumulative counters. Empty fields indicate missing samples. Warmup may be included. Repeat with a lower log frequency to check logging overhead.

For a direct server trial use the same model and adapter paths from the build example. This example binds to loopback. Set `LLAMA_QSA_HOT_PACK` to 1 separately for the experimental CUDA path. Set `LLAMA_QSA_HOT_ROWS` to 0 to return to normal placement.

```powershell
Remove-Item Env:LLAMA_KV_ROWS_DISABLE -ErrorAction SilentlyContinue
$env:LLAMA_QSA_BLOCK_SIZE = '0'
$env:LLAMA_QSA_TOP_BLOCKS = '0'
$env:LLAMA_QSA_COMPACT_ROWS = '1'
$env:LLAMA_QSA_LOG_EVERY = '16'
$env:LLAMA_QSA_HOT_ROWS = '16640'
$env:LLAMA_QSA_HOT_SPLIT = '1'
$env:LLAMA_QSA_HOT_PACK = '0'
& './build-cuda/bin/Release/llama-server.exe' -m $model --lora $lora -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -ot '.ffn_.*_exps.=CPU' --moe-cache-fit -t 4 -c 1048576 -b 128 -ub 32 -np 1 --host 127.0.0.1 --port 11435 --samplers 'top_k;top_p;min_p;temperature;dry;typ_p;xtc' -lv 4 2>&1 | Tee-Object -FilePath omen-v7.log
```

### How the tier works

* A grouped list covers up to eight queries. When a layer cannot fit the padded lists, it processes smaller sets of queries and joins their outputs in order. The FFN and expert microbatch stay intact. V7 through V10 allowed 32 attention chunks per layer. V11 defaults to 64. A single list that cannot fit or a plan needing more chunks retains the CPU fallback. The mask path also stays on the host for tiered KV. With compact lists, block size 4 and budget 2048, eight worst-case queries need 16640 slots after alignment. For ten layers with two 256-wide KV heads and Q4_0, this reserves about 91.4 MiB of hot K/V in total.
* On supported NVIDIA CUDA backends, packing batches fragmented destination ranges into records of a 32-bit slot and the original K/V bytes. The upload and scatter share the attention stream. One contiguous destination range keeps the direct copies. Each enabled device uses one shared 4 MiB scratch buffer. The shared host staging area has room for one slot number per hot row. An unavailable scatter operation or incompatible row width keeps direct copies. A fill with misses still waits for the backend before sharing staging with another fill.
* `QSA sample` gives the largest padded query count per row attention in `max_chunk_queries`. `QSA hot timing` counts fills across layers and chunks, separating single-token and multi-token inputs. `copies` counts hot upload calls. `scatters` counts packed launches. Add `slot_bytes` to `copied_bytes` to include slot metadata. `plan_submit_ms` covers CPU lookup, packing and submission. `wait_ms` covers the existing synchronization. Set LLAMA_QSA_LOG_EVERY to 0 to disable timing and samples.
* `MoE pin` reports routed weights. Expect `cache=0 replica_mib=0 borrowed_bytes=0` across the fields.

### Local V7 validation

The [V7 measurements](kvmem-v7.csv) use the [V6 experiment](kvmem-analysis.md) with 1048576 reserved positions, 32768 actual prompt tokens, 1024 microbatches of 32 and 256 single-token steps. Two CPU backends simulated placement on an Apple M4. The synthetic Qwen4Exp MoE model has one QSA layer, two 128-wide KV heads, native four-token pools and Q4_0 KV. A CPU harness executed the scatter indexing logic and independently checked slot uniqueness, bytes and transfers. All 163840 sampled logits matched the untiered run byte for byte with direct and packed transfers at each tested capacity.

| Rows per layer | V6 / V7 prompt capacity fallbacks | V7 direct / packed upload calls | V7 packed decode hit rate | KiB per decode step including slots |
| --- | --- | --- | --- | --- |
| 8192 | 969 / 0 | 3924854 / 10296 | 33.35% | 389.54 |
| 16640 | 905 / 0 | 2173664 / 5207 | 61.35% | 225.86 |
| 32768 | 777 / 0 | 6210 / 6149 | 99.68% | 1.82 |

At 16640 slots, packing added 23554312 slot bytes to 1700704224 K/V bytes. It reduced upload calls by 99.76% with 2271 scatter operations. The 32768-slot cache holds the entire test prompt. A longer prompt may have a much lower hit rate. Changes in upload count alone cannot establish a throughput gain. A capacity fallback avoids the corresponding GPU upload entirely.

The QSA restore and 29-query replay case passed with Q4_0, Q8_0 and F16. CPU architecture checks passed for Qwen4Exp and GLM5-Next. The full F16 context suite passed 20 cases with 2 skips. The Q4_0 suite had one existing failure in `rf`, which disables Flash Attention with quantized V. The CUDA code still requires compilation and validation on Pascal. No real 35B or Repair LoRA throughput, full million-token ingestion or document recall measurements were available.

## V6 - Diagnose low GPU activity with a LoRA

The comparison runs llama-completion sequentially with the same model, LoRA, seeded sampler chain, text, 64 output tokens, quantized KV, Flash Attention and expert placement. It saves rates.csv and numbered logs under build-omen4-results. It excludes HTTP, chat templates and server prompt reuse. Replace the synthetic text with `"-DPROMPT=D:/docs/sample.txt"` to replay a local prompt. Check prompt token counts and keep the text within each tested context. Check layer counts and load modes before comparing results.

| Profile | Difference from current |
| --- | --- |
| previous | Alias for compact_off. |
| current | 1048576 context, 99 GPU layers requested, routed weights on CPU, native pooling, hot rows off. |
| short | Reserve 32768 cells for the same prompt. |
| compact_off | Turn off grouped list compaction. |
| pascal_off | Disable the experimental Pascal row kernel. Check whether the probe switched to a mask. |
| ub128 | Set batch 512 and microbatch 128. |
| tier_off | Matched batch sizes with normal KV placement. |
| tier_v6 | Host QSA history and hot rows with splitting and packing off. |
| tier | Same hot capacity with attention splitting on. |
| tier_pack | Same split path with experimental packed CUDA uploads. |

The default profile is tier_v10. For a second pass choose specific profiles, for example `cmake "-DMODEL=$model" "-DLORA=$lora" "-DPROFILES=current;pascal_off;ub128;tier" -P omen4/compare.cmake`. Use `-DCTX=32768 -DDEPTH=8192` for shorter-context trials, including the short profile. To fix a smaller GPU layer request use `-DLAYERS=5`. For a baseline from an older source tree, run its compatible llama-completion using `-DBIN_DIR=...` and an identical custom prompt file. Older binaries lack synthetic seed expansion.

### Run the server

The following local example retains the model, adapter, context, expert placement and sampler order. It binds to loopback for benchmarking. The server reads environment variables when loading the model. Editing settings.cmake affects the generated scripts only.

```powershell
Remove-Item Env:LLAMA_KV_ROWS_DISABLE -ErrorAction SilentlyContinue
$env:LLAMA_QSA_LOG_EVERY = '16'
$env:LLAMA_QSA_COMPACT_ROWS = '1'
$env:LLAMA_GPU_PINNED_MIB = '16384'
$env:LLAMA_QSA_BLOCK_SIZE = '0'
$env:LLAMA_QSA_TOP_BLOCKS = '0'
$env:LLAMA_QSA_HOT_ROWS = '0'
& './build-cuda/bin/Release/llama-server.exe' -m $model --lora $lora -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -cmoe --moe-cache-fit -t 4 -c 1048576 -np 1 --host 127.0.0.1 --port 11435 --samplers 'top_k;top_p;min_p;temperature;dry;typ_p;xtc' -lv 4 2>&1 | Tee-Object -FilePath omen-server.log
```

Use `nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,clocks.sm,temperature.gpu --format=csv -l 1` in a second terminal. On Windows look at the CUDA or Compute engine and shared GPU memory. Check system RAM, disk activity and hard page faults. Loading 3 GiB of buffers alone says little about time spent computing. If the model is spilling into shared GPU memory or the OS is paging, test the short profile and fewer GPU layers.

### Read the logs

* `QSA config` reports the actual pooling ratio and budget and whether row lists are enabled. Verify the GGUF architecture. With another architecture, setting LLAMA_QSA_LOG_EVERY explicitly prints an inactive message. The first sample can be warmup.
* `QSA sample` describes the last query in a sampled microbatch. The default period is 32 microbatches, with a sample on the first call and on transitions between one and multiple tokens. Use 1 for detailed debugging and 0 to disable periodic reporting. A singleton can also be a prompt remainder.
* `logical_selected` counts complete selected blocks plus the unfinished tail, using the query's actual causal rank and top-k budget. `skipped` is the fraction of visible rows outside that selection. Short prompts often skip nothing. A mask can still scan all keys. `list_slots` is the largest padded row-list allocation in the sampled graph. Grouped prompt lists combine several queries. Compact mode bounds the union by the number of pools and rounds once per group. It preserves the learned block size and selection budget.
* `FA`, `rows`, `index` and `MM_ID` show GPU-assigned nodes over all nodes for Flash Attention, its row-list subset, the indexer and expert matrix multiplies. These counts describe placement. Use the GPU time series and rates.csv to judge speed.
* `hot=off` leaves standard cache placement in place. `cpu_over_capacity` means the whole batch could require more slots than the tier holds. `fits` describes capacity only. Check GPU row nodes and actual lookups. `QSA hot total` counts physical accesses across hot layers including any CPU mirror. Copied bytes are K and V payloads only. Reused bytes estimate transfers avoided relative to refilling those same listed rows. Totals include warmup and previous requests. Use differences between samples. Neither the hit rate nor the skip fraction measures answer accuracy or semantic recall.
* `MoE LoRA` reports how many routed layers the adapter modifies.

### Local validation

Historical V6 tests with the old cache. Two CPU backends on an Apple M4 simulated device placement. With synthetic Qwen4Exp weights and Q4_0 KV, the 32768-token prompt and 256 generated steps in the V5 test below reproduced the same logits. The last query selected 2048 of 33024 logical rows. Across hot layers 193998 hits and 338354 misses produced 97445952 copied bytes, matching independent backend transfer counts. Changing the adapter on a second two-layer fixture from attention only to one routed layer to both routed layers blocked splitting on 0, 1 and 2 layers respectively. All logits matched V5. At a two-slot expert budget, CPU share 0.4 and an attention-only adapter, the expert cache counted 452.25 MiB of uploads with the old rule and 195.75 MiB with the new rule. These tests do not measure CUDA throughput or the real adapter.

## Check the CPU without model weights

Install CMake 3.21 or newer and Visual Studio 2022 with Desktop development with C++. Unzip the package to a short local path, open PowerShell in the directory containing CMakeLists.txt and run the following command.

```powershell
cmake -DINDEX_ONLY=ON -P omen4/check.cmake
```

By default this builds the CPU test target, checks 16 numerical cases, and times one indexer at 262,144 pooled keys. A pool of four tokens gives this scale at 1,048,576 tokens. The test uses synthetic Q4_0 keys, four heads of width 128 and the test harness thread count. It writes index-perf.txt under build-omen4-results. No CUDA toolkit or model is required.

The first timing is for one generated token at one indexer layer. The second covers 32 prompt tokens together. At 20 tokens/s the entire model has 50,000 microseconds per token. For example, ten serial CPU indexers taking 5,000 microseconds each would consume this entire budget before expert computation or attention. Check your model's actual layer count and placement. The indexer timings cannot establish end-to-end throughput.

## Run the model checks

For GPU testing also install CUDA Toolkit 12.x with Visual Studio integration. Use a toolkit and driver combination that supports sm_61. CUDA 13 cannot build this Pascal target. In PowerShell set the path to the first GGUF shard. A mixed 3-bit quantization is a reasonable starting point for memory use. The workflow leaves the weights unchanged.

```powershell
$model = 'D:/models/Qwen4-35B-A3B.gguf'
cmake "-DMODEL=$model" -P omen4/check.cmake
```

This builds llama.cpp in Release mode, checks 16 CPU indexer cases and 4 CUDA attention cases, and estimates host and GPU allocations at 1,048,576 tokens for each profile. It measures 128 tokens of single-sequence decode after a synthetic 40,000-token prompt. Reports stay under build-omen4-results. The last line suggests a local server command with one slot and no extra prompt cache or checkpoints.

| GPU layers | Placement to test |
| --- | --- |
| 0 | Model layers on CPU |
| 1 | Output layer on GPU |
| 5 | Output and final layers on GPU with routed expert weights of the first 40 layers on CPU |

By default each run uses Q4_0 for K and V, flash attention, batch size 128 and microbatch size 32. The script skips a benchmark if the projection for that capacity exceeds 27 GiB host or 3 GiB device memory. These are planning margins. Check free memory and paging separately. A short-context winner can run out of memory or lose speed at a longer depth. The model, context and compute columns in the estimate files are in MiB. Check the host and CUDA0 rows separately.

If the CUDA test fails or the build machine has no CUDA toolkit, run the CPU profile independently.

```powershell
cmake "-DMODEL=$model" -DCPU_ONLY=ON -P omen4/check.cmake
```

## V4 experimental block retrieval

This option applies to Qwen4Exp models with QSA. The default uses the GGUF pooling ratio. To try larger summaries, run the following comparisons using the same model, thread count and GPU placement. Use LAYERS=0 and CPU_ONLY=ON on a machine without CUDA.

```powershell
cmake "-DMODEL=$model" -DLAYERS=5 -DDEPTH=40000 -DBLOCK_SIZE=0 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DDEPTH=40000 -DBLOCK_SIZE=64 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DDEPTH=40000 -DBLOCK_SIZE=128 -P omen4/check.cmake
```

QSA already selected blocks dynamically. The new mode replaces the trained pooling granularity with 64 or 128 tokens on every QSA layer. It keeps the original history in the main cache. Completed blocks use an average of the learned index keys followed by RMS normalization and rotary position encoding. Each query ranks the visible summaries. The first and latest complete blocks occupy slots within the budget. The remaining slots go to the highest scores for this query. Each query can also see its own unfinished tail. A skipped block remains eligible on the next query. The backend uses the existing KV row lists where supported and falls back to a mask otherwise. A grouped prompt tile may load a union of several selections.

TOP_BLOCKS=0 divides the GGUF token budget by BLOCK_SIZE and rounds down. An explicit budget must be at least 3 and at most this quotient. With a 2048-token budget the following counts exclude padding. The last column is the maximum number of visible tokens with a nonempty tail.

| Tokens per block | Complete summaries at 1,048,576 tokens | Complete blocks selected | Maximum visible tokens |
| --- | --- | --- | --- |
| 4 (example native ratio) | 262144 | 512 | 2051 |
| 64 | 16384 | 32 | 2111 |
| 128 | 8192 | 16 | 2175 |

With the same selection budget the main saving comes from scoring fewer summaries. Reducing TOP_BLOCKS can reduce KV reads as well. For example, use `-DBLOCK_SIZE=64 -DTOP_BLOCKS=16` to read up to 1024 complete-block tokens plus up to 63 tail tokens. The cache still reserves per-token raw and pooled slots. This does not add CPU/GPU page migration, KV eviction, or a separate summary hierarchy. Scoring is linear in the number of blocks. The recorded GGUF file is unchanged. Start a new context when changing retrieval settings.

Larger blocks may hide small details within a mean. Compare answers against the native mode using rare facts near the start, middle and end of a long document. Include queries that switch between distant sections. Record exact answers and citations along with tokens/s. The test harness uses synthetic keys and tokens and cannot establish document recall.

For direct use set LLAMA_QSA_BLOCK_SIZE and LLAMA_QSA_TOP_BLOCKS before loading the model. Clear both or set both to 0 to restore native pooling. The generated server script includes these values. The loader logs the effective selection size when active. INDEX_ONLY models 1M keys grouped by the selected block size, assuming four tokens per pool for the native case. It times only the scoring operation.

## V5 CPU/GPU KV tiers

Set `KV_HOT_ROWS` in `settings.cmake` or pass `-DKV_HOT_ROWS=8192` to keep only a bounded working set of QSA K/V rows on each assigned GPU layer. The complete quantized K/V and indexer history stays in host RAM. A query's selected row list is resolved on the CPU, cache hits keep their GPU slot, and misses are copied in contiguous runs. A small staging buffer handles non-contiguous rows. Repeated rows in one query are pinned before replacement, so an attention operation cannot evict data it still needs. Sequence edits, context clears and state restore invalidate the affected hot rows.

`KV_HOT_ROWS` must be zero or a multiple of 256. Zero leaves the normal placement unchanged. The setting is per QSA layer and counts K/V rows, so the GPU allocation is approximately `KV_HOT_ROWS * (K row bytes + V row bytes)` per selected layer. Use a value that fits beside model weights and compute buffers. If the selected row list exceeds the capacity, the layer uses CPU attention for that graph and does not stage the full history. Multi-stream contexts and non-Flash-Attention paths also stay on the normal path.

The check script prints hot-cache hits, misses, evictions, copied bytes and decode graph count. It rejects a run when the requested cache was never active. `--fit-print` includes the bounded GPU cache and the host staging and slot metadata. On a machine without CUDA, `-DCPU_ONLY=ON -DKV_HOT_ROWS=8192` exercises the same mapping and invalidation logic on a CPU mirror. The CPU mirror does not predict CUDA or PCIe speed.

For an OMEN 4 with 4 GiB VRAM, compare two capacities at the same depth. For direct binary use set `LLAMA_QSA_HOT_ROWS` before loading the model. Set it to 0 to disable the tier. The Pascal row kernel requires matching Q4_0 or Q8_0 K/V and head size 256. Check the log for the CUDA device name and nonzero decode counts.

```powershell
cmake "-DMODEL=$model" -DLAYERS=5 -DDEPTH=40000 -DBLOCK_SIZE=64 -DKV_HOT_ROWS=4096 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DDEPTH=40000 -DBLOCK_SIZE=64 -DKV_HOT_ROWS=8192 -P omen4/check.cmake
```

Host tensors store all heads of each cell together, with separate K and V arrays. Device tensors have shape [head width, KV heads, slots]. A circular replacement cursor skips slots needed by the current batch. The capacity check uses the padded row-list bound for the whole graph, so large prompt batches may run on CPU even when the actual selections overlap. An edit or restore invalidates the entire mapping. Each layer uses 4 bytes per context cell and 5 bytes per hot slot for lookup tables. The layers share one host staging area sized to the largest hot K/V pair. Copies finish before the staging area is reused. This limits device storage while adding CPU work, transfers and synchronization. The full host history and per-token index still grow with context length.

### V5 local validation

Two isolated CPU backends on an Apple M4 simulated host and device placement for the synthetic 2.84M Qwen4Exp fixture with one QSA layer. The context was allocated for 1,048,576 cells. The test filled 32,768 tokens in batches of 32 and decoded 256 more with Q4_0, 64-token blocks and a 2048-token selection budget. All 163840 recorded logits matched the untiered run byte for byte. No NVIDIA hardware, 35B weights or full 1M prompt were used.

| Hot rows | Simulated device KV and index (MiB) | Simulated device compute (MiB) | K/V bytes copied to hot slots | K/V copy calls |
| --- | --- | --- | --- | --- |
| Disabled | 432 | 529.79 | n/a | n/a |
| 4096 | 1.125 | 8.67 | 118050912 | 17454 |
| 8192 | 2.25 | 8.67 | 97445952 | 7614 |

Both enabled runs kept 288 MiB of K/V and 144 MiB of index history on CPU, plus mapping tables, staging and 529.65 MiB of CPU compute buffers. The 8192-row run recorded 193998 hits and 338354 misses. Packing scattered source rows into adjacent destination slots reduced calls from 17546 to 7614 for the same bytes. These counters exclude masks, activations and other transfers. CUDA throughput and end-to-end gains remain unmeasured.

Twelve CPU comparisons against V4 covered rollback, both clear modes and restoring a different history with Q4_0, Q8_0 or F16, block sizes 64 and 128, and 512 or 2048 hot rows. The dedicated qsa_hot case passed for all three precisions. The existing rf test still fails with Q4_0 because it disables Flash Attention. To run the restore case using a CPU build and a compatible Qwen4Exp model, use the following commands after building the CPU profile.

```powershell
cmake --build build-omen4-cpu --config Release --target test-llama-context
$env:LLAMA_QSA_BLOCK_SIZE = '64'
$env:LLAMA_QSA_TOP_BLOCKS = '3'
$env:LLAMA_QSA_HOT_ROWS = '512'
& './build-omen4-cpu/bin/Release/test-llama-context.exe' -m $model -ngl 0 -fa on -ctk q4_0 -ctv q4_0 --test '^qsa_hot$'
```

## V4 local validation

A 2.84M-parameter synthetic Qwen4 MoE fixture with four indexer heads of width 128 and a 2048-token budget ran on an Apple M4 via translated x86_64 CPU code. These are development measurements. No target hardware, 35B weights or full 1M prompt were used.

| Mode | Median tg256 after 32768 tokens (tokens/s) | Estimated context at 1M (MiB) | Estimated compute buffers at 1M (MiB) |
| --- | --- | --- | --- |
| Native 4 | 1506.18 | 432 | 671 |
| 64 | 2937.80 | 432 | 529 |
| 128 | 2982.88 | 432 | 521 |

Two passes in reverse order with three samples per mode used llama-bench with `-ngl 0 -p 0 -d 32768 -n 256 -r 3 -b 128 -ub 32 -t 4 -fa on -ctk q4_0 -ctv q4_0`. The memory columns use llama-fit-params at 1,048,576 cells. The fixture has one QSA layer. Its tiny weights and token rates are not representative of a 35B model.

A CPU graph callback checked scores, causal visibility, selected rows, tail length and re-selection of skipped blocks across 24576 query positions. The runs used F16 or Q4_0, both block sizes, three blocks at 2048 positions and the model budget at 4096 positions. With a fixed token stream the row-list and mask paths agreed within 4e-14 logit NMSE in the three-block Q4_0 test. With retrieval off, 22528 logit values matched the V3 build byte for byte. Twelve new CPU row-list cases passed. Qwen4 and GLM5-Next architecture checks passed. The existing Q4_0 rf failure with flash attention disabled also occurred with native pooling.

## Configure the workflow

Edit [settings.cmake](settings.cmake) or add overrides before `-P`. Command-line values win. Restart the process to change engine settings. Each run saves settings.txt with the selected options. A successful model run also writes server.ps1 with the winning placement and environment. Use the printed path in a new PowerShell process to run that script. The workflow does not start the server.

| Setting | Default | Effect |
| --- | --- | --- |
| OPTIMIZE | ON | OFF restores native QSA pooling, disables the optional CPU and Pascal paths, uses INDEX_TYPE=same and turns off hot KV and speculation. It retains the chosen KV type, placement and batch sizes. |
| KV_HOT_ROWS | 0 | Hot K/V slots per assigned QSA layer. Choose a multiple of 256. A positive value defaults LAYERS to 5. |
| KV_HOT_SPLIT | ON | Split oversized QSA row attention when hot rows are enabled. |
| KV_HOT_PACK | OFF | Pack fragmented KV uploads on compatible CUDA devices. |
| QSA_LOG_EVERY | 32 | Microbatches between runtime samples. Set 0 for startup and shutdown only. |
| QSA_PROFILE_EVERY | 0 | Synchronize and time selected operators every N single-token steps. |
| MOE_STATS_EVERY | 0 | Zero disables counting. A positive value counts every selection and logs each phase after at least N more tokens, at microbatch boundaries. Pending counts also flush at phase changes, server task timings and context teardown. |
| MOE_STATS_TOP | 8 | Number of active experts to print per layer, from 1 to 1024. Only affects the log ranking. |
| MOE_STATS_FULL | OFF | Include all counts in expert ID order for `moe_stats.py` when counting is enabled. |
| MOE_H2D_STREAM | OFF | Enable the Qwen4Exp H2D expert bank. The bank uploads selected routed experts from pinned host memory before GPU matmul. |
| MOE_H2D_BUFFER_MIB | 256 | Total VRAM bank size shared by GPU layers, from 16 to 4096 MiB. |
| CPU_MOE_DECODE | OFF | Schedule single-token expert row tiles in one CPU work queue. |
| GPU_PIN_RETRY | ON | Retry CUDA host weight allocations with smaller groups of whole tensors. |
| QSA_ACTIVE_BOUND | ON | Bound hot-row placement by the padded range of physical KV cells. OFF restores the reserved-context bound. |
| QSA_MAX_CHUNKS | 64 | Maximum prompt attention chunks used when hot rows cannot hold one whole batch. Set 32 for the previous limit. |
| COMPACT_ROWS | ON | Reduce padding for grouped prompt row lists on Qwen4Exp. |
| GPU_PINNED_MIB | unset | CUDA host pool in MiB per model. Use 0 to disable it. |
| BLOCK_SIZE | 0 | Native QSA pools at 0. Choose 64 or 128 for block retrieval. |
| TOP_BLOCKS | 0 | Complete block budget, including the first and latest blocks. Zero derives it from the model. |
| QSA_DECODE | ON | Fuse single-query CPU indexer gathers. |
| QSA_BATCH | ON | Use the tiled CPU indexer for matching prompt batches. |
| POOL_FAST | ON | Avoid representative tables and padding bitmaps when safe. |
| PASCAL_ROWS | ON | Enable the experimental row-list CUDA kernel on sm_61. OFF skips the CUDA row-list check. |
| KV_TYPE | q4_0 | K and V precision, one of q4_0, q8_0 or f16. |
| INDEX_TYPE | same | Follow K precision, or choose q4_0, q8_0 or f16 for the Qwen4 raw and pooled indexer keys. |
| CTX, DEPTH | 1048576, 40000 | Reserved context and synthetic input token count for each model run. |
| BATCH, UBATCH | 128, 32 | Logical and physical batch sizes. Keep UBATCH at most BATCH. |
| CPU_MOE_LAYERS | 40 | Number of initial layers whose routed experts stay in RAM when LAYERS exceeds 1. |
| SPEC_TYPE | none | Server only. Choose ngram-simple for repetitive text or draft-mtp with compatible MTP weights. |
| DRAFT_TOKENS | 3 | Draft length for the selected server strategy. Keep it below UBATCH. |

Start with the same placement and prompt depth. Change one option at a time.

```powershell
cmake "-DMODEL=$model" -DLAYERS=5 -DOPTIMIZE=OFF -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DQSA_DECODE=OFF -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DGPU_PINNED_MIB=16384 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DKV_TYPE=q8_0 -DINDEX_TYPE=q4_0 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DSPEC_TYPE=ngram-simple -DDRAFT_TOKENS=3 -P omen4/check.cmake
```

Benchmark JSON reports zero for both legacy expert cache settings on Qwen4Exp. The fastest placement is selected using ordinary decode. Speculative decoding and its additional memory are excluded from these estimates and timings. Measure it on real prompts with the generated server command. Check available VRAM again before enabling MTP. Lower index precision may affect retrieval. Start a fresh context when changing cache types.

For direct binary use, set GGML_CPU_QSA_DECODE, GGML_CPU_QSA_BATCH, LLAMA_QSA_POOL_FAST and GGML_CUDA_QSA_PASCAL to 0 or 1. LLAMA_QSA_INDEX_TYPE accepts the INDEX_TYPE values. The global GGML_CPU_DISABLE_FUSION=1 takes precedence. OPTIMIZE=OFF controls the listed features and retains general improvements such as skipping unused prompt copies. Use the original archive for a stock comparison.

## V3 checks

CPU coverage on a synthetic Qwen4 model confirmed all four combinations of single-query and batched fusion. Each combination passed 16 numerical cases. Tests with F16 K/V covered both pool settings with native and Q4_0 index caches on Qwen4 and GLM5-Next. Only Qwen4 uses the index precision override. On the 2.84M-parameter Qwen4 fixture, estimated host context memory at 1,048,576 cells with Q8_0 K/V changed from 816 MiB to 688 MiB when the index switched to Q4_0. This estimate does not describe the 35B weights. The default q4_0 configuration already stores the index in Q4_0.

The CPU workflow generated commands for all three speculation modes. GPU expert caching, the Pascal kernel and live speculative server throughput need separate hardware tests.

## Measure long-context generation

Choose a GPU layer count that fits at 1M and test the same input length on each run. The following example uses 5. Set THREADS to the number of physical cores if detection fails. Close memory-intensive programs and connect AC power. Stop if Windows starts paging heavily. Prefilling one million tokens can take many hours on this laptop.

```powershell
cmake "-DMODEL=$model" -DLAYERS=5 -DCTX=1048576 -DDEPTH=40000 -P omen4/check.cmake
```

The command uses 40,000 prompt tokens plus 128 decode tokens. Confirm n_depth, n_gen and avg_ts in the JSON. Each process uses one repetition to avoid an extra copy of the full prompt state. Repeat independently to check sustained generation at 20 tokens/s or more. This measurement excludes prefill. Check the GGUF context metadata and retrieval accuracy on your own long documents before relying on Q4_0 at this depth. Synthetic throughput does not measure answer quality.

## Compare the paths

```powershell
$bin = '.\build-omen4\bin\Release'
$env:GGML_CPU_DISABLE_FUSION = '1'
& "$bin\test-backend-ops.exe" perf -b CPU -o GET_ROWS_LIGHTNING_INDEXER -p 'kv=262144'
Remove-Item Env:GGML_CPU_DISABLE_FUSION
& "$bin\test-backend-ops.exe" perf -b CPU -o GET_ROWS_LIGHTNING_INDEXER -p 'kv=262144'
& "$bin\test-backend-ops.exe" -b CUDA0 -o FLASH_ATTN_EXT -p 'n_cells=4096,kv=2304'
```

For a full model comparison, build the original archive separately and use the same model, depth, threads and placement. GGML_CPU_DISABLE_FUSION disables all CPU fusions. LLAMA_KV_ROWS_DISABLE=1 disables the row-list path for a diagnostic comparison.

## Changes in this package

- The CPU reads pooled keys directly from the strided cache for single-token scoring. With at least four tokens, contiguous queries and four heads of width 128, the SIMD path transposes 16 keys at a time and reuses them across queries. Other batch shapes, shared intermediates and overlapping allocations use the original path. The graph can still reserve the intermediate F32 buffer.
- A single sequence can use the existing pool flags to identify new keys. With enough complete pools it uses distinct first members for padding. These changes avoid a 4 MiB representative table at 1M cells and a 1 MiB padding bitmap when applicable. Mask construction writes each element once. These savings concern temporary CPU buffers. The persistent KV cache is unchanged.
- The experimental CUDA path selects the row-list vector kernel on sm_61 for 256-wide heads, matching Q4_0 or Q8_0 K and V, no softcap and aligned lists. Each prompt query uses a separate block. Actual CUDA compilation and numerical validation require the target computer.
- llama-bench skips saving prompt state when neither another repetition nor the next test at this depth needs it. The fusion performance harness times the entire graph each iteration.

## Earlier V1 and V2 CPU measurements

The host was an Apple M4 running an x86_64 macOS CPU build under translation. V1 already fused the single-query gather. V2 adds the batch kernel and reduces temporary CPU work. Three interleaved comparisons of GET_ROWS_LIGHTNING_INDEXER at 262,144 Q4_0 keys gave the following times in milliseconds per run.

| Queries | V1 samples | V2 samples | Median change in time |
| --- | --- | --- | --- |
| 1 | 9.176, 9.318, 8.706 | 7.235, 9.461, 9.904 | +3.1% |
| 32 | 83.956, 81.857, 84.015 | 56.460, 60.450, 58.451 | -30.4% |

A separate check compared 128 random queries with CPU reference scoring. All 65,536 top-512 selections matched as sets. Thirty positions within the lists changed order. Score NMSE was 2.45e-14. The batch kernel changes floating-point accumulation order. Near ties could change a selection on other inputs.

A synthetic 2.84M-parameter Qwen4 MoE fixture used four indexer heads of width 128 and a 2,048-token selection budget. Coverage confirmed the batch kernel ran in llama-bench. At 4,096 prompt tokens, the median of three tg128 runs fell from 2610.23 to 2273.10 tokens/s with high variance. Longer measurements used two runs of five repetitions per version with 512 generated tokens each. All tests used four CPU threads, Q4_0 K and V, flash attention, batch 128 and microbatch 32.

| Prompt depth | V1 median tokens/s | V2 median tokens/s | V2 range | Change |
| --- | --- | --- | --- | --- |
| 4096 | 2667.56 | 2628.82 | 2343.51 to 2730.00 | -1.5% |
| 32768 | 1352.51 | 1494.91 | 701.62 to 1528.78 | +10.5% |

The results varied considerably across repetitions. These tiny synthetic models do not estimate the speed of a 35B model on DDR4 or of the GTX 1050 Ti.

The Qwen4 and GLM5-Next architecture tests, 333 CPU indexer cases and 4 CPU reference attention cases passed. F16 context tests passed 19 with 2 skips for Qwen4 and 20 with 1 skip for GLM5-Next. With Q4_0 and Q8_0, each model had one failure in rf. This test forces flash attention off, which is incompatible with quantized V. The original Qwen4 build showed the same failure.

The changed CPU translation units compiled for AVX2. The server built without embedded UI assets. Local socket binding was unavailable. The script was exercised through BIN_DIR in CPU_ONLY and INDEX_ONLY modes. Windows, CUDA, the real 35B weights and full 1M generation remain unverified.
