# Qwen4-35B-A3B on an OMEN 4

This source package targets Windows x64, AVX2, 32 GiB of RAM and a 4 GiB GTX 1050 Ti. The CUDA changes are experimental. Full-model tests need local model weights. No model or Windows binaries are bundled.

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
cmake "-DMODEL=$model" "-DLORA=$lora" "-DPROFILES=tier_off;tier_v6;tier;tier_pack" -DKV_HOT_ROWS=16640 -DBATCH=128 -DUBATCH=32 -DRECORDS=2600 -DQSA_LOG_EVERY=1 -P omen4/compare.cmake
```

Use a prompt longer than the requested hot capacity to exercise replacement. The example writes 2600 records, and the actual token count depends on the tokenizer. For a quick startup check use the default 260 records. The comparison explicitly sets the split and pack flags per profile and uses 16640 rows when KV_HOT_ROWS is zero for tier trials. Ordinary server launches keep the tier off at zero. All four tier profiles use the same BATCH and UBATCH. Check `rates.csv` for speed and `cache.csv` for the number of sampled microbatches, sampled capacity fallbacks and the last available cumulative counters. Empty fields indicate missing samples. Warmup may be included. Repeat with a lower log frequency to check logging overhead.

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
& './build-cuda/bin/Release/llama-server.exe' -m $model --lora $lora -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -ot '.ffn_.*_exps.=CPU' --moe-cache-fit --moe-cache-cpu-share 0.4 -t 4 -c 510000 -b 128 -ub 32 -np 1 --host 127.0.0.1 --port 11435 --samplers 'top_k;top_p;min_p;temperature;dry;typ_p;xtc' -lv 4 2>&1 | Tee-Object -FilePath omen-v7.log
```

### How the tier works

* A grouped list covers up to eight queries. When a layer cannot fit the padded lists, it processes smaller sets of queries and joins their outputs in order. The FFN and expert microbatch stay intact. Each layer uses at most 32 attention chunks. A single list that cannot fit or a plan needing more chunks retains the CPU fallback. The mask path also stays on the host for tiered KV. With compact lists, block size 4 and budget 2048, eight worst-case queries need 16640 slots after alignment. For ten layers with two 256-wide KV heads and Q4_0, this reserves about 91.4 MiB of hot K/V in total.
* On supported NVIDIA CUDA backends, packing batches fragmented destination ranges into records of a 32-bit slot and the original K/V bytes. The upload and scatter share the attention stream. One contiguous destination range keeps the direct copies. Each enabled device uses one shared 4 MiB scratch buffer. The shared host staging area has room for one slot number per hot row. An unavailable scatter operation or incompatible row width keeps direct copies. A fill with misses still waits for the backend before sharing staging with another fill.
* `QSA sample` gives the largest padded query count per row attention in `max_chunk_queries`. `QSA hot timing` counts fills across layers and chunks, separating single-token and multi-token inputs. `copies` counts hot upload calls. `scatters` counts packed launches. Add `slot_bytes` to `copied_bytes` to include slot metadata. `plan_submit_ms` covers CPU lookup, packing and submission. `wait_ms` covers the existing synchronization. Set LLAMA_QSA_LOG_EVERY to 0 to disable timing and samples.
* `MoE cache total` adds `uploaded_bytes`, the current borrowed expert capacity in `borrowed_bytes`, and host lookup statistics. `ids_wait_ms` includes ID readback and waiting for earlier work. `plan_ms` covers routing and planning. `submit_ms` includes host staging and upload submission. In-graph lookups can increase the hit and miss totals without increasing `host_lookups`. Host times can include device waits and overlapping operations. Use a GPU profiler for kernel durations.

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

The comparison runs llama-completion sequentially with the same model, LoRA, seeded sampler chain, text, 64 output tokens, quantized KV, Flash Attention and expert placement. It saves rates.csv and numbered logs under build-omen4-results. It excludes HTTP, chat templates and server prompt reuse. Replace the synthetic text with `"-DPROMPT=D:/docs/sample.txt"` to replay a local prompt. Check prompt token counts and keep the text within each tested context. Check the actual cache MiB, batch and load mode in each log because automatic fitting depends on free memory. Use `-DMOE_CACHE_MIB=256` to fix the requested expert budget when there is enough free VRAM. Compare repeated runs in reverse order to check for thermal throttling.

| Profile | Difference from current |
| --- | --- |
| previous | V5 behavior for grouped lists and LoRA splitting in this build. Runtime logging stays on. |
| current | 510000 context, 99 GPU layers requested, routed weights on CPU, automatic expert cache, CPU share 0.4, native pooling, hot rows off. |
| share0 | Set CPU share to zero. |
| short | Reserve 32768 cells for the same prompt. |
| split_off, compact_off | Turn off just the LoRA optimization or grouped list optimization. |
| pascal_off | Disable the experimental Pascal row kernel. Check whether the probe switched to a mask. |
| ub128 | Set batch 512 and microbatch 128. |
| cache_off | Disable automatic expert cache fitting and the expert cache. |
| tier_off | Matched batch sizes with normal KV placement. |
| tier_v6 | Host QSA history and hot rows with splitting and packing off. |
| tier | Same hot capacity with attention splitting on. |
| tier_pack | Same split path with experimental packed CUDA uploads. |

The first four profiles run by default. For a second pass choose specific profiles, for example `cmake "-DMODEL=$model" "-DLORA=$lora" "-DPROFILES=current;pascal_off;ub128;tier;cache_off" -P omen4/compare.cmake`. Use `-DCTX=32768` for shorter-context trials. To fix a smaller GPU layer request use `-DLAYERS=5`. For a baseline from an older source tree, run its compatible llama-completion using `-DBIN_DIR=...` with the same input and flags.

### Run the server

The following local example retains the model, adapter, context, expert placement and sampler order. It binds to loopback for benchmarking. The server reads environment variables when loading the model. Editing settings.cmake affects the generated scripts only.

```powershell
Remove-Item Env:LLAMA_KV_ROWS_DISABLE -ErrorAction SilentlyContinue
$env:LLAMA_QSA_LOG_EVERY = '16'
$env:LLAMA_QSA_COMPACT_ROWS = '1'
$env:LLAMA_MOE_CACHE_LORA_SPLIT = '1'
$env:LLAMA_QSA_BLOCK_SIZE = '0'
$env:LLAMA_QSA_TOP_BLOCKS = '0'
$env:LLAMA_QSA_HOT_ROWS = '0'
& './build-cuda/bin/Release/llama-server.exe' -m $model --lora $lora -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.4 -t 4 -c 510000 -np 1 --host 127.0.0.1 --port 11435 --samplers 'top_k;top_p;min_p;temperature;dry;typ_p;xtc' -lv 4 2>&1 | Tee-Object -FilePath omen-server.log
```

Use `nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,clocks.sm,temperature.gpu --format=csv -l 1` in a second terminal. On Windows look at the CUDA or Compute engine and shared GPU memory. Check system RAM, disk activity and hard page faults. Loading 3 GiB of buffers alone says little about time spent computing. If the model is spilling into shared GPU memory or the OS is paging, test the short profile and fewer GPU layers before raising the expert cache budget.

### Read the logs

* `QSA config` reports the actual pooling ratio and budget and whether row lists are enabled. Verify the GGUF architecture. With another architecture, setting LLAMA_QSA_LOG_EVERY explicitly prints an inactive message. The first sample can be warmup.
* `QSA sample` describes the last query in a sampled microbatch. The default period is 32 microbatches, with a sample on the first call and on transitions between one and multiple tokens. Use 1 for detailed debugging and 0 to disable periodic reporting. A singleton can also be a prompt remainder.
* `logical_selected` counts complete selected blocks plus the unfinished tail, using the query's actual causal rank and top-k budget. `skipped` is the fraction of visible rows outside that selection. Short prompts often skip nothing. A mask can still scan all keys. `list_slots` is the largest padded row-list allocation in the sampled graph. Grouped prompt lists combine several queries. Compact mode bounds the union by the number of pools and rounds once per group. It preserves the learned block size and selection budget.
* `FA`, `rows`, `index` and `MM_ID` show GPU-assigned nodes over all nodes for Flash Attention, its row-list subset, the indexer and expert matrix multiplies. These counts describe placement. A split path can have both CPU and GPU nodes even when the CPU receives no misses. Use the GPU time series and rates.csv to judge speed.
* `hot=off` leaves standard cache placement in place. `cpu_over_capacity` means the whole batch could require more slots than the tier holds. `fits` describes capacity only. Check GPU row nodes and actual lookups. `QSA hot total` counts physical accesses across hot layers including any CPU mirror. Copied bytes are K and V payloads only. Reused bytes estimate transfers avoided relative to refilling those same listed rows. Totals include warmup and previous requests. Use differences between samples. Neither the hit rate nor the skip fraction measures answer accuracy or semantic recall.
* `MoE LoRA` reports how many routed layers the adapter modifies. These layers keep the original single path to avoid applying a delta twice. Other eligible Qwen4Exp layers can share misses and overlap copies. Check `common_moe_cache_fit` and `moe_cache` for the actual allocation. Zero means there is no expert cache. The requested share applies to misses once the cache fills. `MoE cache total` reports cached lookups, CPU misses and upload payload at normal synchronization points. It excludes uncached large-batch expert traffic and initial population. Small batches can use the cache up to 32 tokens subject to slot and backend limits.

### Local validation

Two CPU backends on an Apple M4 simulated device placement. With synthetic Qwen4Exp weights and Q4_0 KV, the 32768-token prompt and 256 generated steps in the V5 test below reproduced the same logits. The last query selected 2048 of 33024 logical rows. Across hot layers 193998 hits and 338354 misses produced 97445952 copied bytes, matching independent backend transfer counts. Changing the adapter on a second two-layer fixture from attention only to one routed layer to both routed layers blocked splitting on 0, 1 and 2 layers respectively. All logits matched V5. At a two-slot expert budget, CPU share 0.4 and an attention-only adapter, the expert cache counted 452.25 MiB of uploads with the old rule and 195.75 MiB with the new rule. These tests do not measure CUDA throughput or the real adapter.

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

This builds llama.cpp in Release mode, checks 16 CPU indexer cases and 4 CUDA attention cases, and estimates host and GPU allocations at 1,048,576 tokens for each profile. It measures 128 tokens of single-sequence decode after a synthetic 4,096-token prompt. Reports stay under build-omen4-results. The last line suggests a local server command with one slot and no extra prompt cache or checkpoints.

| GPU layers | Placement to test |
| --- | --- |
| 0 | Model layers on CPU |
| 1 | Output layer on GPU |
| 5 | Output and final layers on GPU with routed expert weights of the first 40 layers on CPU |

By default each run uses Q4_0 for K and V, flash attention, batch size 128 and microbatch size 32. The script skips a benchmark if the projection for that depth exceeds 27 GiB host or 3 GiB device memory. These are planning margins. Check free memory and paging separately. A short-context winner can run out of memory or lose speed at a longer depth. The model, context and compute columns in the estimate files are in MiB. Check the host and CUDA0 rows separately.

If the CUDA test fails or the build machine has no CUDA toolkit, run the CPU profile independently.

```powershell
cmake "-DMODEL=$model" -DCPU_ONLY=ON -P omen4/check.cmake
```

## V4 experimental block retrieval

This option applies to Qwen4Exp models with QSA. The default uses the GGUF pooling ratio. To try larger summaries, run the following comparisons using the same model, thread count and GPU placement. Use LAYERS=0 and CPU_ONLY=ON on a machine without CUDA.

```powershell
cmake "-DMODEL=$model" -DLAYERS=5 -DDEPTH=32768 -DBLOCK_SIZE=0 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DDEPTH=32768 -DBLOCK_SIZE=64 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DDEPTH=32768 -DBLOCK_SIZE=128 -P omen4/check.cmake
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
cmake "-DMODEL=$model" -DLAYERS=5 -DDEPTH=32768 -DBLOCK_SIZE=64 -DKV_HOT_ROWS=4096 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DDEPTH=32768 -DBLOCK_SIZE=64 -DKV_HOT_ROWS=8192 -P omen4/check.cmake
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
| OPTIMIZE | ON | OFF restores native QSA pooling, disables the optional CPU and Pascal paths, uses INDEX_TYPE=same and turns off hot KV, expert caching and speculation. It retains the chosen KV type, placement and batch sizes. |
| KV_HOT_ROWS | 0 | Hot K/V slots per assigned QSA layer. Choose a multiple of 256. A positive value defaults LAYERS to 5. |
| KV_HOT_SPLIT | ON | Split oversized QSA row attention when hot rows are enabled. |
| KV_HOT_PACK | OFF | Pack fragmented KV uploads on compatible CUDA devices. |
| QSA_LOG_EVERY | 32 | Microbatches between runtime samples. Set 0 for startup and shutdown only. |
| COMPACT_ROWS | ON | Reduce padding for grouped prompt row lists on Qwen4Exp. |
| MOE_LORA_SPLIT | ON | Permit expert splitting on Qwen4Exp layers whose routed projections have no LoRA. |
| BLOCK_SIZE | 0 | Native QSA pools at 0. Choose 64 or 128 for block retrieval. |
| TOP_BLOCKS | 0 | Complete block budget, including the first and latest blocks. Zero derives it from the model. |
| QSA_DECODE | ON | Fuse single-query CPU indexer gathers. |
| QSA_BATCH | ON | Use the tiled CPU indexer for matching prompt batches. |
| POOL_FAST | ON | Avoid representative tables and padding bitmaps when safe. |
| PASCAL_ROWS | ON | Enable the experimental row-list CUDA kernel on sm_61. OFF skips the CUDA row-list check. |
| KV_TYPE | q4_0 | K and V precision, one of q4_0, q8_0 or f16. |
| INDEX_TYPE | same | Follow K precision, or choose q4_0, q8_0 or f16 for the Qwen4 raw and pooled indexer keys. |
| BATCH, UBATCH | 128, 32 | Logical and physical batch sizes. Keep UBATCH at most BATCH. |
| CPU_MOE_LAYERS | 40 | Number of initial layers whose routed experts stay in RAM when LAYERS exceeds 1. |
| MOE_CACHE_MIB | 0 | GPU cache budget for CPU experts in GPU-assigned layers. Zero disables it. A positive value defaults LAYERS to 5. |
| MOE_CPU_SHARE | 0 | Fraction of misses for the CPU to compute after the expert cache fills, from 0 to 1. |
| SPEC_TYPE | none | Server only. Choose ngram-simple for repetitive text or draft-mtp with compatible MTP weights. |
| DRAFT_TOKENS | 3 | Draft length for the selected server strategy. Keep it below UBATCH. |

Start with the same placement and prompt depth. Change one option at a time.

```powershell
cmake "-DMODEL=$model" -DLAYERS=5 -DOPTIMIZE=OFF -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DQSA_DECODE=OFF -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DMOE_CACHE_MIB=256 -DMOE_CPU_SHARE=0.5 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DKV_TYPE=q8_0 -DINDEX_TYPE=q4_0 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DSPEC_TYPE=ngram-simple -DDRAFT_TOKENS=3 -P omen4/check.cmake
```

The 256 MiB cache and 0.5 CPU share are test values. The cache requires GPU transformer blocks with CPU-resident experts. Memory estimation, llama-bench and the generated server command use the same expert cache arguments. Benchmark JSON records moe_cache_mib and moe_cache_cpu_share. The fastest placement is selected using ordinary decode. Speculative decoding and its additional memory are excluded from these estimates and timings. Measure it on real prompts with the generated server command. Check available VRAM again before enabling MTP. Lower index precision may affect retrieval. Start a fresh context when changing cache types.

For direct binary use, set GGML_CPU_QSA_DECODE, GGML_CPU_QSA_BATCH, LLAMA_QSA_POOL_FAST and GGML_CUDA_QSA_PASCAL to 0 or 1. LLAMA_QSA_INDEX_TYPE accepts the INDEX_TYPE values. The global GGML_CPU_DISABLE_FUSION=1 takes precedence. OPTIMIZE=OFF controls the listed features and retains general improvements such as skipping unused prompt copies. Use the original archive for a stock comparison.

## V3 checks

CPU coverage on a synthetic Qwen4 model confirmed all four combinations of single-query and batched fusion. Each combination passed 16 numerical cases. Tests with F16 K/V covered both pool settings with native and Q4_0 index caches on Qwen4 and GLM5-Next. Only Qwen4 uses the index precision override. On the 2.84M-parameter Qwen4 fixture, estimated host context memory at 1,048,576 cells with Q8_0 K/V changed from 816 MiB to 688 MiB when the index switched to Q4_0. This estimate does not describe the 35B weights. The default q4_0 configuration already stores the index in Q4_0.

The CPU workflow generated commands for all three speculation modes. GPU expert caching, the Pascal kernel and live speculative server throughput need separate hardware tests.

## Measure long-context generation

Choose a GPU layer count that fits at 1M and compare it at a larger depth. The following example uses 5. Set THREADS to the number of physical cores if detection fails. Close memory-intensive programs and connect AC power. Stop if Windows starts paging heavily. Prefilling one million tokens can take many hours on this laptop.

```powershell
cmake "-DMODEL=$model" -DLAYERS=5 -DDEPTH=32768 -P omen4/check.cmake
cmake "-DMODEL=$model" -DLAYERS=5 -DDEPTH=1048448 -P omen4/check.cmake
```

The final command uses 1,048,448 prompt tokens plus 128 decode tokens. Confirm n_depth, n_gen and avg_ts in the JSON. Each process uses one repetition to avoid an extra copy of the full prompt state. Repeat independently to check sustained generation at 20 tokens/s or more. This measurement excludes prefill. Check the GGUF context metadata and retrieval accuracy on your own long documents before relying on Q4_0 at this depth. Synthetic throughput does not measure answer quality.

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
