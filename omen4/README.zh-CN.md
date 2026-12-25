# 暗影精灵 4 运行 Qwen4 的 Windows 指南

适用配置为 Windows x64、支持 AVX2 的 CPU、32 GB DDR4 和 GTX 1050 Ti 4 GB。示例使用 Qwen4-35B-A3B IQ4_XS 分片、Repair LoRA、Q4_0 K/V、单路服务。先确认启动日志中出现 `arch=qwen4exp` 和 `row_lists=on`。仅凭模型文件名无法判断它是否带有 QSA。

**先跑通，再比较。** 首次启动用 32,768 上下文，确认模型、LoRA 和 GPU 都正常后，默认测试用 1,048,576 上下文和 40,000 个输入 token。原生 QSA 保留完整历史的候选范围。V10 在四级 KV 缓存上增加顺序批量写入、Windows 并发读取和可选的只读文件映射。内存紧张时，冷页可下沉到临时文件。内存恢复后，后台线程主动回读。显存恢复后，推理线程在扩容时预填热行。目标机器上的 1M 实际输入与 20 token/s 仍待验证。

想了解为什么调整锁页、移除路由专家副本，或查看各版本与原始 llama.cpp 的差异，请读[暗影精灵 4 推理优化复盘](optimization-history.zh-CN.md)。

## 1. 编译和更新

安装 Git、CMake 3.21 或更新版本、Visual Studio 2022 的“使用 C++ 的桌面开发”工作负载、Windows SDK 和 NVIDIA 驱动。安装带 Visual Studio 集成且支持 `sm_61` 的 CUDA Toolkit 12.x。CUDA 13 已移除 Pascal 的离线编译支持。`nvidia-smi` 显示的驱动兼容版本和 `nvcc` 版本可能不同。

在仓库根目录打开 PowerShell。首次使用时执行 `git clone https://github.com/lining79355504/llm-run-on-any-device.git` 和 `Set-Location llm-run-on-any-device`。已有仓库用 `git pull --ff-only origin master` 更新。V13 使用当前分支的源码，历史补丁和旧 ZIP 仅供回溯。

```powershell
cmake --version
nvcc --version
nvidia-smi

cmake -S . -B build-cuda -G "Visual Studio 17 2022" -A x64 `
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 `
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON `
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON `
  -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build build-cuda --config Release --parallel 3 `
  --target llama-server llama-completion llama-bench llama-fit-params test-backend-ops test-llama-context test-kv-tier test-moe-cache-ops
& '.\build-cuda\bin\Release\test-kv-tier.exe'
& '.\build-cuda\bin\Release\llama-server.exe' --list-devices
```

`test-kv-tier.exe` 无需模型，用真实临时文件和模拟内存压力检查锁页分块重试、批量写入、乱序回读、映射、覆盖旧页、冷热回迁和专家读取期间的暂停。最后一条应列出 CUDA 设备。`61` 对应 GTX 1050 Ti 的计算能力 6.1，`--parallel 3` 控制编译并发。此配置面向本地 HTTP API，关闭了 UI 编译和 OpenSSL。每次升级都要一起更新 exe 和同目录的 DLL。更换工具链后若缓存冲突，换一个构建目录，并同步修改后续命令中的路径。

## 2. 配置并启动

在同一个 PowerShell 窗口内设置路径。两个 GGUF 分片都放在模型目录中，程序从第一个分片读取其余分片。下面假设模型放在仓库的上一级目录。

```powershell
$model = '..\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf'
$lora = '..\Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf'
$server = '.\build-cuda\bin\Release\llama-server.exe'
$ctx = 1048576

Remove-Item Env:LLAMA_KV_ROWS_DISABLE -ErrorAction SilentlyContinue
$env:GGML_CUDA_QSA_PASCAL = '1'
$env:LLAMA_QSA_BLOCK_SIZE = '0'
$env:LLAMA_QSA_TOP_BLOCKS = '0'
$env:LLAMA_QSA_INDEX_TYPE = 'same'
$env:LLAMA_QSA_COMPACT_ROWS = '1'
$env:LLAMA_QSA_HOT_ROWS = '16640'
$env:LLAMA_QSA_HOT_SPLIT = '1'
$env:LLAMA_QSA_ACTIVE_BOUND = '1'
$env:LLAMA_QSA_MAX_CHUNKS = '64'
$env:LLAMA_QSA_PROFILE_EVERY = '0'
$env:GGML_CPU_MOE_DECODE = '0'
$env:LLAMA_GPU_PIN_RETRY = '1'
$env:LLAMA_QSA_HOT_PACK = '0'
$env:LLAMA_QSA_LOG_EVERY = '16'
$env:LLAMA_MEMORY_BUDGET = '1'
$env:LLAMA_QWEN4_CUDA_PRIORITY = '1'
$env:LLAMA_GPU_PINNED_MIB = '16384'
$env:GGML_CUDA_NO_PINNED = '0'
$env:GGML_CUDA_REGISTER_HOST = '1'
$env:LLAMA_KV_DISK_ENABLE = '1'
$env:LLAMA_KV_DISK_PATH = Join-Path $env:LOCALAPPDATA 'llama-kv'
New-Item -ItemType Directory -Path $env:LLAMA_KV_DISK_PATH -Force | Out-Null
$env:LLAMA_KV_DISK_RAM_RESERVE_MIB = '4096'
$env:LLAMA_KV_DISK_VRAM_RESERVE_MIB = '512'
$env:LLAMA_KV_DISK_CACHE_MIB = '0'
$env:LLAMA_KV_DISK_BATCH_KIB = '256'
$env:LLAMA_KV_DISK_QUEUE_DEPTH = '4'
$env:LLAMA_KV_DISK_MMAP = '0'
$env:LLAMA_KV_PREFETCH_MIB_S = '32'
$env:LLAMA_KV_PINNED_MIB = '32'
$env:LLAMA_KV_MOE_GUARD_MIB = '512'
$env:LLAMA_MOE_CACHE_FIT_KV_MIB = '1024'

& $server -m $model --lora $lora -ctk q4_0 -ctv q4_0 -fa on `
  -ngl 99 -ot '.ffn_.*_exps.=CPU' --moe-cache-fit -fit on --fit-target 1024 `
  -t 4 -c $ctx -b 128 -ub 32 -np 1 --host 127.0.0.1 --port 11435 `
  --samplers 'top_k;top_p;min_p;temperature;dry;typ_p;xtc' -lv 4 2>&1 |
  Tee-Object -FilePath .\omen-v12.log
```

另开一个 PowerShell 窗口，确认 `/health` 返回正常，再发送一个短请求。

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:11435/health'
$body = @{ prompt = 'List three prime numbers.'; n_predict = 32; temperature = 0; cache_prompt = $false } | ConvertTo-Json
$result = Invoke-RestMethod -Uri 'http://127.0.0.1:11435/completion' -Method Post -ContentType 'application/json' -Body $body
$result.content
$result.timings
```

用 Ctrl+C 停止服务。首次排查时可将 `$ctx` 改为 `32768`，重新执行 `& $server` 开头的整条命令。调整环境变量后也要重启。需要局域网访问时可改为 `--host 0.0.0.0`，同时设置访问控制并限制防火墙的来源地址。示例默认只监听本机。

### V13 找出每层的热门路由专家

先按第 1 节重新编译。统计和 H2D 流式默认关闭。沿用第 2 节的模型路径、环境和启动参数时，只需在启动前设置下面的变量，并把命令末尾的 `2>&1 | Tee-Object ...` 换成 `--log-file .\omen-v13.log --log-colors off`。下面的完整示例使用 `-b 2048 -ub 512` 复现实机的大批次条件，显存紧张时可沿用自己的批次大小。

```powershell
$env:LLAMA_MOE_STATS_EVERY = '4096'
$env:LLAMA_MOE_STATS_TOP = '16'
$env:LLAMA_MOE_STATS_FULL = '1'
$env:LLAMA_MOE_H2D_STREAM = '0'
$env:LLAMA_MOE_H2D_BUFFER_MIB = '256'

& $server -m $model --lora $lora -ctk q4_0 -ctv q4_0 -fa on `
  -ngl 99 -ot '.ffn_.*_exps.=CPU' --moe-cache-fit -fit on --fit-target 1024 `
  -t 4 -c $ctx -b 2048 -ub 512 -np 1 --host 127.0.0.1 --port 11435 `
  --samplers 'top_k;top_p;min_p;temperature;dry;typ_p;xtc' -lv 4 `
  --log-file .\omen-v13.log --log-colors off
```

**建议先采集一份真实的 40,000 token 输入。** 保持 `-np 1`，关闭推测解码，使用新上下文，避免复用前缀。不同类型的任务分开启动并换日志文件名。每个上下文的所有请求和槽位共用一套累计计数。服务端区分预填与解码，同一批中两者混合时仍按每个 token 归类。预热、启动探测、共享专家和 MTP 额外层不计入。复用的 KV 不产生新的路由，重新计算或推测验证可能增加计数。启用 `LLAMA_MOE_RANDOM_ROUTING` 会停用统计。

**读日志。** `MoE routes` 标识上下文、累计快照编号、阶段和处理的 token 数。`MoE hot` 每层一行。下面是随机合成权重的预填示例，截取了前两个名次。

```text
MoE routes: ctx=1 snap=10 phase=prefill tokens=40000 layers=40 experts=256 full=1
MoE hot: ctx=1 snap=10 phase=prefill layer=0 rows=40000 picks=320000 invalid=0 active=256 top8=7.71% top16=13.96% top32=24.98% n50=78 n80=155 n90=191 top=10:3656,83:3346,...
```

- 专家用 `(layer, expert_id)` 唯一标识，两项从 0 开始。`10:3656` 表示第 0 层的 10 号专家被选中 3,656 次。次数相同按 ID 从小到大排。`active` 为出现过的专家数。`MoE counts` 按 ID 顺序输出所有计数，含 0 次。
- `rows` 是该层实际执行路由的行数。每行选 8 个专家时应有 `picks = rows * 8`、`invalid=0`。末层可能只处理需要输出的行。普通服务端生成的第一个词来自预填末尾，生成 128 个词时常见 127 步解码。
- `top8/16/32` 表示排名前 8、16、32 名合计占该层所有选择次数的比例。`n50/80/90` 为覆盖 50%、80%、90% 的选择至少需要的专家数。若 256 个专家频次完全相等，三档覆盖率分别为 3.125%、6.25%、12.5%，`n80=205`。短样本按频次排序会抬高头部占比，应同时看 `rows` 和后续窗口的表现。

**导出报表。** 等任务结束后在仓库根目录运行。分析脚本仅用 Python 3 标准库，支持 UTF-8 和带 BOM 的 UTF-16 日志。默认读取第一个 `ctx`，可追加 `--ctx 2` 或 `--out .\report`。每个阶段取最后一份有效完整快照，跳过残缺快照并警告。不要把累计快照相加。

```powershell
Select-String -Path .\omen-v13.log -Pattern 'MoE routes:|MoE hot: .* layer=0 '
python .\omen4\moe_stats.py .\omen-v13.log
Import-Csv .\omen-v13-moe\layers.csv |
  Where-Object { $_.phase -eq 'decode' } |
  Sort-Object { [double]$_.top8_pct } -Descending |
  Format-Table layer,rows,top8_ids,top8_pct,n80,shared_top8,prefill_top8_decode_pct
```

| 文件 | 能回答的问题 |
| --- | --- |
| `layers.csv` | 哪些层更集中？`effective_experts` 为香农熵的自然指数，越小表示越集中。解码行的 `shared_top8` 是两阶段前 8 名的交集个数，`prefill_top8_decode_pct` 是预填前 8 名实际覆盖的解码选择比例。 |
| `experts.csv` | 每层哪些 ID 最热？`count` 为选中次数，`share_pct` 的分母是该层全部选择次数，`selected_rows_pct` 的分母是该层实际行数。 |
| `windows.csv` | 热点能持续吗？同一阶段相邻快照做差。`prev_top8_pct` 是上一段前 8 名在本段的覆盖率，`shared_prev_top8` 是相邻两段前 8 名的交集个数。每个阶段首段留空。 |

`rank_alpha` 和 `rank_r2` 来自正频次专家的 `log(次数)` 对 `log(排名)` 线性拟合，分别为斜率的相反数和决定系数。它们只能提示曲线是否近似 Zipf 形状。判断常驻候选时，优先看上一段热门专家在下一段的覆盖率，再用不同主题复测。短回答可通过多次同类请求获得多个解码窗口，也可降低 `EVERY`，同时预填日志量会增加。

`compare.cmake`、`check.cmake` 和生成的 `server.ps1` 使用脚本设置覆盖对应环境变量。可用以下命令检查 4 万个合成输入的采集流程，结果目录内的 `1-tier_v12_40k.log` 可用同一脚本解析。真实热点需要代表实际业务的文本。

```powershell
cmake "-DMODEL=$model" "-DLORA=$lora" -DPROFILES=tier_v12_40k `
  -DCTX=250112 -DDEPTH=40000 -DGENERATE=128 -DTHREADS=4 -DLAYERS=99 `
  -DBATCH=2048 -DUBATCH=512 -DMOE_STATS_EVERY=4096 -DMOE_STATS_TOP=16 `
  -DMOE_STATS_FULL=ON -P omen4/compare.cmake
```

启用统计会增加图节点、ID 回读、微批间同步和日志开销。**测吞吐前设置 `$env:LLAMA_MOE_STATS_EVERY = '0'` 并重启**，脚本则使用 `-DMOE_STATS_EVERY=0`。统计不改变专家选择，不创建专家权重副本。

### H2D 流式专家缓冲

要让 GPU 在预填阶段计算锁页主存中的路由专家，将上面的 `LLAMA_MOE_H2D_STREAM` 改为 `1`。它启用一个受 `LLAMA_MOE_H2D_BUFFER_MIB` 限制的 VRAM 槽位池。每层当前微批选中的 8 个专家从 CUDA Host 或已注册的锁页主存异步上传到槽位，再由 GPU 的 `MUL_MAT_ID` 计算。槽位在 GPU 层之间共享并按 LRU 回收，未命中时才产生新的 H2D 传输。计算阶段读取显存槽位，不直接从 Pin Memory 做 Zero-Copy 访问。解码图绕过该槽位池，并把路由专家的 `MUL_MAT_ID` 节点固定到 CPU，即使全局 `op_offload` 开启也不会隐式上传专家。混合预填和解码的 ubatch 为保证解码不进 H2D 路径，整体使用 CPU 专家路径。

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

`256` MiB 是整个 GPU 槽位池的上限，不是每层单独分配 256 MiB。当前模型每个专家约 1.73 MiB，16 MiB 已接近只容纳一层的 8 个专家，建议从 128 或 256 MiB 开始。显存仍需为普通层、KV、QSA 和工作区保留余量。设为 0 或小于 16 会拒绝配置。`--moe-cache-cpu-share` 可设为 0 到 1。大于 0 时，预填阶段缓存已满后的部分 miss 由 CPU 读取主存专家计算，GPU 同时上传并计算其余专家。该分流需要 CPU 线程余量，缓存查找能力和微批大小也会影响实际是否启用。要验证同层并行，可临时把 `-ub` 调到 8 或更小，并观察日志中的 `cpu_misses`。常用的 512 token 微批仍以 GPU H2D 为主。

日志中会出现 `MoE H2D stream: enabled buffer=...` 和预填阶段的 `MoE cache total: mode=h2d_stream`。后者的 `hits` 是槽位命中，`misses` 是需要从锁页主存上传的专家选择，`uploaded_bytes` 是实际传输量。解码阶段绕过 cache，因此不会新增 H2D 槽位命中和上传计数。对照测试只改变开关并重启服务，检查 `QSA sample` 的 `MM_ID`、`MoE cache total` 和预填、解码耗时。该模式仍受 `-ngl` 和显存拟合影响，GPU 未放置的层不会上传到 GPU。

### V12 先看放置和显存，再测速度

单卡 CUDA、Qwen4Exp MoE、`LLAMA_MEMORY_BUDGET=1`、`--moe-cache-fit -fit on`、非零 `-ngl` 时，默认开启 `LLAMA_QWEN4_CUDA_PRIORITY=1`。多卡、张量并行、其他后端和 `-ngl 0` 继续走原路径。设为 `0` 可只关闭优先放置，保留原来的显存拟合。改完重启服务。

1. 先尝试全部主干层的共享专家、Router、QSA 投影及索引器权重、GDN 权重。显存紧张时，优先保留全部共享专家和 Router，Attention/GDN 从最后一层向前试放。连共享专家和 Router 都放不下时，恢复普通按层拟合，必要时退回 CPU。
2. 对每种放置重新测量模型、上下文和工作区。`-ngl` 限制常规卸载的层数，普通层仍从输出端往前放。输出头、HC 和 PLE 保持原有分配规则。显式 `-ot` 优先，`.ffn_.*_exps.=CPU` 只匹配路由专家。MTP 额外块不参与主干优先级。保留原来的命令并不保证相同的 `effective_ngl`。
3. 开启 KV 卸载时，GDN 状态和启用的 QSA 热行跟随实际输出投影，仍受容量、设备支持和分层策略限制。单流热行模式下历史 K/V 和索引仍由主存侧管理，索引打分和 Top-K 可以在 CPU 上执行。普通完整 KV 保留原按层策略。每个权重只有一份，预算已包含优先组。

**按 V10 实机日志估算**　该 IQ4_XS 分片混合使用不同精度。按共享专家实占、未加载的同构 QSA 块张量大小、GDN 维度和已加载总量交叉核算，主要投影按 Q8_0 估计。下面是基础模型权重，未含缓冲区对齐、适配器和运行时状态。

| 权重 | 原 GPU 层数 | 全放入显存 | 相对原放置新增 |
| --- | ---: | ---: | ---: |
| 共享专家 | 25 / 40 | 127.81 MiB | 47.93 MiB |
| Router | 25 / 40 | 80.00 MiB | 30.00 MiB |
| QSA 含索引器投影 | 7 / 10 | 301.28 MiB | 90.38 MiB |
| GDN | 18 / 30 | 1,027.76 MiB | 411.10 MiB |
| 合计 | | **1,536.85 MiB** | **579.42 MiB** |

原先 `effective_ngl=27` 含输出和一个未加载的 MTP 位置，主干普通卸载为 25 层。若保留相同的普通层，模型显存从 1,692.8 增至约 2,272.2 MiB。单路 Q4_0 每行 K/V 合计 576 字节，16,640 个热槽补 3 层约需 27.4 MiB，另 12 层 GDN 状态约需 25.1 MiB。10 层热槽若改用 40,960 行，合计占 225 MiB。

按当时的 3,357.4 MiB 可用显存、101.7 MiB 原上下文、453.3 MiB 拟合工作区、1,024 MiB 预留和 64 MiB 保护余量，保持原 27 层再补齐这些权重和状态，预计差约 **610 MiB**。实际工作区会随放置和微批变化。若优先组没有放全，先把 `-ub 512` 调为 `128` 重新估算。也可单独比较 `--fit-target 768`。另一项对照是把 `-ot` 的值改为 `'.ffn_.*_exps.=CPU,^output\.weight$=CPU'`，让输出头回主存，预计可让出约 515 MiB，逐词解码可能变慢。请分别对比预填与解码速度。

**只预估，不加载权重数据**　设置上面的模型路径和环境变量，停止占用显存的旧服务，使用与目标服务相同的上下文、批次、KV 和预留参数。工具读取 GGUF 元数据并模拟分配。输出表的三列依次为模型、上下文、工作区 MiB。`estimate` 为预计放置，尚未计入 LoRA 和驱动变化。

```powershell
& '.\build-cuda\bin\Release\llama-fit-params.exe' -m $model -ctk q4_0 -ctv q4_0 -fa on `
  -ngl 99 -ot '.ffn_.*_exps.=CPU' --moe-cache-fit -fit on --fit-target 1024 `
  -t 4 -c $ctx -b 128 -ub 32 -np 1 --fit-print on -lv 4 2>&1 |
  Select-String 'stage=placement|stage=fit|estimate MoE shared|estimate Qwen4|^CUDA0 |^Host '
```

**启动后确认**　`stage=placement` 记录 `requested_ngl`、`effective_ngl` 和计划。`priority=full` 表示尝试完整主干，`partial` 只优先 `trunk_target` 个主干层及全部共享专家和 Router，`fallback` 退回普通拟合。显式覆盖和算子支持会影响实际结果。以加载后不带 `estimate` 的 `MoE shared`、`Qwen4 router`、`Qwen4 QSA`、`Qwen4 GDN` 为准，分别应为 40、40、10、30 个 `gpu_layers`。`Qwen4 priority weights` 给出去重后的权重总量和各池 MiB。`CUDA_Host` 属于主存。`QSA sample` 反映实际图节点放置，`index=0/10` 或 `MM_ID=0/120` 仍可能正常。

**4 万输入对照**　下列两档都使用 16,640 行、无磁盘分层和相同预留。`tier_v11` 关闭 CUDA 优先，`tier_v12` 默认开启。要对照 40,960 行，改用 `"-DPROFILES=tier_v11_40k;tier_v12_40k"`。每档独立预填 40,000 个 token，结果查看 `rates.csv` 和 `cache.csv`。`check.cmake` 继续只测固定层数，生成的 `server.ps1` 使用 `-fit off`。

```powershell
cmake "-DMODEL=$model" "-DLORA=$lora" "-DPROFILES=tier_v11;tier_v12" `
  -DCTX=250112 -DDEPTH=40000 -DGENERATE=128 -DTHREADS=4 -DLAYERS=99 `
  -DBATCH=2048 -DUBATCH=512 -DKV_HOT_ROWS=16640 -DGPU_PINNED_MIB=16384 `
  -DQWEN4_CUDA_PRIORITY=ON -DFIT_TARGET_MIB=1024 -DQSA_PROFILE_EVERY=0 `
  -P omen4/compare.cmake
```

### V11 在 4 万 token 下的复测

上面的命令用于 1M 容量和分层 KV。要单独排查 512 微批的容量回退，在已设置模型路径的同一窗口停止服务，运行下面的对照。首轮只跑一档，主存保留历史，禁用 KV 临时文件。`-DCTX=250112` 对齐实机日志的 KV 槽数，实际输入仍为 40,000。脚本允许 `--moe-cache-fit` 自选加载方式，和手动指定 `-lm dio` 的日志相比较时要核对 `load_mode` 和 `effective_ngl`。

```powershell
cmake "-DMODEL=$model" "-DLORA=$lora" -DPROFILES=tier_v11_40k `
  -DCTX=250112 -DDEPTH=40000 -DGENERATE=128 -DTHREADS=4 -DLAYERS=99 `
  -DBATCH=2048 -DUBATCH=512 -DGPU_PINNED_MIB=16384 -DGPU_PIN_RETRY=ON `
  -DQSA_LOG_EVERY=1 -DQSA_PROFILE_EVERY=0 -DCPU_MOE_DECODE=OFF `
  -P omen4/compare.cmake
```

要对比旧版的分段规则，把 `-DPROFILES=tier_v11_40k` 换成 `"-DPROFILES=tier_v11_legacy;tier_v11_40k"`。每档各处理 4 万输入。先看 `build-omen4-results/compare-*/rates.csv` 中的预填和解码速度，再看 `cache.csv` 的 `over_capacity_samples`、`copies`、`scatters`、显存余量和实际 GPU 层数。`QSA_LOG_EVERY=1` 逐批采样，可能包含预热。纯测速时调回 16 或 32，保持两档一致。

若希望直接用服务验证同样的输入规模，保留上面的环境变量，并改用以下设置。`LLAMA_QSA_HOT_ROWS=40960` 覆盖连续写入的 40,000 个输入和短回答。按实机 7 个 GPU QSA 层、每行 576 字节估计，热槽从约 64 MiB 增至 157.5 MiB。若 GPU 层数下降或显存紧张，可试 `16640` 加 `LLAMA_QSA_HOT_PACK=1`。较长会话超过热槽后仍按需替换，`40960` 不限制总上下文。

```powershell
$env:LLAMA_QWEN4_CUDA_PRIORITY = '0'
$env:LLAMA_QSA_HOT_ROWS = '40960'
$env:LLAMA_KV_DISK_ENABLE = '0'
$env:LLAMA_QSA_PROFILE_EVERY = '64'
& $server -m $model --lora $lora -ctk q4_0 -ctv q4_0 -fa on `
  -ngl 99 -ot '.ffn_.*_exps.=CPU' --moe-cache-fit -fit on --fit-target 1024 `
  -t 4 -c 250112 -b 2048 -ub 512 -np 1 --host 127.0.0.1 --port 11435 `
  --samplers 'top_k;top_p;min_p;temperature;dry;typ_p;xtc' -lv 4 2>&1 |
  Tee-Object -FilePath .\omen-v11-profile.log
```

上面关闭了 V12 优先放置以复现 V11，完成后将 `LLAMA_QWEN4_CUDA_PRIORITY` 设回 `1`。该服务只按实际请求长度计算。连续生成至少 64 个单 token 步后，检查 `QSA profile`。`graph_ms` 记录采样步的计算图执行时间，`moe_cpu_ms`、`moe_gpu_ms` 分别统计两端的 `MUL_MAT_ID`，`fa_ms`、`gdn_ms` 和 `index_ms` 分别统计 Flash Attention、Gated DeltaNet 和索引算子区间。`nodes` 是计时的目标节点数。各区间含同步开销，未覆盖输入准备、全部数据搬运和其余算子。外部程序已安装评估回调时跳过采样。**测吞吐前设 `$env:LLAMA_QSA_PROFILE_EVERY = '0'` 并重启。** 只改 `$env:GGML_CPU_MOE_DECODE = '1'` 即可单独对照 CPU 专家调度。

## 3. 启动参数怎么选

| 参数 | 示例 | 含义和调整方法 |
| --- | --- | --- |
| `-m`、`--lora` | 首分片、Repair LoRA | 加载主模型和适配器。比较缓存配置时使用相同文件。 |
| `-c`、`-np` | `1048576`、`1` | 上下文容量和并行槽位。实际历史长度看 `last_visible`。提高容量会增加 KV、索引及工作区需求。 |
| `-ctk`、`-ctv`、`-fa` | `q4_0`、`q4_0`、`on` | 分别设置 K、V 精度和 Flash Attention。量化 V 需要开启 FA。模型权重仍为 IQ4_XS。 |
| `-ngl`、`-ot` | `99`、`.ffn_.*_exps.=CPU` | 尽量把层放到 GPU，同时将匹配的路由专家权重放在 CPU。实际分配看启动日志。 |
| `--fit-target` | 默认 1024 | 每卡的显存预留，单位 MiB。双池管理开启时，分层场景取它与 `LLAMA_KV_DISK_VRAM_RESERVE_MIB` 的较大值。 |
| `--moe-cache-fit` | 开启 | Qwen4Exp 保留权重放置、主存加载方式和内存测量。单卡 CUDA 搭配 `-fit on` 在显存不够时减小 GPU 层数。不会为专家副本调整批次或线程。 |
| `-lm`、`--load-mode` | 先省略 | 允许 `--moe-cache-fit` 按内存选择。显式指定 `-lm auto` 会固定自动映射路径，跳过加载模式的选择。`-lm dio` 和 `-lm none` 可直接申请 CUDA 主机缓冲区。 |
| `-fit` | `on` | 在双池管理和 `--moe-cache-fit` 下，将 `-ngl` 视为上限。设为 `off` 可关闭自动减层。 |
| `-t`、`-b`、`-ub` | `4`、`128`、`32` | CPU 生成线程、逻辑批次上限、物理微批次上限。保持 `1 <= ub <= b`。显存不足时先试 `-ub 16`。 |
| `--host`、`--port` | `127.0.0.1`、`11435` | HTTP 服务监听地址和端口。 |
| `--samplers` | 见启动命令 | 按指定顺序采样。在 PowerShell 中用引号包住整个列表。 |
| `-lv` | `4` | 显示详细加载和运行日志。`Tee-Object` 同时保存输出。 |

## 4. 优化开关

直接运行 `llama-server.exe` 时，在启动前设置环境变量。使用 [check.cmake](check.cmake) 时修改 [settings.cmake](settings.cmake)，或在 `-P` 之前加 `-D名称=值` 覆盖配置。布尔开关在环境变量中用 `0/1`，在脚本中也可以用 `OFF/ON`。修改 CMake 设置文件不会自动改变已运行的服务。

| 环境变量 | 脚本设置 | 默认值 | 调整依据 |
| --- | --- | --- | --- |
| `LLAMA_QWEN4_CUDA_PRIORITY` | `QWEN4_CUDA_PRIORITY` | 1 | 单卡 CUDA 启用双池和自动拟合时，优先放置共享专家、Router 和 Attention/GDN。0 只按层放置。比较脚本仅 V12 档读取此项，`FIT_TARGET_MIB` 传给 `--fit-target`。 |
| `LLAMA_MEMORY_BUDGET` | `MEMORY_BUDGET` | 1 | Qwen4Exp 统一管理主存和每张独显。0 切回上一版策略。磁盘分层独立开关。 |
| `LLAMA_GPU_PINNED_MIB` | `GPU_PINNED_MIB` | 未设置 | 开启双池管理时优先使用该值，按模型限制 CUDA 锁页主存，示例为 16384 MiB。设 0 关闭该池，直接加载也受限。 |
| `LLAMA_MOE_PIN_MAX_MIB` | `MOE_PIN_MAX_MIB` | 18432 | 未设置显式池时限制自动加载、映射注册和开启重试的 `-lm dio` 权重。`-lm none` 需要显式池才能限制。 |
| `LLAMA_GPU_PIN_RETRY` | `GPU_PIN_RETRY` | 1 | 双池开启时，`-lm dio` 或显式锁页池的 CUDA 主机权重分配失败后按整张量缩小分块。连续 3 个单张量失败后剩余使用普通主存。0 恢复旧分配方式。 |
| `GGML_CUDA_NO_PINNED` | 环境变量 | 0 | 1 禁用 CUDA 后端锁页分配和映射注册。 |
| `GGML_CUDA_REGISTER_HOST` | 环境变量 | Windows CUDA 默认 1 | 0 禁止原地注册，仍可使用直接加载的主机缓冲区。 |
| `LLAMA_KV_DISK_ENABLE` | `KV_DISK_ENABLE` | 0 | 1 开启 V10 自动分层，0 关闭。仅适用于 Qwen4Exp 单流 QSA 和行式 FA。|
| `LLAMA_KV_DISK_PATH` | `KV_DISK_PATH` | 系统临时目录 | 已存在、允许写入的本地目录。建议使用有充足空间的 SSD。 |
| `LLAMA_KV_DISK_RAM_RESERVE_MIB` | `KV_DISK_RAM_RESERVE_MIB` | 4096 | 希望留给系统和其他程序的可用物理内存。提高它会更早下沉。 |
| `LLAMA_KV_DISK_VRAM_RESERVE_MIB` | `KV_DISK_VRAM_RESERVE_MIB` | 512 | 分层时的显存预留下限。仅在超过当前 `--fit-target` 时才会增加统一预留。 |
| `LLAMA_KV_DISK_CACHE_MIB` | `KV_DISK_CACHE_MIB` | 0 | 主存内可分页 K/V 的软上限，0 自动。测试可设 256，日常建议 0。 |
| `LLAMA_KV_DISK_BATCH_KIB` | `KV_DISK_BATCH_KIB` | 256 | 批量读和首次写入的单批上限，单位 KiB。范围 0 到 4096，向下按页对齐。0 或不足两页时逐页操作。 |
| `LLAMA_KV_DISK_QUEUE_DEPTH` | `KV_DISK_QUEUE_DEPTH` | 4 | Windows 批量按需读取时一组最多提交的文件区间数，范围 1 到 16。1 使用同步读，非 Windows 平台固定为 1。 |
| `LLAMA_KV_DISK_MMAP` | `KV_DISK_MMAP` | 0 | 设为 1 试用 64 MiB 只读映射窗口。映射命中时跳过显式文件读取队列。 |
| `LLAMA_KV_PREFETCH_MIB_S` | `KV_PREFETCH_MIB_S` | 32 | 后台回读目标上限，单位 MiB/s。推理活跃时取四分之一。0 关闭后台回读，保留按需读取。 |
| `LLAMA_MOE_CACHE_FIT_KV_MIB` | `MOE_CACHE_FIT_KV_MIB` | 1024 | `--moe-cache-fit` 估算专家加载方式时按此数值保留可分页 K/V 工作集。0 恢复按全量估算。映射注册也会为尚未驻留的工作集留空间。 |
| `LLAMA_KV_PINNED_MIB` | `KV_PINNED_MIB` | 32 | 每个上下文的锁页内存预算，单位 MiB，含上传暂存区和各层的 L2 副本。0 关闭。占用系统内存。 |
| `LLAMA_KV_MOE_GUARD_MIB` | `KV_MOE_GUARD_MIB` | 512 | 给尚未锁页的映射专家额外保留的可用内存上限。实际取专家映射量与此值中的较小值。0 取消额外预留。 |
| `LLAMA_QSA_HOT_ROWS` | `KV_HOT_ROWS` | 0 | 分层开启且未指定时使用 16640。显式指定 0 需要先关闭磁盘分层。正数须为 256 的倍数，每个分配到设备的 QSA 层单独使用这份行数。分级需要 FA、KV 卸载和单一 KV 流。 |
| `LLAMA_QSA_HOT_SPLIT` | `KV_HOT_SPLIT` | 1 | 启用热缓存后按容量拆分注意力，保留 FFN 微批次。单列表装不下或需要超过 `LLAMA_QSA_MAX_CHUNKS` 段时回退 CPU。设 0 恢复 V6 的整批容量检查。 |
| `LLAMA_QSA_HOT_PACK` | `KV_HOT_PACK` | 0 | 实验功能。设 1 在支持的 CUDA 后端打包零散缺失行，每行附加 4 字节槽号，每设备共享 4 MiB 暂存。连续目标区间仍直接复制。 |
| `LLAMA_QSA_LOG_EVERY` | `QSA_LOG_EVERY` | 32 | 每 N 个微批次采样，单 token 和多 token 切换时也采样。1 适合排查，0 关闭周期采样及分段计时。 |
| `LLAMA_QSA_ACTIVE_BOUND` | `QSA_ACTIVE_BOUND` | 1 | 按已经使用的最大物理槽号加一并补齐后的上界判断，允许不同查询重复使用同一行。设 0 恢复按保留上下文容量判断。 |
| `LLAMA_QSA_MAX_CHUNKS` | `QSA_MAX_CHUNKS` | 64 | 预填热行不足时每层允许的最大注意力分段数，范围 1 至 64。设 32 可回到上一版限制。 |
| `LLAMA_QSA_PROFILE_EVERY` | `QSA_PROFILE_EVERY` | 0 | 每 N 次单 token 图执行采样一次。默认关闭，独立于 `LLAMA_QSA_LOG_EVERY`。 |
| `LLAMA_MOE_STATS_EVERY` | `MOE_STATS_EVERY` | 0 | 0 关闭。正数时记录每次路由，各阶段每新增至少 N 个 token 在微批结束后打印累计快照。阶段切换、服务端打印任务耗时和上下文释放时补报未打印的数据。 |
| `LLAMA_MOE_STATS_TOP` | `MOE_STATS_TOP` | 8 | `MoE hot` 最多列出多少位活跃专家，范围 1 到 1024。只控制打印长度。 |
| `LLAMA_MOE_STATS_FULL` | `MOE_STATS_FULL` | 0 | 1 额外输出每层全部 ID 的 `MoE counts`，供 `moe_stats.py` 分析。需同时启用 `EVERY`。 |
| `LLAMA_MOE_H2D_STREAM` | `MOE_H2D_STREAM` | 0 | 1 启用 Qwen4Exp 的 H2D 专家槽位池。GPU 层把当前选中的路由专家从锁页主存上传到 VRAM 后计算。 |
| `LLAMA_MOE_H2D_BUFFER_MIB` | `MOE_H2D_BUFFER_MIB` | 256 | 所有 GPU 层共享的 VRAM 专家槽位池，范围 16 到 4096 MiB。 |
| `GGML_CPU_MOE_DECODE` | `CPU_MOE_DECODE` | 0 | 实验性 CPU 单 token 专家调度。至少 16 个专家、选中数不超过 16、输出行数至少 64 时共享 64 行任务队列。此进程内其他满足条件的模型也会使用。 |
| `LLAMA_QSA_COMPACT_ROWS` | `COMPACT_ROWS` | 1 | 按查询组减少行列表的填充空间，保持检索预算。 |
| `LLAMA_QSA_INDEX_TYPE` | `INDEX_TYPE` | same | 索引跟随 K 精度，也可指定 `q4_0`、`q8_0` 或 `f16`。精度会影响内存和选块结果。 |
| `LLAMA_QSA_BLOCK_SIZE` | `BLOCK_SIZE` | 0 | 0 使用模型原生池化。64 或 128 改变检索粒度，需用长文细节问答验证质量。 |
| `LLAMA_QSA_TOP_BLOCKS` | `TOP_BLOCKS` | 0 | 自定义块长下，0 按模型预算计算块数。显式块数最少 3，最多为预算除以块长取整，含首块和最新完整块。 |
| `GGML_CUDA_QSA_PASCAL` | `PASCAL_ROWS` | 1 | GTX 1050 Ti 的行式 FA 快速路径要求头宽 256、K/V 同为 Q4_0 或同为 Q8_0 等条件。实际支持以设备探测为准。 |
| `GGML_CPU_QSA_DECODE`、`GGML_CPU_QSA_BATCH` | `QSA_DECODE`、`QSA_BATCH` | 1 | 分别启用单查询和批量 CPU 索引优化。`GGML_CPU_DISABLE_FUSION=1` 会覆盖这两项。 |
| `LLAMA_QSA_POOL_FAST` | `POOL_FAST` | 1 | 适用时跳过池化布局中多余的映射和填充操作。 |

**为什么示例用 16,640 行？** 若日志显示 `block=4 budget=2048`，8 个查询的最坏上界为 `8 * (2048 + 3)` 行，向上按 256 对齐后为 16,640。按 10 个 QSA 层、2 个 KV 头、头宽 256、Q4_0 K/V 估算，热槽约占 91.4 MiB。另计权重、索引、工作区、映射表和计算临时缓冲区。主存仍随上下文增长。可对照 8,192 或 32,768 行。

### 主存和显存如何分账

32 GiB DDR4 与 4 GiB 独显分别计量。Windows 共享 GPU 内存和 CUDA 锁页内存均使用主存。显存仍需要容纳 GPU 上的权重、KV 热槽和计算工作区。

**显存不足时如何放置**　保留 `-ngl 99 -ot ".ffn_.*_exps.=CPU" --moe-cache-fit -fit on`。单卡 CUDA 会测量模型、上下文、工作区和预留。若不足，程序在启动时降低 GPU 层数并重新测量主存开销。输出层和靠后的层优先保留在 GPU。显式张量覆盖规则不变。实际用量来自模型和设备，未写死各模块的 MB 估值。LoRA、驱动和其他进程需要额外余量。运行中不会迁移已经加载的模型层。

**锁页主存**　示例上限 16 GiB，可改为 18432 测试 18 GiB。额度按模型生效，多个上下文共享。显存未容纳的权重优先使用 CUDA 锁页主存。共享专家、注意力和 GDN 投影、路由门控、输出头等固定权重优先，其次为路由专家，独立输入嵌入最后。按完整张量放置，放不下时继续尝试较小的张量。直接加载时先分配权重，使用映射时先建立上下文再注册映射权重。回落到 CPU 的常驻 KV、索引和循环状态按整组缓冲区尝试锁页。余量不足或驱动拒绝时使用普通主存。

`LLAMA_GPU_PINNED_MIB` 是额度上限。可下沉的 KV 页仍可回收，`LLAMA_KV_PINNED_MIB` 单独控制 L2 和上传暂存。计算工作区、CUDA 驱动内部缓冲区与 LoRA 不计入该额度。锁页不会使 CPU 算子自动改为 GPU 算子，实际传输仍受 PCIe 限制。设置后重启服务。

**取消路由专家副本**　关闭 H2D 时，Qwen4Exp 不创建热门专家副本、不为它预热或借用计算区。启用 H2D 后，预填使用小型 VRAM 槽位池，并支持 `--moe-cache-cpu-share` 分流部分 miss 到 CPU。`LLAMA_MOE_CACHE_LORA_SPLIT` 已移除。正常推理仍可能临时传输张量。CPU 计算量和传输模式可能变化，请分别测预填和解码。

| 池 | 启动阶段 | 运行阶段 |
| --- | --- | --- |
| 主存 | `--moe-cache-fit` 使用本次测量的主机权重、常驻上下文、KV 工作集、工作区和预留决定加载模式。单独的草稿和 MTP 仍按完整上下文估算。 | 可用主存决定 L2 申请或释放、L3 的目标驻留量和 L4 下沉或回读。已经分配的缓冲区不会从实时空闲值再减一次。 |
| 每张独显 | 扣除该卡模型权重、上下文、计算缓冲区、有效显存预留和 64 MiB 余量。 | 分层开启时每 16 个微批检查一次 L1。多卡取最紧张设备允许的行数。显存紧张时收缩 L1，恢复到目标行数还需 128 MiB 回升余量。 |

`--moe-cache-fit` 默认显存预留为 1,024 MiB，分层默认下限为 512 MiB，合并后是 1,024 MiB。若显存还有空间，可单独对照 `--fit-target 768`。留意 GPU 驱动、LoRA 和其他进程的额外分配。运行中分层 KV 可动态调整。

**共享专家放在哪里**　`-ot ".ffn_.*_exps.=CPU"` 匹配路由专家。共享专家的四个张量为 `ffn_gate_inp_shexp`、`ffn_gate_shexp`、`ffn_up_shexp` 和 `ffn_down_shexp`。V12 默认在单卡 CUDA 拟合时优先放入独显，关闭优先放置后随各层分配。它们不占路由专家缓存的槽位。检查 `MoE shared` 日志，`gpu_layers=layers` 且 `layers` 大于 0 表示所有共享专家权重都在独显缓冲区。`host_layers` 包括 CUDA_Host，`mixed_layers` 表示同层分布在不同内存类型，`other_layers` 是其余设备或未知情况。该行只统计基础模型权重，无法证明每个算子的执行设备或 WDDM 页的实时物理驻留。

**测试范围**　[16 组锁页测试](pin-matrix.csv)使用 Apple M4 上的合成模型和模拟 CUDA 设备，覆盖 0、1、3、16 MiB 额度、主存不足、禁用锁页、注册或分配失败和常驻状态。两种加载方式各测 40,000 个输入 token 和 128 步解码，实际上下文容量 1,048,576。[逐轮记录](direct-regression.csv)中的每组 17,664 个采样 logits 与旧版逐字节一致。测试没有使用真实 35B 权重或 1050 Ti。

[旧版双池测量](budget-fit.csv)和[旧版双池回归](budget-regression.csv)保留用于历史对照，其中的 GPU 专家副本容量仅适用于旧代码。

### 排查专家权重锁页减少和传输变慢

先核对同一模型、上下文、微批次、GPU 层数和加载模式。Windows 任务管理器的共享 GPU 内存是 WDDM 的统计，显示的容量上限也可能恰好是系统内存的一半。CUDA 注册映射成功后，驱动可能在 GPU 首次使用时才使页面驻留。启动时和发出一次请求后都看一次日志。

```powershell
Get-ChildItem Env:GGML_CUDA_NO_PINNED,Env:GGML_CUDA_REGISTER_HOST -ErrorAction SilentlyContinue
Select-String -Path .\omen-v12.log -Pattern 'Memory budget|MoE shared|Qwen4 |MoE pin|--load-mode|CUDA_Host model|failed to allocate|failed to register|QSA pinned policy|QSA pinned:|QSA config:'
Select-String -Path .\omen-v12.log -Pattern 'stage=pin|stage=weights|QSA pinned total|QSA tier total|eval time' | Select-Object -Last 12
```

| 日志 | 如何判断 |
| --- | --- |
| `Memory budget: pool=RAM` 或 `pool=VRAM` | `stage=fit` 为拟合值，`slack_mib` 是留足余量后的差额。`stage=register` 的 `allowance_mib` 是本次最多可新增的注册量。`stage=loaded` 给出加载后的可用量和各类缓冲区大小。`paged_kv_mib` 记录虚拟容量，实际驻留看 `QSA tier total`。 |
| `MoE shared` | 看 `gpu_layers`、`host_layers`、`mixed_layers`、`gpu_mib` 和 `host_mib`。共享专家已在各池模型权重中统计。 |
| `MoE pin fit` | CUDA 自动适配的加载计划。`available_mib` 为可用物理内存，0 表示未知。`required_mib` 为尝试直接分配所需的估算总量。`host_buffers=0` 时检查 `GGML_CUDA_NO_PINNED`，`explicit_mode=1` 表示命令行已固定加载方式。 |
| `MoE pin: load_mode=...` | 按地址去重统计主存中的路由专家。`cuda_host_mib` 为实际分到 `CUDA_Host` 的权重，`registered_mib` 为本上下文成功原地注册的映射权重。二者相加后和 `host_experts_mib` 比较。`other_host_mib` 为剩余部分。它们不含 KV、工作区和其他模型权重。 |
| `stage=placement` | 显示普通层数上限、实际普通层数和优先放置目标。 |
| `stage=pin_chunks` | 每个 CUDA 权重上下文的申请次数、失败次数、实际锁页 MiB 和普通主存张量数。切块后重试成功仍会保留首次失败记录。总量看 `stage=weights`。 |
| `stage=weights` | `fixed_pinned_mib`、`routed_pinned_mib`、`input_pinned_mib` 分别统计已锁页的固定权重、路由专家和独立输入嵌入。 |
| `stage=state`、`stage=pin` | 前者记录各类常驻状态的锁页分配，后者记录新池的 `limit_mib` 上限和 `used_mib` 实际占用。 |
| `cache=0`、`replica_mib=0`、`borrowed_bytes=0` | 未创建路由专家缓存，未借用工作区。映射注册与此独立。 |
| `reason=budget`、`registration_failed_or_disabled` | 原地注册已到预算，或驱动拒绝注册、注册被禁用。查看邻近的 CUDA 日志。单卡 32 GiB 主存的旧策略映射上限约 12 GiB。新策略默认上限 18 GiB，另受可用内存、待分配工作集、预留和已有注册量约束。Windows 多卡还会按同后端设备数分摊注册上限。直接分配 `CUDA_Host` 走另一条路径，驱动仍可能让部分缓冲区回退到普通内存。 |
| `QSA pinned total` | 仅统计分层 K/V。默认 32 MiB，包含上传暂存区和 L2 行副本。`tier_off` 表示未开磁盘分层，`tier_unavailable` 表示没有可用的分层实例。此项为 0 仍可能有大量专家权重锁页。 |

**建议顺序**

1. 保持第 2 节的 `--moe-cache-fit`，先省略 `-lm` 和 `--no-host`。`GGML_CUDA_NO_PINNED=1` 禁止 CUDA 锁页。`GGML_CUDA_REGISTER_HOST=0` 禁止原地注册。清除意外设置后重启。只调高 `LLAMA_KV_PINNED_MIB` 会占用更多主存，无法把专家搬进锁页缓冲区。
2. 若主存足够，可在原命令加 `-lm dio` 单独对照。它在加载 GGUF 时使用直接 I/O，并尝试分配 CUDA 主机缓冲区。加载后这些专家由主存供给。`-lm none` 使用普通文件读取并尝试相同的缓冲区，文件缓存可能占用更多内存。`-lm mmap` 保持文件映射且跳过专家原地注册。手动模式绕过自动内存判断，内存紧张时先保持自动，留意可用内存、系统换页和 `QSA tier total` 的 `read_ms`。
3. 保持推理参数不变，依次试 `LLAMA_GPU_PINNED_MIB=0`、`8192`、`16384`，比较 `stage=pin`、系统可用主存、硬错误、预填和解码速度。若锁页加剧分页，降低上限。

**估算方法**　单流 Qwen4Exp 开启磁盘分层并使用行式 FA 时，旧逻辑将完整 K/V 计入常驻内存，可能导致 `--moe-cache-fit` 保留 `auto`。新逻辑只从加载估算中扣除可分页 K/V 超出工作集的部分。索引、其他上下文张量、权重和工作区仍计入，`--fit-print` 继续报告完整逻辑容量。工作集默认 1,024 MiB，既不提前分配，也不限制运行时驻留量。独立草稿或 MTP 上下文继续按全量估算。

按 1M、10 个 QSA 层、2 个 KV 头、头宽 256 和 Q4_0 计算，完整 K/V 是 5,760 MiB，可扣除 4,736 MiB。加载估算按 `max(4096, RAM_RESERVE_MIB) + MOE_GUARD_MIB + PINNED_MIB + 128` 预留，默认 4,768 MiB。实际运行时按未锁页映射量调整专家预留。分层 KV 每 16 个微批检查一次主存。`low_ram` 表示不足，`eligible` 表示可尝试分配，`active` 表示已分配，`release_low_ram` 表示低于预留要释放。全部申请失败后先使用普通内存，等待 256 个微批再试，连续失败时等待间隔翻倍，最长 4,096 个微批。设备不支持、显式关闭时跳过重试。此重试仅适用于 KV。

[13 组模拟加载决策](pin-fit.csv)采用 Apple M4 上的 CPU 模拟设备，40 层合成模型，10 个 QSA 层。只做容量测量，向适配函数提供 16,384 MiB 的模拟主机权重和指定的可用内存。可用内存为 25,000 MiB 时，加载估算从 27,895 MiB 降到 23,831 MiB，模式从 `auto` 变为 `dio`。这项测试未分配 16 GiB，无法预测 Windows 实际锁页量或吞吐。

[上一版锁页回归](pin-regression.csv)记录历史测试，旧版缓存命中与 CPU 分摊指标已停用。

### 1M 容量下的 QSA 索引

用 `Select-String -Path .\omen-v12.log -Pattern 'QSA index:'` 查看当前模型。按单路、10 个索引层、索引键宽 128 估算，`-ctk q4_0` 配合 `LLAMA_QSA_INDEX_TYPE=same` 时，索引张量和固定数组合计约 **1,492 MiB**。分级模式将它们放在主存，L3 软上限和磁盘下沉策略只管理完整 K/V 页。先看日志中的 `layers`、`head_size`、`type` 和 `cells`，再套用表中的数字。

| 索引类型 | 单层每位置字节 | 40,000 个位置对应的行容量 | 1,048,576 个位置的张量 | 加固定数组后 |
| --- | ---: | ---: | ---: | ---: |
| Q4_0 | 144 | 54.93 MiB | 1,440 MiB | 1,492 MiB |
| Q8_0 | 272 | 103.76 MiB | 2,720 MiB | 2,772 MiB |
| F16 | 512 | 195.31 MiB | 5,120 MiB | 5,172 MiB |

每个位置存一行 `原始键 | 池化键槽位`，共 256 个元素。每 32 个 Q4_0 元素含缩放系数占 18 字节，一行占 `256 / 32 * 18 = 144` 字节。索引只有一个键头，不随查询头数翻倍。张量字节数为 `layers * streams * cells * row_bytes`。启动时按容量分配，输入 40,000 个 token 仍预留整张 1M 索引。原生块长为 4 时，有 10,000 个完整块，10 层有效摘要约占 6.87 MiB，已包含在张量内。增大块长只减少参与评分的摘要数量，当前布局仍保留每个位置的槽位。

`tensor_mib` 统计索引张量，`cell_arrays_mib` 统计各层共享的位置、位移、扩展信息及序列位图，默认构建单路 1M 共 52 MiB。`mode=estimate` 表示模拟分配，`mode=allocated` 表示已建缓存。动态位置树、池化布局、临时工作区、热槽、权重和独立 MTP 上下文另计。两列之和不能直接当作进程驻留内存。按 10 层、2 个 KV 头、头宽 256 估算，完整 Q4_0 K/V 在 1M 下还有 5,760 MiB 的逻辑容量。

### V10 如何读写 SSD

- **写入**。借鉴 Kafka 的批量顺序追加。先选需要下沉的页，再把同一批首次下沉的页按内存地址排序，合成一段连续数据追加到临时文件。整批写成功后才登记页号和释放内存。已存在的脏页覆盖原位置，避免长期对话和回滚让文件无限追加。只读回温后再次淘汰可复用原磁盘副本。
- **按需读取**。QSA 继续在内存里给摘要打分并返回行号。GPU 和锁页缓存命中的行跳过前台磁盘读取。对仍然缺失的页去重，按文件槽位排序，只合并紧邻的区间，保持注意力列表和 LRU 的访问次序。单页定位还是 O(1)，对一批 M 个缺页排序需要 O(M log M)。前台合并只用于 QSA 行列表，后台限速预取和状态读写仍逐页进行。
- **Windows 并发**。普通批量读使用文件偏移、独立事件和 OVERLAPPED，同一组的不同区间可以并发。推理线程等本组完成后才使用数据，组内有失败也等待已提交请求结束。该并发深度不代表 SSD 硬件的实际队列深度。SATA SSD 建议对比 1、2 和 4，NVMe 可再试 8。若 MoE 也在读同一块盘，先降低并发和预取速率。
- **映射**。旧版本已使用匿名虚拟地址保存主存 KV。V10 另为临时文件提供只读窗口，Windows 使用 MapViewOfFile，POSIX 使用 mmap。窗口按需建立，写入前解除映射，避免扩展文件或重写旧页时继续使用旧视图。映射创建失败会改用普通文件读取。Windows MSVC 还处理映射页读入异常。POSIX 平台上的磁盘 I/O 故障可能触发 SIGBUS。大量写入、内存紧张或跨窗口随机访问时优先使用普通读取。
- **上传**。Windows 上的 GTX 1050 Ti 仍经主存和 PCIe 上传到显存。普通读和文件映射都可能命中系统文件缓存。映射仍需把数据复制到 KV 页，不能让该显卡直接读取 SSD。开启 CUDA 打包并获得锁页暂存区后，连续的普通内存数据也可经过锁页区上传。锁页分配失败会保留普通内存路径。

### 何时下沉，何时回迁

四层缓存都保留原生 QSA 的选块逻辑。写入以主存页为准，GPU 和锁页内存保存可重建的副本。首次运行建议保留上述默认预算和原生检索。测试时先确认日志有 `QSA tier`。

| 层级 | 存放内容 | 何时变化 |
| --- | --- | --- |
| L1 显存 | GPU 注意力使用的热行 | 启动时和每 16 个微批按显存余量调整。容量按 256 行对齐，过小时回退 CPU。 |
| L2 锁页内存 | 上传暂存区和独立的 K/V 行副本 | 在系统可用内存能覆盖有效预留、锁页预算和 128 MiB 余量时申请。低于有效预留会释放。分配失败可用普通内存继续推理。 |
| L3 普通内存 | 可分页 K/V 主存储 | 按写入提交内存。每 16 个微批检查可用量，优先保留近期访问页和当前写入页。QSA 索引始终留在内存。 |
| L4 本地临时文件 | 已写出的页 | 内存不足或超过 L3 软上限时才下沉。显存不足本身不会写盘。写出成功后释放内存，Windows 使用 `MEM_DECOMMIT`。 |

**预留怎么算。** 有效主存预留等于 `RAM_RESERVE_MIB` 加上实际生效的 `extra_ram_guard`。例如，基础预留 4096 MiB、未锁页映射专家至少 512 MiB、专家预留上限 512 MiB 时，有效预留为 4608 MiB。若当前可用内存为 4008 MiB，目标是释放约 600 MiB，受可回收量、软上限、工作集和页对齐影响。预留值只用于决策，程序不会提前占用这部分内存。L3 软上限不含锁页、索引、权重、循环状态、系统文件缓存和工作区。

**回迁顺序。** L1 未命中先查 L2，再查 L3，缺页时从 L4 批量读取，推理线程等待所需数据到齐。L2 按相邻 256 行统计近期访问，竞争同一位置时优先保留高频行。CPU 回退直接使用 L3，按需取回缺页。首次下沉后才启动后台线程。可用内存高于有效预留至少 128 MiB 且 L3 有空间时，后台按热度和最近访问顺序从 L4 回迁到 L3，无需等下一条请求。推理中只预取重复访问的页，默认最高约 8 MiB/s。微批结束且空闲约 250 ms 后允许回读其他页，默认最高约 32 MiB/s。每轮间隔约 50 ms，最多回读 8 MiB。检测到 MoE 直接读取专家时暂停预取。这只能协调已接入的直接读取路径，无法拦截所有系统分页。

**显存恢复。** 显存能容纳目标容量、显存预留及额外 128 MiB 后，推理线程在后续微批边界扩容。优先使用 L2，再用已驻留 L3 的最近检索行，每层最多预填扩容后容量的四分之一且不超过 2048 行。预填不读盘。完全空闲时只有 L4 到 L3 主动运行。L2 和 L1 的填充依赖后续推理。重建热槽会同步后端并重置该层的热槽统计。

**文件与回退。** 临时文件包含未加密的 KV，请使用受限的本地 SSD 目录。每个微批结束最多新写 8 MiB，已有有效副本的页可以直接回收。前台仍要等待所需的文件读取和下沉写入完成。写失败时停止下沉并保留 RAM 数据，预取失败会停止后台读取，按需读失败则本次推理报错。清空整个上下文或释放实例时删除文件，单独移除序列不会立即缩小文件。将 `LLAMA_KV_DISK_BATCH_KIB` 和 `LLAMA_KV_DISK_MMAP` 同时设为 0 可退回逐页读写。设置 `LLAMA_KV_DISK_ENABLE=0` 并保留热槽可恢复 V7 双层策略。

### 看日志判断优化是否生效

- `QSA disk I/O` 中 `read_pages` 是前台读取的逻辑页数，`read_runs` 是合并后的区间数，包含映射访问。`write_pages`、`write_calls` 分别记录写页数和逻辑写调用数。`append_pages`、`append_calls` 只统计首次追加。比较稳定区间内的增量，`1 - Δread_runs / Δread_pages` 表示读区间减少比例。分母为 0 时没有前台文件读取样本。
- `mmap_bytes` 为实际通过映射复制的字节，已计入 `read_bytes`。`mmap_views` 为建立视图次数，`mmap_fallbacks` 为切回普通读的次数。`queue_peak` 记录普通文件读的一组最大区间数。`load_ms` 统计行列表查页和恢复耗时，含排序、提交主存页、等待读取和复制，不含 QSA 评分与 CUDA 上传。`read_ms` 与 `load_ms` 有重叠。上传量看 `copied_bytes`，其中 `pinned_upload_bytes` 是以设备锁页缓冲区为来源的 K/V 字节，不含槽号和扩容预填。
- `QSA tier total` 中 `ram_free`、`vram_free` 是采样余量，`budget` 是 L3 目标，`resident` 是驻留逻辑页，`cold` 是不在 L3 的文件页，`file` 还包括已有磁盘副本的驻留页，均以 MiB 计。预留很长上下文但实际输入较短时，`cold=0` 很正常。`blocked=1` 表示无法继续下沉。
- `read_bytes/write_bytes`、`read_ms/write_ms` 记录前台文件请求量和耗时。`QSA prefetch` 中 `prefetch_bytes`、`promoted_bytes` 和 `prefetch_ms` 分别记录后台成功读出的字节、实际回迁的字节和读取耗时。比较总读取量要累加前台和后台，操作系统的文件缓存可能满足请求。
- `useful_pages` 记录预取后被按需访问的页，`unused_pages` 记录使用前就被淘汰或覆盖的页，`discarded_pages` 记录读完未提交的页，`moe_pauses` 记录为专家直接读取让路的次数。`error=1` 表示预取停用。若未使用页持续增长，可先减半预取速率或设为 0。
- `QSA pinned total` 给出锁页占用 `pinned_bytes`、L2 命中 `l2_hits`、写入 `l2_fills` 和扩容预填 `seeded_rows`。L2 命中省去 L3 查找，仍需向显存上传。锁页区重建时相应计数重新开始。只在缓存容量稳定的时间段内比较增量。

## 5. 用同一模型和 LoRA 做对照

停止现有服务，在保留 `$model` 和 `$lora` 的窗口运行 [compare.cmake](compare.cmake)。脚本依次启动 `llama-completion`，固定采样种子、模型、LoRA、K/V 精度和文本。每个配置都在新进程中实际预填 40,000 个合成 token，再生成 64 个 token。按 30 token/s 匀速估算，一轮预填约 22 分 13 秒。长上下文下速度可能继续变化。默认只测一轮 `tier_v10`。

```powershell
cmake "-DMODEL=$model" "-DLORA=$lora" `
  -DPROFILES=tier_v10 "-DKV_DISK_PATH=$env:LLAMA_KV_DISK_PATH" `
  -DKV_DISK_BATCH_KIB=256 -DKV_DISK_QUEUE_DEPTH=4 -DKV_DISK_CACHE_MIB=0 `
  -DCTX=1048576 -DDEPTH=40000 -DLAYERS=99 -DTHREADS=4 -DBATCH=128 -DUBATCH=32 `
  -DKV_HOT_ROWS=16640 -DGENERATE=64 -DQSA_LOG_EVERY=32 `
  -P omen4/compare.cmake
```

| 配置 | 观察目标 |
| --- | --- |
| `tier_v12`、`tier_v12_40k` | 分别对应 `tier_v11`、`tier_v11_40k` 的热行设置，启用可配置的 CUDA 优先放置。 |
| `tier_v11_legacy` | 关闭磁盘层，使用 V10 的预留容量上界和 32 段限制。锁页和 CPU 专家开关与其他 V11 档保持一致。 |
| `tier_v11` | 关闭磁盘层，测试新上界和分段限制，默认 16,640 个热槽。大批量长历史可能产生大量零散上传。 |
| `tier_v11_pack` | 在 `tier_v11` 基础上打开打包，检查 `pack=1` 和 `scatters`。 |
| `tier_v11_40k` | 关闭磁盘层和打包，每个设备 QSA 层指定 40,960 个热槽。 |
| `tier_off` | 关闭热缓存，保留同样的批次。 |
| `tier_v6` | 打开热缓存，关闭分段和打包。 |
| `tier` | 打开分段，单独看容量回退和吞吐变化。 |
| `tier_disk` | 保留 V8 按需分页策略，三个 V9 参数都设为 0。 |
| `tier_prefetch` | 启用后台回迁和专家预留，锁页预算设为 0。 |
| `tier_v9` | V9 逐页读写，启用后台预取、专家预留和锁页缓存。 |
| `tier_v10` | 加入顺序写、按槽位合并读和 Windows 并发读取。 |
| `tier_v10_legacy_budget` | 关闭双池管理，保留上一版分层、锁页及磁盘策略。 |
| `tier_v10_fullfit` | 分层和 KV 预算不变，仅恢复按完整 K/V 容量选择专家加载模式。 |
| `tier_v10_dio` | 显式使用 `-lm dio`。先确认主存充足。 |
| `tier_v10_mmap` | 在 V10 基础上改用只读文件映射，保持 CUDA 打包关闭。 |
| `tier_v10_pack` | 在 V10 普通文件读取基础上启用 CUDA 打包。 |
| `tier_pack` | 同时打开分段和 CUDA 打包，检查 `scatters` 及吞吐变化。 |

用 `"-DPROFILES=tier_v10_legacy_budget;tier_v10"` 对照新旧预算。`cache.csv` 记录主存、第一张独显和共享专家数据，多卡明细在日志里。`-DGPU_PINNED_MIB=16384` 可将新策略上限降至 16 GiB。

对比锁页策略可将上面的配置换成 `"-DPROFILES=tier_v10_fullfit;tier_v10"`。查看 `cache.csv` 中的 `load_mode`、`cuda_host_mib`、`registered_mib`、`pool_used_mib`，再看 `rates.csv`。若两次加载模式和锁页量都相同，这个对照无法测出锁页收益。

日常建议 `KV_DISK_CACHE_MIB=0`。若 `read_pages=0`，本次没有测到前台缺页。只为验证磁盘路径，可在同一条对照命令中指定 `-DKV_DISK_CACHE_MIB=32 -DKV_PINNED_MIB=0 -DKV_PREFETCH_MIB_S=0`，先隔离文件读写，再恢复自动内存预算和锁页缓存测试整机速度。对照脚本按配置名称覆盖映射和打包开关。测速前暂停正在运行的服务，反向再跑一轮，避免把系统缓存或温度变化误认为优化收益。

- `CTX` 是容量，`DEPTH` 是实际合成输入数，含模型自动添加的起始 token。`RECORDS` 默认 260，仅决定种子文本的记录数。程序将种子分词后按 token 循环补齐或截取，起始 token 仅保留一次。重复文本适合验证长度和内存，缓存命中率可能偏高。用 `"-DPROMPT=D:/docs/sample.txt"` 回放真实文件时保留原始长度。显式指定 `-DDEPTH=0` 可按原始记录数测试。
- `GENERATE` 默认 64，至少 3。预填阶段给出首个生成 token 的 logits，默认解码计时有 63 次。`-c 510000` 可容纳默认输入。`short` 的 32K 容量放不下。小容量排查可显式用 `-DCTX=32768 -DDEPTH=8192`。不要将该结果作为 40,000 输入的测试成绩。
- 可用 `"-DPROFILES=tier_v9;tier_v10;tier_v10_mmap;tier_v10_pack"` 跑四轮。默认 `BLOCK_SIZE=0` 使用原生池化。`-DBLOCK_SIZE=128` 会改变检索粒度，需另行验证召回。`INDEX_TYPE` 默认 `same`，可改为 `q4_0`、`q8_0` 或 `f16`。`BIN_DIR` 可指定其他编译目录。热缓存测试在 `KV_HOT_ROWS=0` 时采用 16,640 行。
- 结果在 `build-omen4-results/compare-*/`。默认合成测试同时检查 `Synthetic prefill complete` 和 `prompt eval time`。实际输入数不符时，该轮不会写入成功记录。核对 `rates.csv` 的 `prompt_tokens` 及 `cache.csv` 的 `index_layers`、`index_tensor_mib`、`index_cell_arrays_mib`。缓存计数来自最近一次采样。空字段表示缺少样本。
- [本地长度验证](qsa-732768.csv) 使用 Apple M4 的 CPU、合成 Qwen4Exp MoE 小模型，单层索引宽 128。对照脚本加载合成注意力 LoRA，自动检查脚本不加载 LoRA。10 层内存表另用 40 层的合成模型做了模拟分配核对。未使用真实 35B 权重或 GTX 1050 Ti，不能据此推算目标机速度和文档召回率。
- 记录中的 `prefill_tokens` 是模型已处理的输入数。`first_decode_visible=732769` 包含第一个生成 token。表中 `active_hot_rows=17408` 的一轮使用 CPU 镜像，块长 128 时按 `8 * (2048 + 127)` 向上对齐。其余轮次没有启用热槽。分层测试将两项预留设为 0 以隔离输入长度检查，未触发 SSD 读取。日常服务仍建议保留第 2 节的内存和显存预留。原生 4-token 块在首步解码中选择了 183,192 个块中的 512 个，加上尾部 1 个位置，共 2,049 行。日志中的 99.72% 是相对可见历史的逻辑跳过比例，不能直接换算为速度提升或召回率。

### 可重复的分层检查

完成编译后可运行 `cmake "-DMODEL=$model" -P omen4/test-tier.cmake`。它调用 CPU 版 `qsa_hot` 用例，检查无压力、强制落盘、目录不可写三种情况。要求模型支持 64 行池化和至少三个块，编译输出目录需可写。测试内的高预留值仅用于制造压力。

### V10 磁盘路径对照

[三轮原始数据](kv-io-v10.csv)来自 macOS Apple M4 的 x86_64 Release 构建，两个 CPU 后端模拟 GPU 放置。合成 Qwen4Exp MoE 模型有一个 QSA 层，使用 Q4_0 K/V、16,640 热槽、4 MiB 普通内存软上限，关闭锁页、预取和打包以单独测量存储路径。每次预留 1,048,576 个位置，使用固定随机种子 123 输入 32,768 个 token，微批 32，随后执行 256 次单 token 解码。每 32 个微批采样，最后一次为 `last_visible=32993`。更换三种测试顺序，表中耗时取三轮最后一次累计值的中位数。

| 配置 | 前台读区间数 | 写调用数 | 查页及恢复 load_ms | 写入 write_ms |
| --- | ---: | ---: | ---: | ---: |
| 逐页 | 223,687 | 1,158 | 940.19 | 10.18 |
| 256 KiB 合批 | 90,927 | 270 | 860.58 | 8.30 |
| 合批加只读映射 | 90,927 | 270 | 878.65 | 36.24 |

三种方式每次均读入 1,832,443,904 字节，写出 9,486,336 字节。合批减少了 59.35% 的读区间和 76.68% 的写调用。查页及恢复耗时中位数下降约 8.5%，单轮结果有波动。映射每次建立 226 个视图，写入前需要解除映射。全部九次运行中每次采集的 163,840 个 logits 均与 V9 逐字节相同。测试使用本地临时文件，可能命中系统缓存。这里的读区间数不能当作 SSD 物理请求数，耗时也不能直接折算为生成速度。Windows 的 OVERLAPPED 队列、Pascal CUDA 和真实 35B 权重仍需目标机器验证。

### V9 本地压测结果

[测试数据](kvmem-v9.csv)使用 Apple M4 上的双 CPU 后端模拟 GPU 放置、锁页分配和打包调度。合成 Qwen4Exp MoE 小模型有一个 QSA 层，使用 Q4_0 K/V、原生选块和 16,640 行热槽。预留 1,048,576 个位置，实际输入 32,768 个 token，随后执行 256 步单 token 解码。刻意将 L3 限制在 4 MiB，隔离 L2 预算的影响。最后一个采样点为 `last_visible=32993`，各档后台预取均为 0 字节。

| L2 预算 | L3 固定 4 MiB 的前台读取量 | 相比仅 4 MiB L3 减少 | 将同样总预算全部给 L3 的读取量 |
| --- | ---: | ---: | ---: |
| 关闭 | 1747.55 MiB | 基线 | 1747.55 MiB |
| 1 MiB | 1241.66 MiB | 28.95% | 1197.76 MiB |
| 2 MiB | 773.36 MiB | 55.75% | 730.77 MiB |
| 3 MiB | 388.50 MiB | 77.77% | 377.93 MiB |
| 6 MiB | 0 MiB | 100% | 0 MiB |

**相同总预算下，普通内存在本次测试中读盘更少。** 5、6、7 MiB 三档中，划给 L2 后的前台逻辑读取量高了 2.8% 至 5.8%。固定 L3 后看到的下降包含了额外内存带来的收益。模拟后端无法测量锁页对真实 PCIe 上传的影响。建议先保留 `LLAMA_KV_DISK_CACHE_MIB=0`，比较 `tier_prefetch` 与 `tier_v9` 的实机速度。锁页没有带来吞吐收益时，把 `LLAMA_KV_PINNED_MIB` 设为 0，仍可使用主动回迁。

6 MiB 档加上 4 MiB 的 L3 已能覆盖这个约 9.06 MiB 的小样本。每组 163,840 个输出 logits 与 V8 逐字节一致。模拟显存热槽从 512 行降至 256 行、再降到 0 并恢复至 512 行时，锁页成功和失败两种情况下都预填了 128 行。后台回迁另由 `test-kv-tier` 验证。这里测量的是逻辑文件读取量，不能据此推算 SSD 物理读写量、真实 35B 的吞吐或 1M 长文召回率。实机请同时比较 `rates.csv` 和 `cache.csv`，避免用锁页内存挤占专家工作集。

## 6. 自动检查和 MTP

```powershell
cmake -DINDEX_ONLY=ON -P omen4/check.cmake
cmake "-DMODEL=$model" -DBIN_DIR=build-cuda/bin/Release -DLAYERS=5 `
  -DKV_HOT_ROWS=16640 -DKV_HOT_SPLIT=ON -DKV_HOT_PACK=OFF `
  -DCTX=1048576 -DDEPTH=40000 -DTHREADS=4 -P omen4/check.cmake
```

第一条无需模型，检查 CPU 索引。第二条做算子检查、内存估算和模型解码测试。它会在结果目录写入 `settings.txt`，成功时还会生成 `server.ps1`。该脚本用 `-c 1048576 -d 40000 -p 0 -n 128 -r 1` 实际预填后测解码，检查序列末尾位置和 JSON 中的 `n_depth`。服务上下文也取 `CTX`，未加载 Repair LoRA。带 LoRA 的正式服务请用第 2 节命令。

| 脚本设置 | 作用 |
| --- | --- |
| `OPTIMIZE=OFF` | 关闭脚本管理的可选优化，保留指定的精度、放置和批次。 |
| `CPU_ONLY=ON`、`INDEX_ONLY=ON` | 前者用 CPU 测模型，后者只测索引。CPU 镜像不能测出 PCIe 或 CUDA 性能。 |
| `KV_TYPE`、`BATCH`、`UBATCH`、`THREADS` | 默认 `q4_0`、128、32 和按主机核数选择的线程数。 |
| `LAYERS`、`CPU_MOE_LAYERS` | 指定要比较的 GPU 层数，以及前多少层路由专家保留在 CPU。后者默认 40。多组可用 `"-DLAYERS=0;1;5"`。 |
| `CTX`、`DEPTH` | 默认容量 1,048,576，预填 40,000 个合成 token，随后解码 128 个。只测索引时使用独立的 1M 规模算子测试。 |
| `SPEC_TYPE`、`DRAFT_TOKENS` | 仅影响生成的服务命令。默认 `none` 和 3，可选 `draft-mtp` 或 `ngram-simple`。草稿长度需小于 `UBATCH`。 |

MTP 需要兼容的权重。`SPEC_TYPE=draft-mtp` 选择已有的推测解码路径，`DRAFT_TOKENS` 设置每轮草稿上限。直接启动时对应 `--spec-type draft-mtp --spec-draft-n-max 3`。检查脚本的测速和内存估算都不含推测解码，建议单独测量额外显存和接受率。

## 7. 读日志和排查低速

- **GPU 占了显存但利用率低**　看 `QSA config` 的 `moe_cache`、`row_lists` 和 `QSA sample` 中的 `FA`、`rows`、`index`、`MM_ID`。分子表示分配到 GPU 的图节点数，分母表示总数。分段后一个注意力层可有多个节点。有 GPU 行式节点时，`list_slots` 和 `max_chunk_queries` 只取这些节点的最大值，`host_list_slots` 单列 CPU 节点。没有 GPU 行式节点时按 CPU 列表判断。`bound` 是本批不同物理行的保守上限。分级下索引留在 CPU。可另开窗口运行 `nvidia-smi -l 1`，同时观察 Windows 任务管理器的 CUDA 引擎、共享显存和系统分页。
- **查检索量**　`logical_selected` 表示采样微批次最后一次查询按预算选中的逻辑行数，`skipped` 表示相对可见历史跳过的比例。`QSA hot total` 的 `hits`、`misses` 表示物理查找次数。回答准确率还需用已知答案验证。
- **查回退**　`hot=off` 表示未开启热槽。`cpu_over_capacity` 表示列表超过容量或拆分上限，可增大热槽或减小 `-ub`。`no_row_list` 时先检查 FA、K/V 类型和 CUDA 架构。`fits` 仅说明容量足够，再核对 `rows` 和 `misses`。
- **查传输**　对稳定解码区间取两次累计值的差，`(Δcopied_bytes + Δslot_bytes) / 生成 token 数` 得到每 token 的热缓存上传量。`copies` 是上传调用数，`scatters` 是打包分发次数。`plan_submit_ms` 和 `wait_ms` 是主机端规划提交和等待时间。短提示或连续目标区间可能没有分发操作。
- **查专家**　看 `MoE shared`、`MoE pin`、`stage=weights` 和 `stage=pin`，再结合 `MM_ID` 节点放置和吞吐判断瓶颈。
- **显存或内存不足**　先回到 `-c 32768 -ub 16`，检查是否有其他服务占显存，再逐步增加上下文。保留热缓存时可降低 `LLAMA_QSA_HOT_ROWS`，留意是否出现容量回退。若只有打包路径异常，设 `LLAMA_QSA_HOT_PACK=0` 即可单独关闭。

[本地 V7 数据](kvmem-v7.csv) 使用合成模型、双 CPU 后端和主机上的分发逻辑模拟。预留 1,048,576 个位置，实际输入 32,768 个 token，再执行 256 次单 token 解码。16,640 热槽的预填充容量回退从 905 批降到 0。V7 打包使上传调用从 2,173,664 次降至 5,207 次。上述数字只描述测试样本的调度和传输。Windows CUDA、真实 35B 模型和 Repair LoRA 的吞吐需要实机测量。另见[英文说明](README.md)和 [KVMem 方案对照](kvmem-analysis.md)。
