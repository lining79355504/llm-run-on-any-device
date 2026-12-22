# 暗影精灵 4 运行 Qwen4 的 Windows 指南

适用配置为 Windows x64、支持 AVX2 的 CPU、32 GB DDR4 和 GTX 1050 Ti 4 GB。示例使用 Qwen4-35B-A3B IQ4_XS 分片、Repair LoRA、Q4_0 K/V、单路服务。先确认启动日志中出现 `arch=qwen4exp` 和 `row_lists=on`。仅凭模型文件名无法判断它是否带有 QSA。

**先跑通，再比较。** 首次启动用 32,768 上下文，确认模型、LoRA 和 GPU 都正常后再试 510,000。原生 QSA 保留完整历史的候选范围。V7 可以让主机保存全量 KV 和索引，GPU 只缓存近期访问的部分行。目标机器上的 1M 实际输入与 20 token/s 仍待验证。

## 1. 编译和更新

安装 Git、CMake 3.21 或更新版本、Visual Studio 2022 的“使用 C++ 的桌面开发”工作负载、Windows SDK 和 NVIDIA 驱动。安装带 Visual Studio 集成且支持 `sm_61` 的 CUDA Toolkit 12.x。CUDA 13 已移除 Pascal 的离线编译支持。`nvidia-smi` 显示的驱动兼容版本和 `nvcc` 版本可能不同。

在 PowerShell 中执行以下命令。已有克隆时进入仓库执行 `git pull --ff-only origin master` 即可。当前分支已包含 V7，无需另打补丁。

```powershell
git clone --branch master https://github.com/lining79355504/llm-run-on-any-device.git
Set-Location llm-run-on-any-device
cmake --version
nvcc --version
nvidia-smi

cmake -S . -B build-cuda -G "Visual Studio 17 2022" -A x64 `
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 `
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON `
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON `
  -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build build-cuda --config Release --parallel 3 `
  --target llama-server llama-completion llama-bench llama-fit-params test-backend-ops
& '.\build-cuda\bin\Release\llama-server.exe' --list-devices
```

最后一条应列出 CUDA 设备。`61` 对应 GTX 1050 Ti 的计算能力 6.1，`--parallel 3` 控制编译并发。此配置面向本地 HTTP API，关闭了 UI 编译和 OpenSSL。每次升级都要一起更新 exe 和同目录的 DLL。更换工具链后若缓存冲突，换一个构建目录，并同步修改后续命令中的路径。

## 2. 配置并启动

在同一个 PowerShell 窗口内设置路径。两个 GGUF 分片都放在模型目录中，程序从第一个分片读取其余分片。下面假设模型放在仓库的上一级目录。

```powershell
$model = '..\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf'
$lora = '..\Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf'
$server = '.\build-cuda\bin\Release\llama-server.exe'
$ctx = 32768

Remove-Item Env:LLAMA_KV_ROWS_DISABLE -ErrorAction SilentlyContinue
$env:GGML_CUDA_QSA_PASCAL = '1'
$env:LLAMA_QSA_BLOCK_SIZE = '0'
$env:LLAMA_QSA_TOP_BLOCKS = '0'
$env:LLAMA_QSA_INDEX_TYPE = 'same'
$env:LLAMA_QSA_COMPACT_ROWS = '1'
$env:LLAMA_QSA_HOT_ROWS = '16640'
$env:LLAMA_QSA_HOT_SPLIT = '1'
$env:LLAMA_QSA_HOT_PACK = '0'
$env:LLAMA_QSA_LOG_EVERY = '16'
$env:LLAMA_MOE_CACHE_LORA_SPLIT = '1'

& $server -m $model --lora $lora -ctk q4_0 -ctv q4_0 -fa on `
  -ngl 99 -ot '.ffn_.*_exps.=CPU' --moe-cache-fit --moe-cache-cpu-share 0.4 `
  -t 4 -c $ctx -b 128 -ub 32 -np 1 --host 127.0.0.1 --port 11435 `
  --samplers 'top_k;top_p;min_p;temperature;dry;typ_p;xtc' -lv 4 2>&1 |
  Tee-Object -FilePath .\omen-v7.log
```

另开一个 PowerShell 窗口，确认 `/health` 返回正常，再发送一个短请求。

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:11435/health'
$body = @{ prompt = 'List three prime numbers.'; n_predict = 32; temperature = 0; cache_prompt = $false } | ConvertTo-Json
$result = Invoke-RestMethod -Uri 'http://127.0.0.1:11435/completion' -Method Post -ContentType 'application/json' -Body $body
$result.content
$result.timings
```

用 Ctrl+C 停止服务。把 `$ctx` 改为 `510000`，重新执行 `& $server` 开头的整条命令。调整环境变量后也要重启。需要局域网访问时可改为 `--host 0.0.0.0`，同时设置访问控制并限制防火墙的来源地址。示例默认只监听本机。

## 3. 启动参数怎么选

| 参数 | 示例 | 含义和调整方法 |
| --- | --- | --- |
| `-m`、`--lora` | 首分片、Repair LoRA | 加载主模型和适配器。比较缓存配置时使用相同文件。 |
| `-c`、`-np` | `510000`、`1` | 上下文容量和并行槽位。实际历史长度看 `last_visible`。提高容量会增加 KV、索引及工作区需求。 |
| `-ctk`、`-ctv`、`-fa` | `q4_0`、`q4_0`、`on` | 分别设置 K、V 精度和 Flash Attention。量化 V 需要开启 FA。模型权重仍为 IQ4_XS。 |
| `-ngl`、`-ot` | `99`、`.ffn_.*_exps.=CPU` | 尽量把层放到 GPU，同时将匹配的路由专家权重放在 CPU。实际分配看启动日志。 |
| `--moe-cache-fit` | 开启 | 按可用内存和 CPU 情况为没有显式指定的参数选择专家预算、加载模式、批次和线程等。 |
| `--moe-cache-mib` | 可先省略 | GPU 专家缓存预算，单位 MiB。显存有余量时可指定 `256` 做固定预算对照。要禁用缓存，去掉自动适配并设置 `--moe-cache-mib 0 --moe-cache-cpu-share 0`。 |
| `--moe-cache-cpu-share` | `0.4` | 缓存填满后，符合条件的未命中专家中约 40% 由 CPU 计算。可与 `0` 对比。该数值不控制 GPU 利用率。 |
| `-t`、`-b`、`-ub` | `4`、`128`、`32` | CPU 生成线程、逻辑批次上限、物理微批次上限。保持 `1 <= ub <= b`。显存不足时先试 `-ub 16`。 |
| `--host`、`--port` | `127.0.0.1`、`11435` | HTTP 服务监听地址和端口。 |
| `--samplers` | 见启动命令 | 按指定顺序采样。在 PowerShell 中用引号包住整个列表。 |
| `-lv` | `4` | 显示详细加载和运行日志。`Tee-Object` 同时保存输出。 |

## 4. 优化开关

直接运行 `llama-server.exe` 时，在启动前设置环境变量。使用 [check.cmake](check.cmake) 时修改 [settings.cmake](settings.cmake)，或在 `-P` 之前加 `-D名称=值` 覆盖配置。布尔开关在环境变量中用 `0/1`，在脚本中也可以用 `OFF/ON`。修改 CMake 设置文件不会自动改变已运行的服务。

| 环境变量 | 脚本设置 | 默认值 | 调整依据 |
| --- | --- | --- | --- |
| `LLAMA_QSA_HOT_ROWS` | `KV_HOT_ROWS` | 0 | 0 沿用普通 KV 放置。正数须为 256 的倍数，每个分配到设备的 QSA 层单独使用这份行数。分级需要 FA、KV 卸载和单一 KV 流。 |
| `LLAMA_QSA_HOT_SPLIT` | `KV_HOT_SPLIT` | 1 | 启用热缓存后按容量拆分注意力，保留 FFN 微批次。单列表装不下或需要超过 32 段时回退 CPU。设 0 恢复 V6 的整批容量检查。 |
| `LLAMA_QSA_HOT_PACK` | `KV_HOT_PACK` | 0 | 实验功能。设 1 在支持的 CUDA 后端打包零散缺失行，每行附加 4 字节槽号，每设备共享 4 MiB 暂存。连续目标区间仍直接复制。 |
| `LLAMA_QSA_LOG_EVERY` | `QSA_LOG_EVERY` | 32 | 每 N 个微批次采样，单 token 和多 token 切换时也采样。1 适合排查，0 关闭周期采样及分段计时。 |
| `LLAMA_QSA_COMPACT_ROWS` | `COMPACT_ROWS` | 1 | 按查询组减少行列表的填充空间，保持检索预算。 |
| `LLAMA_QSA_INDEX_TYPE` | `INDEX_TYPE` | same | 索引跟随 K 精度，也可指定 `q4_0`、`q8_0` 或 `f16`。精度会影响内存和选块结果。 |
| `LLAMA_QSA_BLOCK_SIZE` | `BLOCK_SIZE` | 0 | 0 使用模型原生池化。64 或 128 改变检索粒度，需用长文细节问答验证质量。 |
| `LLAMA_QSA_TOP_BLOCKS` | `TOP_BLOCKS` | 0 | 自定义块长下，0 按模型预算计算块数。显式块数最少 3，最多为预算除以块长取整，含首块和最新完整块。 |
| `LLAMA_MOE_CACHE_LORA_SPLIT` | `MOE_LORA_SPLIT` | 1 | 允许未被 LoRA 修改路由专家的层拆分计算。修改过的层保留原路径。 |
| `GGML_CUDA_QSA_PASCAL` | `PASCAL_ROWS` | 1 | GTX 1050 Ti 的行式 FA 快速路径要求头宽 256、K/V 同为 Q4_0 或同为 Q8_0 等条件。实际支持以设备探测为准。 |
| `GGML_CPU_QSA_DECODE`、`GGML_CPU_QSA_BATCH` | `QSA_DECODE`、`QSA_BATCH` | 1 | 分别启用单查询和批量 CPU 索引优化。`GGML_CPU_DISABLE_FUSION=1` 会覆盖这两项。 |
| `LLAMA_QSA_POOL_FAST` | `POOL_FAST` | 1 | 适用时跳过池化布局中多余的映射和填充操作。 |

**为什么示例用 16,640 行？** 若日志显示 `block=4 budget=2048`，8 个查询的最坏上界为 `8 * (2048 + 3)` 行，向上按 256 对齐后为 16,640。按 10 个 QSA 层、2 个 KV 头、头宽 256、Q4_0 K/V 估算，热槽约占 91.4 MiB。另计权重、索引、工作区、映射表和专家缓存。主存仍随上下文增长。可对照 8,192 或 32,768 行。

## 5. 用同一模型和 LoRA 做对照

停止现有服务，在保留 `$model` 和 `$lora` 的窗口运行 [compare.cmake](compare.cmake)。脚本依次启动 `llama-completion`，固定采样种子、模型、LoRA、K/V 精度和文本。先用短输入检查流程，再用超过热槽数的提示观察替换。

```powershell
cmake "-DMODEL=$model" "-DLORA=$lora" `
  "-DPROFILES=tier_off;tier_v6;tier;tier_pack" `
  -DCTX=510000 -DLAYERS=99 -DTHREADS=4 -DBATCH=128 -DUBATCH=32 `
  -DKV_HOT_ROWS=16640 -DRECORDS=2600 -DGENERATE=64 -DQSA_LOG_EVERY=1 `
  -P omen4/compare.cmake
```

| 配置 | 观察目标 |
| --- | --- |
| `tier_off` | 关闭热缓存，保留同样的批次。 |
| `tier_v6` | 打开热缓存，关闭分段和打包。 |
| `tier` | 打开分段，单独看容量回退和吞吐变化。 |
| `tier_pack` | 同时打开分段和 CUDA 打包，检查 `scatters` 及吞吐变化。 |

脚本默认生成 260 条记录。`RECORDS` 表示记录条数，实际 token 数看 `rates.csv`。也可传 `"-DPROMPT=D:/docs/sample.txt"` 使用自己的长文本。`GENERATE` 默认 64，至少 3。`BIN_DIR` 可指定其他编译目录。对照脚本强制使用原生池化，按配置名切换分段和打包。热缓存测试在 `KV_HOT_ROWS=0` 时采用 16,640 行。若需对比原始参数、CPU 未命中占比和短上下文，可指定 `"-DPROFILES=current;share0;short"`。默认 `previous;current;share0;short` 中 `previous` 关闭紧凑列表和 LoRA 拆分。

结果在 `build-omen4-results/compare-*/`。`rates.csv` 记录预填充和解码速度，`cache.csv` 记录样本数、容量回退样本数和最后一次采到的累计计数。空字段表示没有对应样本。重复测试时交换顺序，记录实际专家缓存大小、GPU 温度和频率。详细日志也有开销，最终测速可调到 `-DQSA_LOG_EVERY=32`。

## 6. 自动检查和 MTP

```powershell
cmake -DINDEX_ONLY=ON -P omen4/check.cmake
cmake "-DMODEL=$model" -DBIN_DIR=build-cuda/bin/Release -DLAYERS=5 `
  -DKV_HOT_ROWS=16640 -DKV_HOT_SPLIT=ON -DKV_HOT_PACK=OFF `
  -DDEPTH=32768 -DTHREADS=4 -P omen4/check.cmake
```

第一条无需模型，检查 CPU 索引。第二条做算子检查、内存估算和模型解码测试。它会在结果目录写入 `settings.txt`，成功时还会生成 `server.ps1`。该脚本按 `DEPTH + 128` 设置服务上下文，未加载 Repair LoRA。带 LoRA 的正式服务请用第 2 节命令。

| 脚本设置 | 作用 |
| --- | --- |
| `OPTIMIZE=OFF` | 关闭脚本管理的可选优化，保留指定的精度、放置和批次。 |
| `CPU_ONLY=ON`、`INDEX_ONLY=ON` | 前者用 CPU 测模型，后者只测索引。CPU 镜像不能测出 PCIe 或 CUDA 性能。 |
| `KV_TYPE`、`BATCH`、`UBATCH`、`THREADS` | 默认 `q4_0`、128、32 和按主机核数选择的线程数。 |
| `LAYERS`、`CPU_MOE_LAYERS` | 指定要比较的 GPU 层数，以及前多少层路由专家保留在 CPU。后者默认 40。多组可用 `"-DLAYERS=0;1;5"`。 |
| `DEPTH` | 合成提示长度，默认 4,096，最多 1,048,448。随后解码 128 个 token。单独的 1M 内存估算不等于完成 1M 输入。 |
| `MOE_CACHE_MIB`、`MOE_CPU_SHARE` | 检查脚本默认均为 0。开启时可用 `-DMOE_CACHE_MIB=256 -DMOE_CPU_SHARE=0.4`，需有 GPU 层和 CPU 专家。 |
| `SPEC_TYPE`、`DRAFT_TOKENS` | 仅影响生成的服务命令。默认 `none` 和 3，可选 `draft-mtp` 或 `ngram-simple`。草稿长度需小于 `UBATCH`。 |

MTP 需要兼容的权重。`SPEC_TYPE=draft-mtp` 选择已有的推测解码路径，`DRAFT_TOKENS` 设置每轮草稿上限。直接启动时对应 `--spec-type draft-mtp --spec-draft-n-max 3`。检查脚本的测速和内存估算都不含推测解码，建议单独测量额外显存和接受率。

## 7. 读日志和排查低速

- **GPU 占了显存但利用率低**　看 `QSA config` 的 `moe_cache`、`row_lists` 和 `QSA sample` 中的 `FA`、`rows`、`index`、`MM_ID`。分子表示分配到 GPU 的图节点数，分母表示总数。分级下索引留在 CPU。可另开窗口运行 `nvidia-smi -l 1`，同时观察 Windows 任务管理器的 CUDA 引擎、共享显存和系统分页。
- **查检索量**　`logical_selected` 表示采样微批次最后一次查询按预算选中的逻辑行数，`skipped` 表示相对可见历史跳过的比例。`QSA hot total` 的 `hits`、`misses` 表示物理查找次数。回答准确率还需用已知答案验证。
- **查回退**　`hot=off` 表示未开启热槽。`cpu_over_capacity` 表示列表超过容量或拆分上限，可增大热槽或减小 `-ub`。`no_row_list` 时先检查 FA、K/V 类型和 CUDA 架构。`fits` 仅说明容量足够，再核对 `rows` 和 `misses`。
- **查传输**　对稳定解码区间取两次累计值的差，`(Δcopied_bytes + Δslot_bytes) / 生成 token 数` 得到每 token 的热缓存上传量。`copies` 是上传调用数，`scatters` 是打包分发次数。`plan_submit_ms` 和 `wait_ms` 是主机端规划提交和等待时间。短提示或连续目标区间可能没有分发操作。
- **查专家**　`MoE cache total` 的 `uploaded_bytes`、`cpu_misses` 和 `borrowed_bytes` 分别表示累计专家上传量、CPU 处理的未命中次数和当前借用容量。`ids_wait_ms`、`plan_ms`、`submit_ms` 只覆盖主机查找路径。等待时间可能包含之前的工作，不能直接相加当作 GPU 内核耗时。
- **显存或内存不足**　先回到 `-c 32768 -ub 16`，检查是否有其他服务占显存，再逐步增加上下文。保留热缓存时可降低 `LLAMA_QSA_HOT_ROWS`，留意是否出现容量回退。若只有打包路径异常，设 `LLAMA_QSA_HOT_PACK=0` 即可单独关闭。

[本地 V7 数据](kvmem-v7.csv) 使用合成模型、双 CPU 后端和主机上的分发逻辑模拟。预留 1,048,576 个位置，实际输入 32,768 个 token，再执行 256 次单 token 解码。16,640 热槽的预填充容量回退从 905 批降到 0。V7 打包使上传调用从 2,173,664 次降至 5,207 次。上述数字只描述测试样本的调度和传输。Windows CUDA、真实 35B 模型和 Repair LoRA 的吞吐需要实机测量。另见[英文说明](README.md)和 [KVMem 方案对照](kvmem-analysis.md)。
