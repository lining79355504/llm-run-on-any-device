# 暗影精灵 4 上的 Qwen4Exp 推理优化复盘

暗影精灵 4 配备 32 GB DDR4 和 GTX 1050 Ti 4 GB。在 Windows 上运行 Qwen4-35B-A3B，能否处理 1M 上下文，持续生成 20 token/s？

**截至 2026-12-23 的 [4d1c35b][final]，已实现分层 KV、按压力回迁、可配置锁页和显存不足时自动减层。目标机能否处理 1M 实际输入、达到 20 token/s，以及长文问答的准确率如何，仍待验证。** 当前默认回归保留 1,048,576 个位置，实际输入 40,000 个 token。

[Windows 编译、环境变量和启动命令](README.zh-CN.md) · [参数默认值](settings.cmake) · [原始快照至本次实现的完整差异][diff] · [KVMem 对照](kvmem-analysis.md)

## 一轮实机反馈改变了优化顺序

当时使用 Windows 版 `llama-server`、IQ4_XS 两个分片和 Repair LoRA。下面摘录影响放置和吞吐的历史参数，合并了重复项。当前启动命令见 [Windows 指南第 2 节](README.zh-CN.md)。

```text
-ctk q4_0 -ctv q4_0 -fa on -np 1 -t 4 -c 510000
-ngl 99 -ot ".ffn_.*_exps.=CPU" --moe-cache-fit --moe-cache-cpu-share 0.4
```

用户当时看到显存占用约 3 GB，GPU 活动很少，预填约 30 token/s，解码约 3 token/s，日志也看不到检索量。后来又观察到原版启动时似乎锁住约 16 GB 主存，修改版几乎没有。这些是当时的机器读数，缺少相同输入、构建和放置下的两组日志。

按 3 token/s 折算，每个生成 token 约需 333 ms。20 token/s 只允许 50 ms，吞吐要达到当时的约 6.7 倍。显存占用只说明分配了空间。要定位时间花在哪里，需要把 CPU 路由专家计算、QSA 索引、GPU 注意力、跨设备等待和缺页读盘分开观察。**这也是后来先补日志，再改缓存和内存预算的原因。**

## 对话中的关键要求与处理结果

以下按主题归纳对话。左栏摘录用户提问和要求，右栏记录最后采用的做法。

| 用户提问或要求 | 讨论结论与落地选择 |
| --- | --- |
| “增加开关支持优化项的设置” “MTP 不是本来就支持的么” | 原始快照已有 MTP。将 CPU 索引、Pascal 内核、检索和存储开关分开，推测解码单独测。 |
| “实现这个kvcache 的 稀疏注意力（Sparse Attention）与动态 KV 检索” | 沿用模型原生 QSA，让冷块仍有机会被后续问题选中。额外提供 64 和 128 token 两档实验块长。 |
| “实现 KV 的物理存储布局和 CPU/GPU 分级缓存” “实际召回多少 优化了多少” | 主存保留历史，显存按行缓存。分开记录选中行数、缓存命中、传输字节和 CPU 回退。 |
| “按KVMem的启示开始优化吧” | 区分模型选哪些行和设备保留哪些行。先解决预填时一整批选中行放不下的问题，再合并零散上传。 |
| “kvcache 全量数据放磁盘” “根据当前显存、内存使用情况 决定是否下沉磁盘、以及下沉多少” | 优先用内存。显存压力控制热槽，主存压力决定冷页何时落盘、落多少。SSD 提供容量，缺页会增加等待。 |
| “L4->L3->L2->L1” “磁盘查询kvcache缓存是o1复杂度么” “顺序写 快读取 MMAP” | 主存恢复后限速回读，推理时再填上层。页号可以直接定位，整批读取还要去重、排序和等待 I/O。 |
| “实际输入放大到 732,768 token” “后面 测试换成 4w token吧” | 保留长输入的历史记录，日常回归改为精确的 40,000 个输入 token。容量和实际处理长度分别统计。 |
| “32G+4G = 36G” “改成统一的 CPU/GPU 内存预算管理器，同时考虑两个独立内存池” | 统一规划，独立核算物理主存与显存。共享 GPU 内存和 CUDA 锁页都占主存，避免重复算入可用空间。 |
| “共享专家 会一定落到 显存里吧” “重复的专家副本缓存 功能去掉吧” | 共享专家随层分配，增加放置日志。Qwen4Exp 停用路由专家显存副本、预热和工作区借用。 |
| “GPU 锁内存大小支持设置” “GPU内存放不下的 优先放置到GPU锁的内存里” | 提供模型级额度。显存装不下的固定权重优先尝试锁页，放不下或注册失败时保留普通主存路径。 |

## 和原始 llama.cpp 相比改了什么

基线是仓库导入的 [12c7ccf][base]，对应 [上游 d106dbe71754][upstream]。下表用这个固定快照作对照。V1 至 V10 是实验阶段名，仓库用三次提交收录。按文末命令统计，核心实现、命令行与测试共改动 45 个文件，增加 4,235 行、删除 215 行，不重复统计归档补丁。

| 模块 | 原始快照已有 | 本次实际改动与源码入口 |
| --- | --- | --- |
| 模型结构和 MTP | 混合循环层、QSA 原始键与池化键、按查询选块、保留尾部、行列表和掩码路径、MTP 草稿层 | 保留模型结构，在 [Qwen4Exp](../src/models/qwen4exp.cpp) 加入检索参数和紧凑行列表。在 [check.cmake](check.cmake) 增加服务参数控制。 |
| CPU 索引 | 已有取行和索引打分算子 | [CPU 图执行](../ggml/src/ggml-cpu/ggml-cpu.c)融合单查询取行、变形与打分，[批量内核](../ggml/src/ggml-cpu/ops.cpp)分块计算，[池化布局](../src/llama-memory-hybrid-idx.cpp)减少临时映射和填充。 |
| GTX 1050 Ti | CUDA 行列表注意力路径要求 Turing 级 MMA 支持 | [内核选择](../ggml/src/ggml-cuda/fattn.cu)和[向量内核](../ggml/src/ggml-cuda/fattn-vec.cuh)增加实验性 `sm_61` DP4A 路径。要求头宽 256、K/V 同为 Q4_0 或同为 Q8_0、对齐匹配且无 logit softcap。 |
| KV 放置与传输 | K/V 默认随层放置，原生 QSA 已能只读选中的行 | [KV 分配](../src/llama-kv-cache.cpp)支持主存历史与设备热行分离。[按容量拆分注意力](../src/models/qwen4exp.cpp)，[计算图](../src/llama-graph.cpp)显式指定后端或回退 CPU，[CUDA 后端](../ggml/src/ggml-cuda/ggml-cuda.cu)可合并上传后按槽号分发。 |
| 冷页与回迁 | 缺少由本分支管理的 QSA 冷页存档 | 新增 [KV 分层实现](../src/llama-kv-tier.cpp)和[回迁测试](../tests/test-kv-tier.cpp)，支持主存压力下沉、按需读回、后台预取和批量 I/O。 |
| 内存和专家 | 已有加载拟合、主存注册、可选路由专家副本及未命中时的 CPU 分摊 | [预算管理](../src/llama-memory-budget.h)、[启动拟合](../common/common.cpp)、[权重放置](../src/llama-model.cpp)和[专家管理](../src/llama-moe-cache.cpp)合并考虑两池余量，Qwen4Exp 改用原始路由权重。 |
| 可观测性 | 通用测速和内存报告 | [上下文](../src/llama-context.cpp)触发[采样日志](../src/llama-memory-hybrid-idx.cpp)，记录逻辑选行、物理命中、设备放置及等待。[对照脚本](compare.cmake)把吞吐和缓存计数分别写入 `rates.csv`、`cache.csv`。 |

### [第一阶段 V1 至 V5][v5] 先减少索引计算和显存工作量

对话里讨论了 Quest、InfLLM 一类的分块检索，H2O、SnapKV 一类的淘汰，以及滑窗加锚点和线性状态压缩。长文问答可能在几轮后追问早期细节，因此保留完整历史作为候选，避免永久删除冷块。模型原本就能混用 Gated DeltaNet 和 QSA。讨论中的 40 层按每 4 层一次 QSA 估算为 30 层循环层和 10 层 QSA，实际层数由 GGUF 元数据决定。

V1 至 V3 优化索引和算子，V4 增加实验选块，V5 把主存历史和显存热槽分开。默认 `LLAMA_QSA_BLOCK_SIZE=0` 保留原生粒度。实验模式设为 64 或 128 时，`LLAMA_QSA_TOP_BLOCKS=0` 按模型预算推导完整块数。预算 2,048、块长 128 时最多选 16 个完整块，包含首块和最新完整块，其余按查询打分，未满块的尾部另加。增大块长可减少摘要打分次数，也可能让无关内容挤掉关键细节，需单独测召回质量。

`GGML_CPU_QSA_DECODE`、`GGML_CPU_QSA_BATCH`、`LLAMA_QSA_POOL_FAST` 和 `GGML_CUDA_QSA_PASCAL` 可分别控制算子路径。`LLAMA_QSA_INDEX_TYPE=same` 默认跟随 K 精度。`SPEC_TYPE=none` 和 `DRAFT_TOKENS=3` 仅影响检查脚本生成的服务命令。兼容权重可用 `--spec-type draft-mtp --spec-draft-n-max 3`，检查脚本的普通解码计时不含 MTP。

### [第二阶段 V6 至 V7][v7] 查清预填回退，再缩小一次搬运的范围

[KVMem v0.20.poly2](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly2) 给出的启发是把历史检索和物理驻留分开。这里保留原生 QSA 的候选范围，没有移植完整 PolyStrata 页面重排，也没有把发布页的 RTX 5050 成绩套到 1050 Ti 上。

V6 用整批行数判断容量，即使每组都能放下，整批仍可能退回 CPU。下面是单个 QSA 层的[合成输入记录](kvmem-prefill.csv)。最后一批去重后需要 25,215 行，按 8 个查询分组后，最大一组只需 12,210 行，低于图中 16,384 行的虚线。

![32,768 个输入 token 下，整批与每组 8 个查询所需 KV 热槽的比较](kvmem-prefill.png)

V7 用 `LLAMA_QSA_HOT_SPLIT=1` 只拆注意力，保留 FFN 微批次。原生块长为 4 时，按 8 个查询、每次 2,048 行和最多 3 行尾部计算，`8 * (2048 + 3)` 向上按 256 对齐得到每层 16,640 行。`LLAMA_QSA_HOT_PACK=1` 可把零散行打包上传，默认关闭。

当时的启动命令没有指定热槽。如果环境变量也没开启热槽，就没有上述容量回退，无法用这次模拟结果解释原先的 3 token/s。

### [第三阶段 V8 至 V10][final] 让冷历史可回读

V8 增加按需下沉，V9 增加锁页缓存和后台回读，V10 合并文件读写。直接启动服务时，磁盘分层默认关闭。Qwen4Exp 单流、KV 卸载和行式 Flash Attention 可用时，`LLAMA_KV_DISK_ENABLE=1` 开启四级路径。QSA 在主存里给摘要打分，输出逻辑行号。查找从 L1 开始，命中即可使用，只有仍缺失的页需要前台读盘。

| 层级 | 保存内容 | 何时调整 |
| --- | --- | --- |
| L1 独显 | 每个设备 QSA 层的热行副本 | `LLAMA_QSA_HOT_ROWS` 在分层开启且未指定时为 16,640。显存紧张时收缩，恢复后由推理线程扩容并预填近期行。 |
| L2 锁页主存 | 热行副本和上传暂存区 | `LLAMA_KV_PINNED_MIB=32` 是每个上下文的独立额度。缺少余量或分配失败时可用普通主存。 |
| L3 普通主存 | 可分页的历史 K/V | `LLAMA_KV_DISK_CACHE_MIB=0` 随可用主存调整，正数为 MiB 软上限。主存恢复后后台可从 L4 限速回读。 |
| L4 本地 SSD | 已下沉页的未加密临时文件 | 首次写入成功后释放对应主存。写失败保留内存页，必要的前台读取失败时终止该次推理。建议使用私有目录。 |

`LLAMA_KV_DISK_RAM_RESERVE_MIB=4096` 给系统和其他程序留主存，另考虑未锁页专家的余量。`LLAMA_KV_DISK_VRAM_RESERVE_MIB=512` 是显存预留下限，与 `--fit-target` 取较大值。服务拟合目标若为 1,024 MiB，实际取 1,024 MiB。空闲时可主动从 L4 回到 L3，L2 和 L1 根据访问与扩容填充，无需把全部冷页逐级复制到显存。

V10 借鉴 Kafka 的顺序追加思路。首次下沉批量追加，已有磁盘槽的脏页原位覆盖。单个已知页号定位槽位是 `O(1)`。一批 M 个不同缺页按槽位排序要 `O(M log M)`，再合并相邻区间。QSA 的打分量仍随候选摘要数增长。

默认合批上限 256 KiB，Windows 用 OVERLAPPED 每组最多提交 4 个读区间。只读文件映射 `LLAMA_KV_DISK_MMAP=1` 需要另开。普通读和映射都可能命中系统文件缓存。1050 Ti 上的上传仍经过主存和 PCIe，不能从 SSD 直接读进显存。

### 同次提交中的双池预算、锁页与专家取舍

**为什么有 4 GB 显存，仍不能保证锁住 16 GB 主存？** 32 GB 主存与 4 GB 独显可以同时存放不同数据。显存放下更多权重会减少主存需求，但 GPU 热行在主存仍有历史数据。Windows 共享 GPU 内存、CUDA 锁页和物理显存的统计口径不同，任务管理器显示的共享上限无法证明实际锁页量。

[加载决策模拟](pin-fit.csv)中的 16,384 MiB 是人为给定的主机权重输入。此前按完整 KV 估算常驻量，可能使 `--moe-cache-fit` 放弃直接加载。符合分页条件时，现按默认 1,024 MiB 的 KV 工作集估算，索引和工作区仍计入。模拟可用主存同为 25,000 MiB 时，需求估算从 27,895 降到 23,831 MiB，加载选择从 `auto` 变为 `dio`。该例没有实际分配 16 GiB。

1. **先确定层放置。** 默认 `LLAMA_MEMORY_BUDGET=1`。单张 CUDA 卡配合 `--moe-cache-fit -fit on` 时，`-ngl 99` 给出上限。显存不够就降低层数，重测主存成本。权重加载后位置固定，运行时动态调整的是 KV。
2. **再按优先级使用锁页。** `$env:LLAMA_GPU_PINNED_MIB = '16384'` 把模型级上限设为 16 GiB，设为 `18432` 可试 18 GiB，设为 `0` 关闭该池。未显式指定时，旧参数 `LLAMA_MOE_PIN_MAX_MIB=18432` 限制自动加载和映射注册。额度、可用主存、整个张量大小和驱动共同决定实占。
3. **分清权重与状态。** 直接加载优先给固定权重和共享专家分配 `CUDA_Host`，再给路由专家，最后是独立输入嵌入。自动映射路径可原地注册。回落主存的常驻 KV、索引、循环状态按整组缓冲区尝试锁页。分页 KV、L2、工作区、驱动和 LoRA 不计入该池。锁页本身不会改变算子的执行设备。
4. **核对共享专家。** `-ot ".ffn_.*_exps.=CPU"` 匹配路由专家。共享专家 `_shexp` 随所在层放置。只有 `MoE shared` 中 `layers > 0` 且 `gpu_layers=layers` 才说明全部共享层权重在独显缓冲区。讨论中共享专家约 70 MB、注意力约 600 至 800 MB 等估值没有写入预算算法。
5. **取消路由专家副本。** V6 曾按 LoRA 覆盖情况分摊未命中的专家计算。按后续要求，当前 Qwen4Exp 不再保留热门专家显存副本，忽略 `--moe-cache-mib` 和 `--moe-cache-cpu-share`，移除 `LLAMA_MOE_CACHE_LORA_SPLIT`。LoRA 继续生效。普通调度仍可能临时传输张量，CPU 工作量也可能增加。

### V11 根据实机日志检查预填和解码

**解码。** 暗影精灵 4 的一次 V10 运行中，KV 容量为 250,112，显存预算把请求的 99 层调至 27 层，40 个共享专家层中 25 层在 GPU，单步时行式注意力节点为 `7/10`，`MM_ID=0/120`。从 `last_visible=3510` 到 `3862` 的 352 步用时约 66.20 秒，折合 5.32 token/s。热行查找命中率约 99.85%，热行计划提交和等待的计数器增量合计约 0.427 ms/步。每步总计约 188 ms，索引、注意力计算和其他开销还要单独测量。V11 增加 `LLAMA_QSA_PROFILE_EVERY` 同步采样和默认关闭的 CPU 专家队列 `GGML_CPU_MOE_DECODE`。保留无路由专家副本设计。

**锁页。** 同一日志有一次 4,032 MiB 主机锁页申请失败，`stage=weights` 实际锁页 14,973.568 MiB。`host_mib` 还包括约 12,207 MiB 延迟读取的映射张量，不能直接当作物理驻留量。加载后可用主存仅 3,311 MiB。V11 在绑定张量前核对缓冲区类型，失败时把申请目标减半，保持张量完整。启用预算和重试时，手动 `-lm dio` 也受权重锁页上限约束。模拟后端限制单次申请为 1,700,000 字节时，4.75 MiB 权重由全部回退变为全部锁页。实际驱动上限与系统压力仍决定结果。

**预填。** 另一段 V10 日志在 `last_visible=8208`、`ubatch=512` 时出现 `list_slots=557056`、`bound=250112`、`capacity=16640` 和 `FA=0/10`。各查询可反复引用同一物理行。V11 用索引缓存已用物理槽的补齐上界限制不同槽号的数量，装得下就整批执行。历史更长时，每层最多分 64 段，保留 512 个 token 的专家微批。超过分段上限仍走 CPU。在混合放置下单列 `host_list_slots`，避免 CPU 层的整批列表掩盖 GPU 层的分段结果。

[六组对照数据](qsa-v11.csv)来自 Apple M4 上模拟设备的 CPU 测试。合成模型含 2 层、1 个 QSA 层，KV 头宽 128，原生块长 4，检索预算 2,048，K/V 用 Q4_0。容量为 1,048,576，`-b 2048 -ub 512`，以种子 123 输入 40,000 个 token，随后输入固定的 128 个单 token。每个微批最后一行取 128 个 logits，合计 26,496 个，逐字节对齐 V10。`v11_profile` 每 64 步采样一次，共 2 次。`v11_legacy` 只恢复旧容量判断和分段限制。该模拟不含真实 LoRA 和 CUDA，未测 35B 的回答质量。

| 配置 | 78 个完整微批中的容量回退 | 模拟上传调用 | K/V 上传字节 |
| --- | ---: | ---: | ---: |
| V10，16,640 热槽 | 63 | 14,916 | 53,966,016 |
| V11，16,640 热槽 | 0 | 3,650,448 | 3,114,735,264 |
| V11，16,640 热槽加打包 | 0 | 3,177 | 3,114,735,264 |
| V11，40,960 热槽 | 0 | 364 | 11,554,272 |

表中上传统计包含最后一个 64-token 微批和单步。V10 回退到 CPU 的部分无需上传。16,640 热槽下强行保留更多设备计算会增加换入和同步，打包仍需额外传 43,193,632 字节槽号并分发 3,047 次。40,960 热槽覆盖这个测试的全部历史，代价是更多显存。按 [Windows 指南](README.zh-CN.md) 先测 `tier_v11_40k`，再决定是否加大热槽。真实长会话会再次超出容量。

## 1M 的空间花在哪里

以下按单路、10 个 QSA 层、每层 2 个 KV 头、头宽 256、索引宽 128 估算。K、V 和索引均用 Q4_0，每 32 个元素含缩放系数占 18 字节。实际按 `QSA index` 和 GGUF 日志核对。

| 对象 | 计算依据 | 容量 |
| --- | --- | ---: |
| 历史 K/V | `1048576 * 10 * 2(K和V) * 2(头) * 256 * 18 / 32` 字节 | 5,760 MiB 逻辑容量 |
| L1 热槽 | 上式位置数换为 16,640，假设 10 层均在 GPU | 约 91.4 MiB |
| 原始键与池化键槽位 | 每位置每层 `2 * 128 / 32 * 18 = 144` 字节 | 1,440 MiB |
| 共享位置及序列数组 | 默认构建、单流 1M | 约 52 MiB |

**1M 的索引张量和固定数组合计约 1,492 MiB。** 当前按容量预留两份键槽位，改用 40,000 输入或扩大块长仍保留这份索引空间。磁盘分层管理完整 K/V 页。以上各项不能直接相加当作进程驻留量，还需分别核对权重、GDN 状态、工作区和适配器。

## 历史测试证明了哪些变化

以下取自仓库保存的 Apple M4 上的 CPU 测试和模拟后端，使用合成小模型。V7、V9、V10 的共同输入为 32,768 个 token，之后解码 256 步。它们能验证选行、搬运、回退和部分数值一致性，无法测量 Windows 上的 PCIe 等待、真实 35B 吞吐或 SSD 物理带宽。

| 证据 | 观察与适用范围 |
| --- | --- |
| [V1 与 V2 的 CPU 索引](README.md#earlier-v1-and-v2-cpu-measurements) | 262,144 个 Q4_0 键、每批 32 个查询时，三次耗时中位数从 83.956 降到 58.451 ms。单查询耗时中位数反而增加 3.1%，预填与解码应分开比较。 |
| [V7 热槽与打包](kvmem-v7.csv) | 每层 16,640 行时，1,024 个预填微批的容量回退由 V6 的 905 次降至 0。V7 直接上传 2,173,664 次，打包后 5,207 次，另有 2,271 次分发。调用数下降不等于吞吐同比增加。 |
| [V9 锁页缓存](kvmem-v9.csv) | 固定 L3 为 4 MiB，L2 从 0 增至 3 MiB，前台逻辑读量从 1,747.55 降到 388.50 MiB。若 7 MiB 全给 L3，读量仅 377.93 MiB。增加总内存和改变分配比例要分开比较。 |
| [V10 文件访问](kv-io-v10.csv) | 逐页、合批、合批加映射三组各跑三轮，查页和恢复累计耗时 `load_ms` 中位数为 940.19、860.58、878.65 ms。合批使读区间从 223,687 降到 90,927，写调用从 1,158 降到 270，读写字节数相同。 |
| [732,768 输入](qsa-732768.csv) | 原生块长 4 时，首步解码可见 732,769 个位置，从 183,192 个完整块选 512 个，加尾部 1 行，共 2,049 行。99.72% 表示逻辑跳过比例。文档细节答对多少，需另做有标准答案的测试。 |
| [16 组锁页模拟](pin-matrix.csv)与[去副本回归](direct-regression.csv) | `auto`、`dio` 各预填 40,000 个 token 并解码 128 步。3 MiB 额度各用 2.5 MiB，旧副本分配 5.62 MiB，新副本和借用均为 0。每组 17,664 个采样 logits 与上一版双池实现逐字节一致。 |

早期 CPU 测试还记录了一个限制。[上下文测试](README.md#earlier-v1-and-v2-cpu-measurements)中的 `rf` 用例强制关闭 Flash Attention，与量化 V 不兼容，Qwen4 原始构建也出现相同失败。上表的数值一致性仅覆盖各自的样本和对照版本。

## 如何在目标机上判断是否变快

按 [Windows 指南](README.zh-CN.md) 编译 CUDA 12.x、`sm_61` 的 Release 版本，先用 32,768 容量确认能启动。停止占用显存的服务后，在仓库根目录用 PowerShell 做同配置对照。下例保留 Repair LoRA，仅调整模型锁页上限，先比较两档。

```powershell
$model = '../Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf'
$lora = '../Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf'
foreach ($cap in 0, 16384) {
    cmake "-DMODEL=$model" "-DLORA=$lora" "-DGPU_PINNED_MIB=$cap" `
        -DPROFILES=tier_v10 -DCTX=1048576 -DDEPTH=40000 -DGENERATE=64 `
        -DTHREADS=4 -P omen4/compare.cmake
    if ($LASTEXITCODE -ne 0) { break }
}
```

[compare.cmake](compare.cmake) 默认按 token 循环补齐合成文本，首个生成 token 使用预填结果，所以生成 64 个通常计时 63 步。指定 `-DPROMPT=文件路径` 则保留文件实际长度。另一个 [check.cmake](check.cmake) 默认不加载 Repair LoRA，测 128 步普通解码。两种结果应分开看。

1. **先核对条件。** 查看 `build-omen4-results/compare-*/rates.csv` 的 `prompt_tokens`、`prefill_tps` 和 `decode_tps`。对照 `cache.csv` 与日志中的 `stage=placement`、`stage=weights`、`stage=pin`、`MoE pin`。如果两档的实际锁页量相同，这轮无法判断锁页收益。
2. **再定位等待。** 需要逐批排查时，直接启动服务前设 `LLAMA_QSA_LOG_EVERY=1`，正常采样默认每 32 个微批一次。 `QSA sample` 的 `FA`、`rows`、`index`、`MM_ID` 记录图节点放置。结合 GPU 的 CUDA 引擎活动、CPU 使用和系统硬错误判断。`logical_selected` 是采样微批最后一次查询按预算选中的逻辑行数，`QSA hot total` 的 `hits`、`misses` 才是热行查找计数。用稳定解码区间的 `copied_bytes` 和 `slot_bytes` 增量之和除以生成数，得到每 token 上传量。
3. **隔离磁盘和精度因素。** 核对 `QSA tier total`、`QSA disk I/O`。`read_pages=0` 表示本轮未测到前台缺页。保持预算不变，对照 `tier_v9`、`tier_v10` 和 `tier_v10_mmap`。更换块长或索引精度时，用不同位置的原文引用、相似干扰项和跨章节追问核对答案。
4. **最后比较原版。** `previous` 和 `OPTIMIZE=OFF` 只控制当前代码的部分开关。要回答是否超过原版，需独立编译 [12c7ccf][base]，在两版都能运行的容量下，用同一份实际输入、权重、LoRA、采样和批次对照，记录实际层数及加载模式。交换测试顺序复测，分别报告预填和稳定解码。

### 核对源码差异

在仓库根目录执行以下命令可复核本文的代码统计。去掉路径过滤可查看包括文档、CSV 和归档补丁在内的全部变动。

```sh
git diff --shortstat 12c7ccf 4d1c35b -- src ggml common tests tools/llama-bench/llama-bench.cpp tools/completion/completion.cpp
git diff 12c7ccf 4d1c35b -- src/models/qwen4exp.cpp src/llama-memory-hybrid-idx.cpp src/llama-kv-tier.cpp
```

[base]: https://github.com/lining79355504/llm-run-on-any-device/commit/12c7ccfbf2b10f0b6f67969d44e0c9926cb18218
[upstream]: https://github.com/ggml-org/llama.cpp/tree/d106dbe71754139eb02cee17317ee915e8ffc0cd
[v5]: https://github.com/lining79355504/llm-run-on-any-device/commit/a7516e67cb662a088366f1afd0b13a323b08c7db
[v7]: https://github.com/lining79355504/llm-run-on-any-device/commit/a761107ab71c11336c0db9872fb23231aa5e34b0
[final]: https://github.com/lining79355504/llm-run-on-any-device/commit/4d1c35b0e42affd382c84b9418f7e034fdeaa3d9
[diff]: https://github.com/lining79355504/llm-run-on-any-device/compare/12c7ccfbf2b10f0b6f67969d44e0c9926cb18218...4d1c35b0e42affd382c84b9418f7e034fdeaa3d9
