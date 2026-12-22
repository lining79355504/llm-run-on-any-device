# KVMem v0.20.poly2 与 OMEN 4 V6 的对照

针对 GTX 1050 Ti 4 GB、32 GB DDR4、Qwen4-35B-A3B IQ4_XS、Repair LoRA、Q4_0 K/V 和单路服务。建议保留 V6 的模型兼容性，先优化专家与 KV 的数据搬运，再考虑改变检索范围。本次完成了源码分析与 V6 试验，推理引擎未改动。

## 两层选择可以分开做

KVMem 的 PolyStrata 集成把历史分成管理页。新问题触发时，可以从历史中重选页面，保留必选位置，把选中的页放入有界工作集。生成空间紧张时，优先从当前驻留页中筛选，并为后续生成留出空间。工具轮有独立的刷新条件。Qwen4 的原生 QSA 还能在压紧的工作集内执行，短序列有稠密路径。管理页和模型内部每次选择的块有不同用途。

| 项目 | KVMem / PolyStrata | OMEN 4 V6 | 建议 |
|---|---|---|---|
| 长历史 | 主机 KV 存档，可配置 SSD，活动窗口与生成余量分开 | 可选完整主机 KV 和按行的设备热缓存，默认关闭 | 先保留完整主机历史，单独预算索引、热槽和专家 |
| 检索 | 可按问题做页面评分、图传播和工具轮刷新，再用原生 QSA | 每次查询从全历史的 QSA 摘要中选择 | 先让页面只影响预取和替换优先级，保留全历史候选 |
| 索引 | 原始索引用环形缓冲，完整摘要按块存放，带状态恢复 | 每个 token 为原始键和池化键各预留一份空间 | 按块紧凑存摘要，先保留全部原始键以支持任意回滚 |
| 显存 | 有条件地把预填充工作区借给专家，结合 DXGI 和 CUDA 可用量 | 已有专家借用计算缓冲区的实现，并限制 Windows 锁页规模 | 先核实借用是否生效，再评估 DXGI 预算与加载模式 |
| 监控 | 区分纯预填充、恢复、换页、检查点和召回耗时 | 已统计行数、命中、搬运量、设备分配 | 增加分阶段时间、实际批次、专家上传量和等待时间 |

**不能直接套用的部分。** [发布页](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly2) 的 950.8 tok/s 是 RTX 5050 Laptop 8 GB 上 256K 续读轮的预填充速度，49.53 tok/s 是 64K 至 256K 四轮稳态解码。该组峰值 7.13 GiB，使用 UD-Q4_K_M、Q8_0 KV 和内置 MTP，未使用 DMTP。同参数升级后稳态解码从 40.73 到 48.69，调大预填充批次并改 MTP 与显存策略后到 49.53。不能把增益全部归给 MTP 或某个缓存算法。发布方将 GTX 10 系列标为实验支持，推荐配置从 6 GB 起。此版本的 PolyStrata 在启用 KVMem 时拒绝 Q4_0 KV，Windows 启动器仅为 llama.cpp 后端提供 LoRA 选项。IQ4_XS 模型权重和 Q4_0 KV 是两个独立设置。

## 本地复现的预填充回退

原命令没有显式设置 LLAMA_QSA_HOT_ROWS。若环境变量也未设置，以下容量回退不会发生。原命令的 30 / 3 tok/s 仍需实机日志定位。

![V6 热槽容量轨迹](kvmem-prefill.png)

虚线为 16,384 行。橙线是 V6 的容量检查，蓝线和绿线来自逐批抓取的有效行号。全批去重代表一次保留所有查询的并集。分组峰值代表一批按 8 个查询分成四组，前一组读完即允许释放槽位。最后一批分别为 66,560、25,215、12,210 行。

| 每层热槽 | V6 实走热缓存的预填充批次 | 按整批去重可容纳 | 分组执行可容纳全部组 | 解码命中率 | 每次解码复制 KiB |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 23 | 128 | 129 | 17.97% | 472.81 |
| 8,192 | 55 | 256 | 310 | 33.06% | 385.86 |
| 16,384 | 119 | 544 | 1,024 | 59.55% | 233.18 |
| 32,768 | 247 | 1,024 | 1,024 | 95.21% | 27.64 |
| 66,560 | 1,024 | 1,024 | 1,024 | 99.95% | 0.28 |

每个配置共 1,024 个预填充批次。中间两列是离线容量重算，尚未执行新的 GPU 内核。复制量仅算合成模型一个 QSA 层的 K/V，不含专家和索引。各容量的预填充路径不同，解码开始时的缓存状态也不同。最后一档能装下整段测试历史，其命中率不能外推到 510K。命中率与文档问答准确率需要分别测量。

- 环境为 Apple M4，两个隔离的 CPU 后端模拟主机与设备放置。合成 Qwen4Exp MoE 模型 2.84M 参数、一个 QSA 层、两个 KV 头、头宽 128，K/V 都为 Q4_0。每个 K/V 对占 288 字节。未加载真实 35B、LoRA 或 CUDA。
- 预留 1,048,576 个位置，实际输入 32,768 个固定伪随机 token，再用 256 个固定 token 逐步解码。随机数使用 C++ mt19937，种子 123，对 128 取模。微批次 32，原生块长 4，完整块预算 2,048，V6 紧凑列表开启。五档热缓存和无热缓存基线的 163,840 个输出 logits 逐字节一致。
- 从每档累计计数扣除预填充终点得到解码增量，并与独立后端复制计数交叉检查。另用 CPU 回调抓取 indexer_sel_rows，过滤负数，各组及整批分别去重。抓取版输出也与基线一致。参见[逐批行数](kvmem-prefill.csv)和[各档统计](kvmem-comparison.csv)。
- 解码平均每查询选中 2,049.5 行。假设每次从空缓存开始，按 32-token 对齐页整页搬入，按页去重并截掉未写入的末尾，平均涉及 12,897.47 行，约为逐行的 6.29 倍。这是整页过度读取的估算。KVMem 本身有跨步驻留策略，不能把它当成 KVMem 实测传输量。

## 实机优先级

1. **核实原始 3 tok/s 的时间去向。** 同一个提示词比较短上下文与 510K。先看实际模型架构、每设备 KV、专家缓存 MiB、借用量、加载模式、MM_ID 分配和 CPU 缺失数。使用两段稳定解码日志的 uploaded 差值除以步数，得到 MiB/token。再除以实测有效主机到设备带宽，估算单向复制时间。CPU、GPU、复制可以重叠，避免重复加总。20 tok/s 只有 50 ms/token，若仅专家复制就超过该预算，优先增加专家驻留或改变缺失分配。LoRA 涉及全部路由层或缓存为零时，调整 cpu-share 的收益可能很小。
2. **让热缓存路径只拆注意力。** 保留较大的 FFN 微批次以复用专家。各层得到 QSA 列表后先去重，装得下就用现有路径，超限时对查询组分段，复用组内掩码、原始位置和输出顺序。避免直接把全模型 -ub 固定到 8。对块长 4、预算 2,048 的单个 8 查询组，最坏 8 x (2,048 + 3) 行，按 256 对齐为 16,640 行。16,384 在本样本够用，不能保证其它输入。当前 V6 会检查整批，仅增加槽位到 16,640 不能开启分组执行。
3. **减少跨设备同步。** 现有填充只要有未命中便会在层内同步，所有层共用暂存区。可先用双缓冲和设备事件保护暂存区与热槽，确保写入完成后注意力才读，前一组消费结束后才复用槽位。按连续范围打包，同时保留稀疏子块。记录每次复制大小、次数与等待时间。低命中时允许按测得代价保留 CPU 路径。
4. **压缩索引布局。** 假设 10 个 QSA 层、2 个 KV 头、头宽 256、索引宽 128、块长 4、Q4_0，忽略对齐。510,000 个位置的 K/V 为 2,801.51 MiB，双份逐 token 索引为 700.38 MiB。若全部放在显卡，仅此两项约 3.42 GiB。分级后只算 16,640 个热槽的 K/V 约 91.4 MiB，完整历史仍占主存。索引先改为每 token 一个原始键、每块一个摘要，约可省 263 MiB。再用环形原始键时理论可省约 613 MiB，需另计环、元数据和检查点。保留旧格式回退，覆盖非整块删除、序列共享、历史重排、状态读写和 MTP 回滚。实际数值以 GGUF 元数据和各层放置为准。
5. **有质量基准后再加粗筛。** 先用用户问题给历史页面排序，保留头尾并预取热点。若将 QSA 限制到候选页内，需要独立开关、全历史回退和质量测试。用跨章节问答、相似干扰项、逐字引用、连续追问、工具轮和原始 QSA 选中行覆盖率评估。避免把管理页大小直接写进 LLAMA_QSA_BLOCK_SIZE，该开关会改变原生池化。

## Windows 实机对照

在已有 V6 源码根目录执行，先停止占显存的服务。需要已配置 CUDA 12.x 和 sm_61 的 build-cuda。测试使用 llama-completion，保留适配器和采样器，排除 HTTP 与聊天模板。可加上 "-DPROMPT=D:/docs/sample.txt" 改用代表性输入，短上下文对照须留出生成空间。

```powershell
cmake --build build-cuda --config Release --parallel 3 --target llama-completion
$model = '../Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf'
$lora = '../Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf'
cmake "-DMODEL=$model" "-DLORA=$lora" "-DPROFILES=current;short;share0;pascal_off;tier" -DGENERATE=128 -DQSA_LOG_EVERY=16 -P omen4/compare.cmake
```

current 为原生池化、510K、专家自动拟合和 CPU 分摊 0.4。short 仅请求 32K。share0 关 CPU 缺失分摊。pascal_off 禁用实验性 Pascal 行内核。tier 设每层热槽 8,192。自动拟合可能连带改变批次、加载模式和专家预算，先核对每组日志里的 common_moe_cache_fit，再固定关键变量复测。每组至少重复三次，交换顺序，查看 build-omen4-results/compare-*/rates.csv 和编号日志。要单独验证主存压力，在原服务器命令中只追加 -lm mmap 对照，观察硬错误、共享显存及上传速度。KVMem 的 STRATA_POLY_MIRROR 不控制 llama.cpp。

## 依据

- [版本清单](https://github.com/kvmem/kvmem/blob/v0.20.poly2/backends/versions.json#L261)固定 PolyStrata v0.2.20-poly.13。已核对 KVMem 6b957db7 和 PolyStrata 7c055a76，逐个验证清单中 10 个补丁的校验值和应用后的 Git 树。
- [页面选择与压力淘汰](https://github.com/kvmem/kvmem/blob/v0.20.poly2/backends/patches/polystrata-poly13-kvmem-core.patch#L972-L1024)、[QSA 集成](https://github.com/kvmem/kvmem/blob/v0.20.poly2/backends/patches/polystrata-poly13-qwen4-kvmem-dmtp.patch#L487)、[Q4_0 限制](https://github.com/kvmem/kvmem/blob/v0.20.poly2/backends/patches/polystrata-poly13-engine-runtime.patch#L713-L716)、[LoRA 限制](https://github.com/kvmem/kvmem/blob/v0.20.poly2/scripts/windows/start-backend.ps1#L149)、[分阶段时间](https://github.com/kvmem/kvmem/blob/v0.20.poly2/backends/patches/polystrata-poly13-prefill-kvmem-timing.patch#L224-L229)。
- 本地对应位置为 [热槽填充和容量判断](../src/llama-memory-hybrid-idx.cpp)、[行列表分组](../src/models/qwen4exp.cpp)、[缓冲区借用](../src/llama-context.cpp)、[专家缓存](../src/llama-moe-cache.cpp)和[对照脚本](compare.cmake)。
