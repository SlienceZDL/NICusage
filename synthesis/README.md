# VeriCCL 候选的合成与复现

[返回实验步骤](../README.md) · [完整候选索引](../xml/index.json)

## 1　本次交付

两个独立的 CPU 合成节点分别完成 2×8 和 4×8。每个规模有 14 份 AG、22 份 AR，包含 8 份 4-channel 和 6 份 8-channel 调度。默认 `smoke` 对每个算子分别试跑 4、8 channel。下表列出两组内预测耗时最短的 XML，起测值采用[逐文件策略](../docs/buffers.md)。实际选择取决于目标机的 `tune`。

| 任务 | 4 channel 试跑 XML | 8 channel 试跑 XML | 两份 XML 共用的起测字节 | 全网跨机发送载荷 |
|---|---|---|---:|---:|
| 2×8 AG | [vericcl-ag-2x8-1.xml](../xml/2x8/ag/vericcl-ag-2x8-1.xml) | [vericcl-ag-2x8-4.xml](../xml/2x8/ag/vericcl-ag-2x8-4.xml) | 16777216 | 2 GiB |
| 2×8 AR | [vericcl-ar-2x8-2.xml](../xml/2x8/ar/vericcl-ar-2x8-2.xml) | [vericcl-ar-2x8-7.xml](../xml/2x8/ar/vericcl-ar-2x8-7.xml) | 33554432 | 4 GiB |
| 4×8 AG | [vericcl-ag-4x8-1.xml](../xml/4x8/ag/vericcl-ag-4x8-1.xml) | [vericcl-ag-4x8-4.xml](../xml/4x8/ag/vericcl-ag-4x8-4.xml) | 8388608 | 6 GiB |
| 4×8 AR | [vericcl-ar-4x8-2.xml](../xml/4x8/ar/vericcl-ar-4x8-2.xml) | [vericcl-ar-4x8-7.xml](../xml/4x8/ar/vericcl-ar-4x8-7.xml) | 33554432 | 12 GiB |

[索引](../xml/index.json)中的 `model_first` 保留整个枚举集合内预测耗时最短的候选标识。`xml` 字段给出编号后的相对路径，见[新旧文件名对照表](../docs/xml-table.md)。按上表顺序依次为 `rail-s16-c1`、`tree-s128-c2`、`rail-s16-c2`、`tree-s128-c4`，对应 11.031、27.046、16.448、38.046 ms。4×8 AG 的 `rail-s8-c1` 与 `rail-s16-c2` 同分。`predicted_us` 以微秒计，`payload` 和 `scratch_bytes` 以字节计。这些预测使用统一的 16 MiB 合成输入。设备测试将逐份调优，避免用模型提前淘汰多通道方案。

[历史 F2](../xml/vericcl-ar-2x8-23.xml) 是旧双机 AR 的额外对照。它独立选择缓冲区，排除在 72 份新候选的排名之外。

## 2　输入、搜索和修复

[generate.py](generate.py) 的 `recipe` 产生 topology、atom、sketch 和 runtime 四份 JSON。每台 GPU 分别共享自己的 NVSwitch 发送、接收资源。跨机边只连接相同本地编号的 GPU，每相邻两张 GPU 共享一个 200 Gb/s 的计算网卡，每方向单独计容。rank 映射为 `节点序号 = rank // 8`、`本地设备 = rank % 8`。实际的 HCA 和物理成员选择仍取决于 NCCL、PCIe 和 LACP。

| 模型资源 | 容量或速率假设（B/µs） | 固定时间假设（µs） |
|---|---:|---:|
| 每 GPU 单向 NVSwitch | 300000 | 2 |
| 每个逻辑网卡单向 RoCE | 25000 | 6 |
| 本地复制 | 700000 | 0.3 |
| 本地归约 | 500000 | 0.5 |

容量参照名义链路，固定时延和本地代价为未标定参数。离线合成关闭 GPU 校准和在线 trace。模型未完整刻画交换网络竞争、LACP 哈希、协议开销、实际 GPU Direct 路径和运行库并发开销。候选局限于给出的路径、算法族、切片、通道与调优预算，无法由此证明目标机全局最优。

**算法族**。`rail` 采用 VeriCCL 的分层对称调度，跨节点 AR 使用递归倍增。`tree` 保留节点内归约和广播，将跨机阶段改为按分块轮换根节点的二项树归约、反向分发。对于四机 AR，每个分块在树的两个方向合计发送 6 次，递归倍增则由 4 个节点各发送两轮，共 8 次。两者在通信量、依赖深度、活跃网卡和并发方面存在取舍，需在相同条件下比较。

**枚举参数**。原候选标识中的 `s` 是每个 rank 的原始输入被划分的片数，`c` 是通道数。AG 每个 rank 输入 `2 GiB / (节点数 × 8)`，AR 输入 2 GiB。`nchunksperloop` 对 AG 是 `N × s`，对 AR 是 `s`。例如 2×8 AG 的 `s16` 将 128 MiB 输入分为 16 个 8 MiB 切片。XML 的范围是 `[2147483648, 2147483649)`，限定本次消息大小。运行时 Simple 协议还会细分传输。

| 方法 | 片数 s → 枚举的通道 c | 每种规模的数量 |
|---|---|---:|
| AG rail | 1 → 1，2 → 1/2，4 → 1/2/4，8、16 → 1/2/4/8 | 14 |
| AR rail | 8 → 1，16 → 1/2，32 → 1/2/4，64 → 1/2/4/8，128 → 2/4/8 | 13 |
| AR tree | 32 → 1/2，64 → 1/2/4/8，128 → 2/4/8 | 9 |

**跨机并行**。对 8-channel 版本，机内对同一对 GPU 的传输最多分配 4 个 channel，跨机使用 8 个。AG 按输入分片分配跨机 channel，AR 按每 8 个分片构成的一组及本地 GPU 编号轮换分配。这样可以约束机内线程块数量。此批 8-channel 文件每个 rank 最多 89 个线程块，依赖目标的最大编号为 59，满足[执行器](https://github.com/microsoft/msccl/blob/b23e9cd5dd63f82ee1c5aae7e0a2042079be903a/src/include/msccl.h#L6-L69)的 216 个线程块及有符号 8 位依赖编号约束。每份候选的每个 rank 都在所声明的全部通道上跨机发送和接收。每条通道全网累计的发送字节数相等。逻辑 channel 与网卡之间的映射由运行库决定。

**合成和验证**。在隔离源码副本中修改对称规划器以识别按 GPU 独立命名的同构交换端口，按分块分配通道，并在树版本中替换跨机阶段。保留 VeriCCL 的调度生成、XML 降低、约束检查、符号验证和修复流程。每个 case 以单线程、seed 0、最多两轮调优运行 `solve`，再用该输出的模型与 sidecar 独立运行 `verify`。

本次 72 个 case 都达到 `maximum_rounds`，共运行 144 轮修复，最终均保留各自初始候选。预测排名的差异来自算法族和参数枚举，没有把未采纳的修复计为性能收益。每个最终 XML 的 9 项符号检查均记录为 `valid`，包括缓冲区安全、因果关系、约束、覆盖、死锁、恰好一次、FIFO 顺序、中继合法性和 XML 一致性。另以 MSCCL v0.7.4 实际解析器逐 rank 读取，共 `36 × 16 + 36 × 32 = 1728` 个组合通过。模型检查、解析检查与 GPU 上的数值检查分别回答不同问题。

## 3　直接核验已有材料

只运行实验时无需重新合成，也无需在目标机安装 VeriCCL。以下命令在仓库根目录运行，使用 Python 标准库。

```bash
python3 nic/run.py verify
python3 synthesis/grid.py --nodes 2
python3 synthesis/grid.py --nodes 4
python3 synthesis/catalog.py
```

两条 `grid.py` 命令按传入参数重新生成配置，逐份比较 288 个配置文件的 SHA256。`catalog.py` 独立回放每份 XML，核对通道、原地缓冲区和不同轮数下的覆盖，最后核对[逐文件表](../docs/xml-table.md)和 [CSV](../xml/buffers.csv)。这些命令不会运行求解器。仓库提供调度、输入生成方法和验证摘要，未发布私有 VeriCCL 完整源码、完整模型、运行日志或 sidecar。若要重新运行独立的语义验证，需用下一节所述的兼容代码重新生成完整输出。

## 4　在独立的合成环境重新生成

仅用于有权限使用适配版本 VeriCCL 的 CPU 合成环境，与目标机四个容器的实测步骤分开。本次使用 Python 3.12.3、PySCIPOpt 6.3.0、dd 0.6.0、lxml 6.1.3、NumPy 2.5.4 及配套原生核心。先激活兼容的已有环境，从仓库根目录执行。

```bash
umask 077
SRC=/path/to/compatible/vericcl/source
WORK=$(mktemp -d "$HOME/nic-synthesis.XXXXXXXX")
(cd "$SRC" && find vericcl -name '*.py' | LC_ALL=C sort | xargs sha256sum | sha256sum)
sha256sum "$SRC/vericcl/native/libvericcl_core.so"
mkdir "$WORK/rail" "$WORK/tree"
cp -a "$SRC" "$WORK/rail/source"
cp -a "$SRC" "$WORK/tree/source"
python3 synthesis/generate.py "$WORK/rail/source" --adapt
python3 synthesis/generate.py "$WORK/tree/source" --adapt --tree
```

`SRC` 应为无旧任务输出的干净源码，规划器文件必须是真实副本，避免写入共享符号链接。`--adapt` 校验并只改私有副本中的 `vericcl/planner/symmetric.py`，每个副本执行一次。原始 Python 源码集合、本次原生库及适配版本的哈希如下，Python 集合按上面的命令计算。`original-grid` 对应早先的 1、2、4 channel 合成。当前 `--adapt` 生成 `extended` 版本，保留这三档的分配规则，新增 8 channel 分支。

```text
original  b75e859b3bdc5fa8a266f6fc87970cdfed96f8614c973ff813e2fac1a57502a6
native    58736d7a12a482f4fd2e837a1ea8ee90c7bb676279e6b9d3d5dafc78abb346bb
rail-original-grid  7783bdd1906f79e79af8e6b004983f0980b9825c0a2cef51ef74ac4bd931712a
tree-original-grid  437dce171ab287d0256229af2808edae59bd1dac589c6584d40aefc313d79ac6
rail-extended       b5f0d2db16d411c0c43228fe7d1c5d54d4e9f6094452a99ba1666759ae1b49d8
tree-extended       97cbff913adbaaf312b01a74fdd18eb6b8be671b975a0a01a7c0ab2504e99e7f
```

在各自的合成机上选对应规模。也可以在同一合成环境中串行运行两条命令。`grid.py` 逐个调用 `generate.py`，检查每次 `solve` 和 `verify` 的完成条件。

```bash
python3 synthesis/grid.py --nodes 2 --execute "$WORK"
python3 synthesis/grid.py --nodes 4 --execute "$WORK"
```

若只需复现单个 case，在尚未执行该 case 的新副本中改用以下命令。

```bash
python3 synthesis/generate.py "$WORK/rail/source" --nodes 2 --case ag 16 8
python3 synthesis/generate.py "$WORK/tree/source" --nodes 4 --case ar 128 4
```

`$WORK/<族>/source/examples/nic/input/` 保存输入与命令日志，`output/` 保存模型、sidecar、事件和验证结果。`$WORK/<族>/candidates/<规模>/<算子>/` 保存 XML 和摘要。与索引中同组文件哈希一致的结果使用对应编号，其他结果保留切片数和通道数命名，便于另行核验。合成程序拒绝覆盖已有 case。求解器、依赖或预算引起的 XML 哈希差异应作为新候选重新核验。

## 5　独立的 MSCCL 解析检查

在另有 CUDA 头文件、g++ 和 [MSCCL 对应提交](https://github.com/microsoft/msccl/tree/b23e9cd5dd63f82ee1c5aae7e0a2042079be903a)完整源码的 Linux 构建机中执行。仓库中的 [check_parser.cc](check_parser.cc) 调用上游函数，省去 GPU 初始化。假设使用 Bash，当前目录为本仓库根目录。

```bash
MS=/path/to/msccl/src
CUDA=/usr/local/cuda-12.8
D=$(mktemp -d "$HOME/nic-parser.XXXXXXXX")
cp -a "$MS/include" "$D/include"
cp "$MS"/graph/{topo.cc,topo.h,xml.cc,xml.h} "$D/"
cp synthesis/check_parser.cc "$D/"
python3 nic/prepare.py "$D/tests"
cp "$D/tests/src/nccl.h" "$D/"
(cd "$D" && g++ -std=c++14 -I. -Iinclude -I"$CUDA/include" -ffunction-sections \
  -fdata-sections -O2 -Wl,--gc-sections check_parser.cc topo.cc xml.cc -o check)
"$D/check" 16 xml/2x8/{ag,ar}/*.xml
"$D/check" 32 xml/4x8/{ag,ar}/*.xml
```

这里检查 XML 能否按每个 rank 解析、尺寸和 in-place 条件能否匹配。实际通信、运算结果和性能由目标机运行阶段验证。
