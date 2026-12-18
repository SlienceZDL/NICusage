# 按 XML 选择通道和 NCCL_BUFFSIZE

[逐份 XML 对照表](xml-table.md) · [CSV](../xml/buffers.csv) · [返回实验步骤](../README.md)

**先用下表试跑，再按实测选择**。设置变量的准确拼写是 `NCCL_BUFFSIZE`，单位为字节。仓库内的全部 XML 都能按此表查到。[逐文件对照表](xml-table.md)中，VeriCCL 原文件名的 `s` 表示输入片数，`c` 表示通道数。VeriCCL 新文件名的最后一个数字为组内编号，四机 TE-CCL 的 i2、i4 表示实例数。表中的设置适用于该行已有的所有 `c` 及算法族。外部 TE-CCL 和 SyCCL 文件从 XML 头读取 `nchunksperloop`，再按 K 列查表。

| K | 单个 chunk 大小 Q | 2×8 AG | 4×8 AG | 两种规模的 AR | 起测 NCCL_BUFFSIZE | 起测轮数 | 固定 16 MiB 时的轮数 |
|---:|---:|---|---|---|---:|---:|---:|
| 512 | 4 MiB | — | s16 | — | `8388608` | 1 | 1 |
| 256 | 8 MiB | s16 | s8 | — | `16777216` | 1 | 1 |
| 128 | 16 MiB | s8 | s4、TE-CCL i4 | s128、四机 TE-CCL i4 | `33554432` | 1 | 2 |
| 64 | 32 MiB | s4 | s2、TE-CCL i2 | s64、历史 F2、四机 TE-CCL i2 | `67108864` | 1 | 4 |
| 32 | 64 MiB | s2 | s1 | s32 | `67108864` | 2 | 8 |
| 16 | 128 MiB | s1 | — | s16 | `67108864` | 4 | 16 |
| 8 | 256 MiB | — | — | s8 | `67108864` | 8 | 32 |

## 1　为什么同样的 channel 需要不同大小的缓冲区

以 `xml/4x8/ar/vericcl-ar-4x8-7.xml` 为例。32 个 rank 各自有 2 GiB 待归约的数据。XML 将这段内存分成 128 个逻辑 chunk，每个 16 MiB。若设 `NCCL_BUFFSIZE=16777216`，执行器先对每个 chunk 的前 8 MiB 执行一轮调度，再处理各自的后 8 MiB。改为 `33554432`，每个 chunk 在一轮中处理完。8 个 channel 决定各次传输在哪条逻辑通道上执行，计算单块大小时无需再除以 8。

同一规模若换成 `xml/4x8/ag/vericcl-ag-4x8-4.xml`，每 rank 的输入是 64 MiB，分为 16 片，每片 4 MiB。全体 32 个 rank 的输出共有 512 个逻辑 chunk。此时 8 MiB 缓冲区就足够一轮覆盖。更大的缓冲区可能增加每条连接的显存或注册内存需求。多轮也有机会改善流水重叠，各 XML 的最高带宽应由实测确定。

## 2　如何计算每轮传输量

本实验固定 2 GiB、FP32、in-place、Simple。记 `S = 2147483648` 字节，`N` 为 rank 数，`K = nchunksperloop`，`B = NCCL_BUFFSIZE`。AllGather 的 S 是拼接后的输出，AllReduce 的 S 是每 rank 的输入。对 VeriCCL 调度，AG 的 `K = N × s`，AR 的 `K = s`。对[四机 TE-CCL](../xml/teccl/4x8/README.md)，AG 和 AR 都是 `K = 32 × instances`。对其他来源 XML 以实际 K 为准。

- 单个逻辑 chunk 的字节数 `Q = S / K`。预检要求 `S / 4` 能被 K 整除，AG 还要求 K 能被 N 整除。
- 每轮每个 chunk 的容量 `C = B / 2`。一次执行需要 `L = ceil(Q / C)` 轮。第 j 轮从 chunk 内偏移 `j × C` 开始，实际字节数为 `min(C, Q − j × C)`，j 从 0 到 L−1。若 Q 小于 C，容量剩余部分闲置。
- 本仓库的传输指令均为 `cnt=1`。若外部 XML 的一个 step 指定 `cnt=m`，执行器可合并相邻 chunk。每次最多合并 `A = min(71, max(1, floor(C / Q)))` 个，每轮该步分 `ceil(m / A)` 次，每次按实际合并数乘以本轮单块字节数。一次逻辑传输还可在协议内部拆分。
- `one_round_min_bytes = 2 × Q` 给出单个 chunk 在一轮内处理完的最小对齐容量。本批 K 和候选 B 均为 2 的幂，整轮覆盖或一次传完。表中最大 Q 若强行一轮完成，需要 512 MiB 缓冲区，远高于本次 64 MiB 的搜索上限。多轮本身符合执行语义。

这些计算对应 MSCCL v0.7.4 的[协议步数](https://github.com/microsoft/msccl/blob/b23e9cd5dd63f82ee1c5aae7e0a2042079be903a/src/include/msccl.h#L6-L14)、[AllGather 字节换算](https://github.com/microsoft/msccl/blob/b23e9cd5dd63f82ee1c5aae7e0a2042079be903a/src/misc/argcheck.cc#L44-L53)、[主机端分块和合并上限](https://github.com/microsoft/msccl/blob/b23e9cd5dd63f82ee1c5aae7e0a2042079be903a/src/enqueue.cc#L629-L711)、[设备端轮次和偏移](https://github.com/microsoft/msccl/blob/b23e9cd5dd63f82ee1c5aae7e0a2042079be903a/src/collectives/device/msccl_interpreter.h#L79-L154)及[网络代理传输次数](https://github.com/microsoft/msccl/blob/b23e9cd5dd63f82ee1c5aae7e0a2042079be903a/src/proxy.cc#L401-L433)。这里的轮数指执行器对同一个 chunk 的遍历次数。NCCL Ring 有独立的分块循环，相应字段留空。

## 3　怎样在目标机拿到每份文件的实测值

遵循[首页的容器操作边界](../README.md)。在 gpu3 的仓库目录填写 `inputs.json`。首次部署前即可执行下列只读命令，查看 TE-CCL、SyCCL、自备 XML 和本仓库候选的实际分块与设置。

```bash
python3 nic/run.py 2 plan
python3 nic/run.py 4 plan
```

双机和四机的外部 XML 路径可以分阶段填写。某个规模还未填好时只运行已配置的那一条。`plan` 中 `NCCL_BUFFSIZE` 为起测字节值，`MiB/rounds=4/8,8/4,16/2,32/1` 表示从 4 到 32 MiB 分别需要 8、4、2、1 轮。控制器会执行 `-x NCCL_BUFFSIZE`，每次启动只给所有 rank 传同一个整数。无需在 shell 中额外 export。每次在新通信器上设置，每个 rank 核对 MSCCL 解析出的通道数、分块数及 Simple 缓冲区。

**默认调优范围**。`buffer_policy` 设为 `"auto"`。逐份 XML 从 4、8、16、32、64 MiB 中选取不超过 `2 × Q × max(cnt)` 的档位，保留 4 MiB 下限和 16 MiB 统一对照。起测值将 `2 × Q` 限制在 4 到 64 MiB 之间，优先减少轮数。Ring 固定 `NCCL_ALGO=RING`，以 16 MiB 试跑，调优同样覆盖五档。若要在统一缓冲区下比较，先用新的 `NIC_JOB` 并将 `buffer_policy` 改为 `"fixed16"`。只跑逐文件起测值可设 `"start"`。

**预算与比较范围**。`VeriCCL` 设为 `"auto"` 时评测全部 1、2、4、8 channel 候选。设为 `"4+8"` 时，只对 4、8 channel 的 VeriCCL 文件调优，每个规模保留 5 份 AG 和 9 份 AR。外部算法继续使用指定文件。假设每种规模的四份外部 XML 各测五档，F2 关闭，前者需双机 634、四机 613 次启动，后者需双机 328、四机 319 次启动。实际以 `plan` 为准。

按首页依次执行 `check`、`stage`、`smoke`、`tune`。例如双机调优结束后，在 gpu3 查看下列结果。

```bash
dir="/root/nic-$NIC_JOB/2x8"
cat "$dir/best-by-xml.csv"
cat "$dir/best-by-channel.csv"
cat "$dir/selection.json"
```

| 文件 | 作用 |
|---|---|
| `buffer-plan.csv` | 按部署文件名和哈希列出每个缓冲区的精确字节值、chunk 数、轮数、最后一轮字节数和合并上限 |
| `tuning.csv` | 各组合三次不采样的 in-place AlgBW 中位数、最小值、最大值，单位 GB/s |
| `best-by-xml.csv` | 每份 XML 单独选出的 `NCCL_BUFFSIZE`，包括外部 TE-CCL、SyCCL 和可选 F2 |
| `best-by-channel.csv` | 按算子和 VeriCCL 的 channel 数列出最优 XML、缓冲区及中位带宽 |
| `selection.json` | 每种方法的最终设置、全部调优分数及证据哈希。后续五次正式测试和一次无采样对照锁定这些设置 |

每个组合必须完成三次并通过数值、运行库和网络检查。按中位 AlgBW 降序，完全相同时优先较小缓冲区，再按原候选标识 `key` 的字典序排序。若多个候选的差距落在重复波动内，保留全部比较数据，并在独占时段复测。正式图使用独立测量的数据。

## 4　正确性证据与边界

VeriCCL 在合成时统一使用 16 MiB 的 runtime 输入，完成符号检查和独立 `verify`。可在仓库根目录执行 `python3 synthesis/catalog.py`，对随仓库交付的 72 份 VeriCCL 候选、历史 F2 和 4 份四机 TE-CCL XML 运行下列独立检查。

1. 按每个线程块的执行顺序、显式等待、同一发送端与接收端及 channel 的 FIFO 建图。检查等待目标确实发布完成标志。加入每条流最多两个未释放传输的有界 FIFO 依赖后，检查图仍然无环。
2. 对本批 `cnt=1` 的指令按原地地址别名回放数据，区分 scratch 和输入输出。检查读写次序、未初始化读取、AG 输出位置及 AR 每个来源恰好贡献一次。
3. 对 340 个组合（VeriCCL 317 个、历史 F2 5 个、四机 TE-CCL 18 个）检查主机端和设备端轮数一致、每个 chunk 字节范围无遗漏和重叠、全网字节数守恒。每轮使用相同的指令图和独立的 chunk 内区间，跨轮的线程块顺序与 FIFO 边向后续轮次推进。逐份记录每条逻辑 channel 的全网发送量。

这是针对当前指令子集和抽象 FIFO 的离线检查。外部 XML 在 `plan` 时接受结构和尺寸预检。所有设置在目标机还要检查实际算法命中、`#wrong=0`、rank 映射、传输路径及错误计数。硬件调度、内存余量、RoCE 拥塞和测得带宽以目标机为准。改变消息大小、数据类型、协议或 MSCCL 版本需要重新计算并验证。
