# TE-CCL 四机 AllGather 和 AllReduce

每台机器使用 8 个连续 rank，共 32 个 rank。每个实例使用一个独立 channel。合成采用已有的 A100 四机配置，未按目标集群重新设置拓扑或链路参数。

| 实例数 | AllGather | AllReduce | channel 数 | nchunksperloop | 单个 chunk | 起测 NCCL_BUFFSIZE（字节） |
|---:|---|---|---:|---:|---:|---:|
| 2 | [teccl-ag-4x8-i2.xml](teccl-ag-4x8-i2.xml) | [teccl-ar-4x8-i2.xml](teccl-ar-4x8-i2.xml) | 2 | 64 | 32 MiB | `67108864` |
| 4 | [teccl-ag-4x8-i4.xml](teccl-ag-4x8-i4.xml) | [teccl-ar-4x8-i4.xml](teccl-ar-4x8-i4.xml) | 4 | 128 | 16 MiB | `33554432` |

## 运行设置

沿用[仓库测试条件](../../../README.md)，协议为 Simple，数据类型为 FP32，原地执行。AG 每个 rank 输入 64 MiB，拼接后输出 2 GiB。AR 每个 rank 归约 2 GiB。每轮每个逻辑 chunk 最多传输 `NCCL_BUFFSIZE / 2`，表内起测值均可一轮覆盖。统一用 16 MiB 缓冲区时，i2 需 4 轮，i4 需 2 轮。更小的缓冲区可能改善流水重叠并节约显存，详见[各档轮数](../../../docs/xml-table.md)。

从仓库根目录运行 `realpath xml/teccl/4x8/*.xml`，将选定的两个绝对路径写入 `inputs.json` 的 `4x8.ag` 和 `4x8.ar` 下的 `TE-CCL` 字段。每个字段一次选一份文件。设置好同规模的其他算法后，用 `python3 nic/run.py 4 plan` 查看实际参数。`buffer_policy=auto` 会搜索所选文件的缓冲区大小。比较两种实例数时分别使用独立的实验目录。

## 生成与复核

1. 输入为 `teccl/examples/sample_inputs/a100-n32.json`。`chassis=4`，每个 rank 一个初始 chunk，使用 FASTEST_LINK 与迭代求解。仅在配置副本中重定向 `schedule_output_file`。求解得到 7 个 epoch，32 个源各有 31 个远端需求。去重后的 992 次传输与 `7-Flows` 一一吻合。
2. [转换程序](../../../synthesis/export_teccl_4x8.py)通过 msccl-tools 生成 XML。AG 正向执行调度。AR 在同一个程序内逆序反转 AG 的每条边，执行 ReduceScatter，再正向执行 AG。两个阶段复用实例的 channel。生成依赖前，转换程序按相同的传输次序排列每对收发线程块，避免归约与分发共用 FIFO 时发生顺序错配。
3. 在已有 msccl-tools 环境中，用 `python3 synthesis/export_teccl_4x8.py /path/to/ag32.json /path/to/new-output` 从保留的 TE-CCL 调度重新导出四份文件。程序核对路径、收发顺序、操作类型和每个实例的 chunk 偏移，执行 `Check()` 和依赖检查，拒绝覆盖已有 XML。独立复核可运行 `python3 synthesis/catalog.py`。按[解析检查说明](../../../synthesis/README.md)编译后，执行 `"$D/check" 32 xml/teccl/4x8/*.xml`。

### 来源与验证范围

- TE-CCL 基准提交为 `c128bf241e5b8bf6ce816b2fe5b8000baacb7c44`，使用合成机现有的 A100 拓扑实现和配置。Gurobi 12.0.3，Python 3.12.3。msccl-tools 提交为 `030a750fc56e03fb863ffe48268672d84d4cdc7b`。
- 原始配置 SHA256 为 `f546fcb97294559a6e8e2bf0e6ff9001f75e10b76256f7e696663883b93736fe`。本次求解产生的调度 JSON 的 SHA256 为 `377efd74c1301dc274e79e4b97c01dd541eae877c02a93f7cacf3bbb8e7c7a3f`。再次求解可能得到不同的可行解，调度 JSON 中也含求解时间。仓库保留 XML 和转换代码，原始输入与调度保留在合成机。
- 4 份文件均通过 MSCCL v0.7.4 的 32 个 rank 逐一解析。独立回放核对了数据来源、AR 每个来源恰好归约一次、依赖、有限 FIFO 及 18 个文件与缓冲区组合的字节覆盖。验证范围为 CPU 离线检查，目标机上的 GPU 数值结果和最佳配置仍需实测。
