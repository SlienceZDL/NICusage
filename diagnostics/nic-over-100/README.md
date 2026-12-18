# 单向 NIC 利用率超过 100% 时怎样排查

适用于本仓库 2×8、4×8 的 RoCE 实验。以 [89f5f48 的分析代码](https://github.com/SlienceZDL/NICusage/blob/89f5f48884be10450cd84b997d7b37aeaef82648/nic/analyze.py#L63-L100)为基线。

**先看超限发生在哪个端口、持续多久，再决定哪些结果还能用。** 200 Gb/s 的逻辑 bond 在 4 ms 内对应 100,000,000 字节。超过这个值时，需要核对这批字节的归属、真实时间跨度和端口范围。一个短窗异常，无法单独证明链路持续过载，也无法直接判定整次调用无效。

| 观察到的现象 | 优先检查 | 下一步 |
|---|---|---|
| 右图蓝线或橙线数值为 150 | 纵轴是每口平均 Gb/s，150 Gb/s 对应 75% | 第 1 步核对列名 |
| 只有不足 4 ms 的末窗超限 | 尾窗长度、末次读取跨界、计数滞后 | 第 2、3 步对比两种分配和上下界 |
| 完整首窗或恰好 4 ms 的末窗超限 | 完整显示窗也可能含跨调用边界的采样段 | 第 3 步检查原始区间 |
| 调用中间频繁超限，邻窗偏低 | 计数可见时间、读取抖动、时间映射、窗口太窄 | 第 3、4 步检查相邻增量和多尺度结果 |
| 某个 bond 整段超限，全部端口均值正常 | 局部重复统计、设备映射、该口边界与时间跨度 | 第 3、5 步逐口比对 |
| 多口或整体长期超限 | 单位、分母、重复累加、时钟和统计对象 | 暂停该组利用率结论，执行第 4、5 步 |
| 使用现场旧版 `nic_sample.sh` | 除以指定的 sleep 间隔会放大速率 | 直接看[旧脚本修复](repair.md#shell) |

**交付内容**包括[只读回放](audit.py)、[可选的物理口核对](compare_ports.py)、[修复设计与上线验收](repair.md)及[离线测试](test_audit.py)。工具不改变原采集器、选优、验收和绘图逻辑。下面的数字示例来自合成数据，目标机的根因由实际记录判定。

## 0　先保留证据

- 遵循[原实验操作范围](../../README.md)。只在已有授权容器内处理数据。双机和四机的运行目录都在控制容器 gpu3 上。现场原始记录、内部地址、配置、凭据、诊断表都留在授权环境内。无需反向复制，也无需访问其他用户进程。
- 记录代码提交、规模、算子、算法、`key`、XML 哈希、`NCCL_BUFFSIZE`、重复编号、`run` 和异常端口。保留 `manifest.sha256`、`payload/manifest.json`、`selection.json`、`runs/` 与 `figures/`。核对空间后另建诊断目录。
- 先用 `audit.py`。原有 `nic/run.py … report` 会重新生成部分 CSV 和图，排查期间先不执行。不要覆盖 `accepted.json`、修改计数器、调整 LACP 或把数值强行截到 100%。
- 在**新导入且已审核的仓库根目录**运行。可将新仓库与旧实验目录并排放置，保留采集时用的旧版本。若版本不匹配，先找回与部署一致的控制脚本。取数入口和身份核对见[运行说明](../../docs/operations.md)。

## 1　定位指标与代表样本

左图是每个逻辑口的 TX 百分比，色条只显示到 100%，超限的原值保留在 CSV。右图是全体计算口平均 TX 速率，单位 Gb/s。单个 bond 的分母是 200 Gb/s。双机共有 8 个逻辑口，四机共有 16 个。每口的收发方向分开统计，空闲口也参与端口平均。`AlgBW` 是集合通信算法带宽，单位 GB/s，不能直接代入端口利用率。

| 文件或字段 | 含义 |
|---|---|
| `figures/summary.csv` | `representative` 是实际画图的调用 ID。每个方法按全程平均 TX 利用率排序取第 3 个样本。`median_TX_pct` 是 5 次调用的中位数。不同列的中位数可以来自不同调用 |
| `figures/{ag,ar}-measure.csv` | 每次采样一行。`max_display_pct` 是所有端口和显示窗中的最大值。`mean_tx_pct` 则是该次调用所有口的全程加权平均 |
| `over_100_count`、`over_100_full_windows` | 前者数所有超过 100% 的“端口 × 窗口”格子，后者只数完整 4 ms 的格子。两者相减得到短尾窗的异常格数。`summary.csv` 中的 `over_100_display_windows` 只针对代表样本，含短尾窗 |
| `figures/{ag,ar}-timeline.csv` | 代表调用的每窗起止时间和每口 `*_TX_pct`。`ALL8_TX_Gbps` 或 `ALL16_TX_Gbps` 是每窗端口平均。`mean_full_TX_Gbps` 是全程平均。表内 `r1` 等是重复编号 |
| `runs/<事件>/<run>/` | `stdout.txt` 保存原始记录。`200us.csv` 已按原规则分配字节，`counters.csv` 给出每口方向的总量与读取质量。`before.json` 和 `after.json` 用于核对环境 |

只有截图或 timeline 时，可先区分单位、位置和持续时间。缺少原始记录就无法区分同一窗内的更新延迟与跨界增量。失败尝试可能没有 `accepted.json`，按[失败记录定位方法](../../docs/operations.md)单独排查，不混入正式统计。

## 2　原样回放，确定异常范围

在 gpu3 的授权容器使用 Bash 和 Python 3.10 以上。离线工具仅需标准库。在仓库外使用空目录保存结果。下文的 `base` 是**已有实验**的基目录，按实际任务名替换，四机将 `scale` 改为 `4x8`。每一步成功后再继续。

```bash
umask 077
base=/root/nic-a100_01
scale=2x8
dir="$base/$scale"
tool=diagnostics/nic-over-100
test -r "$dir/payload/manifest.json" && test -r "$dir/selection.json"
df -h "$base"
out=$(mktemp -d "$base/tx-audit.XXXXXXXX")
printf '%s\n' "$out"
python3 -B "$tool/audit.py" "$dir" > "$out/summary.csv"
```

默认回放冻结选优表中的全部正式调用，覆盖每个方法每个算子的 5 次采样。`tune` 和 `control` 没有高频读数。只有试跑数据时可省略 `selection.json` 检查，单独运行 `python3 -B "$tool/audit.py" "$dir" --phase smoke`，后续命令也加 `--phase smoke`。完整阶段尚未结束时，用 `--run` 指定已验收的单次调用。

工具核对清单摘要、控制脚本版本、运行身份、所选 XML 和原始日志摘要，重新调用 [parse](../../nic/analyze.py) 复核采样与流量验收。随后从原始读数独立重建每口 4 ms 序列，对照原算法和验收字段。**退出码非零时丢弃本次不完整的输出**，核对版本、运行目录、缺失试验或变更的文件。此核对不替代完整的选优重放、实机库身份检查或源文件真实性审查。

按异常峰值降序列出调用。若要解释某张图，使用对应的 `representative`，避免误选其他四次重复。

```bash
python3 - "$out/summary.csv" <<'PY'
import csv, sys
with open(sys.argv[1]) as f:
    rows = sorted(csv.DictReader(f), key=lambda r: -float(r["old_max_pct"]))
for r in rows:
    if int(r["old_over"]):
        print(*(r[k] for k in ("run", "peak_port", "peak_part", "old_max_pct",
                               "old_mean_pct", "full_over", "interior_over", "tail_over")))
PY
```

`old_mean_pct` 是按时长加权、再跨口平均的全程数值。`full_over` 包含完整首末窗，`interior_over` 只计两侧都在调用内部的完整窗，`tail_over` 只计短尾窗。`untouched_over` 单独统计没有接触任何跨调用边界采样段的超限格数。`over_time_pct` 是旧口径超限格的时长之和除以“端口数 × 调用时长”再乘 100。`peak_start_ns` 相对本次全局调用开始。`boundary_fraction` 是所有口 **TX 和 RX 合计** 的跨界字节占比，不能用它单独判断某口的误差。

## 3　分解到单口、单窗、相邻两次读数

以下命令自动选中峰值最大的调用及端口。也可手动将 `run` 改成完整的 `representative`，`port` 改成对应口，例如 `g1:b2`。更改其中一项后要确认另一项与它匹配。

```bash
read -r run port < <(python3 - "$out/summary.csv" <<'PY'
import csv, sys
with open(sys.argv[1]) as f:
    r = max(csv.DictReader(f), key=lambda row: float(row["old_max_pct"]))
print(r["run"], r["peak_port"])
PY
)
python3 -B "$tool/audit.py" "$dir" --run "$run" --view ports > "$out/ports.csv"
python3 -B "$tool/audit.py" "$dir" --run "$run" --port "$port" --view windows > "$out/windows.csv"
python3 -B "$tool/audit.py" "$dir" --run "$run" --port "$port" --view intervals > "$out/intervals.csv"
```

1. **先看每个端口的全程值。** `ports.csv` 的 `old_mean_pct` 是单口值，`call_inner_pct`、`call_outer_pct` 是整段调用的采样归属范围。若 `call_inner_pct > 100`，单纯改变首尾分配不足以解决问题。若一个端口全程超限，其他端口空闲也可能把总体均值拉到 100% 以下。
2. 在 `windows.csv` 逐行看 `start_ns`、`end_ns`、`part`、`old_pct`、`uniform_pct`、`inner_pct` 和 `outer_pct`。`part` 为 `first`、`interior`、`last` 或 `tail`。仅有一个不足一窗的调用记作 `tail`，恰好一窗记作 `first`。同名 `*_B` 列是字节。`edge_intervals` 统计与这个窗有交集且跨调用起止的采样段数。即使位置为 `interior`，也可能与短尾窗共享最后一段读数。`uniform_at_peak_pct` 与原峰值处于同一格，`uniform_max_pct` 可在另一格。
3. 若 `edge_intervals=0`，两种分配相同（浮点尾差除外）。若 `old_pct > 100` 且 `uniform_pct ≤ 100`，该格对边界假设敏感，不能仅凭较低的值宣布修复。若 `inner_pct > 100`，即使只计完整落在窗内的采样段也超限，应检查计数可见时刻、单位、范围和时钟。`inner_over` 是这样的格数。上下界的假设见[修复方案](repair.md#bounds)。
4. 在 `intervals.csv` 找出与异常窗相交的采样段及其前后各两段。保留调用前后的观察区。检查 `delta_B` 是否先为 0 或偏小、随后跳增，`gap_ns` 和两端的 `*_read_ns` 是否同时增大。`sample_pct` 只是读数增量速率。重复读数可能来自真实空闲。单凭“零后突增”无法识别刷新周期。
5. 核对 `clock_max_width_ns` 和原始 `@@P`。在同一主机上用相邻 `@@D` 的本地中点差复算速率，与映射后间隔对比。固定偏移在同机差分中抵消，漂移会改变间隔，节点间偏移会影响全局起止与分窗。`max_read_ns` 是读取耗时，不能直接代替硬件计数滞后。审计摘要中这两个读取质量指标 `max_gap_ns`、`max_read_ns` 取与调用相交的 TX 段，原表同名字段可能覆盖更多方向或观察区。

## 4　检验窗口敏感性与字节总量

```bash
for ms in 1 2 4 8; do
  python3 -B "$tool/audit.py" "$dir" --run "$run" --view ports --width "$ms" \
    > "$out/ports-$ms.csv" || break
done
```

- 比较同一口在各窗宽下的峰值、持续时间和全程均值。窗数变化时比较超限格占比及超限时间占比，不能只比较格数。超限时间占比为该口所有超限窗的时长之和除以 `span_ns`。逐窗明细可将上面 `ports` 换成 `windows` 并换一个输出文件名。
- 改窗宽只改变显示分组，各估计方法自己的全程均值应保持不变。若短窗峰值随合并明显减小、累计字节守恒且全程正常，支持时间分辨率不足或局部归属误差。全程仍超限时，继续查单位、取数对象、实际时间和分母。不能仅通过放大窗口使峰值消失。
- 原流程依次检查调用两侧观察区、读取覆盖、TX 与 RX 全网总量、XML 实际跨机传输或 Ring 范围。核对 `tx_bytes`、`rx_bytes`、`payload_low/high`、`guard_bytes`。转发和协议开销会改变计数与算法有效载荷之比。全网总量通过不代表逐口每窗都有效。具体阈值见[测量定义](../../docs/method.md)。

## 5　必要时到发生异常的节点核对

仅在对应节点的既有授权容器内进行。`g1:b2` 对应 gpu1、bond2。双机时控制容器 gpu3 本身没有被测端口数据。先按[现场核查清单](../../docs/operations.md)确认设备身份，再执行下列只读命令。保留输出在容器内。

```bash
i=2
net="/sys/class/net/bond$i"
ib="/sys/class/infiniband/mlx5_bond_$i/ports/1"
cat "$net/speed" "$net/carrier" "$net/bonding/mode" "$net/bonding/xmit_hash_policy"
cat "$net/bonding/slaves" "/proc/net/bonding/bond$i"
cat "$ib/state" "$ib/link_layer" "$ib/rate" "$ib/gid_attrs/ndevs/3" "$ib/gid_attrs/types/3"
for s in $(cat "$net/bonding/slaves"); do
  cat "/sys/class/net/$s/speed" "/sys/class/net/$s/carrier"
  ethtool -i "$s"
  ethtool -S "$s" | grep -E '^[[:space:]]*(tx_bytes_phy|rx_bytes_phy):'
done
```

- 应是 `200000` Mb/s 的计算 bond、两个 `100000` Mb/s 成员、链路正常、802.3ad、layer3+4，活动聚合器有两个成员。核对两口的 Aggregator ID、MII、链路故障变化、LACP 同步和收发状态，有条件时核对交换机同一聚合组。RDMA 端口应 ACTIVE、Ethernet，GID 3 指向对应 bond 和 RoCE v2。单看 `carrier=1` 不足以证明两口都在转发。
- 原流程的 [probe.py](../../nic/probe.py) 已检查多项条件，但单次快照无法证明运行期间从未切换。比较同一调用前后和仪器独立记录。异常时停止该组比较，向管理员核实。单个成员接近满速、另一个空闲会降低聚合利用率，[流量哈希](https://docs.kernel.org/networking/bonding.html)本身不能让两条物理线持续超线速。
- 在独立的长时间稳定负载和空闲对照下，分别读取 RDMA 口和两个物理成员。若本机已有经审核的[compare_ports.py](compare_ports.py)，可运行 `python3 -B compare_ports.py 2 --seconds 10`。按实际脚本路径替换。该脚本只在本机读取两组快照，不产生测试流量。常规 `stage` 不分发此工具，若需在其他参与容器使用，沿用获准的单向导入流程。禁止在正式性能采样中并行加测。
- 两次快照均应位于稳定期。10 秒是示例，一次几十毫秒的集合通信无法用 10 秒平均值验证其瞬时峰值。各设备使用自身的实际中点间隔。`physical_sum_Gbps` 是两口发送速率之和，`start_spread_ms`、`end_spread_ms` 包含各端点三次读取的总跨度。应检查读取开销相对观测时长足够小，延长窗口并重复。若计数器缺失、重置、两次配置不一致，或无法确认物理口映射，记录为证据不足。不要用普通 `tx_bytes` 替补。
- 若物理计数正常而 RDMA 长窗明显偏高，核查固件、驱动、vport 与物理口映射及本机内部流量。若两边均持续偏高，先查时间、计数器别名、单位和端口去重，再由管理员用同区间交换机连接口的**入方向**字节核验主机 TX。协议层、计数粒度、更新时刻不同，数字未必完全相等。其他业务会污染归因，但同一真实出口的总流量仍受物理容量限制。

## 6　形成结论

在现场记录表中逐项填写。按[修复、复测与回退](repair.md)决定可发布范围。仅保留观察到的事实，把候选原因和仍缺的证据单独列出。

| 项目 | 应记录的内容 |
|---|---|
| 样本身份 | 版本、规模、算子、方法、XML 或 Ring、缓冲区、重复编号、端口、是否代表调用 |
| 异常范围 | 峰值、起止、时长、首末或内部、各宽度超限占比、单口及全口均值 |
| 时间证据 | 相邻增量、读取延迟、间隔、时钟范围、两种估计、采样上下界 |
| 容量与总量 | 聚合成员、计数单位、去重、TX/RX 及理论范围、独立物理或交换机对照 |
| 决定 | 可用统计量、暂缓的图或结论、已排除项、疑点、修复版本与复测结果 |
