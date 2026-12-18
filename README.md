# 2 GiB 集合通信的 NIC 利用率实验

在已有 A100 容器中比较 **NCCL Ring、TE-CCL、SyCCL、VeriCCL**。每种规模单独生成 `AG-NIC.pdf` 和 `AR-NIC.pdf`，共 4 张主图。每个算法占一行，左侧是各计算网卡的发送利用率热力图，右侧是每块网卡的平均发送速率及全程均值。另存 PNG、逐窗数据、独立重复数据与选择记录。

| 规模 | rank 顺序，每台连续 8 个 | 每张图的网卡数 | AllGather 每个 rank 的输入 → 输出 | AllReduce SUM 每个 rank 的输入 → 输出 |
|---|---|---:|---|---|
| 2×8 | gpu1、gpu2 | 8 | 128 MiB → 2 GiB | 2 GiB → 2 GiB |
| 4×8 | gpu3、gpu2、gpu1、gpu0 | 16 | 64 MiB → 2 GiB | 2 GiB → 2 GiB |

两种规模都由 **gpu3 容器**启动。双机时 gpu3 只编译、分发、启动、收集 MPI 标准输出和绘图，不占它的 GPU。先跑通双机，再等四台都可用时跑四机。两组任务会共用 gpu1 和 gpu2，请串行运行。

**最短执行顺序**为标记容器 → 导入仓库 → 在 gpu3 填写 XML 路径 → 对每个规模依次执行 `plan`、`check`、`stage`、`all`、`report`。下文把第一次双机试验分开执行，便于及早发现环境差异。

## 0　操作范围与证据

- **只在本人已获授权、已手动登录的现有容器中执行下文命令**。容器外仅可用 `nvidia-smi` 等低权限只读指令。容器共用宿主网络，root 权限不会隔离硬件影响。只在获准独占本次 GPU 和计算网络的时间段执行。运行会占用每个参与节点的 8 张 GPU、CPU 和 RoCE 带宽。发现其他任务、盘满、端口异常或节点身份不明时停止，等资源释放。不要杀其他进程、清理他人文件、改 hosts、驱动、网络、SSH 配置、共享软件、容器参数或宿主机设置。
- **文件只进不出**。只向 gpu3 导入审核过的材料，集群内只由 gpu3 向参与容器单向 scp。检测结果和实验数值通过集群内 SSH 标准输出、MPI 与 mpirun 标准输出汇集。脚本没有反向 scp 或对外上传步骤。结果保留在授权容器内。确需在本地重绘时，只能按第 6 节人工审阅、复制允许带出的数值文本。禁止外传原始文件、压缩包、日志、凭据、内部地址、XML 或任意文件的编码内容。
- 以 2026-12-17 的环境快照设计。节点占用、路径、挂载、动态库与网络必须现场复查。快照中 gpu1、gpu2 空闲，gpu0 忙且磁盘紧张，gpu3 的 GPU 0、1 有占用。控制器的检查无法替代任务排期或排除同时发生的其他网络流量。
- 本仓库提供 72 份 VeriCCL 候选，只枚举 1、2、4、8 个 channel。两种规模都先试跑 4、8 channel，再在目标机按 **in-place AlgBW 中位数最大** 选择 XML 和缓冲区。可直接查[逐份 XML 起测值和轮数](docs/xml-table.md)、[CSV](xml/buffers.csv)及[选取依据](docs/buffers.md)。尚无这四台机器的实测排名、最终利用率或 GPU 正确性结论。见[合成记录与复现](synthesis/README.md)和[测量定义与验证范围](docs/method.md)。
- 原双机 AG 图有四行，AR 图另有一行 VeriCCL F2。这里按四算法需求默认各画四行。若要复现参考 AR 的五行布局，可在第 3 节启用独立的 F2 对照。新图使用实际节点、端口和时间范围，四机保留全部 16 行。参考图的数值不会作为实验数据载入。

## 1　逐个标记已授权的容器

先登录 gpu3、gpu1、gpu2 的授权容器。四机阶段再登录 gpu0 的授权容器。确认 `/root` 下的新工作目录是该容器私有、可执行、非共享的空间。每台先看以下输出，核对登录身份、设备、磁盘和挂载。

```bash
id -u
hostname
readlink /proc/self/ns/mnt
findmnt -T /root
df -h /root /dev/shm
nvidia-smi
nvidia-smi topo -m
```

在**每个容器内分别**执行下面的代码。所有容器使用同一个新任务名，把 `MY_GPU` 改成当前容器对应的 `gpu3`、`gpu1`、`gpu2` 或 `gpu0`。新任务名限 3–32 个英文字母、数字、下划线和短横线。同一次任务的同一个容器只创建一次标记，若目录已存在请先核对是否要续跑。

```bash
umask 077
export NIC_JOB=a100_01
export MY_GPU=gpu3
base="/root/nic-$NIC_JOB"
mkdir -m 700 "$base" &&
  printf '%s %s\n' "$MY_GPU" "$(readlink /proc/self/ns/mnt)" > "$base/permit"
cat "$base/permit"
```

在 gpu3 检查现有 SSH 配置。只使用已确认通往授权容器的 `gpuX` 别名和已信任主机密钥，端口为 17997。请核对最终解析的地址与相应容器的 bond0，尤其注意旧 FQDN 映射。不要向未确认的目的地发送命令或接受未知密钥。

```bash
for h in gpu1 gpu2 gpu0; do
  ssh -G -p 17997 "root@$h" | grep -E '^(hostname|user|port|proxyjump|proxycommand) '
  getent ahostsv4 "$h" | head -1
done
```

`ssh -G` 仅展开配置。后面的 `check` 在写入远端文件之前会核对容器标记、挂载命名空间和网络身份。容器重启或身份变化后，重新确认并创建新任务。

## 2　在 gpu3 准备材料和绘图环境

后续命令均在 **gpu3 已授权容器** 的 Bash 终端运行，另有注明的除外。建议固定已经在外部审阅过的 Git 提交。将下方占位符替换为该提交的 40 位 SHA，再下载公开源码归档。归档不带 Git 远端配置。若容器不允许访问 GitHub，使用已批准的单向导入渠道，把同一份 `NICusage.tar.gz` 放在 `$base` 下，跳过下载。

```bash
umask 077
export NIC_JOB=a100_01
base="/root/nic-$NIC_JOB"
export MPLCONFIGDIR="$base/mpl"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
REV='REPLACE_WITH_APPROVED_40_HEX_COMMIT'
[[ "$REV" =~ ^[0-9a-f]{40}$ ]] && test ! -e "$base/NICusage.tar.gz" &&
  curl -fLsS "https://github.com/SlienceZDL/NICusage/archive/$REV.tar.gz" -o "$base/NICusage.tar.gz"
```

解包一次。每一步成功后再进入下一步。重新登录只需恢复上述环境变量和 `base`，再进入已有目录。

```bash
mkdir -m 700 "$base/NICusage" &&
  tar --strip-components=1 -xzf "$base/NICusage.tar.gz" -C "$base/NICusage" &&
  cd "$base/NICusage" &&
  sha256sum --quiet -c SHA256SUMS &&
  python3 nic/run.py verify
python3 -c 'import sys, numpy, matplotlib; print(sys.executable, sys.version, numpy.__version__, matplotlib.__version__)'
python3 -m unittest discover -s tests -v
```

`verify` 核对四组 VeriCCL 候选 XML 的结构、哈希和验证记录，依次应看到 14、22、14、22。`verify`、单元测试、`plan` 都不会连接工作节点。控制器使用当前 `python3`，推荐 3.10 或以上。若当前解释器缺少 Matplotlib 或 NumPy，在已有、获准的 Python 环境中选择包含两者的解释器。节点报告中的版本为 Matplotlib 3.9.3、NumPy 2.1.3。绘图采用无窗口后端，无需 pandas。工作进程只使用 `/usr/bin/python3` 标准库。

若已有获授权使用的 Times New Roman 常规和粗体 TTF，可在绘图前设置 `export NIC_FONT_DIR=/已有的字体目录`。程序优先选用 Times New Roman，再尝试 Liberation Serif 和 DejaVu Serif，并打印实际字体。字体不同会改变字形和字宽。

## 3　只在 gpu3 指定 XML

```bash
cd "$base/NICusage"
cp -n inputs.example.json inputs.json
vi inputs.json
```

将 [inputs.example.json](inputs.example.json) 中 8 个 `/REPLACE/...` 分别改成 **gpu3 容器内可读的绝对路径**。双机可以先填 `2x8` 的 4 个路径，四机部署前再填 `4x8`。输入应是可信的、为当前 rank 顺序设计的 MSCCL v0.7.4 XML。每个算子中各算法文件须能区分。脚本保留原文件。随仓库提供的 VeriCCL XML 在部署时沿用编号文件名，外部文件复制到工作目录并使用固定名称。

**四机 TE-CCL** 可直接使用[仓库内的 4 份 XML](xml/teccl/4x8/README.md)。在仓库根目录执行 `realpath xml/teccl/4x8/*.xml`，把所选 AG、AR 的绝对路径分别填入 `4x8.ag`、`4x8.ar` 的 `TE-CCL` 字段。`i2` 为 2 个 channel，`i4` 为 4 个。`python3 synthesis/catalog.py` 可离线回放这 4 份文件及仓库内全部 VeriCCL XML。

VeriCCL 文件名按 `vericcl-算子-规模-编号.xml` 组织，如 [vericcl-ag-2x8-1.xml](xml/2x8/ag/vericcl-ag-2x8-1.xml)。四组从 1 分别编号，沿用原参数表顺序。两种规模的 AG 各为 1–14，AR 各为 1–22。双机 AR 另有 [23 号历史 F2](xml/vericcl-ar-2x8-23.xml)，只作可选对照。编号仅用于标识文件，通道数、原文件名和缓冲区见[逐文件对照表](docs/xml-table.md)。

| 字段 | 配置和用途 |
|---|---|
| 顶层字段 `buffer_policy` | 默认 `"auto"` 为每份 XML 和 Ring 分别调优。`"fixed16"` 统一用 16 MiB 以复现原来的缓冲区条件。`"start"` 只测试每份文件的起测值，适合缩短初筛 |
| NCCL | 无需填写。mpirun 显式传 `-x NCCL_ALGO=RING`，不加载 XML |
| TE-CCL、SyCCL | 各填该规模、算子对应的 XML 绝对路径 |
| VeriCCL | 保留 `"auto"`，按实测选择。若只比较 4 和 8 个 channel，将该项改成 `"4+8"`。也可直接填对应的文件名（如双机 AG 的 `"vericcl-ag-2x8-1.xml"`）、[索引](xml/index.json) 中的原候选标识或 XML 绝对路径，只评估这一份 |
| VeriCCL-F2 | AR 默认 `null`。双机可填 `"historical"`，用参考实验的 16-rank F2 文件重新实测。四机只有在另有相符的 32-rank F2 XML 时才填绝对路径。启用后同时输出五行 `AR-NIC.pdf` 和四行 `AR-NIC-4.pdf` |

```bash
python3 nic/run.py 2 plan
```

逐项确认算子、路径、SHA256、节点顺序、起测 `NCCL_BUFFSIZE` 字节值及 `MiB/rounds` 列出的缓冲区和轮数。例如 `16/2` 表示 16 MiB 缓冲区下每个 chunk 分两轮处理。`plan` 首行给出该配置的实际启动次数。`plan` 和 `stage` 可加 `--config /绝对路径/配置.json`。每份 XML 要求 1、2、4 或 8 个 channel、`inplace="1"`、`proto="Simple"`、正确的 `ngpus` 和 `coll`，满足 `minBytes ≤ 2147483648 < maxBytes`。程序检查分块整除、缓冲区边界、通信对和依赖索引等。若失败，请换用与该任务匹配的调度。单改 `inplace`、rank 数或字节范围无法证明兼容性。

## 4　先完成 2×8

每条命令成功后再执行下一条。`check` 不运行 CUDA 工作负载。`stage` 只在 gpu3 的私有目录编译，然后向 gpu1、gpu2 分发校验过的运行包。每个规模只部署一次。

```bash
python3 nic/run.py 2 check
python3 nic/run.py 2 stage
python3 nic/run.py 2 smoke
```

默认试跑涵盖两个算子的 10 个组合。每个算子覆盖 Ring、TE-CCL、SyCCL 和 VeriCCL 的 4、8 channel 各一份。试跑后可用 `cat "$base/2x8/buffer-plan.csv"` 查看所有缓冲区设置。逐个看到 `Accepted` 后再开展完整实验。若失败，按[排障表](docs/operations.md)检查。试跑已经执行完整 2 GiB 通信和计数验证，结果独立存放。

```bash
python3 nic/run.py 2 tune
cat "$base/2x8/best-by-channel.csv"
cat "$base/2x8/best-by-xml.csv"
python3 nic/run.py 2 measure
python3 nic/run.py 2 report
```

`tune` 对每个 XML 与缓冲区组合做 3 次不采样测试。Ring 固定算法，只调缓冲区。每个算子、每种方法分别按 AlgBW 中位数选出配置。`measure` 锁定入选的调度和缓冲区，分 5 轮交错采集各算法，再做 1 轮关闭采样的对照并自动出图。`report` 从保留的原始测量记录重新计算并核对结果，无需再次通信。也可在 `stage` 成功后用 `python3 nic/run.py 2 all` 依次执行试跑、选优、测量和首次绘图，最后再执行 `2 report` 复核。

## 5　四台都空闲时运行 4×8

确认 gpu0 的授权标记已创建、gpu3 也可使用全部 GPU，填完 `inputs.json` 的 `4x8` 部分。四机独立部署、独立选优，使用全部 32 个 rank。

```bash
cd "$base/NICusage"
python3 nic/run.py 4 plan
python3 nic/run.py 4 check
python3 nic/run.py 4 stage
python3 nic/run.py 4 smoke
python3 nic/run.py 4 all
python3 nic/run.py 4 report
```

在同一任务中，已有验收记录的试跑会被读取并核对。默认全量模式约需 **600 次独立 MPI 启动/规模**，包含 10 次试跑、3 轮选优、40 次正式采样、8 次对照。若 4 份外部 XML 各测 5 档且关闭 F2，双机为 634 次，四机为 613 次。启用历史 F2 增加 22 次。请以 `plan` 的实际计数安排独占时间和磁盘空间。需要缩短时，优先保留 `"4+8"` 和 `"auto"` 缓冲区策略。中断后，先确认没有残留作业，执行 `check`，再从原命令续跑。修改已部署的脚本、XML 或节点安排要换新任务名。部署中途失败也请使用新任务名，保留旧目录排查。

## 6　核对图和表，按需复制数值文本

```bash
for scale in 2x8 4x8; do
  dir="$base/$scale"
  ls -lh "$dir/figures/"*.pdf
  cat "$dir/figures/summary.csv"
done
```

| 路径，相对 `$base/2x8` 或 `$base/4x8` | 要核对的内容 |
|---|---|
| `buffer-plan.csv`、`best-by-xml.csv`、`best-by-channel.csv` | 逐档配置、每份 XML 的实测首选缓冲区、VeriCCL 各通道数的最佳配置。`NCCL_BUFFSIZE` 以字节计 |
| `payload/manifest.json`、`selection.json`、`tuning.csv` | 输入、程序、库的哈希、实际胜者和全部调优分数。用 `selection.json` 中的 `file` 列定位 `payload/` 下的胜出 XML，`key` 保留原候选标识 |
| `figures/AG-NIC.pdf`、`figures/AR-NIC.pdf` | 每个算法一行，横轴从该次正式调用开始。图按真实持续时间绘制 |
| `figures/summary.csv` | 默认 8 个数据行。核对 XML、通道数、`NCCL_BUFFSIZE` 和轮数。各列的中位数独立计算。`representative` 指实际绘制的那次调用，`plotted_AlgBW_GBps` 与 `plotted_ms` 对应该次 |
| `figures/{ag,ar}-measure.csv`、`figures/{ag,ar}-control.csv` | 各算法 5 次采样和 1 次无采样对照。检查计数范围、异常窗口和采样扰动 |
| `figures/{ag,ar}-timeline.csv` | 画图所用的逐窗百分比、端口平均速率、全程均值 |

**如需在外部本地重绘**，在 gpu3 终端一次只打印一张图的数值文本。下例为双机 AR，把 `n` 换成 `4`、`op` 换成 `ag` 即可组合另外三张图。

```bash
n=2
op=ar
python3 nic/plot.py "$n" "$op" "$base/${n}x8/figures/$op-timeline.csv" --text
```

程序先检查列名、行数所代表的算法集合、窗口连续性、端口平均值和时间加权均值，再按固定字段生成仅含算法、重复序号、时间、逻辑端口和速率的 CSV 文本。人工确认内容符合授权，另记下终端显示的 `SHA256 (LF)`。仅复制从 `algorithm,run,...` 开始到最后一个数据行的文本，不复制哈希行、提示符或折行符。禁止通过网络传出文件。

以下命令只在**外部本地**同版本仓库执行。每个规模用单独目录。把下面的提示行完整替换为手动粘贴的内容。比较重新生成的文本哈希与上一步的 **LF 哈希**，两者完全一致再画图。

```bash
n=2
op=ar
mkdir -p "results/${n}x8"
file="results/${n}x8/$op-timeline.csv"
cat > "$file" <<'NIC_TABLE'
在此粘贴含表头的完整数值文本
NIC_TABLE
python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$file"
python3 nic/plot.py "$n" "$op" "$file" --out "results/${n}x8"
```

## 深入核查

- [单向 NIC 利用率超过 100% 的排查与修复](diagnostics/nic-over-100/README.md)提供原始读数的只读回放、跨窗对照、物理端口核对和修复验收步骤。
- [方法与验收](docs/method.md)说明数据边界、为什么使用 RDMA 计数器、200 Gb/s 分母、采样误差、代表样本和参考图对照。
- [运行环境与排障](docs/operations.md)说明启动参数、依赖、逐次记录和恢复办法。
- [合成与复现](synthesis/README.md)说明候选空间、离线建模、验证、修复、重建指令和目标机选优的区别。
- [第三方源码说明](vendor/README.md)给出上游提交和许可证。
