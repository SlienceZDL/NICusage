# 运行环境与排障

[实验步骤](../README.md) · [测量定义](method.md)

## 1　先核对节点和线路

每台有两颗 Xeon Platinum 8369B、8 张 A100-SXM4-80GB 和 6 颗 NVSwitch。GPU 间显示为 NV12。按 PCI 总线排序后，每两张 GPU 就近连接一个计算用逻辑网卡，拓扑关系为 PXB。它们共享该网卡的端口带宽。

| NUMA | GPU 本地编号 | GPU PCI 总线号 | 邻近的 RDMA 设备 | Linux 接口 |
|---|---|---|---|---|
| 0 | 0、1 | 13、19 | `mlx5_bond_1:1` | bond1 |
| 0 | 2、3 | 48、4d | `mlx5_bond_2:1` | bond2 |
| 1 | 4、5 | 89、8e | `mlx5_bond_3:1` | bond3 |
| 1 | 6、7 | ad、b3 | `mlx5_bond_4:1` | bond4 |

网卡为 ConnectX-6 Dx，链路层为 Ethernet，每个计算 bond 使用 802.3ad 和 layer3+4，两条 100G 成员链路分担流量。一个流可能仅落在单个成员上。允许使用的设备集合与实际走流量的设备集合可以不同。驱动提供 NIC 图例时，[probe.py](../nic/probe.py) 自动核对 PXB 关系。图例不完整时请人工结合 `nvidia-smi topo -m` 与 `ibdev2netdev` 确认。

**与旧双机环境的主要区别**是本环境使用 RoCE v2 和 LACP。控制流量经管理口 bond0，数据面限定在 bond1–4。环境示例中的 HCA 列表含管理口，本实验排除它，避免漏记随之产生的计算流量。网卡允许集合由同一环境变量下发给所有 rank，实际路由仍由运行库选择。沿用目标机现有 MTU、GID、NUMA、HugePages 和链路配置。

以下只读命令可在各自的授权容器内进一步定位问题。只在容器内查看输出。

```bash
ip -brief -4 addr show
ibdev2netdev
rdma link show
df -h /dev/shm /root
ulimit -l
for i in 1 2 3 4; do
  dev="/sys/class/net/bond$i"
  port="/sys/class/infiniband/mlx5_bond_$i/ports/1"
  printf '\nbond%s\n' "$i"
  cat "$dev/speed" "$dev/carrier" "$dev/bonding/mode" "$dev/bonding/xmit_hash_policy"
  grep -E 'Number of ports|Slave Interface|MII Status|Speed' "/proc/net/bonding/bond$i"
  cat "$port/state" "$port/link_layer" "$port/rate"
  cat "$port/gid_attrs/ndevs/3" "$port/gid_attrs/types/3" "$port/gids/3"
  cat "$port/counters/port_xmit_data" "$port/counters/port_rcv_data"
done
```

应看到聚合速度 200000、链路就绪、两条活动成员、RDMA 端口 ACTIVE、GID 3 为相应 bond 的 IPv4 映射 RoCE v2。`check` 还要求工作目录剩余至少 1 GiB，参与节点的共享内存剩余至少 512 MiB，无计算进程，每卡显存已用低于 1024 MiB、瞬时使用率低于 5%。这些是本次运行的保守检查，后续空间仍需根据实际日志增长复查。

## 2　依赖和实际启动方式

| 组件 | 做法 |
|---|---|
| Ubuntu 22.04 容器 | root 在新建的私有目录操作，无需新建容器或修改系统环境 |
| GPU 驱动 | gpu1 的 550.163.01 与其余节点的 550.144.03 不同，逐次保存实际版本。对跨节点性能差异保留此因素 |
| CUDA 12.4 | gpu1、gpu3 默认 nvcc 为 13.1，gpu0、gpu2 为 12.4。构建脚本指定 `/usr/local/cuda-12.4` 和 `sm_80`，运行时检查 libcudart.so.12 |
| GCC | 只在 gpu3 使用系统 g++、make 和 nvcc 编译一次，再将同一对二进制分发给该规模的各节点。工作节点无需跟随默认 gcc 切换 |
| Open MPI 4.1.5 | 固定 `/usr/local/mpi/bin/mpirun` 及其 lib 目录。使用已授权 SSH 路径、禁用树形远程启动，不要求工作节点互相 scp |
| MSCCL v0.7.4 | 固定 `/mnt/agtest/msccl/build/lib/libnccl.so.2.12.12`。快照记录大小 87,778,856 字节。核对各端文件哈希、SONAME 链接、ldd、进程实际映射文件和通信器布局。系统和其他目录可能同时存在 NCCL 2.21 或 2.25 |
| nccl-tests v2.14.1 | [build.sh](../nic/build.sh) 使用仓库附带源码在独立目录生成两个测量程序，原 `/mnt/agtest/nccl-tests/build` 保持原样。运行无需在每台安装 VeriCCL、PyTorch、pandas 或 UCX |

在 gpu3 执行以下命令可查看构建依赖。若工具或路径与报告不符，先定位已有安装，避免修改共享目录。

```bash
/usr/local/cuda-12.4/bin/nvcc --version
/usr/local/mpi/bin/mpirun --version
/usr/bin/g++ --version
lib=/mnt/agtest/msccl/build/lib/libnccl.so.2.12.12
stat -Lc '%s %n' "$lib"
sha256sum "$lib"
readlink -f /mnt/agtest/msccl/build/lib/libnccl.so.2
```

[控制器](../nic/run.py) 生成并实际执行完整 mpirun 命令。[每 rank 包装程序](../nic/rank.py) 在同一容器中启动测试子进程、检查库和日志。关键参数如下，不需另行手工拼接。

| 用途 | 实际参数 |
|---|---|
| 排布 | `--host gpu1:8,gpu2:8 -np 16` 或 `--host gpu3:8,gpu2:8,gpu1:8,gpu0:8 -np 32`，配合 `--map-by ppr:8:node --rank-by slot --bind-to none` |
| 容器内启动 | `--allow-run-as-root --timeout 300`，`--prefix /usr/local/mpi`，工作目录为本次部署的 payload，SSH 端口 17997，使用已知主机密钥 |
| MPI 控制通信 | `--mca pml ob1 --mca btl tcp,self,vader --mca osc ^ucx --mca btl_tcp_if_include bond0 --mca oob_tcp_if_include bond0` |
| NCCL 数据通信 | `NCCL_SOCKET_IFNAME=bond0`、`NCCL_IB_DISABLE=0`、`NCCL_IB_GID_INDEX=3`、`NCCL_IB_HCA==mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1`。值开头的等号要求[精确匹配设备名](https://github.com/microsoft/msccl/blob/b23e9cd5dd63f82ee1c5aae7e0a2042079be903a/src/transport/net_ib.cc) |
| 算法 | `-x NCCL_ALGO=RING` 或 `-x NCCL_ALGO=MSCCL,RING -x MSCCL_XML_FILES`。后者通过环境传入一条部署后的绝对路径。两组均设 `NCCL_PROTO=Simple`。`-x NCCL_BUFFSIZE` 传递本轮的十进制字节数，见[逐 XML 配置](buffers.md) |
| 动态库 | 仅对子进程设置私有 `LD_LIBRARY_PATH`，测试进程额外用 `LD_PRELOAD` 指明实验库。`CUDA_DEVICE_ORDER=PCI_BUS_ID` |
| 测试 | `all_gather_perf` 或 `all_reduce_perf`，参数为 `-g 1 -d float -b 2G -e 2G -f 2 -w 10 -n 1 -c 1 -T 120`。AR 另设 `-o sum` |
| 日志 | `NCCL_DEBUG=INFO`，`NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,TUNING,ENV`。以本次运行标识和 rank 分开写文件 |

## 3　定位失败的那次运行

例如在 gpu3 查找双机 AG 的 NCCL 试跑。`launch.json` 包含完整参数和导出的环境变量，原始文件只保留在容器内。

```bash
dir="$base/2x8"
key=smoke-1-ag-NCCL-NCCL-b16777216
ls -lt "$dir/runs/$key"
cat "$dir/runs/$key"/*/launch.json
tail -n 30 "$dir/runs/$key"/*/stderr.txt
grep -E '^@@(T|N|Z|R) ' "$dir/runs/$key"/*/stdout.txt | head -45
```

每个 `runs/<阶段>-<轮次>-<算子>-<方法>-<XML标识>-b<缓冲区字节数>/` 保存不同随机后缀的尝试。成功后同级写入 `accepted.json`，续跑核对其对应的部署与原始输出。采样成功后有 `200us.csv` 和 `counters.csv`。`before.json`、`after.json` 保存前后环境及错误计数。失败中止时部分文件可能尚未生成。

每台参与容器保留本机 `$dir/debug/<运行标识>/<rank>.log`。请在该容器终端就地排查。双机时 gpu3 本身没有 rank 日志。`@@T` 是每个 rank 的时间、索引、错误数和 AlgBW，`@@N` 是网络日志核对结果，`@@P` 是校时，`@@R` 是 Ring 后继，`@@D` 与 `@@C` 是读数与条数，`@@Z` 标记批次结束。日志可能包含真实主机、内部地址等敏感信息，保留在原容器。

## 4　常见问题和恢复

| 现象 | 处理 |
|---|---|
| `unmarked container`、主机密钥失败、地址或主机重复、MPI 远程启动失败 | 回到授权终端核对别名、端口、`permit` 和挂载命名空间。容器重启或目标有变时重新确认身份，用新任务重建。无需绕过主机密钥检查或改全局 hosts |
| GPU busy、空间不足、背景流量、错误计数增长 | 暂停并等候空闲时段，复查设备和可用空间。若故障涉及系统或共享硬件，由管理员处理 |
| `plan` 报 XML 不匹配 | 核对规模、算子、Simple、in-place、范围上界、整除、scratch 和通信序列。2 GiB 恰好等于 `2147483648`，排他上界必须更大。换用正确生成的文件，保留原件 |
| 编译或加载失败 | 核对版本和依赖。构建输出中若有 `not found`，先排查预装 CUDA 12.4、MPI、MSCCL。不得以系统 NCCL 替换实验库，也不要改全局软链接 |
| `buffer mismatch`、`Simple buffer` 或 `loaded MSCCL plan` | 对照 `buffer-plan.csv`、`launch.json`、`payload/manifest.json`，核对字节值、通道、分块、实际库映射。勿手工覆盖工作进程的环境变量。若申请大缓冲区失败，先排查资源和日志，可用新任务的 `fixed16` 模式单独比较。不同策略单独报告 |
| `ABI`、`workIndex`、`no parser log`、`network fallback` 或 `#wrong` 非零 | 就地检查每个 rank 的日志及 `launch.json`。核对载入库、XML 匹配条件、HCA 和实际 rank 顺序。不要把回退结果归到指定算法 |
| `clock bounds`、`sampling too sparse`、`guard traffic` 或 `counter coverage` | 查看保留的时间戳、前后检查、活动链路和计数器刷新。等待独占且负载稳定的窗口重试。持续异常时停止这组比较，不要人为补点、截断异常值或放宽门限来通过 |
| Ctrl+C、MPI 超时或分发中断 | 确认本任务的 MPI 进程已经退出，节点没有残留占用。部署完整且输入不变时 `check` 后重跑原阶段。分发中断时新建任务，避免局部旧文件和新文件混用 |
| 清单改变或更换参数 | 不复用旧任务。脚本变更、修改选中的 XML 实体或换节点时，新建独立目录，重新部署和测量。部署后修改 `inputs.json` 不会替换已冻结的实验 |
| 只有绘图或文本哈希失败 | 选择已有绘图库环境，再运行 `report`。复制时保持 LF、单一表头、末尾换行和完整的最后一行，避免复制提示符。使用 `--text` 显示的哈希核对，磁盘原始 CSV 的换行形式可能不同 |

结束后保留本次目录供复核。控制器不安装服务、不自动清理磁盘，不会重设硬件或退出容器。回收前由使用者按授权核实各目录归属与保留期限。
