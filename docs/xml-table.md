# 每份 XML 的 NCCL_BUFFSIZE

[参数原理和实测步骤](buffers.md) · [完整 CSV](../xml/buffers.csv) · [实验首页](../README.md)

适用于 2 GiB、FP32、in-place、Simple。起测值按字节传给 NCCL_BUFFSIZE，实际选择见目标机的 best-by-xml.csv。
K 为 nchunksperloop，Q 为每个逻辑 chunk 的 MiB 数。最后一列按缓冲区 MiB → 每个 chunk 的执行轮数列出调优组合。
VeriCCL 每个算子和规模单独从 1 编号。编号沿用原表顺序，原文件名可用于对照合成参数。双机 AR 的 23 号是单独的历史 F2 对照。
16 MiB 作为统一对照保留。VeriCCL 优先列出 4、8 channel。[四机 TE-CCL](../xml/teccl/4x8/README.md) 的 i2、i4 直接表示实例数。表中的轮数与求解器修复轮数相互独立。

## 2×8 AG

| XML | 原文件名 | channel | K | Q (MiB) | 起测字节 | 起测轮数 | 候选 MiB → 轮数 |
|---|---|---:|---:|---:|---:|---:|---|
| [vericcl-ag-2x8-1.xml](../xml/2x8/ag/vericcl-ag-2x8-1.xml) | rail-s16-c4.xml | 4 | 256 | 8 | `16777216` | 1 | 4→4, 8→2, 16→1 |
| [vericcl-ag-2x8-2.xml](../xml/2x8/ag/vericcl-ag-2x8-2.xml) | rail-s8-c4.xml | 4 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ag-2x8-3.xml](../xml/2x8/ag/vericcl-ag-2x8-3.xml) | rail-s4-c4.xml | 4 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ag-2x8-4.xml](../xml/2x8/ag/vericcl-ag-2x8-4.xml) | rail-s16-c8.xml | 8 | 256 | 8 | `16777216` | 1 | 4→4, 8→2, 16→1 |
| [vericcl-ag-2x8-5.xml](../xml/2x8/ag/vericcl-ag-2x8-5.xml) | rail-s8-c8.xml | 8 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ag-2x8-6.xml](../xml/2x8/ag/vericcl-ag-2x8-6.xml) | rail-s16-c1.xml | 1 | 256 | 8 | `16777216` | 1 | 4→4, 8→2, 16→1 |
| [vericcl-ag-2x8-7.xml](../xml/2x8/ag/vericcl-ag-2x8-7.xml) | rail-s8-c1.xml | 1 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ag-2x8-8.xml](../xml/2x8/ag/vericcl-ag-2x8-8.xml) | rail-s4-c1.xml | 1 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ag-2x8-9.xml](../xml/2x8/ag/vericcl-ag-2x8-9.xml) | rail-s2-c1.xml | 1 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |
| [vericcl-ag-2x8-10.xml](../xml/2x8/ag/vericcl-ag-2x8-10.xml) | rail-s1-c1.xml | 1 | 16 | 128 | `67108864` | 4 | 4→64, 8→32, 16→16, 32→8, 64→4 |
| [vericcl-ag-2x8-11.xml](../xml/2x8/ag/vericcl-ag-2x8-11.xml) | rail-s16-c2.xml | 2 | 256 | 8 | `16777216` | 1 | 4→4, 8→2, 16→1 |
| [vericcl-ag-2x8-12.xml](../xml/2x8/ag/vericcl-ag-2x8-12.xml) | rail-s8-c2.xml | 2 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ag-2x8-13.xml](../xml/2x8/ag/vericcl-ag-2x8-13.xml) | rail-s4-c2.xml | 2 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ag-2x8-14.xml](../xml/2x8/ag/vericcl-ag-2x8-14.xml) | rail-s2-c2.xml | 2 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |

## 2×8 AR

| XML | 原文件名 | channel | K | Q (MiB) | 起测字节 | 起测轮数 | 候选 MiB → 轮数 |
|---|---|---:|---:|---:|---:|---:|---|
| [vericcl-ar-2x8-1.xml](../xml/2x8/ar/vericcl-ar-2x8-1.xml) | rail-s128-c4.xml | 4 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ar-2x8-2.xml](../xml/2x8/ar/vericcl-ar-2x8-2.xml) | tree-s128-c4.xml | 4 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ar-2x8-3.xml](../xml/2x8/ar/vericcl-ar-2x8-3.xml) | rail-s64-c4.xml | 4 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-2x8-4.xml](../xml/2x8/ar/vericcl-ar-2x8-4.xml) | tree-s64-c4.xml | 4 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-2x8-5.xml](../xml/2x8/ar/vericcl-ar-2x8-5.xml) | rail-s32-c4.xml | 4 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |
| [vericcl-ar-2x8-6.xml](../xml/2x8/ar/vericcl-ar-2x8-6.xml) | rail-s128-c8.xml | 8 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ar-2x8-7.xml](../xml/2x8/ar/vericcl-ar-2x8-7.xml) | tree-s128-c8.xml | 8 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ar-2x8-8.xml](../xml/2x8/ar/vericcl-ar-2x8-8.xml) | rail-s64-c8.xml | 8 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-2x8-9.xml](../xml/2x8/ar/vericcl-ar-2x8-9.xml) | tree-s64-c8.xml | 8 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-2x8-10.xml](../xml/2x8/ar/vericcl-ar-2x8-10.xml) | rail-s64-c1.xml | 1 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-2x8-11.xml](../xml/2x8/ar/vericcl-ar-2x8-11.xml) | tree-s64-c1.xml | 1 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-2x8-12.xml](../xml/2x8/ar/vericcl-ar-2x8-12.xml) | rail-s32-c1.xml | 1 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |
| [vericcl-ar-2x8-13.xml](../xml/2x8/ar/vericcl-ar-2x8-13.xml) | tree-s32-c1.xml | 1 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |
| [vericcl-ar-2x8-14.xml](../xml/2x8/ar/vericcl-ar-2x8-14.xml) | rail-s16-c1.xml | 1 | 16 | 128 | `67108864` | 4 | 4→64, 8→32, 16→16, 32→8, 64→4 |
| [vericcl-ar-2x8-15.xml](../xml/2x8/ar/vericcl-ar-2x8-15.xml) | rail-s8-c1.xml | 1 | 8 | 256 | `67108864` | 8 | 4→128, 8→64, 16→32, 32→16, 64→8 |
| [vericcl-ar-2x8-16.xml](../xml/2x8/ar/vericcl-ar-2x8-16.xml) | rail-s128-c2.xml | 2 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ar-2x8-17.xml](../xml/2x8/ar/vericcl-ar-2x8-17.xml) | tree-s128-c2.xml | 2 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ar-2x8-18.xml](../xml/2x8/ar/vericcl-ar-2x8-18.xml) | rail-s64-c2.xml | 2 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-2x8-19.xml](../xml/2x8/ar/vericcl-ar-2x8-19.xml) | tree-s64-c2.xml | 2 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-2x8-20.xml](../xml/2x8/ar/vericcl-ar-2x8-20.xml) | rail-s32-c2.xml | 2 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |
| [vericcl-ar-2x8-21.xml](../xml/2x8/ar/vericcl-ar-2x8-21.xml) | tree-s32-c2.xml | 2 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |
| [vericcl-ar-2x8-22.xml](../xml/2x8/ar/vericcl-ar-2x8-22.xml) | rail-s16-c2.xml | 2 | 16 | 128 | `67108864` | 4 | 4→64, 8→32, 16→16, 32→8, 64→4 |

## 4×8 AG

| XML | 原文件名 | channel | K | Q (MiB) | 起测字节 | 起测轮数 | 候选 MiB → 轮数 |
|---|---|---:|---:|---:|---:|---:|---|
| [vericcl-ag-4x8-1.xml](../xml/4x8/ag/vericcl-ag-4x8-1.xml) | rail-s16-c4.xml | 4 | 512 | 4 | `8388608` | 1 | 4→2, 8→1, 16→1 |
| [vericcl-ag-4x8-2.xml](../xml/4x8/ag/vericcl-ag-4x8-2.xml) | rail-s8-c4.xml | 4 | 256 | 8 | `16777216` | 1 | 4→4, 8→2, 16→1 |
| [vericcl-ag-4x8-3.xml](../xml/4x8/ag/vericcl-ag-4x8-3.xml) | rail-s4-c4.xml | 4 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ag-4x8-4.xml](../xml/4x8/ag/vericcl-ag-4x8-4.xml) | rail-s16-c8.xml | 8 | 512 | 4 | `8388608` | 1 | 4→2, 8→1, 16→1 |
| [vericcl-ag-4x8-5.xml](../xml/4x8/ag/vericcl-ag-4x8-5.xml) | rail-s8-c8.xml | 8 | 256 | 8 | `16777216` | 1 | 4→4, 8→2, 16→1 |
| [vericcl-ag-4x8-6.xml](../xml/4x8/ag/vericcl-ag-4x8-6.xml) | rail-s16-c1.xml | 1 | 512 | 4 | `8388608` | 1 | 4→2, 8→1, 16→1 |
| [vericcl-ag-4x8-7.xml](../xml/4x8/ag/vericcl-ag-4x8-7.xml) | rail-s8-c1.xml | 1 | 256 | 8 | `16777216` | 1 | 4→4, 8→2, 16→1 |
| [vericcl-ag-4x8-8.xml](../xml/4x8/ag/vericcl-ag-4x8-8.xml) | rail-s4-c1.xml | 1 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ag-4x8-9.xml](../xml/4x8/ag/vericcl-ag-4x8-9.xml) | rail-s2-c1.xml | 1 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ag-4x8-10.xml](../xml/4x8/ag/vericcl-ag-4x8-10.xml) | rail-s1-c1.xml | 1 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |
| [vericcl-ag-4x8-11.xml](../xml/4x8/ag/vericcl-ag-4x8-11.xml) | rail-s16-c2.xml | 2 | 512 | 4 | `8388608` | 1 | 4→2, 8→1, 16→1 |
| [vericcl-ag-4x8-12.xml](../xml/4x8/ag/vericcl-ag-4x8-12.xml) | rail-s8-c2.xml | 2 | 256 | 8 | `16777216` | 1 | 4→4, 8→2, 16→1 |
| [vericcl-ag-4x8-13.xml](../xml/4x8/ag/vericcl-ag-4x8-13.xml) | rail-s4-c2.xml | 2 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ag-4x8-14.xml](../xml/4x8/ag/vericcl-ag-4x8-14.xml) | rail-s2-c2.xml | 2 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |

## 4×8 AR

| XML | 原文件名 | channel | K | Q (MiB) | 起测字节 | 起测轮数 | 候选 MiB → 轮数 |
|---|---|---:|---:|---:|---:|---:|---|
| [vericcl-ar-4x8-1.xml](../xml/4x8/ar/vericcl-ar-4x8-1.xml) | rail-s128-c4.xml | 4 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ar-4x8-2.xml](../xml/4x8/ar/vericcl-ar-4x8-2.xml) | tree-s128-c4.xml | 4 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ar-4x8-3.xml](../xml/4x8/ar/vericcl-ar-4x8-3.xml) | rail-s64-c4.xml | 4 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-4x8-4.xml](../xml/4x8/ar/vericcl-ar-4x8-4.xml) | tree-s64-c4.xml | 4 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-4x8-5.xml](../xml/4x8/ar/vericcl-ar-4x8-5.xml) | rail-s32-c4.xml | 4 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |
| [vericcl-ar-4x8-6.xml](../xml/4x8/ar/vericcl-ar-4x8-6.xml) | rail-s128-c8.xml | 8 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ar-4x8-7.xml](../xml/4x8/ar/vericcl-ar-4x8-7.xml) | tree-s128-c8.xml | 8 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ar-4x8-8.xml](../xml/4x8/ar/vericcl-ar-4x8-8.xml) | rail-s64-c8.xml | 8 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-4x8-9.xml](../xml/4x8/ar/vericcl-ar-4x8-9.xml) | tree-s64-c8.xml | 8 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-4x8-10.xml](../xml/4x8/ar/vericcl-ar-4x8-10.xml) | rail-s64-c1.xml | 1 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-4x8-11.xml](../xml/4x8/ar/vericcl-ar-4x8-11.xml) | tree-s64-c1.xml | 1 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-4x8-12.xml](../xml/4x8/ar/vericcl-ar-4x8-12.xml) | rail-s32-c1.xml | 1 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |
| [vericcl-ar-4x8-13.xml](../xml/4x8/ar/vericcl-ar-4x8-13.xml) | tree-s32-c1.xml | 1 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |
| [vericcl-ar-4x8-14.xml](../xml/4x8/ar/vericcl-ar-4x8-14.xml) | rail-s16-c1.xml | 1 | 16 | 128 | `67108864` | 4 | 4→64, 8→32, 16→16, 32→8, 64→4 |
| [vericcl-ar-4x8-15.xml](../xml/4x8/ar/vericcl-ar-4x8-15.xml) | rail-s8-c1.xml | 1 | 8 | 256 | `67108864` | 8 | 4→128, 8→64, 16→32, 32→16, 64→8 |
| [vericcl-ar-4x8-16.xml](../xml/4x8/ar/vericcl-ar-4x8-16.xml) | rail-s128-c2.xml | 2 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ar-4x8-17.xml](../xml/4x8/ar/vericcl-ar-4x8-17.xml) | tree-s128-c2.xml | 2 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
| [vericcl-ar-4x8-18.xml](../xml/4x8/ar/vericcl-ar-4x8-18.xml) | rail-s64-c2.xml | 2 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-4x8-19.xml](../xml/4x8/ar/vericcl-ar-4x8-19.xml) | tree-s64-c2.xml | 2 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [vericcl-ar-4x8-20.xml](../xml/4x8/ar/vericcl-ar-4x8-20.xml) | rail-s32-c2.xml | 2 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |
| [vericcl-ar-4x8-21.xml](../xml/4x8/ar/vericcl-ar-4x8-21.xml) | tree-s32-c2.xml | 2 | 32 | 64 | `67108864` | 2 | 4→32, 8→16, 16→8, 32→4, 64→2 |
| [vericcl-ar-4x8-22.xml](../xml/4x8/ar/vericcl-ar-4x8-22.xml) | rail-s16-c2.xml | 2 | 16 | 128 | `67108864` | 4 | 4→64, 8→32, 16→16, 32→8, 64→4 |

## 2×8 AR F2

| XML | 原文件名 | channel | K | Q (MiB) | 起测字节 | 起测轮数 | 候选 MiB → 轮数 |
|---|---|---:|---:|---:|---:|---:|---|
| [vericcl-ar-2x8-23.xml](../xml/vericcl-ar-2x8-23.xml) | historical-F2-2x8-ar.xml | 1 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |

## 4×8 AG TE-CCL

| XML | 原文件名 | channel | K | Q (MiB) | 起测字节 | 起测轮数 | 候选 MiB → 轮数 |
|---|---|---:|---:|---:|---:|---:|---|
| [teccl-ag-4x8-i2.xml](../xml/teccl/4x8/teccl-ag-4x8-i2.xml) | teccl-ag-4x8-i2.xml | 2 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [teccl-ag-4x8-i4.xml](../xml/teccl/4x8/teccl-ag-4x8-i4.xml) | teccl-ag-4x8-i4.xml | 4 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |

## 4×8 AR TE-CCL

| XML | 原文件名 | channel | K | Q (MiB) | 起测字节 | 起测轮数 | 候选 MiB → 轮数 |
|---|---|---:|---:|---:|---:|---:|---|
| [teccl-ar-4x8-i2.xml](../xml/teccl/4x8/teccl-ar-4x8-i2.xml) | teccl-ar-4x8-i2.xml | 2 | 64 | 32 | `67108864` | 1 | 4→16, 8→8, 16→4, 32→2, 64→1 |
| [teccl-ar-4x8-i4.xml](../xml/teccl/4x8/teccl-ar-4x8-i4.xml) | teccl-ar-4x8-i4.xml | 4 | 128 | 16 | `33554432` | 1 | 4→8, 8→4, 16→2, 32→1 |
