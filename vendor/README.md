# 上游代码与许可

| 目录 | 固定版本 | 内容 |
|---|---|---|
| [nccl-tests](nccl-tests/) | [NVIDIA/nccl-tests v2.14.1](https://github.com/NVIDIA/nccl-tests/tree/b4300cc79d05dd35e26f13afcdb4938f29aa31a5) | AG、AR、公共驱动、校验代码和构建所需文件。[许可](nccl-tests/LICENSE.txt) |
| [msccl](msccl/) | [microsoft/msccl v0.7.4](https://github.com/microsoft/msccl/tree/b23e9cd5dd63f82ee1c5aae7e0a2042079be903a) | 公共头文件模板和编译独立布局检查所需的内部头文件。[许可](msccl/LICENSE.txt) |

仅保留上述构建所需的源文件，不含动态库、GPU 二进制或专有字体。上游源文件在本目录中保持原样。实际构建由 [prepare.py](../nic/prepare.py) 在私有副本中生成版本头和单次测量逻辑。[build.sh](../nic/build.sh) 编译布局检查时跳过未使用的 NVTX 定义，并链接部署环境中已有的 MSCCL 库。内部布局依赖特定提交和构建，切换版本后需重新核对。
