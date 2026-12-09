<!--
Copyright (c) 2026 Hygon Information Technology Co., Ltd.
SPDX-License-Identifier: Apache-2.0
Modified by Hygon Information Technology Co., Ltd., 2026.
-->

# HCU 移植状态

本文件列出仓库里所有 GPU 算子（kernel）以及它们在**海光 HCU**上的移植状态。
它随移植推进更新，是"哪些能跑、哪些不能跑、为什么"的唯一清单。

- 目标机器：HCU BW1200（`gfx938`），每 workgroup 最多 64 KB 共享内存
- 软件栈：torch 2.11.0 + HIP 6.3.26113、海光 DTK（`/opt/dtk/env.sh`）、本机 SGLang
- 移植手法：CUDA 源文件用 `hipcc --genco` 编译（`common/jit.py`），PTX 汇编以
  `#if 0 ... #endif` 停用并标 `HIP-PORT`，CUDA 头文件由 `common/hip_shim/` 映射到 HIP

## 状态定义

| 标记 | 含义 |
| --- | --- |
| ✅ | **数值通过**：能在 HCU 上编译、加载、启动，且测试与 torch/SGLang 基准比对通过 |
| 🟡 | **可运行，数值待 PTX**：编译、加载、启动都成功，但取值依赖被停用的指令，测试不通过 |
| ⚪ | **仅编译**：`hipcc` 能产出 code object，但还不能启动（barrier/cluster/多 rank/caller 缺定义）|
| 🚫 | **未移植**：仍是 NVIDIA-only 源码（`sm103` 目录、live PTX、CuTe DSL）|

## 测试总览

在本机（HCU）上运行的结果：

| 测试文件 | passed | failed | skipped |
| --- | ---: | ---: | ---: |
| `test/kernels/test_qwen3_5_moe.py` | 85 | 175 | 392 |
| `test/kernels/test_qwen3_5_gdn.py` | 111 | 0 | 171 |
| `test/kernels/test_qwen3_5_attention.py` | 25 | 0 | 49 |
| `test/kernels/test_qwen3_5_draft_front.py` | 30 | 0 | 7 |
| `test/kernels/test_qwen3_5_draft_moe.py` | 2 | 0 | 6 |
| `test/kernels/test_qwen3_5_draft_hop.py` | 0 | 0 | 5 |
| `test/kernels/test_qwen3_5_draft_xchg.py` | 0 | 0 | 91 |
| `test/kernels/test_qwen3_5_draft_q1.py` | 0 | 0 | 22 |
| `test/kernels/test_deepseek_v41_moe.py` | 33 | 0 | 86 |
| `test/kernels/test_deepseek_v41_core_lean.py` | 2 | 0 | 4 |
| `test/kernels/test_deepseek_v41_wo_a_fp8.py` | 1 | 0 | 2 |
| `test/kernels/test_deepseek_v41_q_cluster.py` | 0 | 0 | 3 |
| `test/kernels/test_deepseek_v41_reindex_select.py` | 0 | 0 | 105 |
| `test/kernels/test_deepseek_v41_engram.py` | 6 | 0 | 6 |
| `test/kernels/test_deepseek_v41_draft.py` | 0 | 0 | 14 |
| `test/kernels/test_deepseek_v41_draft_stage0_table.py` | 4 | 0 | 1 |
| **合计** | **299** | **175** | **962** |

失败的 175 个只有两类：`route_big` 的 cluster 聚合（147）与 router front 的数值
（28，PTX 停用）。

---

## Qwen3.5（`sgl_nvidia_mega/qwen3_5/gfx938/`）

### MoE

| 算子（源文件） | 状态 | 说明 |
| --- | --- | --- |
| `route_topk.cu` | ✅ | routing kernel 的 24 处 PTX 已逐条适配（e4m3/e2m1 编解码、redux、exp/div、shuffle）；ids/权重/tables/graph replay 共 83 例通过 |
| `route_tables.cuh` | ✅ | 共享头：`warp_max/sum`、`fast_expf`、`fast_div` 已适配 |
| `route_big.cu` | 🟡 | ids、权重、`x_fp4`/`x_sf` 与 `route_topk` **逐位相同**；routing tables 依赖 8/16 CTA 的 cluster 汇总，未模拟 → 147 例失败 |
| `router_front.cu` | 🟡 | 198 KB staging 改走全局内存后可启动；logits 依赖停用的 `cp.async`/`mbarrier` → 28 例失败 |
| `mkm_moe.cu` | 🟡 | TP8 的 7-token 引擎；212 KB staging 走全局内存，可启动；数值待 PTX 与 NVFP4 |
| `mkm_moe_tp4.cu` | 🟡 | TP4 的 7-token 引擎，同上 |
| `mkm_moe_m16.cu` | 🟡 | 16-token 引擎，同上 |
| `mkm_moe_m32.cu` | 🟡 | 32-token 引擎，同上 |
| `mkm_moe_m64.cu` | 🟡 | 64-token 引擎，同上 |
| `mkm_moe_m128.cu` | 🟡 | 128-token 引擎，同上 |
| `mkm_moe_wide.cu` | 🟡 | 256/512-token 引擎，同上 |

> NVFP4 相关的 `mkm` 测试按约定标为 skip（不移植 NVFP4 参考实现），所以这里只给
> 编译/启动结论。

### Attention

| 算子（源文件） | 状态 | 说明 |
| --- | --- | --- |
| `attention/src/mka.cu` | ✅ | 12 个 entry 编译+加载；窄入口全流程（prologue→attention→gate→epilogue）+ graph replay 通过 |
| `attention/gate_quant.py`（Triton）| ✅ | sigmoid×静态 FP8 量化，24 例与 sglang 逐位相等 |
| `attention/skv2.py`（CuTe DSL）| 🚫 | NVIDIA-only |
| `attention/q35_cp_fused.py`、`q35_cp_partial_attn.py`（CuTe DSL）| 🚫 | NVIDIA-only |
| `attention/q35_cp_lite.py`（Triton）| ⚪ | 未单独测试（依赖 `flashinfer.decode` 的参考）|

### GDN

| 算子（源文件） | 状态 | 说明 |
| --- | --- | --- |
| `gdn/src/core.cu` | ⚪ | 34 处 PTX 停用；可编译。数值待 PTX（80 例 skip）|
| `gdn/src/front.cu` | ⚪ | 可编译、可启动；`mbarrier.try_wait` 改为"直接 ready"避免死循环。数值待 PTX |
| `gdn/conv.py`、`replayssm.py` 等（Triton）| ✅ | 与 sglang 的 Triton 实现比对：111 例通过 |
| `gdn/norm_fp8.py`（Triton）| ⚪ | 容差读 `qwen3_5.spec`，本机 SGLang 缺该模块 → skip |

### Draft

| 算子（源文件） | 状态 | 说明 |
| --- | --- | --- |
| `draft/src/draft_fc.cu` | ⚪ | 可编译（6 处 PTX 停用）|
| `draft/src/draft_fc_sum.cu` | ⚪ | 可编译（4 处）|
| `draft/src/draft_gemv.cu` | ⚪ | 可编译（21 处）|
| `draft/src/draft_top1.cu` | ⚪ | 可编译（3 处）|
| `draft/src/draft_embed.cu` | ⚪ | 可编译（5 处）|
| `draft/src/mkd_*.cu/.cuh` | ⚪ | 可编译 |
| `draft/src/draft_hop.cu` | ⚪ | 可编译（31 处）；mailbox 需多 rank + NVLink |
| `draft/src/draft_moe.cu` | ⚪ | 可编译+加载（ring 走全局内存）；ring 的生产者/消费者循环等 barrier，会自旋 → 测试 skip |
| `draft/front.py`（Triton）| ✅ | 30 例通过 |
| `draft/q1_kernel.py`（CuTe DSL）| 🚫 | NVIDIA-only |

### 其它

| 算子（源文件） | 状态 | 说明 |
| --- | --- | --- |
| `hop/src/hop.cu`、`rlin.cu`、`q35_hop.cuh` | ⚪ | 可编译（PTX 停用）；运行需多 rank + NVLink multicast，`hop` 的 refusal 已覆盖 |
| `lowm/src/lowm.cu` | ⚪ | PTX 停用后编译需调用方提供 `-DM_ROWS=...`；未单独验证 |
| `trt_lowm/*.py`（CuTe DSL）| 🚫 | NVIDIA-only |

---

## DeepSeek-V4.1（`sgl_nvidia_mega/deepseek_v41/gfx938/`）

### MoE

| 算子（源文件） | 状态 | 说明 |
| --- | --- | --- |
| `gate_topk.cu` / `gate_topk.cuh` | ✅ | 11 处 PTX 适配（div/fma/mul/add/max/rcp/sqrt、unordered setp）；ids 逐位一致、权重 1e-6 容差：33 例通过 |
| `gate_topk_draft.cu` | ✅ | 同上（128 专家 / top-3 变体）|
| `gate_route.cu` / `gate_route_quant*.cu` | ⚪ | 可编译（0 处 live asm）；测试依赖未移植的 GEMM/TMA |
| `route.cu` / `route_wide.cu` | ⚪ | 可编译（仅 PDL 空操作）；测试同样被 GEMM 用例覆盖不到 |
| `router_mma.cu` | ⚪ | 可编译；`mma.sync.m16n8k16.bf16` 需映射到 HCU MFMA/MMAC + cluster 归约 |
| `gemm1.cu` | ⚪ | 133 处 PTX 停用；staging 已改全局内存；TMA 语义未移植 |
| `gemm2.cu` / `gemm2_pipe.cu` | ⚪ | 153 / 110 处 PTX 停用；staging 仍按 64 KB 上限待改 |

### Attention

| 算子（源文件） | 状态 | 说明 |
| --- | --- | --- |
| `core_lean.cu` | 🟡 | 编译+加载+启动；非数值用例 2 例通过，数值待 PTX；`this_cluster()` 用桩 |
| `wo_a_fused.cu` | 🟡 | 编译+加载+启动；1 例通过，数值待 PTX |
| `wo_b_split.cu` | ⚪ | 可编译（14 处 PTX 停用）；测试需多 rank |
| `q_cluster.cu` | ⚪ | 可编译；经 cluster 共享内存读 peer，HCU 上会 fault → skip |
| `reindex_select.cu` | ⚪ | 可编译；测试需 `deep_gemm`（本机未装）|
| `paged_logits_q6.cu` | ⚪ | 0 处 asm，可编译；测试需 DeepGEMM |
| `swapab.py`（Triton）/ `q_norm_gemm.py`（CuTe DSL）等 | 🚫 | 参考实现或 CuTe DSL，NVIDIA-only |

### Engram / Draft / 其它

| 算子（源文件） | 状态 | 说明 |
| --- | --- | --- |
| `engram/exchange.cu` | ✅ | 6 例通过（wkv 参考是 FlashInfer，相关 6 例 skip）|
| `gfx938/markov.cu` | ⚪ | 可编译（9 处 PTX 停用）；启动走 cooperative grid（`cuLaunchKernelEx`），需换成 `hipModuleLaunchCooperativeKernel` |
| `gfx938/src/bench_stamp.cu` | ⚪ | 可编译 |
| `gfx938/src/lm_head_mxfp8.cu` | ⚪ | 可编译（8 处 PTX 停用）|
| `gfx938/src/two_shot_mhc.cu` | ⚪ | 可编译（13 处）|
| `gfx938/src/hc_coeff.cu` | 🚫 | 依赖 CUTLASS 头（`cutlass/arch/barrier.h`）|
| `draft_stage0.py`（Triton）| ✅ | 4 例通过（1 例舍入敏感 skip）|
| `mxfp8_ll.py`、`swiglu_ll.py`、`wo_b_publish.py`、`all_reduce_mhc.py`（CuTe DSL）| 🚫 | NVIDIA-only |

---

## 其它模型

以下模型**尚未开始**移植，仍是 `sm103/` 目录、live PTX：

| 模型 | 状态 |
| --- | --- |
| GLM-5.3（`glm5_3/ll/csrc/`）| 🚫 |
| Kimi K3 / K3.1（`kimi_k3*/sm103/`）| 🚫 |
| MiniMax M3.1（`minimax_m31/sm103/`）| 🚫 |
| Muse Spark（`muse_spark/`）| 🚫 |

---

## 通用基础设施（已完成）

| 组件 | 作用 |
| --- | --- |
| `common/jit.py` | HIP 后端：`hipcc --genco` 编译、`hipModuleLoadData/LaunchKernel`、超 64 KB staging 自动改用全局内存、NVIDIA 专用选项过滤 |
| `common/hip_shim/compat.h` | warp 集合操作、`__grid_constant__`、`__trap`、`__nanosleep`、`__cvta_generic_to_shared`、`__reduce_*`、`cg::reduce/plus/greater`、cluster 桩、`__megakernel_dynamic_smem` |
| `common/hip_shim/cuda_bf16.h` | `__nv_bfloat16`/`__nv_bfloat162`、`__floats2bfloat162_rn`、`__bfloat1622float2`、pair 算术 |
| `common/hip_shim/cuda_fp8.h` | e4m3/e5m2 编解码、`__NV_*` 常量、`__nv_cvt_*` |
| `common/hip_shim/cuda_fp16.h` | HIP half 类型 |
| `common/hip_shim/{cooperative_groups,math_constants,*.h}` | 空桩/常量 |
| `common/pdl.py` | PDL 启动选项（HCU 上不传 `launch_pdl`）|

## 已知阻塞项

1. **thread-block cluster（最高收益）**：`route_big` 的 147 例、DeepSeek `q_cluster`/`core_lean` 都需要 CTA 间共享内存汇总。方案：全局 scratch + 栅栏，或 cooperative launch。
2. **PTX 语义**：所有 🟡 算子（mkm、router front、core_lean、wo_a）的数值都等多指令适配（mma、cp.async、mbarrier、tcgen05）。
3. **barrier 语义**：`draft_moe` 的 ring 与 `hop` 的生产者/消费者循环在 barrier 停用后会自旋。
4. **cooperative launch**：DeepSeek `markov`。
5. **CuTe DSL 组**：skv2 / CP-lite / q1 / swapab / mxfp8_ll 等，需要改写成 HIP 才能跑。

## 打包

```bash
cd /root/chizw/sgl-nvidia-mega
python3 -m pip wheel . --no-deps --no-build-isolation -w dist
```

产物是 `dist/sgl_nvidia_mega-0.1.0.dev0-py3-none-any.whl`（约 3.1 MB）。它带上了
kernel 的 CUDA 源文件（53 个 `.cu`、90 个 `.cuh`）、`hip_shim` 的头文件（7 个 `.h`）
和 `launch.json`；安装后 `jit.py` 的 HIP 后端不需要仓库本体就能编译 kernel：

```bash
pip install --no-deps dist/sgl_nvidia_mega-*.whl
```

`MANIFEST.in` 的 `recursive-include` 和 `pyproject.toml` 的
`include-package-data = true` 保证这些数据文件随包发布。

## 复现方式

```bash
source /etc/profile.d/env.sh
source /opt/dtk/env.sh
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/amdsmi:$LD_LIBRARY_PATH
cd /root/chizw/sgl-nvidia-mega

pytest test/kernels/test_qwen3_5_moe.py -v
pytest test/kernels/test_deepseek_v41_engram.py -v
```

### 本机环境注意

- **Triton PDL 汇编 bug**：本机 Triton 的 HCU 后端会在 AMD 汇编里输出 NVIDIA 的
  `griddepcontrol` 指令，`clang-18` 拒绝。临时在
  `triton/backends/hcu/compiler.py` 里过滤该行，备份在
  `/root/chizw/hcu_compiler.py.bak`。还原：
  `cp /root/chizw/hcu_compiler.py.bak /usr/local/lib/python3.10/dist-packages/triton/backends/hcu/compiler.py`
- **共享内存**：HCU 每 workgroup 64 KB；超过的部分由 `jit.load` 分配到全局内存并通过
  `__megakernel_dynamic_smem` 交给 kernel。
- **SGLang 版本**：本机 SGLang 缺 `sglang.kernels.plugin_kernels` /
  `sglang.srt.megakernels` / `fused_gdn_gating` / `deep_gemm`，相关测试以 skip 处理。