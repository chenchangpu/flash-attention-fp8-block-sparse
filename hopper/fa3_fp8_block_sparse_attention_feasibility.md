# FA3 FP8 Block Sparse Attention V1

本文记录基于 FlashAttention 3 Hopper forward 路径实现的 FP8 block sparse attention 第一版。实现目标是最小可用、低风险复用 FA3 的 SM90 FP8 dense kernel 结构，而不是一次性覆盖所有 layout、mask、GQA、varlen、paged KV 和 backward 组合。

## V1 结论

工程上可行。V1 已经复用 FA3 SM90 的 TMA + GMMA + online softmax + BF16 epilogue 数据路，只把 dense forward 中连续递减的 K/V block 枚举替换成固定长度 sparse table 查表。

是否能接近 FA3 FP8 dense 的实际 sparse TFLOPS，主要取决于 sparse pattern 的规则性和每个 Q block 访问的 K block 数量 `S`。当 `S` 足够大、block table 已按 K block 排序、相邻 batch/head/Q block 复用相近 K/V block 时，核心 GMMA 利用率有机会接近 dense；如果 `S` 很小或 K/V block 近似随机，固定开销、TMA 跳转、L2 miss 和缺少 dense swizzle/split-KV 带来的 locality 会成为主要瓶颈。

## V1 支持范围

- GPU: SM90/Hopper。
- Forward only，无 backward。
- Q/K/V dtype: `torch.float8_e4m3fn`。
- Output dtype: `torch.bfloat16`。
- Head dim: 只支持 `D=128`。
- Shape:
  - `layout="bhsd"` 或 `"bhld"`: Q/K/V 为 `[B, H, L, 128]` contiguous。
  - `layout="bshd"` 或 `"blhd"`: Q/K/V 为 `[B, L, H, 128]` contiguous。
- Q/K/V 必须同 shape、同 dtype、contiguous。
- `block_indices` 为 CUDA contiguous `torch.int32`，shape `[B, H, num_m_blocks, sparse_blocks]`。
- `sparse_blocks=S` 固定，且 batch/head 不共享 sparse table。
- 可选 `q_descale/k_descale/v_descale` 为 `torch.float32`，shape `[B, H]`。
- Non-causal、non-local、no softcap、no dropout、no varlen、no paged KV、no append KV、no split、no GQA/MQA。

调用方必须保证 `block_indices` 中每个 dense K block id 合法：

```text
0 <= block_indices[b, h, m_block, slot] < ceil(L / kBlockN)
```

V1 kernel 内不做 GPU 端越界保护，避免在热路径增加额外开销。

## Python 接口

入口位于 `hopper/flash_attn_interface.py`:

```python
flash_attn_sparse_fp8_func(
    q,
    k,
    v,
    block_indices,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    softmax_scale=None,
    sm_margin=0,
    return_softmax_lse=False,
    layout="bhsd",
)
```

返回：

- `return_softmax_lse=False`: 返回 `out`。
- `return_softmax_lse=True`: 返回 `(out, softmax_lse)`。

`out` layout 与输入 Q/K/V 一致；`softmax_lse` 固定为 `[B, H, L]`。

示例：

```python
# [B, H, L, D]
out = flash_attn_sparse_fp8_func(q, k, v, block_indices, layout="bhsd")

# [B, L, H, D]
out, lse = flash_attn_sparse_fp8_func(
    q,
    k,
    v,
    block_indices,
    layout="bshd",
    return_softmax_lse=True,
)
```

## Torch Op 接口

底层 op:

```text
flash_attn_3::fwd_sparse_fp8(
    Tensor q,
    Tensor k,
    Tensor v,
    Tensor block_indices,
    Tensor? q_descale = None,
    Tensor? k_descale = None,
    Tensor? v_descale = None,
    float? softmax_scale = None,
    int sm_margin = 0,
    bool is_bshd = False,
) -> (Tensor, Tensor)
```

`is_bshd=False` 表示 `[B,H,L,D]`；`is_bshd=True` 表示 `[B,L,H,D]`。

## Mixed INT8-QK / FP8-V V1

新增 mixed-quant sparse forward 覆盖如下量化粒度：

- Q: int8，descale 为 `[B,H,num_m_blocks]`，即 per batch、per head、per Q block。
- K: int8，descale 为 `[B,H,num_n_blocks]`，即 per batch、per head、per K block。
- V: fp8 e4m3，descale 为 `[B,H,D]`，即 per batch、per head、per channel。

数学关系是正确的。对每个 Q block `m` 和 K block `n`，INT8 QK GMMA 得到 int32 accumulator:

```text
S_int[m,n] = Q_i8[m] @ K_i8[n]^T
S_fp32[m,n] = S_int[m,n].float() * descale_q[b,h,m] * descale_k[b,h,n]
P[m,n] = softmax(S_fp32[m,n] * softmax_scale)
```

因此 Q/K descale 必须在每个 Q tile x K tile 的 QK 后、mask/softmax 前应用。不能像原 FP8 per-head scale 那样只在 CTA 开头乘一次。

V 是 per channel descale，且不影响 softmax 概率。FA3 online softmax 累加的是未最终归一化的 `O_i`，原公式为：

```text
O = diag(l_i)^(-1) @ O_acc
```

若 V 以 per-channel scale 反量化，则可以把 V descale 推迟到输出最后：

```text
O = diag(l_i)^(-1) @ O_acc @ diag(descale_v[b,h,:])
```

这与逐 tile 反量化 V 等价，因为 `descale_v[b,h,d]` 只依赖输出 channel，不依赖 K tile 或 softmax row。

### Mixed Python 接口

```python
flash_attn_sparse_int8_qk_fp8_v_func(
    q,                 # torch.int8, [B,H,L,128] or [B,L,H,128]
    k,                 # torch.int8, same shape
    v,                 # torch.float8_e4m3fn, same shape
    block_indices,     # torch.int32, [B,H,num_m_blocks,S]
    q_descale,         # torch.float32, [B,H,num_m_blocks]
    k_descale,         # torch.float32, [B,H,num_n_blocks]
    v_descale,         # torch.float32, [B,H,128]
    softmax_scale=None,
    sm_margin=0,
    return_softmax_lse=False,
    layout="bhsd",
)
```

底层 Torch op:

```text
flash_attn_3::fwd_sparse_int8_qk_fp8_v(
    Tensor q,
    Tensor k,
    Tensor v,
    Tensor block_indices,
    Tensor q_descale,
    Tensor k_descale,
    Tensor v_descale,
    float? softmax_scale = None,
    int sm_margin = 0,
    bool is_bshd = False,
) -> (Tensor, Tensor)
```

输出仍为 BF16，layout 与输入一致；`softmax_lse` 为 `[B,H,L]`。

### Mixed 实现位置

- `hopper/flash.h`
  - 扩展 descale stride，新增 Q block、K block、V channel 维 stride。
  - 声明 `run_mha_fwd_sparse_i8_qk_fp8_v_hdim128`。
- `hopper/flash_fwd_launch_template.h`
  - `run_flash_fwd` 增加 `ElementV`、`ElementAccumQK`、`ElementAccumPV` 模板参数。
  - mixed 实例化使用 `Element=int8_t`、`ElementV=cutlass::float_e4m3_t`、`ElementAccumQK=int32_t`、`ElementAccumPV=float`。
- `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`
  - Q/K smem、TMA、QK GMMA 使用 `ElementQK`。
  - V/P smem、TMA、PV GMMA 使用 `ElementV`。
  - QK int32 accumulator 在 mask/softmax 前转换为 FP32。
  - 每个 sparse slot 按 `descale_q[b,h,m_block] * descale_k[b,h,n_block]` 缩放 score。
  - 最终 `softmax.rescale_o` 后按输出列乘 `descale_v[b,h,d]`。
- `hopper/instantiations/flash_fwd_hdim128_i8_qk_e4m3_v_block_sparse_sm90.cu`
  - mixed sparse hdim128 SM90 专用实例化。
- `hopper/flash_api.cpp` / `hopper/flash_api_stable.cpp`
  - regular/stable Torch API 和 boxed wrapper。
- `hopper/flash_attn_interface.py`
  - Python wrapper `flash_attn_sparse_int8_qk_fp8_v_func`。
- `hopper/setup.py`
  - 纳入新增实例化编译。

### Mixed 性能影响

直觉上，性能影响不应非常大，但不完全是零成本：

- QK GMMA 从 FP8 accumulator 变为 INT8xINT8->INT32，随后每个 score fragment 需要 INT32->FP32 转换。
- Q/K descale 从每 head 一次变为每 Q/K block pair 一次，增加少量 scale load 和 FP32 multiply。
- V descale 从标量变为 per-channel，最终 O 需要按列加载 `[D]` 个 scale 并逐 accumulator 元素相乘。
- Q/K int8 和 V fp8 都是 1 byte，TMA/SMEM 带宽量级与原 FP8 V1 相近。
- 若 sparse pattern 规律，主要瓶颈仍大概率是 K/V block locality、`S` 大小和 fixed overhead，而不是这些 descale 乘法。

因此预期 mixed 版本相比原 FP8 sparse V1 会有小幅额外开销，但在 `S` 足够大、pattern 规律、L2 locality 好的场景下，通常不会成为主瓶颈。需要 H100 上用 Nsight Compute 重点观察 `smsp__inst_executed_pipe_tensor`、L2 hit rate、INT32->FP32 convert 指令占比和 final O scale 指令占比。

## 核心代码位置

- `hopper/flash.h`: `Flash_fwd_params` 新增 sparse table 指针、stride、`num_m_blocks` 和 `num_blocks`；声明 `run_mha_fwd_sparse_fp8_hdim128`。
- `hopper/flash_fwd_launch_template.h`: `run_flash_fwd` 增加 compile-time `BlockSparse` 参数，并把 sparse 参数传入 SM90 mainloop。
- `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`: producer `load()` 和 consumer `mma()` 增加 sparse slot 查表路径，复用原有 QK/PV GMMA、online softmax 和 epilogue。
- `hopper/mainloop_fwd_sm80.hpp`: 仅补齐 unused sparse 参数字段，保持模板参数/aggregate 初始化兼容。
- `hopper/instantiations/flash_fwd_hdim128_e4m3_block_sparse_sm90.cu`: V1 专用实例化。
- `hopper/setup.py`: 纳入新增实例化编译。
- `hopper/flash_api.cpp`: regular Torch API、layout 检查、输出分配、stride 填参和 launch。
- `hopper/flash_api_stable.cpp`: stable Torch API 和 boxed wrapper。
- `hopper/flash_attn_interface.py`: Python wrapper `flash_attn_sparse_fp8_func`。

## Layout 实现细节

CUDA mainloop 本身不关心 tensor 是 `[B,H,L,D]` 还是 `[B,L,H,D]`，它只使用 `Flash_fwd_params` 中的 batch/head/row stride。V1 的 layout 支持在 API 层完成：

```text
is_bshd=False:
  B = q.size(0)
  H = q.size(1)
  L = q.size(2)
  head_stride = stride(1)
  row_stride  = stride(2)
  out shape   = [B,H,L,D]

is_bshd=True:
  B = q.size(0)
  L = q.size(1)
  H = q.size(2)
  head_stride = stride(2)
  row_stride  = stride(1)
  out shape   = [B,L,H,D]
```

`block_indices` 和 descale tensor 的语义不随 Q/K/V layout 变化，始终为 `[B,H,...]`。

## Sparse Mainloop 设计

FA3 dense FP8 forward 中，每个 CTA 处理一个 Q tile，并在 CTA 内遍历连续 K/V tile 范围。V1 保持 CTA 粒度不变，只把 K/V tile 的枚举方式改成：

```text
for slot = S - 1 ... 0:
    n_block = block_indices[b, h, m_block, slot]
    load K/V tile n_block
    run QK/PV for tile n_block
```

producer 和 consumer 必须使用完全一致的 slot 顺序，否则 pipeline stage 中 K/V tile 与 GMMA 消费会错配。V1 仍在单 CTA 内完成完整 sparse K set 的 online softmax，因此无需 split/combine 或跨 CTA LSE/O reduce。

为保证尾部 K block 正确，sparse 路径对每个 slot 都走 `Seqlenk_mask=true` 的 mask 形式。这样比 dense 的分段 no-mask 路径略慢，但第一版正确性风险更低。

## 性能判断

有利因素：

- FP8 e4m3 GMMA、Q/K descale、V descale、online softmax 和 BF16 epilogue 全部复用 FA3。
- 固定 `S` 让所有 Q tile workload 一致，scheduler 不需要处理动态负载。
- 一个 CTA 完成一个 Q tile 的所有 sparse K/V block，不引入跨 CTA 归约。

主要风险：

- `S` 小时，Q load、scheduler、barrier、softmax finalize、epilogue 等固定开销占比变大。
- sparse K/V block 若不规则，TMA 会频繁跳转，L2 hit rate 和 sector locality 下降。
- Dense 的 grid swizzle、head locality 和 split-KV 策略更容易复用连续 K/V block；不规则 sparse table 很难得到同等 L2 locality。
- 每个 sparse slot 都做 mask，比 dense 连续范围下的 no-mask 主循环更贵。

因此我同意：不规则 sparsity 导致的 L2 cache 命中率下降，是限制实际效率接近 FA3 FP8 dense 的最大因素之一。对固定 `S` 的 V1 来说，另一个同级因素是 `S` 过小时固定开销和 GMMA pipeline 填充不足。

## 后续优化方向

- 离线对每个 `(B,H,m_block)` 的 sparse K block 排序，提升 K/V locality。
- 为常见 `S=4/8/16` 做模板化实例化和循环 unroll。
- 按是否尾部 block 或 mask 类型分组，减少每 slot mask 开销。
- 设计 sparse-aware swizzle，让相邻 CTA 访问相近 K/V block。
- 在 H100 上补 correctness tests、实际 sparse TFLOPS、dense-equivalent TFLOPS、L2 hit rate、DRAM throughput 和端到端 latency benchmark。

---

以下是实现前的可行性分析草案，保留作为历史背景。

# FA3 Hopper FP8 Block Sparse Attention Feasibility Notes

## 结论摘要

基于当前 `hopper/` 下的 FlashAttention 3 Hopper 前向实现，做 Q/K/V FP8 量化的 block sparse attention 在工程上可行，尤其是只支持固定 sparsity 的前向推理版本：每个 `BLK_Q` 固定访问 `S` 个 `BLK_K`，Q/K/V 使用 `torch.float8_e4m3fn`，输出保持 FA3 FP8 dense 的 BF16 输出路径。

但能否接近 FA3 FP8 dense 的 TFLOPS，取决于 TFLOPS 口径：

- 按实际执行的 sparse FLOPs 计算：在 `S` 足够大、K block 索引表规律且 L2 命中良好时，有机会接近 dense FP8 kernel 的核心 GMMA 利用率，但很难完全等同 dense。合理目标是达到 dense 有效 TFLOPS 的 70% 到 90% 区间；低 sparsity、随机 K block、短序列或 `S` 很小时会明显低于这个区间。
- 按原始 dense attention FLOPs 计算：不可能接近 dense FP8 TFLOPS，因为 block sparse 本身跳过了大量 QK/PV 计算。此时更应该报告 speedup、实际 sparse TFLOPS、dram bytes、L2 hit rate 和端到端延迟。

最推荐的第一版路线是：保持一个 CTA 处理一个 `(m_block, head, batch, split)` 的模型不变，在 CTA 内把 dense 的连续 `n_block` 递减循环替换为固定长度 sparse slot 循环。这样可以最大限度复用 FA3 的 Q/K/V FP8 GMMA、online softmax、V descale 和 epilogue。

## 当前 FA3 FP8 Dense 前向路径

### Python/C++ API

- Python 入口在 `flash_attn_interface.py`，`_flash_attn_forward` 已支持 `q_descale/k_descale/v_descale` 参数。
- C++ 入口 `mha_fwd` 在 `flash_api.cpp:673`，Torch op schema 在 `flash_api.cpp:1674`，CUDA impl 绑定在 `flash_api.cpp:1765`。
- FP8 输入检查和输出 dtype 规则在 `flash_api.cpp:715` 和 `flash_api.cpp:859` 附近：Q/K/V 可为 `Float8_e4m3fn`，FP8 输出为 BF16。
- descale tensor 在 `flash_api.cpp:1116` 到 `flash_api.cpp:1148` 写入 `Flash_fwd_params`，形状当前是 `(batch_size, num_heads_k)`。

### 参数和模板分发

- `Flash_fwd_params` 已经包含 FP8 scale 指针和 stride：`flash.h:53` 到 `flash.h:62`。
- FP8 模板分发在 `flash_api.cpp:256` 的 `run_mha_fwd_constexpr` 中；当 `params.is_e4m3` 为真时，调用 `run_mha_fwd_<90, cutlass::float_e4m3_t, ...>`，见 `flash_api.cpp:336` 到 `flash_api.cpp:359`。
- kernel 模板组装在 `flash_fwd_launch_template.h:24` 的 `run_flash_fwd`。SM90 前向使用 `CollectiveMainloopFwdSm90`，见 `flash_fwd_launch_template.h:55`。
- SM90 tile size 由 `tile_size_fwd_sm90` 决定，定义在 `tile_size.h:10`。FP8 分支是 `element_size == 1`，典型 block 为：
  - hdim <= 64: `kBlockM=192, kBlockN=160`
  - hdim <= 128: `kBlockM=128, kBlockN=224` 或 160/192
  - hdim <= 192: `kBlockM=128, kBlockN=160`
  - hdim > 192: `kBlockM=128, kBlockN=128/64`

### Scheduler 和 CTA 工作粒度

- scheduler 参数结构在 `tile_scheduler.hpp:18`。
- `flash_fwd_launch_template.h:151` 构造 `TileSchedulerArguments`，其中 `num_blocks_m = ceil(seqlen_q * qhead_per_khead / kBlockM)`。
- 非 causal/local、非 varlen 的 dense 前向默认使用 `StaticPersistentTileScheduler`；causal/local 或 varlen 使用动态 persistent scheduler，选择逻辑在 `flash_fwd_launch_template.h:68` 到 `flash_fwd_launch_template.h:84`。
- SM90 kernel 主体 `FlashAttnFwdSm90::operator()` 在 `flash_fwd_kernel_sm90.h:179`。producer 调 `mainloop.load`，consumer 调 `mainloop.mma` 和 epilogue，相关位置在 `flash_fwd_kernel_sm90.h:328`、`flash_fwd_kernel_sm90.h:356`、`flash_fwd_kernel_sm90.h:421`、`flash_fwd_kernel_sm90.h:444`。

### Mainloop 数据流

- `CollectiveMainloopFwdSm90` 定义在 `mainloop_fwd_sm90_tma_gmma_ws.hpp:34`。
- TMA descriptor 和 Q/K/V tensor 参数在 `mainloop_fwd_sm90_tma_gmma_ws.hpp:374` 到 `mainloop_fwd_sm90_tma_gmma_ws.hpp:443`。
- `to_underlying_arguments` 构造 TMA descriptor，在 `mainloop_fwd_sm90_tma_gmma_ws.hpp:462` 到 `mainloop_fwd_sm90_tma_gmma_ws.hpp:564`。
- producer `load` 在 `mainloop_fwd_sm90_tma_gmma_ws.hpp:591` 开始。它先由 `BlockMN_t::get_n_block_min_max` 得到连续 `[n_block_min, n_block_max)`，再从 `n_block_max - 1` 递减加载 K/V。
- TMA K/V 加载 lambda 在 `mainloop_fwd_sm90_tma_gmma_ws.hpp:749` 和 `mainloop_fwd_sm90_tma_gmma_ws.hpp:761`。
- consumer `mma` 在 `mainloop_fwd_sm90_tma_gmma_ws.hpp:953` 开始，同样调用 `get_n_block_min_max`，然后按同样的 `n_block` 顺序执行 QK GMMA、online softmax、PV GMMA。
- dense 的连续 N 区间逻辑集中在 `block.h:14` 的 `BlockMN::get_n_block_min_max`。

### FP8 数值路径

- 非 softcap 路径：`flash_fwd_kernel_sm90.h:408` 到 `flash_fwd_kernel_sm90.h:416` 将 `q_descale * k_descale` 乘入 `softmax_scale_log2`。
- softcap 路径：`mainloop_fwd_sm90_tma_gmma_ws.hpp:1069` 到 `mainloop_fwd_sm90_tma_gmma_ws.hpp:1071` 将 `q_descale * k_descale` 乘入 `softcap_val`。
- `v_descale` 在最终归一化时传入 `softmax.finalize`，见 `mainloop_fwd_sm90_tma_gmma_ws.hpp:1241` 和 `mainloop_fwd_sm90_tma_gmma_ws.hpp:1339`。
- `Softmax` 对 FP8 使用 `Max_offset=8`，在 `flash_fwd_kernel_sm90.h:416` 创建；`softmax.h:66` 到 `softmax.h:153` 是 online softmax、row sum、LSE 和 final scale 逻辑。

这些说明 sparse 版本不需要重写 FP8 数学；关键是让 QK/PV 的 K/V tile 顺序由 dense 连续范围改为 sparse 索引表，同时保证 producer 和 consumer 看到完全相同的 sparse slot 顺序。

## Block Sparse 目标定义

建议先限定如下功能范围：

- 仅 SM90 forward。
- 仅 Q/K/V FP8 e4m3 输入，BF16 输出。
- 每个 `BLK_Q` 固定 `S` 个 `BLK_K`，即固定 sparsity。
- 索引表形状建议为 `block_table[batch, head_k, m_block, S]` 或更简单的 `block_table[m_block, S]`。
- 每个条目是 dense `n_block` 编号，必须满足 `0 <= n_block < ceil(seqlen_k / kBlockN)`。
- 第一版不支持 backward、AppendKV、PagedKV、Split-KV、varlen、local/causal 的复杂组合；这些可以后续逐步加。

如果要支持 causal 或 local，还需要保证 block table 和 mask 一致：table 可以包含边界 block，kernel 继续使用现有 mask；但不应包含完全越界且不会贡献 softmax 的 block，否则浪费计算。

## 核心工程改动位置

### 1. 新增 sparse 参数

文件：

- `flash.h`
- `flash_api.cpp`
- `flash_api_stable.cpp`
- `flash_attn_interface.py`

建议在 `Flash_fwd_params` 中新增：

```cpp
int const* block_sparse_indices;
int block_sparse_s;                 // fixed S
int block_sparse_num_m_blocks;
int64_t block_sparse_batch_stride;
int64_t block_sparse_head_stride;
int64_t block_sparse_mblock_stride;
int64_t block_sparse_slot_stride;
bool is_block_sparse;
```

如果第一版索引对所有 batch/head 共享，可以先只用 `(m_block, S)`，减少地址计算；高性能版本再扩展到 batch/head 维度。

API 层需要：

- Python `_flash_attn_forward` 增加 `block_sparse_indices` 和 `block_sparse_s`。
- C++ `mha_fwd` 增加 optional tensor 参数并做 dtype/shape/contiguous 检查。
- Torch schema `m.def("fwd(...")` 增加参数。
- `set_params_fprop` 或 `mha_fwd` 后处理阶段填入 `Flash_fwd_params`。

### 2. 新增 sparse 模板分发

文件：

- `flash_api.cpp`
- `flash_fwd_launch_template.h`
- `setup.py`
- `instantiations/*.cu`
- `generate_kernels.py`

不要把 sparse 写成运行时 `if` 塞进 dense hot path。建议新增模板 bool：

```cpp
bool BlockSparse
```

并把它传入：

- `run_mha_fwd_constexpr`
- `run_mha_fwd_`
- `run_flash_fwd`
- `CollectiveMainloopFwdSm90`
- scheduler 类型选择

`setup.py:576` 附近需要生成 sparse instantiation，至少覆盖 FP8 e4m3 + 常用 hdim 64/128/192/256。为控制编译爆炸，第一版可以只生成：

- `sm90`
- `e4m3`
- `non-paged`
- `non-split`
- `non-packgqa` 或固定 PackGQA 策略
- `softcap=false`

### 3. Mainloop 参数传递

文件：

- `mainloop_fwd_sm90_tma_gmma_ws.hpp`
- `flash_fwd_launch_template.h`

在 `CollectiveMainloopFwdSm90::Arguments` 和 `Params` 中加入 sparse table 指针、stride 和 `S`。在 `flash_fwd_launch_template.h:91` 的 `mainloop_args` 初始化中传入。

这一步不改变 GMMA 或 softmax，只是让 `load` 和 `mma` 能查表。

### 4. 替换 N block 枚举

文件：

- `mainloop_fwd_sm90_tma_gmma_ws.hpp`
- 可选新增 `block_sparse.h`

当前 dense 路径的 producer 和 consumer 都依赖同一个连续区间：

- producer: `mainloop_fwd_sm90_tma_gmma_ws.hpp:608`
- consumer: `mainloop_fwd_sm90_tma_gmma_ws.hpp:977`
- 区间计算: `block.h:14`

block sparse 需要新增一个小工具，例如：

```cpp
struct BlockSparseMN {
  static CUTLASS_DEVICE int get_num_sparse_blocks(...);  // returns S
  static CUTLASS_DEVICE int get_n_block(..., int sparse_slot);
};
```

然后把 dense 的：

```cpp
int n_block = n_block_max - 1;
for (; n_block >= n_block_min; --n_block) { ... }
```

改为 sparse 的固定 slot 循环：

```cpp
int sparse_slot = S - 1;
int n_block = get_n_block(m_block, bidh_kv, bidb, sparse_slot);
for (; sparse_slot >= 0; --sparse_slot) {
    n_block = get_n_block(..., sparse_slot);
    ...
}
```

必须保持 producer 和 consumer 的 slot 顺序完全一致，否则 pipeline stage 会错配。

为了降低改动风险，建议不要复用 `BlockMN::get_n_block_min_max` 表达 sparse；新建 `BlockSparseMN` 更清晰。

### 5. TMA/cp.async 加载坐标

文件：

- `mainloop_fwd_sm90_tma_gmma_ws.hpp`

TMA 路径的 K/V tile 已经通过 `tKgK_TMA(_, n_block_idx, bidb_kv_idx)` 和 `tVgVt_TMA(_, n_block_idx, bidb_kv_idx)` 选择 N block，见 `mainloop_fwd_sm90_tma_gmma_ws.hpp:749` 到 `mainloop_fwd_sm90_tma_gmma_ws.hpp:775`。因此 sparse 版本主要是把传入的 `n_block` 换成查表得到的 block。

注意点：

- 对非 paged KV，`paged_kv_manager.load_page_table_TMA(n_block)` 当前也被调用；即便没有 page table，也会计算 TMA 所需索引。sparse 版本可沿用，但要确认它不会假设连续递减。
- TMA 发起是按 tile 一次一次发。随机 sparse block 会破坏 dense 的 L2 线性预取和空间局部性。
- 如果 block table 中的 K block 已排序为递减或递增，producer/consumer 更容易保持 L2 locality。建议离线将每个 `BLK_Q` 的 `S` 个 block 排序。

### 6. Mask 与边界

文件：

- `mask.h`
- `block.h`
- `mainloop_fwd_sm90_tma_gmma_ws.hpp`

第一版非 causal/local 且 seqlen 是 `kBlockN` 整数倍时，可以完全不改 mask。若 seqlen_k 不是 `kBlockN` 整数倍，最后一个 sparse block 仍需要 `Seqlenk_mask=true`。

dense 当前只把第一轮 `n_block_max - 1` 当作可能需要 seqlen_k mask 的 block。sparse 里最后一个 K block 不一定出现在第一个 slot，因此需要：

- 每个 sparse slot 判断 `n_block == num_n_blocks - 1`，决定 `Seqlenk_mask`。
- 或者第一版要求 block table 不包含尾部不满 block，并由外部 padding。

如果支持 causal/local：

- 仍可调用现有 `Mask::apply`，传入查表得到的 `n_block`。
- 但 dense 代码把循环拆成 causal/local masked、no mask、local masked 三段以减少 mask 开销。sparse 版本的随机 block 无法按连续区间拆段，简单版本应每个 slot 都调用 mask；高性能版本可要求 block table 按 mask 类型分组。

### 7. Scheduler 是否需要改

最小可行方案不需要新增 scheduler。仍让一个 CTA 处理一个 Q tile，CTA 内处理固定 `S` 个 K tile：

- `num_blocks_m` 不变。
- grid 不增加 sparse slot 维度。
- online softmax 仍在一个 CTA 内完成，不需要 split/combine。

高性能方案可能需要 sparse-aware scheduler：

- 如果 `S` 固定，非 causal/local 的 workload 平衡天然比 dense 更简单，`StaticPersistentTileScheduler` 足够。
- 如果未来支持不同 Q block 的不同 `S`，需要类似 varlen/dynamic scheduler 的负载均衡。
- 如果把 `(m_block, sparse_slot)` 作为独立 work tile，会引入跨 slot 的 softmax/LSE/O 归约，接近 split-KV 复杂度，不建议第一版做。

### 8. Epilogue 基本无需改

文件：

- `epilogue_fwd.hpp`

只要一个 CTA 最终仍产出完整 `BLK_Q x head_dim_v` 的 O 和 LSE，epilogue 不需要理解 sparse。输出布局、BF16 输出、FP8 transpose-output 修正都可沿用。

### 9. 测试和 benchmark

文件：

- `test_flash_attn.py`
- `benchmark_flash_attention_fp8.py`

需要新增：

- sparse reference：按 block table 构造 dense mask，调用现有 `attention_ref`。
- FP8 correctness：覆盖 `q_descale/k_descale/v_descale`，验证 BF16 输出和 LSE。
- 边界 case：尾部 K block、不同行 head、GQA/MQA、`S=1/2/4/8/16`、长序列。
- benchmark：同时报告 actual sparse TFLOPS 和 dense-equivalent TFLOPS。当前 FP8 benchmark 的 dense FLOPs 公式在 `benchmark_flash_attention_fp8.py:201`。

## 性能可行性分析

### 有利因素

- Q/K/V FP8 GMMA、online softmax、PV GMMA 和 BF16 epilogue 都可以复用。
- 固定 `S` 让每个 Q tile 工作量一致，调度比动态 sparsity 简单。
- 一个 CTA 内处理完整 sparse K 集合，不需要跨 CTA softmax 归约。
- 若 block table 有序，K/V TMA 仍可以获得一定 L2 locality。

### 主要风险

- 当 `S` 很小时，Q TMA、CTA 调度、barrier、softmax finalize、epilogue 等固定开销占比变大，GMMA pipe 难以吃满。
- sparse K block 若随机分布，TMA 每次跳转到不同 K/V tile，L2 命中和 sector locality 会下降。
- dense kernel 的 loop/pipeline 对连续递减 `n_block` 做了精细重叠；sparse 查表会增加整数地址计算、分支和寄存器压力。
- 每个 slot 都做 seqlen/causal/local mask 会比 dense 的分段 mask 慢。
- 编译矩阵已经很大，新增 sparse bool 会进一步扩大 instantiation 数量。

### 接近 dense FP8 TFLOPS 的条件

更可能接近 dense 的条件：

- `S >= 8` 或 `S >= 16`，具体取决于 hdim 和 `kBlockN`。
- K block 表按 K block 编号排序，最好让相邻 Q block 复用相邻或相同 K/V block。
- seqlen_q 足够长，CTA 数足够覆盖所有 SM。
- 只做 non-causal 或外部已裁剪好的 sparse causal。
- FP8 hdim 128/192/256 这类 GMMA 算术强度较高的形状。

较难接近 dense 的条件：

- `S <= 2/4`。
- 短序列或 batch/head 太小导致 occupancy 不够。
- 完全随机 block table。
- 同时启用 varlen、paged KV、causal/local、split。

## 推荐实施路线

### Phase 1: 最小前向原型

- 只支持 SM90 + FP8 e4m3 + BF16 output。
- 只支持 non-causal、non-local、non-varlen、non-paged、non-split。
- block table 共享 batch/head，形状 `(num_m_blocks, S)`。
- 在 `mainloop.load` 和 `mainloop.mma` 内替换 N 循环。
- 所有 sparse slot 均按 table 中顺序执行。

### Phase 2: 正确性扩展

- 支持 batch/head 维度 table。
- 支持尾部 K block mask。
- 支持 GQA/MQA。
- 支持 causal/local，但先每 slot 都调用 mask。

### Phase 3: 性能优化

- 要求或提供工具将每个 Q block 的 sparse K block 排序。
- 对 mask 类型分组，减少每 slot mask 开销。
- 对常见 `S` 做模板化，例如 `S=4/8/16`，让循环可 unroll。
- 根据 sparse 模式重新调 `kBlockM/kBlockN`，小 `S` 可能需要更小 `kBlockN` 或不同 pipeline。
- benchmark actual sparse TFLOPS、dense-equivalent TFLOPS、L2 hit rate、dram throughput、sm throughput。

## 是否值得基于 FA3 改

值得。FA3 Hopper dense FP8 的价值主要在：

- 已有 FP8 e4m3 GMMA 数据路径。
- 已有 Q/K/V descale 处理。
- 已有 online softmax 与 LSE。
- 已有 BF16 output epilogue。
- 已有 SM90 TMA/pipeline/warp-specialized 结构。

但不要低估 sparse 化对 mainloop 的侵入性。它不是简单加一个 mask，因为 mask 仍会加载并计算所有 K block；真正省算力必须改变 K/V tile 枚举和加载坐标。工程上最关键的是保持 producer 和 consumer 的 sparse slot 顺序一致，并且不要破坏现有 pipeline/barrier 的时序。

最终判断：做出可用版本是中等难度；做出接近 dense FP8 kernel 实际 TFLOPS 的高性能版本是高难度，但在固定 `S`、规则 block table、长序列场景下有现实机会。
