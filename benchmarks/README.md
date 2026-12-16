# Triton WBMM inference and benchmarks

[中文说明](README_zh.md) · [Repository](../README.md) · [ICML 2026 paper](https://proceedings.mlr.press/v306/song26ae.html) · [BibTeX](../README.md#citation)

**Every timed WBMM layer uses Triton.** With frozen weights and a contiguous
NCHW input, one kernel reads the windows, mixes pixels within each channel
and writes the output in its original layout. The same operator runs in
Eager and CUDA Graph modes. A separate PyTorch calculation checks numerical
agreement outside the timer.

Use this suite to measure latency, throughput and GPU memory on synthetic
inputs. The optional baseline is native depthwise convolution (DW).
For training, checkpoint conversion and dataset evaluation, see the
[main README](../README.md).

| What do you want to measure? | Task | Input size option | Default output |
|---|---|---|---|
| One operator on a feature map | `operators` | `--feature-sizes 14 28 56` | Feature map of the same shape |
| Image classification | `classification` | `--image-sizes 224` | 1,000 logits per image |
| UPerNet segmentation | `segmentation` | `--image-sizes 512` | Semantic labels |
| Cascade Mask R-CNN detection | `detection` | `--image-sizes 800x1344` | Separate fixed-RoI and full detection results |

[Setup](#environment) · [Quick start](#quick-start) · [Options](#dimensions-and-modes) · [Results](#interpreting-speed-and-memory) · [Network examples](#network-inference) · [WBMM math](#what-the-operator-computes) · [Kernel selection](#choosing-a-tile) · [Python API](#call-the-operator-from-python)

## Quick start

Run the [launcher](run.sh) from the repository root. To preview the cases
without PyTorch or a GPU, use `--dry-run` in place of `--check-only`.

WBMM timing requires an NVIDIA GPU and a [CUDA environment](#environment).
The default runs both Eager (a Python call for each forward) and Graph
(replay of a captured forward for a fixed shape).

### Check one shape

```bash
bash benchmarks/run.sh list

CUDA_VISIBLE_DEVICES=0 bash benchmarks/run.sh operators \
  --window-sizes 14 --feature-sizes 28 --channels 256 \
  --batch-sizes 1 --precisions fp16 --execution both --check-only
```

This checks a single `[1,256,28,28]` tensor with **four 14×14 windows per
channel**. A successful check gives two `checked` rows, one for Eager and
one for Graph. Remove `--check-only` to validate and time the same calls.
Add `--dw-kernels 5 13` to include two baselines.

### Compare operators and networks

```bash
CUDA_VISIBLE_DEVICES=0 bash benchmarks/run.sh operators \
  --window-sizes 7 14 --dw-kernels 5 13 \
  --feature-sizes 14 28 56 --channels 256 \
  --batch-sizes 1 32 128 --precisions fp16 --execution both

CUDA_VISIBLE_DEVICES=0 bash benchmarks/run.sh classification \
  --model wbmm_t --window-sizes 7 14 --dw-kernels 5 13 \
  --image-sizes 224 384 --batch-sizes 1 8 \
  --precisions fp16 --execution both
```

The first sweep plans **72 rows** (3 map sizes × 3 batches × 2 modes ×
4 operator settings). The second plans **32 rows** (2 image sizes ×
2 batches × 2 modes × 4 settings). Each DW kernel runs once for both
windows under matching conditions. Start with `--batch-sizes 1` for
large images.

The launcher prints the CSV path. By default, standalone results go to
`output/wbmm/<timestamp>/results.csv` and network results go to
`output/end_to_end/<timestamp>/fps.csv`. Each directory also contains
`config.json` with the arguments and environment.

## Operator choices

Use `bash benchmarks/run.sh list` or append `--list-methods` to a task.
All four tasks accept the same choices.

| Example options | What runs |
|---|---|
| `--window-sizes 7 14` | Only `WBMM-Triton`, once for each window. `--methods wbmm` is the default and `triton` is an alias |
| `--window-sizes 14 --dw-kernels 5 13` | `WBMM-Triton` with a 14×14 window and `DW-Std` with 5×5 and 13×13 kernels |
| `--methods dw --dw-kernels 13` | Only `DW-Std` with a 13×13 kernel |
| `--methods all` | Both methods, using the requested windows and DW kernels. DW defaults to 5 and 13 |

`WBMM-Triton` uses a separate set of relative weights for each channel.
`DW-Std` slides one filter per channel over the whole feature map. The
[baseline section](#how-the-depthwise-baseline-works) explains which layers
change in a network. `R`, `M` and `P` in the log are [weight layouts](#weight-storage-inside-the-triton-operator)
chosen internally for the same WBMM operation.

Add `--tune` for [local 14×14 tile selection](#choosing-a-tile). Without it,
the GPU, shape, precision, mode and weight budget determine the schedule.
Both paths report one WBMM result per window and test condition.

To focus on the 14×14 window, run the following **36 cases** without DW.

```bash
CUDA_VISIBLE_DEVICES=0 bash benchmarks/run.sh operators \
  --window-sizes 14 --feature-sizes 14 28 56 --channels 256 \
  --batch-sizes 1 32 128 --precisions fp16 tf32 --execution both --tune
```

## Dimensions and modes

| Option | Example | Meaning |
|---|---|---|
| `--window-sizes` | `7 14` or `7x7 14x14` | Both drivers. Square sides 1–32, specialized for 7 and 14. `--window-size` is an alias |
| `--dw-kernels` | `3 5 13 27` | Both drivers. Positive odd sides, also accepts `5x5 13x13`. One baseline per K for the same input |
| `--feature-sizes` | `7 14 28 56 28x56` | Operators only. Whole feature map side or H×W. `--channels` defaults to 256 |
| `--image-sizes` | `224 384 512x768` | Networks only. Three RGB input sizes of 224×224, 384×384 and 512×768 |
| `--image-size` | `512 768` | Single-size compatibility option. Two numbers specify a single H W pair. Also accepts `224` or `512x768` |
| `--batch-sizes`, `--precisions` | `1 8 32`, `fp16 bf16 fp32 tf32` | Run each batch and dtype separately |
| `--execution` | `both` | `eager`, `graph` or `both`. Each mode is timed separately |

Running `bash benchmarks/run.sh operators` schedules **42 GPU cases**.
Defaults are FP16, 256 channels, batches 1, 32 and 128, and both modes. For 7×7 windows it uses map sides 7, 14, 28 and 56. For 14×14
windows it uses 14, 28 and 56. Explicit `--feature-sizes` apply to every
window. Partial windows are padded and cropped by default. `--no-pad` skips
unaligned WBMM cases. DW always runs on the original map.

## Interpreting speed and memory

Filter the CSV to `status=ok` for performance comparisons. A `checked` row
passed validation only. A `skipped_shape` row did not run. For failures,
read `error`. A summary of passed checks alone gives no timing information.

| Question | Where to look |
|---|---|
| How long does a batch take? | `median_ms_batch` is the median batch latency in milliseconds. Lower is faster |
| How many samples run per second? | `fps = 1000 × batch size / median_ms_batch`. One sample is a whole feature map or one image |
| How does WBMM compare with DW? | `speedup_vs_dw5` and `speedup_vs_dw13` give WBMM FPS divided by DW FPS for the corresponding kernel |
| Which Triton kernel ran? | See `selected_layout` and `schedule` for one operator, or the stage names in the network `schedule` |

For example, `1.200x vs DW5` means **20% higher throughput**. At the same
batch size the latency reduction is `1 − 1/1.2 ≈ 16.7%`. The driver matches
task, input shape, batch, precision, execution mode, input copy and detection
scope. Ratios stay blank if a matching baseline is unavailable. Compare
Eager with Eager and Graph with Graph. For a timed device-to-device input
copy in both modes, use `--input-refresh both`. The default reuses the
resident input.

### GPU memory

The terminal shows `peak=` for the timed run, `capture=` for CUDA Graph
capture and `prepared=` for extra WBMM weights, all in MiB. Use `--no-memory`
or `--no-show-memory` to hide these values and `--show-memory` to enable
them explicitly. The CSV retains the fields in either case.

| CSV field | Meaning |
|---|---|
| `resident_allocated_mib` | Live PyTorch GPU allocations after warmup and synchronization, just before timing |
| `peak_allocated_mib` | Peak after resetting the counter, including live inputs, weights, caches and graph buffers |
| `capture_peak_allocated_mib` | Peak during CUDA Graph capture (`capture=` in the terminal). Empty for Eager and validation-only runs |
| `extra_peak_mib` | Peak minus resident allocation. Graph replay may use zero additional memory because capture has already allocated its buffers |
| `matrix_cache_mib` | Additional retained Triton weights P or M in MiB. Already included in resident memory |

**Read the peaks separately.** Capture and replay share live allocations,
so adding their peaks counts that storage twice. A graph can reuse memory
allocated during capture even when `extra_peak_mib` is zero. In full
detection, `capture=` covers the graph prefix and `peak=` covers the timed
hybrid forward. `prepared=` is already included in resident memory.

These counters cover PyTorch allocations on the selected GPU. They exclude
unused allocator reservations and other processes. The `--cache-mib` limit
applies only to extra prepared weights. CPU and check-only rows have no
CUDA timing peaks.

## Network inference

```bash
CUDA_VISIBLE_DEVICES=0 bash benchmarks/run.sh classification \
  --model wbmm_t --batch-sizes 1 8 16 32 64 128 \
  --precisions fp16 --execution both
CUDA_VISIBLE_DEVICES=0 bash benchmarks/run.sh segmentation --model wbmm_t
CUDA_VISIBLE_DEVICES=0 bash benchmarks/run.sh detection --model wbmm_t --detector-scope full
```

### What changes in WBMM-T?

The [model adapter](model_variants.py) temporarily replaces only the `W`
layers. For a 224×224 input, the [classification backbone](../wbmm_reparam.py)
has the following stages. The table shows the effect of choosing a 14×14
window with `--model wbmm_t --image-sizes 224 --window-sizes 14`.

| Stage | Feature map | Channels | `W` layers tested | Original 3×3 `D` layers | Windows per channel per image at each `W` layer |
|---|---|---:|---:|---:|---|
| S1 | 56×56 | 80 | 0 | 3 | No WBMM layer |
| S2 | 28×28 | 160 | 2 | 1 | 4 complete windows |
| S3 | 14×14 | 320 | 9 | 9 | 1 complete window |
| S4 | 7×7 | 640 | 3 | 0 | 1 partial window with 49 valid pixels |

A DW run replaces those 14 `W` layers and keeps all 13 original `D` layers.
The standalone test defaults to 256 channels. To match the input shape of
one S3 layer, use `--feature-sizes 14 --channels 320 --window-sizes 14`.
The standalone product omits the network's fused bias and surrounding layers.

### Segmentation and detection

UPerNet returns semantic labels by default. `--seg-output logits` keeps
all 150 scores. For detection, `--detector-scope` controls how much work is
included.

- `full` times proposal generation, cascade heads, NMS and mask postprocessing.
  In Graph mode this is labeled `hybrid`. Backbone, FPN and RPN replay in a
  graph. Dynamic work runs in Eager and stays inside the timer.
- `fixed-roi` uses [precomputed boxes](fixed_roi.py) and times the backbone,
  FPN, RPN and all three box and mask stages. It excludes dynamic selection
  and final postprocessing. The default `--detector-scope both` records
  these scopes separately. For full detection, check `detections_per_image`
  because `--score-thr` and proposal counts affect the work.

### Weights and window sizes

The default uses random weights and 7×7 windows. For a sweep over
multiple window sizes, keep the random weights and use `wbmm_t` or `wbmm_s`.

- `--pretrained` downloads the released weights for a 7×7 window.
  `--checkpoint PATH` loads a local checkpoint for one task and one matching
  window size. For 14×14, use random weights or a matching local checkpoint.
- `wbmm_p` and `wbmm_n` support classification. Their WBMM windows must
  be at least 3×3 and fill the final feature map exactly. Examples include
  a 224×224 input with a 7×7 window and a 448×448 input with a 14×14
  window. A mismatched final feature map gives `skipped_shape`.
- Segmentation and detection use `wbmm_t` or `wbmm_s` and the
  [native inference heads](native_dense.py).

## How the depthwise baseline works

The [standalone operation](operators.py) is `Conv2d(C, C, K, stride=1,
padding=K//2, groups=C, bias=False)`. It slides across the entire map and can
cross a WBMM window boundary. DW and WBMM have different mathematics, so
each is checked against its own reference.

The [network adapter](model_variants.py) replaces only `W` sites with native
depthwise layers with bias. Existing 3×3 `D` layers, the remaining backbone
weights and task heads are shared. The host holds the original WBMM weights
for each window and only the active variant is placed on the GPU. The DW
replacements have seeded random weights even when the rest of the model
uses `--pretrained`. This experiment measures throughput and memory.
It does not evaluate accuracy. Check `detections_per_image` because dynamic
detection work can change with the model outputs.

## Measurement and validation

The [operator](benchmark_wbmm.py) and [network](benchmark_end_to_end.py)
drivers generate synthetic inputs with fixed seeds. The [execution code](execution.py)
controls capture, replay and timing. Operator inputs and weights use the
specified storage dtype. Networks use autocast for
`fp16` and `bf16`. `fp32` disables TF32, while `tf32` allows TF32 operations
on FP32 storage.

- **Eager** invokes the forward from Python on each iteration, reusing
  the prepared layout and compiled launch. For fixed standalone inputs,
  a compatible launcher binds the constant pointers and checks the input
  buffer on each call. Each Eager invocation still creates a fresh output.
  The model adapter passes changing layer inputs through the normal dispatcher.
- **Graph** captures a fixed shape and stable addresses, then times CUDA
  Graph replay. Recapture for a new shape. Compilation, weight packing,
  optional tuning, validation, warmup and graph capture are outside the timer.
- **Input refresh** defaults to `--input-refresh none`. Both modes reuse
  a resident input. `--input-refresh both` includes one device-to-device
  copy per call in both modes. `--input-refresh graph` includes it only
  in Graph. Graph captures the copy as a node. Disk reads
  and host-to-device transfers are excluded.
- **WBMM correctness** uses [PyTorch](operators.py) padding, `unfold`, `bmm` and
  cropping. Every operator output element, shape, dtype and layout is
  checked on a negated input and again after restoring it. This catches
  stale replays. Model checks include the first image at every W site and
  the full batch of logits or detection FPN features.
- **CUDA operator timing** uses 10 warmups and five CUDA event intervals of
  50 calls each. Divide each interval by 50, then compute median and P90
  over those five means. **Network timing** uses five warmups and three
  rounds of 20 calls, synchronizing after each forward. Median and P90
  use the individual wall-clock batch latencies. Adjust `--warmup`,
  `--iterations` and `--repeats` as needed.

Use the [CSV files](#quick-start) to compare results within the same task.
Network time also includes downsampling, feed-forward layers and task
heads. Measure the full model separately to assess an operator speedup.

| Additional CSV fields | Interpretation |
|---|---|
| `operator`, `method`, `window`, `dw_kernel` | Method key, display name and the applicable window or kernel side |
| `execution`, `input_copy` | Actual execution mode and whether the timer includes the input copy |
| `p90_ms_batch`, `run_medians_ms` | P90 latency and the values recorded for each round. CUDA operators record one mean per round. Networks record the median of the individual batch latencies in each round |
| `windows_per_channel`, `padded` | Standalone WBMM window count across the batch and whether the map needs boundary padding |
| `wbmm_sites`, `dw_sites`, `unchanged_3x3` | Network layer counts for WBMM, replacement DW and original 3×3 DW |
| `scope`, `graph_coverage` | Which network outputs are included and which part of the forward runs in a graph |
| `max_abs_error`, `rel_l2` | The operator reports maximum absolute error across both input checks. WBMM network rows add relative L2 error for the logits or detection FPN features |

## Environment

Use a separate Linux environment for these optional benchmarks. This
example targets an NVIDIA GPU supported by the CUDA 12.4 wheels.

```bash
conda create -n wbmm-bench python=3.10 -y
conda activate wbmm-bench
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install timm==0.6.13
python -c 'import torch, triton, torchvision; print(torch.__version__, torchvision.__version__, triton.__version__, torch.cuda.get_device_name(0))'
```

For another CUDA setup, use a matching [PyTorch and torchvision build](https://pytorch.org/get-started/locally/)
and its paired Triton version. The GPU path requires a working NVIDIA driver
and a host C compiler. Use SM80 or later for BF16 and TF32. Network runs use
timm, and detection uses torchvision RoIAlign and NMS. The original training
environment does not need Triton.

## Checks

```bash
bash benchmarks/run.sh operators --dry-run
bash benchmarks/run.sh operators --check-only --window-sizes 14 --feature-sizes 29x43 --pad --batch-sizes 1
bash benchmarks/run.sh operators --device cpu --methods dw --check-only --channels 4 --batch-sizes 1
python -m unittest benchmarks.test_wbmm benchmarks.test_comparison -v
TRITON_INTERPRET=1 python -m unittest benchmarks.test_wbmm.TestWBMM.test_triton_math -v
```

The CPU command exercises native depthwise convolution in FP32 Eager.
The interpreter checks the Triton kernel math. CUDA Graph capture, replay
and GPU throughput checks require an NVIDIA GPU.

## What the operator computes

WBMM stands for Windowed Batch Matrix Multiplication. For each channel of
a contiguous `[B,C,H,W]` input, divide each image into non-overlapping
$s\times s$ windows. Flatten the $d=s^2$ pixels of each window in row-major
order. Each channel has

$$
L = B\left\lceil H/s\right\rceil\left\lceil W/s\right\rceil
$$

windows. Conceptually the input is `[C,L,d]`. Each channel multiplies its
`[L,d]` matrix by its own `[d,d]` weights on the right. Channels form the
batch dimension of the BMM. Every window of a given channel shares its
weights. There is no mixing between windows or between channels in this
operator. For example, a `[1,256,28,28]` input with 14×14 windows gives
`[256,4,196] @ [256,196,196] → [256,4,196]`. Write those four windows
back to their original locations.

Let $p=(p_y,p_x)$ be an input position, $q=(q_y,q_x)$ an output position,
$k=p_y s+p_x$ and $n=q_y s+q_x$. With the relative table shown in 2D,

$$
M_c[k,n]=R_c[p_y-q_y+s-1,\;p_x-q_x+s-1],
\qquad
Y_c[\ell,n]=\sum_{k=0}^{d-1} X_c[\ell,k]\,M_c[k,n]+b_c .
$$

**The offset is input minus output.** For example, set only `R[6,7]` to
one in a 7×7 window with zero bias. Every output reads the pixel to its
right. The last column is zero even if another window is adjacent. The
[boundary test](test_wbmm.py) checks this sign convention.

- The **standalone operator** measures the window product with zero bias
  and no additional shortcut, normalization or activation.
- The **network adapter** uses the repository's [deployment conversion](../reparameterize.py).
  The inner identity, foldable normalization and applicable P/N final-stage
  small convolution branches are absorbed into `R_fused` and `bias_fused`.
  The kernel rounds the product to the weight dtype before adding the channel
  bias. Outer residuals, SE, FFN and the original 3×3 `D` blocks stay in place.
- **Partial windows** use bottom and right zero padding with a crop to the
  original shape. Use `--no-pad` to skip these cases in an operator sweep.
  The network adapter handles them automatically. Masked loads and stores
  avoid materializing a padded image inside the Triton operator.

## Weight storage inside the Triton operator

The log prefix gives the selected weight layout. These are internal formats
of one WBMM operator. [PreparedWBMM](fused_triton.py) prepares weights once,
before benchmarking a fixed shape. The original relative table stays available.

| Prefix | Representation | Elements per channel | Extra storage for C=256 in FP16 / TF32 |
|---|---|---:|---:|
| `R` | Use the original relative table directly | 169 for 7×7 or 729 for 14×14 | 0 / 0 MiB |
| `M` | Expand 7×7 weights to a 49×49 matrix | 2,401 | 1.17 / 2.34 MiB |
| `P` | Pack 14×14 offsets into 14×27×16 | 6,048 | 2.95 / 5.91 MiB |

### Reusing 14×14 weights

The 14×14 packing exploits vertical translation of relative offsets.
For input `(iy, ix)` and output `(oy, ox)`, [pack14](operators.py) stores

$$
P_c[ix,t,ox] = R_c[26-t,13+ix-ox], \quad t=13-iy+oy.
$$

Here `t` ranges from 0 to 26. The final two columns of every 16-element
row are zeros. For a fixed input, a single slice of 14 consecutive rows
covers all 196 outputs. Shifting the start row by the input height offset
recovers the correct coefficients without a full matrix. The [test](test_wbmm.py)
checks every input-output pair, including both signs of each displacement.

A full 196×196 matrix has 38,416 elements per channel. P uses **84.26% fewer
elements** than this matrix. At C=256 the extra allocation goes from 18.76
to 2.95 MiB in FP16 and from 37.52 to 5.91 MiB in TF32 with FP32 storage.
This comparison concerns the prepared weights alone. Measure throughput and
total peak allocation separately on the target GPU.

`--cache-mib` defaults to 256. One operator or all WBMM sites in one network
share this budget in forward order. A site uses R if its prepared weights
would exceed the remaining budget. Use `--cache-mib 0` to keep only R.
The cap excludes other parameters, activations, and validation temporaries.
The Python API also accepts arbitrary dense weights as input, preserving
their values even if they lack relative-position symmetry.

## Choosing a tile

[policy.py](policy.py) selects an initial schedule using the number of
windows per channel `L`, GPU architecture, precision and execution mode.
For a 14×14 window, the same 28×28 map gives `L=4` at batch 1 and `L=128`
at batch 32. The former groups output rows within a window. The latter
reuses packed weights across many windows.

The table assumes complete windows, relative weights, ordinary 32-bit
indexing and enough memory for weight preparation.

| Window | L | Initial schedule |
|---|---:|---|
| 7×7 | 1–4 | M, `lanes7-mv1` or `mv2` for even L and C ≥ 128. TF32 uses `dot16` |
| 7×7 | 5–64 | R in Eager, M in Graph, `lanes7-dot16/32/64` |
| 7×7 | >64 | R, `lanes7-dot64` |
| 14×14 | 1 | R, `fold14`. SM86 uses reduction steps of 32 for TF32 and 64 otherwise. Other targets start at 32 for Eager or 64 for Graph |
| 14×14 | 2–4 | R, `row14-16x16-2w`. SM120 uses `row14-16x32-2w` |
| 14×14 | 5–16 | R, `row14-32x16-4w`. SM120 uses `row14-32x32-4w` |
| 14×14 | 17–63 | R, `stripe14-32-4w` |
| 14×14 | ≥64 | P, `packed14-64x128-4w`. With a limited budget use R and `stripe14-64-4w` |

For example, B=32 on a 28×28 map has `L=32×2×2=128`. The initial label
`[P/packed14-64x128-4w]` means packed weights, 64 windows per row tile,
128 output lanes per tile and four warps. Each group of 64 windows needs
two stripes. Each stripe writes 7×14 = 98 valid pixels per window. The
remaining 30 lanes are masked. With 128 windows this takes four Triton
programs per channel in one kernel launch.

With `--tune`, the [selector](tuning.py) tests up to seven candidates
for a complete 14×14 shape. For 2–63 windows, it can try both direct R
and packed P if the budget allows. If P loses, its trial allocation
is released. `--cache-mib 0` restricts the search to R.

1. Check candidate results on the first image against the initial launch.
2. Rotate candidate order over five CUDA event trials. Eager uses repeated
   launches. Graph uses temporary replays with preallocated inputs and outputs.
3. Keep the initial tile on a near tie. A candidate in the same layout must
   reduce median trial time by more than 2%. Switching from R to extra
   persistent P storage requires a reduction above 5% over the selected R tile.
4. Reuse the winning schedule in the current process for matching device,
   shape, mode, dtypes, alignment and eligible tiles. Run the usual numerical
   checks and measurements separately. The trial excludes input refresh and
   output allocation. The final benchmark follows the specified refresh mode.

`--dry-run` previews a generic target. The final CSV records the actual
layout and schedule. All commands produce a single WBMM row per case.
Partial windows, 7×7 and general shapes keep the fixed policy.

## How the kernels work

After preparation, one Triton launch reads a contiguous NCHW input, computes
the products and writes the final output. There is no global buffer of
rearranged windows. Each program owns disjoint output elements. Accumulation
uses FP32. The suffix `1w`, `2w` or `4w` counts warps per program. The other
numbers depend on the kernel family.

### [lanes7](kernels.py)

Map 49 pixels onto a logical 8×8 grid. Masking 15 unused slots lets the
kernel decode coordinates with a shift and a mask. Weights still use the
actual 13×13 relative table or 49×49 dense matrix.

- `mv1` and `mv2` reuse a weight tile for one or two vector-matrix products.
  Elementwise multiplication followed by a sum over the input positions
  avoids wasting a large matrix row tile on very few windows.
- `dot16`, `dot32` and `dot64` group that many windows into the left side of
  a `tl.dot`. Missing rows of the final tile are masked. TF32 uses `dot`
  even at very small window counts.

### [14×14 kernels](kernels14.py)

1. **`fold14` uses output rows as matrix rows.** With one window, a direct
   `[1,196] × [196,196]` product leaves many matrix rows idle. For output
   $(r,13-j)$ and input $(r+t-13,u)$ the table address simplifies to
   $R[t,u+j]$, independent of $r$. Fourteen output rows can share that
   weight tile. In `16x16x64` the numbers give the number of folded row
   slots, the matrix row tile and the reduction step. A tight 27×14 span
   uses 384 reduction slots. `flat14` exploits the single contiguous
   14×14 image. It checks the flat input offset `(r-13)*14+k` against
   `[0,196)`, removing the row and column decomposition from input loads.
2. **`row14` groups four output rows per window.** Row bands start at
   $a=0,4,8,10$. For an offset $r$ in a band, input row $r+t-3$ and output
   row $a+r$ select relative row $10+t-a$. The 238 source positions use
   240 slots for a step of 16 or 256 slots for a step of 32. The final band writes only rows 12 and
   13 to avoid duplicate stores. `32x32` means 32 matrix rows and 32 terms
   per reduction step. Each program then covers up to eight windows.
3. **`stripe14` splits the output into two 7×14 stripes.** Each program
   processes one stripe of up to 16, 32 or 64 windows. It loads two input rows per
   iteration for seven iterations. Reversing the destination coordinates
   converts the table index to a sum of source and reflected destination
   offsets, so horizontal weight addresses increase consecutively. Stores
   restore the original output orientation.
4. **`packed14` and `span14`** use 128 output lanes per stripe and
   the same P allocation. `packed14` masks the last row of each eight-row
   tile. `span14` reads consecutive spans of rows 0–7 and 6–13 and writes
   only rows 0–6 and 7–13, respectively. No row has two writers. The
   `linear` loop reduces 192 inputs in chunks of 32 and masks a 16-lane
   tail with four live inputs. `pairs` takes two 14-pixel rows at a time
   in seven uniform steps. `1s` and `2s` indicate pipeline stages.
5. **`crop14-lanes7` skips zero pixels on a 7×7 map.** A final network
   stage may have only 49 valid positions. In this case a 7×7 tile reads
   the central offsets of the original 27×27 table with pitch 27. It
   preserves the specified 14×14 weights.
6. **`dense14`** handles arbitrary 196×196 matrices passed directly to
   the Python API. The normal benchmark starts from relative weights.
7. **`band14`** folds `F=2` or `F=4` output rows from each window into
   the left operand. For row offset `r` and band origin `a`, the input
   and output rows are `t+r-F+1` and `a+r`. Their difference cancels `r`.
   The table lookup uses R row `14-F+t-a` or P row `12+F-t+a`. A single
   weight tile can serve F output rows. The last band masks any overlap.

### [General dot](kernels.py)

A masked matrix product handles other partial 14×14 windows,
other square window sizes from 1 to 32, and large
NCHW address offsets. `dot-64x64x32-4w` denotes a 64-window row tile,
64 outputs, a 32-term reduction step and four warps. The 7×7 kernel has
its own border masks and stays on `lanes7` for regular address ranges.

## Call the operator from Python

```python
import torch
from benchmarks.fused_triton import PreparedWBMM
from benchmarks.execution import Execution

with torch.inference_mode():
    x = torch.randn(1, 256, 28, 28, device="cuda", dtype=torch.float16)
    r = torch.randn(256, 27 * 27, device=x.device, dtype=x.dtype) * 0.02
    op = PreparedWBMM(r, window=14)
    run = Execution(op, x, mode="graph")
    y = run().clone()
    print(op.plan.label, y.shape, op.matrix_mib)
```

The fixed policy selects `R/row14-16x16-2w` on most targets and
`R/row14-16x32-2w` on SM120. For Eager, call `y = op(x)` inside
`torch.inference_mode()`.
Reuse the operator with frozen weights and rebuild after weight changes.
With Graph, update the existing input via `x.copy_(new_x)`. Replay reuses the
output buffer, so clone any output that must survive the next call. This
implementation is inference-only.
