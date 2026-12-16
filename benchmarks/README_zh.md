# Triton WBMM 推理算子与测速

[English](README.md) · [项目主页](../README.md) · [ICML 2026 论文](https://proceedings.mlr.press/v306/song26ae.html) · [BibTeX 引用](../README.md#citation)

**本目录中所有参与测速的 WBMM 层均由 Triton 实现。** 权重冻结、输入为连续的 NCHW 张量时，一个 Triton 内核就能完成窗口读取、逐通道窗口内矩阵乘法和结果写回。Eager 和 CUDA Graph 使用同一个 WBMM 算子。程序在计时前用独立的 PyTorch 实现校验 WBMM 输出。

这里用合成输入测量推理延迟、吞吐量和显存占用，可选用原生逐通道卷积（DW）作对照。训练、权重转换和数据集精度评估请参阅[项目主页](../README.md)。

| 想测什么 | 子命令 | 输入尺寸示例 | 默认输出 |
|---|---|---|---|
| 一层算子处理特征图 | `operators` | `--feature-sizes 14 28 56` | 与输入同形状的特征图 |
| 图像分类 | `classification` | `--image-sizes 224` | 每张图 1,000 个类别分数 |
| UPerNet 语义分割 | `segmentation` | `--image-sizes 512` | 逐像素语义标签 |
| Cascade Mask R-CNN 目标检测 | `detection` | `--image-sizes 800x1344` | 分别记录固定候选框和完整检测结果 |

[环境配置](#环境配置) · [快速开始](#快速开始) · [尺寸设置](#如何设置尺寸) · [结果解读](#如何对比速度与显存) · [整网示例](#整网命令) · [计算原理](#wbmm-计算的是什么) · [内核选择](#怎样选择分块) · [Python 接口](#在代码中调用)

## 快速开始

以下命令均在仓库根目录运行，统一使用[启动脚本](run.sh)。如果只想预览测试计划，把下面的 `--check-only` 换成 `--dry-run`，无需安装 PyTorch 或使用 GPU。

实际运行 WBMM 需要 NVIDIA GPU 和 [CUDA 环境](#环境配置)。默认分别测试 Eager（每次由 Python 调用前向）和 Graph（固定形状下重放已捕获的 CUDA Graph）。

### 先验证一组输入

```bash
bash benchmarks/run.sh list

CUDA_VISIBLE_DEVICES=0 bash benchmarks/run.sh operators \
  --window-sizes 14 --feature-sizes 28 --channels 256 \
  --batch-sizes 1 --precisions fp16 --execution both --check-only
```

输入形状为 `[1,256,28,28]`，**每个通道有 4 个 14×14 窗口**。校验成功后，Eager 和 Graph 各有一行 `checked`。去掉 `--check-only` 即可在校验后测速。再加 `--dw-kernels 5 13`，就能同时对比两种逐通道卷积。

### 批量对比单算子和整网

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

第一条命令计划运行 **72 组**（3 种特征图 × 3 个批量 × 2 种执行模式 × 4 种算子配置）。第二条计划运行 **32 组**（2 种图像尺寸 × 2 个批量 × 2 种执行模式 × 4 种算子配置）。同一条件下，每种 DW 卷积核只测一次，两个窗口共用该结果。高分辨率整网建议从 `--batch-sizes 1` 开始。

终端会打印 CSV 路径。单算子默认写入 `output/wbmm/<时间戳>/results.csv`，整网写入 `output/end_to_end/<时间戳>/fps.csv`。同目录的 `config.json` 记录运行参数和环境。

## 可选算子

四种任务都支持下列选项。可用 `bash benchmarks/run.sh list` 查看，或在子命令后加 `--list-methods`。

| 参数示例 | 测试内容 |
|---|---|
| `--window-sizes 7 14` | 只测 `WBMM-Triton`，每个窗口各一次。默认方法为 `--methods wbmm`，也可写 `triton` |
| `--window-sizes 14 --dw-kernels 5 13` | 测 14×14 的 `WBMM-Triton`，同时测 5×5 和 13×13 的 `DW-Std` |
| `--methods dw --dw-kernels 13` | 只测 13×13 的 `DW-Std` |
| `--methods all` | 按指定的窗口和卷积核尺寸运行两种方法。未指定 DW 核尺寸时默认测 5 和 13 |

`WBMM-Triton` 在每个通道内使用独立的相对位置权重。`DW-Std` 在整张特征图上逐通道滑动卷积核，整网中替换的层见[逐通道卷积怎样接入](#逐通道卷积怎样接入)。日志中的 `R`、`M`、`P` 表示同一个 WBMM 算子内部的[权重布局](#triton-内部的权重布局)，由程序自动选择。

传入 `--tune` 可以在目标 GPU 上为完整的 14×14 窗口[选择分块](#怎样选择分块)。省略时按设备、形状、精度、执行模式和权重预算确定配置。两种方式对同一测试条件下的每种窗口都只报告一条 WBMM 结果。

只测 14×14 的 WBMM 可以运行下面的命令，共 **36 组**。追加 `--dw-kernels 5 13` 可加入两个对照。

```bash
CUDA_VISIBLE_DEVICES=0 bash benchmarks/run.sh operators \
  --window-sizes 14 --feature-sizes 14 28 56 --channels 256 \
  --batch-sizes 1 32 128 --precisions fp16 tf32 --execution both --tune
```

## 如何设置尺寸

| 选项 | 示例 | 作用 |
|---|---|---|
| `--window-sizes` | `7 14` 或 `7x7 14x14` | 单算子与整网共用。方形窗口边长 1–32，7 和 14 有专用内核。`--window-size` 是等价写法 |
| `--dw-kernels` | `3 5 13 27` | 单算子与整网共用。正奇数，可写 `5x5 13x13`。每个核在同一测试条件下只测一次 |
| `--feature-sizes` | `7 14 28 56 28x56` | 仅单算子。每个值表示整张特征图的边长或高×宽。`--channels` 默认 256 |
| `--image-sizes` | `224 384 512x768` | 仅整网。这里是三种 RGB 输入尺寸，分别为 224×224、384×384、512×768 |
| `--image-size` | `512 768` | 兼容原来的单尺寸接口。两个数表示一张高 512、宽 768 的图片。也支持单个 `224` 或 `512x768` |
| `--batch-sizes`、`--precisions` | `1 8 32`、`fp16 bf16 fp32 tf32` | 按批量和精度分别运行 |
| `--execution` | `both` | 可选 `eager`、`graph` 或 `both`，每种模式单独计时 |

直接运行 `bash benchmarks/run.sh operators` 会安排 **42 组** CUDA 测试。默认 FP16，批量为 1、32、128。7×7 窗口测边长 7、14、28、56，14×14 窗口测边长 14、28、56。明确传入 `--feature-sizes` 时，所有窗口都用同一组尺寸。边缘不足时自动补零并裁回，`--no-pad` 可跳过不整除的 WBMM 组合，DW 仍按原尺寸运行。

## 如何对比速度与显存

比较性能时先筛选 `status=ok` 的记录。`checked` 表示只通过了校验，`skipped_shape` 表示跳过了该尺寸。失败原因见 `error`。汇总中的 `passed` 同时适用于校验和正式测速，判断有没有速度数据要看各行的状态。

| 想了解什么 | 查看哪些字段 |
|---|---|
| 处理一批输入需要多久 | `median_ms_batch` 是整批延迟的中位数，单位为毫秒，越小越快 |
| 每秒能处理多少个样本 | `fps = 1000 × 批量 / median_ms_batch`。单算子的一个样本是一张完整特征图，整网的一个样本是一张图像 |
| WBMM 比逐通道卷积快多少 | `speedup_vs_dw5`、`speedup_vs_dw13` 分别表示 WBMM 的 FPS 除以对应 DW 的 FPS |
| 实际运行了哪个 Triton 内核 | 单算子看 `selected_layout` 和 `schedule`，整网看 `schedule` 中各阶段的记录 |

例如，`1.200x vs DW5` 表示**吞吐量提高 20%**。批量相同时，对应的延迟降幅为 `1 − 1/1.2 ≈ 16.7%`。程序按任务、输入形状、批量、精度、执行模式、输入复制方式和检测范围匹配基线，缺少对应基线时留空。Eager 和 Graph 分开比较。默认复用设备上的输入，如需两种模式都计入一次设备到设备的数据复制，使用 `--input-refresh both`。

### GPU 显存

终端默认显示计时峰值 `peak=`、CUDA Graph 捕获峰值 `capture=` 和 WBMM 额外权重 `prepared=`，单位均为 MiB。用 `--no-memory` 或 `--no-show-memory` 隐藏，`--show-memory` 显式开启。开关只影响终端，CSV 始终保留这些字段。

| CSV 字段 | 含义 |
|---|---|
| `resident_allocated_mib` | 预热并同步之后、计时之前，PyTorch 在当前设备上仍分配的显存 |
| `peak_allocated_mib` | 重置峰值计数器后，在计时期间观测到的总分配峰值，包含已有的输入、权重、缓存和图缓冲区 |
| `capture_peak_allocated_mib` | CUDA Graph 捕获期间的分配峰值，终端显示 `capture=`。Eager 和仅校验的记录留空 |
| `extra_peak_mib` | 总峰值减去计时前常驻量。Graph 重放会复用已分配的内存，因此该值可能为 0 |
| `matrix_cache_mib` | Triton 额外常驻权重 P 或 M 的元素字节数换算为 MiB。这部分已包含在常驻量中，不要重复相加 |

**捕获峰值与重放峰值应分别查看。** 两者包含相同的常驻数据，相加会重复计算。即使 `extra_peak_mib` 为零，重放时仍可能使用捕获期间分配的存储。完整检测的 `capture=` 只覆盖骨干、FPN 和 RPN，`peak=` 覆盖计时的完整混合前向。`prepared=` 已计入常驻量。

这些数值统计当前 GPU 上 PyTorch 已分配的显存，排除空闲的保留池和其他进程的占用。`--cache-mib` 只限制额外准备的权重。CPU 运行和仅校验的记录没有 CUDA 计时峰值。

## 整网命令

```bash
CUDA_VISIBLE_DEVICES=0 bash benchmarks/run.sh classification \
  --model wbmm_t --batch-sizes 1 8 16 32 64 128 \
  --precisions fp16 --execution both
CUDA_VISIBLE_DEVICES=0 bash benchmarks/run.sh segmentation --model wbmm_t
CUDA_VISIBLE_DEVICES=0 bash benchmarks/run.sh detection --model wbmm_t --detector-scope full
```

### 以 WBMM-T 分类为例

[模型适配器](model_variants.py)仅临时替换标为 `W` 的层。指定 `--model wbmm_t --image-sizes 224 --window-sizes 14` 后，[分类骨干网络](../wbmm_reparam.py)的四个阶段如下。

| 阶段 | 特征图 | 通道数 | 参与对比的 `W` 层数 | 保留的 3×3 `D` 层数 | 每个 `W` 层中单张图每通道的窗口数 |
|---|---|---:|---:|---:|---|
| S1 | 56×56 | 80 | 0 | 3 | 无 WBMM 层 |
| S2 | 28×28 | 160 | 2 | 1 | 4 个完整窗口 |
| S3 | 14×14 | 320 | 9 | 9 | 1 个完整窗口 |
| S4 | 7×7 | 640 | 3 | 0 | 1 个边缘窗口，含 49 个有效像素 |

选择 DW 时，共替换 14 个 `W` 层，保留原有的 13 个 `D` 层。单算子默认通道数为 256。如果想匹配 S3 中一个 `W` 层的输入形状，可用 `--feature-sizes 14 --channels 320 --window-sizes 14`。单算子只计算窗口乘法，整网中的融合偏置和其他层另有开销。

### 语义分割与目标检测

UPerNet 默认输出语义标签，可用 `--seg-output logits` 保留 150 类分数。检测任务用 `--detector-scope` 选择计时范围。

- `full` 计入候选框生成、级联检测头、NMS 和掩码后处理。Graph 模式的 `hybrid` 表示骨干、FPN 和 RPN 用图重放，其余动态步骤继续以 Eager 执行，全部计入时间。
- `fixed-roi` 使用预生成的固定框，计入骨干、FPN、RPN 以及三阶段框头和掩码头，省去动态选框和最终后处理。默认 `--detector-scope both` 分别记录这两个范围。完整检测的工作量受 `--score-thr` 和实际框数影响，请查看 `detections_per_image`。

### 权重与窗口尺寸

整网默认使用 7×7 窗口和随机权重。同时测试多个窗口时，建议用 `wbmm_t` 或 `wbmm_s`，保留随机权重设置。

- `--pretrained` 下载公开的 7×7 窗口权重。`--checkpoint PATH` 加载本地权重，需要指定单个任务和一个匹配的窗口尺寸。测试 14×14 可用随机权重或对应的本地权重。
- `wbmm_p` 和 `wbmm_n` 用于分类。WBMM 窗口边长至少为 3，末阶段特征图恰好填满一个窗口，例如 224×224 输入配 7×7 窗口、448×448 输入配 14×14 窗口。末阶段尺寸不匹配时标为 `skipped_shape`。
- 分割和检测使用 `wbmm_t` 或 `wbmm_s` 及[本目录的推理头](native_dense.py)。

## 逐通道卷积怎样接入

[单算子](operators.py)使用 `Conv2d(C, C, K, stride=1, padding=K//2, groups=C, bias=False)`。卷积在整张特征图上滑动，能够跨越 WBMM 的窗口边界。DW 与 WBMM 的输出形状相同、运算定义不同，验证时分别用自己的参考实现。

[整网](model_variants.py)仅将模型中标为 `W` 的位置换成带偏置的原生逐通道卷积。既有 `D` 层仍是 3×3，其他层与任务头共享同一份参数。不同窗口的 WBMM 权重在 CPU 准备，当前实现所需的权重才放到 GPU。DW 替换层使用由种子确定的随机权重，即使指定了 `--pretrained` 也一样。该实验衡量推理速度和显存，不能据此比较准确率。检测的动态选框数量可能不同，对比时还要看 `detections_per_image`。

## 计时和正确性检查

[单算子脚本](benchmark_wbmm.py)和[整网脚本](benchmark_end_to_end.py)使用固定随机种子生成合成输入，由[执行器](execution.py)负责图捕获、重放和计时。单算子用指定精度存储输入和权重。整网的 `fp16` 和 `bf16` 使用自动混合精度，`fp32` 关闭 TF32，`tf32` 使用 FP32 存储并允许 TF32 乘法。默认不加载数据集或预训练权重。

- **Eager** 每次都由 Python 调用前向，包含正常的算子提交过程。对于固定输入的单算子，在兼容的 Triton 环境中预先绑定固定权重和编译后的调用入口。每次仍检查输入存储地址和形状，读取当前数据并分配新输出。整网各层的输入地址可能变化，继续用常规调用入口。
- **Graph** 预热后将固定形状和固定地址的计算捕获为 CUDA Graph，再计时重放。改变输入形状需要重新捕获。JIT 编译、权重预处理、分块选优、预热、数值检查和图捕获均在计时区间外。
- **输入刷新**默认 `--input-refresh none`，两种模式复用设备上的同一个输入缓冲区。`--input-refresh both` 在两种模式下每次都计入一次设备到设备复制，`--input-refresh graph` 只在 Graph 中计入。复制节点捕获在图内。所有模式均不含磁盘读取或主机到 GPU 传输。
- **WBMM 单算子校验**用 [PyTorch 参考实现](operators.py)显式补零、`unfold` 分窗、`bmm` 计算和裁剪，核对全部输出、形状、精度及连续性。先将输入原地取负再恢复，分别验证结果，防止重放一直返回旧值。整网还核对每个 W 层首张图的输出，以及整批分类或分割 logits、检测 FPN 特征。
- **CUDA 单算子计时**默认预热 10 次，用 CUDA Event 记录 5 轮、每轮 50 次调用。每轮总时间除以 50，取这 5 个均值的中位数和 P90。**整网计时**默认预热 5 次，3 轮各 20 次，逐批调用并同步 GPU，以墙钟时间统计全部批次的中位数和 P90。可用 `--warmup`、`--iterations` 和 `--repeats` 调整。

阅读[结果文件](#快速开始)时，建议在同一任务内比较。单算子和整网采用不同的计时方式，整网还包含下采样、前馈网络和任务头等计算。单层的加速比无法直接推算整网的加速比。

| 其他 CSV 字段 | 含义 |
|---|---|
| `operator`、`method`、`window`、`dw_kernel` | 算子名、显示名以及适用的窗口或卷积核边长 |
| `execution`、`input_copy` | 实际执行模式和输入复制是否计入时间 |
| `p90_ms_batch`、`run_medians_ms` | P90 延迟和每轮记录值。CUDA 单算子每轮记录一个均值，整网每轮记录各批延迟的中位数 |
| `windows_per_channel`、`padded` | 单算子中整批每通道的窗口数，以及特征图是否需要边缘补零 |
| `wbmm_sites`、`dw_sites`、`unchanged_3x3` | 整网中 WBMM 层数、替换为 DW 的层数和保留的原有 3×3 DW 层数 |
| `scope`、`graph_coverage` | 整网计时包含的输出范围和 CUDA Graph 覆盖的前向部分 |
| `max_abs_error`、`rel_l2` | 单算子记录两次校验的最大绝对误差。WBMM 整网还记录分类或分割 logits、检测 FPN 特征的相对 L2 误差 |

## 环境配置

建议为可选的 Triton 测速单独创建 Linux 环境，原有训练环境可以保持不变。以下示例适用于支持 CUDA 12.4 版 PyTorch 的 NVIDIA GPU。

```bash
conda create -n wbmm-bench python=3.10 -y
conda activate wbmm-bench
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install timm==0.6.13
python -c 'import torch, triton, torchvision; print(torch.__version__, torchvision.__version__, triton.__version__, torch.cuda.get_device_name(0))'
```

使用其他 CUDA 版本时，可选择[匹配的 PyTorch 和 torchvision](https://pytorch.org/get-started/locally/) 及其配套的 Triton。运行 GPU 测试需要可用的 NVIDIA 驱动和主机 C 编译器。BF16 和 TF32 需要 SM80 或更新的架构。整网依赖 timm，检测任务还使用 torchvision 的 RoIAlign 和 NMS。

## 自检

```bash
bash benchmarks/run.sh operators --dry-run
bash benchmarks/run.sh operators --check-only --window-sizes 14 --feature-sizes 29x43 --pad --batch-sizes 1
bash benchmarks/run.sh operators --device cpu --methods dw --check-only --channels 4 --batch-sizes 1
python -m unittest benchmarks.test_wbmm benchmarks.test_comparison -v
TRITON_INTERPRET=1 python -m unittest benchmarks.test_wbmm.TestWBMM.test_triton_math -v
```

CPU 命令用于检查原生逐通道卷积的 FP32 Eager 前向。解释器测试直接运行 Triton 内核数学逻辑。CUDA Graph 的捕获、重放和实际吞吐需要在 NVIDIA GPU 上验证。

## WBMM 计算的是什么

WBMM 是 Windowed Batch Matrix Multiplication，即窗口内批量矩阵乘法。输入为连续的 `[B,C,H,W]`。每个通道单独计算，相同通道的不同样本和窗口共享权重。把特征图切成互不重叠的 $s\times s$ 窗口，按行优先将每个窗口摊成含 $d=s^2$ 个像素的向量。每个通道共有

$$
L=B\left\lceil H/s\right\rceil\left\lceil W/s\right\rceil
$$

个窗口。数学上可把输入看成 `[C,L,d]`，每个通道右乘一个 `[d,d]` 的矩阵，最后还原为 `[B,C,H,W]`。通道是这里的 BMM 批维，$L$ 是每个矩阵的行数。不同窗口间没有像素交换。

例如输入为 `[1,256,28,28]`，窗口为 14×14 时，计算等价于 `[256,4,196] @ [256,196,196] → [256,4,196]`，再将四个窗口写回原特征图。

设 $p=(p_y,p_x)$ 为窗口内的输入坐标，$q=(q_y,q_x)$ 为输出坐标，$k=p_y s+p_x$，$n=q_y s+q_x$。相对位置表和矩阵满足

$$
M_c[k,n]=R_c[p_y-q_y+s-1,\;p_x-q_x+s-1],
\qquad
Y_c[\ell,n]=\sum_{k=0}^{d-1} X_c[\ell,k]\,M_c[k,n]+b_c .
$$

这里 $R_c$ 为便于阅读写成二维。实际存储按行展开。**偏移按输入坐标减输出坐标计算**，因为输入在矩阵左边。以 $s=7$ 为例，如果只将通道的 `R[6,7]` 置为 1，其余权重和偏置置零，那么每个输出位置取本窗口右边一个像素。窗口最右一列输出为零，不会读进相邻窗口。这个例子也在[单元测试](test_wbmm.py)中。

- **单算子**只测窗口乘法，$b_c=0$，不额外加输入，也没有归一化或激活。
- **整网推理**先用仓库的[重参数化代码](../reparameterize.py)把内部恒等分支和可融合的 BN 等合入 `R_fused` 与 `bias_fused`。P/N 最后一阶段适用的并行小卷积分支也在部署时融合。内核写回前按权重精度舍入乘积，再加通道偏置。外层残差、SE、FFN 和原有的 `D` 块（3×3 逐通道卷积）仍由模型执行。
- **不整除的特征图**在右侧和底部补零，输出裁回原尺寸。单算子与整网默认都会处理边界。Triton 通过读写掩码处理边缘，在连续输入上无需单独分配补零图或窗口重排张量。

## Triton 内部的权重布局

日志中的方括号前缀表示权重的存储方式。所有布局都由同一个 [PreparedWBMM](fused_triton.py) 调用。权重在计时前准备一次，普通前向不再重新生成。原始相对位置表仍可复用。

| 前缀 | 存储方式 | 每通道元素数 | C=256 时额外常驻量，FP16 / TF32 |
|---|---|---:|---:|
| `R` | 直接读取原始相对位置表 | 7×7 用 169，14×14 用 729 | 0 / 0 MiB |
| `M` | 将 7×7 权重展开为 49×49 矩阵 | 2,401 | 1.17 / 2.34 MiB |
| `P` | 14×14 按输入列和纵向相对偏移排列为 14×27×16 | 6,048 | 2.95 / 5.91 MiB |

### 14×14 怎样复用权重

对于固定的输入列，输入行每移动一格，对应的权重也只需移动一行。设输入坐标为 `(iy, ix)`，输出坐标为 `(oy, ox)`。[pack14](operators.py) 预先按下式排列权重。

$$
P_c[ix,t,ox] = R_c[26-t,13+ix-ox], \quad t=13-iy+oy.
$$

`t` 的范围为 0 到 26。每行设置 16 个位置，前 14 个存储有效输出列，最后两个补零。内核从第 `13-iy` 行开始，连续取 14 行即可覆盖该输入像素对全部 196 个输出的贡献。[测试代码](test_wbmm.py)逐项核对 196×196 个输入输出组合，检查偏移方向、边界和通道隔离。

完整矩阵每通道包含 38,416 个元素。P 的元素数减少了 **84.26%**。在 C=256 时，FP16 每层额外常驻权重从 18.76 MiB 降到 2.95 MiB，使用 FP32 存储的 TF32 从 37.52 MiB 降到 5.91 MiB。这个比例仅适用于原先展开完整矩阵的形状，实际峰值显存和吞吐要在目标 GPU 上单独测量。

`--cache-mib` 默认 256，表示允许额外常驻的权重总量。单算子按实例计算，整网在各层之间按前向顺序共享预算。放不下时直接读 R，传入 `--cache-mib 0` 时不生成额外布局。预算不含输入输出、其他模型参数和校验期间的临时张量。Python 接口也允许调用者直接提供一般的稠密矩阵，内核会保留全部原始元素。

## 怎样选择分块

[policy.py](policy.py) 根据每通道窗口数 `L`、GPU 架构、精度和执行模式选择初始分块。以 28×28 特征图和 14×14 窗口为例，批量为 1 时 `L=4`，适合将同一窗口中的多个输出行一起计算。批量为 32 时 `L=128`，多个窗口可以复用预先排列的权重。

下表适用于完整窗口、相对位置权重、常规 32 位索引且权重预算充足的情况。

| 窗口 | 每通道窗口数 L | 初始配置 |
|---|---:|---|
| 7×7 | 1–4 | M，`lanes7-mv1`。L 为偶数且 C ≥ 128 时用 `mv2`。TF32 用 `dot16` |
| 7×7 | 5–64 | Eager 读 R，Graph 读 M。`lanes7-dot` 的行块大小为 16、32 或 64 |
| 7×7 | 大于 64 | R，`lanes7-dot64` |
| 14×14 | 1 | R，`fold14`。SM86 的 TF32 每步归约 32 项，其他精度为 64 项。其余架构 Eager 每步 32 项，Graph 每步 64 项 |
| 14×14 | 2–4 | R，`row14-16x16-2w`。SM120 使用 `row14-16x32-2w` |
| 14×14 | 5–16 | R，`row14-32x16-4w`。SM120 使用 `row14-32x32-4w` |
| 14×14 | 17–63 | R，`stripe14-32-4w` |
| 14×14 | 64 及以上 | P，`packed14-64x128-4w`。预算不足则读 R，用 `stripe14-64-4w` |

例如，批量为 32、特征图为 28×28、窗口为 14×14 时，每张图有 4 个窗口，每通道共 `32×4=128` 个窗口。初始配置为 `[P/packed14-64x128-4w]`。`P` 是布局，`64` 表示一组最多处理 64 个窗口，`128` 代表输出分块宽度，`4w` 表示每个 Triton 程序使用 4 个 warp。每组 64 个窗口由两个条带覆盖，每个条带为每个窗口写回 7×14=98 个有效像素，其余 30 个位置由掩码屏蔽。128 个窗口需要每通道 4 个并行的 Triton 程序，整个算子只启动一次内核。

使用 `--tune` 时，[选择器](tuning.py)会对完整的 14×14 窗口最多试 7 个配置。每通道有 2–63 个窗口且预算允许时，同时考虑 R 和 P。临时试用的 P 落选后不占持久预算。使用 `--cache-mib 0` 可禁止额外权重存储。

1. 候选配置先与初始分块核对首张图的输出。
2. 用 CUDA Event 轮换顺序计时 5 轮。Eager 重复提交内核，Graph 用临时图重放。选优共用输出缓冲区，不计输入复制。
3. 同一布局内，候选耗时中位数比初始值降低超过 2% 才切换。从 R 切到需要额外常驻权重的 P 时，还要求比选定的 R 配置降低超过 5%。
4. 同一进程内，设备、形状、模式、数据类型、地址对齐和可选配置相同时，复用选中的分块。随后独立执行标准校验、图捕获和实际测速。

`--dry-run` 在无 GPU 的情况下也能运行，显示通用的初始配置。最终 CSV 的 `schedule` 记录实际采用的分块。每种条件只报告一个 WBMM 结果。7×7、边缘窗口和其他窗口尺寸使用固定规则。

## 内核是怎样实现的

这些内核都从原始 NCHW 地址读取窗口、执行乘加、写回最终位置。正常连续输入准备就绪后，一次 WBMM 前向只发射一个 Triton 内核。一个内核包含许多并行的 Triton 程序。不同程序负责不重叠的输出元素，累加采用 FP32。末尾的 `1w`、`2w`、`4w` 表示每个程序的 warp 数。名称中的其他数字随内核而变。

### 7×7 的 [lanes7](kernels.py)

把 49 个像素映射到逻辑 8×8 网格。64 个位置中的 15 个无效位置由掩码屏蔽，横纵坐标可以用除以 8 和对 8 取余得到。权重仍按真实的 49×49 矩阵或 13×13 相对表读取。

- `mv1` 和 `mv2` 表示一次加载权重后，对一个或两个窗口分别做向量与矩阵的乘法。窗口很少时，沿输入位置逐项相乘并归约，避免为少量窗口构造大行块。
- `dot16`、`dot32`、`dot64` 分别把最多 16、32、64 个窗口组成一组，用 `tl.dot` 计算矩阵乘法。最后一组中不存在的窗口被屏蔽。TF32 跳过向量分支，直接走 `dot`。

### 14×14 的 [Triton 内核](kernels14.py)

1. **`fold14` 把输出行放进矩阵乘的行维度。** 只有一个窗口时，直接做 `[1,196] × [196,196]` 会让许多矩阵行空闲。令输出为 $(r,13-j)$、输入为 $(r+t-13,u)$，对应的相对表地址化简为 $R[t,u+j]$，与 $r$ 无关。14 个输出行就能复用同一块权重。`16x16x64` 依次是折叠行槽数、矩阵行块大小和每步归约长度，多出的槽位不写回。把 27×14 个候选输入紧密排列后，归约长度从原先补齐到 16 列的 448 项缩短为 384 项。`flat14` 利用单窗口的连续存储，直接检查输入偏移 `(r-13)*14+k` 是否落在 `[0,196)`，省去按行列换算输入地址的步骤。
2. **`row14` 用四个矩阵行处理一个窗口。** 把输出切成起始行为 0、4、8、10 的四个行带。以 $a$ 表示起始行，$r=0,1,2,3$ 表示带内相对行，输入行为 $r+t-3$，输出行为 $a+r$，相对表行号为 $10+t-a$。共 17×14=238 项。归约步长为 16 时补到 240 项，步长为 32 时补到 256 项，越界输入置零。最后一带只写第 12、13 行，避免重复写。`32x32` 表示 32 个矩阵行槽和每步 32 项归约，每个程序覆盖最多 8 个窗口。
3. **`stripe14` 把输出分成两个 7×14 的条带。** 根据分块，每个程序处理最多 16、32 或 64 个窗口的一条带，输入每次取两行，7 步覆盖 14 行。通过反向枚举输出位置，把相对表的地址改写为输入位置编码与反向输出位置编码之和，便于沿横向连续读权重。最终写回原位置，图像方向不变。
4. **`packed14` 与 `span14` 共用 P 布局。** 每个条带有 128 个位置，`packed14` 屏蔽最后一行。`span14` 连续读出第 0–7 行和第 6–13 行，分别只写第 0–6 行和第 7–13 行。两组读取有交集，每个输出只有一个程序写入。`linear` 依次处理 6 组 32 项，再对剩下 4 项做掩码归约。`pairs` 每次处理两行，7 次循环完成计算。`1s`、`2s` 表示流水线级数。
5. **`crop14-lanes7` 跳过整网末阶段的无效位置。** 当特征图恰好为 7×7 且窗口为 14×14 时，只有 49 个有效输入和输出。内核只计算这些位置，按原来 27×27 相对表的中心和行距取权重，保留 14×14 的参数和边界语义。
6. **`dense14` 支持 Python 接口直接传入的一般 196×196 矩阵。** 常规测速从相对位置表开始。
7. **`band14` 将同一窗口的 2 或 4 个输出行折叠到矩阵左侧。** 设折叠行数为 `F`、带内行号为 `r`、起始行为 `a`。输入行为 `t+r-F+1`，输出行为 `a+r`，相减后 `r` 被抵消，因此这些输出行可以共用一块权重。读取 R 时行号为 `14-F+t-a`，读取 P 时行号为 `12+F-t+a`。最后一个分块通过掩码避免重复写回。

### 通用 [dot](kernels.py)

14×14 遇到其他不完整窗口，或使用其他窗口边长、需要大地址偏移时，选择带掩码的通用分块矩阵乘。`dot-64x64x32-4w` 依次表示窗口行块、输出列块、每步归约长度和 warp 数。7×7 本身支持不完整窗口，在普通索引范围内继续使用 `lanes7`。

## 在代码中调用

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

这个例子的固定策略通常选中 `R/row14-16x16-2w`，SM120 上选中 `R/row14-16x32-2w`。Eager 下可以在 `torch.inference_mode()` 中直接写 `y = op(x)`。权重冻结后复用 `op`，更新权重后重新创建。Graph 模式下用 `x.copy_(new_x)` 更新输入，保留原地址。重放会覆盖捕获的输出，需要留存结果时再复制。实现仅用于推理。
