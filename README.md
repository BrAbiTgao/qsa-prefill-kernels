# QSA Prefill Kernels

Qwen4-35B-A3B-FP8 在 SGLang 上的三种 Triton 稀疏注意力实现。固定每个 Query 选中的 token，比较**如何共享 KV 加载、减少被掩掉的乘加，以及选择一起计算的 Query**。实验目标是单卡 H100/H200、TP1、16K 无缓存前缀的 prefill，Q/K/V 为 BF16。

## 三种实现

| 版本 | 分组 | 关键改动 | 源码 |
|---|---|---|---|
| 1. Packed Union | 16K 下相邻 4 行 | 每块保存 12 位块号和 4 位成员掩码，一次读取服务多行 | [qsa_union.py](lab/qsa_union.py) |
| 2. Hierarchical Union V2 | 相邻 4 行，内部 2+2 | 两对共享的块由四行算；仅一对需要的块尽量只给两行算 | [qsa_hier.py](lab/qsa_hier.py) |
| 3. Dynamic Regrouping | 窗口内贪心选 4 行 | 在 64 或 128 行内寻找使 KV 并集增量最小的 Query，仍调用 V2 | [qsa_regroup.py](lab/qsa_regroup.py) |

三者共用[双行前缀](lab/qsa_pair.py)和[校验及调度入口](lab/qsa_service.py)。SGLang 原版作为逐 Query 对照，不是第四个自研实现。W64、W128 是同一算法的两种窗口。W64 另有一个可选的 [CUDA 融合内核](lab/qsa_regroup_pack.cu)，将贪心搜索和压表合为一次启动。原版、三种候选及其适用范围见[设计说明](docs/design.md)。

## 实测结果

单请求 16K，客户端 TTFT 中位数，单位 ms。不同 GPU 的实验独立进行。表中降幅先在同轮内算，再取中位数。

| GPU / 输入 | 原版 | Packed | V2 | W64 | 最后一版对原版 | W64 对 V2 |
|---|---:|---:|---:|---:|---:|---:|
| H200 随机 ID | 338.77 | 314.77 | 308.34 | 未测 | V2 省 8.99% | 未测 |
| H100 随机 ID | 375.94 | 未测 | 339.94 | 339.72 | W64 省 9.65% | 省 0.02% |
| H100 合成 ID | 375.33 | 未测 | 341.98 | 340.61 | W64 省 9.31% | 省 0.37% |
| H100 模板检索 | 374.93 | 未测 | 336.77 | 333.97 | W64 省 10.95% | 省 0.96% |

**随机 ID 上，W64 与 V2 基本打平**，12 轮只有 6 轮更快。模板检索有重复结构，不能代表一般线上请求。这里的算子结果与 TTFT 来自不同计时窗口，不能相乘。[结果口径与复现实验](docs/reproduce.md)

### W64 融合实验

上表的 W64 仍是双内核版本。另在 RTX 5880 Ada 上用独立随机选块测试，融合后搜索与压表从 100.43 降至 86.05 μs，省时 **14.32%**。完整算子从 16.419 降至 16.397 ms，只省 **0.14%**，比 V2 的 16.290 ms 慢 0.65%。这是[本地合成算子测试](benchmarks/fusion.csv)，尚未在 H100 真实选块或端到端服务上验证融合版。

## 快速开始

不需要 GPU 或模型，使用 Python 标准库从[逐轮数据](benchmarks/ttft.csv)复算上述 TTFT：

```bash
python3 benchmarks/summary.py
```

在已有 PyTorch、Triton、NumPy、safetensors 的 SM90 环境中，使用同一份合成 Q/K/V 与合法索引对比三版完整算子：

```bash
python3 lab/compare.py --synthetic
python3 lab/compare.py --synthetic --window 128
```

合成输入仅用于检查实现与计时流程，不复现模型实际选块分布。加 `--sglang` 可在固定镜像中加入逐行基线。也可以用 `--capture FILE` 替换 `--synthetic`，原始采集不在仓库中。

单独比较 V2、W64 和融合 W64（另需 CUDA 13 的 NVRTC 与 `cuda-bindings`）：

```bash
mkdir -p lab/results
python3 lab/qsa_regroup_probe.py --fusion --synthetic --repeats 72 --output lab/results/fusion.jsonl
python3 lab/report.py lab/results/fusion.jsonl
```

## 目录

- [lab/](lab/)：算子、CPU 模拟、回放、SGLang 临时补丁和报告工具。为保留容器内的导入关系，实验脚本同目录放置。
- [tests/](tests/)：CPU 语义检查、Triton 解释器、SM90 离线编译及可选 CUDA 测试。
- [benchmarks/](benchmarks/)：仅包含汇总后的数值表及复算脚本，不包含请求文本、Q/K/V 或逐行索引。
- [docs/](docs/)：实现细节、实验步骤和适用边界。

## 来源

基线和补丁面向 [SGLang](https://github.com/sgl-project/sglang) 的固定实验镜像，版本见 [sources.json](lab/sources.json)。参考 [SM90 Tile-Union](https://github.com/sgl-project/sglang/pull/55526) 的并集思路及 [PageWeaver](https://arxiv.org/abs/2610.11201) 的局部贪心分组。这里针对 QSA 四元块、单 CTA 和 BF16 实现，不是原论文的双 CTA FP8 实现。SGLang 相关补丁保留[上游许可](docs/SGLang-LICENSE)。
