# 复现与计时口径

以下命令从仓库根目录执行。下载上游源码、下载模型、运行容器均不是普通单测的前置步骤。

## 1. 不用 GPU

仅复算 TTFT 需要 Python 3.10+。CPU 与编译测试另外需要 PyTorch、Triton、NumPy 和 safetensors。融合内核的离线编译与运行还需 NVRTC 和 `cuda-bindings`。本地验证环境为 Linux、Python 3.12、PyTorch 2.13.0+cu130、Triton 3.7.1、cuda-bindings 13.5.0。编译器行为与下方正式镜像可能不同。

```bash
python3 benchmarks/summary.py
CUDA_VISIBLE_DEVICES='' PYTHONPATH=lab OMP_NUM_THREADS=4 python3 -m unittest discover -s tests
CUDA_VISIBLE_DEVICES='' PYTHONPATH=lab:tests QSA_COMPILE_SM90=1 python3 -m unittest test_union.CompileTests test_hier.CompileTests
CUDA_VISIBLE_DEVICES='' PYTHONPATH=lab:tests TRITON_INTERPRET=1 python3 -m unittest test_union.UnionTests test_hier.HierTests
```

最后一条在 CPU 上解释执行 Triton，耗时较长。需要上游源码或 GPU 的测试在条件不满足时跳过。若要检查固定源码版本，运行 `python3 lab/sources.py fetch sglang flashinfer flashqla`，这会创建忽略跟踪的 `lab/upstream/`。

有单请求采集时，以下命令只读取 `cu` 和 `indices`，在 CPU 上比较贪心顺序与原始顺序。它不能用汇总表替代原始索引，也不测 GPU 时间。

```bash
python3 lab/qsa_pageweaver.py "$CAPTURE" --windows 32 64 128 --diagnostics
```

## 2. 单卡 SM90 算子对照

正式实验使用固定容器镜像，SGLang 0.5.24.dev1+gcd1dc28、PyTorch 2.14.1+cu130、Triton 3.8.0。模型及镜像摘要见 [sources.json](../lab/sources.json)。宿主机需要 NVIDIA Container Toolkit。启动脚本选择 GPU 0，容器禁网，不自动拉取镜像。首次使用可在有权限的环境中执行：

```bash
docker pull "$(python3 -c 'import json; print(json.load(open("lab/sources.json"))["image"])')"
bash lab/verda.sh python3 compare.py --synthetic --sglang
bash lab/verda.sh python3 qsa_regroup_probe.py --synthetic --repeats 6
```

[统一入口](../lab/compare.py)每次计入输出和工作区分配、校验、前缀、尾部和在线搜索。先在前缀、边界和末尾抽取十行与独立 FP32 参考比较，再交错轮换计时。默认 36 次，次数需是路径数的整数倍。只看单次前向，不表示服务 TTFT。

[重分组探针](../lab/qsa_regroup_probe.py)专门比较 V2、W64、W128，额外检查 CPU/GPU 排列、成员位、私有段、恒等排列等。真实采集要求 safetensors 含 `q, k, v, indices, cu`，容器内使用 `/lab/results/...` 路径。

### 融合版三路回放

加 `--fusion` 后对照改为 V2、W64、`w64_fused`。本地单卡合成测试不要求 SM90 或模型。输出文件须为新文件，文件名中保留 `fusion` 便于报告脚本识别。

```bash
PYTHONPATH=lab:tests QSA_HIER_CUDA=1 python3 -m unittest test_pageweaver
mkdir -p lab/results
python3 lab/qsa_regroup_probe.py --fusion --synthetic --repeats 72 --output lab/results/fusion.jsonl
python3 lab/report.py lab/results/fusion.jsonl
```

若已有下节 `w64 model` 生成的完整采集，将 `RUN_ID` 设为以 `-qsa-w64` 结尾的目录名，再执行：

```bash
bash lab/hier.sh fusion "$PWD/lab/results/$RUN_ID"
```

容器使用只读挂载的 `private/`，在两条输入的十层中逐层回放，每臂 36 次，再逆序重复。不加载权重或启动服务。运行结束后可用 `python3 lab/report.py lab/results/<新运行目录>/fusion.jsonl` 检查。编译、CPU 贪心对照和逐位检查均不计时。

## 3. 模型与服务

将固定版本的 Qwen4-35B-A3B-FP8 快照放到宿主机 `$HOME/gdn-cache/huggingface/hub/` 的标准 Hugging Face 缓存目录。脚本会检查配置哈希和分片文件头。只有在临时容器内才应用补丁；不要在日常 SGLang 安装目录手工打补丁。

| 命令 | 对照和范围 |
|---|---|
| `bash lab/hier.sh operator model` | 原版、Packed、G4+、V2，十层算子 |
| `bash lab/hier.sh v2 e2e` | 同上四路，端到端 8 轮 |
| `bash lab/hier.sh w64 model` | 原版、V2、W64，十层算子和端到端 12 轮 |
| `bash lab/hier.sh w64 replay "$RUN_ID"` | 用上一步本机生成的采集 ID 回放 |

`model` 会保存回放用的原始张量，特别是 W64 会保存两条输入的十层数据。先确认磁盘空间充足。日志、采集、计时和本地运行环境信息写入 `lab/results/`，均不应提交。脚本只用于实验，不会自动释放云实例。

## 4. 仓库内的历史结果

| 文件 | 计时单位与范围 |
|---|---|
| [ttft.csv](../benchmarks/ttft.csv) | 140 条按轮、按路径汇总的客户端首 token 时间，ms。H200 是 8 轮四路；H100 是 3 类输入各 12 轮三路。 |
| [layers.csv](../benchmarks/layers.csv) | 220 行，原始模型中捕获的相同层输入。operator 含分配、校验、前缀、建表和注意力；attention 只计预建表的稀疏尾部。 |
| [windows.csv](../benchmarks/windows.csv) | H100 第 39 层，3 份采集 × 2 类输入 × 2 次启动 × 3 条路径。tail 含建表和搜索、复用已有工作区；不含前缀和输入检查。 |
| [fusion.csv](../benchmarks/fusion.csv) | RTX 5880 Ada，16K 独立随机选块。正反序各 72 次，先取每轮中位数，再对两轮取平均后比较。单位 ms，V2 不做搜索，故 search_pack_ms 留空。 |

- `random-ids`：SGLang benchmark serving，输出 64 token；每轮每路径 3 次预热、5 次正式请求，记录正式请求中位数。
- `synthetic`：按固定公式构造的 token 序列。`retrieval`：重复订单记录中的暗号检索。这两项 TTFT 是本地 HTTP 流式请求到第一个生成 token 的时间；每个请求读取 4 个 token。二者与官方客户端不同，不跨输入直接相减。
- TTFT 取各路径中位数；相对收益取同一 GPU、同一输入、同一轮的 `1 − 候选 / 对照` 再取中位数。不能将 H200 的 Packed→V2 与 H100 的 V2→W64 比例相乘。
- `base` 为 SGLang 原版；`g4_aligned` 为去除部分边界检查的 G4 对照。十层计时只在同一次运行内求和。H100 模板检索的 V2→W64 完整算子合计为 39.578→36.594 ms，降低 7.54%；对应端到端 TTFT 只降低 0.96%。
- 历史结果来自实验环境，不是每次运行都能达到的保证。重复采集、重复计时不能替代独立文档和真实线上负载。没有跨模型准确性或生产部署结论。
