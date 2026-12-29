# EvoGraph-RSI

视频问答智能体的策略自进化实验。冻结视觉语言模型，利用已记录的多视角概率、开发集标签和独立验证视频，自动选择检索视角、图像布局、选项顺序及融合规则。测试折仅用于最终评估。

本目录包含 EvoGraph-RSI 的完整 Python 源码、配置、测试及文档。默认离线验证无需联网、GPU 或原视频，配合仓库根目录提供的匿名观测数据 [`../evidence`](../evidence) 即可完整复现论文全部结果；也可按第 4 节使用原视频与本地推理服务从零采集。代码不含模型权重、原视频或题干原文。

## 1. 安装与快速启动

建议 Python 3.11 或 3.12。从 `EvoGraph-RSI-code` 目录运行以下命令（若刚克隆仓库，请先执行 `cd EvoGraph-RSI-code`）。Windows PowerShell 环境可用

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m evograph --help
python -m evograph demo --rounds 8
python -m unittest discover -s tests -v
```

Linux 或 macOS 将激活命令换为 `source .venv/bin/activate`。如果不方便激活，可直接使用虚拟环境的 Python。也可以通过 `python -m pip install -e .` 安装控制台命令 `evograph`。离线回放只依赖 NumPy 和 Pillow。

`demo` 在运行时按固定随机种子生成合成观测，检查反馈、继承和拒绝路径。屏幕上的分数不属于 Video-MME。查看 `outputs/demo/history.json` 和 `outputs/demo/trajectory.csv` 即可追踪每一轮。首次跑通建议先执行这一步。

## 2. 从保存的观测复现实验

本仓库的根目录已提供匿名化观测目录 [`../evidence`](../evidence)（含 `evo.npz`、`evo_v2.npz`、`mme_sm.json.gz`、`lvb3600.json.gz` 与 SHA-256 校验和）。在 `EvoGraph-RSI-code` 目录下直接运行即可复现论文全部结果：

```bash
python -m evograph loop --evidence ../evidence --rounds 8
python -m evograph replay --evidence ../evidence
python -m evograph transfer --evidence ../evidence
```

| 命令 | 作用 | 主要输出 |
| --- | --- | --- |
| loop | 单独运行三折 Mosaic 自进化，可通过 --rounds 指定 1 到 8 轮 | outputs/loop/history.json、trajectory.csv |
| replay | 全量 Long 搜索、对比、消融、置信区间、配对检验、分任务、布局与分区稳定性 | outputs/replay/long/、mosaic/、policies.json |
| transfer | 重新计算冻结策略在 Short、Medium、LongVideoBench 上的准确率和配对检验 | outputs/transfer/ |

三个命令均支持 `--out 路径` 修改输出目录。重复运行将更新所选目录中的同名文件。回放不请求模型。大矩阵统计计算较慢时可设环境变量 `OPENBLAS_NUM_THREADS=1`。不要用 Python 的 -O 模式运行，这会关闭断言检查。

### 数据约定

- Long 的两个 NPZ 分别包含 18、23 个视角，二者共享前 18 个视角。每个 NPZ 配有同名 JSON 和 SHA-256。每三个连续问题属于同一视频。每个外层折有 100 个视频。
- Long 的概率张量维度为 [900, views, 4]。为离线评分，原始候选顺序在收集后已对齐，正确项移到第 0 列。不可把该列位置作为推理特征。只允许在开发和验证块使用标签选择策略。测试折的概率扰动测试用于检查选择隔离。
- 迁移评估读取 `mme_sm.json.gz`、`lvb3600.json.gz` 和 `checksums.json`。匿名视频序号只用于成组重采样。迁移标签只用于评分。重新采集迁移数据时，直接使用第 4 节的 evaluate 入口计算结果。
- `long/main_v2.csv` 保存主实验，`long/paired_v2.csv` 保存按视频计算的 95% 区间和 Holm 校正，`long/layouts.csv` 区分线性与几何融合。主表配对检验使用 20,000 次视频重采样及 50,000 次符号翻转。早期 Mosaic 专项检验使用不同的比较集合，见 `mosaic/paired.csv`。请勿混用两套校正值。

## 3. 代码导航与闭环

| 模块 | 职责 |
| --- | --- |
| evograph/memory | 粗粒度图、关键帧、局部密采样、字幕与语义索引 |
| evograph/reader | 图像排版、提示构造、选项顺序恢复和模型接口 |
| evograph/collection | 四组观测采集、逐视频断点与版本检查 |
| evograph/evolution | 评分目标、Mosaic 多轮搜索、Fast 和 Pro 视觉策略选择 |
| evograph/evaluation | 回放、控制实验、视频级配对统计、迁移评分 |
| evograph/transfer | 新数据集的独立预处理和冻结策略推理 |
| evograph/config | 视频划分与搜索配置 |
| tests | 布局、提前停止、继承、数据校验与测试折隔离 |

**建议从 `evograph/evolution/mosaic.py` 中的 `evolve_fold` 开始阅读。** 初始策略为固定三读。每轮改变视角对、融合或条件规则，在开发和验证视频上计算答对数及 Brier 惩罚。合格候选成为下一轮父策略，拒绝的编辑签名进入禁忌集合。没有合格项时保留父策略，没有提名时终止。历史中的 dev_delta_hits、gate_delta_hits、accept、inherited 分别记录两块净变化、是否通过及实际继承的程序。

Fast 和 Pro 使用 `evolution/visual.py` 中的受限候选搜索，主实验关闭额外升级读。Evolved 为外层折留出评估，Unified 为固定共识策略。Long 上的共识分数包含参与选择的视频。各方法的调用数、输入 token 和读取延迟应一起比较。回放重现已记录的观测，不能验证新的检索动作。

## 4. 可选的原视频采集

此路径需要自行取得数据集使用权限、模型文件及兼容的本地 llama.cpp 多模态服务。建议使用单独的工作目录或全新项目副本，避免与已有观测混放。原实验使用 Qwen3.5-9B Q4_K_M、FP16 视觉投影、CLIP ViT-L/14@336 和 BGE-M3。安装匹配硬件的 PyTorch，然后安装 `python -m pip install -r requirements-live.txt`。不同解码器、模型版本或推理后端可能产生不同的帧、概率及延迟。

PowerShell 配置示例，请替换本机路径。

```powershell
$env:MME_DATA = "D:/data/VideoMME"
$env:MME_VIDEOS = "D:/data/VideoMME/videos/data"
$env:LVB_DATA = "D:/data/LongVideoBench"
$env:CLIP_DIR = "D:/models/clip-vit-large-patch14-336"
$env:BGE_DIR = "D:/models/bge-m3"
$env:READER_URL = "http://127.0.0.1:18109/v1/chat/completions"
$env:READER_NAME = "qwen35-9b-q4km"
```

MME_DATA 下需有 test-00000-of-00001.parquet、subtitle.zip。MME_VIDEOS 下按 videoID.mp4 命名。LVB_DATA 下需有 lvb_val.json、videos 和 subtitles。按顺序构建索引。

```powershell
python -m evograph.memory.prepare
python -m evograph.memory.semantic
python -m evograph.memory.fine --stage all
```

另开一个终端启动服务。示例中的上下文与并发需结合显存调整，保证单请求能容纳八图输入。服务必须支持 /tokenize、图像输入、grammar、post_sampling_probs 及 top_probs。普通文本聊天端点无法提供这些字段。

```powershell
llama-server -m "D:/models/qwen.gguf" --mmproj "D:/models/mmproj.gguf" --alias qwen35-9b-q4km --host 127.0.0.1 --port 18109 -c 49152 -np 4 -ngl 99 --reasoning off --jinja --image-min-tokens 1024
```

回到原终端执行采集。全量 Long 包含 23 个视角，每个视角覆盖 900 题。采集有实际推理开销。服务端的视觉预算和分词器需要与实验配置匹配，否则等长度校验会失败。

```powershell
python -m evograph.collection.base
python -m evograph.collection.hd
python -m evograph.collection.transcript
python -m evograph.collection.multiview
python -m evograph pack --data $env:MME_DATA
python -m evograph replay --evidence evidence
```

各采集模块将进度存入各自的 evo_runs 目录，中断后按相同命令继续。更换模型、数据或源码后应使用新目录。pack 会在当前目录生成 evidence 文件，勿覆盖原始发布数据。若还需要在原视频上验证冻结策略，运行以下两条命令。可将 both 改为 mme_sm 或 lvb。

```bash
python -m evograph.transfer.prepare --target both
python -m evograph.transfer.evaluate --target both
```

## 5. 目录分工与仓库说明

本目录（`EvoGraph-RSI-code/`）承载可执行代码与测试；仓库根目录配套提供 [`../README.md`](../README.md)（快速评审验证指引）、[`../evidence/`](../evidence/)（1.37 MB 匿名观测数据包与校验和）及 [`../results/`](../results/)（真实三折 8 轮迭代轨迹与论文统计 CSV）。模型权重与原视频文件均不纳入仓库。
