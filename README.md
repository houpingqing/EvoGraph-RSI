# EvoGraph-RSI: Co-Evolving Graph-Memory Retrieval and Visual Layouts for Long-Video Question Answering

**EvoGraph-RSI** 面向长视频问答中的多时间尺度推理问题，提出在**冻结视觉语言模型（Qwen3.5-9B）参数**的前提下，围绕分层多模态图记忆（粗粒度时序图 + 细粒度关键帧/时间戳字幕索引 + 选项均衡检索）协同优化**证据检索视角、视觉输入排版、选项呈现顺序与概率融合规则**的反馈驱动自改进框架。

![EvoGraph-RSI Architecture](assets/evo2-architecture.png)

---

## 1. 评审 / 30 秒快速验证闭环（无需 GPU 与原视频）

本仓库自带匿名化观测数据包 [`evidence/`](evidence/)（共 1.37 MB，仅含数值概率张量与 SHA-256 校验和，不含原视频、帧图像或题目原文），仅依赖 `numpy` 与 `Pillow` 即可在 30 秒内验证**全部单元测试、多轮继承/拒绝闭环、真实三折 8 轮自进化轨迹与论文全部实验结果**。

```bash
git clone https://github.com/houpingqing/EvoGraph-RSI.git
cd EvoGraph-RSI/EvoGraph-RSI-code
python -m pip install -r requirements.txt

# 1) 单元测试（9 项）：验证继承机制、拒绝回滚父代、SHA-256 校验、提前停止数学边界与测试折隔离
python -m unittest discover -s tests -v

# 2) 合成观测 8 轮闭环烟测：直观看多轮连续接受与拒绝路径（输出 outputs/demo/history.json）
python -m evograph demo --rounds 8

# 3) 真实 Video-MME Long 三折 8 轮自进化闭环（复现论文 Table 3 与每轮反馈日志）
python -m evograph loop --evidence ../evidence --rounds 8

# 4) 零样本跨分布迁移评估（Video-MME Short/Medium 1,800 题 + LongVideoBench-3600s 564 题，复现论文 Table 7）
python -m evograph transfer --evidence ../evidence

# 5) 全量主实验、消融、20,000 次视频级 Bootstrap、50,000 次置换检验与 5x3 分区稳定性（约 2 分钟，复现论文 Table 2/4/5/6）
python -m evograph replay --evidence ../evidence
```

> **Windows PowerShell 提示**：如运行 `replay` 时希望更稳定，可先设置 `$env:OPENBLAS_NUM_THREADS="1"`；请勿使用 `python -O`，以免关闭断言检查。

---

## 2. 自我改进机制与真实 8 轮迭代轨迹（可直接审阅）

核心控制器实现于 [`EvoGraph-RSI-code/evograph/evolution/mosaic.py`](EvoGraph-RSI-code/evograph/evolution/mosaic.py)（入口函数 `evolve_fold`）：

- **可继承状态（Inherited State）**：当前被接受的可执行阅读策略程序 $H_t$（视角对、选项正/逆序、排版、融合规则与条件路由）以及被拒绝编辑签名的禁忌记忆 $M_t$。
- **双块反馈门控（Disjoint Validation Gate）**：每一轮按编辑族提出候选变异，在 `development` 和视频级互不相交的 `validation` 块上同时计算净纠错数（$\Delta\text{hits} = \text{纠正数} - \text{新引入错误数}$）与 Brier 校准效用（$\beta=0.25$）。通过门控则继承为下一轮父策略；未通过则保留父代并将失败签名写入禁忌集，防止重复试错。测试折全程隔离，仅用于最终留出评估。

无需运行代码，也可以直接在网页查看已验证的完整迭代日志：
- 完整三折 8 轮逐代反馈记录：[`results/loop/history.json`](results/loop/history.json)
- 逐代准确率演化曲线数据：[`results/loop/trajectory.csv`](results/loop/trajectory.csv)
- 演化出的各折 Fast / Pro 策略程序：[`results/loop/policies.json`](results/loop/policies.json)

| 迭代轮次 | 提名编辑类型 | Fold 1 (`dev/val`) | Fold 2 (`dev/val`) | Fold 3 (`dev/val`) | 门控决策 | 三折留出测试准确率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Round 0 | 初始种子 (`Fixed 3-Read`) | — | — | — | 种子 | `591/900` (`65.67%`) |
| Round 1 | 联合编辑（替换逆序细粒度视角 + 去除首读 + 等权融合） | `+14 / -3` | `-3 / +11` | `+11 / +14` | **3/3 折接受并继承** | `613/900` (`68.11%`, +2.44 pp) |
| Round 2 | 局部条件路由规则 | `+4 / -4` | `+5 / -2` | `+6 / -2` | **3/3 折拒绝，保留父代** | `613/900` (`68.11%`) |
| Round 3–8 | 后续局部规则提名（共 18 次） | 验证掉点或效用不足 | 验证掉点或效用不足 | 验证掉点或效用不足 | **全部拒绝，写入禁忌集** | `613/900` (`68.11%`) |

**为什么 Round 2–8 全部拒绝恰恰验证了 RSI 门控机制的有效性？**
- 在消融实验 [`results/tables/main_v2.csv`](results/tables/main_v2.csv) 中，移除独立验证门控（`EvoGraph w/o Disjoint Validation Gate`）后，控制器会在第 2 轮起盲目接受在开发集涨点但过拟合的规则，导致测试折准确率从 `68.11%` **直接退化回 `65.67%`（-2.44 pp）**。
- 这说明在固定离线观测库上，后续轮次的负反馈门控防止了自我退化，而要突破第 1 轮之后的平台期，需要引入能在线解码新时间窗口的证据采集动作（对应论文 Sec. 4.1 与 Sec. 7 讨论）。
- `EvoGraph-Fast` 与 `EvoGraph-Pro` 在更丰富的多图视觉排版候选池（42 / 48 组合）上进行受限单阶段视觉核心选择（[`EvoGraph-RSI-code/evograph/evolution/visual.py`](EvoGraph-RSI-code/evograph/evolution/visual.py)），论文与代码均将其与 8 轮迭代的 `EvoGraph-Mosaic` 严格区分报告。

---

## 3. 核心实验结果汇总

### 3.1 Video-MME Long（300 视频 / 900 题，视频级三折留出评估）

详细数据见 [`results/tables/main_v2.csv`](results/tables/main_v2.csv) 与 [`results/tables/paired_v2.csv`](results/tables/paired_v2.csv)：

| 方法 | Correct (/900) | Acc. (%) | Macro Task (%) | Brier | Calls | Input Tokens | Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-Read Coarse (48-frame) | 526 | 58.44 | 52.00 | 0.5938 | 1.00 | 1,539 | 1.51 |
| Cross 3-Read | 590 | 65.56 | 60.86 | 0.4507 | 3.00 | 5,711 | 5.61 |
| Fixed 3-Read (Evolution Seed) | 591 | 65.67 | 60.39 | 0.4584 | 3.00 | 5,711 | 5.61 |
| EvoGraph w/o Disjoint Validation Gate | 591 | 65.67 | 57.45 | 0.4572 | 2.18 | 4,374 | 4.29 |
| EvoGraph-Mosaic (Evolved, 8-round loop) | 613 | 68.11 | 60.18 | 0.4404 | 2.00 | 4,172 | 4.09 |
| **EvoGraph-Fast (Evolved, held-out CV)** | **626** | **69.56** | **64.44** | **0.4094** | **2.00** | **5,816** | **5.11** |
| **EvoGraph-Pro (Evolved, held-out CV)** | **634** | **70.44** | **69.15** | **0.4253** | **2.00** | **12,001** | **9.45** |
| EvoGraph-Fast (Unified consensus*) | 632 | 70.22 | 66.37 | 0.4091 | 2.00 | 6,137 | 5.28 |
| EvoGraph-Pro (Unified consensus*) | 640 | 71.11 | 69.80 | 0.4229 | 2.00 | 12,324 | 9.67 |

> \*`Evolved` 为严格视频级三折留出无偏评估（Fast vs. Fixed `+3.89 pp`, Holm $p=0.0310$；Pro vs. Fixed `+4.78 pp`, Holm $p=0.0070$）；`Unified` 为共识部署策略，其 Long 分数包含选择视频，仅作部署摘要，真实泛化以下方零样本迁移为准。

### 3.2 零样本跨分布迁移（冻结共识策略，不重新搜索）

详细数据见 [`results/tables/ext_mme_sm.csv`](results/tables/ext_mme_sm.csv) 与 [`results/tables/ext_lvb3600.csv`](results/tables/ext_lvb3600.csv)：

| 策略 | Calls | Video-MME Short (900) | Video-MME Medium (900) | Video-MME Long (900) | Video-MME Overall (2,700) | LongVideoBench-3600s (564) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-Read Coarse | 1.00 | 62.44 | 56.44 | 58.44 | 59.11 | 51.24 |
| Fixed 3-Read | 3.00 | 68.67 | 68.00 | 65.67 | 67.44 | 54.61 |
| Cross 3-Read | 3.00 | 69.89 | 68.44 | 65.56 | 67.96 | 56.03 |
| EvoGraph-Mosaic | 2.00 | 72.00 | 69.22 | 68.11 | 69.78 | 54.96 |
| **EvoGraph-Fast** | **2.00** | **74.56** | **71.56** | **70.22** | **72.11** | **58.33** |
| **EvoGraph-Pro** | **2.00** | **77.33** | **71.44** | **71.11** | **73.30** | **57.98** |

---

## 4. 仓库目录结构

```text
EvoGraph-RSI/
├── README.md                  # 项目总览、30 秒快速验证指南与核心实验结果
├── assets/
│   └── evo2-architecture.png  # 框架总览与案例对比图（Times New Roman）
├── evidence/                  # 1.37 MB 匿名观测数据包与 SHA-256 校验（可直接离线复现）
├── results/
│   ├── loop/                  # 真实三折 8 轮自进化日志（history.json / trajectory.csv / policies.json）
│   └── tables/                # 论文主表、配对显著性检验、布局解耦、分任务、稳定性与迁移 CSV
└── EvoGraph-RSI-code/         # 完整 Python 源码、测试与原视频在线采集流程
    ├── README.md              # 详细模块说明与原视频采集/llama.cpp 部署文档
    ├── evograph/
    │   ├── memory/            # 粗粒度时序图、256 帧细粒度索引、局部密采样、字幕/语义检索
    │   ├── reader/            # T1–T4 视觉排版、正/逆序提示构造与概率对齐接口
    │   ├── collection/        # 23 视角全量观测采集与断点续跑
    │   ├── evolution/         # Mosaic 8 轮迭代控制器（mosaic.py）与 Fast/Pro 视觉选择（visual.py）
    │   ├── evaluation/        # 离线回放、消融、Bootstrap/置换检验与分区稳定性
    │   └── transfer/          # Video-MME Short/Medium 与 LongVideoBench-3600s 独立迁移流程
    └── tests/                 # 继承/拒绝、提前停止、排版校验与测试折隔离单元测试
```

完整的原视频预处理、`llama.cpp`（Qwen3.5-9B）多模态服务启动及在线采集文档请见 [`EvoGraph-RSI-code/README.md`](EvoGraph-RSI-code/README.md)。
