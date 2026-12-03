# 数据早期暴露：发生了什么、影响了什么、怎么处理（可以直接用来讲）

> 一句话版本：我们在做数据画像时，一开始用了包含 7 月（以及 8 月）的全部日期，这违反了“最终测试集不能提前看”的原则。
> 后来被独立复核发现。我们把暴露的范围查清楚，证明据此做的决定不依赖那部分信息，把整条流程改成“开发阶段根本读不到 7 月”，
> 并且给最终测试加了只追加的尝试记录。**暴露本身无法撤销，所以我们选择如实披露，而不是假装没发生。**

## 1. 发生了什么（时间线）

| 时间 | 事情 |
|---|---|
| 12/2 早些时候 | 做数据画像（F05）和数据集画像（F16）时，加载了每个文件的全部日期，包括 7 月，部分资产还有 8 月（ABR、ASML、COIN、NFLX、TGP、UBS 到 8/13）。当时没有“开发阶段”这个概念 |
| 12/2 | 这些画像里有两类东西被看到并写进了文档和决定：<br>① 结构信息：每个资产的起止日期，以及“7 月测试集每个资产只有 8 到 21 个交易日”（`profile_data` 里的 July 行数、天数）<br>② 汇总数字：每个资产“目标恰好等于 log(eps)（即波动率为 0）的行占比”和“保留样本的比例”，它们被引用在决定 D3（eps 怎么取）和 D8（缺失分钟怎么处理）里 |
| 12/2 夜 | 第一次独立复核（R3）指出：画像和决定用到了 7 月的结果信息 |
| 12/2–12/3 | 我们的处理：见第 3 节 |

## 2. 没有被暴露的东西（这点很重要）

- **从来没有用 7 月拟合过任何模型，也没有在 7 月上算过任何预测或分数。** 最终测试脚本 `scripts/run_final.py` 至今没有运行过。
- 验证实验只用了 1–6 月的四个折叠，测试里专门检查了实验脚本不会碰到最终折叠。
- 没有看过任何只属于 7 月的分解（按资产、按时段、按状态）。

## 3. 我们做了什么

1. **重建流程，让开发阶段读不到 7 月**：`config.DEVELOPMENT_END = 2021-07-01`，数据解析器在计数和去重之前就丢掉 7 月及以后的行（第二次复核 R17 指出之前先计数后截断也会泄漏），特征、数据集、画像、所有实验和扫描都只用这个阶段。只有 `run_final.py` 才读 7 月，并且上界是 7 月底。
2. **重新计算画像，并检查决定会不会变**（结果见下）。
3. **给最终测试加防护**：运行前必须校验冻结的选择（格式严格），每次尝试先建一个独占的记录文件再读 7 月，不改名不覆盖，任何尝试记录存在就拒绝普通运行。
4. **全部披露**：写进报告第 2 节的 holdout 说明，并作为问题 I7 记录在问题矩阵里。

## 4. 证据：当时据此做的决定，换成只用 7 月之前的数据，结论不变

对照 git 历史里最早那份“全部日期”的数据集画像（提交 `017b50b`）和现在“只用 7 月之前”的画像：

| 量 | 全部日期（最早的画像） | 只用 7 月之前（现在） |
|---|---|---|
| 目标恰为 log(eps) 的比例，TGP，5 分钟 | 20.9% | 20.8% |
| 同上，USX，5 分钟 | 10.7% | 10.8% |
| 同上，UBS，5 分钟 | 1.3% | 1.3% |
| 所有资产和预测期中变化最大的一项 | | **0.001（千分之一）** |
| 严格窗口（不沿用价格）保留的样本：TGP / USX / ASML / ABR / UBS | 0% / 0.8% / 21% / 30% / 32% | 0.02% / 0.8% / 23% / 29% / 34% |

所以：“沿用上一价格”（D8）的理由（严格窗口会让 TGP 几乎没有样本）和 eps 的讨论（D3）在只用开发期数据时完全一样。
这是“暴露没有改变结论”的证据，**不是**“没有暴露”的证据。

## 5. 无法撤销的部分（要诚实说）

- 7 月不再是严格意义上“从没见过”：我们见过它的**覆盖结构**（长度 8–21 天、各文件结束日期）和**零波动目标的汇总比例**。
- 重新计算画像不能恢复盲状态，这一点第二次、第三次复核都明确写了。
- 因此最终 7 月结果应当表述为：“在披露的汇总信息暴露之下，对未用于任何拟合、调参或模型选择的 7 月数据的一次评估”。

## 6. 可以讲的故事线（建议顺序）

1. **背景**：项目要求最终测试集只用一次，所以我们把流程设计成“留出 7 月”。
2. **出了问题**：数据画像一开始读了全部日期，违反了自己定的规则。
3. **怎么发现的**：我们请了独立的 AI 复核者（Codex）做三轮复核，共 14 + 11 + 8 条发现；其中这一条是第一轮的阻断项之一。
4. **怎么处理的**：不是辩解，而是量化暴露范围（只有汇总统计，没有任何预测或分数），证明决定不依赖它（变化 ≤ 0.001），重建流程使其无法再发生，并给最终测试加只追加的记录。
5. **更大的收获**：三轮复核共让我们作废并重跑了三次验证结果，测试从 90 个增加到 169 个，发现并修掉了包括“训练行的特征用了它之后的训练数据”“解析器先计数后截断”“最终评分可能不在同一批行上”等问题。**AI 写的代码和 AI 写的修复都需要独立复核**，这是最实在的经验。
6. **对结果的态度**：结果里最大的数字（相对基线的 R²）在开盘附近被夸大，我们在报告里单独拆开给出；调参时 XGBoost 仍有一半选了网格下限，我们照实写出。

## 7. 要不要告诉老师（I7，由小组决定）

建议告知，理由：成本很低、事实清楚（没有任何预测或分数被暴露），而且隐瞒的风险远大于披露。下面是草稿（英文）：

> Dear Professor Bienstock, a short note on our holdout protocol for the intraday volatility project. While building our first data profiles we loaded all dates of each file,
> including July (and, for six assets, early August), and computed per-asset coverage statistics and the share of exactly-zero volatility targets, which we then used when discussing two preprocessing
> choices (the constant eps in log(RV + eps) and how to treat minutes without a trade). We never fit a model, produced a forecast or computed a score on July. An independent code review pointed out the issue; since then all development
> work (profiles, features, model selection, tuning) uses only data before July 1, and the numbers behind both choices change by at most 0.001 when recomputed that way. We will report our July result as a single evaluation
> on data that no model was fit on, together with this disclosure. Please let us know if you would like us to handle it differently.

## 8. 报告里对应的位置

`reports/report.md` 第 2 节的 “Holdout note”、第 8 节（最终评估）、第 9 节（决定与局限）；问题矩阵里的 D2、D3、D8、I7。
