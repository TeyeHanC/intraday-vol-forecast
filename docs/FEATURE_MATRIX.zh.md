# 功能矩阵（中文版）

> **这个文件是自动生成的，不要手改。** 进度只在英文版 [FEATURE_MATRIX.md](FEATURE_MATRIX.md) 的 A 表里更新，
> 然后运行 `.venv/bin/python scripts/sync_zh_matrix.py` 重新生成本文件。测试会检查两边是否一致。
> 中文功能说明在 `docs/zh/capabilities.json`，新增一行时请同时补上中文。

状态：未开始（OPEN）、进行中（WIP）、已完成（DONE）。负责人为空表示还没分配。

**工作规则：没有对应的 F 编号就不开工。** 分支、提交（`[F11] feat: ...`）和 PR 都带 F 编号，
PR 里把对应行改成已完成。具体步骤见 [CONTRIBUTING.zh.md](../CONTRIBUTING.zh.md)。
F01–F10 是在矩阵建立之前做的，它们的提交号在“完成于”一列手工填写。

相关文件：[DECISION_MATRIX.md](DECISION_MATRIX.md)（决策矩阵：每个设计决策 D 对应哪些 F 行、谁确认了）、[GOALS.md](GOALS.md)（里程碑和说明书要求对照表）、[QUESTIONS.md](QUESTIONS.md)（研究问题 RQ、设计决策 D、数据检查 X、给老师的问题 I）。

---

## A0. 不变量（对下面每一行都成立，不是要开发的功能）

功能表列的是“要做的事”，不变量是“每件事都必须遵守的规则”。它们一开始是缺失的：“最终 7 月测试不能提前用”只挂在 `run_final.py` 一个脚本上，加载函数和画像脚本没人检查，所以最早的画像读了 7 月。
每个不变量都由具名测试强制，`tests/test_invariants.py` 会检查这些测试真的存在。新增功能如果涉及加载、特征、拟合或评分，必须先写明它受哪些不变量约束。

| 不变量 | 必须始终成立的事 |
|---|---|
| INV1 留出边界 | 最终测试之前使用的任何东西，都不能读取 2021-07-01 及之后的行，也不能报告由它们算出的数字；最终阶段只读到 7 月底 |
| INV2 按当时可得信息的特征 | t 时刻的特征只用 t 及之前的数据（包括不依赖之后的记录或依赖之后记录的标记） |
| INV3 只用拟合行 | 任何从数据里拟合出来的东西（模型、缩放、标准化、阈值、基线、调参选择）只用本折叠的拟合行，内层调参也一样 |
| INV4 同一批行 | 参与比较的模型必须在完全相同的行和相同的参考值上评分 |
| INV5 只看一次 | 最终测试只看一次：先冻结并校验选择，每次尝试都有记录，普通重跑会被拒绝 |
| INV6 结果与代码和数据对应 | 已保存的结果只有在由当前代码、库版本和原始文件生成、且文件完整时才会被复用 |
| INV7 按时间顺序验证 | 不随机划分；训练必须至少在验证开始前 H 分钟结束 |
| INV8 评分月份不能改变训练 | 评分月份是否存在，不能改变任何训练行：最终数据集的训练行必须和开发数据集完全一致 |

独立审计另外提出了 INV9 到 INV14（日历与时区、覆盖与标签有效性、单位与有效值、完整比较合同、原子的一次访问、可追溯的发布）。其中一次访问的原子性已经强制（并入 INV5），其余在英文版的 A0b 里列为“已提议”并标明状态。

## A. 功能矩阵

每一行是项目必须具备的一个功能。中文版省略了“输入 -> 输出”一列，需要时看英文版。


进度：共 67 项，已完成 65 项，进行中 2 项，未开始 0 项。

| 编号 | 功能 | 说明书章节 | 模块 / 函数 | 测试 | 服务于 | 负责人 | 状态 | 完成于 |
|------|------|------------|-------------|------|--------|--------|------|--------|
| F01 | 按列位置分别解析 trade、bid、ask 三块数据 | 3 | `io.read_blocks` | `test_io` | all |  | 已完成 | 549e36b |
| F02 | 解析两种时间戳格式，去除重复 | 3 | `io.parse_timestamps` | `test_io` | all |  | 已完成 | 549e36b |
| F03 | 按时间戳合并三块数据（不按行），统一为美东时间 | 3 | `io.merge_blocks` | `test_io` | all |  | 已完成（待复核） | 549e36b |
| F04 | 生成常规交易时段的分钟网格，缺失分钟显式标出 | 3 | `io.to_rth_grid`, `io.load_asset` | `test_io` | all |  | 已完成（待复核） | 549e36b |
| F05 | 对 17 个文件做数据检查（profile） | 3 | `scripts/profile_data.py` | run on real data | D8, D16, D17 | Codex | 已完成 | PR #4; data/paper review 2026-12-07 |
| F06 | 一分钟对数收益、未来已实现波动率 RV、目标 log RV | 2 | `targets.build_targets` | `test_targets`, `test_validation` | RQ1-RQ4 |  | 已完成（待复核） | 47d52df |
| F07 | 缺失分钟的处理策略（日内沿用上一笔成交价） | 3 | `targets.fill_price_within_day`, `config.FILL_GAPS` | `test_targets` | D8 |  | 已完成（待复核） | d7eb526 |
| F08 | 前 10% 高波动标签（阈值只用训练集计算） | 2 | `targets.top_decile_threshold`, `high_vol_label` | `test_targets` | RQ5 |  | 已完成 | 47d52df |
| F09 | 滚动时间折叠，训练与验证之间至少间隔 H 分钟 | 6 | `validation.make_folds`, `final_fold`, `split_masks` | `test_validation` | all |  | 已完成 | 47d52df |
| F10 | 留一资产（leave-one-asset-out）的生成器 | 6 | `validation.leave_one_asset_out` | `test_validation` | RQ3 |  | 已完成 | 47d52df |
| F11 | 价格与波动率特征 | 4.1 | `features.price_vol` |  | RQ1, RQ2 | Claude | 已完成（待复核） | commit tagged `[F11]` |
| F12 | 交易活跃度特征 | 4.2 | `features.activity` |  | RQ1, RQ2 | Claude | 已完成（待复核） | commit tagged `[F12]` |
| F13 | 报价与流动性特征 | 4.3 | `features.quote` |  | RQ2 | Claude | 已完成（待复核） | commit tagged `[F13]` |
| F14 | 日历与时段特征 | 4.4 | `features.calendar` |  | RQ4 | Claude | 已完成（待复核） | commit tagged `[F14]` |
| F15 | 跨资产特征（其余 16 个资产的平均收益和平均波动率） | 4.4 | `cross_asset.cross_asset_features` |  | RQ1, RQ3 | Claude | 已完成（待复核） | commit tagged `[F15]` |
| F16 | 按资产和预测期组装并缓存特征矩阵 | 3, 4 | `dataset.build_own_from_grid`, `dataset.load_own`, `dataset.attach_cross`, `data/processed/` | feature leakage test | all | Codex | 已完成 | PR #4; data/paper review 2026-12-07 ; PR #5 finite eligibility / marker restoration |
| F17 | 每个特征的防泄漏测试（t 之后的数据被改动时，t 时刻的值不变） | 3 | `test_features.py`, `test_cross_asset.py`, `test_dataset.py` | itself | all | Claude | 已完成（待复核） | commit tagged `[F17]` |
| F18 | 历史波动率基线 | 5 | `models.HistoricalVol` |  | RQ1 | Claude | 已完成（待复核） | commit tagged `[F18]` |
| F19 | Ridge 与 Lasso（正则强度在折叠内选择） | 5 | `models.fit_regressor` (ridge, lasso) |  | RQ1, RQ7 | Claude | 已完成（待复核） | commit tagged `[F19]` |
| F20 | XGBoost 回归（在折叠内调参） | 5 | `models.fit_regressor` (xgb) |  | RQ1, RQ7 | Claude | 已完成（待复核） | commit tagged `[F20]` |
| F21 | 高波动分类器（正则化逻辑回归、XGBoost） | 2, 7 | `models.fit_classifier` |  | RQ5 | Claude | 已完成（待复核） | commit tagged `[F21]` |
| F22 | 训练方式：每个资产单独一个模型 | 5 | `pipelines.run_fold` (per_asset) |  | RQ3 | Claude | 已完成（待复核） | commit tagged `[F22]` |
| F23 | 训练方式：所有资产合并成一个模型 | 5 | `pipelines.run_fold` (pooled) |  | RQ3 | Claude | 已完成（待复核） | commit tagged `[F23]` |
| F24 | 训练方式：合并，并加入资产标识和资产内标准化特征 | 5 | `pipelines.run_fold` (pooled_ids) |  | RQ3 | Claude | 已完成（待复核） | commit tagged `[F24]` |
| F25 | 留一资产实验（用 16 个资产训练，测第 17 个） | 6 | `pipelines.run_loao` |  | RQ3 | Claude | 已完成（待复核） | commit tagged `[F25]` |
| F26 | 回归指标：MAE、log 波动率 RMSE、相对基线的样本外 R²、QLIKE、秩相关 | 7 | `evaluation.regression_metrics` | `test_evaluation`, `test_metrics_reference` | RQ1-RQ4 | Claude | 已完成（待复核） | commit tagged `[F26]` |
| F27 | 分类指标：PR-AUC、高波动区间召回率、校准 | 7 | `evaluation.classification_metrics` | `test_evaluation`, `test_metrics_reference` | RQ5 | Claude | 已完成（待复核） | commit tagged `[F27]` |
| F28 | 按资产、预测期、一天中的时间、市场波动状态切分结果 | 7 | `evaluation.slice_metrics` | `test_evaluation`; `scripts/verify_evaluation.py` | RQ4 | Claude | 已完成（待复核） | commit tagged `[F28]` |
| F29 | 实验运行脚本，保存每次运行的预测和指标 | 6, 7 | `scripts/run_experiments.py` |  | all | Claude | 已完成（待复核） | commit tagged `[F29]` |
| F30 | 报告用的表格和图 | 7, 8 | `scripts/make_tables.py` | `test_report_build`, `test_verify_evaluation`, `test_seed_study` | all | Codex | 已完成 | PR #4; data/paper review 2026-12-07 ; PR #5 finite eligibility / marker restoration ; PR #6 Figure 2 redesign; PR #7 relative-MSE bars; PR #8 monthly-label readability; PR #9 simplified aggregate panel; PR #10 lighter figure typography; PR #11 consolidated verification/report follow-up (2026-12-09) |
| F31 | 在没动过的 7 月测试集上做最终运行 | 6 | `scripts/run_final.py` |  | all | Claude | 已完成（待复核） | commit tagged `[F31]`; run once on 2026-12-03 as `attempt_000_first` (results in report section 8) |
| F32 | 报告：四个主要发现和概念解释 | 8 | `reports/` |  | all | Claude | 进行中 |  |
| F33 | 提交包：README，以及能直接运行的干净代码 | upload | `README.md` |  | upload | Claude | 进行中 |  |
| F34 | 团队工作流：贡献指南、PR 模板、提交模板、进度汇总脚本 | all | `CONTRIBUTING.md`, `.github/pull_request_template.md`, `.gitmessage`, `scripts/matrix_status.py` | `test_matrix_status` | summarizing work |  | 已完成 | commit tagged `[F34]` |
| F35 | 中文版功能矩阵（状态列由英文版自动生成）和中文工作步骤 | all | `scripts/sync_zh_matrix.py`, `docs/zh/`, `docs/FEATURE_MATRIX.zh.md`, `CONTRIBUTING.zh.md` | `test_zh_matrix_sync` | team usability |  | 已完成 | commit tagged `[F35]` |
| F36 | 开发阶段与最终阶段分离（验证工作不加载 7 月数据）；缓存和运行结果带数据与代码版本 | 6 | `config.DEVELOPMENT_END`, `io.load_asset(end_before=)`, `dataset.load_own(stage=)`, `runs` version | `test_stage_and_version` | R3, R12 | Codex | 已完成 | PR #4; data/paper review 2026-12-07 |
| F37 | 原始数据修正：带秒偏移的报价 K 线归入所在分钟；文件最后一根 K 线之后的分钟不算交易时段 | 3 | `io.read_blocks`, `io.to_rth_grid`, `targets.build_targets` | `test_io`, `test_targets` | R6, R7 | Claude | 已完成（待复核） | commit tagged `[F37]` |
| F38 | 按折叠拟合的预处理：时段成交量基线、按资产标准化、分类阈值，只用拟合行，内层调参时也一样 | 5, 6 | `prep.FoldPrep`, `models.fit_*(prepare=)`, `pipelines` | `test_prep`, `test_pipelines` | R1, R2 | Claude | 已完成（待复核） | commit tagged `[F38]` |
| F39 | 模型稳健性：保留全缺失的特征、分类单一类别的退路、更宽的调参网格、使用选出的树数 | 5 | `models.py` | `test_models` | R8, R13 | Claude | 已完成（待复核） | commit tagged `[F39]` |
| F40 | 公平的汇总表：只用完整的比较组、市场状态分界只用合格训练行、分类切分、指标边界情况 | 7 | `make_tables.py`, `evaluation.py` | `test_make_tables`, `test_evaluation` | R4, R5, R9, R11 | Claude | 已完成（待复核） | commit tagged `[F40]` |
| F41 | E6 窗口大小实验；D8 敏感性（严格 vs 沿用价格）；完整窗口基线敏感性 | 4, 5 | `features.WindowConfig`, `run_experiments.py` | `test_features` | R10, R7 | Claude | 已完成（待复核） | commit tagged `[F41]` |
| F42 | 文档与代码同步；对独立复核的书面回应 | all | `docs/reviews/response_2026-12-02.md`, `docs/*`, `reports/report.md` |  | R14 | Claude | 已完成（待复核） | commit tagged `[F42]` |
| F43 | 时段成交量基线：历史训练行只用更早的训练日，评分行用冻结的完整训练基线；标准化在同一个特征上拟合 | 4.2, 6 | `prep.FoldPrep`, `pipelines._fit_predict` | `test_prep` | R15 | Claude | 已完成（待复核） | commit tagged `[F43]` |
| F44 | 解析器在数值解析、去重和计数之前就应用开发阶段截止时间；同一分钟的多根报价保留时间上最晚的一根 | 3, 6 | `io.read_blocks`, `io.load_asset` | `test_io`, `test_stage_and_version` | R17, R24 | Claude | 已完成（待复核） | commit tagged `[F44]` |
| F45 | 统一的比较辅助函数：相同键、所有模型都有限、参考列一致、顺序固定、空组跳过；汇总表和最终评分共用 | 7 | `evaluation.common_predictions`, `make_tables.py`, `run_final.py` | `test_evaluation`, `test_make_tables`, `test_run_final` | R16, R23 | Claude | 已完成（待复核） | commit tagged `[F45]` |
| F46 | 运行和数据的身份：哈希包含验证代码和原始文件指纹，原子写入，生成的表先清空并盖版本章 | 6 | `version.py`, `runs.py`, `make_tables.py` | `test_stage_and_version` | R18 | Claude | 已完成（待复核） | commit tagged `[F46]` |
| F47 | 扫描脚本改用 FoldPrep 修复；最终脚本在预留前校验冻结选择、载入对应窗口的数据集、用唯一名字归档标记 | 6, 7 | `run_sweeps.py`, `run_final.py` | `test_run_final`, `test_sweeps` | R19, R20 | Claude | 已完成（待复核） | commit tagged `[F47]` |
| F48 | 价格类特征遵守交易时段掩码；增加基线窗口真实收益数的审计字段；去掉 10 棵树下限；增加“丢弃 prepare 结果就会失败”的测试 | 3, 7 | `features.price_vol`, `targets.build_targets`, `models.py`, `make_tables.py` | `test_features`, `test_targets`, `test_models` | R21, R22, R13 | Claude | 已完成（待复核） | commit tagged `[F48]` |
| F49 | 更正冒烟结果的叙述、报告和回应的措辞、README 重跑说明 | all | `docs/reviews/`, `reports/report.md`, `README.md` |  | R25, R24, R14 | Claude | 已完成（待复核） | commit tagged `[F49]` |
| F50 | 按当时可得信息构造特征：价格类特征和同伴特征不依赖 t 之后的记录（交易时段标记只决定“标签是否存在”）；最终阶段数据以 7 月底为上界 | 3, 6 | `features.price_vol`, `dataset.load_own`, `config.FINAL_END` | `test_features`, `test_dataset` | R26 | Claude | 已完成（待复核） | commit tagged `[F50]` |
| F51 | 最终测试的只追加尝试记录（每次尝试一个独占文件和一个输出文件夹，守卫认账历史），以及严格的选择格式 | 6 | `scripts/run_final.py`, `README.md` | `test_run_final` | R27, R31 | Claude | 已完成（待复核） | commit tagged `[F51]` |
| F52 | 比较的完整性：模式完整、离散审计字段必须完全相等、连续参考列用严格容差、留一资产在所有展示的模型间对齐 | 7 | `evaluation.common_predictions`, `make_tables.py` | `test_evaluation`, `test_make_tables` | R28, R32 | Claude | 已完成（待复核） | commit tagged `[F52]` |
| F53 | 内容身份：原始文件哈希和依赖版本在每个进程里固定一次，运行元数据含预测文件校验和，汇总和扫描结果作为同一代发布 | 6 | `version.py`, `runs.py`, `make_tables.py`, `run_sweeps.py` | `test_stage_and_version` | R29, R30 | Claude | 已完成（待复核） | commit tagged `[F53]` |
| F54 | 真实预测器边界上的集成测试（交给拟合函数的矩阵、离散参考字段、标记轮换被打断的情形） | 6, 7 | `tests/` | `test_pipelines`, `test_evaluation`, `test_run_final` | mutation survivors | Claude | 已完成（待复核） | commit tagged `[F54]` |
| F55 | 记录剩余假设：冻结基线与历史基线、标记阈值处的并列规则、7 月暴露的措辞、缺失的一根 K 线不等于没有成交 | all | `reports/report.md`, `docs/` |  | R33 | Claude | 已完成（待复核） | commit tagged `[F55]` |
| F56 | 数据早期暴露的说明：暴露了什么、影响了什么（对照 git 历史里最早的画像）、做了什么改变、哪些无法撤销，以及一份披露草稿 | 6 | `docs/HOLDOUT_STORY.md`, `reports/report.md` |  | I7 | Claude | 已完成（待复核） | commit tagged `[F56]` |
| F57 | 最终运行的准备：在 6 月开发期数据上演练最终评分路径、冻结选择的建议，以及给独立执行者（Codex）的提示词 | 6 | `docs/CODEX_FINAL_RUN_PROMPT.md`, `scripts/run_final.py` |  | final July test | Claude | 已完成（待复核） |  |
| F58 | 大规模运行前的预检关口：由独立执行者先复查测试、冒烟运行、最终路径的演练和运行身份，再开始大规模执行；修复的流程是定位、更新功能矩阵、修改、重跑 | 6 | `CONTRIBUTING.md`, `scripts/rehearse_final.py`, `docs/CODEX_FIX_AND_RERUN_PROMPT.md` |  | process | Claude | 已完成（待复核） | commit tagged `[F58]` |
| F59 | 功能矩阵里的不变量表（A0），以及一个测试保证每条不变量都由真实存在的测试来强制；新增功能在开发之前必须先写明它受哪些不变量约束 | process | `docs/FEATURE_MATRIX.md`, `tests/test_invariants.py`, `CONTRIBUTING.md` | `test_invariants` | process | Claude | 已完成（待复核） | commit tagged `[F59]` |
| F60 | 冻结功能矩阵之前，由独立读者通读整个 PDF 和 17 个数据文件（涉及统计只用 2021-07-01 之前的数据），列出要求、缺失的不变量和没有证据的数据假设 | process | `docs/CODEX_SPEC_AND_DATA_AUDIT_PROMPT.md` |  | process, I7 | Claude | 已完成（待复核） | commit tagged `[F60]` |
| F61 | 最终数据集的训练行必须和开发数据集完全一致（特征和目标），评分月份是否存在不能改变任何训练标签；最终脚本里检查，并在开发期数据上用更早的伪截止日演练 | 6 | `guards.assert_training_rows_unchanged`, `run_final.py`, `rehearse_final.py` | `test_guards` | audit I-a (INV8) | Claude | 已完成（待复核） | commit tagged `[F61]` |
| F62 | 最终测试第一次批准的原子性：只有一个调用者能创建的独占文件，所以两个同时发起的普通运行不可能都被批准 | 6 | `run_final.reserve_attempt` | `test_run_final` | audit I-b (INV5) | Claude | 已完成（待复核） | commit tagged `[F62]` |
| F63 | 数据覆盖诊断：对照 NYSE 日历的整日缺档，以及多只资产同时缺的分钟；更正问题矩阵和报告里的数据事实 | 3 | `scripts/profile_data.py`, `docs/DATA_PROFILE.md`, `docs/QUESTIONS.md` |  | audit II | Claude | 已完成（待复核） | commit tagged `[F63]` |
| F64 | run_all.sh 里加入预检步骤；审计提出的不变量列入 A0b 并标明状态；暴露说明里限定措辞；对审计的回应 | process | `scripts/run_all.sh`, `docs/FEATURE_MATRIX.md`, `docs/reviews/response_audit_2026-12-03.md` | `test_invariants` | audit III | Claude | 已完成（待复核） | commit tagged `[F64]` |
| F65 | 根据独立通读（RP1-RP17）修改报告：更正暴露说明、QLIKE 机制、各折冠军、严格窗口敏感性、措辞和过时状态；新增市场状态与开盘重叠的表 | 8 | `reports/report.md`, `scripts/regime_overlap.py`, `docs/reviews/codex_report_read_2026-12-03.md` |  | report | Claude | 已完成（待复核） | commit tagged `[F65]` |
| F66 | 决策矩阵：把设计决策 D1-D20 汇总成一张表，写明选择、原因、代价、状态、对应的 F 行和确认人（中英文），方便全队查看 | process | `docs/DECISION_MATRIX.md`, `docs/QUESTIONS.md` |  | team understanding | Claude | 已完成（待复核） | commit tagged `[F66]` |
| F67 | 报告 4.1 节：公式 (1)-(5) 和表 1，把基准与 Ridge、Lasso、XGBoost 并排比较（真表格，不是图片） | 8 | `reports/report.md` |  | benchmark | Claude | 已完成（待复核） | commit tagged `[F67]` |

---

## B. 预测特征分组（参考）

任何时刻 t 的特征只能用 t 及之前的数据。进度看 A 表里对应的功能编号。
消融实验组（实验 E2，对应 RQ2）：`T` = 只用交易数据，`TQ` = 交易 + 报价，`ALL` = 交易 + 报价 + 跨资产。

| 分组 | 预测特征（说明书） | 需要的数据 | 要试的窗口（分钟） | 基线 | Ridge/Lasso | XGBoost | 消融组 | 功能 |
|------|--------------------|------------|--------------------|------|-------------|---------|--------|------|
| P1 价格与波动率 | 过去 1、5、15、30 分钟的对数收益和已实现波动率；滚动最高最低价区间；离近期高点和低点的距离；短期与长期波动率之比 | 交易 | 1, 5, 15, 30, 60 | 只用过去 H 分钟的 RV | 用 | 用 | T, TQ, ALL | F11 |
| P2 交易活跃度 | 成交量、成交额、笔数；滚动合计和均值；成交量加速度；相对该资产同一时刻常态的成交量 | 交易 | 5, 15, 30, 60 | 不用 | 用 | 用 | T, TQ, ALL | F12 |
| P3 报价与流动性 | 相对价差 (ask - bid) / 中间价；价差变化；滚动价差统计；中间价收益；买卖量不平衡 | 买卖报价 | 5, 15, 30 | 不用 | 用 | 用 | TQ, ALL | F13 |
| P4 日历 | 开盘后分钟数；星期几；灵活的时段变量（分桶或样条） | 无 | 不适用 | 不用 | 用 | 用 | T, TQ, ALL | F14 |
| P5 跨资产 | 其余 16 个资产同一时刻的平均收益和平均波动率（不含目标资产） | 其他资产 | 1, 5, 15, 30 | 不用 | 用 | 用 | ALL | F15 |
| P6 资产标识（只在第三种训练方式） | 资产编号（one-hot 或类别）和按资产标准化后的 P1–P3 | 训练折叠的统计量 | 不适用 | 不用 | 用 | 用 | ALL | F24 |
| P7 缺失标记 | `trade_missing`、距上一笔成交的分钟数（缺失分钟沿用上一价格，所以需要这个标记） | 交易 | 不适用 | 不用 | 用 | 用 | T, TQ, ALL | F12 |

所有分组共同的规则：t 时刻的值不能依赖 t 之后的任何一根 bar；缩放和标准化的统计量只来自折叠的训练部分；训练集和验证集的缺失值处理方式相同。

---

## C. 实验对比表（参考）

回归目标是 `y = log(RV + eps)`。每个格子在每个折叠上各拟合一个模型（4 个验证折叠，最后加最终测试）。
“每个资产单独”一行意味着每格要拟合 17 个模型。实验的进度看 A 表的 F26–F31，结果文件在 `reports/results/`。
每格的状态（未开始/进行中/已完成）以英文版 C 表为准。

| 模型 | 训练方式 | H = 5 | H = 15 | H = 30 | 备注 |
|------|----------|-------|--------|--------|------|
| 历史波动率基线 | 无需拟合 | 见英文版 | 见英文版 | 见英文版 | 用来算样本外 R² |
| Ridge | 每个资产单独 | | | | 正则强度由验证集选 |
| Ridge | 全部合并 | | | | |
| Ridge | 合并 + 资产标识 | | | | |
| Lasso | 每个资产单独 | | | | 记录每个折叠选中的特征 |
| Lasso | 全部合并 | | | | |
| Lasso | 合并 + 资产标识 | | | | |
| XGBoost | 每个资产单独 | | | | 调：树的数量、学习率、深度、最小子节点权重、行列采样、L1/L2 |
| XGBoost | 全部合并 | | | | |
| XGBoost | 合并 + 资产标识 | | | | |
| Lasso 和 XGBoost | 留一资产 | 未做 | 6 月，折叠 4 | 未做 | RQ3 的迁移测试（只做 H = 15） |

附加实验：

| 实验 | 变化的因素 | 固定的条件 |
|------|------------|------------|
| E2 消融（RQ2） | 特征集 T、TQ、ALL | Lasso 和 XGBoost，合并 + 资产标识，所有 H |
| E5 分类（RQ5） | 逻辑回归、XGBoost 分类器、基于过去 RV 的规则 | 前 10% 高波动标签，合并 + 资产标识，所有 H，按资产、时段、状态切分 |
| E6 窗口（RQ6） | 滚动窗口组合 short / base / long | Lasso 和 XGBoost，合并 + 资产标识，H = 15 |
| D8 敏感性 | 全部行 vs 目标窗口内没有“无成交分钟”的行（严格） | 重新给 E1 的预测打分（不重训，模型用沿用价格的标签训练） |
| D17 敏感性 | 17 个资产 vs 去掉 TGP 和 USX | 重新给 E1 的预测打分（不重训） |
