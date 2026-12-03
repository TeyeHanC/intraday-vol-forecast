# 工作步骤（中文）

英文版是 [CONTRIBUTING.md](CONTRIBUTING.md)，两份内容一致。所有工作从功能矩阵出发：
[英文版](docs/FEATURE_MATRIX.md)（改进度在这里）、[中文版](docs/FEATURE_MATRIX.zh.md)（只读，自动生成）。

## 每项工作的步骤

1. **认领**：在功能矩阵 A 表里找一行“未开始（OPEN）”的，在群里说一声，然后直接往 `main` 提交一行改动：
   填上负责人，状态改成 `WIP`。认领不需要开 PR。
2. **没有对应的行怎么办**：先加一行（用下一个空的 F 编号，写清楚模块、测试、服务于哪个研究问题），
   并在 `docs/zh/capabilities.json` 里补一句中文，再开始做。
3. **开分支**：名字带编号，例如 `f11-price-vol-features`；一个分支可以做几项，例如 `f11-f12-features`。
4. **提交**：信息里带编号，一次提交一个主题，例如 `[F11] feat: price and volatility predictors`。
   类型：`feat`（新功能）、`fix`（修错）、`test`（测试）、`docs`（文档）、`chore`（杂项）。
   每人运行一次 `git config commit.template .gitmessage` 启用模板。
5. **开 PR**：按 PR 模板填写。同一个 PR 里要：
   - 把这一行改成 `DONE`，在“Done in”填 PR 编号；
   - 附上这一行写明的测试（做特征的必须有防泄漏测试）；
   - 如果解决或引出了决策（D）、数据检查（X）、问题（I），更新 [docs/QUESTIONS.md](docs/QUESTIONS.md) 和 [docs/DECISION_MATRIX.md](docs/DECISION_MATRIX.md)；
   - 目标或日期变了，在 [docs/GOALS.md](docs/GOALS.md) 的更新日志里加一行；
   - 改过英文版矩阵，就运行 `.venv/bin/python scripts/sync_zh_matrix.py` 重新生成中文版。
6. **合并**：影响结果的代码要有另一个人看过再合并，即 F11–F17（特征和防泄漏）、F19–F21（模型）、
   F26–F28（指标和切分）、F31（最终运行）。文档、配置文字和小修正，作者自己合并即可。
   用 squash merge，标题写 `[F11] ...`，这样编号会留在历史里。

## 不必走流程的情况

- 改错别字、改注释、改文档措辞：直接提交到 `main`，提交信息写 `docs: ...`，不需要 F 编号。
- 只是在 notebook 里看数据、画图探索：不用提交，但要报告的结论必须搬到 `src/` 或 `scripts/` 里并有对应的 F 编号。

## 大规模运行之前

超过十分钟的运行，或者无法重来的运行（最终 7 月测试），必须先由独立执行者（Codex）做一次预检：测试通过、在一个折叠一个预测期上冒烟运行成功、
`scripts/rehearse_final.py` 在开发期数据上能跑通、运行身份能说明哪些已保存的运行会被复用或作废。提示词是 `docs/CODEX_FIX_AND_RERUN_PROMPT.md`（第 4 阶段就是预检）。
修复问题的顺序固定为：**定位、更新功能矩阵、修改、重跑**。

## 不能违反的规则（来自说明书）

- 不能随机划分行，只能按时间顺序划分，并留出至少 H 分钟的间隔。
- t 时刻的特征只能用 t 及之前的数据。
- 缩放、特征选择、调参只能用每个折叠的训练部分。
- 最终的 7 月测试集，在所有建模选择冻结之前不能碰（F31）。
- 逻辑写在 `src/intraday/`，notebook 只用来看，不用来出报告里的结果。

## 汇总已完成的工作

```bash
.venv/bin/python scripts/matrix_status.py            # 按状态和负责人统计，并列出每个编号的提交
.venv/bin/python scripts/matrix_status.py --write    # 生成 docs/PROGRESS.md
```

## 时间安排

里程碑和日期在 [docs/GOALS.md](docs/GOALS.md)：特征（12/4）、模型（12/5）、评估（12/6）、
最终运行和整理提交（12/7），12/8–12/11 是答辩。上传方式和截止时间老师还没说，按 12/7 做完准备。

## 远程仓库

共享的远程仓库是私有的 GitHub 仓库 `TeyeHanC/intraday-vol-forecast`（所有者 TeyeHanC，队友要被加为协作者）。

```bash
git clone https://github.com/TeyeHanC/intraday-vol-forecast.git
cd intraday-vol-forecast
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
git config commit.template .gitmessage
```

原始数据（`data/raw/`）不提交，每个人自己把 `intraday.zip` 解压到 `data/raw/`。
每项工作开一个带 F 编号的分支，通过 PR 合并到 `main`，用 squash merge，标题写 `[F11] ...`。
