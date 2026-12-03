# Response to the independent read-through of the report (2026-12-03)

Review: `codex_report_read_2026-12-03.md` (0 blockers, 5 major, 11 minor, 1 nit). Matrix row F65. Before changing anything we re-computed the main numbers from the saved files; every major finding was confirmed.

| ID | Our check | What we did |
|---|---|---|
| RP1 holdout disclosure | Confirmed: strict-window retention changes by up to 3.28 points (COIN 86.2% to 89.5%; NFLX 84.4% to 87.1%), not two. | Section 2 holdout note rewritten: states the 3.28 points, attributes the 0.001 to the near-zero shares, says the comparison shows the diagnosis does not hinge on July but cannot prove the decisions were unaffected, says July was not strictly untouched, and describes when the parser discards rows. Section 5, 8 and 9 aligned. |
| RP2 QLIKE | Confirmed the mechanism (forecast at the variance floor against larger realized variance). The July by-asset slices do put the largest QLIKE on TGP, USX and ABR, so the attribution to sparse names holds, but the reason was wrong. | Section 6 definition, caution 2 and Section 8 rewritten; Patton citation completed with the conditional-unbiasedness condition; QLIKE labelled a separate criterion. Not done: a row-level decomposition of QLIKE. |
| RP3 fold winners | Confirmed: H = 30 fold 3 winner is plain pooled XGBoost (0.727 against 0.719); the pool is nine configurations; XGBoost with ids spans 0.5222-0.5782 at H = 15. | Section 7.1 rewritten with the nine-configuration pool and winners by fold. |
| RP4 strict windows | Confirmed: best strict R2 0.463 / 0.420 / 0.500 on 445,618 / 405,879 / 369,443 rows. | New caution 4 in Section 7, qualification in Section 2; compliance with the specification on non-trading intervals stays an open qualification. |
| RP5 sweeps and ablation | Confirmed (400-tree ranking, 0.6332 at 100 trees, Lasso rounding; QLIKE mixed in the ablation). | Sections 7.2 and 7.8 corrected. |
| RP6 timestamps | Accepted. | Section 2 and 3 say the time zone and minute-start label are assumptions and when a forecast is made. |
| RP7 shares | Confirmed: validation rows 21.98% / 12.16% (TGP / USX). | "remaining 12"; 22% and 12% in the caution; profile shares labelled. |
| RP8 common rows | Accepted. The fold-4 54% was not in any saved table; we computed it into a new table. | Section 5 qualifies common rows by group with counts; `scripts/regime_overlap.py` writes `regime_open_overlap.csv`; the claim became stronger (all opening rows are in the turbulent regime in every fold; 20-54% of that regime by fold). |
| RP9 time of day | Confirmed (baseline H = 5 worst at 13:30; H = 30 baseline AP 0.365; H = 15 opening recall 0.246, AP 0.777). | Sections 7.4 and 7.5 corrected. |
| RP10 label and flag | Accepted. | Section 6 separates label threshold and flag budget; per-asset calibration caveat added (COIN). |
| RP11 feature counts | Accepted. | Section 7.6 gives both counts; Section 7.7 cites the individual fits. |
| RP12 pooling and LOAO | Confirmed (LOAO beats seen pooled on 2/17 and pooled with ids on 3/17; all positive). | Sections 4 and 7.3 corrected. |
| RP13 slice digest | Accepted, not done: the narrative still delegates classification regime slices and July time/regime slices to the files. | Open (optional). |
| RP14 stale status | Accepted. | Report header, Section 5, F32, D11, D19 updated. The course label (PDF says IEOR 4500, we write E4525) is for the team to check against course material; Section 11 contributions stay empty until each member fills them. |
| RP15 reproduction | Partly. | Section 7 delimits the sweeps; Section 10 says the one July attempt is spent. The test and rehearsal transcript is not stored (said so in Section 8). Open: `chart/README.md` wording on figure sources. |
| RP16 plan versus evidence | Accepted, not done: RQ2 (permutation importance, four variants), RQ6 and RQ7 text in `docs/QUESTIONS.md` still describe the plan, not what was run. | Open; permutation importance is not required by the PDF. |
| RP17 captions | Accepted, not done (figure captions and legend wording). | Open (nit). |
