# Post-merge review of PR #4

Base: 6aa4b5d. Two candidates were reproduced and accepted:

1. `dataset.valid_rows` accepted infinite targets/benchmarks because `notna()` only rejects missing values. A synthetic row with `y_5=inf, lrv_5=0` returned True. Require both quantities finite. This aligns eligibility with finite-value scoring and prevents invalid training targets.
2. Publication rollback could restore VERSION before summary.md. Readers could briefly see a complete marker during incomplete recovery. Restore VERSION last; an injected build failure test records copy order.

Full suite: **191 passed**, 29 existing warnings. All 17 development datasets rebuilt again: **744,120 grid rows** and **zero** eligibility changes on current real data. `reports/development_review_manifest.json` records source SHA256 digests, versions and per-asset/horizon counts. This review did not refit model scores or rerun July. Paper numbers and Overleaf content therefore need no further changes.

Independent follow-up review found no blockers; its 15 focused tests passed, and it independently confirmed zero sample-count changes. PR: https://github.com/TeyeHanC/intraday-vol-forecast/pull/5.
