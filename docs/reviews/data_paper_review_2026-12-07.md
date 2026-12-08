# Data and manuscript review

Baseline: 399ae2f; Overleaf source downloaded before edits. Review date: 2026-12-07 (New York).

Fifteen candidates were checked in addition to the requested page-7 visualization.

| # | Candidate and evidence | Verdict | Action |
|---|---|---|---|
| 1 | Paper cites absent verification_2026-12-07.md and unarchived refits | Confirmed evidence gap, high | Remove unsupported numerical refit claims; preserve original downloaded draft locally |
| 2 | dataset.load_own trusts arbitrary/truncated parquet | Confirmed, high | SHA256 manifest, atomic payload replacement, rebuild invalid caches |
| 3 | data_version excludes dependency versions | Confirmed, high | Include pinned library versions in cache identity |
| 4 | make_tables deletes published outputs before checking available runs | Confirmed, high | Remove destructive reset; fail explicitly if no current runs |
| 5 | profile_data silently skips missing CSVs | Confirmed, medium | Fail before any report write |
| 6 | Four-decimal profile rounds NIO's 2/46405 crossed pairs to zero | Confirmed, medium | Eight decimal places for fractional diagnostics |
| 7 | Paper omits inner-block row subsampling | Confirmed, medium | Document 100k regression/150k classification caps and temporal separation |
| 8 | XGBoost search described without coordinate-search order | Confirmed, medium | Document six candidates and fixed classifier depth/weight |
| 9 | Quote-pair filtering/carry-forward omitted from paper | Confirmed, medium | Document positive, noncrossed pair requirement and within-session fill |
| 10 | S9 uses equally spaced positions for numeric parameters | Confirmed, medium | Actual numeric x values; log/symlog where appropriate |
| 11 | Core publication figures lack generating scripts | Confirmed, medium | Page-7 comparison now has a script; workflow remains an archived illustration |
| 12 | requirements unpinned | Confirmed reproducibility limitation | Record local environment; original training environment cannot be inferred from hashes |
| 13 | July coverage uneven | Already partly disclosed; low priority | Existing holdout documentation records 8–21 days per asset |
| 14 | Full-window reported values wrong | Rejected | Saved table supports 0.450 and 0.384 |
| 15 | 222 fits / depth-2 count / median trees wrong | Rejected | Saved JSON supports 222, 115 and 116 respectively |

Items 1–10 are the prioritized corrections. Page-7 plot is an additional requested change: plot positive SSE ratio = 1-R² on a logarithmic axis, with a separate magnified ΔR² panel. No log of zero or negative R² is taken.

## Local execution

All 17 course CSVs were extracted locally; raw data remain ignored. Baseline `profile_data.py` and `build_dataset.py` reproduced the checked-in profiles with no diff. Baseline and revised suites each passed 180 tests (29 warnings). The corrected cache path is rebuilt from raw data. July scoring was not repeated. Published model tables remain the archived generation, not newly fitted model results.

The original Overleaf source remains outside the repository in `../overleaf-review-original`. The revised source is in `reports/overleaf`; its exact changes can be compared against that backup. Missing independent-refit evidence is not proof that those experiments never happened.

## Independent second review and acceptance

The second reviewer verified three additional defects in the proposed patch: malformed JSON manifests could raise TypeError, checksum verification and parquet parsing reopened the file separately, and the Markdown report still described the replaced figure. All three were accepted and fixed: validate manifest type, decode the same verified bytes, and synchronize Markdown figure/narrative. Also strengthened publication handling: require all planned runs before touching outputs, clear the version stamp while building, and restore the previous generation on failure. The earlier reset-removal-only proposal was superseded.

Final local suite: 189 tests passed, 29 existing convergence/runtime warnings. New tests cover four cache corruption cases, failed cache writes, missing raw inputs, dependency identity changes, no-run preservation, and rollback after a failed publication build. Local pdfLaTeX/BibTeX compilation succeeds with 17 pages and no undefined-reference/overfull warnings. S9 was regenerated from explicitly archived sweep CSVs, preserving the historical result generation. The cache rebuild again reproduces DATASET_PROFILE.md exactly.

Commands (repository root, Python 3.11 virtual environment):

```sh
.venv/bin/python scripts/profile_data.py
.venv/bin/python scripts/build_dataset.py
DYLD_FALLBACK_LIBRARY_PATH=/Users/xxxwbwxxx/anaconda3/lib .venv/bin/python -m pytest -q
DYLD_FALLBACK_LIBRARY_PATH=/Users/xxxwbwxxx/anaconda3/lib .venv/bin/python scripts/plot_paper_comparison.py
```

On other macOS installations, install libomp or set the loader path to the local runtime; the path above records this machine only. Model predictions were not refitted, and the final July attempt was not rerun. Code/library cache identities intentionally change; existing model summaries are identified as archived results rather than relabelled as new runs.

## Online synchronization

Overleaf recompiled successfully after upload. The six changed TeX sections and three changed figure files were downloaded again and matched the local files byte-for-byte. Figure 2 now appears on PDF page 8 because pagination changed. PR: https://github.com/TeyeHanC/intraday-vol-forecast/pull/4.
