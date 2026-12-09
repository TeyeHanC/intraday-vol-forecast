# Consolidated follow-up, 2026-12-09

Five confirmed issues from the repository/report review are fixed together.

| Issue | Resolution | Evidence |
| --- | --- | --- |
| Verification could succeed despite changed or missing model-table evidence | Strict mode now fails table mismatches, duplicate/missing configurations, and missing predictions against an independent 120-run design; report mode explicitly withholds certification | 17 verifier tests, including simultaneous deletion of a table row and its prediction file |
| Markdown and Overleaf omitted different methodological qualifications | Three shared passages cover monthly classification diagnostics, repeat-fit variability and reproducibility; S11 is included in Overleaf | Generated-fragment drift check and downloaded Overleaf source comparison |
| Builds could retain an outdated Figure 2 | Both report builders and the run-all pipeline refresh Figure 2 from saved tables; archived S11 is copied unchanged | Both PDF builds succeeded |
| Relative evidence links broke in the exported Markdown PDF | Pandoc link filter resolves repository documents to GitHub URLs while preserving local images | Link tests and all 65 external PDF links checked |
| Seed repeats required editing scratch code | Isolated development-only CLI records seeds, configuration, provenance and aligned scoring rows | Four runner tests and dry-run plan; no full seed study claimed |

## Validation

- Full suite: 305 passed (29 warnings).
- Markdown PDF: 14 pages. LaTeX/Overleaf PDF: 18 pages; added passages and S11 visually inspected.
- All six uploaded TeX files and S11 match the repository byte-for-byte after downloading the Overleaf source archive.
- Independent raw-data baseline and slice checks pass in report mode. The local checkout lacks all 120 E1 prediction files, so committed model tables remain explicitly **UNVERIFIED**, not certified.
- Seed-runner isolation and seed forwarding are tested with lightweight fixtures. Historical scratch repeats have not been retrospectively reproduced or upgraded to confidence intervals.
- No new final-July experiment was run. S11 remains archived descriptive evidence.

This closes the five scoped follow-ups; it does not mark the wider F32 team review complete.
