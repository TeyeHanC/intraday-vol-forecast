# Figure 2 redesign

The previous version was numerically valid but visually weak: oversized vertical panels, redundant precision, code-style pipeline labels, and no view of monthly variation.

Research consulted:
- Rougier, Droettboom & Bourne (2014), *Ten Simple Rules for Better Figures*: identify the message, remove distracting details, adapt to the publication context. https://pmc.ncbi.nlm.nih.gov/articles/PMC4161295/
- Midway (2020), *Principles of Effective Data Visualization*: choose graphics for the comparison, use consistent visual encoding, and preserve traceability. https://pmc.ncbi.nlm.nih.gov/articles/PMC7733875/
- Nature Biomedical Engineering (2017), *Show the dots in plots*: show underlying observations where appropriate rather than only summaries. https://www.nature.com/articles/s41551-017-0079

Applied design: a compact 7.25 by 3.65 inch horizontal pair, horizon rows aligned across panels, restrained color encoding, ordinary decimal ticks on the log error-ratio axis, and monthly paired difference bars beside the all-fold result. Full derivations belong in the caption; implementation identifiers do not appear in the graphic.

Panel b compares each month's XGBoost to the SAME linear configuration selected by aggregate performance for that horizon. It does not choose the best linear model separately each month. The pooled difference is taken from e1_summary.csv, not an unweighted average of the monthly differences. Grey bars are individual monthly results, not uncertainty intervals. The additional monthly detail uses existing e1_by_fold.csv; no model was fitted and July was not rescored.

Output is vector PDF with embedded TrueType fonts plus a 240 dpi PNG. Inspected both the graphic and the compiled paper at its intended width. Caption and Markdown were updated together.

User feedback favored bars over points. Final panel a therefore uses interval bars anchored at error ratio 1 on a logarithmic axis (not ordinary zero-based bars). Panel b uses conventional signed bars anchored at zero. The caption and axis label explain the interval geometry; longer left-panel bars represent smaller error ratios.

Independent review confirmed correct bar geometry, aggregate values (+0.105, +0.103, +0.918 R² percentage points), monthly values and axis limits. A regression test confirms the fixed monthly comparator and that the pooled difference is not replaced by a monthly average. Changed Figure 2 to a top float so it shares a page with the following discussion instead of occupying a mostly empty float page. Local pdfLaTeX/BibTeX compilation passes without undefined references or overfull boxes.

Overleaf compiled successfully; both modified files were downloaded and matched the repository byte-for-byte. PR #6.


## Revision: show the incremental model difference

Plan: inspect comparable forecasting papers, verify the shared scoring population, replace panel a, validate numerical transformation and paper layout, then synchronize Overleaf and merge the plotting change.

The log interval bars still primarily showed the common gain over persistence. The revised panel a uses zero-based signed bars of MSE skill against pooled Ridge with identifiers: 100 * (MSE_Ridge - MSE_model) / MSE_Ridge. This equals 100 * (R2_model - R2_Ridge) / (1 - R2_Ridge) on the common sample and baseline. It is an MSE percentage reduction, not an RMSE reduction or an R2 percentage-point difference. Lasso and XGBoost use the same pipeline. A shared linear scale, zero reference, and direct percentage labels make the comparison explicit; no broken axes or independent panel scales are used. Panel b retains its different, explicitly named best-linear comparator and R2 units. Persistence-relative results remain in the surrounding text and tables.

Comparable papers examined:
- Couairon et al., *ArchesWeatherGen*, Science Advances (2026), Figure 2: relative RMSE skill against HRES over lead times. Adopt the reference-relative error framing, using MSE to remain consistent with this report's squared-error comparison. https://www.science.org/doi/10.1126/sciadv.adx2372
- Ansari et al., *Chronos-2* (2025), Figure 2: pairwise model skill comparisons isolate differences that overall benchmark scores can obscure. Their confidence intervals are supported by bootstrap analysis; we do not copy intervals because this report has no corresponding dependence-aware analysis. https://www.ecb.europa.eu/press/conferences/shared/pdf/20260323_forecasting/Guerron_paper.pdf#page=9

XGBoost relative MSE reductions are 1.35435%, 0.65717%, and 2.99170%; Lasso reductions are -0.02939%, -0.40139%, and -1.07900%. These are descriptive archived validation results, not refits or new July evaluations.

Validation: four focused tests passed; pdfLaTeX compiled 17 pages without undefined references or overfull boxes.

Overleaf recompiled successfully; downloaded source matches both updated local files byte-for-byte. PR #7.

## Panel b readability

Expanded the figure to label March, April, May, June, and Overall individually. Each horizon names its fixed linear comparator. Signed values and direction labels identify which model performs better; Overall means pooled validation rows, not an average of monthly scores. Calculations and reference selection are unchanged.

PR #8: four focused tests passed; local and Overleaf compilation succeeded. Inspected the 17-page paper layout.

## Simplified aggregate panel

User feedback found the monthly panel too dense. Panel b now shows only three pooled-validation differences, one per horizon, on a common zero-based linear scale. Removed monthly bars, repeated headings, and direction annotations. Monthly data remain in the linked fold-level table. Caption retains comparator definitions and the descriptive-only qualification. Calculations are unchanged.
