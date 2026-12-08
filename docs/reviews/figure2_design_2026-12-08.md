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
