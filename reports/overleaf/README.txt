Canonical LaTeX report mirrored to the existing Overleaf project.
Root document: main.tex. Tested locally with pdfLaTeX + BibTeX.
Build: pdflatex main.tex; bibtex main; pdflatex main.tex; pdflatex main.tex

From repository root, regenerate Figure 2 and S8/S9 from archived tables:
  python scripts/plot_paper_comparison.py
This re-renders saved results; it does not refit models or score July.
Other figures are archived illustrations/results from the downloaded source.
