# IEEE Access manuscript (working draft)

Entry point: `main.tex` (set as Main document on Overleaf).

## Source structure

```text
IEEE_Access/
├── main.tex
├── sections/
│   ├── abstract.tex
│   ├── keywords.tex
│   ├── introduction.tex
│   ├── related_work.tex
│   ├── proposed_method.tex
│   ├── proposed_method/
│   │   ├── problem_formulation.tex
│   │   ├── backbone.tex
│   │   ├── continuous_recognition.tex
│   │   └── scope_complexity.tex
│   ├── experiments_results.tex
│   ├── conclusion.tex
│   └── references.tex
├── Figures/              # Manuscript figures and editable Draw.io sources
├── template/             # Official IEEE Access class and companion resources
└── main.pdf
```

Edit the corresponding section file; `main.tex` retains the preamble, title/author metadata and `\input` links. Compile only `main.tex`. All manuscript figure PDFs and Draw.io sources remain in `Figures/` (capital F); the template's logo and other class assets stay in `template/`. References remain an inline `thebibliography` in `sections/references.tex` (no BibTeX needed).

## Overleaf

Use the [official IEEE Access template](https://www.overleaf.com/latex/templates/ieee-access-latex-template/cdxrhtbjgszv). Upload `main.tex`, the entire `sections/` directory and `Figures/` preserving the directory names. Keep the official template class and its companion resources in the project root as provided by the official template (do not substitute IEEEtran or upload only main.tex). Select `main.tex` as the main document and pdfLaTeX as compiler. When editing a figure, export its corresponding individual Draw.io source to `Figures/Fig1.pdf`, `Fig2.pdf` or `Fig3.pdf` and replace the PDF in Overleaf. Fig4 remains excluded.

## Draft scope

Sections III-A through III-C describe the implemented offline RGB recognition pipeline in the IPN-Hand and CTPGesture P1 notebooks. Section III-D documents scope and computation, not a novel adaptive algorithm. Figure 4 in the HTML is a research concept and is intentionally excluded from the manuscript until implementation and evaluation. Author names, affiliations, DOI, final results, and funding must be completed before submission.

Implementation references: ../KaggleNotebook/VideoMamba_IPN_Hand_P1_Metrics_Keyframes_Python313.ipynb and ../KaggleNotebook/VideoMamba_CTPGesture_P1_Metrics_Keyframes_Python313.ipynb.
