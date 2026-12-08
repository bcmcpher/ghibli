# GHIBLI Slide Deck Source

Source-controlled presentation deck following the **4-Act Discovery Narrative** (stress-testing `qc-studio` → multi-site wall → harmonization & recoverable signal → dual-index `Q_abs`/`Q_rel_pct` payoff).

> Generated `.pptx` and `.pdf` binaries are intentionally gitignored (`*.pptx`, `*.pdf` in `.gitignore`). Edit [`ghibli_overview.md`](ghibli_overview.md) and rebuild locally.

## Build PowerPoint (`.pptx`)

```bash
bash slides/build_slides.sh
# Optional custom output path:
bash slides/build_slides.sh /tmp/ghibli_overview.pptx
```

## Optional PDF Export (via LibreOffice)

```bash
libreoffice --headless --convert-to pdf slides/ghibli_overview.pptx --outdir slides/
```
