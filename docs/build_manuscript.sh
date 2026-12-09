#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_MD="${SCRIPT_DIR}/manuscript_and_demos.md"
OUT_DOCX="${1:-${SCRIPT_DIR}/manuscript_and_demos.docx}"
OUT_PDF="${2:-${SCRIPT_DIR}/manuscript_and_demos.pdf}"

if ! command -v pandoc >/dev/null 2>&1; then
  echo "Error: pandoc is required to build manuscript exports." >&2
  exit 1
fi

echo "Building ${OUT_DOCX} from ${SRC_MD}..."
(
  cd "${SCRIPT_DIR}"
  pandoc "${SRC_MD}" \
    -f markdown+tex_math_dollars+pipe_tables+implicit_figures \
    -t docx \
    --toc \
    --toc-depth=3 \
    --resource-path="${SCRIPT_DIR}:${REPO_ROOT}" \
    -o "${OUT_DOCX}"
)
echo "Done -> ${OUT_DOCX} (gitignored; version only docs/manuscript_and_demos.md)"

if command -v xelatex >/dev/null 2>&1; then
  TMP_HDR="$(mktemp --suffix=.tex)"
  trap 'rm -f "${TMP_HDR}"' EXIT
  cat > "${TMP_HDR}" <<'EOF'
\usepackage{float}
\usepackage{booktabs}
\usepackage{longtable}
\let\origfigure\figure
\let\endorigfigure\endfigure
\renewenvironment{figure}[1][H]{\origfigure[H]}{\endorigfigure}
\setlength{\parskip}{0.45em}
EOF
  echo "Building ${OUT_PDF} from ${SRC_MD} (xelatex)..."
  (
    cd "${SCRIPT_DIR}"
    pandoc "${SRC_MD}" \
      -f markdown+tex_math_dollars+pipe_tables+implicit_figures \
      --pdf-engine=xelatex \
      --toc \
      --toc-depth=3 \
      -H "${TMP_HDR}" \
      -V mainfont="DejaVu Sans" \
      -V sansfont="DejaVu Sans" \
      -V monofont="DejaVu Sans" \
      -V fontsize=10pt \
      -V geometry:margin=0.8in \
      --resource-path="${SCRIPT_DIR}:${REPO_ROOT}" \
      -o "${OUT_PDF}"
  )
  echo "Done -> ${OUT_PDF} (gitignored; version only docs/manuscript_and_demos.md)"
elif command -v libreoffice >/dev/null 2>&1; then
  echo "xelatex not found; converting ${OUT_DOCX} to PDF via LibreOffice..."
  libreoffice --headless --convert-to pdf --outdir "$(dirname "${OUT_PDF}")" "${OUT_DOCX}"
  echo "Done -> ${OUT_PDF}"
else
  echo "Warning: neither xelatex nor libreoffice found; skipped PDF export." >&2
fi
