#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_MD="${SCRIPT_DIR}/ghibli_overview.md"
OUT_PPTX="${1:-${SCRIPT_DIR}/ghibli_overview.pptx}"

if ! command -v pandoc >/dev/null 2>&1; then
  echo "Error: pandoc is required to build PowerPoint slides." >&2
  exit 1
fi

echo "Building ${OUT_PPTX} from ${SRC_MD}..."
(
  cd "${SCRIPT_DIR}"
  pandoc "${SRC_MD}" \
    -t pptx \
    --slide-level=1 \
    --resource-path="${SCRIPT_DIR}:${REPO_ROOT}" \
    -o "${OUT_PPTX}"
)
echo "Done -> ${OUT_PPTX} (gitignored; version only slides/ghibli_overview.md)"
