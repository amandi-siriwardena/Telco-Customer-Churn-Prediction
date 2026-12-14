#!/usr/bin/env bash
# Build report/CM2604_Coursework_Report.docx from report.md + the code appendix (needs pandoc).
set -e
cd "$(dirname "$0")/.."
${PYTHON:-python} scripts/build_appendix.py
cd report
pandoc report.md appendix_source_code.md --resource-path=.:.. --toc --toc-depth=2 \
  --highlight-style=tango -o CM2604_Coursework_Report.docx
echo "Wrote report/CM2604_Coursework_Report.docx"
