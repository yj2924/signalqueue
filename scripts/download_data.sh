#!/usr/bin/env bash
# Download the CFPB Consumer Complaint Database narrative archive exports into data/raw/.
#
# Source (public domain, U.S. government work):
#   https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/
#
# Default: exports 3-21 (May 2021 - August 2026, about 1.1 GB zipped).
#   bash scripts/download_data.sh                 # download to data/raw
#   EXPORTS="1 2 3" bash scripts/download_data.sh # choose exports
#   S3_URI=s3://YOUR-BUCKET/cfpb/raw/ bash scripts/download_data.sh   # also copy to S3
set -euo pipefail

BASE="https://files.consumerfinance.gov/f/documents"
DEST="${DEST:-data/raw}"
EXPORTS="${EXPORTS:-3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21}"

declare -A FILES=(
  [1]="CCDB_Export_1_December_2011_through_April_2018.zip"
  [2]="CCDB_Export_2_May_2018_through_April_2021.zip"
  [3]="CCDB_Export_3_May_2021_through_October_2022.zip"
  [4]="CCDB_Export_4_November_2022_through_August_2023.zip"
  [5]="CCDB_Export_5_September_2023_through_March_2024.zip"
  [6]="CCDB_Export_6_April_2024_through_July_2024.zip"
  [7]="CCDB_Export_7_August_2024_through_October_2024.zip"
  [8]="CCDB_Export_8_November_2024_through_December_2024.zip"
  [9]="CCDB_Export_9_January_2025_through_February_2025.zip"
  [10]="CCDB_Export_10_March_2025_through_April_2025.zip"
  [11]="CCDB_Export_11_May_2025_through_June_2025.zip"
  [12]="CCDB_Export_12_July_2025_through_August_2025.zip"
  [13]="CCDB_Export_13_September_2025_through_October_2025.zip"
  [14]="CCDB_Export_14_November_2025_through_December_2025.zip"
  [15]="CCDB_Export_15_January_2026_through_February_2026.zip"
  [16]="CCDB_Export_16_March_2026.zip"
  [17]="CCDB_Export_17_April_2026.zip"
  [18]="CCDB_Export_18_May_2026.zip"
  [19]="CCDB_Export_19_June_2026.zip"
  [20]="CCDB_Export_20_July_2026.zip"
  [21]="CCDB_Export_21_August_2026.zip"
)

mkdir -p "$DEST"
for n in $EXPORTS; do
  f="${FILES[$n]}"
  if [[ -s "$DEST/$f" ]]; then
    echo "already present: $f"
    continue
  fi
  echo "downloading $f"
  curl -fL --retry 3 -o "$DEST/$f.part" "$BASE/$f"
  mv "$DEST/$f.part" "$DEST/$f"
done
ls -lh "$DEST"

if [[ -n "${S3_URI:-}" ]]; then
  echo "copying to $S3_URI"
  aws s3 cp "$DEST" "$S3_URI" --recursive --exclude "*" --include "CCDB_Export_*.zip"
  aws s3 ls "$S3_URI" --human-readable --summarize
fi
