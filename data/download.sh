#!/usr/bin/env bash
# Download both datasets with the Kaggle CLI (pip install kaggle).
# Needs a Kaggle account that has accepted the IEEE-CIS competition rules.
set -euo pipefail
cd "$(dirname "$0")"

for f in train_transaction train_identity; do
  kaggle competitions download -c ieee-fraud-detection -f "$f.csv" -p .
  if [ -f "$f.csv.zip" ]; then unzip -oq "$f.csv.zip"; fi
done
mv train_transaction.csv tt.csv
mv train_identity.csv ti.csv

kaggle datasets download -d ealaxi/paysim1 -p . --unzip
mv PS_20174392719_1491204439457_log.csv ps.csv
