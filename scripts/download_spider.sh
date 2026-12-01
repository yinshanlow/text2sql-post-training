#!/usr/bin/env bash
# Download the official Spider 1.0 dataset (questions + SQLite databases).
# Source: the Google Drive link on https://yale-lily.github.io/spider
# Licence: CC BY-SA 4.0. The data is not redistributed in this repo.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
ZIP=data/raw/spider_data.zip
EXPECTED=00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b
if [ ! -f "$ZIP" ]; then
  curl -L -o "$ZIP" "https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t"
fi
echo "$EXPECTED  $ZIP" | shasum -a 256 -c -
unzip -q -o "$ZIP" -d data/raw
rm -rf data/raw/__MACOSX
echo "Spider ready in data/raw/spider_data"
