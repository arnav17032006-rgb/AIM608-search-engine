#!/usr/bin/env bash
# Downloads the public SNAP datasets used by the notebook into data/ (about 40 MB compressed).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/wikispeedia data/raw
curl -L -o data/wikispeedia/paths.tar.gz https://snap.stanford.edu/data/wikispeedia/wikispeedia_paths-and-graph.tar.gz
curl -L -o data/wikispeedia/articles.tar.gz https://snap.stanford.edu/data/wikispeedia/wikispeedia_articles_plaintext.tar.gz
tar -xzf data/wikispeedia/paths.tar.gz -C data/wikispeedia
tar -xzf data/wikispeedia/articles.tar.gz -C data/wikispeedia
rm data/wikispeedia/paths.tar.gz data/wikispeedia/articles.tar.gz
curl -L -o data/raw/web-Stanford.txt.gz https://snap.stanford.edu/data/web-Stanford.txt.gz
echo "Done: data/wikispeedia/{wikispeedia_paths-and-graph,plaintext_articles} and data/raw/web-Stanford.txt.gz"
