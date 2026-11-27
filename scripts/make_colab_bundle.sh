#!/bin/sh
# Rebuild colab/cacr_colab_bundle.zip (code + docs + data/wikipedia_revisions.json). Run from the project root.
# If data/ is missing first run: python3 scripts/fetch_wikipedia.py
set -e
rm -f colab/cacr_colab_bundle.zip
find cacr -name '*.py' > /tmp/cacr_bundle_files.txt
echo CONSISTENCY.md >> /tmp/cacr_bundle_files.txt
echo README.md >> /tmp/cacr_bundle_files.txt
echo data/wikipedia_revisions.json >> /tmp/cacr_bundle_files.txt
zip -q colab/cacr_colab_bundle.zip -@ < /tmp/cacr_bundle_files.txt
ls -lh colab/cacr_colab_bundle.zip
