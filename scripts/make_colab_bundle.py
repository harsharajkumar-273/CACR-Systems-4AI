"""Cross-platform equivalent of make_colab_bundle.sh (no `zip` binary needed).
Builds colab/cacr_colab_bundle.zip from cacr/*.py, CONSISTENCY.md, README.md, data/wikipedia_revisions.json.
Run from the project root: python scripts/make_colab_bundle.py
"""
import os
import sys
import zipfile

OUT = "colab/cacr_colab_bundle.zip"
files = sorted(
    os.path.join("cacr", f) for f in os.listdir("cacr") if f.endswith(".py")
) + ["CONSISTENCY.md", "README.md", "data/wikipedia_revisions.json"]

missing = [f for f in files if not os.path.exists(f)]
if missing:
    sys.exit(f"missing: {missing} (run python scripts/fetch_wikipedia.py first)")

if os.path.exists(OUT):
    os.remove(OUT)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, f.replace(os.sep, "/"))
print(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB, {len(files)} files")
