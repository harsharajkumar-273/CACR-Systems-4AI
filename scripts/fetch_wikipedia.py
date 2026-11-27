"""Fetch recent revision history (lead + first section) of a set of Wikipedia articles via the public
MediaWiki API into data/wikipedia_revisions.json. Polite: sequential, small sleeps, generic User-Agent.

    python3 scripts/fetch_wikipedia.py [--revs 25] [--out data/wikipedia_revisions.json]
"""
import argparse
import json
import time
import os
import urllib.error
import urllib.parse
import urllib.request

TITLES = [
    "Oracle Corporation", "OpenAI", "ChatGPT", "Anthropic", "Nvidia", "Tesla, Inc.", "SpaceX", "Bitcoin",
    "Ethereum", "Artificial intelligence", "Large language model", "Python (programming language)",
    "Rust (programming language)", "Linux", "Apple Inc.", "Microsoft", "Google", "Meta Platforms",
    "Amazon (company)", "Vanderbilt University", "Nashville, Tennessee", "Climate change", "Mars",
    "James Webb Space Telescope", "Quantum computing", "Transformer (deep learning architecture)",
    "PostgreSQL", "MySQL", "Kubernetes", "Docker (software)", "GitHub", "Wikipedia", "Elon Musk",
    "Formula One", "National Basketball Association", "Premier League", "Olympic Games", "Inflation",
    "Federal Reserve", "European Union", "United Nations", "NATO", "OpenStreetMap", "Machine learning",
    "Cloud computing", "Cryptocurrency", "Semiconductor", "Intel", "Advanced Micro Devices", "TikTok",
]
API = "https://en.wikipedia.org/w/api.php"
UA = "cacr-research-prototype/0.1 (course project; polite sequential fetch)"


def fetch(title, section, n):
    q = {"action": "query", "prop": "revisions", "titles": title, "rvlimit": str(n),
         "rvprop": "ids|timestamp|content", "rvslots": "main", "rvsection": str(section),
         "format": "json", "formatversion": "2", "redirects": "1"}
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(q), headers={"User-Agent": UA})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            wait = int(e.headers.get("Retry-After", "0") or 0) or 30 * (attempt + 1)
            print(f"  rate limited, sleeping {wait}s")
            time.sleep(wait)
    page = d["query"]["pages"][0]
    return {rv["revid"]: (rv["timestamp"], rv["slots"]["main"].get("content", "")) for rv in page.get("revisions", [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revs", type=int, default=25)
    ap.add_argument("--out", default="data/wikipedia_revisions.json")
    a = ap.parse_args()
    out, total_bytes = {}, 0
    if os.path.exists(a.out):  # resumable
        with open(a.out) as f:
            out = json.load(f)
    for title in TITLES:
        if title in out:
            continue
        try:
            parts = []
            for section in (0, 1):
                parts.append(fetch(title, section, a.revs))
                time.sleep(1.5)
        except Exception as e:  # skip articles that fail
            print(f"skip {title}: {e}")
            continue
        revs = []
        for revid, (ts, lead) in parts[0].items():
            sec1 = parts[1].get(revid, ("", ""))[1]
            text = (lead + "\n\n" + sec1).strip()
            revs.append({"revid": revid, "ts": ts, "text": text})
            total_bytes += len(text)
        revs.sort(key=lambda r: r["ts"])
        out[title] = revs
        print(f"{title}: {len(revs)} revisions", flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f)
    print(f"\n{len(out)} articles, {sum(len(v) for v in out.values())} revisions, {sum(len(r["text"]) for v in out.values() for r in v)/1e6:.1f} MB text -> {a.out}")


if __name__ == "__main__":
    main()
