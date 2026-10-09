#!/usr/bin/env python3
"""Pre-release check for double-anonymous review. Run from the repository root before every push:

  python tools/check_anonymity.py --terms "Surname1" "Surname2" "university" "cluster-name" "github-username"

Scans every file (text and binary, including PDF/PNG metadata) for the given terms and for generic leaks
(e-mail addresses, home directories, cluster node names, git remotes), lists files over 50 MB, and exits 1 on any hit.
Terms are matched case-insensitively as whole words, so item ids such as B00113ESI0 do not trigger short terms.
"""
import argparse
import os
import re
import sys

GENERIC = {
    "e-mail address": rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.(?:edu|com|org|net|ac\.[a-z]{2}|[a-z]{2})\b",
    "home directory": rb"(?:/home/|/Users/|/scratch/|/project/|C:\\\\Users\\\\)[A-Za-z0-9._-]+",
    "SLURM node/account": rb"#SBATCH\s+--(?:nodelist|account|mail-user)",
    "git remote": rb"github\.com[:/][A-Za-z0-9-]+/",
}
ALLOW = [rb"github\.com[:/]enoche/", rb"github\.com[:/]danielemalitesta/", rb"github\.com[:/]prosysscience/",
         rb"noreply@"]
SKIP_DIRS = {".git", "__pycache__", "MMRec"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--terms", nargs="*", default=[], help="names, institution, lab, cluster, usernames to forbid")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()
    pats = {f"term '{t}'": rb"(?i)(?<![A-Za-z0-9])" + re.escape(t.encode()) + rb"(?![A-Za-z0-9])" for t in args.terms}
    pats.update(GENERIC)
    hits, big, total, nfiles = [], [], 0, 0
    for d, dirs, files in os.walk(args.root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            p = os.path.join(d, f)
            size = os.path.getsize(p)
            total += size
            nfiles += 1
            if size > 50 * 2**20:
                big.append((p, size))
            if p.endswith(os.path.join("tools", "check_anonymity.py")):
                continue
            data = open(p, "rb").read()
            for name, pat in pats.items():
                for m in re.finditer(pat, data):
                    if any(re.match(a, m.group(0)) for a in ALLOW):
                        continue
                    line = data[:m.start()].count(b"\n") + 1
                    hits.append(f"{p}:{line}: {name}: {m.group(0)[:80].decode(errors='replace')}")
    print(f"{nfiles} files, {total / 2**20:.1f} MB")
    for p, s in big:
        print(f"LARGE FILE (>50 MB): {p} ({s / 2**20:.0f} MB)")
    for h in hits:
        print("HIT", h)
    if not args.terms:
        print("WARNING: no --terms given; only generic patterns were checked")
    print("PASSED" if not hits and not big else "FAILED")
    sys.exit(1 if hits or big else 0)


if __name__ == "__main__":
    main()
