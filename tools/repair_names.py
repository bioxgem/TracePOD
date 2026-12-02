#!/usr/bin/env python
"""Repair '?' damage in compound name columns.

The name columns carry literal '?' characters where a non-ASCII character was
lost in a lossy encode. The '?' are not all the same thing, so a single
find-and-replace would corrupt the data. Four cases occur in these datasets:

  stoichiometry   `zirconium salt (1:?)`        '?' is LITERAL CAS notation for
                                                 unspecified stoichiometry. Keep.
  prime           `N,N,N?,N?-Tetrakis(...)`     lost U+2032 PRIME -> "'"
  kappa           `phosphorodithioato-?S,?S'`   lost U+03BA KAPPA (donor-atom
                                                 locant) -> ".kappa."
  soft hyphen     `1,?2-?Pentanediol`           lost U+00AD SOFT HYPHEN, an
                                                 invisible line-break hint with
                                                 no chemical meaning -> delete

Primes are written as ASCII "'" and kappa as ".kappa." to match the conventions
already used in these same columns (204 names use "4,4'-"; 18 use ".alpha.").
Staying ASCII also keeps the column immune to the encoding damage that produced
the '?' in the first place.

Names damaged beyond reconstruction are reported, never guessed. For those, and
to verify everything else, re-fetch PREFERRED_NAME from EPA DSSTox by DTXSID.

    python tools/repair_names.py                    # dry run: show every change
    python tools/repair_names.py --review out.csv   # write a reviewable diff
    python tools/repair_names.py --apply            # rewrite the files in place
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Names supplied by hand, keyed by CASRN, for rows whose name lost its content
# entirely and so cannot be repaired by rule.
#
# There is exactly one, and its repair is already written into the deposited
# files, so this table is the record that the name was supplied rather than
# recovered. It is kept here, rather than in a data file of its own, because it
# is provenance for a repair that has already happened.
#
# Cross-checked against canonical_smiles: 2 Cu, 2 Li, 2 Na, 2 azo, 4 sulfonate.
OVERRIDES = {
    "126637-70-5": {
        "name": (
            "Cuprate(4-), [μ-[[3,3′-[[3,3′-di(hydroxy-κO)"
            "[1,1′-biphenyl]-4,4′-diyl]bis(2,1-diazenediyl-κN1)]"
            "bis[5-amino-4-(hydroxy-κO)-2,7-naphthalenedisulfonato]](8-)]]di-, "
            "lithium sodium (1:2:2)"
        ),
        "source": "CAS index name",
    },
}

# CAS index nomenclature writes Greek letters and primes in ASCII. These
# columns already use that convention (".alpha.", "4,4'-"), so follow it: the
# data files stay pure ASCII and cannot be damaged by a lossy encode again.
CAS_ASCII = {
    "′": "'",       # PRIME
    "″": "''",      # DOUBLE PRIME
    "’": "'",       # RIGHT SINGLE QUOTATION MARK
    "µ": ".mu.",    # MICRO SIGN
    "μ": ".mu.",    # GREEK SMALL LETTER MU
    "κ": ".kappa.",
    "α": ".alpha.",
    "β": ".beta.",
    "γ": ".gamma.",
    "δ": ".delta.",
    "ε": ".epsilon.",
    "η": ".eta.",
    "λ": ".lambda.",
    "π": ".pi.",
    "σ": ".sigma.",
    "ω": ".omega.",
    "ζ": ".zeta.",
    "θ": ".theta.",
    "ν": ".nu.",
    "ξ": ".xi.",
    "ρ": ".rho.",
    "τ": ".tau.",
    "υ": ".upsilon.",
    "φ": ".phi.",
    "χ": ".chi.",
    "ψ": ".psi.",
    "±": "+/-",
    "°": " deg",
    "·": ".",
    "→": "->",
    # Typographic dashes. CAS uses them where a plain hyphen is meant; they are
    # the characters that the CP950 mis-decode destroyed in the market set.
    "‐": "-",       # HYPHEN (U+2010), not HYPHEN-MINUS
    "‑": "-",       # NON-BREAKING HYPHEN
    "‒": "-",       # FIGURE DASH
    "–": "-",       # EN DASH
    "—": "-",       # EM DASH
    "―": "-",       # HORIZONTAL BAR
    "−": "-",       # MINUS SIGN
    "­": "",        # SOFT HYPHEN: invisible, carries no meaning
    "​": "",        # ZERO WIDTH SPACE
    " ": " ",       # NO-BREAK SPACE
}


def to_cas_ascii(name: str) -> str:
    """Rewrite a Unicode chemical name in CAS ASCII conventions."""
    for char, replacement in CAS_ASCII.items():
        name = name.replace(char, replacement)
    return name


# (path, name column) pairs to repair.
#
# dataset/marketed_126034.csv is deliberately NOT here, and must not be added.
# Its names are damaged too -- 1,199 of them -- but by a mis-DECODE rather
# than the lossy encode these rules undo: UTF-8 bytes read as Windows code
# page 950. There, "?" does not stand for one lost character, and the
# character after the lost one is eaten as well, so "N,N'-Bis[...]" reads
# "N,N??Bis[...]". The SOFT_HYPHEN rule below would read that as two soft
# hyphens and delete them, giving "N,NBis[...]" -- it would damage those names
# rather than repair them. That file is handled by its own tool, which
# reverses the mis-decode instead of substituting characters:
#
#     python tools/repair_mojibake_names.py
TARGETS = [
    ("dataset/BS_1844.csv", "name"),
    ("dataset/EX_4754.csv", "name"),
    ("dataset/drugbank_2166_info.csv", "Name"),
    ("feature/bs_1844_old.csv", "name"),
    ("feature/ex_4754_old.csv", "name"),
]

# `(1:?)`, `(1:?:?)` -- literal CAS notation. Masked before anything else runs.
STOICHIOMETRY = re.compile(r"\((\d+(?::[?\d]+)+)\)")
MASK = "\x00STOICH\x00"

# Lost PRIME: a prime marks a locant, so it follows a capital element symbol
# (N,N,N'-) or a digit (2'-, 6'-). It never follows a lowercase substituent
# name -- "propyl?-1" is a soft hyphen, not "propyl'-1".
PRIME = re.compile(r"(?<=[A-Z0-9])\?(?=[,\-\]\)])")

# Lost KAPPA: labels the donor atom in coordination nomenclature, so it is
# always immediately followed by a capital donor-atom symbol.
KAPPA = re.compile(r"\?(?=[NOSP](?![a-z]))")

# Anything still left between structural punctuation was a soft hyphen.
SOFT_HYPHEN = re.compile(r"\?")

# Names that lost their actual content; string surgery cannot recover these.
UNRECOVERABLE = re.compile(r"<c\d+>|>\?<")


def repair(name: str) -> tuple[str, list[str], bool]:
    """Return (repaired name, list of rules applied, unrecoverable flag)."""
    if UNRECOVERABLE.search(name):
        return name, [], True

    applied: list[str] = []
    stash: list[str] = []

    def _mask(m: re.Match) -> str:
        stash.append(m.group(0))
        return MASK

    out = STOICHIOMETRY.sub(_mask, name)
    if stash:
        applied.append(f"kept {len(stash)} stoichiometry marker(s)")

    out, n = PRIME.subn("'", out)
    if n:
        applied.append(f"{n} prime")
    out, n = KAPPA.subn(".kappa.", out)
    if n:
        applied.append(f"{n} kappa")
    out, n = SOFT_HYPHEN.subn("", out)
    if n:
        applied.append(f"{n} soft hyphen")

    for original in stash:
        out = out.replace(MASK, original, 1)

    return out, applied, False


# The damaged names contain bytes that a non-UTF-8 console cannot encode, so
# printing a repair would crash the tool on a default Windows terminal before
# it could report anything. Force UTF-8 on the streams we print to.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--apply", action="store_true", help="rewrite files (a .bak is kept)"
    )
    parser.add_argument("--review", metavar="CSV", help="write a diff for review")
    args = parser.parse_args()

    review_rows: list[dict] = []
    unrecoverable: list[dict] = []
    total = 0
    overrides = OVERRIDES
    if overrides:
        print(f"{len(overrides)} manual name override(s) loaded\n")

    for rel, col in TARGETS:
        path = REPO_ROOT / rel
        if not path.is_file():
            print(f"skip (missing): {rel}", file=sys.stderr)
            continue

        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            if col not in fieldnames:
                print(f"skip (no {col!r} column): {rel}", file=sys.stderr)
                continue
            rows = list(reader)

        changed = 0
        for line, row in enumerate(rows, start=2):
            before = row.get(col) or ""
            override = overrides.get((row.get("casrn") or "").strip())
            if override:
                after = to_cas_ascii(override["name"])
                applied = [f"override ({override.get('source', 'manual')})"]
                dead = False
            elif "?" not in before:
                continue
            else:
                after, applied, dead = repair(before)
            record = {
                "file": rel,
                "line": line,
                "dtxsid": row.get("dtxsid") or row.get("DrugBank_ID") or "",
                "casrn": row.get("casrn") or "",
                "before": before,
                "after": after,
                "rules": "; ".join(applied),
            }
            if dead:
                unrecoverable.append(record)
                continue
            if after != before:
                row[col] = after
                changed += 1
                review_rows.append(record)

        total += changed
        print(f"{rel}: {changed} name(s) repaired")

        if args.apply and changed:
            shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
            # LF endings and no BOM: csv.writer defaults to CRLF, and these
            # files already carry the CRLF + BOM signature of having been
            # written by a spreadsheet. Do not re-introduce it.
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=fieldnames, lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(rows)

    print()
    for record in review_rows:
        print(f"{record['file']}:{record['line']}  [{record['rules']}]")
        print(f"   -  {record['before']}")
        print(f"   +  {record['after']}")

    if unrecoverable:
        print(f"\n{len(unrecoverable)} name(s) cannot be repaired from the string:")
        for record in unrecoverable:
            print(f"   {record['file']}:{record['line']}  dtxsid={record['dtxsid']}")
            print(f"      {record['before'][:100]}")
        print("   Re-fetch PREFERRED_NAME from EPA DSSTox by DTXSID.")

    if args.review:
        out = Path(args.review)
        with out.open("w", newline="", encoding="utf-8") as handle:
            cols = ["file", "line", "dtxsid", "casrn", "rules", "before", "after"]
            writer = csv.DictWriter(handle, fieldnames=cols)
            writer.writeheader()
            writer.writerows(review_rows + unrecoverable)
        print(f"\nreview file written: {out}")

    if not args.apply:
        print("\nDry run. Nothing was written. Re-run with --apply to rewrite.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
