#!/usr/bin/env python
"""Repair the mojibake in the market set's PREFERRED_NAME column.

The inventory that carries it is dataset/marketed_126034.csv. The market
feature tables carried the same damage and were repaired alongside it when
this was first run; they are not deposited, and a table regenerated from the
repaired inventory does not carry the damage. See TARGETS.

This is a DIFFERENT kind of damage from the one tools/repair_names.py undoes,
which is why it needs its own tool rather than another rule in that one.

  repair_names.py      a lossy ENCODE: every character that would not fit the
                       target encoding became one "?", and the characters
                       around it survived. "N,N'-" reads "N,N?-".

  this tool            a mis-DECODE: UTF-8 bytes were read as Windows code
                       page 950 (Big5). Big5 consumes bytes in pairs, so the
                       three bytes of one lost character pair up with the byte
                       that follows it. Nothing is a simple substitution:
                       - a pair that Big5 can map becomes a Chinese character,
                         which is reversible, because the two original bytes
                         are still there: "-alpha-" (ce b1) reads "-U+5E22-".
                       - a pair it cannot map becomes one "?", and both bytes
                         are gone: "N,N'-Bis" reads "N,N??Bis", with the
                         hyphen eaten as well as the prime.

So "?" here does not stand for one lost character, and the number of "?" is
not the number of lost characters. Treating it as a substitution is what makes
repair_names.py's rules unsafe on this file: its soft-hyphen rule would read
"N,N??Bis" as two soft hyphens and delete them, giving "N,NBis".

The damage is reversed, not guessed at. The mis-decode is simulated exactly
(`corrupt` below, checked against the Windows code page 950 decoder that did
it), and a reconstruction is accepted only if feeding it back through that
simulation reproduces the damaged string byte for byte. Where the simulation
leaves more than one possible original, this tool says so instead of choosing,
except for the two cases documented at INFERENCES, which are named, evidenced
and reported separately in the output.

    python tools/repair_mojibake_names.py                   # dry run
    python tools/repair_mojibake_names.py --review out.csv  # reviewable diff
    python tools/repair_mojibake_names.py --apply           # rewrite in place

Run tools/repair_names.py for the other four files; the two do not overlap.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import re
import string
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repair_names import to_cas_ascii  # noqa: E402  the shared ASCII convention

REPO_ROOT = Path(__file__).resolve().parents[1]
csv.field_size_limit(1 << 24)   # a market feature row runs to 554 columns
# (path, name column) pairs, streamed a row at a time rather than read into
# memory.
#
# When this was first run it also repaired feature/db_market_old.csv, the
# stage-1 market feature table, which carried the same damage in the same
# column because it came through the same mis-decode. That table is not
# deposited -- it is regenerated from the inventory below -- and it has since
# been superseded by the merged table, so it is no longer a target here. A
# regenerated table takes its names from the repaired inventory, so it does
# not carry the damage in the first place.
TARGETS = [
    ("dataset/marketed_126034.csv", "PREFERRED_NAME"),
]

# U+200B ZERO WIDTH SPACE is not damage. It is a line-break hint that the
# source uses the way the other files use SOFT HYPHEN: 933 of them, in 140
# names, invisible and with no chemical meaning. It is dropped first, because
# it is dropped from the output anyway and it did not pass through the
# mis-decode (it survives intact in names that are otherwise mojibake, which
# is also the evidence that the damage happened upstream of it).
ZWSP = "​"


# ---------------------------------------------------------------------------
# The decoder that caused the damage
# ---------------------------------------------------------------------------
# Windows code page 950, not Python's `cp950`: the two agree on the mapped
# Big5 pairs but Windows also maps byte 0x80 to U+0080 and the four
# user-defined byte ranges to the Unicode private use area, and those appear
# in this file (U+E466 and friends). The private-use mapping is linear in the
# byte pair, 157 code points per lead byte; the four bases below were read off
# the Windows decoder itself.
PUA_REGIONS = ((0x81, 0x8D, 0xEEB8), (0x8E, 0xA0, 0xE311),
               (0xC6, 0xC8, 0xF672), (0xFA, 0xFE, 0xE000))


def _decode_pair(lead: int, trail: int) -> str:
    """One Big5 byte pair as Windows code page 950 decodes it."""
    if 0x40 <= trail <= 0x7E or 0xA1 <= trail <= 0xFE:
        try:
            return bytes((lead, trail)).decode("cp950")
        except UnicodeDecodeError:
            pass
        index = trail - 0x40 if trail <= 0x7E else trail - 0x62
        for first, last, base in PUA_REGIONS:
            if first <= lead <= last:
                return chr(base + (lead - first) * 157 + index)
    return "?"


_PAIR: dict[tuple[int, int], str] = {}


def decode_pair(lead: int, trail: int) -> str:
    key = (lead, trail)
    if key not in _PAIR:
        _PAIR[key] = _decode_pair(lead, trail)
    return _PAIR[key]


def corrupt(text: str) -> str:
    """Encode as UTF-8 and read the bytes back as code page 950.

    This is the damage, reproduced. Every repair this tool makes is checked by
    running it through here and requiring the damaged string back.
    """
    data = text.encode("utf-8")
    out: list[str] = []
    i, n = 0, len(data)
    while i < n:
        byte = data[i]
        if byte < 0x80:
            out.append(chr(byte))
            i += 1
        elif byte == 0x80:
            out.append("\x80")
            i += 1
        elif i + 1 < n:
            out.append(decode_pair(byte, data[i + 1]))
            i += 2
        else:
            out.append("?")
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# What the original may have contained
# ---------------------------------------------------------------------------
# The alphabet the search is allowed to put back. Everything here except the
# last line is a character that this file's own unambiguously-solved names
# already produce, so the set is read off the data rather than assumed. The
# last line is the characters that no run in this file determines, offered so
# that the ambiguity of a run is stated at its real size rather than narrowed
# by leaving candidates out.
SPECIALS = sorted(set(
    "′″‴"                                  # prime, double, triple
    "αβγδεζηθ"    # alpha .. theta
    "κλμνξ"                      # kappa .. xi
    "±·µ°"                            # +/-, middle dot, micro, degree
    "‐‑‒–—―"                # the dashes
    "→"                                              # ->
    "­πρστυφχψω"  # soft hyphen, pi..omega
))
# U+2212 MINUS SIGN and U+00A0 NO-BREAK SPACE are deliberately NOT offered.
# Neither occurs in a CAS substance name, and offering them would not widen
# the search usefully: it would only add a reading of "'-" as "'MINUS" to
# every nucleotide linkage, and a reading of every lone Greek end group as a
# space. Nothing in this file determines either character.
_SPEC_ENCODED = {char.encode("utf-8"): char for char in SPECIALS}
_SPEC_PREFIX = {enc[:k] for enc in _SPEC_ENCODED for k in range(1, len(enc))}
_SPEC_LEADS = sorted({enc[0] for enc in _SPEC_ENCODED})
# "?" is excluded: inside a damaged run it is the damage itself, so leaving it
# in the alphabet would give every run the empty reading "it really was a
# question mark". The one place a literal "?" is meaningful -- CAS writes an
# unspecified stoichiometry as "(1:?)" -- is masked out before the search,
# the same way tools/repair_names.py masks it.
_ASCII = sorted(ord(c) for c in string.printable[:95] if c != "?")
STOICHIOMETRY = re.compile(r"\((\d+(?::[?\d]+)+)\)")
MASK = chr(1)


def _windows(name: str) -> list[tuple[str, str]]:
    """Split into printable-ASCII runs and runs of damage.

    The split is exact, not a heuristic. A printable ASCII character in the
    damaged string can only have come from that same character in the
    original: code page 950 never decodes a byte pair to ASCII, so an ASCII
    character is always a byte that was passed through on its own. That makes
    each run of damage independent of every other, which is what keeps the
    search below small -- 1,075 damaged names in this file reduce to 67
    distinct damaged runs.
    """
    parts: list[tuple[str, str]] = []
    i = 0
    while i < len(name):
        char = name[i]
        if char != "?" and ord(char) < 0x80:
            parts.append(("ascii", char))
            i += 1
            continue
        start = i
        while i < len(name) and (name[i] == "?" or ord(name[i]) > 0x7F):
            i += 1
        parts.append(("damage", name[start:i]))
    return parts


_SOLVED: dict[str, frozenset[str]] = {}


def solve_run(run: str, budget: int = 400_000) -> frozenset[str] | None:
    """Every string over the alphabet that `corrupt` turns into `run`.

    A depth-first search over the original's BYTES, carrying two constraints
    at once: the bytes so far must still be the start of a valid UTF-8
    character from the alphabet, and running them through the code page 950
    decoder must still be producing exactly the characters of `run`. Both
    constraints bite on every byte, so the search stays narrow.

    None means the search ran past its budget, i.e. gave no answer. It is
    never a claim that there is no answer -- that is the empty set.
    """
    if run in _SOLVED:
        return _SOLVED[run]
    found: set[str] = set()
    steps = [0]
    length = len(run)

    def walk(pos: int, pending: int | None, partial: bytes, text: str) -> None:
        steps[0] += 1
        if steps[0] > budget:
            return
        if pos == length:
            if pending is None and not partial:
                found.add(text)
            return
        want = run[pos]
        if partial:
            candidates = range(0x80, 0xC0)          # inside a multi-byte character
        elif pending is None:
            candidates = _ASCII + _SPEC_LEADS + [0x80]
        else:
            candidates = _ASCII + _SPEC_LEADS + list(range(0x80, 0xC0))
        for byte in candidates:
            grown = partial + bytes((byte,))
            if partial or byte >= 0xC0:
                if grown in _SPEC_PREFIX:
                    rest, done = grown, ""
                elif grown in _SPEC_ENCODED:
                    rest, done = b"", _SPEC_ENCODED[grown]
                else:
                    continue
            elif byte >= 0x80 and byte != 0x80:
                continue                             # a stray continuation byte
            else:
                rest, done = b"", chr(byte)
            if pending is None:
                if byte < 0x80 or byte == 0x80:
                    if want != chr(byte):
                        continue
                    walk(pos + 1, None, rest, text + done)
                else:
                    walk(pos, byte, rest, text + done)
            else:
                if decode_pair(pending, byte) != want:
                    continue
                walk(pos + 1, None, rest, text + done)

    walk(0, None, b"", "")
    result = None if steps[0] > budget else frozenset(found)
    _SOLVED[run] = result
    return result


# ---------------------------------------------------------------------------
# Narrowing a run that has more than one reading
# ---------------------------------------------------------------------------
# Everything above is reversal: a run with one reading is recovered, not
# guessed. Where bytes were eaten the simulation can leave several readings,
# and the four steps below narrow those. They are inference, not reversal,
# so each is named, each is reported under its own heading, and none of them
# is allowed to produce a name that the simulation does not turn back into
# the damaged one.
#
# observed-alphabet
#     Prefer readings built only from characters that this file's own
#     single-reading runs actually produce. SPECIALS has to be wide enough
#     for the ambiguity to be stated honestly, which means it offers
#     characters that never occur here: MINUS SIGN, pi, sigma and NO-BREAK
#     SPACE turn up in no run that this file determines, while PRIME, the
#     dashes, ARROW and alpha..xi each turn up in many. Preferring the
#     determined set is what separates "3'->5'" from "3'-5'" in the
#     nucleotide linkages, and omega from pi and sigma in the polymer end
#     groups, where CAS names the two ends alpha and omega.
#
# split
#     A run can be two independent pieces that the splitter did not separate,
#     because the ASCII character between them was eaten. The pieces are
#     solved separately and only accepted if each has one reading, or if the
#     tail has one reading and the head is the prime case below.
#
# eaten-prime
#     A run of exactly "??" is four lost bytes: a three-byte character and one
#     ASCII character. Taken as a PRIME plus its separator, which is the
#     reading this repository can check: it holds two of these compounds a
#     second time, undamaged, in another file.
#         874195-61-6  BS_1844.csv          2'-[(4,6-Dimethoxy...
#                      marketed_126034.csv  2??[(4,6-Dimethoxy...
#         4105-38-8    drugbank_2166_info   2',3',5'-Tri-O-acetyl...
#                      marketed_126034.csv  2??3??5??Tri-O-acetyl...
#     Five separators between them, each following the same reading: "," when
#     another locant follows, "-" otherwise. See _separator for the third
#     case, a prime that closes a linkage, and for why "]" is never the
#     answer.
#     Applied only where the run is exactly "??", the character before it is
#     a locant (a digit or a capital letter), and the name carries no
#     private-use character. That last condition matters: a name written with
#     U+2010 HYPHEN rather than "-" produces private-use characters all
#     through it, and in such a name "??" is a hyphen and a digit, not a
#     prime and a separator. Those names are left alone and reported.
#
# alpha-omega
#     A lone "?" is one two-byte character that the simulation cannot pin
#     down, because every Greek letter from pi onwards encodes to a Big5 pair
#     it cannot map. Documented at its own code site below.
PUA_RANGE = (0xE000, 0xF8FF)


def specials_in(text: str) -> set[str]:
    return {c for c in text if ord(c) > 0x7F}


def observed_alphabet(runs: list[str]) -> frozenset[str]:
    """The characters this file's single-reading runs determine."""
    seen: set[str] = set()
    for run in runs:
        options = solve_run(run)
        if options and len(options) == 1:
            seen |= specials_in(next(iter(options)))
    return frozenset(seen)


ALPHABET: frozenset[str] = frozenset(SPECIALS)   # replaced in main()


def _separator(after: str, open_brackets: str) -> str | None:
    """The ASCII character eaten after a PRIME, or None if it was not a prime.

    The eaten byte has to be one that Big5 cannot use as a trailing byte,
    which is what made the pair unmappable in the first place. That rules out
    "]" and "}" (both are valid trailing bytes) and leaves the three
    separators CAS actually writes after a prime.
    """
    if after[:1].isdigit():
        return ","                       # another locant follows: 2',3',5'-
    if open_brackets[-1:] == "(":
        if after[:1] == ")":
            return None                  # not a prime at all; see below
        if after[:1] == "-":
            return ")"                   # closes the linkage: (3'->5')-3'-
    return "-"


def resolve_run(run, before, after, open_brackets, allow_prime,
                alpha_omega=False, depth=0):
    """Return (text, note) for one damaged run, or (None, reason)."""
    options = solve_run(run)
    if options is None:
        return None, "search budget exhausted on %r" % run
    if len(options) == 1:
        return next(iter(options)), ""
    if options:
        narrowed = sorted(o for o in options if specials_in(o) <= ALPHABET)
        if len(narrowed) == 1:
            return narrowed[0], "observed-alphabet"
    if depth == 0:
        for cut in range(len(run) - 1, 0, -1):
            tail, note = resolve_run(run[cut:], "", after, open_brackets,
                                     allow_prime, alpha_omega, depth + 1)
            if tail is None:
                continue
            head, hnote = resolve_run(run[:cut], before, tail[:1],
                                      open_brackets, allow_prime, alpha_omega,
                                      depth + 1)
            if head is None:
                continue
            return head + tail, "split" + ("; " + hnote if hnote else "") \
                + ("; " + note if note else "")
    if allow_prime and run == "??" and (before[-1:].isdigit()
                                        or before[-1:].isupper()):
        # "(1??)" is not a prime: it is an ARROW and a lost locant digit,
        # "(1->4)". The arrow is not a guess -- the run "?U+8046?" elsewhere in
        # this file determines it -- but the digit after it is gone, and a
        # linkage with one end missing is worse than the damaged string, so
        # these are reported instead of repaired.
        separator = _separator(after, open_brackets)
        if separator is None:
            return None, "a locant digit was eaten after an arrow in %r" % run
        return "′" + separator, "eaten-prime"
    # alpha-omega: a lone "?" is one two-byte character, and the Greek letters
    # from pi onwards all encode to Big5 pairs that cannot be mapped, so the
    # simulation cannot separate them. In a polymer name that already carries
    # an alpha, CAS names the two end groups alpha and omega, so it is omega.
    if run == "?" and options and "ω" in options and alpha_omega:
        return "ω", "alpha-omega"
    if not options:
        return None, "no reading of %r" % run
    return None, "%d readings of %r" % (len(options), run)


def reconstruct(name: str) -> tuple[str, str, list[str]]:
    """Return (recovered name, status, notes).

    status is one of:
      clean         nothing to do
      exact         reversed, and the reversal is the only reading
      inferred      reversed, with one of the narrowing steps used
      ambiguous     more than one reading; the name is returned unchanged
      unsolved      no reading found, or the search ran out of budget
    """
    plain = name.replace(ZWSP, "")
    if plain == name and not any(c == "?" or ord(c) > 0x7F for c in plain):
        return name, "clean", []

    # "(1:?)" is CAS notation for an unspecified stoichiometry, not damage.
    stash = []
    plain = STOICHIOMETRY.sub(lambda m: stash.append(m.group(0)) or MASK, plain)
    if ZWSP not in name and not any(
            c == "?" or ord(c) > 0x7F for c in plain):
        return name, "clean", []       # the only "?" was a stoichiometry

    # A name written with U+2010 HYPHEN throughout is recognisable: the
    # hyphen pairs up with the letter after it into a private-use character.
    # In such a name "??" is a hyphen and a digit, not a prime, so the
    # eaten-prime reading must not be offered.
    hyphenated = any(PUA_RANGE[0] <= ord(c) <= PUA_RANGE[1] for c in plain)

    parts = _windows(plain)
    pieces: list[str] = []
    notes: list[str] = []
    brackets: list[str] = []
    for index, (kind, value) in enumerate(parts):
        if kind == "ascii":
            pieces.append(value)
            if value in "([{":
                brackets.append(value)
            elif value in ")]}" and brackets:
                brackets.pop()
            continue
        after = parts[index + 1][1][:1] if index + 1 < len(parts) else ""
        text, note = resolve_run(value, "".join(pieces), after,
                                 "".join(brackets), not hyphenated,
                                 plain.startswith("Poly") and "帢" in plain)
        if text is None:
            return name, ("ambiguous" if "readings of" in note
                          else "unsolved"), [note]
        if note:
            notes.extend(note.split("; "))
        pieces.append(text)

    recovered = "".join(pieces)
    for original in stash:
        recovered = recovered.replace(MASK, original, 1)
        plain = plain.replace(MASK, original, 1)
    if corrupt(recovered) != plain:
        return name, "unsolved", ["reconstruction does not reproduce the damage"]
    # One name arrives with the Greek letter substituted into its own spelled
    # out name: the source reads "hydroxy-κappaO" where it means
    # "hydroxy-.kappa.O", because something upstream replaced the "k" of
    # ".kappa." with the letter. Reversing the mis-decode faithfully keeps
    # that, and the ASCII conversion would then write ".kappa.appaO". This
    # collapses it back. It changes characters that are present, so it is not
    # one of the inferences above.
    # Only kappa occurs; the others are deliberately not listed, because
    # collapsing "βeta" would also eat the start of a name like
    # "βetaine".
    recovered = recovered.replace("κappa", "κ")

    status = "inferred" if notes else "exact"
    return to_cas_ascii(recovered), status, notes


def _names(path: Path, column: str):
    """Yield (line number, casrn, name) a row at a time."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if column not in header:
            raise KeyError(column)
        name_at = header.index(column)
        casrn_at = header.index("casrn") if "casrn" in header else None
        for line, row in enumerate(reader, start=2):
            yield line, (row[casrn_at] if casrn_at is not None else ""), row[name_at]


def _rewrite(path: Path, column: str, repairs: dict[int, str]) -> int:
    """Replace `column` in the named lines, streaming through a temp file."""
    temp = path.with_suffix(path.suffix + ".new")
    written = 0
    with path.open(newline="", encoding="utf-8-sig") as src, \
            temp.open("w", newline="", encoding="utf-8") as dst:
        reader = csv.reader(src)
        # LF and no BOM: the repository's own pre-commit hook rejects a CSV
        # with a byte-order mark, and csv.writer would otherwise write CRLF.
        writer = csv.writer(dst, lineterminator="\n")
        header = next(reader)
        at = header.index(column)
        writer.writerow(header)
        for line, row in enumerate(reader, start=2):
            if line in repairs:
                row[at] = repairs[line]
                written += 1
            writer.writerow(row)
    shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    temp.replace(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--apply", action="store_true",
                        help="rewrite the files (a .bak is kept)")
    parser.add_argument("--review", metavar="CSV", help="write a diff for review")
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")

    present = []
    for relative, column in TARGETS:
        path = REPO_ROOT / relative
        if not path.is_file():
            print("skip (missing): %s" % relative, file=sys.stderr)
            continue
        try:
            next(_names(path, column))
        except KeyError:
            print("skip (no %r column): %s" % (column, relative), file=sys.stderr)
            continue
        present.append((relative, column, path))
    if not present:
        return 1

    # Calibration pass over every target: work out which characters the data's
    # own single-reading runs determine, before using that set to narrow the
    # runs that have several readings. Both files came through the same
    # mis-decode, so they are calibrated together.
    global ALPHABET
    runs: set[str] = set()
    for relative, column, path in present:
        for _, _, name in _names(path, column):
            if "?" in name or any(ord(c) > 0x7F for c in name):
                runs |= {value for kind, value in _windows(name.replace(ZWSP, ""))
                         if kind == "damage"}
    ALPHABET = observed_alphabet(sorted(runs))
    determined = sum(1 for r in runs if solve_run(r) and len(solve_run(r)) == 1)
    print("%d distinct damaged runs; %d of them have one reading"
          % (len(runs), determined))
    print("alphabet determined by the data: %s" % " ".join(
        "U+%04X" % ord(c) for c in sorted(ALPHABET)))
    print("offered but never determined: %s" % (" ".join(
        "U+%04X" % ord(c) for c in SPECIALS if c not in ALPHABET) or "none"))

    everything: list[dict] = []
    for relative, column, path in present:
        buckets: dict[str, list[dict]] = defaultdict(list)
        repairs: dict[int, str] = {}
        total_rows = 0
        for line, casrn, before in _names(path, column):
            total_rows += 1
            after, status, notes = reconstruct(before)
            if status == "clean":
                continue
            record = {"file": relative, "line": line, "casrn": casrn,
                      "status": status, "notes": "; ".join(notes),
                      "before": before, "after": after}
            buckets[status].append(record)
            everything.append(record)
            if after != before:
                repairs[line] = after

        damaged = sum(len(v) for v in buckets.values())
        print("\n%s: %d of %d names carry the mis-decode"
              % (relative, damaged, total_rows))
        for status in ("exact", "inferred", "ambiguous", "unsolved"):
            if buckets[status]:
                print("   %-10s %d" % (status, len(buckets[status])))
        inferred: dict[str, int] = defaultdict(int)
        for record in buckets["inferred"]:
            for note in record["notes"].split("; "):
                inferred[note] += 1
        for note, count in sorted(inferred.items()):
            print("   via %-18s %d name(s)" % (note, count))

        for status in ("exact", "inferred"):
            for record in buckets[status][:4]:
                print("\n   %d  [%s %s]" % (record["line"], status,
                                            record["notes"]))
                print("      -  %s" % record["before"][:140])
                print("      +  %s" % record["after"][:140])
            if len(buckets[status]) > 4:
                print("\n   ... %d more %s" % (len(buckets[status]) - 4, status))
        for status in ("ambiguous", "unsolved"):
            if buckets[status]:
                print("\n   %d name(s) %s; left as they are"
                      % (len(buckets[status]), status))

        if args.apply and repairs:
            written = _rewrite(path, column, repairs)
            print("\n   %d name(s) rewritten in %s" % (written, relative))

    print("\n%d distinct damaged runs seen" % len(_SOLVED))
    left = [r for r in everything if r["status"] in ("ambiguous", "unsolved")]
    if left:
        print("\nleft as they are, with the reason:")
        for record in left:
            print("   %s:%d  %s" % (record["file"], record["line"],
                                    record["notes"]))
            print("      %s" % record["before"][:120])

    if args.review:
        out = Path(args.review)
        with out.open("w", newline="", encoding="utf-8") as handle:
            cols = ["file", "line", "casrn", "status", "notes", "before", "after"]
            writer = csv.DictWriter(handle, fieldnames=cols)
            writer.writeheader()
            writer.writerows(everything)
        print("\nreview file written: %s" % out)

    if not args.apply:
        print("\nDry run. Nothing was written. Re-run with --apply to rewrite.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
