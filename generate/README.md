# External resources for feature generation

`feature/feature_generate_code/feature_generate_nc.py` resolves CHECKMOL, PUBCHEM and
RING features by shelling out to two third-party executables and matching against the
MOL files in this directory. It looks for all four under `--base-generate-path`, which
defaults to `../generate` relative to the script, i.e. this directory.

| Resource | Expected path | Provided here |
| --- | --- | --- |
| PUBCHEM substructure keys, 168 queries | `generate/PCFP_168/*.mol` | yes, 168 files |
| Rings-in-drugs ring systems, 147 queries | `generate/RD_147/*.mol` | yes, 147 files |
| `checkmol` executable | `generate/checkmol` | no, see below |
| `matchmol` executable | `generate/matchmol` | no, see below |

The script counts the MOL files before it starts and refuses to run if either directory
holds the wrong number, so a partial copy fails immediately rather than producing a
silently truncated feature matrix.

## checkmol and matchmol

Both are from Norbert Haider's open-source Pascal implementation, described in

> Haider, N. Functionality pattern matching as an efficient complementary
> structure/reaction search tool: an open-source approach. *Molecules* **2010**, 15,
> 5079–5092. DOI 10.3390/molecules15085079.

Source and prebuilt binaries: https://homepage.univie.ac.at/norbert.haider/cheminf/cmmm.html

They are not redistributed here: they are separately licensed third-party binaries, and
a binary committed to this repository would be unverifiable. Build or download them for
your platform, make them executable, and place them beside this file as `checkmol` and
`matchmol` (`checkmol.exe` and `matchmol.exe` on Windows, with the paths adjusted).

`checkmol` is called as `checkmol -p <molfile>`; `matchmol` as
`matchmol <query.mol> <target.mol>`. Any build that honours those two invocations works.
