# Sperm-Whale-Codas

Exploring the public sperm whale coda dataset from Sharma et al. 2024,
*Contextual and combinatorial structure in sperm whale vocalisations*:
sanity-checking the data, reproducing the paper's four features (rhythm, tempo,
rubato, ornamentation), then trying new experiments on top.

Running log of results: [FINDINGS.md](FINDINGS.md).

## Data and credit

All data and the original analysis code belong to the paper's authors:

> Sharma, P., Gero, S., Payne, R., Gruber, D. F., Rus, D., Torralba, A., Andreas, J. (2024).
> Contextual and combinatorial structure in sperm whale vocalisations.
> *Nature Communications* 15:3617. doi:[10.1038/s41467-024-47221-8](https://doi.org/10.1038/s41467-024-47221-8)

- Data archive: doi:[10.5281/zenodo.10817697](https://doi.org/10.5281/zenodo.10817697)
- Recordings: The Dominica Sperm Whale Project (Shane Gero).
- Code and data repo: [pratyushasharma/sw-combinatoriality](https://github.com/pratyushasharma/sw-combinatoriality)

**The data is not redistributed here.** It lives in the authors' repo, which this
repo includes as a git submodule at `external/sw-combinatoriality` (pinned to
commit `7228c8e`). Nothing inside the submodule is modified. The upstream repo
has no license file, so cite the paper and ask the authors before reusing the data.

## Setup

```bash
git clone --recurse-submodules https://github.com/Mallhw/Sperm-Whale-Codas
cd Sperm-Whale-Codas
git checkout exploration
git submodule update --init          # only needed if you cloned without --recurse-submodules

python3.11 -m venv .venv             # 3.11 is what this was built with
source .venv/bin/activate
pip install -r requirements.txt
```

Quick check that the data loads:

```bash
python -m src.load                   # prints the row-level sanity report
```

## Layout

```
src/          analysis code (importable modules, some runnable with python -m)
notebooks/    exploration notebooks, each runs top to bottom
figures/      PNG outputs written by the notebooks
results/      small CSV/JSON result tables written by the notebooks
external/     the authors' repo (submodule, read-only)
FINDINGS.md   what each step showed
```

## Reproduce

Run the three notebooks in order from the repo root. Each one runs top to bottom
and rewrites its own files in `figures/` and `results/`. Random seeds are fixed.

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_overview.ipynb      # ~15 s
jupyter nbconvert --to notebook --execute --inplace notebooks/02_reproduce.ipynb     # ~1.5 min
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3000 notebooks/03_experiments.ipynb   # ~7 min, CPU only
```

Or open them with `jupyter lab` and run all cells.

| notebook | what it does |
|---|---|
| `notebooks/01_overview.ipynb` | load both CSVs, row-level sanity checks, summary stats, paper-vs-public count differences |
| `notebooks/02_reproduce.ipynb` | exchange plots, tempo KDE, rhythm clustering, rubato permutation tests, ornament detection; scoreboard vs the paper |
| `notebooks/03_experiments.ipynb` | next-coda prediction (n-grams, GRU), who's talking, turn-taking; every result with a shuffled control |

| module | what is in it |
|---|---|
| `src/load.py` | loaders, sanity report, catalogue-to-dialogue label join |
| `src/features.py` | rhythm, tempo, rubato and ornament functions; the authors' exact rubato procedure |
| `src/tokens.py` | coda tokens and per-REC sequences, plus the two shuffle controls |
| `src/nextcoda.py` | backoff n-gram models and the GRU |
| `src/experiments.py` | cross-validation runners for the Step 3 experiments |

Notes:

- Train/test splits are never made at the coda level. Dialogue experiments hold
  out whole tag deployments; catalogue experiments hold out whole recording days.
- `02_reproduce.ipynb` loads three small pickles from the submodule
  (`ornaments.p`, `rhythms.p`, `mean_codas.p`) to compare with the authors'
  labels. They contain only integers and numpy arrays.
- Results can differ in the last digit across library versions. This was run
  with Python 3.11, numpy 2.4, pandas 3.1, scikit-learn 1.9, torch 2.15.

## Earlier notebooks

`sperm_whale_codas.ipynb` and `dataset_tour.ipynb` at the repo root are the
first-pass exploration from before this branch. They download the CSVs into
`data/` (git-ignored) instead of using the submodule and are kept unchanged.
