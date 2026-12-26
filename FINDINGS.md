# Findings

Running log. Each step lists what was checked, the numbers, and where they live.
Data: Sharma et al. 2024 (Nature Communications 15:3617), read from the
`external/sw-combinatoriality` submodule.

## Step 1: load and sanity-check

Notebook: `notebooks/01_overview.ipynb`. Code: `src/load.py`. Tables: `results/01_*`. Figures: `figures/01_*`.

### The data is clean

| check | catalogue (8,719 rows) | dialogues (3,840 rows) |
|---|---|---|
| missing cells | 0 | 0 |
| `nClicks - 1` ≠ number of nonzero ICIs | 3 (all NOISE labels) | 0 |
| Duration off from ICI sum by > 5 ms | 1 (9.6 ms) | 1 (6.95 s, one bad ICI in `sw119b001_1020`) |
| exact duplicate rows | 3 | 0 |
| one-click rows with Duration 0 | 9 | 8 |
| codas longer than 2 s | 21 (all NOISE labels) | 2 |
| click count range | 1 to 10 | 1 to 29 |

Other things found:

- **Mixed date formats.** 6,797 rows use `DD/MM/YYYY`, 1,922 rows (2014-2016) use `DD-MM-YYYY`. Both are day-first. The loader normalises them.
- `codaNUM2018` runs to 8,878, so 159 catalogue rows were removed before release.
- 153 dialogue rows (4.0%) have 11 to 29 clicks. The paper excludes codas over 10 clicks, and so do the later steps here.

### Who and what is in it

- Catalogue: 7,770 EC1 codas and 949 EC2. Two years (2010, 2015) hold 64% of rows. 13 family units. Whale identified for 34.6% of rows (35 IDs).
- 35 `CodaType` labels = 25 real types + 10 `n-NOISE` placeholders (600 rows). `1+1+3` and `5R1` together are 58% of the catalogue.
- Dialogues: 219 `REC` values, but they are **bouts**. They collapse to 48 audio files and **22 tag deployments**. Median 8 codas per REC; 57 RECs have fewer than 5. One tag (`sw061b`) holds 33% of all dialogue codas.
- Gaps: the same whale repeats about every 4.3 s (median onset to onset). When the speaker changes, the median gap is 1.5 s, and 40.6% of those replies start before the previous coda ends. Overall overlap rate 25.1%.

### The dialogue file is a time-ordered slice of the catalogue

Tag names encode day of year (`sw061b` = day 61). Matching on day of year + click count + ICIs links **3,628 of 3,840 dialogue codas (94.5%; 98.4% of those with ≤ 10 clicks)** to a catalogue row. Consequences:

- Dialogue codas get an expert `CodaType`, a family `Unit` and a year (2014-2016). All are clan EC1.
- `Whale == 1` is always the tagged, identified whale. All other whale numbers are unidentified and restart in each tag. A global speaker ID has to be `tag + Whale` (85 speakers).
- Because bouts from one tag share whales and day, **Step 3 groups train/test splits by tag**, which is stricter than grouping by REC.

### Paper vs public file counts

- **3,948 vs 3,840 dialogue codas.** The authors' own notebooks load 3,840 rows, so the released analysis used this file. No filter on the public data produces a difference of 108. Best explanation: 3,948 was counted on an earlier or fuller internal table (the paper mentions tags through 2018; the public file stops at 2016). Not verifiable from the files.
- **21 vs 35 coda types.** 10 labels are NOISE placeholders, leaving 25 real types (24 in EC1, 22 in the dialogues). "21" is the number of Caribbean coda types from earlier literature, quoted as background; the public catalogue uses a later labelling that splits some types by tempo (`5R1/5R2/5R3` and others). Merging tempo suffixes gives 20, so nothing lands exactly on 21.
- The paper calls the 8,719 codas EC-1 recordings, but 949 public rows are EC2. The authors' tempo and rhythm notebooks filter to EC1 first.

## Step 2: reproducing the paper's four features

Notebook: `notebooks/02_reproduce.ipynb`. Code: `src/features.py`. Scoreboard: `results/02_reproduction_scoreboard.csv`. Figures: `figures/02_*`.

Three of the authors' pickles (`ornaments.p`, `rhythms.p`, `mean_codas.p`) are loaded for comparison only, after checking with `pickletools` that they contain just integers and numpy arrays.

| feature | paper | ours | verdict |
|---|---|---|---|
| Tempo: modes | 0.33, 0.51, 0.80, 1.02, 1.26 s | identical (same 7,737 EC1 codas, same boundaries) | **exact** |
| Tempo: "five" types | 5 | 5 only for KDE bandwidth 0.03 to 0.04 s; 9 at 0.02, 3 at 0.06 | matches, bandwidth-dependent |
| Rhythm: dialogue labels | `rhythms.p` | 100% identical via nearest of the authors' 18 centres | **exact** |
| Rhythm: 18 types from clustering | 18, taken from prior work | KMeans forced to 18: ARI 0.60 vs paper classes. GMM+BIC finds 23: ARI 0.52. Click count alone: 0.49 | **not recovered** |
| Rubato: adjacent vs random | 0.05 vs 0.08 s, p = 0.0001 | 0.0538022 (identical to authors' notebook) vs 0.078, p = 0.0001 | **exact** |
| Rubato: Spearman across triples | r = 0.57 | 0.569 | **exact**, but see below |
| Ornament: prevalence | 4% (151 flags) | 136 (3.5%) with the group rule; 277 (7.2%) with the literal nearest rule | close |
| Ornament: start of call sequence | odds ratio 2.00, p = 0.0006 | 2.00, p = 0.0006 with authors' flags; 2.04, p = 0.0006 with ours | **exact** |
| Ornament: end of call sequence | odds ratio 1.71, p = 0.008 | 1.72, p = 0.009 with authors' flags; 1.60, p = 0.026 with ours | exact / weaker |

### What matched

- **Tempo** reproduces to the digit.
- **Rubato** reproduces to ten decimal places with the authors' procedure.
- **Ornament position** reproduces exactly with the authors' flags, and our own detector gives the same answer.

### What did not match, or needs a caveat

1. **Rhythm is an input, not a result.** The 18 rhythm classes come from earlier expert typing. Clustering standardized ICIs does not rediscover them: most of the agreement comes from click count, and the 5-click codas (75% of the data) are where it breaks, because `5R1` sits between "regular" and `1+1+3` after normalising.
2. **Rubato is real but smaller than the headline.** The paper draws random partners from all recordings. Drawing them from the same whale in the same bout (only the order is random) gives 0.026 s observed vs 0.044 s, p = 0.0001. Against the paper-style pool it is 0.026 vs 0.076 s. So more than half of the gap is "same whale, same bout" and the rest is true coda-to-coda drift.
3. **The Spearman r = 0.57 is mostly built in.** The code correlates (c − a) with (b − a), which share the term a. Shuffled durations give 0.49. The whales add about 0.08. A version without the shared term, (b − a) vs (c − b), gives −0.17 observed vs −0.37 shuffled, which confirms smooth drift without the artefact.
4. **A bug in the authors' rubato code:** the ornament adjustment reads the ICI column one past the last real gap (always 0), so nothing is subtracted. Fixing it changes 0.0538 to 0.0502, slightly strengthening their result.
5. **Pair counts differ:** 2,647 pairs vs the paper's n = 2,593; 2,571 triples vs 2,588. Same file and code, so the paper's counts likely come from a slightly different table.
6. **The ornament rule in the Results text over-flags.** "One more click than the nearest neighbour" marks 277 codas (46% precision against the authors' flags) and shows no position effect (odds ratio 0.98). The Table 1 wording, "in a group of shorter codas" (one more click than the longest same-whale coda within ±10 s), gives 136 codas with 84% precision and 75% recall. The authors' exact list cannot be regenerated from the paper.
7. **The position effect is partly a sequence-length effect.** Ornamented codas sit in shorter call sequences (median 5 codas vs 7), where more codas count as "first" or "last". Shuffling flags inside each sequence gives an expected odds ratio of 1.2 to 1.3, not 1. Against that baseline the start effect holds (p = 0.002 with the authors' flags, 0.011 with ours); the end effect is borderline (p = 0.029) or absent (p = 0.16).
8. Ornamented codas are mostly 6-click: a `1+1+3` plus one click. The expert catalogue labels those same codas `6i` or `6-NOISE`.
