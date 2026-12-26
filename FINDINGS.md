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
