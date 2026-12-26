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

## Step 3: new experiments

Notebook: `notebooks/03_experiments.ipynb`. Code: `src/tokens.py`, `src/nextcoda.py`, `src/experiments.py`. Tables: `results/03*`. Figures: `figures/03*`.

**Splits.** Never by coda. Dialogue experiments hold out whole **tag deployments** (22 tags, 5 folds), which is stricter than holding out RECs because bouts from one tag share whales and day. Catalogue experiments hold out whole **recording days**. Seeds fixed at 0.

**Tokens.** rhythm (nearest of the authors' 18 centres) | tempo (5 bins, paper's boundaries) | ornament (our group rule). 105 distinct tokens appear, 29 of them once. The top token (`1+1+3` at the slowest tempo) is 34% of codas and the top five are 70%. Unigram entropy is 3.8 bits.

### a) Next-coda prediction

3,621 predicted codas (every coda after the first in its REC), all on held-out tags.

| model | accuracy | perplexity | accuracy, order shuffled | accuracy, speakers shuffled |
|---|---|---|---|---|
| most frequent / unigram | 34.3% | 16.8 | 34.2% | |
| copy previous coda | 50.3% | | 41.1% | |
| bigram | 52.5% | 10.8 | 43.3% | |
| trigram | 56.4% | 10.7 | 44.0% | |
| GRU | 56.3% | 8.1 | 48.1% | |
| copy this whale's own previous coda | **66.2%** | | 48.0% | 51.5% |
| bigram + speaker | 62.2% | 14.0 | 46.9% | 52.8% |
| trigram + speaker | 61.8% | 15.6 | 46.4% | 53.7% |
| GRU + speaker | 56.3% | 8.0 | 48.6% | 56.0% |

- **Sequence structure is real but about half of the apparent gain is not order.** Trigram beats the most-frequent baseline by 22 points. With codas shuffled inside each REC it still beats it by 10. Those 10 points are bout composition (a bout keeps reusing a few types); the other 12 are true order.
- **Knowing who spoke helps, and this is the best new result.** "The whale repeats its own last coda" gets 66.2%, against 50.3% for "repeat the previous coda": **+15.9 points, 95% interval +10.2 to +19.8** (resampling whole tags). **Control:** with speaker labels shuffled inside each REC it falls to 51.5%. The bigram model gains +9.7 points from speaker context (interval +6.8 to +11.5) and +0.2 with shuffled speakers. Whales mostly continue their own sequence, not the conversation's.
- **The GRU does not beat a trigram on accuracy** (difference −0.1 points, interval spans zero). It does give better probabilities (perplexity 8.1 vs 10.7). It gets nothing from speaker inputs.
- The speaker count models improve accuracy but have **worse perplexity** than the plain n-grams: sparse contexts and over-confident backoff.
- Accuracy varies a lot across folds (standard deviation 0.13 to 0.15), so only the paired comparisons should be trusted for model ranking.
- Grouping by REC instead of tag leaves accuracy unchanged but makes perplexity look about 15% better (trigram 9.2 vs 10.7).

### b) Who's talking

**b1. Same whale or different whale, within a bout.** 21,122 pairs of codas (same REC, same click count, within 30 s; 50.7% same-whale). Chance is AUC 0.5.

| features | AUC, held-out tags | AUC, whale labels shuffled |
|---|---|---|
| tempo only | 0.71 | 0.50 |
| rhythm only | 0.67 | 0.46 |
| tempo + rhythm + ornament | 0.74 | 0.50 |
| timing only | 0.58 | 0.45 |
| everything | 0.77 | 0.50 |

Whales in a bout are distinguishable by how they produce codas, well above chance. But the signal fades with time: AUC 0.84 for codas under 5 s apart, 0.79 at 5 to 10 s, 0.72 at 10 to 20 s, 0.66 at 20 to 30 s. Part of it is rubato-style short-term continuity, and part is a more stable per-whale signature.

**b2. Clan and family unit from one catalogue coda** (rhythm and tempo only; held-out recording days).

| task | balanced accuracy | chance | labels permuted by day |
|---|---|---|---|
| clan (EC1 vs EC2) | 0.93 | 0.50 | 0.50 |
| unit (9 EC1 units) | 0.27 | 0.11 | 0.09 (max 0.11) |
| unit, `1+1+3` codas only | 0.12 | 0.11 | 0.08 (max 0.10) |

Clan is easy, but clans are defined by coda repertoire, so this is close to circular (and only 6 recording days are EC2). Unit is weakly identifiable, and **almost all of that comes from which coda types a unit uses**: inside the single most common type the signal is barely above chance, and plain accuracy (21%) is below always guessing the largest unit (25%).

**b3. The same tagged whale on a different deployment.** 4 whales, 10 tags, 522 codas, leave-one-tag-out. Balanced accuracy 0.46 against chance 0.25; labels permuted across tags give 0.13 on average (97.5th percentile 0.28), p = 0.01. Suggestive of individual signatures that persist across days, but small, and two of the four whales share a family unit while the others do not, so some of this is family dialect.

### c) Turn-taking

**c1. Timing.** Control: each whale's coda train slid by a random offset within the REC (1,000 times).

| measure | observed | random alignment (95% range) |
|---|---|---|
| replies that overlap the previous coda | 40.6% | 24.3% (22.3 to 26.5) |
| replies starting within 1 s | 43.6% | 26.5% (24.3 to 28.7) |
| transitions that change speaker | 61.8% | 54.8% (51.7 to 58.3) |
| median reply latency | 1.49 s | 1.98 s (1.91 to 2.05) |

Whales start codas together far more often than independent calling would produce. The reply latency histogram has a sharp peak under 0.6 s and a second bump near 3.5 to 4 s (the next cycle), with a dip in between that the random alignment does not have. This is chorusing: synchronised, overlapping production, not alternating turns.

**c2. Imitation.** 2,239 replies. Control: swap the reply for another coda by the same replying whale.

| does the reply match the previous coda in... | observed | other coda, same REC | other coda within 60 s | other coda within 20 s |
|---|---|---|---|---|
| rhythm | 55.0% | 52.7% | 54.3% | 54.9% (p = 0.34) |
| tempo | 60.7% | 51.2% | 55.4% | 59.3% (p = 0.008) |
| rhythm + tempo | 40.1% | 33.2% | 36.4% | 39.3% (p = 0.06) |
| duration gap | 0.179 s | 0.227 s | 0.202 s | 0.186 s (p = 0.009) |

- Against the whole-bout control, replies look like copies on every measure. That is mostly **both whales moving through the same material at the same time**: the tighter the time window for the control, the smaller the effect.
- **Rhythm is not copied reply by reply** (no effect inside 20 s). **Tempo and duration are, slightly** (about 1.4 points of tempo match and 7 ms of duration beyond what the replier was already doing).
- Overlapping replies track duration more closely than non-overlapping ones (0.165 s vs 0.189 s gap; both beat their 60 s controls), which agrees with the paper's finding that chorusing whales match rubato.
- For scale: a whale following itself repeats the rhythm 79% of the time and the tempo 84%.

## Step 4: wrap-up

### What reproduced

- Tempo: five modes at 0.33, 0.51, 0.80, 1.02, 1.26 s, exact.
- Rubato: 0.0538 s between adjacent same-whale codas vs 0.078 s for random same-type codas, p = 0.0001; Spearman 0.57. Exact.
- Rhythm labels for the dialogue codas from the authors' 18 centres: 100% identical.
- Ornament position at the start and end of call sequences: exact with the authors' flags, and reproduced with our own detector.

### What did not reproduce, or needs a caveat

- The 18 rhythm types cannot be recovered by clustering (ARI 0.60 at best; click count alone gives 0.49). They are an expert input.
- "Five tempos" holds only for KDE bandwidths of about 0.03 to 0.04 s.
- The paper's row counts (3,948 codas, n = 2,593 pairs) do not match the public file (3,840 and 2,647).
- The Spearman 0.57 starts from a built-in 0.49.
- Against random partners from the same whale in the same bout the rubato gap is 0.018 s (0.026 vs 0.044), about a third of the 0.050 s gap against the paper-style null (0.026 vs 0.076). Still significant.
- The ornament rule in the Results text flags twice as many codas as the authors did and shows no position effect; the Table 1 wording works. The "end of sequence" effect does not survive a within-sequence shuffle with our flags.
- The authors' ornament adjustment in the rubato code is a no-op (off-by-one column).

### Best new result

**A whale's next coda is predicted much better by its own previous coda than by the previous coda in the conversation: 66.2% vs 50.3% accuracy on held-out tag deployments (+15.9 points, 95% interval +10.2 to +19.8).** Control: shuffling which whale said what inside each bout removes the gain (51.5%). A second control, shuffling coda order inside each bout, drops it to 48.0%.

Together with part c this gives one picture: whales in a bout run **parallel, synchronised streams**. They time their codas to each other (41% overlap vs 24% by chance) and nudge tempo toward each other, but each whale's coda *type* follows its own sequence.

### Biggest limitations

1. **No audio.** Everything is built from click times that someone already extracted and assigned to a whale. Click detection errors, missed quiet codas and speaker assignment mistakes cannot be checked, and features outside timing (spectral content, click amplitude) are unavailable. "Overlap" depends entirely on correct speaker assignment.
2. **No behaviour labels.** Nothing says what the whales were doing (diving, socialising, nursing). Any "meaning" of a coda, an ornament or a tempo shift is out of reach, and bout-level drift that looks like imitation could be shared context.
3. **Few independent recordings.** 3,840 codas sound like a lot, but they come from 22 tag deployments on 13 days, one of which holds a third of the data, and all from one clan. Fold-to-fold spread is large. Only the tagged whale is identified; every other speaker is an unidentified number that restarts per tag.
4. Tokens rely on the authors' rhythm centres and our own ornament rule, which agrees with the authors' flags only 84% / 75% (precision / recall).
5. Small-model caveat: the GRU had about 3,000 training codas per fold. Its failure to use speaker identity says little about what a better-designed or better-fed model could do.

### Three ideas for next steps

1. **Per-speaker state model.** Give each whale in a bout its own recurrent state (or simply feed the model that whale's last coda) plus a shared conversation state, and measure how much the *other* whale's codas add beyond the whale's own history. That turns the best result here into a direct test of how much of an exchange is interaction.
2. **Continuous prediction instead of tokens.** Predict the next coda's duration and ICIs as numbers (given the speaker), so rubato and tempo matching are modelled directly and the hand-made tempo bins and rhythm centres drop out. Evaluate with the same tag-grouped folds and the same two shuffles.
3. **Test chorusing as coupled oscillators.** The reply-latency histogram (a spike near 0 s, a dip, a bump at one call period) is what two phase-locking 4-second cycles would produce. Fit each whale's call period and ask whether a whale shifts its phase after hearing another, and whether ornaments or tempo changes predict who drops out or joins. Needs only the timing already in the file; getting the behaviour data the paper mentions (available from the authors on request) would let these events be tied to dives.
