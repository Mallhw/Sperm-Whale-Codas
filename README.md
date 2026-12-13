# Sperm-Whale-Codas

Replicating Project CETI's sperm whale coda results, starting with
Sharma et al. 2024, *Contextual and combinatorial structure in sperm whale vocalisations*
(Nature Communications 15:3617, doi:10.1038/s41467-024-47221-8).

## Run it
```bash
pip install -r requirements.txt
jupyter notebook sperm_whale_codas.ipynb
```
The notebook downloads the authors' public CSVs (pinned commit of
[pratyushasharma/sw-combinatoriality](https://github.com/pratyushasharma/sw-combinatoriality)) into `data/` on first run.
The data isn't copied into this repo because the source repo has no license.

## What's in the notebook
1. Load and clean the 8,719 Dominica codas (EC1 + EC2 clans)
2. Click-train plots of the common coda types
3. **Rhythm** clustering (paper: 18 rhythm types)
4. **Tempo** modes within a rhythm
5. **Rubato**: neighbouring codas vs. random codas (simplified test)
6. **Ornamentation**: a crude extra-click detector (unverified)
7. Ideas to try next

See also `dataset_tour.ipynb`: a plot-by-plot tour of every column, the conversations file, and why rhythm clustering finds 28 types instead of 18.
