# Paleoclimate biomarker literature search

Interactive companion to *Recovering cited sources for lake-sediment leaf-wax records with semantic and keyword search* by Keith F. O’Connor.

| Notebook | What you can explore |
| --- | --- |
| leaf_wax_retrieval.ipynb | Search 77 publications associated with eight lakes. Compare technical and everyday wording, three embedding models and three local vector databases. Inspect the Chichancanab isotope measurements. |
| compare_searches.ipynb | Compare semantic, keyword and hybrid rankings for an individual query. Change reading depth or inspect the Crossref, GDGT and BHP comparisons. |
| [validation.ipynb](validation.ipynb) | Test matched abstract availability, compare encoders and inspect the separate leaf-wax collection. |

## Run the notebooks

Use Python 3.12 with SQLite extension loading enabled. From the repository root, run

    python -m pip install -r requirements.txt
    python -m jupyterlab

Open a notebook and run all cells. The notebooks run the published examples offline after installation. Entering a new free-text question or choosing to re-encode passages downloads the pinned model on first use. To replay the ranking comparison with standard Python alone, run `python replay.py --depth 3`.

The notebooks, their shared data and their Python helpers match the journal’s Online Resource 1. The file `data/study.sqlite` contains study records and rankings; `data/arrays.npz` contains the numerical arrays. The full source acquisition and verification scripts accompany Online Resource 1. Online Resource 2 contains Tables S1–S6 and Figs. S1–S9.

Run `python validation/rank.py --check` to verify the revised comparisons offline. Add `--out new_results` for readable citations, selections and ranks. In the separate bibliography, the top three included a cited source for 28 of 72 outside titles with BGE and 27 with BM25.

## Abstracts and scientific-document retrieval

Open `validation.ipynb` to compare the original and supplemented records for the same citing titles. The four methods are BGE, BM25, their hybrid and SPECTER2. Among 72 outside citing titles, supplying 12 missing abstracts changed top-three recovery from 28 to 37, 27 to 39, 23 to 37 and 32 to 32, respectively. The individual titles can change even when totals agree. Run `python validation/followup.py --check --out new_followup_results` to verify every candidate ranking and export CSVs. Tables S5–S6 summarize the experiments.
