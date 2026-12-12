# A Hybrid Recommendation System for Short-Form Video Personalization

DATASCI 507 final project. The project compares popularity, collaborative filtering (implicit ALS), content-based, and hybrid recommenders on the **VK-LSVD** short-video dataset ([deepvk/VK-LSVD](https://huggingface.co/datasets/deepvk/VK-LSVD), subset `ur0.01_ir0.01`). It also tests what **watch time** adds beyond likes.

## Research questions
1. Does adding watch time (and other engagement signals) to likes improve recommendations? → `05_signal_comparison.py`
2. Does a hybrid of collaborative and content-based filtering beat either one alone? → `06_hybrid_comparison.py`
3. How does performance vary with how much history a user or video has? → `08_history_analysis.py`

## Repository layout
```
src/reelrec/
  config.py          paths, split definition, signals, hyperparameters (edit settings here)
  io_utils.py        parquet/json helpers, logging, timers
  data.py            raw loading, embedding filtering, chronological splits
  features.py        watch ratio, training signals, relevance labels
  evaluation.py      top-K ranking, NDCG/Recall/Precision, coverage, diversity, bootstrap CIs
  pipeline.py        shared experiment steps
  plotting.py        IEEE-column-width figures
  models/
    popularity.py    non-personalized baselines
    als.py           implicit-feedback ALS (Hu et al., 2008), vectorized conjugate gradient
    content.py       embedding-profile cosine model
    hybrid.py        alpha * CF + (1 - alpha) * content
scripts/
  00_make_toy_data.py         synthetic data in the same format (offline smoke test)
  01_download_data.py         fetch subset + metadata from Hugging Face
  02_prepare_data.py          clean, join duration, watch ratio, data-quality table
  03_eda.py                   exploratory figures
  04_popularity_baseline.py   Experiment 0: popularity baselines
  05_signal_comparison.py     Experiment 1: likes vs likes + watch time (same ALS model)
  06_hybrid_comparison.py     Experiment 2: popularity vs CF vs content vs hybrid
  07_report_figures.py        rebuild the report figures from results/tables
  08_history_analysis.py      Experiment 3: performance by user and video history length
report/                       IEEE-format report (main.tex + figures/), compile in Overleaf
tests/                        metric, ALS-solver, and end-to-end smoke tests
results/                      tables/ and figures/ (committed), per_user/ (ignored)
```

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce
Run the scripts from the repository root, in order:
```bash
python scripts/01_download_data.py --skip-embeddings   # ~180 MB; add embeddings later (2.4 GB)
python scripts/02_prepare_data.py                      # optional: --n-users 10000
python scripts/03_eda.py
python scripts/04_popularity_baseline.py
python scripts/05_signal_comparison.py --tune          # tunes ALS alpha per signal on validation

python scripts/01_download_data.py                     # now fetch the embeddings
python scripts/02_prepare_data.py                      # re-run to keep only subset embeddings
python scripts/06_hybrid_comparison.py
python scripts/08_history_analysis.py                  # run after 06 (uses its tuned alpha)

# Ablation: rank every video ever seen instead of only videos still in circulation
python scripts/04_popularity_baseline.py --all-candidates
python scripts/05_signal_comparison.py --all-candidates   # no --tune here: reuses tuned params
python scripts/06_hybrid_comparison.py --all-candidates
```
Then build the report figures with `python scripts/07_report_figures.py` and compile `report/main.tex` (IEEEtran) in Overleaf.

Ablation outputs carry the suffix `_all_candidates`, so they never overwrite the main results.
To check everything works without downloading the real data (about 1 minute):
```bash
python -m pytest -q
```

## Experimental design
- **Split:** the dataset's global temporal split: train = weeks 0–24, validation = week 25, test = week 26. Hyperparameters (ALS alpha, hybrid alpha) are chosen on validation. The final models are refit on train + validation and scored once on test.
- **Candidates:** videos still in circulation, meaning viewed at least once in the last week of history (`CANDIDATE_RECENT_WEEKS`). The same filter applies to every model. Videos a user already watched are removed from both their candidates and their ground truth. Relevant videos outside the candidate set stay in the ground truth (they count as misses), and `eval_set_stats.csv` reports how many there are, along with relevant interactions on cold videos that have no history at all.
- **Relevance labels (identical for every model):**
  - `explicit`: like, share, or bookmark, with no dislike (primary)
  - `engaged`: explicit, or the video was watched to the end
- **Training signals** (`config.SIGNAL_VARIANTS`): `likes`, `watch` (watch ratio ≥ 0.5, capped at 1), `likes_watch`, and `all_signals`. A dislike always zeroes a pair.
- **Baseline and fallback:** recent popularity (most positively engaged videos in the last week of history). Users with no training signal under a variant get this ranking. `personalized_share` reports how many users were actually personalized.
- **User groups:** the signal comparison is also broken down into users who liked something in their history and users who never did. This separates watch time adding *information* from watch time adding *reach*.
- **Metrics:** NDCG@10 (primary), Recall@10, Precision@10, HitRate@10, catalog coverage, and intra-list diversity (embedding cosine). Each comes with 95% bootstrap CIs and paired bootstrap tests for model differences.

## Use of generative AI
Claude helped write and debug the code. All code was reviewed and tested. All reported numbers come from running these scripts on the real data.

## References
- Y. Hu, Y. Koren, and C. Volinsky, "Collaborative filtering for implicit feedback datasets," *ICDM*, 2008.
- A. Poslavsky, A. D'yakonov, Y. Dorn, and A. Zimovnov, "VK-LSVD: A large-scale industrial dataset for short-video recommendation," *Proc. ACM Web Conf.*, 2026.
