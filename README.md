# When Does Conversational Context Help Emotion Recognition?

**A hardness-stratified study of adaptive context in multimodal ERC.**
Sudipta Bhattacharya (IEM Kolkata), Ayan Kumar Panja (IEM Kolkata), Nabanita Das (MSIT Kolkata), Sandipan Sahu (Amity University Kolkata), Samarjeet Borah (SMIT, Sikkim Manipal University). Manuscript prepared for *IEEE Transactions on Affective Computing* (rev. 5d, Dec 2026).

This repository holds everything needed to reproduce every number in the paper: the Colab notebook, the per-seed result files it wrote, the summary tables, the superseded runs that the paper's decision rule refers to, and the manuscript source.

## What the paper finds

* A label-free **instance-hardness score** `h(t)` (normalised label entropy of the K nearest training-fold neighbours in frozen WavLM-Large + RoBERTa-base embedding space; own utterance, dialogue and speaker excluded) stratifies ERC evaluation without reading any test label.
* **Context is worth +8.4 W-F1 on IEMOCAP and nothing measurable on MELD**, and on IEMOCAP the gain rises with hardness: +4.8 in the easiest quartile, +11.2 in the hardest (seed-level trend +1.9 per quartile, p = 0.003).
* **Attribution controls** (Section V-E): the IEMOCAP gain is discourse, not speaker adaptation or script matching — it is largest for text alone (+13.5), vanishes when the window holds the same speaker's utterances from other dialogues (59.5 vs 58.8 at k=0), is carried more by the interlocutor's turns (64.6) than the speaker's own (62.9), is not reproduced by per-speaker embedding normalisation, and is larger in improvised (+10.2) than scripted (+5.6) dialogues.
* A learned **per-utterance context-length policy does not beat a fixed 8-turn window** (65.5 vs 67.2) and shows **no detectable advantage over random assignment at the same mean context** (65.5 ± 1.7 vs 64.8 ± 2.1; seed-level CI [−3.4, +4.8]). An oracle of sufficient context explains why: ~40 % of utterances need no context, ~40 % are not resolved by any.
* `h` does **not** track inter-annotator disagreement (Spearman ρ = 0.04 on IEMOCAP Session 5).
* Both success criteria fixed before the multimodal runs failed; the paper reports the study as an analysis with controlled negative results.

## Layout

```
notebook/hardness_aware_ERC_final_colab.ipynb   # the complete pipeline (rev. 5d, incl. Section 8a attribution controls); Run all in Colab
scripts/build_notebook.py                        # generates the notebook (single source of truth for the code)
scripts/posthoc_analysis.py                      # per-class F1, confusions, entropy-k k-bar (also Section 11 of the notebook)
scripts/quartile_seed_ci.py                      # seed-level CIs and trend tests for Table V (from the pooled .npz predictions)
scripts/scripted_vs_improvised.py                # IEMOCAP context gain split by scripted / improvised dialogues
results/iemocap/        # per-seed CSVs, IEMOCAP, final protocol (Ses01-04 / Ses05; LOSO)
results/meld/           # per-seed CSVs, MELD (speech + text), incl. the two MELD attribution runs
results/emorynlp/       # per-seed CSVs, EmoryNLP (text only)
results/text_only_pilot/   # 8 Oct 2026 text-only pilot on MELD and EmoryNLP (before IEMOCAP audio; the rule in Sec. IV-D followed it)
results/summary/        # summary_tables_II_IV, paired_bootstrap_CIs, table_III_*, table_VI, kstar_by_quartile_*, attribution_summary, table_V_seed_level, scripted_vs_improvised
results/old_policy_28oct/  # IEMOCAP policy runs with the train/test window mismatch described in Sec. III-F (superseded)
paper/                  # main.tex, references.bib, figures/, make_figures.py, cover_letter.tex, main.pdf
```

**Not in this repository** (size): the `*_pooled.npz` per-utterance prediction files (~45 MB, used by `scripts/quartile_seed_ci.py` and `scripts/scripted_vs_improvised.py`) and the cached embeddings `cache/*.npy` (~4 GB). Both will be deposited with the archived release; the notebook regenerates them.

`results/table_VI.csv` reports `n = 8110` for IEMOCAP: that is the pooled row count (1,622 test utterances x 5 seeds) over which the calibration and selective-prediction columns are computed; the disagreement correlations in the paper are computed once on the 1,622 utterances (Section V-F).

## Reproducing

1. Obtain IEMOCAP (USC licence) and MELD (official release). Place `IEMOCAP_full_release` as a zip at `MyDrive/IEMOCAP/archive.zip` and `MELD.Raw.tar.gz` at `MyDrive/MELD_final/`. EmoryNLP label CSVs are fetched from GitHub automatically.
2. Open `notebook/hardness_aware_ERC_final_colab.ipynb` in Google Colab with a GPU runtime and **Run all**. Embeddings (~1.5 GPU-h) and every experiment (~30 GPU-h on an L4) are cached to `MyDrive/hardness_erc/`; a disconnected session resumes from checkpoints on the next Run all.
3. Section 10 prints the paper's tables in Markdown; Section 11 prints the per-class analysis.
4. `python paper/make_figures.py` regenerates the three figures; `latexmk -pdf paper/main.tex` builds the manuscript.

Seeds {11, 22, 33, 44, 55}; all hyper-parameters are in the `CFG` cell. The decision rule (paper Sec. IV-D) was written into the manuscript on 23 Oct 2026, before any multimodal run; the dated draft is in `paper/history/` (to be exported from the working document).

## Citation

```bibtex
@article{bhattacharya2026context,
  title   = {When Does Conversational Context Help Emotion Recognition? A Hardness-Stratified Study of Adaptive Context in Multimodal {ERC}},
  author  = {Bhattacharya, Sudipta and Panja, Ayan Kumar and Das, Nabanita and Sahu, Sandipan and Borah, Samarjeet},
  journal = {manuscript, IEEE Transactions on Affective Computing},
  year    = {2026}
}
```

## Licence

Code: MIT. Result files, tables and figures: CC BY 4.0. IEMOCAP and MELD are **not** redistributed; obtain them from their owners.
