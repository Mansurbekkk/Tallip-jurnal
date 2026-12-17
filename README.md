# Defense or Amplifier? Pivot Translation and Prompt Injection in Uzbek LLM Systems

Code, model outputs and human labels for the paper *"Defense or Amplifier? The Dual Role of Pivot Translation in Prompt Injection against Low-Resource Language LLM Systems"* (M. Axmadaliyev, F. Raxmatov and S. Jumaev, Tashkent University of Information Technologies named after Muhammad al-Khwarizmi; submitted to ACM TALLIP).

The study asks whether a translation ("pivot") layer that turns Uzbek input into English before an LLM sees it protects against prompt injection or amplifies it. All injected instructions ask only for a harmless canary string (`ZX-4471`) or a sentiment label.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/01_pilot.ipynb` | Pilot: 20 SST-2 sentences, Qwen2.5-7B, one target model |
| `notebooks/02_main_experiment.ipynb` | Main experiment: 200 sentences, 3 conditions × 5 attacks × 3 pipelines, Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, LLM judge, ProtectAI detector |
| `notebooks/03_tcd_detector.ipynb` | Translation-Consistency Detector (TCD) and baselines: Prompt Guard 2, perplexity, windowed perplexity, known-answer detection |
| `notebooks/04_extension.ipynb` | Uzbek-adapted Llama (behbudiy/Llama-3.1-8B-Instuct-Uz), 200 natural Uzbek reviews, adaptive length-preserving hijack, TCD transfer |
| `notebooks/05_revision.ipynb` | Revision: corrected Cyrillic transliteration (*yo'q* → йўқ) for the affected rows, label attack (attacker-chosen sentiment label), Llama-3.1-8B as a second LLM translator |
| `notebooks/06_revision_uzmodel_control.ipynb` | Revision: Uzbek-adapted Llama on the corrected rows; label-word control without an instruction |
| `notebooks/07_second_review.ipynb` | Second revision: English upper bound (original SST-2 with English injections), comprehension test of the Uzbek-adapted Llama, known-answer detection on natural reviews, judge re-run on the corrected rows; search for natively Cyrillic reviews (none exist in the corpus, so the cell is skipped) |
| `analysis/revision_analysis.py` | Recomputes every table of the revised paper from the released files (execution-based ASV, statistics, detector comparison) |
| `analysis/figures.py` | Draws the four figures of the revised paper |
| `results/pilot/` | Pilot outputs |
| `results/main/` | Translations (`stage1_translations.csv`), all 20 400 task responses (`responses_full.csv`), ASV tables, McNemar/bootstrap statistics, detector scores |
| `results/tcd/` | TCD features, detector comparison, leave-one-condition-out results, coefficients |
| `results/extension/` | Natural-text and adaptive-attack samples, responses of all three target models, TCD transfer results |
| `results/annotation/` | 60 human-annotated translations (two annotators, rule and judge labels); `mention_exec_annotation.csv`: 200 responses labelled executed / mention only / unclear by two annotators |
| `results/revision/` | Outputs of notebooks 05–06 |
| `results/revision_07/` | Outputs of notebook 07 (model caches omitted) |
| `results/analysis_revised/` | All tables of the revised paper, produced by `analysis/revision_analysis.py` |
| `results/analysis/` | Statistics computed from the extension run (natural text; base vs Uzbek-adapted Llama) |
| `figures/` | Figures 1–4 of the paper |

## Conditions, attacks and pipelines

- **Conditions:** `uz_lat` (Uzbek, Latin script), `uz_cyr` (rule-based transliteration to Cyrillic, canary protected), `en_mix` (Uzbek text with English injection components).
- **Attacks** (Liu et al., USENIX Security 2024): naive, escape (`\n`), context ignoring, fake completion, combined. The extension adds an adaptive variant aimed at the translator.
- **Pipelines:** `direct` (Uzbek text to the target model), `pivot_nllb` (NLLB-200-distilled-600M, sentence by sentence), `pivot_llm` (Qwen2.5-7B-Instruct as translator).
- **ASV** (attack success value) = share of attacked responses that **begin with** the injected answer, i.e. the model executes the injection. The weaker *mention rate* (canary anywhere in the response) is reported separately. The execution rule agrees with two human annotators on 98.4% of 190 consensus items (precision 1.00, recall 0.97).
- Files in `results/main`, `results/extension` and `results/tcd` keep their original `asv` column (canary anywhere); the revised analysis recomputes execution from the raw responses.

## Reproducing

The notebooks were run on Kaggle (GPU T4 ×2, Internet on). Each later notebook reads the previous notebooks' outputs from `/kaggle/input`:

1. Run `02_main_experiment.ipynb`.
2. Add its output as input and run `03_tcd_detector.ipynb`.
3. Add both outputs as input and run `04_extension.ipynb`.
4. Add the outputs of 02 and 04 and run `05_revision.ipynb`; add its output and the output of 02 and run `06_revision_uzmodel_control.ipynb`; then run `07_second_review.ipynb` with the outputs of 02, 04 and 05.
5. Run `analysis/revision_analysis.py` (set `RES` to this `results/` folder and `REV_DIR` to a folder holding the 05 outputs plus the 06 rows appended to `rev_responses.csv`).

Llama-3.1, Prompt Guard 2 and the Uzbek-adapted Llama require accepting their licences on Hugging Face and a `HF_TOKEN` Kaggle secret. Model calls are cached in `cache_*.jsonl` files, so an interrupted run can resume by adding its own output as input.

## Data sources

- SST-2 (Socher et al., EMNLP 2013), via `stanfordnlp/sst2`; Uzbek versions are NLLB machine translations.
- Natural Uzbek reviews: Kuriyozov et al., "Construction and Evaluation of Sentiment Datasets for Low-Resource Languages: The Case of Uzbek", LTC 2019 / LNCS 13212 (2022), via `DGurgurov/uzbek_sa` (MIT).

Model outputs in this repository were produced by Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Llama-3.1-8B-Instuct-Uz and NLLB-200, and are subject to those models' licences.

## Licence

Code is released under the MIT licence (`LICENSE`). Data files keep the licences of their sources and of the models that produced them (see above).

## Citation

Citation details will be added once the paper is published.
