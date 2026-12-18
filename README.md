# Detecting ADHD Using Machine Learning Algorithms

**Once the columns that give away the diagnosis are removed, a KNN model performs at chance level on these participant features.**

> A re-analysis of an earlier course project (BINF 6310 final project) on the HYPERAKTIV dataset. The original model reported about 75–81% accuracy. After the columns that leak the diagnosis were removed and the evaluation was made leakage-safe, the remaining features performed **at chance level**.

> **Research disclaimer.** This is an exploratory, educational analysis. It is not a diagnostic tool and must not be used to diagnose or rule out ADHD.

---

## Summary

| Model (KNN, nested CV) | Features | Accuracy | Balanced accuracy |
|---|---|---|---|
| Baseline: always predict the larger group | none | 0.505 (sd 0.024) | 0.500 (sd 0.000) |
| **Main model** | sex, age and 5 mood/anxiety measures | 0.432 (sd 0.130) | **0.433 (sd 0.128)** |
| Main + comorbidity diagnoses | + bipolar, unipolar, anxiety, substance, other | 0.493 (sd 0.138) | 0.490 (sd 0.140) |
| Positive control (leaky) | main + ADD, WURS, ASRS | 0.827 (sd 0.117) | 0.828 (sd 0.115) |

Mean ± SD across 50 outer folds (stratified 10-fold, repeated 5 times). 103 participants: 51 with ADHD, 52 clinical controls.

**Takeaway:** almost all of the original model's apparent skill came from three columns that encode the answer: the ADD subtype label, and two ADHD rating scales (WURS, ASRS). Without them, demographics and mood/anxiety scales do not separate adults with ADHD from *clinical* controls, who are also psychiatric patients. The positive control shows that the pipeline does detect signal when signal is present.

![Model vs baseline](results/03_model_vs_baseline.png)

## Background

[HYPERAKTIV](https://osf.io/3agwr/) (Hicks et al., 2021) contains actigraphy, heart-rate and clinical data from 51 adults with ADHD and 52 clinical controls. This analysis uses only the participant table, `patient_info.csv`. Activity-based features from the raw watch recordings are the subject of the main project.

## What was wrong with the original analysis

| # | Problem | Why it matters | Fix |
|---|---|---|---|
| 1 | **Target leakage:** ADD (ADHD subtype), WURS and ASRS (ADHD rating scales) were used as features | These are part of how ADHD is diagnosed, so the model was partly reading the label (r ≈ 0.53–0.57 with ADHD) | Dropped. Also dropped `MED_Stimulants` and `MED` (stimulants are ADHD treatment) |
| 2 | Study-bookkeeping columns used as features | Data-availability flags (`ACC`, `HRV`, `CPT_II`), recording times and durations reflect logistics, not the person. `filter_$` duplicates `ACC`, and `ID` is a row number | Dropped |
| 3 | k chosen by looking at the test-set error curve (k = 11, which was not even the minimum) | The test set influenced the model, so it was no longer unseen | k chosen by `GridSearchCV` inside cross-validation |
| 4 | Missing values filled with 0; no feature scaling | 0 is a false value on a depression scale, and KNN distances are dominated by the widest-range features | Median imputation and standardisation in a scikit-learn `Pipeline`, fitted inside each training fold |
| 5 | Headline number from one 80/20 split (21 test people) | One small split is very noisy | Nested CV, 10-fold × 5 repeats, plus a majority-class baseline |
| 6 | Only plain accuracy reported | Can hide one-sided performance | Balanced accuracy reported alongside |

## Methods (v2)

1. **Features.** Every column was classified as *label-related*, *bookkeeping*, *too sparse*, or *usable*. Main features: `SEX`, `AGE`, `CT`, `MDQ_POS`, `MADRS`, `HADS_A`, `HADS_D`. The other psychiatric diagnoses were tested as a separate set. The clinical controls were recruited for having these conditions, so using them is partly circular.
2. **Missing data.** Only `MADRS` (12.6%), `HADS_A` and `HADS_D` (14.6% each) have gaps. Missingness is balanced between groups (3.7% of values in controls vs 3.3% in ADHD), so it does not leak the label.
3. **Pipeline.** `SimpleImputer(median)` → `StandardScaler` → `KNeighborsClassifier`.
4. **Model selection.** `GridSearchCV`, k = 1–30, inner stratified 5-fold, scored by balanced accuracy.
5. **Evaluation.** Nested CV: the whole grid search runs inside each outer fold (stratified 10-fold, repeated 5 times), so k is never chosen using the people it is tested on.
6. **Positive control.** The same pipeline is run with ADD, WURS and ASRS added back in, to show what leakage looks like.

## Results

- **Choosing k** ([figure](results/01_balanced_accuracy_vs_k.png)). Inner-CV balanced accuracy is at or below 0.5 for almost every k. The best value (k = 1, 0.571) is the luckiest of 30 noisy scores. That selection bias is why the nested estimate (0.433) is the one reported.
- **k is unstable.** Across the 50 outer folds the chosen k ranged from 1 to 30 (most often 21 or 30, 8 times each; k = 1 six times). A real signal would usually give consistent choices.
- **Out-of-fold predictions** ([figure](results/02_confusion_matrix_oof.png)). In a single 10-fold run, each person was predicted by a model that never saw them: 50 of 103 correct (balanced accuracy ≈ 0.49). Recall was 0.38 for controls and 0.59 for ADHD.
- **Below 0.5 is still chance.** A mean of 0.43 with a fold-to-fold SD of 0.13 is consistent with no information. Small-sample cross-validation on data with no signal often lands a little below 0.5, so this should not be read as the model learning something "backwards".

Full output: [`results/results.txt`](results/results.txt). The original course notebook (single 80/20 split, leaky features) is not included; its figures are superseded by these.

## Limitations

- **Small sample.** With 103 people (about 10 per test fold), every estimate is uncertain, and fold-to-fold SDs are about 0.13.
- **No formal significance test.** No permutation test was run, so "chance level" is a judgement based on the baseline and the spread, not a p-value.
- **One model family.** Only KNN was tested. A different model could find weak signal in these features, but the nested-CV result gives no sign of it.
- **No activity data.** Only the participant table was used. Whether wrist-actigraphy features help is the question of the main project.
- **Clinical controls.** The comparison group is other psychiatric patients, not healthy people, which makes separation harder (and is also the clinically realistic comparison).
- **Feature choices are judgement calls.** Columns were excluded based on what they represent. Variable definitions should be checked against the HYPERAKTIV documentation (in particular `CT`, `MDQ_POS` and how missing `MED_*` values are coded).
- **Imputation.** Median imputation ignores uncertainty in the 13–15% of missing questionnaire scores.
- **Single site, no external validation.** All results come from one dataset.

## Repository contents

```
Detecting-ADHD-ML/
├── README.md
├── Detecting_ADHD_ML.ipynb  # the analysis step by step, with section titles (Colab/Jupyter)
├── knn_leakage_audit.py     # the same analysis as one command-line script
├── requirements.txt
├── LICENSE                # MIT (code only, not the data)
├── .gitignore             # blocks data files from being committed
├── data/
│   └── README.md          # how to download patient_info.csv (file itself not included)
└── results/
    ├── 01_balanced_accuracy_vs_k.png
    ├── 02_confusion_matrix_oof.png
    ├── 03_model_vs_baseline.png
    └── results.txt
```
**Data are not included.** See [`data/README.md`](data/README.md) to download `patient_info.csv` under the dataset's terms (research and education use; no redistribution).

## Reproducing

```bash
pip install -r requirements.txt
# put patient_info.csv in data/ (see data/README.md), then:
python knn_leakage_audit.py --data data/patient_info.csv --out results
```
Or open `Detecting_ADHD_ML.ipynb` and run all cells (same analysis, same numbers). Either way it runs in a few minutes on a laptop and rewrites the three figures and `results.txt`. In Google Colab, upload the script and the CSV, then run `!python knn_leakage_audit.py --data /content/patient_info.csv --out results`.

## References

- Hicks, S. A., et al. (2021). HYPERAKTIV: An activity dataset from patients with attention-deficit/hyperactivity disorder (ADHD). *Proceedings of the 12th ACM Multimedia Systems Conference*, 314–319. https://doi.org/10.1145/3458305.3478454
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4). https://doi.org/10.1145/2382577.2382579
- Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91. https://doi.org/10.1186/1471-2105-7-91
- Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107.

## Author and contribution

**[Your Name]**, MS Bioinformatics, Northeastern University.

<!-- Contribution statement: say exactly who wrote the original notebook
(you alone, or a course team?) and that the v2 audit and re-analysis are yours. -->
