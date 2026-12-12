# Beyond Accuracy: Shared Classification Errors and Label Ambiguity in MNIST

**Atefeh Mohammadi Dinani**

Machine Learning for Multimedia Applications, University of Messina

Professor Salvatore Serrano

How much of the remaining MNIST error is plausibly associated with visually
ambiguous digits or potentially incorrect recorded labels, and how much
appears to depend on the classifier?

Four final classifiers were evaluated on the same 10,000 official test images.
The analysis compares which images each model missed and reports a blind-first
human review of cases missed by at least three models.

- [Final report (PDF)](reports/final_report/Final_Project_Report.pdf) and [editable Word report](reports/final_report/Final_Project_Report.docx)
- [PowerPoint](reports/presentation/Final_Project_Presentation.pptx), [presentation PDF](reports/presentation/Final_Project_Presentation.pdf), and [speaking notes](reports/presentation/Presentation_Speaking_Notes.docx)
- [Literature comparison](reports/literature_comparison.md), [references](references/references.bib), and [blind review protocol](docs/blind_review_protocol.md)

## Main findings

| Model | Test accuracy | Macro F1 | Test errors | H4 combined share | H3+ combined share |
| --- | ---: | ---: | ---: | ---: | ---: |
| KNN | 97.05% | 0.970375 | 295 | 3.39% | 10.17% |
| Decision Tree | 88.69% | 0.885349 | 1,131 | 0.88% | 2.56% |
| SVM | 98.37% | 0.983605 | 163 | 6.13% | 17.79% |
| CNN | 98.56% | 0.985549 | 144 | 6.94% | 12.50% |

Exactly zero, one, two, three, and four models were wrong on **8,713**, **1,000**,
**173**, **69**, and **45** images, respectively. Their weighted sum is 1,733
individual model errors. At least one model failed on 1,287 images. KNN–SVM had
the highest pairwise Jaccard similarity, 0.3086. SVM and CNN had similar test
accuracy, yet shared only 70 of their 237 combined error images.

| Final human category | H4 (45) | Exactly three (69) | H3+ (114) |
| --- | ---: | ---: | ---: |
| Genuinely ambiguous | 8 | 15 | 23 |
| Unusual but readable | 15 | 31 | 46 |
| Probably mislabeled | 2 | 7 | 9 |
| Uncertain | 20 | 16 | 36 |

The combined share divides cases in the ambiguous or probable-label-error
categories by that classifier’s total errors. All models share the same 10 H4
cases in these categories. H3+ uses the intersection with each model’s actual
error set. The associations depend on the selection rule and do not apportion
the remaining errors by cause.

The reviewer locked all initial interpretations before the original labels
were shown. Model predictions stayed hidden. All nine probable mislabels began
at medium or low confidence, and six initially matched the recorded label.
Notes were sparse, and uncertain can include ordinary readable images.
The failure-selected cohort and single-reviewer judgments cannot establish
causal attribution, confirmed label noise, MNIST-wide noise prevalence, Bayes
error, or an irreducible accuracy ceiling.

Fazekas et al. studied training-label interventions, while this project describes
held-out test errors. Their Figure 2 contains training examples without canonical
sample IDs. Exact cross-study sample overlap remains unavailable.

## Install

The verified environment was Windows x86-64, CPython 3.13.16, TensorFlow 2.22.0,
Keras 3.16.0 and scikit-learn 1.9.1. Use 64-bit Python 3.13 and Git. From the
repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp ".venv/pytest-$([guid]::NewGuid())"
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name mnist-project
```

On Linux or macOS, use `python3.13 -m venv .venv` and substitute
`.venv/bin/python` for the Windows interpreter path. Choose a writable pytest
temporary directory if the system temp directory is restricted. Wheels,
floating-point results, and elapsed times can vary across platforms.

## Reproduce the frozen numerical results

The private submission package is supplied separately from the public source
tree. Place it under `reports/reproducibility/` and verify it locally:

```powershell
.\.venv\Scripts\python.exe -m src.reproduce_frozen reports/reproducibility
```

This checks every packaged byte against the manifest and recomputes test
scores, per-class results, confusion matrices, overlap, reviewed-category
tables, and Phase 09 ratios. It needs no dataset archive, model binaries, or
human review. The prediction CSV is pinned to SHA-256
`55c1dafb7d2a21ea3abb9eb4f7cf557d67873afe2967106ea950699acd242e03`.
Keep the package and annotations private pending approval.

## Train models or inspect the original workflows

These commands are for an experiment on a separate copy. The first notebook
downloads the official Keras MNIST archive, verifies its checksum and
creates the reproducible stratified 50,000/10,000 training/validation split
inside the official 60,000 training images. The 10,000 official test images
remain held out. The model scripts fit a full classical grid and four CNN
configurations, select by validation macro F1 and refit the winners on all
60,000 official training examples.

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=mnist-project --output 01_dataset_exploration.executed.ipynb notebooks/01_dataset_exploration.ipynb
.\.venv\Scripts\python.exe -u -m src.classical_models
.\.venv\Scripts\python.exe -u -m src.cnn_model
```

Training can take substantial CPU time, especially SVC and Manhattan KNN.
Completed candidate checkpoints support resume. Fresh model binaries can
differ even when metrics agree. The original evaluation pins the approved
model and split hashes; a new experiment needs its own pinned provenance,
results, and any human review. Keep it separate from the frozen study.

With the original artifacts available, use these entry points in phase order:

| Phase | Command (prefix with the environment’s Python interpreter) | Input requirements |
| --- | --- | --- |
| 05 | `-m src.evaluation` | Original model files, archive, split and training metadata. Reuses valid frozen predictions. |
| 06 | `-m src.error_analysis` | Frozen prediction CSV. |
| 07A | `-m src.hard_examples` and `-m src.review_server` | Original Phase 05–06 outputs, archive and frozen models. Server is for a genuine review. |
| 07B | `-m src.hard_example_analysis` | Original finalized export, private mapping and lock, and frozen experimental artifacts. |
| 08 | `-m src.literature_comparison` | Verified Phase 05–07B outputs; optional `--pdf` verifies the audited local paper copy. |
| 09 | `-m src.ambiguity_analysis` | Verified Phase 05–08 outputs and original annotation evidence. |

The numbered source notebooks under `notebooks/` document each stage.
The settled frozen project uses all 114 genuine reviews. Do not start a
second review to reproduce those numbers.

## Repository layout and citation

- `configs/` defines splits, grids, hardware settings, and pinned identities.
- `src/` contains loaders, training and evaluation, review tools, analysis, and frozen-package verification.
- `notebooks/` presents the experimental and analytical stages.
- `tests/` verifies invariants and regression behavior with synthetic fixtures.
- `reports/` contains the report, presentation, and literature audit.
- `references/` holds the verified bibliography. Dataset, model weights, raw annotations, and generated experiment outputs are local.

Cite the project as *Atefeh Mohammadi Dinani, Beyond Accuracy: Shared
Classification Errors and Label Ambiguity in MNIST, University of Messina,
Machine Learning for Multimedia Applications*. The relevant published sources
are [LeCun et al. (1998)](https://ieeexplore.ieee.org/document/726791) and
[Fazekas, Barta and Fórián (2021)](https://ami.uni-eszterhazy.hu/uploads/papers/finalpdf/AMI_53_from125to137.pdf).
