# Beyond Accuracy: Shared Classification Errors and Label Ambiguity in MNIST

Atefeh Mohammadi Dinani · Machine Learning for Multimedia Applications · University of Messina  
Instructor: Professor Salvatore Serrano

This project investigates how much of the remaining MNIST classification error is plausibly associated with ambiguous images or incorrect labels, and how much appears to depend on the classifier.

Phase 01 covers the repository, environment, central configuration, and smoke tests. The final project proposal defines the research protocol. Fazekas, Barta, and Fórián (2021) is background literature for the later comparison. [Paper DOI](https://doi.org/10.33039/ami.2021.03.015)

## Environment setup

Use 64-bit CPython 3.13 and Git. Run these commands from the repository root in Windows PowerShell. The setup uses the virtual environment directly and works without PowerShell activation.

```powershell
python --version
git --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

On Linux or macOS, use `python3.13 -m venv .venv` and substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe`. TensorFlow provides the Keras API used by this project. The Windows setup targets CPU execution. [TensorFlow wheel availability](https://pypi.org/project/tensorflow/2.22.0/#files)

The requirements pin direct dependencies. To record the exact resolved environment for a run, use `python -m pip freeze` with that environment's interpreter.

Phase 01 was verified on Windows x86-64 with CPython 3.13.16 and pip 26.2.1 using the versions in `requirements.txt`. The Jupyter import check used jupyter-core 5.9.1. Git checks used Git for Windows 2.56.0.

## Configuration and layout

All configured paths resolve from the repository root. `configs/config.yaml` sets seed 42, the official MNIST split sizes of 60,000 training and 10,000 held-out images, and a 10,000-image validation subset drawn from the official training split. The planned stratified split leaves 50,000 images for model development and uses identical indices across models. Hyperparameter selection uses validation macro F1. The official test set is reserved for final evaluation.

| Path | Purpose |
| --- | --- |
| `configs/` | Central YAML settings |
| `data/raw/`, `data/processed/` | Local source data and preprocessing artifacts |
| `notebooks/`, `src/` | Exploration notebooks and reusable Python code |
| `tests/` | Environment and configuration smoke tests |
| `models/` | Local fitted models and checkpoints |
| `results/metrics/`, `results/predictions/` | Evaluation tables and aligned predictions |
| `results/figures/`, `results/annotations/` | Figures and human-review records |
| `reports/`, `references/` | Reporting and reference material |

Keep credentials, downloaded datasets, fitted model binaries, virtual environments, and temporary files out of Git. The smoke tests check configuration, directories, and imports using no datasets.

## Phase 02 dataset preparation

Run from the repository root in the environment above. The first run downloads
Keras' official checksum-verified archive to `data/raw/mnist.npz`. Later runs
reuse the archive. Tests use synthetic inputs and can run offline.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name mnist-project
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=mnist-project --ExecutePreprocessor.timeout=300 --output 01_dataset_exploration.executed.ipynb notebooks/01_dataset_exploration.ipynb
```

If Windows denies access to pytest's temporary directory, add
`--basetemp ".venv/pytest-phase02-$([guid]::NewGuid())"` to the pytest command.

Open `notebooks/01_dataset_exploration.executed.ipynb` to review the tables,
plots and checks. The notebook verifies the real archive, saves the split, and
generates the following local artifacts.

| Artifact | Contents |
| --- | --- |
| `data/processed/split_indices.npz` | `train_indices` and `validation_indices` into the official training arrays, and `test_indices` into the original official test arrays |
| `results/metrics/dataset_summary.csv` | Split sizes, image dimensions, data types, and training-side pixel ranges and class counts |
| `results/figures/class_distribution.png` | Per-digit proportions for training and validation |
| `results/figures/sample_digits.png` | One seeded training example per digit, annotated with its original index |

All four future classifiers should read the same saved indices and index the
original arrays from `src.data_loader.load_mnist`. Use
`src.preprocessing.classical_features` for KNN, Decision Tree, and SVM, and
`src.preprocessing.cnn_features` for the CNN. Both functions take raw uint8
images and return float32 values in [0, 1]. Keep the indexed integer labels
unchanged. The notebook confines its plots and distribution summaries to the
training side. It checks the held-out split's shape, label integrity, and
original ordering. The cache, split archive, executed notebook, and derived
figures and CSV are ignored by Git.

## Phase 03 classical classifiers

Run the full sequential search from the repository root, using the Phase 02
archive and split. Phase 03 reads only the archive's official training arrays.
If the Phase 02 split file is missing, the shared splitter regenerates it.
An existing split must match the Phase 02 algorithm exactly, including order.

```powershell
.\.venv\Scripts\python.exe -u -m src.classical_models
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name mnist-project
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=mnist-project --ExecutePreprocessor.timeout=-1 --output 02_classical_models.executed.ipynb notebooks/02_classical_models.ipynb
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp ".venv/pytest-phase03-$([guid]::NewGuid())"
```

The configuration defines all 23 candidates and resource limits. Run one
instance at a time. Follow progress in the console or inspect
`results/metrics/hyperparameter_results.csv`, written atomically after each
attempt. Rerunning skips completed candidates and retries failed candidates.
A mismatched experiment identity requires archiving the prior checkpoint
before starting another run. Timing measures the fit and validation prediction
calls separately and can vary with available resources.

Selection orders candidates by validation macro F1, then validation accuracy,
then ascending parameter JSON with sorted keys. The runner writes selected
validation rows and best parameters to `results/metrics/`, refits each winner
on all official training examples, saves Joblib artifacts to `models/`, and
writes metadata with training sizes, elapsed times, versions, and hashes.
Executing the notebook resumes the same workflow and produces the validation
comparison and timing figures. The checkpoint, result files, figures, model
binaries, and executed notebook are local generated files ignored by Git.

## Phase 04 small LeNet-5-inspired CNN

Run from the repository root with the pinned Phase 01 environment. The CNN
uses the exact Phase 02 training and validation indices, and reads only the
official training arrays. The central configuration specifies the four
learning-rate and batch-size combinations, a 20-epoch cap, patience of three
epochs, and CPU resource limits.

```powershell
.\.venv\Scripts\python.exe -u -m src.cnn_model
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name mnist-project
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=mnist-project --ExecutePreprocessor.timeout=-1 --output 03_cnn_model.executed.ipynb notebooks/03_cnn_model.ipynb
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp ".venv/pytest-phase04-$([guid]::NewGuid())"
```

The runner resets Python, NumPy, and TensorFlow seeds before each candidate and
the final refit, uses a seeded permutation per epoch, and enables TensorFlow's
deterministic operations. The run uses the CPU and keeps oneDNN at its
TensorFlow default. Floating-point results and timing can differ across CPU
architectures, TensorFlow builds, or numerical settings.

At each epoch, validation macro F1 ranks checkpoints first, then validation
accuracy, then the earliest epoch. An improvement by the first two criteria
resets patience. Across candidates, the same two metrics rank configurations,
followed by lower learning rate and then smaller batch size. The runner reloads
each best checkpoint to verify its validation scores. Training times sum
calls to fit. Validation prediction times sum the timed per-epoch predictions
and exclude the extra verification pass.

Run one instance at a time in a fresh Python process or notebook kernel.
Each completed candidate is checkpointed under `models/cnn_candidates/`, with
its actual history and best model. On restart the runner reuses matching
completed candidates after verifying their checkpoint hashes. A candidate
interrupted before completion starts again at epoch one. The final model
`models/small_cnn.keras` is refitted from fresh weights using all 60,000 training
images and the selected number of epochs. A complete final artifact, history,
and architecture summary with matching hashes are reused.

The executed notebook displays candidate validation results, final
training-only history, and both learning and comparison figures. Reports are
written as `cnn_*` files in `results/metrics/` and `results/figures/`.
The model files, outputs, and executed notebook are generated locally and
ignored by Git.

## Phase 05 final held-out evaluation

Run from the repository root with the pinned environment, the unchanged Phase
02 split and archive, and all four Phase 03–04 model artifacts and training
metadata. The evaluation config pins the approved split and model hashes.

```powershell
.\.venv\Scripts\python.exe -u -m src.evaluation
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name mnist-project
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=mnist-project --ExecutePreprocessor.timeout=300 --output 04_model_evaluation.executed.ipynb notebooks/04_model_evaluation.ipynb
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp ".venv/pytest-phase05-$([guid]::NewGuid())"
```

All models receive the 10,000 official test images in original test-index
order. Timing uses one predict call per classical model and ordered CNN
batches of 256 with argmax. Wall-clock time includes the initial CNN inference
graph trace and excludes artifact loading and preprocessing. Timings are
specific to the recorded CPU, runtime, and thread limits.

`results/predictions/test_predictions.csv` is the frozen input for subsequent
analysis. Preserve it together with `results/metrics/evaluation_metadata.json`.
A rerun checks the model and split hashes, the frozen CSV hash, its schema and
original labels, and independently recomputes metrics and confusion matrices.
The notebook uses the same verification path and skips inference when both
frozen files are present. Run only one evaluation process at a time. If either
frozen file is missing or fails verification, restore the verified pair before
continuing.

The local outputs include the comparison CSV, per-class JSON, four error-index
CSVs, raw and normalized confusion CSVs, and comparison and confusion figures.
The tracked config and source notebook preserve the reproducibility protocol.
Generated results and model binaries stay local under the existing Git policy.

**Blind-review separation.** The prediction-labeled galleries are in
`results/figures/evaluation_galleries/`, and the executed evaluation notebook
also displays them. They use independent seeded samples from each model's
errors. Keep those galleries, predictions, and the executed notebook away from
the Phase 07 reviewer until their annotations are finalized. Prior exposure to
a labeled example could influence its later review. The evaluation workflow
does not identify shared hard examples or assign annotations.

The verified Phase 05 prediction CSV SHA-256 is
`55c1dafb7d2a21ea3abb9eb4f7cf557d67873afe2967106ea950699acd242e03`.

| Classifier | Test accuracy | Test macro F1 | Test errors |
| --- | ---: | ---: | ---: |
| KNN | 97.05% | 0.970375 | 295 |
| Decision Tree | 88.69% | 0.885349 | 1,131 |
| SVM | 98.37% | 0.983605 | 163 |
| CNN | 98.56% | 0.985549 | 144 |

## Phase 06 error overlap

This phase compares the test sample IDs on which the four classifiers failed.
The runner accepts only the pinned Phase 05 prediction CSV, verifies its
checksum and error counts, and reads no images or model artifacts.

```powershell
.\.venv\Scripts\python.exe -m src.error_analysis
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=mnist-project --ExecutePreprocessor.timeout=300 --output 05_error_overlap.executed.ipynb notebooks/05_error_overlap.ipynb
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp ".venv/pytest-phase06-$([guid]::NewGuid())"
```

Jaccard similarity is the intersection divided by the union. Two empty sets
have similarity 1. Directional overlap divides the same intersection by the
named classifier's error count, with NA for a zero denominator. Pairwise
exclusive counts compare two models. A four-model unique error is an image
that only that classifier misclassified.

| Classifiers wrong | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Images | 8,713 | 1,000 | 173 | 69 | 45 |

At least one model failed on 1,287 images. At least three failed on 114. The
five groups cover all 10,000 images and account for 1,733 individual model
errors. KNN–SVM had the highest Jaccard similarity (0.3086). SVM and CNN had
similar test accuracy, yet only 70 of their 237 combined error images were
missed by both (Jaccard 0.2954). Overlap describes agreement on these errors.
It cannot establish image ambiguity, label noise, or irreducibility.

The outputs include the six pairwise comparisons and 4 × 4 matrix, frequency
and unique/shared tables, all 16 exact patterns, and the per-sample binary
error mask CSV. The UpSet-style figure shows the 15 failing patterns, with the
all-correct pattern counted separately in its title. Metadata records input
and output hashes and the consistency checks. Generated files stay local.
Keep the per-sample masks with the restricted evaluation data and withhold them
from the future blind reviewer.

## Phase 07A hard examples and blind review

The preparation verifies the pinned Phase 05 predictions, Phase 06 metadata
and outputs, shared split, four model hashes, and official MNIST archive.
It extracts 45 all-four failures and 69 exactly-three failures for one
114-image review. The loopback server serves only pseudonymous review IDs
and lossless original-pixel PNGs before Stage A is locked. No model is loaded
or run.

```powershell
.\.venv\Scripts\python.exe -m src.hard_examples
.\.venv\Scripts\python.exe -m src.review_server
```

Open [the Stage A interface](http://127.0.0.1:8765/stage-a) in a browser on the
same machine. Keep the server running during review. If the port is occupied,
start with `--port 8766` and use the printed URL. The generated HTML files
require this server. Follow [the review protocol](docs/blind_review_protocol.md)
to save, resume, lock, finalize, and export. Keep the private
`results/annotations/review_progress.json` with the workspace so the locked
responses can be verified independently of the export.

After genuine review has finished, validate a downloaded export without
running any category analysis. Adjust the export path to its actual location.

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from src.hard_examples import import_annotations; r=Path('results/annotations'); s=import_annotations(Path('completed_annotations.json'), r/'review_id_mapping.csv', r/'review_progress.json'); print('Validated', len(s['stage_a']), 'completed reviews')"
```

The two hard-example ID lists and review-ID mapping are private. The blind
template, generated HTML, review protocol, PNGs, and metadata live under
`results/annotations/`. Generated preparation assets and work-in-progress
responses are ignored. Subject to approval after genuine review, archive the
finalized annotation CSV and its provenance metadata in
`reports/reproducibility/annotations/`. Preserve actual responses and the prior
exposure declaration. Review privacy and any notes before publication.

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=mnist-project --ExecutePreprocessor.timeout=300 --output 06_hard_examples.executed.ipynb notebooks/06_hard_examples.ipynb
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp ".venv/pytest-phase07a-$([guid]::NewGuid())"
```

## Phase 07B finalized human review

Keep the original `completed_annotations.json` in the repository root and
retain the private Phase 07A progress record and mapping in
`results/annotations/`. The analysis first checks the export checksum,
locked responses, expected totals, mapping, and frozen experimental inputs.
It reads the official images for the seeded galleries and runs no models.

```powershell
.\.venv\Scripts\python.exe -m src.hard_example_analysis
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=mnist-project --ExecutePreprocessor.timeout=300 --output 06_hard_examples.executed.ipynb notebooks/06_hard_examples.ipynb
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp ".venv/pytest-phase07b-$([guid]::NewGuid())"
```

| Category | H4 (45) | Exactly three (69) | H3+ (114) |
| --- | ---: | ---: | ---: |
| Genuinely ambiguous | 8 | 15 | 23 |
| Unusual but readable | 15 | 31 | 46 |
| Probably mislabeled | 2 | 7 | 9 |
| Uncertain | 20 | 16 | 36 |

The reviewer declared no prior exposure to prediction-labeled examples.
Initial interpretations agreed with the original label for 68 of 80 decidable
responses. There were 34 undecidable responses. The nine probable mislabels
had six medium-confidence and three low-confidence initial responses.
Six matched the original label in Stage A, two differed, and one was
undecidable. Those judgments are retained as recorded.
There were no Stage A notes and two Stage B notes, so the recorded reasoning
is sparse. The uncertain category includes ordinary readable images.

The private joined CSV preserves original labels, predictions, masks, and
verbatim human responses. Aggregate tables and checksums are in
`results/metrics/`. Figures and seeded, category-stratified galleries are
in `results/figures/`. Generated outputs and the raw export stay local and
are ignored. Keep the original export, mapping, and locked progress as
private evidence. After approval, use `reports/reproducibility/annotations/`
for a compact finalized response CSV, minimal review-ID mapping, and
integrity metadata referencing the original export and lock checksums.
Review notes for personal information before publication and omit temporary
progress and generated images from Git.

These findings describe one reviewer's subjective judgments on a
model-failure-selected sample. Probable mislabels are unconfirmed, and the
sample cannot estimate MNIST-wide label-noise prevalence or establish an
irreducible error rate. No inter-rater agreement can be inferred.

## Phase 08 literature comparison

See [the source-audited report](reports/literature_comparison.md) and
[the BibTeX citation](references/references.bib). The paper studies suspected
training-label noise, while our H4 and H3+ reviews concern held-out test errors.
The exact overlap is unavailable. The comparison verifies the prior aggregate
outputs and keeps the private annotation package local.

```powershell
.\.venv\Scripts\python.exe -m src.literature_comparison --pdf ../AMI_53_from125to137.pdf
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=mnist-project --ExecutePreprocessor.timeout=300 --output 07_literature_comparison.executed.ipynb notebooks/07_literature_comparison.ipynb
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp ".venv/pytest-phase08-$([guid]::NewGuid())"
```

The optional PDF flag checks the supplied copy by SHA-256. The script exports
the manually audited claims and validates frozen project inputs. It does not
fetch the paper or derive scholarly claims from PDF text. The generated
comparison CSV, evidence CSV, overlap assessment and metadata are local in
`results/metrics/`. The report, bibliography and source notebook are the
version-controlled deliverables. The complete reference PDF is not copied
into the repository.

## Phase 09 ambiguity-associated error analysis

For classifier `m`, divide each count of reviewed images it misclassified
by its own total test errors `|E_m|`. In H4, all four classifiers have the
same numerators: 45 shared, 8 genuinely ambiguous, 2 probably mislabeled,
and 10 in either category. In H3+, intersect each set with `E_m` before
counting. H3+ includes images correctly classified by one model.
An empty denominator is reported as NA.

| Classifier | H4 shared | H4 combined | H3+ combined |
| --- | ---: | ---: | ---: |
| KNN | 15.25% | 3.39% | 10.17% |
| Decision Tree | 3.98% | 0.88% | 2.56% |
| SVM | 27.61% | 6.13% | 17.79% |
| CNN | 31.25% | 6.94% | 12.50% |

The primary scenarios count ambiguity, probable label error, and their
union separately. Uncertain and unusual-but-readable judgments stay outside
the combined numerator. The corresponding pooled H4 observations are 10
of 10,000 official test images (0.10%). This is a frequency of identified
cases within a failure-selected sample. The study does not identify a
causal fraction, corrected accuracy, Bayes error, or theoretical ceiling.

Phase 08 found that Fazekas et al. studied training-label interventions,
with exact sample-level overlap unavailable. This project studies frozen
test errors and single-reviewer judgments. All nine probable mislabels had
medium or low initial confidence and six initially matched the recorded label.
See the [literature comparison](reports/literature_comparison.md).

```powershell
.\.venv\Scripts\python.exe -m src.ambiguity_analysis
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=mnist-project --ExecutePreprocessor.timeout=300 --output 08_ambiguity_ceiling.executed.ipynb notebooks/08_ambiguity_ceiling.ipynb
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp ".venv/pytest-phase09-$([guid]::NewGuid())"
```

Local outputs include primary, sensitivity, scenario and dataset frequency
CSVs, summary and integrity JSON, and five descriptive figures. The runner
checks frozen prior artifacts and preserves original labels, annotations,
predictions and model files. Keep the private annotation package local.
