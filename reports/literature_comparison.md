# Literature comparison

## Reference and source audit

Fazekas, István, Attila Barta, and László Fórián (2021). “Ensemble noisy label detection on MNIST.” *Annales Mathematicae et Informaticae*, 53, 125–137. DOI `10.33039/ami.2021.03.015`. Checked the [publisher’s volume listing](https://ami.uni-eszterhazy.hu/index.php?vol=53) and read all 13 pages of the [publisher PDF](https://ami.uni-eszterhazy.hu/uploads/papers/finalpdf/AMI_53_from125to137.pdf) using the supplied local copy. Access date 2026-12-12. Its SHA-256 was `2fffa6524ba7d00903e3d7aa07ad15cf311e6cbacd7c5e841a684b5e93efc533`. Page numbers below are printed journal pages.

## What each study measures

| Dimension | Fazekas et al. | This project |
| --- | --- | --- |
| Objective and cohort | Modify suspected training labels or remove suspect training items, then assess generalization. The original 60,000 MNIST training images are used alone and with 24,000 or 60,000 augmentations. A separate 10,000-image test set evaluates models. No synthetic label flips are added. (pp. 125–126, 131–134, §§1, 3–3.2 and Tables 1, 4, 6.) | Use a stratified 50,000/10,000 development split inside the official 60,000 training images, refit on all 60,000, and compare errors on the untouched 10,000 official test images. |
| Models and detection | Tanaka alternates weight and label updates. PENCIL backpropagates into soft label estimates. In §3.2, three detectors from each framework inform relabeling or deletion, and a separate three-CNN ensemble classifies digits. The underlying CNN has 327,242 parameters. (pp. 127–131, 133, 137, §§2.1–3, §3.2 and Table 8.) | Compare the separate predictions of KNN, Decision Tree, SVM and a 44,426-parameter LeNet-inspired CNN. H4 and H3+ are defined by how many models misclassify an original test image. |
| Evidence and metrics | Count training flags and instances assigned the same replacement class, then compare repeated held-out accuracies before and after treatment. Figure 2 illustrates detector outputs. (pp. 131–134, §§3.1–3.2, Tables 1–7 and Figure 2.) | Report test accuracy and macro F1, per-model errors, Jaccard overlap and exact failure patterns. One reviewer locks an interpretation before seeing the recorded label and assigning a category. Original labels are retained. |
| Reproducibility | Protocol, detector settings and aggregate tables are published. Canonical item indices were not located. (pp. 131–134, §3, Tables 1–7.) | Prediction IDs, split and model hashes, and the locked review mapping support internal reproduction. Private annotation evidence remains local. |

For the 120,000-image training pool, the two detectors agreed on the proposed replacement for 54 examples, 24 from the original training pool. The six-detector ensemble flagged 21 examples in the original-only training setting. These are counts of algorithmic flags or agreement on replacement proposals. (p. 132, Table 2; p. 134, Table 6.)

In the 30-repeat single-CNN study, deletion raised the observed minimum and narrowed the range while the means and maxima failed to improve. The three-CNN results were small and mixed by intervention. For the augmented 84,000 pool, the reported means were 99.663% before treatment, 99.675% after relabeling and 99.673% after deletion. For the 60,000 pool they were 99.647%, 99.654% and 99.658%, respectively. The reported maxima were highest after deletion in both pools, while the mean ordering differed. These values describe within-paper changes under its matched initialization protocol. The article cautions that relabeling can introduce misleading information and removal can discard useful information. (pp. 132–135, §3.1 Table 3, §3.2 Tables 5 and 7, §4.)

## Project results and qualitative comparison

| Classifier | Test accuracy | Macro F1 | Errors |
| --- | ---: | ---: | ---: |
| KNN | 97.05% | 0.970375 | 295 |
| Decision Tree | 88.69% | 0.885349 | 1,131 |
| SVM | 98.37% | 0.983605 | 163 |
| CNN | 98.56% | 0.985549 | 144 |

From the frozen Phase 05 predictions and Phase 06 counts, 1,287 images were missed by at least one model. The reviewed subset comprises the 45 all-four and 69 exactly-three failures. The Phase 07B audit reproduced the following counts.

| Review category | H4 (45) | Exactly three (69) | H3+ (114) |
| --- | ---: | ---: | ---: |
| Genuinely ambiguous | 8 | 15 | 23 |
| Unusual but readable | 15 | 31 | 46 |
| Probably mislabeled | 2 | 7 | 9 |
| Uncertain | 20 | 16 | 36 |

The common qualitative observation is that a digit’s appearance can make its recorded label questionable. The paper illustrates proposed corrections. Our review explicitly distinguishes competing plausible interpretations and readable but atypical writing as possible explanations for errors. The paper’s figures cannot establish how common either category was under our rubric. Changes in model accuracy after training treatment are evidence about the effect of an intervention; human judgments on test samples are evidence about perceived readability and label plausibility. Neither method independently confirms the true label of the compared cases. (Paper §§1, 3.1–3.2, pp. 126, 131–134, Figures 1–2 and Tables 3, 5 and 7; project Phases 06–07B.)

## Exact sample-level overlap

**Exact sample-level overlap is not verifiable from the available evidence.** Both H4 and H3+ overlap counts are recorded as unavailable.

- **Figure 2** shows four images described as training examples found by both detectors. It gives proposed replacements 3→5, 5→3, 9→4 and 5→6, plus method scores. Section 3.1 does not identify which panel, if any, is augmented or supply canonical sample indices. The training cohort is incompatible with a verified same-index match to our held-out test cohort. (pp. 131–132, §3.1, Figure 2.)
- **Figure 1** introduces the four examples with recorded labels only. The visual check and a hash comparison of decoded embedded RGB rasters confirmed that Figures 1 and 2 repeat the same four PDF panels in the same order. Raster reuse does not establish a canonical MNIST index or reference-to-project identity. (pp. 126, 132, Figures 1–2.)
- Tables 1, 2, 4 and 6 give aggregates. No sample list, per-panel split/index identifier or linked supplemental code was located in the article. The PDF had no embedded attachments. The publisher volume index and a targeted title/DOI search including GitHub, Zenodo and OSF yielded no usable indexed list. This audit is bounded by the material located.

## Interpretation and limitations

Only one reviewer participated. The categories are subjective, and uncertain includes ordinary readable images under the protocol. All nine probable mislabels began with medium or low confidence, and six initially matched the recorded label, two differed and one was undecidable. No Stage A notes and only two Stage B notes were supplied. Those tensions are preserved in the underlying records.

The published treatment experiments and our descriptive review offer different evidence. The paper evaluates how a training intervention affected held-out accuracy. Our sample was selected on classifier failures and supports observations about those cases only. MNIST-wide noise prevalence, independent inter-rater agreement and an irreducible error rate cannot be inferred. No numerical comparison between training flags and held-out judgments is made.
