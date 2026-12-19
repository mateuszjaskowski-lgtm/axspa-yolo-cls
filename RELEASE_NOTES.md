# Radiographic Differentiation of Axial Spondyloarthritis and Degenerative Spinal Changes in Patients with Chronic Back Pain: Development and External Validation of a YOLO-Based Deep Learning Model

## Reproducibility materials v2.1.1 · 19 December 2026

This release corrects the description of the syndesmophyte category and aligns the supplementary methods, cohort flow and figure labels with the manuscript prepared for *Diagnostics*. Syndesmophytes were vertically oriented bony outgrowths arising from vertebral margins, irrespective of whether they spanned the intervertebral space. The single recorded category does not permit subgroup estimates by bridge status.

The 824 images, original reader assessments, consensus labels, partitions, model settings, fitted checkpoint hashes and predictions are unchanged. No model was retrained or re-evaluated. YOLO11l-cls seed 0 classified 138 of 150 external images correctly (92.0%). Mean external accuracy over the five seeds was 88.4%.

### Study materials

- [Cohort flow and additional analyses](REVISION_ADDENDUM_2026-11-01.md). The reconstructed total of 879 includes 824 retained patients and 55 distinct exclusions. The order of the assessments could not be established.
- [Supplementary methods and results](publication/supplementary_methods_results.pdf). Tables S1–S9 and Figures S1–S3 are included. The journal supplement also includes Figure S4.
- [Figure reconstruction](figure_revision/README.txt). Figure S4 reuses the four Figure 5 examples selected by the original rule. The script checks the registered PNG file hashes, decoded RGB pixels and the consensus label for each image before assembling the panels.
- [Model card](model_card.md) and [file manifest](RELEASE_MANIFEST.sha256). Earlier technical records in provenance and frozen analysis plans retain the dates, checksums and paths of the underlying experiment. They are retained for audit.

The Bioethics Committee at the Medical University of Lodz determined that this retrospective study did not require committee review (RNN/182/26/KE /KE, 16 June 2026). Both participating institutions permitted use of the radiographs. The signed opinion and study images are excluded from this public software archive.

Correspondence and requests for prepared PNGs or selected model checkpoints may be directed to the corresponding author at mateuszjaskowski@gmail.com. The [Zenodo series DOI](https://doi.org/10.5281/zenodo.22850851) links the project's archived versions.
