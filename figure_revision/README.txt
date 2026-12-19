FIGURE RECONSTRUCTION  |  19 December 2026

Run from the root of the extracted software archive.

Figures 2 and 4

python figure_revision/revise_roc_figures.py --source analysis/yolo11l-cls/seed_0 --output reproduced_figures

This command uses the recorded seed-0 probabilities to produce full ROC axes and matching insets. It does not fit a model or change the estimates.

Figure S4

python figure_revision/build_morphology_examples.py --dataset-root /path/to/png_root --panel-ledger eigen_cam/eigen_cam_panels.csv --manifest data/clean_manifest.csv --output-dir reproduced_figures

The PNG root must contain the test/normal, test/osteofity, test/parasyndesmofity and test/syndesmofity folders. Use the original relative paths listed in Figure_S4_source_ledger.json. These images are held separately. The public release contains no radiographs.

Panels A–D are the four correctly classified examples from Figure 5a–d. The script accepts the original file hashes or the registered equivalent PNGs in eigen_cam/source_png_verification_2026-10-25.json. It checks every decoded RGB hash against the study manifest. The revised panel D is labeled Syndesmophytes. No lesion annotations, cropping, model activations or intensity adjustments are added. Figure_S4_source_ledger.json records the inputs used for this release.
