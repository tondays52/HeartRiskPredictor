# CardioRisk AI: Real Held-Out Empirical Performance Report

**Architecture:** 6-Modality Physiological Fusion with Calibrated Stacking Meta-Learner  
**Evaluation Policy:** Strict held-out / patient-stratified splits (zero synthetic Beta probabilities, zero pre-split augmentation leakage)

---

## Quantitative Held-Out Performance

| Modality | N_Test | Threshold | Accuracy (%) | ROC-AUC | Sensitivity/Recall (%) | Specificity (%) | Precision (%) | F1-Score | Brier Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Tabular Classifier (Kaggle CVD) | 13734 | 0.5 | 72.99 | 0.8004 | 69.06 | 76.84 | 74.49 | 0.7167 | 0.1814 |
| 3. Heart Sound 2D-CNN (CinC 2016) | 486 | 0.43 | 86.42 | 0.947 | 91.0 | 85.23 | 61.49 | 0.7339 | 0.0826 |
| 2. 12-Lead ECG 1D-CNN (PTB-XL 100Hz Fold10) | 800 | 0.22 | 82.12 | 0.8961 | 78.47 | 86.41 | 87.15 | 0.8258 | 0.1512 |
| 2b. 12-Lead ECG 1D-CNN (PTB-XL 500Hz Fold10) | 400 | 0.47 | 72.0 | 0.7929 | 78.68 | 65.52 | 68.89 | 0.7346 | 0.2433 |
| 4. Optical PPG Hybrid (PPG_DATASET) | 32 | 0.38 | 53.12 | 0.5801 | 100.0 | 28.57 | 42.31 | 0.5946 | 0.2396 |
| 4b. Optical PPG + Demographics (PPG_DATASET) | 32 | 0.47 | 56.25 | 0.6364 | 90.91 | 38.1 | 43.48 | 0.5882 | 0.2249 |
| 5. SCG Tri-Axial 1D-CNN (MSCardio Subject-Split) | 144 | 0.41 | 93.06 | 0.9735 | 96.47 | 88.14 | 92.13 | 0.9425 | 0.1975 |
| 6. Retinal U-Net (Fundus-AVSeg Pixels) | 327680 | 0.6 | 96.81 | 0.9703 | 76.47 | 98.75 | 85.29 | 0.8064 | 0.0269 |
| [FUSION] Calibrated Meta-Learner (Held-Out) | 360 | 0.5 | 84.17 | 0.9225 | 82.22 | 86.11 | 85.55 | 0.8385 | 0.1099 |

---

## Generated Artifacts

- **Summary CSV:** [`multimodal_evaluation_summary.csv`](./multimodal_evaluation_summary.csv)
- **ROC Curves:** [`roc_curves_multimodal.png`](./roc_curves_multimodal.png)
- **Confusion Matrices:** [`confusion_matrices_all.png`](./confusion_matrices_all.png)
- **Calibration Plots:** [`calibration_curves.png`](./calibration_curves.png)
- **Metric Comparison:** [`performance_comparison_bar.png`](./performance_comparison_bar.png)
