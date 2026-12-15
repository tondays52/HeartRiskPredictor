# CardioRisk AI: Real Held-Out Empirical Performance Report

**Architecture:** 6-Modality Physiological Fusion with Calibrated Stacking Meta-Learner  
**Evaluation Policy:** Strict held-out / patient-stratified splits (including Fundus_CIMT_2903 & PPG-BP + PPG_DATASET)

---

| Modality | N_Test | Threshold | Accuracy (%) | ROC-AUC | Sensitivity/Recall (%) | Specificity (%) | Precision (%) | F1-Score | Brier Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Tabular Classifier (Kaggle CVD) | 13734 | 0.5 | 72.99 | 0.8004 | 69.06 | 76.84 | 74.49 | 0.7167 | 0.1814 |
| 3. Heart Sound 2D-CNN (CinC 2016) | 486 | 0.43 | 86.42 | 0.947 | 91.0 | 85.23 | 61.49 | 0.7339 | 0.0826 |
| 2. 12-Lead ECG 1D-CNN (PTB-XL 100Hz Fold10) | 800 | 0.47 | 80.62 | 0.8961 | 68.75 | 94.57 | 93.69 | 0.7931 | 0.1512 |
| 4. Optical PPG Hybrid+Demo (PPG-BP + PPG_DATASET) | 70 | 0.51 | 72.86 | 0.8318 | 93.1 | 58.54 | 61.36 | 0.7397 | 0.2065 |
| 5. SCG Tri-Axial 1D-CNN (MSCardio Subject-Split) | 144 | 0.41 | 93.06 | 0.9735 | 96.47 | 88.14 | 92.13 | 0.9425 | 0.1975 |
| 6. Retinal CIMT CNN (Fundus_CIMT_2903 Patient Test) | 100 | 0.63 | 79.0 | 0.874 | 86.0 | 72.0 | 75.44 | 0.8037 | 0.1595 |
| [FUSION] Calibrated Meta-Learner (All-6 Held-Out) | 360 | 0.5 | 89.44 | 0.9573 | 88.89 | 90.0 | 89.89 | 0.8939 | 0.0798 |
