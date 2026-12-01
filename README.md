# UR3 Collaborative Robot Fault Monitoring

**Research:** Machine Learning-Based Fault Detection and Risk-Aware Monitoring of Collaborative Industrial Robots  
**Focus:** Mechatronics Engineering · Intelligent Control and Instrumentation · Embedded Artificial Intelligence  
**Dataset:** [UR3 CobotOps, UCI Machine Learning Repository (ID 963)](https://archive.ics.uci.edu/dataset/963/ur3+cobotops) · [DOI:10.24432/C5J891](https://doi.org/10.24432/C5J891)

This repository contains the **complete Python and Google Colab code**, experimental configurations, actual UCI-based research outputs (CSV tables and publication figures), saved models, and a manuscript draft. It supports reproducibility of the related conference study.

> **Important:** This is a retrospective, **same-observation fault-detection** study. It does **not** demonstrate advance fault forecasting, real-time deployment, closed-loop robot control, or a safety-certified alarm. The decision-support warning thresholds are advisory and must never bypass a robot's certified protective stops or emergency interlocks.

## Quick start: Google Colab (recommended)

1. Open [Google Colab](https://colab.research.google.com/).
2. Choose **File → Open notebook → GitHub**, enter your repository URL, and select `UR3_Cobot_Fault_Detection_Colab.ipynb`. Alternatively upload the notebook file directly.
3. Select **Runtime → Run all**. The notebook installs UCI access packages and downloads the original dataset automatically when available.
4. If UCI downloads fail, obtain `dataset_02052023.xlsx` from the official dataset page, upload it into the Colab runtime, and set `INPUT_FILE = '/content/dataset_02052023.xlsx'` in the notebook's last execution cell.
5. Download `UR3_Cobot_Fault_Results.zip` after successful execution.

The notebook contains all experimental stages and does not need the manuscript to execute.

## Quick start: local Python

```bash
python -m pip install -r requirements.txt
python UR3_Cobot_Fault_Detection.py
```

If you already downloaded the official dataset:

```bash
python UR3_Cobot_Fault_Detection.py --input dataset_02052023.xlsx
```

The script saves a `UR3_Cobot_Fault_Results/` directory and a generated `UR3_Cobot_Fault_Results.zip`. The script needs access to the original UCI data (online or supplied by `--input`).

## What was evaluated

- **Tasks:** recorded protective-stop (`Robot_ProtectiveStop`) and grip-loss (`grip_lost`) event detection, as separate binary classification problems.
- **Inputs:** 19 joint/gripper measurement channels (currents, temperatures, speeds, and tool/gripper current). The fault labels and operation-cycle ID are excluded from model features.
- **Splitting:** complete operation cycles assigned to training (4,404 records), validation (1,463 records), or held-out test (1,488 records). This reduces cycle-level leakage; independent session-level generalisation was not tested.
- **Models:** prior-only baseline, logistic regression, random forest, extra trees, and histogram gradient boosting. Model selection used validation average precision (PR-AUC).
- **Additional analyses:** feature permutation importance, sensor-group ablation, validation-tuned advisory warning thresholds, simulated feature noise/missingness, and cycle-group bootstrap intervals.

## Verified independent-test snapshot

| Task and decision rule | Accuracy | Precision | Recall | PR-AUC | False alarms | Missed events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Protective stop, 0.50 threshold | 96.84% | 63.64% | 26.42% | 0.5930 | 8 | 39 |
| Protective stop, validation-tuned 0.15 | 95.36% | 42.98% | 92.45% | 0.5930 | 65 | 4 |
| Grip loss, 0.50 threshold | 97.58% | 81.82% | 20.93% | 0.4373 | 2 | 34 |
| Grip loss, validation-tuned 0.15 | 93.48% | 24.04% | 58.14% | 0.4373 | 79 | 18 |

The reported warning penalties use **hypothetical** false-negative-to-false-positive cost ratios (8:1 for protective stops, 5:1 for grip loss), not measured financial costs or a certified safety assessment. All numerical values above are derived from `results/tables/Table_8_Test_Warning_Comparison.csv`.

## Repository contents

```text
UR3-Cobot-Fault-Monitoring/
├── README.md                         # This overview and reproducibility guidance
├── UR3_Cobot_Fault_Detection_Colab.ipynb
├── UR3_Cobot_Fault_Detection.py
├── requirements.txt
├── .gitignore
├── GITHUB_UPLOAD_INSTRUCTIONS.md
├── DATASET_AND_LICENSE_NOTES.md
├── docs/
│   ├── RESEARCH_PROTOCOL.md
│   └── Reference_Verification_Report.pdf
├── paper/
│   ├── UR3_Cobot_Conference_Paper.docx
│   └── UR3_Cobot_Conference_Paper.pdf
└── results/
    ├── experiment_summary.json
    ├── DATASET_SOURCE.txt
    ├── READ_ME_RESULTS.txt
    ├── figures/                 # 11 experimental figures
    ├── tables/                  # All published outputs and supporting CSV records
    └── models/                  # Two trained joblib model files
```

The `paper/` directory is a **draft manuscript with author/repository placeholders**; review it before making the repository public or submitting the paper. The verified reference audit is in `docs/`.

## Dataset citation and credit

Tyrovolas, M., Aliev, K., Antonelli, D., and Stylios, C., **UR3 CobotOps**, UCI Machine Learning Repository, 2024. DOI: [10.24432/C5J891](https://doi.org/10.24432/C5J891). Dataset licence: **Creative Commons Attribution 4.0 International (CC BY 4.0)** according to the UCI source.

The full original dataset is **not** redistributed here; the code fetches it from UCI or accepts an official locally downloaded file. See `DATASET_AND_LICENSE_NOTES.md`.

## Software environment, limitations and cautions

- Python 3.10+ is recommended; install from `requirements.txt`. Library version lower bounds are provided, not a fully frozen environment. For strict replication, capture your environment with `pip freeze` after a successful run.
- Models stored as `joblib`/pickle can execute code when deserialised. **Load only model files you trust.**
- Reported robustness results use **synthetic** feature perturbations, not injected physical hardware faults.
- The public UCI source describes a specific experimental robot; the results do not establish performance on other robots or production installations.
- It is not confirmed that session-level records are fully independent. The dataset does not support quantifying warning lead time.

## Reproducing the paper

The editable paper and review PDF are in `paper/`. Run the notebook or script, open the generated CSV files, and compare with the included outputs under `results/`. The numerical headline metrics appear in `Table_8_Test_Warning_Comparison.csv`; model selection and sensor-ablation values are in `Table_5_Model_Selection.csv` and `Table_11_Selected_Sensor_Ablation_Test.csv`.

## Attribution and repository ownership

Authors, affiliations and GitHub username are intentionally not invented. Replace the placeholder URL in the manuscript with the actual repository URL after publishing this repository. **No license has been granted for this code by default**; choose and add a repository LICENSE file if you want third parties to have explicit redistribution rights. See `DATASET_AND_LICENSE_NOTES.md`.
