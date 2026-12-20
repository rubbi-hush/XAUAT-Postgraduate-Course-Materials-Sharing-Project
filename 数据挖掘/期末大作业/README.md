# COMP4318/5318 Assignment 2 - BloodMNIST

This workspace contains the complete four-model BloodMNIST experiment, the
executed Jupyter Notebook, and the final Springer-style report.

## Submission files

Replace `SID1` and `SID2` in the filenames with the two student IDs before
submission:

- `A2-report-SID1-SID2.pdf` - final report (body: 9 pages; references and
  appendix are separate)
- `a2-code-SID1-SID2.ipynb` - executed notebook with preserved outputs
- `a2-code-SID1-SID2.pdf` - PDF export of the executed notebook
- `a2-code-SID1-SID2.py` - plain Python version of the notebook source

## Dataset

The official MedMNIST v2 BloodMNIST archive is stored at:

`data/bloodmnist.npz`

The separate Canvas archive mentioned in the brief was not present in the
workspace, so the official MedMNIST v2 release was used. This limitation is
stated transparently in the report.

## Reproduce

Run the Python source:

```powershell
python a2-code-SID1-SID2.py
```

Rebuild and execute the notebook:

```powershell
python src/build_notebook.py --source src/notebook_source.py --output a2-code-SID1-SID2.ipynb
```

Rebuild the report using the bundled Python runtime that includes ReportLab:

```powershell
& 'C:\Users\hush\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' src/build_report.py
```

## Main test results

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| CNN | 0.9410 | 0.9334 |
| RBF-SVM | 0.8720 | 0.8567 |
| MLP | 0.8448 | 0.8255 |
| Random forest | 0.8372 | 0.8084 |

Tuning tables, predictions, metrics, and the machine-readable summary are in
`results/`; all report figures are in `figures/`.
