# Soft-voting-ECG-ensemble (archived)

> **Note (December 2026): this repository is archived and no longer maintained.**
> It holds the original version of this project. Two problems were found later:
> the model labelled "SRU" in the notebook was actually built with a GRU layer, and
> all results come from a single training run on a beat-level split, in which the
> same patients appear in training and test data.
>
> The revised and corrected study, with a real SRU, five seeds per model, significance
> tests, a replication on a second machine and an inter-patient evaluation, is here:
> **https://github.com/samratadityakpd/ecg-ensemble-benchmark**
>
> Please use the new repository for any further work.

---

Deep learning models (GRU, LSTM, 1D-CNN and an intended SRU) for ECG heartbeat
classification on the MIT-BIH Arrhythmia Database, combined with a soft-voting ensemble.

## Dataset

This project used the pre-processed MIT-BIH beat files from the Kaggle
[ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
(`mitbih_train.csv`, `mitbih_test.csv`). The files are no longer stored in this
repository; download them from Kaggle and place them next to the notebook.
The underlying database (48 half-hour two-lead ECG recordings from 47 subjects) is
available from [PhysioNet](https://physionet.org/content/mitdb/).

## Models

- **GRU** (Gated Recurrent Unit)
- **LSTM** (Long Short-Term Memory)
- **1D-CNN** (one-dimensional convolutional network)
- **"SRU"**: intended to be a Simple Recurrent Unit, but implemented with a GRU layer
  in the notebook (see the note above). The revised repository contains a correct SRU.

A soft-voting ensemble averages the class probabilities of the four models and picks
the class with the highest average.

## Original results (single run)

Classification report of the ensemble on the Kaggle test file, from one training run.
These numbers are kept for the record only; see the revised study for results over
five seeds and on unseen patients.

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 (N) | 0.98 | 1.00 | 0.99 | 18117 |
| 1 (S) | 0.99 | 0.57 | 0.72 | 556 |
| 2 (V) | 0.97 | 0.94 | 0.96 | 1448 |
| 3 (F) | 0.92 | 0.64 | 0.75 | 162 |
| 4 (Q) | 1.00 | 0.98 | 0.99 | 1608 |
| **Accuracy** |  |  | **0.98** | **21891** |
| **Macro avg** | 0.97 | 0.82 | 0.88 | 21891 |
| **Weighted avg** | 0.98 | 0.98 | 0.98 | 21891 |

Accuracy is dominated by normal beats (class 0), and recall on supraventricular (1)
and fusion (3) beats is much lower.

## Running the original notebook

```bash
git clone https://github.com/samratadityakpd/Soft-voting-ECG-ensemble.git
cd Soft-voting-ECG-ensemble
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook ECG_classification_ensemble.ipynb
```

The pinned package versions are in `requirements.txt`.

## License

MIT License, see [LICENSE](LICENSE). The dataset is not part of this repository and
remains under its own licence.

## Acknowledgements

The creators of the MIT-BIH Arrhythmia Database and PhysioNet, Kachuee et al. for the
Kaggle beat files, and the developers of PyTorch, NumPy, pandas, scikit-learn,
Matplotlib, seaborn, Plotly and mlxtend.
