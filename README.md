# ML_Group_22

Repository: https://github.com/MohamedTrikiSoftwareEngineer/ML_Group_22

Machine Learning project for NOVA IMS, Group 22. The task is to predict whether a customer will make a repeat purchase in the next 90 days (`repeat_purchase_90d`). Kaggle scores the submissions with F1.

## Team

- Mohamed Triki: Naive Bayes and SVM notebooks
- Wael Farhat: Random Forest notebook
- Gustavo Carvalho: KNN and Logistic Regression notebooks

## Results

We trained five models and compared them with the same protocol: five chronological cross-validation folds with a 90-day gap, fold-safe preprocessing, feature selection and threshold tuning. The table reports the mean F1 across the five folds (CV F1). It does not use the out-of-fold predictions from the final assessment.

| Model | Features | Decision threshold | Mean CV F1 |
|---|---:|---:|---:|
| Logistic Regression | 54 | 0.35 | 0.7637 |
| SVM | 120 | 0.44 | 0.7635 |
| Random Forest | 54 | 0.45 | 0.7629 |
| KNN | 131 | 0.37 | 0.7579 |
| Naive Bayes | 43 | 0.01 | 0.7474 |
| Dummy (most frequent class) | - | - | 0.7207 |

Logistic regression has the highest mean CV F1. The gap to SVM and Random Forest is small, at 0.0001 and 0.0007 F1, which is below the fold-to-fold standard deviation of about 0.02. We selected logistic regression for the final submission because it has the best mean CV F1 and its linear coefficients are easy to explain. The final model uses 54 features, elastic-net regularisation (`C = 1`, `l1_ratio = 0.25`), balanced class weights, the `saga` solver and a threshold of 0.35.

Each model notebook saves its own Kaggle submission CSV when it runs. These files are generated locally and are not stored in the repository. Each one has 986 rows, columns `ID,repeat_purchase_90d`, the IDs in `sample_submission.csv` order and binary predictions.

## Repository layout

```text
.
├── notebooks/
│   ├── Exploration/Group22_Exploration.ipynb
│   ├── KNN/Group22_KNN.ipynb
│   ├── Logistic Regression/Group22_Logistic_Regression.ipynb
│   ├── Naive Bayes/Group22_Naive_Bayes.ipynb
│   ├── Random Forest/Group22_RF.ipynb
│   ├── SVM/Group22_SVM.ipynb
│   └── Open-Ended Section/Group22_Open-Ended_Section.ipynb
├── data/
├── environment.yml
├── requirements.txt
├── .gitignore
└── README.md
```

`artifacts/` is created by the notebooks on each run and is ignored by Git. The generated `*_raw.csv`, `*_clean.csv` and `*_prep.csv` tables in `data/` are also ignored. Git tracks only the four course input files in `data/`.

## What each notebook does

`notebooks/Exploration/Group22_Exploration.ipynb` checks the raw tables: column roles, duplicates, missing values, invalid values, distributions, correlations, customer metadata and drift between train and test. It also writes `data/train_raw.csv`, `data/test_raw.csv` and `data/clientes_raw.csv`. The SVM, Naive Bayes and Random Forest notebooks read those files, so run the exploration notebook first.

Each model folder holds one complete workflow: cleaning, imputation, encoding, scaling, feature selection, hyperparameter search, threshold tuning, assessment and test predictions.

- `KNN/Group22_KNN.ipynb` selects 131 features and tunes `n_neighbors`, `weights` and `metric`.
- `Logistic Regression/Group22_Logistic_Regression.ipynb` trains the selected model on 54 features. It also reports coefficients, odds ratios and the comparison of both feature sets.
- `Naive Bayes/Group22_Naive_Bayes.ipynb` tunes `var_smoothing` and compares a Gaussian model on both feature sets.
- `Random Forest/Group22_RF.ipynb` tunes the tree depth, leaf size, feature share and number of trees.
- `SVM/Group22_SVM.ipynb` compares linear and RBF kernels and runs the grid search plus a random search over preprocessing and SVC settings.

`notebooks/Open-Ended Section/Group22_Open-Ended_Section.ipynb` uses the winning logistic regression for a deeper interpretation: permutation importance, SHAP values, feature effects across purchase history groups, repeat rates, and examples of false positives and false negatives. It does not read other notebook outputs, so it can run after the exploration notebook.

## Running the notebooks

The notebooks already contain their outputs, so GitHub shows the tables and figures without a local run. To reproduce the results, use one of the two environments below. Both use Python 3.14 and pin the same package versions.

### Common first step

```bash
git clone https://github.com/MohamedTrikiSoftwareEngineer/ML_Group_22.git
cd ML_Group_22
```

### Option A: Conda environment

Use this option if you have Anaconda or Miniconda installed. The environment name `ml_group_22` comes from `environment.yml`.

```bash
conda env create -f environment.yml
conda activate ml_group_22
python -m ipykernel install --sys-prefix --name ml_group_22 --display-name "Python (ml_group_22)"
jupyter lab
```

### Option B: Python virtual environment with pip

Use this option if you have Python 3.14 installed and prefer pip. Run the commands for your operating system from the repository root.

Windows:

```bash
py -3.14 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name ml_group_22 --display-name "Python (ml_group_22)"
jupyter lab
```

If the `py` launcher is not available on Windows, use `python -m venv .venv` with Python 3.14 on your PATH.

macOS and Linux:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name ml_group_22 --display-name "Python (ml_group_22)"
jupyter lab
```

Both options register the same Jupyter kernel, `Python (ml_group_22)`. The notebooks store this kernel name in their metadata, so Jupyter should select it automatically. If Jupyter asks for a kernel, choose `Python (ml_group_22)`. Use only one option. The `.venv` folder is ignored by Git.

### Run order

Keep Jupyter open at the repository root. Each notebook finds the repository root by moving up from its folder until it sees `data/train.csv`, so you can open notebooks from the file browser without changing directory. In Jupyter, use Kernel > Restart Kernel and Run All Cells for each notebook.

1. Open `notebooks/Exploration/Group22_Exploration.ipynb` and run all cells. This notebook writes `data/train_raw.csv`, `data/test_raw.csv` and `data/clientes_raw.csv`, which three model notebooks need.
2. Open any model notebook and run all cells: KNN, Logistic Regression, Naive Bayes, Random Forest or SVM.
3. Open `notebooks/Open-Ended Section/Group22_Open-Ended_Section.ipynb` and run all cells. It only needs the files in `data/`.

### Outputs and runtime

Every notebook creates its own folder under `artifacts/` for figures, logs, features and metrics. The model notebooks also write a Kaggle submission CSV to a local output folder. Both folders are ignored by Git. The exploration notebook writes the generated raw CSV copies into `data/`, and those files are ignored as well. Existing outputs in the notebooks can be overwritten safely.

On a laptop CPU, the SVM notebook takes about 1 hour 40 minutes because each SVC fit with `probability=True` runs internal cross-validation, and the random search scores 40 settings over five folds. The other model notebooks take about 20 to 30 minutes each. The exploration notebook finishes in under a minute, and the open-ended notebook is shorter than the model notebooks.

## Reproducibility

- `RANDOM_STATE = 42` is fixed wherever a model or search uses randomness.
- The validation uses `TimeSeriesSplit` with five folds and a 90-day gap between the training window and the validation window. The folds are ordered by `purchase_date`.
- The test set is used only for transformation and prediction. Fitting happens on training data or on the training part of each fold.
- `environment.yml` and `requirements.txt` carry exact version pins. A different scikit-learn or numpy version can change probabilities, threshold choices and the submission file.
