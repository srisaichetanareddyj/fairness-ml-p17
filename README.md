# Fairness in Machine Learning (P17)

Detecting and mitigating unfairness in classifiers on the Adult and German Credit datasets, with sex as the protected attribute.

## What this does
- Models: logistic regression, decision tree (depth 5)
- Methods: baseline, reweighing, Feldman disparate impact remover (simplified, numeric features only), Agarwal reductions (demographic parity), Hardt equalized odds post-processing
- Metrics: accuracy, disparate impact, demographic parity difference, equal opportunity difference
- Evaluates train vs. held-out fairness (Adult: 5 splits, German Credit: 10 splits)

## Files
- `run_all.py`: runs all experiments, writes `results.csv` and the four `gap_*.png` plots
- `gaps.py`: computes the train-to-test generalization gaps from `results.csv`
- `results.csv`: raw results from the run used in the report
- `gap_*.png`: train vs. test fairness plots

## How to run
```
pip install scikit-learn fairlearn pandas matplotlib
python run_all.py
python gaps.py
```
Internet access is needed (datasets are downloaded from OpenML). The full run takes several minutes.