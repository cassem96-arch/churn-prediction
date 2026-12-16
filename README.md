# Customer Churn Prediction
By Elliot Cassem — Google Cloud Certified Professional Machine Learning Engineer, Microsoft PL-300.

Predict which telecom customers will churn from tenure, charges, support calls, usage, and contract type.

## Data
5,000 synthetic customers, 15% churn, generated in `train.py` with a fixed seed (fully reproducible, no external download). Saved to `data.csv`.

## Method
- 80/20 train/test split (stratified for classification)
- Two models compared with scikit-learn
- Metrics saved to `metrics.json`, charts in `charts.png`

## Results (test set)
| Model | accuracy | roc_auc |
|---|---|---|
| logistic_regression | 0.855 | 0.8047 |
| random_forest | 0.857 | 0.7106 |

![Charts](charts.png)

## Run
```bash
pip install -r requirements.txt
python train.py
```

## Next steps
Tune thresholds/hyperparameters, add cross-validation, try gradient boosting, and test on a real public dataset.
