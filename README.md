# Telecom customer churn

By Elliot Cassem — Google Cloud Certified Professional Machine Learning Engineer, Microsoft PL-300.

Which customers should a telecom retention team contact first, and which account patterns show up among people who leave?

The answer in this sample is specific. Customers on month-to-month fiber plans without tech support churn at **0.5752** (1,033 of 1,796). Customers in the first year churn at **0.4744** (1,037 of 2,186). A gradient boosting score, ranked on a held-out test set, recovers **285 of 374** churners at a precision of **0.5357**.

## Data

The file is IBM's public Telco Customer Churn sample: **7,043** customers of a fictional telecommunications company, one row per customer. `Churn = Yes` means the customer left within the last month. IBM published the company as a sample, so these are patterns in that public file, not a live extract from a carrier.

The CSV is stored unmodified at `data/Telco-Customer-Churn.csv`. It comes from the Apache-2.0 repository [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d):

```text
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

SHA-256: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`

`train.py` checks that hash and downloads the URL above only when the file is missing. The license is included as `data/APACHE-2.0.txt`. See `data/README.md`.

| Item | Value |
|---|---|
| Rows in the file | 7,043 |
| Columns | 21 |
| Duplicate customer IDs | 0 |
| Churned | 1,869 |
| Stayed | 5,174 |
| Churn rate | 0.2654 (26.54%) |

`TotalCharges` is stored as text. **11** accounts have a blank bill, tenure 0, and `Churn = No`. The script fills those blanks with 0 because nothing has been billed yet, and keeps the rows. `customerID` is excluded from the model.

Account, service, and demographic fields cover tenure, contract, monthly and total charges, phone and internet products, tech support and other add-ons, payment method, paperless billing, senior-citizen status, partner, and dependents.

## What separates customers who leave

Rates below use all 7,043 rows. Bar labels on the charts are those rates rounded to one decimal place. Tables use the four-decimal rates written to `metrics.json`.

Churned customers have a median tenure of **10.0** months (mean 17.98), against **38.0** months (mean 37.57) for customers who stayed. Their median monthly bill is **$79.65** (mean $74.44), against **$64.43** (mean $61.27).

![Churn rate by contract](figures/churn_by_contract.png)

| Contract | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| Month-to-month | 3,875 | 1,655 | 0.4271 |
| One year | 1,473 | 166 | 0.1127 |
| Two year | 1,695 | 48 | 0.0283 |

![Churn rate by tenure](figures/churn_by_tenure.png)

| Tenure | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| 0–12 months | 2,186 | 1,037 | 0.4744 |
| 13–24 months | 1,024 | 294 | 0.2871 |
| 25–48 months | 1,594 | 325 | 0.2039 |
| 49–72 months | 2,239 | 213 | 0.0951 |

![Churn rate by internet service and tech support](figures/churn_by_service.png)

| Internet service | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| Fiber optic | 3,096 | 1,297 | 0.4189 |
| DSL | 2,421 | 459 | 0.1896 |
| No internet | 1,526 | 113 | 0.0740 |

Among customers who have internet, tech support splits the fiber group in particular:

| Internet | Tech support | Customers | Churned | Churn rate |
|---|---|---:|---:|---:|
| Fiber optic | No | 2,230 | 1,101 | 0.4937 |
| Fiber optic | Yes | 866 | 196 | 0.2263 |
| DSL | No | 1,243 | 345 | 0.2776 |
| DSL | Yes | 1,178 | 114 | 0.0968 |

The overlap of the three high-rate conditions is the priority pool: month-to-month, fiber optic, and no tech support. **1,033 of 1,796** customers in that pool churned (rate **0.5752**). The pool is 1,796 of 7,043 customers (25.50%) and 1,033 of 1,869 churners (55.27%).

![Churn rate by payment method](figures/churn_by_payment.png)

| Payment method | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| Electronic check | 2,365 | 1,071 | 0.4529 |
| Mailed check | 1,612 | 308 | 0.1911 |
| Bank transfer (automatic) | 1,544 | 258 | 0.1671 |
| Credit card (automatic) | 1,522 | 232 | 0.1524 |

Gender barely moves: female 0.2692 (939 of 3,488) and male 0.2616 (930 of 3,555). Senior customers have a higher raw rate, 0.4168 (476 of 1,142) versus 0.2361 (1,393 of 5,901). The model section shows that the score does not rely on either field once contract and tenure are available.

## Method

`train.py` is the rerunnable pipeline. `analysis.ipynb` calls the same functions.

1. Stratified 80/20 split, `random_state=42`. Training has 5,634 customers (1,495 churned). The test set has 1,409 customers (374 churned). Both splits have churn rate 0.2654.
2. Preprocessing sits inside the model pipeline, so the scaler and one-hot encoder fit on training folds only. Tenure, monthly charges, and total charges are standardized. Senior-citizen status passes through as 0/1. The other fields are one-hot encoded.
3. Three model families, each with class weighting (`balanced`, or `balanced_subsample` for the forest):
   - Logistic regression, `C` in {0.1, 1, 3}
   - Random forest, 300 trees, `min_samples_leaf=5`, `max_depth` in {8, 16, unlimited}
   - Histogram gradient boosting, 200 iterations, `min_samples_leaf=20`, `l2_regularization=0.1`, early stopping off, `max_depth` in {3, 5} and `learning_rate` in {0.05, 0.1}
4. The chosen setting in each family is the one with the highest mean ROC-AUC on a stratified 5-fold shuffle of the training set (`random_state=42`). Ties would go to the lower fold standard deviation. The family with the highest training CV ROC-AUC is the selected model. The test set is not used for that choice.
5. The contact threshold maximizes F1 on out-of-fold training probabilities, over 0.05–0.95 in steps of 0.01. Ties go to higher recall, then to the lower threshold. Precision, recall, F1, and the confusion matrix below use that threshold. ROC-AUC does not.

A majority-class baseline predicts that every customer stays. Its accuracy equals the share of stayers, and its recall is zero. That is the right floor for a 26.54% event.

## Results

Metrics are from one executed run of `python train.py` on Python 3.12.3 with the versions in `requirements.txt`. A second run produced the same `metrics.json`.

Training cross-validation chose gradient boosting (`max_depth=3`, `learning_rate=0.05`). Its CV ROC-AUC is 0.8480, with a fold standard deviation of 0.0124. Random forest is 0.8476 (std 0.0106) and logistic regression is 0.8461 (std 0.0140). The gaps are smaller than the fold-to-fold spread, so the three scores are close. On the test set, random forest's ROC-AUC is 0.8430, gradient boosting's is 0.8427, and logistic regression's is 0.8413.

| Model | Chosen settings | CV ROC-AUC | Fold std | Train ROC-AUC | Test ROC-AUC |
|---|---|---:|---:|---:|---:|
| Logistic regression | C = 3 | 0.8461 | 0.0140 | 0.8494 | 0.8413 |
| Random forest | max depth 8 | 0.8476 | 0.0106 | 0.8941 | 0.8430 |
| Gradient boosting | depth 3, learning rate 0.05 | 0.8480 | 0.0124 | 0.8750 | 0.8427 |

Deeper forests did worse in training CV (depth 16: 0.8448, unlimited depth: 0.8446). The faster boosting learning rate and the deeper trees also scored lower; the weakest boosting setting, depth 5 and learning rate 0.1, had CV ROC-AUC 0.8376.

Test-set classification at each model's own F1 threshold:

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | Accuracy | Confusion matrix [[TN, FP], [FN, TP]] |
|---|---:|---:|---:|---:|---:|---:|---|
| Majority class (always stay) | — | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.7346 | [[1035, 0], [374, 0]] |
| Logistic regression | 0.60 | 0.5408 | 0.7086 | 0.6134 | 0.8413 | 0.7630 | [[810, 225], [109, 265]] |
| Random forest | 0.51 | 0.5317 | 0.7620 | 0.6264 | 0.8430 | 0.7587 | [[784, 251], [89, 285]] |
| **Gradient boosting** | **0.55** | **0.5357** | **0.7620** | **0.6291** | **0.8427** | **0.7615** | **[[788, 247], [89, 285]]** |

![Test-set ROC curves](figures/roc_curves.png)

![Gradient boosting confusion matrix](figures/confusion_matrix.png)

At threshold 0.55 the gradient boosting list flags 532 of 1,409 test customers: 285 who churned and 247 who stayed. It misses 89 churners. Out-of-fold F1 on the training data was 0.6406, and test F1 is 0.6291.

The same model at the default 0.50 threshold has precision 0.5156, recall 0.7941, F1 0.6253, and accuracy 0.7473, with confusion matrix [[756, 279], [77, 297]]. Use 0.50 when missing a churner is more costly than an extra contact. Use 0.55 when the offer is expensive enough that the F1 balance matters. The file has no offer cost, so F1 is the pre-set operating rule, not a dollar optimum.

Accuracy only rises from 0.7346 to 0.7615 against the majority baseline. Recall is the operational change: the baseline catches none of the 374 test churners, and the selected list catches 285.

Logistic regression's train and test ROC-AUC (0.8494 and 0.8413) sit closer together than the forest's (0.8941 and 0.8430). The logistic model is the one to read when the team wants a coefficient. Its test ROC-AUC of 0.8413 is the trade for that reading.

## What the model uses

Permutation importance shuffles one raw column at a time on the test set, after the model was selected, and records the drop in ROC-AUC. Twenty repeats, `random_state=42`.

![Feature drivers](figures/feature_drivers.png)

| Feature | Mean drop in test ROC-AUC | Std across repeats |
|---|---:|---:|
| Contract | 0.0843 | 0.0065 |
| tenure | 0.0712 | 0.0050 |
| InternetService | 0.0092 | 0.0031 |
| OnlineSecurity | 0.0055 | 0.0014 |
| PaymentMethod | 0.0041 | 0.0013 |
| TechSupport | 0.0040 | 0.0019 |
| MonthlyCharges | 0.0038 | 0.0024 |
| TotalCharges | 0.0038 | 0.0016 |

Contract and tenure carry the score. Internet service, online security, payment method, and tech support are smaller. Monthly charges and total charges add little once the plan and the tenure are known. Gender (0.0002) and SeniorCitizen (0.0011) barely move the test ROC-AUC. The senior raw-rate gap is real, and the scoring model does not use age as a separate signal.

A reference-coded logistic regression, fit on the same training rows with the selected `C=3`, turns the same story into odds ratios. Numeric coefficients are per one training-set standard deviation (tenure 24.5666 months, monthly charges 30.1354). Category coefficients are versus the level left out by `OneHotEncoder(drop="first")`.

| Contrast | Coefficient | Odds ratio |
|---|---:|---:|
| Fiber optic versus DSL | 1.8060 | 6.0863 |
| Two-year contract versus month-to-month | -1.4305 | 0.2392 |
| Monthly charges, per +1 standard deviation | -1.2570 | 0.2845 |
| Tenure, per +1 standard deviation | -1.1758 | 0.3086 |
| One-year contract versus month-to-month | -0.7242 | 0.4847 |
| Electronic check versus bank transfer (automatic) | 0.4003 | 1.4923 |

The monthly-charge coefficient points down while the raw bills point up: churned customers pay more ($74.44 versus $61.27). Fiber and the streaming add-ons already account for the expensive plans, and total charges overlap tenure times the monthly bill. Several "No internet service" dummies repeat `InternetService = No`, so those individual coefficients are a poor place to read a cause. The segment rates and the permutation ranking are the features the retention plan should follow. The full coefficient list, including those collinear terms, is in `metrics.json`.

`charts.png` collects the contract rates, tenure rates, ROC curves, and feature drivers on one page.

## Retention recommendations

These are associations in the sample. Customers who already chose a two-year contract differ from customers who would be offered one.

1. **Call the month-to-month fiber accounts that do not have tech support first.** That pool is 1,796 customers and 1,033 churners (rate 0.5752), which is 55.27% of everyone who churned.
2. **Put a save step on the first-year path.** Customers with tenure of 0–12 months churn at 0.4744 (1,037 of 2,186). The median tenure among churners is 10.0 months.
3. **Offer a term commitment when a month-to-month plan renews.** Held rates are 0.4271 on month-to-month, 0.1127 on one-year, and 0.0283 on two-year. Quote the month-to-month rate as the group to approach. The two-year rate describes people who already accepted that contract.
4. **Attach a tech-support trial to new fiber sales.** Fiber without support churns at 0.4937 (1,101 of 2,230). Fiber with support churns at 0.2263 (196 of 866).
5. **Review electronic-check payers.** Their churn rate is 0.4529 (1,071 of 2,365), against 0.1671 for automatic bank transfer and 0.1524 for automatic credit card. Use the payment method as a queue flag.
6. **Size the contact list from the score, then set the threshold from the offer cost.** At 0.55 the test list has precision 0.5357 and recall 0.7620 (285 hits, 247 extra contacts, 89 misses). At 0.50 recall rises to 0.7941 and precision falls to 0.5156. Gender and senior status are weak scoring features here, so they are poor rules for who gets the offer.

## Limits

The company in the file is fictional, and the rates are not an effect of changing a contract, a price, or a support plan. Total charges overlap tenure and the monthly bill. Model choice used one stratified split plus training-set cross-validation. The test ROC-AUCs are 0.8413, 0.8427, and 0.8430. A live program would rebuild the threshold from the cost of a contact and the value of a saved account, which this file does not contain.

## Run it

From the repository root, with Python 3.12:

```bash
pip install -r requirements.txt
python train.py
```

The script writes `metrics.json`, `charts.png`, and the files in `figures/`. Every number in this README is taken from that run.

`analysis.ipynb` is the same pipeline with the tables and charts inline. Rerun it from the repository root with Jupyter. The published notebook outputs match `metrics.json`.
