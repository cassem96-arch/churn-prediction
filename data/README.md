# Telco Customer Churn sample

`Telco-Customer-Churn.csv` is IBM's public sample of 7,043 customers from a
fictional telecommunications company. Each row is one customer. `Churn = Yes`
means the customer left within the last month.

The file in this folder is the unmodified CSV from the Apache-2.0 repository
[IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d):

```text
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

SHA-256: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`

`train.py` checks this hash before fitting. If the file is missing, the script
downloads that URL and accepts the file only when the hash matches. The Apache
License, Version 2.0, is included as `APACHE-2.0.txt`.
