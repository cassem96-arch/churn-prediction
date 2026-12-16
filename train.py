"""Customer churn prediction - Elliot Cassem
Synthetic telecom-like data generated in code (seeded, reproducible).
Models: Logistic Regression vs Random Forest. Train/test split, ROC-AUC.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, RocCurveDisplay
rng=np.random.default_rng(42); n=5000
tenure=rng.integers(1,72,n); monthly=rng.normal(70,25,n).clip(20,150)
support=rng.poisson(1.2,n); usage=rng.normal(50,20,n).clip(0,120)
contract=rng.choice([0,1,2],n,p=[.5,.3,.2])  # month,1yr,2yr
logit=-1.5-0.04*tenure+0.02*monthly+0.5*support-0.015*usage-0.8*contract
p=1/(1+np.exp(-logit)); churn=(rng.random(n)<p).astype(int)
df=pd.DataFrame({"tenure_months":tenure,"monthly_charges":monthly,"support_calls":support,"usage_gb":usage,"contract_type":contract,"churn":churn})
df.to_csv("data.csv",index=False)
X,y=df.drop(columns="churn"),df["churn"]
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
results={}
for name,model in [("logistic_regression",make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))),
                   ("random_forest",RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=-1))]:
    model.fit(Xtr,ytr); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
    results[name]={"accuracy":round(float(accuracy_score(yte,pred)),4),"roc_auc":round(float(roc_auc_score(yte,prob)),4)}
    print(name,results[name]); print(classification_report(yte,pred))
best=RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=-1).fit(Xtr,ytr)
fig,ax=plt.subplots(1,2,figsize=(10,4))
RocCurveDisplay.from_estimator(best,Xte,yte,ax=ax[0]); ax[0].set_title("ROC Curve (Random Forest)")
imp=pd.Series(best.feature_importances_,index=X.columns).sort_values()
imp.plot.barh(ax=ax[1]); ax[1].set_title("Feature Importance")
plt.tight_layout(); plt.savefig("charts.png",dpi=150)
json.dump(results,open("metrics.json","w"),indent=2); print(results)
