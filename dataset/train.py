import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeClassifier
from pathlib import Path
import joblib

RANDOM_STATE = 42
DATA = Path(__file__).parent
df = pd.read_csv(DATA / "creditcard.csv")
OUT_DIR = DATA / "outputS"
OUT_DIR.mkdir(exist_ok=True)

# 2. Exploratory Data Analysis
print("Shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
counts = df["Class"].value_counts()
print("\nClass distribution:\n", counts)
print(f"Fraud percentage: {counts[1] / len(df) * 100:.3f}%")

df = df.drop_duplicates().reset_index(drop=True)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.countplot(x="Class", data=df, ax=ax[0])
ax[0].set_title("Class distribution (0 = Normal, 1 = Fraud)")
ax[0].set_yscale("log")
sns.boxplot(x="Class", y="Amount", data=df, ax=ax[1], showfliers=False)
ax[1].set_title("Transaction amount by class")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/01_eda.png", dpi=150)
plt.close()

# 3. Preprocessing
# RobustScaler is used because Amount has heavy outliers.
scaler = RobustScaler()
df[["Time", "Amount"]] = scaler.fit_transform(df[["Time", "Amount"]])

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

# 4. Models  (class imbalance handled with class weights)
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=6, class_weight="balanced", random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=150, max_depth=12, class_weight="balanced_subsample",
        n_jobs=-1, random_state=RANDOM_STATE,
    ),
    "Gradient Boosting": HistGradientBoostingClassifier(
        class_weight="balanced", random_state=RANDOM_STATE
    ),
}
# 5. Train and evaluate
results = []#list to store results for each model
probas = {}#dictionary to store fraud probabilities for each model

for name, model in models.items():
    print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    probas[name] = proba

    print(classification_report(y_test, pred, digits=4))
    rep = classification_report(y_test, pred, output_dict=True)["1"]
    results.append({
        "Model": name,
        "Precision": rep["precision"],
        "Recall": rep["recall"],
        "F1": rep["f1-score"],
        "ROC-AUC": roc_auc_score(y_test, proba),
        "PR-AUC": average_precision_score(y_test, proba),
    })

    cm = confusion_matrix(y_test, pred)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
    plt.title(f"Confusion matrix - {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/cm_{name.replace(' ', '_')}.png", dpi=150)
    plt.close()

results_df = pd.DataFrame(results).sort_values("PR-AUC", ascending=False)
print("\n\nMODEL COMPARISON (fraud class)\n", results_df.round(4).to_string(index=False))
results_df.to_csv(f"{OUT_DIR}/model_comparison.csv", index=False)

# 6. Comparison plots: ROC and Precision-Recall curves
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for name, p in probas.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    ax[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_test, p):.3f})")
    prec, rec, _ = precision_recall_curve(y_test, p)
    ax[1].plot(rec, prec, label=f"{name} ({average_precision_score(y_test, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--")
ax[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
ax[1].set(title="Precision-Recall curve", xlabel="Recall", ylabel="Precision")
ax[0].legend()
ax[1].legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/02_roc_pr_curves.png", dpi=150)
plt.close()

# 7. Feature importance (Random Forest)
rf = models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)[:15]
plt.figure(figsize=(7, 5))
sns.barplot(x=imp.values, y=imp.index, color="steelblue")
plt.title("Top 15 features - Random Forest")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_feature_importance.png", dpi=150)
plt.close()

best = results_df.iloc[0]
print(f"\nBest model by PR-AUC: {best['Model']} "
      f"(Recall={best['Recall']:.3f}, Precision={best['Precision']:.3f}, "
      f"PR-AUC={best['PR-AUC']:.3f})")
print(f"All plots and tables saved in ./{OUT_DIR}/")

joblib.dump(models[best["Model"]], f"{OUT_DIR}/model.joblib")
joblib.dump(list(X.columns), f"{OUT_DIR}/features.joblib")