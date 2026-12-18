import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve



# Load the files created by part 1
X = pd.read_csv("X_clean.csv")
y = pd.read_csv("y.csv").squeeze("columns")

X = X.drop(columns=["SEX", "EDUCATION", "MARRIAGE"])

print(X.shape)
print(y.value_counts(normalize=True)) 

# 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Standardize
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# PCA
pca = PCA(n_components=0.85)
X_train_pca = pca.fit_transform(X_train_sc)
X_test_pca = pca.transform(X_test_sc)

k = pca.n_components_
print("Components kept:", k)
print("Variance kept:", pca.explained_variance_ratio_.sum())

def evaluate(model, Xtr, Xte):
    start = time.perf_counter()
    model.fit(Xtr, y_train) 
    train_time = time.perf_counter() - start

    pred = model.predict(Xte) 
    proba = model.predict_proba(Xte)[:, 1]

    scores = {"accuracy": accuracy_score(y_test, pred),
              "F1": f1_score(y_test, pred),
              "AUC": roc_auc_score(y_test, proba),
              "train_time_s": train_time}
    return scores, proba

lr_scores, lr_proba = evaluate(LogisticRegression(max_iter=1000), X_train_sc, X_test_sc)
lr_pca_scores, lr_pca_proba = evaluate(LogisticRegression(max_iter=1000), X_train_pca, X_test_pca)

print("Without PCA:", lr_scores)
print("With PCA:   ", lr_pca_scores)

def compute_vif(data, names):
    values = []
    for j in range(data.shape[1]):
        target = data[:, j]
        others = np.delete(data, j, axis=1) 
        model = LinearRegression().fit(others, target)
        r2 = model.score(others, target)
        values.append(1 / (1 - r2))
    return pd.Series(values, index=names).round(2)

print(compute_vif(X_train_sc, X.columns).sort_values(ascending=False))
print(compute_vif(X_train_pca, [f"PC{i+1}" for i in range(k)]))

def evaluate_knn(Xtr, Xte):
    model = KNeighborsClassifier(n_neighbors=5, algorithm="brute")
    model.fit(Xtr, y_train)

    start = time.perf_counter()
    proba = model.predict_proba(Xte)[:, 1]
    pred_time = time.perf_counter() - start

    pred = (proba >= 0.5).astype(int)
    scores = {"accuracy": accuracy_score(y_test, pred),
              "F1": f1_score(y_test, pred),
              "AUC": roc_auc_score(y_test, proba),
              "predict_time_s": pred_time}
    return scores, proba

knn_scores, knn_proba = evaluate_knn(X_train_sc, X_test_sc)
knn_pca_scores, knn_pca_proba = evaluate_knn(X_train_pca, X_test_pca)

print("KNN without PCA:", knn_scores)
print("KNN with PCA:   ", knn_pca_scores)

# Comparison table
table = pd.DataFrame({
    "LogReg without PCA": lr_scores,
    "LogReg with PCA": lr_pca_scores,
    "KNN without PCA": knn_scores,
    "KNN with PCA": knn_pca_scores,
}).T.round(3)

print(table.fillna("-"))
table.to_csv("comparison_results.csv")

# ROC curves
curves = {"LogReg without PCA": lr_proba, "LogReg with PCA": lr_pca_proba,
          "KNN without PCA": knn_proba, "KNN with PCA": knn_pca_proba}

plt.figure(figsize=(8, 6))
for name, proba in curves.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, proba):.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curves: with and without PCA")
plt.legend()
plt.savefig("05_roc_curves.png", dpi=150)
plt.show()