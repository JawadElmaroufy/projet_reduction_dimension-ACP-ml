import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. Chargement
df = pd.read_csv('Data/UCI_Credit_Card.csv')
print("Shape:", df.shape)

# Séparation X et y (suppression de ID)
y = df['default.payment.next.month']
X = df.drop(columns=['ID', 'default.payment.next.month'])

# Sélection des variables quantitatives / ordinales pour l'ACP
# (On exclut SEX, EDUCATION, MARRIAGE qui sont purement catégorielles)
X_num = X.drop(columns=['SEX', 'EDUCATION', 'MARRIAGE'])

# Export pour Personne 3 (sur toutes les variables propres)
X.to_csv('X_clean.csv', index=False)
y.to_csv('y.csv', index=False)

# 2. Heatmap de corrélation
plt.figure(figsize=(14, 10))
sns.heatmap(X_num.corr(), cmap='coolwarm', annot=False, vmin=-1, vmax=1)
plt.title('Matrice de corrélation (Multicolinéarité des BILL_AMT)')
plt.tight_layout()
plt.savefig('01_heatmap_correlation.png', dpi=150)
plt.show()

# 3. Standardisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_num)

# 4. ACP
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

var_ratio = pca.explained_variance_ratio_
cum_var = np.cumsum(var_ratio)
eigenvalues = pca.explained_variance_

# Scree Plot + Variance cumulée
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.bar(range(1, len(var_ratio)+1), var_ratio*100, alpha=0.6, label='Variance expliquée (%)')
ax1.set_xlabel('Composantes principales')
ax1.set_ylabel('Variance expliquée (%)')

ax2 = ax1.twinx()
ax2.plot(range(1, len(cum_var)+1), cum_var*100, color='red', marker='o', label='Variance cumulée (%)')
ax2.axhline(y=80, color='green', linestyle='--', label='Seuil 80%')
ax2.set_ylabel('Variance cumulée (%)')
plt.title('Scree Plot & Variance Cumulée (ACP)')
fig.legend(loc='center right', bbox_to_anchor=(0.88, 0.5))
plt.savefig('02_scree_plot.png', dpi=150)
plt.show()

# Critère de Kaiser (lambda > 1)
k_kaiser = np.sum(eigenvalues > 1)
print(f"Nombre d'axes (Kaiser lambda > 1) : {k_kaiser}")
print(f"Variance expliquée par PC1 + PC2 : {cum_var[1]*100:.2f}%")

# 5. Cercle des corrélations (PC1 vs PC2)
loadings = pca.components_.T * np.sqrt(eigenvalues)
plt.figure(figsize=(9, 9))
circle = plt.Circle((0, 0), 1, color='navy', fill=False, linestyle='--')
plt.gca().add_artist(circle)

for i, col in enumerate(X_num.columns):
    plt.arrow(0, 0, loadings[i, 0], loadings[i, 1], color='red', alpha=0.6, head_width=0.02)
    plt.text(loadings[i, 0]*1.08, loadings[i, 1]*1.08, col, fontsize=9, ha='center', va='center')

plt.axhline(0, color='grey', lw=0.8)
plt.axvline(0, color='grey', lw=0.8)
plt.xlim(-1.15, 1.15)
plt.ylim(-1.15, 1.15)
plt.xlabel(f'PC1 ({var_ratio[0]*100:.1f}%)')
plt.ylabel(f'PC2 ({var_ratio[1]*100:.1f}%)')
plt.title('Cercle des corrélations (PC1 - PC2)')
plt.grid(True, alpha=0.3)
plt.savefig('03_cercle_correlations.png', dpi=150)
plt.show()

# 6. Projection des individus (PC1 vs PC2)
plt.figure(figsize=(9, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='coolwarm', alpha=0.3, s=10)
plt.xlabel(f'PC1 ({var_ratio[0]*100:.1f}%)')
plt.ylabel(f'PC2 ({var_ratio[1]*100:.1f}%)')
plt.title('Projection des individus sur (PC1, PC2)')
plt.colorbar(scatter, label='Default (0 = Non, 1 = Oui)')
plt.savefig('04_projection_individus.png', dpi=150)
plt.show()