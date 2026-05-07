# 🤖 Machine Learning — Régression & Classification
## Comparaison de 4 Algorithmes sur des Datasets Kaggle


##  Vue d'ensemble du Projet

Ce projet compare **4 algorithmes de Machine Learning** répartis en deux tâches :

| Tâche | Objectif | Dataset | Algorithmes |
|-------|----------|---------|-------------|
| **Régression** | Prédire les prix des maisons | King County House Data | Régression Linéaire, Decision Tree |
| **Classification** | Prédire la qualité du vin | Wine Quality Red | Naive Bayes, SVM |

---

##  Structure du Repository

```
machine-learning-notebooks/
├── linear_regression.ipynb    # Régression Linéaire Multiple (King County)
├── NB.ipynb                   # Naive Bayes avancé (Wine Quality)
├── naive_bayes.ipynb          # Naive Bayes basique
├── SVM.ipynb                  # Support Vector Machine (Wine Quality)
├── RL-TD.ipynb                # Reinforcement Learning — Temporal Difference
└── README.md
```

---

##  Partie 1 — Régression : Prédiction des Prix Immobiliers

###  Dataset : `kc_house_data` (King County, USA)

> Source : Kaggle

| Caractéristique | Détail |
|----------------|--------|
| Observations | ~21 000 maisons |
| Variable cible | `price` (prix de vente) |
| Features clés | `bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `floors`, `grade`, `yr_built` |
| Nombre de variables | 18 features |

**Objectif :** Prédire le prix des maisons · Comparer Régression Linéaire vs Decision Tree · Évaluer les performances (Score R²)

---

###  Algorithme 1 — Régression Linéaire Multiple
**Notebook :** `linear_regression.ipynb`

Modélise la relation linéaire entre les features et la variable cible (prix).

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()       # 1. Initialisation
model.fit(X_train, y_train)      # 2. Entraînement
predictions = model.predict(X_test)  # 3. Prédiction
```

> **Performance : R² = 0.6949**

---

###  Algorithme 2 — Decision Tree Regressor
**Notebook :** `linear_regression.ipynb`

Divise les données en sous-ensembles basés sur la valeur des features via une structure arborescente.

```python
from sklearn.tree import DecisionTreeRegressor

model = DecisionTreeRegressor()  # 1. Initialisation
model.fit(X_train, y_train)      # 2. Entraînement
predictions = model.predict(X_test)  # 3. Prédiction
```

> **Performance : R² = 0.6421**

---

###  Comparaison — Régression

| Modèle | Score R² | Conclusion |
|--------|----------|------------|
| Régression Linéaire | **0.6949** | ✅ Meilleur |
| Decision Tree (default) | 0.6421 | — |

---

##  Partie 2 — Classification : Prédiction de la Qualité du Vin

###  Dataset : `winequality-red` (Red Wine Quality)

> Source : Kaggle / UCI Machine Learning Repository

| Caractéristique | Détail |
|----------------|--------|
| Observations | 1 599 vins rouges |
| Variable cible | `quality` (score 0–10) |
| Features clés | Acidité (fixe, volatile), sucre résiduel, pH, sulfates, alcool, dioxyde de soufre |
| Origine | Nord du Portugal |

**Objectif :** Prédire la qualité du vin · Comparer Naive Bayes vs SVM · Évaluer la précision

---

###  Algorithme 3 — Naive Bayes (GaussianNB)
**Notebook :** `NB.ipynb` / `naive_bayes.ipynb`

Classificateur probabiliste basé sur le théorème de Bayes, supposant l'indépendance entre les features.

```python
from sklearn.naive_bayes import GaussianNB

model = GaussianNB()             # 1. Initialisation
model.fit(X_train, y_train)      # 2. Entraînement
predictions = model.predict(X_test)  # 3. Prédiction
```

> **Performance : Précision = 0.5625**

---

###  Algorithme 4 — Support Vector Machine (SVM)
**Notebook :** `SVM.ipynb`

Trouve l'hyperplan optimal séparant les classes de qualité avec la marge maximale (kernel RBF).

```python
from sklearn.svm import SVC

model = SVC(kernel='rbf')        # 1. Initialisation (Kernel RBF)
model.fit(X_train, y_train)      # 2. Entraînement
predictions = model.predict(X_test)  # 3. Prédiction
```

> **Performance : Précision = 0.6500**

---

###  Comparaison — Classification

| Modèle | Précision | Conclusion |
|--------|-----------|------------|
| SVM (kernel RBF) | **0.6500** | ✅ Meilleur |
| Naive Bayes | 0.5625 | — |

---



##  Récapitulatif Global

| # | Algorithme | Tâche | Dataset | Métrique | Score |
|---|-----------|-------|---------|----------|-------|
| 1 | Régression Linéaire | Régression | King County | R² | **0.6949** ✅ |
| 2 | Decision Tree | Régression | King County | R² | 0.6421 |
| 3 | SVM (RBF) | Classification | Wine Quality | Précision | **0.6500** ✅ |
| 4 | Naive Bayes | Classification | Wine Quality | Précision | 0.5625 |

---

##  Technologies Utilisées

| Outil | Version |
|-------|---------|
| Python | 3.x |
| Jupyter Notebook | — |
| scikit-learn | `LinearRegression`, `DecisionTreeRegressor`, `GaussianNB`, `SVC` |
| pandas | Manipulation des données |
| matplotlib / seaborn | Visualisation |

---

##  Lancement

```bash
# Installer les dépendances
pip install scikit-learn pandas matplotlib seaborn jupyter

# Lancer Jupyter
jupyter notebook
```

---

## 📄 Licence

Projet académique — Faculté des Sciences et Techniques de Marrakech, 2025/2026.