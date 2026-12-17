# House Prices — Advanced Regression Techniques

Projet d'atelier de Machine Learning sur la compétition Kaggle **House Prices - Advanced Regression Techniques** : prédire le prix de vente (`SalePrice`) de maisons situées à Ames, dans l'Iowa, à partir de leurs caractéristiques.

**Dataset :** *House Prices - Advanced Regression Techniques* sur Kaggle. Les fichiers de données ne sont pas versionnés dans le dépôt : ils sont à placer dans le dossier `data/`.

**Objectifs du projet :**

- charger et comprendre les données de logements ;
- vérifier la qualité des données (valeurs manquantes, doublons, valeurs extrêmes) ;
- explorer les relations entre les caractéristiques des maisons et leur prix ;
- construire un **premier modèle de régression** simple, l'évaluer par validation croisée et générer une soumission Kaggle ;
- fournir une base claire pour poursuivre l'atelier (nettoyage, ingénierie de variables, modèles d'ensemble).

Ce dépôt est un **point de départ** : le notebook ne cherche pas encore à optimiser complètement le score de la compétition.

---

## 1. Structure du dépôt

```text
House-Prices-Advanced-Regression-Techniques/
├── data/                       # à remplir avec les fichiers Kaggle
│   ├── train.csv
│   ├── test.csv
│   ├── data_description.txt
│   └── sample_submission.csv   # facultatif
├── Notebook/
│   └── atelier_house_prices.ipynb   # notebook principal de l'atelier
├── tests/
│   └── test_model.py
├── app.py                      # application Streamlit de démonstration
├── model.py                    # pipeline d'entraînement et de prédiction
├── requirements.txt
├── Dockerfile
├── railway.json
├── .dockerignore
├── .gitattributes
└── .gitignore
```

## 2. Les données

Téléchargez les fichiers depuis la page Kaggle de la compétition et placez-les dans `data/` :

```text
data/
├── train.csv               # 1 460 maisons avec leur prix de vente (SalePrice)
├── test.csv                # 1 459 maisons sans la cible
├── data_description.txt    # dictionnaire des variables
└── sample_submission.csv   # exemple du format de soumission (facultatif)
```

- `train.csv` : 1 460 lignes et 81 colonnes, dont `Id`, 79 variables explicatives et la cible `SalePrice`.
- `test.csv` : 1 459 lignes et 80 colonnes (les mêmes variables explicatives sans `SalePrice`).
- `data_description.txt` : description de chaque variable et de ses modalités.
- La soumission attendue par Kaggle contient deux colonnes : `Id` et `SalePrice`.

---

## 3. Comment lancer le notebook

Le notebook principal se trouve dans `Notebook/atelier_house_prices.ipynb`.

Installez les dépendances puis lancez Jupyter depuis la racine du dépôt :

```bash
python -m pip install -r requirements.txt
jupyter notebook Notebook/atelier_house_prices.ipynb
```

Le notebook se lit dans l'ordre : chaque partie commence par une question, montre les analyses, puis se termine par une réponse explicite.

Bibliothèques utilisées : `pandas`, `numpy`, `matplotlib`, `seaborn` et `scikit-learn`.

---

## Partie 1 — Qu'ai-je ?

**Question :** que contient la table, et à quoi ressemble une observation ?

### Ce que l'on regarde

- les dimensions de `train.csv` et `test.csv` (`shape`) ;
- quelques lignes (`head`, `sample`) pour voir à quoi ressemble une maison ;
- la liste des variables, leurs types et leurs valeurs manquantes ;
- les premiers ordres de grandeur (`describe`) ;
- le dictionnaire `data_description.txt` et les statistiques de la cible `SalePrice`.

### Ce que l'on apprend

- Chaque ligne décrit **une maison vendue** : terrain, bâtiment, qualité, sous-sol, garage, quartier, date de vente, etc.
- Les variables sont de plusieurs types : numériques (surfaces, années, nombre de pièces) et catégorielles (quartier, type de bâtiment, niveaux de qualité).
- `train.csv` contient la cible `SalePrice`, `test.csv` non : c'est sur `test.csv` que l'on produira les prédictions.
- La cible est un montant en dollars, très asymétrique à droite.

**Réponse :** nous avons deux tables tabulaires propres décrivant des maisons d'Ames, avec une cible continue positive et un mélange de variables numériques et catégorielles.

---

## Partie 2 — Puis-je faire confiance aux données ?

**Question :** les données sont-elles complètes, cohérentes et utilisables ?

### Ce que l'on vérifie

1. **Les valeurs manquantes** : combien de colonnes en ont, et dans quelles proportions ?
2. **Le sens des `NaN`** : beaucoup signifient « équipement absent » (pas de piscine, pas de garage, pas de cheminée…).
3. **Les doublons** : y a-t-il des lignes ou des identifiants répétés ?
4. **La cohérence** : colonnes de `train` et `test` alignées, prix positifs, surfaces cohérentes.
5. **Les valeurs extrêmes** : maisons très grandes vendues à bas prix, prix exceptionnellement élevés.

### Ce que l'on apprend

- **19 colonnes** de `train.csv` contiennent au moins une valeur manquante, principalement `LotFrontage`, `Alley`, `PoolQC`, `Fence`, `MiscFeature`, `FireplaceQu`, `Garage*` et `Bsmt*`.
- Beaucoup de `NaN` catégoriels ne sont pas des erreurs : ils signifient **« la maison ne possède pas cet équipement »**. Il faut donc les conserver comme catégorie `Absent` ou les imputer, pas les supprimer.
- Il n'y a **aucun doublon** d'identifiant ou de ligne, et les colonnes de `test.csv` correspondent à celles de `train.csv` sans `SalePrice`.
- Quelques valeurs extrêmes existent, notamment des maisons avec `GrLivArea` > 4 000 pi² vendues à un prix étonnamment bas. Elles sont peu nombreuses mais peuvent perturber un modèle.
- La cible est strictement positive et très asymétrique : une transformation logarithmique (`log1p`) sera utile pour la modélisation.

**Réponse :** les données sont cohérentes et de très bonne qualité pour un atelier. La réserve principale concerne le **traitement explicite des valeurs manquantes** et la **gestion des valeurs extrêmes**.

---

## Partie 3 — Que racontent ces variables ?

**Question :** quelles sont les distributions, les tendances et les relations entre les variables ?

### 3.1 La distribution du prix

Le notebook compare la distribution brute de `SalePrice` et celle de `log1p(SalePrice)`. La distribution brute est fortement asymétrique à droite : la moyenne est tirée vers le haut par quelques ventes exceptionnelles. Après passage au logarithme, la distribution devient beaucoup plus symétrique.

### 3.2 Les corrélations avec le prix

On calcule les corrélations de Pearson entre `SalePrice` et les variables numériques, puis on affiche une matrice de corrélation (heatmap) pour les 10 variables les plus liées au prix.

Variables généralement les plus corrélées au prix :

- `OverallQual` (qualité globale) ;
- `GrLivArea` (surface habitable) ;
- `TotalBsmtSF` (surface du sous-sol) ;
- `GarageCars` et `GarageArea` ;
- `1stFlrSF` (surface du rez-de-chaussée) ;
- `YearBuilt` (année de construction).

Les corrélations sont réelles mais ne suffisent pas : elles ne mesurent qu'un lien linéaire et ne capturent ni les interactions ni les effets de seuil.

### 3.3 Qualité globale et quartier

- Le prix médian augmente nettement avec `OverallQual` : les maisons de qualité 9–10 se vendent plusieurs fois plus cher que celles de qualité 4–5.
- Le quartier (`Neighborhood`) introduit une forte hétérogénéité : à qualité comparable, les prix médians varient fortement d'un quartier à l'autre.

### 3.4 Relations entre variables clés

Le notebook trace la relation entre surface habitable et prix, l'évolution du prix médian selon la décennie de construction, et compare le prix selon les niveaux de qualité (`ExterQual`, `KitchenQual`, `BsmtQual`).

**Réponse de la partie 3 :** le prix dépend surtout de la qualité globale, de la surface habitable, du sous-sol, du garage, de l'année de construction et du quartier. Les relations sont fortes mais non linéaires et multivariées : un modèle est nécessaire pour les combiner.

---

## Partie 4 — Peut-on prédire le prix de vente ?

**Question :** à partir des caractéristiques d'une maison, peut-on estimer son prix de vente avec une erreur faible, et battre une simple référence ?

### 4.1 La méthode

Le notebook construit un pipeline scikit-learn :

1. **Ingénierie de variables** : surface totale, nombre de salles de bain, surface de porche, âge de la maison, âge de la rénovation, présence de garage, de piscine, de sous-sol, d'étage, de cheminée.
2. **Prétraitement** : imputation des valeurs manquantes (médiane pour le numérique, mode pour le catégoriel), standardisation des variables numériques, encodage one-hot des catégories.
3. **Cible transformée** : entraînement sur `log1p(SalePrice)`, puis retour aux dollars avec `expm1`.
4. **Évaluation** : validation croisée `KFold` à 5 plis avec le **RMSLE** (RMSE dans l'espace logarithmique), la métrique officielle de la compétition.
5. **Comparaison** : référence naïve (médiane), régression Ridge, gradient boosting (`HistGradientBoostingRegressor`).

### 4.2 Résultats attendus

Le notebook affiche le tableau comparatif des RMSLE :

| Modèle | Rôle |
|---|---|
| Référence (médiane) | baseline sans aucune variable, RMSLE élevé (environ 0,40) |
| Ridge | régression linéaire régularisée, nettement meilleure |
| Gradient boosting | meilleur score, généralement autour de 0,13–0,15 de RMSLE |

Un RMSLE d'environ 0,14 correspond à une erreur relative de l'ordre de 14 % sur le prix. Le notebook affiche aussi les prédictions hors-pli (chaque maison est prédite par un modèle qui ne l'a jamais vue) et un graphique prix réel / prix prédit.

### 4.3 Soumission Kaggle

Le pipeline final est entraîné sur tout `train.csv`, puis utilisé pour prédire `test.csv`. Le fichier `data/submission.csv` est généré avec les colonnes `Id` et `SalePrice`, au format attendu par Kaggle.

**Réponse de la partie 4 :** oui, on peut prédire le prix de vente avec une bonne précision relative. Le gradient boosting bat largement la référence naïve et la régression Ridge, et le fichier de soumission est prêt à être envoyé sur Kaggle.

---

## 5. Les résultats clés en un coup d'œil

| Partie | Question | Réponse courte |
|---|---|---|
| 1 | Qu'ai-je ? | 1 460 maisons d'entraînement, 79 variables explicatives, une cible `SalePrice` asymétrique. |
| 2 | Puis-je faire confiance aux données ? | Oui : pas de doublon, données cohérentes ; 19 colonnes avec des manquants surtout porteurs de sens ; quelques valeurs extrêmes à surveiller. |
| 3 | Que racontent les variables ? | Le prix dépend surtout de la qualité globale, de la surface habitable, du sous-sol, du garage, de l'année et du quartier. |
| 4 | Peut-on prédire le prix ? | Oui : le gradient boosting atteint environ 0,14 de RMSLE en validation croisée, très loin devant la médiane, et produit une soumission Kaggle valide. |

**Conclusion générale :** ce premier atelier pose les bases d'un projet de régression complet : exploration, nettoyage, ingénierie de variables, pipeline scikit-learn, validation croisée et soumission. Il reste volontairement simple pour être complété ensuite.

---

## 6. Limites de l'analyse

- **Analyse observationnelle** : les corrélations observées ne prouvent pas de causalité.
- **Valeurs manquantes** : l'imputation médiane/mode est simple ; distinguer les vrais manquants des « équipements absents » pourrait améliorer le modèle.
- **Valeurs extrêmes** : les maisons à `GrLivArea` > 4 000 pi² sont conservées dans l'entraînement ; les retirer ou les traiter pourrait stabiliser les prédictions.
- **Score de validation** : la validation croisée est une estimation ; le score Kaggle public/privé peut différer légèrement.
- **Modèle simple** : un seul gradient boosting avec des hyperparamètres fixes, sans recherche d'optimisation ni ensemble de modèles.

---

## 7. Pistes pour la suite

- Nettoyer les valeurs extrêmes de `GrLivArea` avant l'entraînement (sans les retirer du test).
- Remplacer les `NaN` catégoriels par une modalité explicite `Absent` avant l'encodage.
- Tester d'autres encodeurs (target encoding pour `Neighborhood`) et des modèles d'ensemble (Random Forest, XGBoost, LightGBM).
- Optimiser les hyperparamètres du gradient boosting par validation croisée.
- Comparer les erreurs par gamme de prix pour vérifier que le modèle n'est pas biaisé sur le haut du marché.

---

## Application interactive (Streamlit)

Une application de démonstration est fournie dans `app.py`. Elle réutilise le pipeline de `model.py` :

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Elle nécessite `data/train.csv` et propose :

- **Estimer un bien** : saisie des caractéristiques principales d'une maison (qualité, surface, garage, quartier…) et estimation du prix ;
- **Prédire un fichier** : import de `test.csv` et téléchargement d'une soumission `Id, SalePrice` ;
- **Explorer les données** : quelques statistiques et graphiques sur `SalePrice`.

## Tests

Les tests unitaires vérifient le pipeline sur de petites données synthétiques :

```bash
python -m unittest discover -s tests
```
