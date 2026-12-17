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

## QUID — cadrage du projet

### Q — Question

**Nous prédisons le prix de vente (`SalePrice`) d'une maison à Ames (Iowa) à partir de ses caractéristiques physiques, de son terrain, de son quartier et des conditions de vente.**

1. **Cible et observation :** `SalePrice` (variable numérique continue, en dollars) pour une ligne = une maison vendue. Les variables explicatives décrivent le bien (surface, qualité, année, garage, sous-sol…), son environnement (quartier, proximité d'une route ou d'une voie ferrée) et la vente (type, condition, mois, année).
2. **Instant de décision :** au moment de l'estimation, **avant de connaître le prix final**, avec les informations disponibles au moment de la vente. Les données historiques couvrent les ventes de **2006 à 2010** ; le prix n'est connu qu'après la transaction.
3. **Usage :** aider un vendeur, un acheteur ou un agent immobilier à **fixer un prix de mise en vente**, repérer un bien sous-évalué ou surévalué, et prioriser les expertises. La prédiction reste une aide à la décision, pas une expertise immobilière.

### U — Unité d'observation et origine

1. **Une ligne représente :** une transaction immobilière, c'est-à-dire une maison vendue à Ames (Iowa) entre 2006 et 2010. `train.csv` contient 1 460 lignes et 81 colonnes (`Id` + 79 variables explicatives + `SalePrice`) ; `test.csv` contient 1 459 lignes sans la cible.
2. **Variables disponibles :** au moment de la vente, on dispose des caractéristiques du bien (terrain, bâtiment, qualité, sous-sol, intérieur, garage, extérieur), de son quartier et des conditions de vente (`SaleType`, `SaleCondition`, `MoSold`, `YrSold`). `SalePrice` est la cible, connue seulement après la transaction ; `Id` identifie la ligne.
3. **Source partagée :** oui, toutes les lignes viennent du **Ames Housing Dataset**, compilé par **Dean De Cock** et utilisé pour la compétition Kaggle. Les maisons partagent la même ville, les mêmes quartiers et la même période : les observations ne sont donc pas parfaitement indépendantes, même si chaque ligne correspond à un bien distinct.
4. **Ordre temporel :** oui. `YrSold` (2006–2010) et `MoSold` (1–12) donnent la date de vente ; `YearBuilt`, `YearRemodAdd` et `GarageYrBlt` donnent des dates de construction. L'ordre des lignes du CSV n'est pas garanti : pour une validation temporelle, il faut trier explicitement par `YrSold` puis `MoSold`.

### I — Indicateur : règle du score

1. **Nom exact et sens de la métrique :** le concours Kaggle évalue les soumissions avec le **Root Mean Squared Logarithmic Error (RMSLE)**, c'est-à-dire le RMSE calculé entre `log1p(SalePrice)` prédit et `log1p(SalePrice)` réel :

   ```text
   RMSLE = sqrt(mean((log1p(y_pred) - log1p(y_true))²))
   ```

   Plus le score est **bas**, meilleur est le modèle. Cette métrique pénalise les erreurs relatives et, en pratique, les fortes sous-estimations.
2. **Valeur attendue :** une **valeur numérique continue positive en dollars ($)** pour chaque `Id` de `test.csv`. Il n'y a ni classe ni probabilité à prédire. La soumission contient exactement deux colonnes : `Id` et `SalePrice`.
3. **Même calcul en validation locale :** oui. Dans le notebook, on transforme la cible avec `y_log = np.log1p(y)` puis on utilise `cross_val_score(..., scoring="neg_root_mean_squared_error")` sur `y_log` : le score négatif est multiplié par −1 pour obtenir le RMSLE. On peut aussi calculer directement `np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))`. L'**accuracy n'a pas de sens** pour une régression continue ; le **MAE en dollars** peut être affiché comme complément, mais il ne remplace pas le RMSLE officiel.
4. **Scores comparables :** on ne compare que des RMSLE obtenus avec les **mêmes plis**, la **même transformation de la cible** et la **même métrique**. On ne compare pas un RMSE en dollars avec un RMSLE, ni un score d'entraînement avec un score de validation.

### D — Décision : règle métier

Le modèle est déjà choisi (gradient boosting, RMSLE hors-pli d'environ 0,134). **D n'est pas le choix du modèle : c'est la décision métier que cette prédiction permet de prendre**, et les cas où elle ne suffit pas à la prendre.

1. **Décision à prendre :** pour une maison dont on connaît les caractéristiques, décider si le prix envisagé (prix demandé, offre ou mise en vente) est **bas, juste ou élevé** par rapport à la valeur estimée, puis agir : acheter, négocier, afficher ce prix ou renoncer.
2. **Règle :** on compare le prix envisagé au `SalePrice` prédit.
   - prix nettement **au-dessus** de la prédiction, au-delà de l'erreur typique (environ 13 à 14 %) → le prix est **élevé** : ne pas acheter à ce niveau, ou baisser la mise en vente ;
   - prix nettement **en dessous** → le prix est **bas** : opportunité d'achat, ou marge pour relever le prix affiché ;
   - écart **dans la bande d'erreur** → le prix est **juste** : la prédiction ne justifie pas une action forte.
3. **Décision que ce modèle ne permet pas :** il ne dit pas si le marché d'Ames va **monter ou baisser**. Il estime le prix d'une maison donnée au moment de la vente. Trancher une tendance de marché demanderait une autre question, une autre unité d'observation et un autre indicateur.
4. **La prédiction aide, ou elle n'aide pas :** avec un RMSLE d'environ 0,134, l'estimation suffit pour signaler un bien clairement sous-évalué ou surévalué. Elle ne suffit pas pour trancher un écart de quelques pourcents, ni pour remplacer une expertise. Si l'écart reste inférieur à l'erreur typique, on ne prend pas la décision sur la seule prédiction.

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
├── Presentation/
│   ├── Presentation_House_Prices_20_slides.pptx   # support de présentation (20 diapositives)
│   └── Presentation_House_Prices_20_slides.pdf    # export PDF
├── app.py                      # application Streamlit de démonstration
├── run_app.sh                  # lance l'application (venv + dépendances si besoin)
├── model.py                    # pipeline d'entraînement et de prédiction (notebook + app)
├── requirements.txt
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
- `data_description.txt` : description officielle de chaque variable et de ses modalités.
- La soumission attendue par Kaggle contient deux colonnes : `Id` et `SalePrice`.

Le notebook contient également un **dictionnaire des données traduit en français**, qui décrit les **16 variables clés** (identifiant, cible et variables explicatives principales) avec leur type, leur signification et leurs unités ou modalités.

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
- le dictionnaire officiel `data_description.txt` ;
- un **dictionnaire des données en français** : les 16 variables les plus importantes (`SalePrice`, `OverallQual`, `GrLivArea`, `TotalBsmtSF`, `GarageCars`, `YearBuilt`, `YearRemodAdd`, `Neighborhood`, `MSZoning`, `LotArea`, `FullBath`, `TotRmsAbvGrd`, `Fireplaces`, `ExterQual`, `KitchenQual`, `BsmtQual`) avec leur type, leur signification et leurs modalités ou unités ;
- les statistiques de la cible `SalePrice`.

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

Le notebook construit trois approches comparées sur les mêmes données :

1. **Référence simple (médiane)** : prédit toujours le prix médian des maisons d'entraînement, sans utiliser aucune variable. La médiane est préférée à la moyenne car elle est robuste aux ventes très chères.
2. **Régression Ridge** : modèle linéaire pénalisé (`alpha=10`), simple, robuste et adapté aux variables corrélées.
3. **Gradient boosting (`HistGradientBoostingRegressor`)** : ensemble d'arbres qui capte les relations non linéaires et les interactions (qualité, surface, quartier…).

Le pipeline scikit-learn réalise :

- le **traitement des `NA`** : quand `NA` signifie « équipement absent » (`PoolQC`, `MiscFeature`, `Alley`, `Fence`, `MasVnrType`, `FireplaceQu`, `Garage*`, `Bsmt*`), les surfaces et nombres sont remplacés par **0** et les catégories par la modalité **`Absent`** ; les vraies valeurs manquantes (`LotFrontage`, `Electrical`) sont imputées par la médiane ou le mode **à l'intérieur de chaque pli** ;
- l'**ingénierie de variables** : `SurfaceTotale`, `AgeMaison`, `AgeRenovation`, `SallesDeBain`, et `MSSubClass` traité comme une catégorie ;
- la **standardisation** des variables numériques et l'**encodage one-hot** des catégories ;
- l'entraînement sur **`log1p(SalePrice)`**, puis le retour aux dollars avec `expm1`.

**Découpages :** un jeu de validation de 20 % (292 maisons) est mis de côté ; les 80 % restants (1 168 maisons) servent à comparer les modèles par **validation croisée `KFold` à 5 plis** (`random_state=42`, mêmes plis pour tous). Le prétraitement est appris dans chaque pli pour éviter toute fuite de données. Le modèle retenu est ensuite réentraîné sur tout `train.csv` pour la soumission.

**Métriques :** le **RMSLE** officiel (RMSLE bas = meilleur modèle) sert à choisir le modèle ; le **MAE en dollars** est ajouté comme complément concret pour lire les erreurs et la décision. Accuracy et ROC-AUC ne sont pas utilisées car il s'agit d'une régression continue, pas d'une classification.

**Hypothèses annoncées avant les résultats :**

- H1 : la qualité et la surface suffisent à battre largement la médiane ;
- H2 : Ridge bat nettement la référence ;
- H3 : le gradient boosting fait un peu mieux que Ridge ;
- H4 : les erreurs sont plus fortes sur les maisons chères et les cas atypiques ;
- H5 : la crise de 2008 ralentit les ventes et/ou les prix autour de 2008–2009.

### 4.2 Résultats mesurés

| Modèle | RMSLE validation croisée (5 plis) | RMSLE validation (20 %) | MAE validation (20 %) |
|---|---:|---:|---:|
| Référence (médiane) | 0,3905 | 0,4323 | 59 568 $ |
| Ridge | 0,1401 | 0,1377 | 16 458 $ |
| Gradient boosting | **0,1338** | 0,1385 | **16 044 $** |

- **H1 et H2 sont confirmées** : les deux modèles apprennent réellement quelque chose et battent très largement la référence.
- **H3 est partiellement confirmée** : le gradient boosting a le meilleur RMSLE moyen en validation croisée, c'est donc lui qui est retenu par la règle fixée. Mais l'écart avec Ridge (environ 0,006) est inférieur à la variation entre plis ; sur la validation mise de côté, Ridge est même très légèrement devant (0,1377 contre 0,1385).
- **H4 est partiellement confirmée** : l'erreur relative médiane est de 6,6 % dans le quartile le moins cher, 3,6 à 4,7 % au milieu et 7,7 % dans le quartile le plus cher. Les plus grosses erreurs en dollars concernent des maisons chères et des ventes `Partial` (ventes partielles ou non standard) ; les plus fortes erreurs relatives touchent de petites maisons anciennes vendues très bas.
- Un RMSLE d'environ 0,14 correspond à une erreur relative typique de l'ordre de **14 à 15 %**, et le MAE d'environ **16 000 $** donne un ordre de grandeur concret.

### 4.3 Crise de 2008, temps et fuite de données

Le notebook examine le nombre de ventes, le prix médian et le prix médian par pi² par année :

| Année | Ventes train | Ventes test | Prix médian | Prix médian par pi² | Qualité médiane |
|---|---:|---:|---:|---:|---:|
| 2006 | 314 | 305 | 163 995 $ | 121,2 $/pi² | 6 |
| 2007 | 329 | 363 | 167 000 $ | 120,7 $/pi² | 6 |
| 2008 | 304 | 318 | 164 000 $ | 119,7 $/pi² | 6 |
| 2009 | 338 | 309 | 162 000 $ | 117,8 $/pi² | 6 |
| 2010 | 175 | 164 | 155 000 $ | 121,1 $/pi² | 6 |

- Le prix médian baisse d'environ **5 à 6 %** entre 2006 et 2010, et le volume de ventes chute surtout en **2010** ; la qualité médiane reste stable. **H5 est cohérente avec les données mais pas démontrée** : avec cinq années et quelques centaines de ventes par an, on ne peut pas attribuer ces variations avec certitude à la crise de 2008.
- **Utiliser `YrSold` et `MoSold` n'est pas une fuite de données** : la date de vente est connue avant le prix final et figure aussi dans `test.csv`. Une fuite serait de laisser `SalePrice` dans les variables, de calculer des statistiques sur tout le jeu avant le découpage, ou d'utiliser des prix futurs.
- En revanche, la validation croisée **aléatoire mélange les années** : pour prédire une vente future, elle est trop optimiste (biais temporel ou *look-ahead bias*). Un **découpage chronologique** entraîne sur 2006–2008 (947 maisons) et valide sur 2009–2010 (513 maisons) :

| Modèle (split temporel) | RMSLE | MAE |
|---|---:|---:|
| Référence (médiane) | 0,4150 | 56 552 $ |
| Ridge | **0,1339** | 16 675 $ |
| Gradient boosting | 0,1457 | 17 122 $ |

Cette fois Ridge fait mieux : le classement des modèles dépend donc du découpage, et le petit avantage du gradient boosting n'est pas solide. Retirer `YrSold` et `MoSold` ne change presque pas le RMSLE du gradient boosting (0,1460 contre 0,1457) : les dates seules n'apprennent pas la crise. Pour un usage réel, il faudrait ajouter un **indicateur de marché disponible au moment de la prédiction** (indice de prix local, taux de crédit, volume de ventes du mois…).

### 4.4 Soumission Kaggle

Le pipeline final (gradient boosting) est entraîné sur tout `train.csv`, puis utilisé pour prédire `test.csv`. Le fichier `data/submission.csv` est généré avec les colonnes `Id` et `SalePrice` (1 459 lignes), au format attendu par Kaggle.

### 4.5 Réponse, limites et décision

**Réponse de la partie 4 :** oui, on peut prédire le prix de vente avec une erreur relative typique d'environ **14 à 15 %** (RMSLE 0,134 en validation croisée, 0,139 sur la validation mise de côté), très loin devant la référence naïve (RMSLE 0,39–0,43). Le gradient boosting est retenu par la règle de validation croisée, mais Ridge est un choix presque équivalent, plus simple et parfois meilleur selon le découpage.

**Limites du modèle choisi :**

- écart très petit entre Ridge et le gradient boosting : le « meilleur » dépend du découpage ;
- validation aléatoire qui mélange 2006–2010 : pour des ventes futures, le score serait probablement moins bon (0,146 sur 2009–2010 pour le gradient boosting) ;
- crise de 2008 difficile à apprendre avec cinq années, peu de ventes en 2010 et aucun indicateur de marché externe ;
- erreurs plus grandes sur les cas extrêmes : maisons très chères, ventes `Partial` ou atypiques, petites maisons anciennes vendues très bas ;
- données observationnelles et locales (Ames, 2006–2010) : pas de causalité ni de transposition directe sans réentraînement ;
- imputations simples (médiane pour les vraies valeurs manquantes numériques, mode pour les catégorielles).

**Usage réel et décision :** le modèle est une **aide à la décision**, pas un décideur automatique. Il sert à comparer un prix demandé ou offert à la prédiction : au-delà de la marge d'erreur typique (environ 15 %), le bien paraît cher ou intéressant ; dans la marge, il faut une visite ou une expertise. Il aide à fixer un prix de mise en vente, préparer une négociation ou repérer une anomalie, mais ne prédit pas l'évolution future du marché et ne remplace pas une expertise immobilière.

---

## 5. Les résultats clés en un coup d'œil

| Partie | Question | Réponse courte |
|---|---|---|
| 1 | Qu'ai-je ? | 1 460 maisons d'entraînement, 79 variables explicatives, une cible `SalePrice` asymétrique. |
| 2 | Puis-je faire confiance aux données ? | Oui : pas de doublon, données cohérentes ; 19 colonnes avec des manquants surtout porteurs de sens ; quelques valeurs extrêmes à surveiller. |
| 3 | Que racontent les variables ? | Le prix dépend surtout de la qualité globale, de la surface habitable, du sous-sol, du garage, de l'année et du quartier. |
| 4 | Peut-on prédire le prix ? | Oui : le gradient boosting atteint environ 0,134 de RMSLE en validation croisée (MAE ≈ 16 000 $), très loin devant la référence médiane (≈ 0,39), et produit une soumission Kaggle valide. |

**Conclusion générale :** ce premier atelier pose les bases d'un projet de régression complet : exploration, nettoyage, ingénierie de variables, pipeline scikit-learn, validation croisée et soumission. Il reste volontairement simple pour être complété ensuite.

---

## 6. Limites de l'analyse

- **Analyse observationnelle** : les corrélations observées ne prouvent pas de causalité.
- **Valeurs manquantes** : les `NA` « équipement absent » sont remplacés par 0 ou `Absent` ; les vraies valeurs manquantes sont imputées par la médiane ou le mode, ce qui reste simple (par exemple `LotFrontage` par quartier serait plus fin).
- **Valeurs extrêmes et ventes atypiques** : maisons très chères, ventes `Partial` ou petites maisons vendues très bas sont mal prédites ; les retirer ou les traiter pourrait stabiliser le modèle.
- **Validation aléatoire** : elle mélange les années 2006–2010 ; sur un découpage chronologique 2006–2008 → 2009–2010, Ridge (0,134) devance le gradient boosting (0,146).
- **Crise de 2008** : effet modeste et visible surtout sur le volume de ventes en 2010, difficile à attribuer avec certitude à la crise avec seulement cinq années et sans indicateur macroéconomique.
- **Score de validation** : la validation croisée est une estimation ; le score Kaggle public/privé peut différer légèrement.
- **Modèle simple** : deux modèles avec des hyperparamètres fixes, sans recherche d'optimisation ni ensemble de modèles.

---

## 7. Pistes pour la suite

- Nettoyer les valeurs extrêmes de `GrLivArea` avant l'entraînement (sans les retirer du test).
- Ajouter un indicateur de marché externe disponible au moment de la prédiction (indice de prix local, taux de crédit, volume de ventes) pour mieux tenir compte des crises comme celle de 2008.
- Tester d'autres encodeurs (target encoding pour `Neighborhood`) et des modèles d'ensemble (Random Forest, XGBoost, LightGBM).
- Optimiser les hyperparamètres du gradient boosting et de Ridge par validation croisée temporelle.
- Comparer les erreurs par gamme de prix et par `SaleCondition` pour vérifier que le modèle n'est pas biaisé sur le haut du marché ni sur les ventes partielles.

---

## Application interactive (Streamlit)

Une application de démonstration est fournie dans `app.py`. Elle réutilise le pipeline de `model.py` :

```bash
# Option la plus simple : crée le venv et lance l'application
./run_app.sh

# Ou manuellement
python3 -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

> Le lancement direct `streamlit run app.py` échoue si `streamlit` n'est pas installé
> dans l'environnement Python actif (`zsh: command not found: streamlit`).

Elle nécessite `data/train.csv` et propose :

- **Estimer un bien** : saisie des caractéristiques principales d'une maison (qualité, surface, garage, quartier…) et estimation du prix ;
- **Prédire un fichier** : import de `test.csv` et téléchargement d'une soumission `Id, SalePrice` ;
- **Explorer les données** : quelques statistiques et graphiques sur `SalePrice`.

---

## Présentation

Le support de présentation du projet (20 diapositives) se trouve dans `Presentation/` :

- `Presentation_House_Prices_20_slides.pptx` — présentation PowerPoint éditable, avec les notes du présentateur ;
- `Presentation_House_Prices_20_slides.pdf` — export PDF pour projection ou diffusion.