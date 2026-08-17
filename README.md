# Prédiction de prix immobiliers — Machine Learning

## 1. Contexte et objectif

Après un premier projet de deep learning (classification d'images chat/chien par CNN), j'ai voulu me confronter au machine learning "classique".
J'ai trouvé intéressant l'approche des modèles de régression donc j'ai décidé de faire ce projet afin de me former.

Objectif du projet : construire un modèle de régression capable de prédire le prix de vente d'une maison à partir de ses caractéristiques (surface, quartier, qualité de construction, etc.).

Contrairement à la classification (où le modèle choisit parmi un nombre limité de catégories, comme "chat" ou "chien"), il s'agit ici de régression (la sortie attendue est un nombre continu, un prix en dollars).

## 2. Dataset

Le projet utilise le dataset Ames Housing, disponible sur Kaggle : 1460 ventes immobilières réelles, collectées à Ames (Iowa, USA) entre 2006 et 2010, décrites par 79 caractéristiques (surface, quartier, année de construction, qualité des matériaux, équipements, etc.).

## 3. Nettoyage des données

La première étape a consisté à comprendre et nettoyer les données. Pour nettoyer ces données je devais transformer toutes les valeurs du tableau (data/train.csv) en valeur numérique tout en consultant les définitions des données (data/data_description.txt), car un modèle de régression ne peut traiter que des valeurs numériques.

J'ai donc constaté plusieurs problèmes dans les données :

- Certaines données avaient une absence de caractéristiques qui sont logiques, exemple 'Alley' (Accès de la maison par une ruelle) est vide pour la plupart des maisons non pas par manque de données mais parce qu'elles n'ont tout simplement pas de ruelle. J'ai remplacé ces données par "None".

- Au contraire il fallait faire attention car certaines données avaient de vraies données manquantes, exemple LotFrontage (longueur de façade sur rue), où l'absence ne s'expliquait pas logiquement, j'ai donc remplacé les valeurs manquantes par la médiane.

- Enfin il y avait des cas particuliers, exemple GarageYrBlt (année de construction du garage), plutôt que de remplacer par 0 (un modèle pourrait interpréter "l'an 0" comme une vraie donnée), j'ai utilisé l'année de construction de la maison elle-même (YearBuilt) comme approximation cohérente.

## 4. Exploration des données (EDA)

En traçant un histogramme des prix de vente (`SalePrice`), j'ai remarqué que la courbe était asymétrique à droite : la majorité des ventes se situent entre 100 000$ et 200 000$, avec quelques maisons beaucoup plus chères qui étirent la courbe vers la droite. Ce genre de distribution pose problème pour un modèle linéaire, car l'erreur au carré (MSE) pénalise fortement les grosses erreurs en dollars, le modèle a donc tendance à trop se concentrer sur les maisons chères au détriment des autres. J'ai donc appliqué un log sur `SalePrice`, ce qui rend la courbe plus symétrique et aide le modèle à mieux apprendre sur l'ensemble des prix.

En traçant un nuage de points entre `GrLivArea` (surface habitable) et `SalePrice`, j'ai repéré 2 outliers : deux maisons avec une très grande surface, mais vendues à un prix étonnamment bas, ce qui contredit la logique générale (plus grand → plus cher). J'ai supprimé ces deux points, qui sont d'ailleurs connus comme atypiques dans ce dataset.

J'ai ensuite utilisé la fonction `.corr()` pour calculer la corrélation entre chaque feature numérique et `SalePrice`, ce qui m'a permis d'identifier les plus liées au prix : `OverallQual` (qualité globale, 0.80), `GrLivArea` (0.73), `TotalBsmtSF`, `GarageCars`...

## 5. Feature engineering

Le dataset comportait 43 colonnes catégorielles (texte), qu'il fallait convertir en valeurs numériques pour pouvoir les utiliser dans les modèles. En regardant `data_description.txt`, j'ai distingué deux types de variables :

- **Variables ordinales** (avec un ordre logique, par exemple une qualité qui va de "Excellent" à "Poor".) Je les ai encodées à la main sur une échelle numérique qui respecte cet ordre (ex : Excellent=5, Good=4, Average=3, Fair=2, Poor=1). 21 colonnes ont été traitées ainsi.
- **Variables nominales** (sans ordre logique, par exemple un type de quartier.) Je les ai encodées avec `pd.get_dummies()` (one-hot encoding), qui crée une colonne binaire par catégorie plutôt que d'imposer un ordre arbitraire qui n'aurait pas de sens. 24 colonnes ont été traitées ainsi, ce qui a porté le total à 205 features.

## 6. Modélisation

Après séparation des données en un jeu d'entraînement (80%) et un jeu de test (20%), j'ai entraîné et comparé 5 algorithmes de régression sur les mêmes données :

| Modèle | RMSE (log) | R² |
|---|---|---|
| Régression linéaire | 0.1306 | 0.8988 |
| Ridge | 0.1225 | 0.9110 |
| **Lasso (alpha=0.0001)** | **0.1200** | **0.9146** |
| Random Forest | 0.1443 | 0.8765 |
| XGBoost | 0.1445 | 0.8761 |

Pour Lasso, j'ai testé plusieurs valeurs du paramètre `alpha` (1, 0.1, 0.01, 0.001, 0.0001) et remarqué qu'une valeur par défaut trop élevée pénalisait trop fort le modèle, en éliminant trop de features utiles. En baissant `alpha`, le modèle a fini par légèrement dépasser Ridge.

Pour Random Forest, j'ai testé l'effet de `n_estimators` (nombre d'arbres) et `max_depth` (profondeur maximale des arbres) — sans amélioration par rapport aux réglages par défaut, ce qui montre que le problème ne venait pas de ces paramètres-là.

**Modèle retenu : Lasso (alpha=0.0001)**, le plus performant sur les deux métriques.

## 7. Résultats et interprétation

- **R² = 0.9146** : le modèle explique 91,5 % de la variation des prix de vente.
- **RMSE ≈ 20 300 $** en moyenne (une fois reconverti depuis l'échelle log), soit environ 12 à 14 % d'erreur selon le prix de la maison — une marge assez proche de celle d'un professionnel de l'immobilier qui estimerait un prix sans visite approfondie.

Pour comprendre ce que le modèle a réellement appris, j'ai utilisé **SHAP**, qui permet de voir quelles caractéristiques pèsent le plus dans ses prédictions. Les plus influentes sont le zonage résidentiel (`MSZoning`), la surface habitable, l'année de construction et la qualité globale de la maison — des résultats cohérents avec ce qu'on attendrait intuitivement.


## 8. Ce que j'ai appris

Ce projet m'a permis de comprendre en profondeur le fonctionnement du machine learning "classique" :

- **La régression et ses différents algorithmes** : comment une régression linéaire ajuste ses coefficients pour minimiser l'erreur, et comment Ridge et Lasso y ajoutent une régularisation pour limiter l'overfitting (avec deux logiques différentes : Ridge réduit tous les coefficients, Lasso peut carrément en éliminer certains).
- **Le nettoyage et la préparation de données réelles** : gérer des valeurs manquantes en distinguant leurs vraies causes plutôt que d'appliquer une règle uniforme, transformer des variables catégorielles en valeurs numériques selon qu'elles ont un ordre logique ou non.
- **Comparer des modèles avec rigueur** : utiliser les bonnes métriques (RMSE, R²), tester plusieurs algorithmes sur les mêmes données
- **Rendre un modèle interprétable** avec l'utilisation de SHAP

Ridge et Lasso ont donné de meilleurs résultats que Random Forest et XGBoost sur ce dataset, alors que je m'attendais à l'inverse d'après ce que j'avais lu sur ces algorithmes. Ça m'a appris qu'il ne faut jamais présumer qu'un modèle sera meilleur qu'un autre, il faut tester et comparer sur ses propres données pour vraiment savoir.


## Stack technique

Python · pandas · numpy · scikit-learn · xgboost · shap · matplotlib · seaborn · Jupyter

## Installation

```bash
git clone https://github.com/GriadeDev/house-price-prediction.git
cd house-price-prediction
python -m venv venv
venv\Scripts\Activate.ps1   
pip install -r requirements.txt
```

Le dataset (`train.csv`, `data_description.txt`) est déjà inclus dans le dossier `data/`. Il ne reste plus qu'à ouvrir le notebook `01_exploration.ipynb` dans VS Code ou Jupyter, et sélectionner l'environnement `venv` comme kernel.


## Source des données
Dataset "Ames Housing" via la compétition Kaggle [House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques). Utilisé ici à but éducatif/portfolio.
