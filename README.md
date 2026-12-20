# Modélisation prédictive sur données longitudinales de santé (Hackathon Data Science)

Projet de Data Science réalisé en Python à partir d'une base longitudinale de santé comprenant 55 603 visites pour 6 971 patients. L'objectif est de fiabiliser les données, d'éviter tout biais méthodologique et de préparer des variables robustes pour la modélisation prédictive.

## Objectifs du projet
- Réaliser un audit complet de la qualité des données longitudinales.
- Traiter les valeurs manquantes sans perte d'information statistique.
- Construire une stratégie de validation rigoureuse adaptée aux données répétées par patient.
- Sélectionner des variables explicatives robustes et intégrer les effets fixes liés aux évaluateurs.

## Méthodologie
1. Audit et préparation des données (Python, Pandas, NumPy)
   - Exploration de la structure longitudinale (55 603 observations, 6 971 patients uniques).
   - Détection des anomalies, doublons et distributions asymétriques.
   - Traitement des valeurs manquantes accompagné de la création de variables indicatrices de manque.

2. Stratégie de séparation Train / Test sans fuite de données
   - Séparation effectuée au niveau des patients (Group split) et non au niveau des visites individuelles, afin qu'un même patient ne se retrouve jamais à la fois dans l'échantillon d'entraînement et dans l'échantillon de test.

3. Feature engineering et modélisation
   - Sélection des variables les plus stables et pertinentes.
   - Prise en compte des effets fixes évaluateurs pour corriger les biais de mesure entre observateurs.
## Résultats et progression des modèles (RMSE)

La métrique officielle est le RMSE (plus la valeur est basse, meilleur est le modèle).

| Étape / Fichier | Modèle | RMSE Public | RMSE Privé |
| :--- | :--- | :---: | :---: |
| 01_dummy.csv / submission_dummy.csv | Baseline (moyenne) | 16.421 | 16.570 |
| submission_ridge.csv | Régression Ridge | 10.207 | 10.346 |
| submission_8.csv | Modèle intermédiaire | 9.551 | 9.914 |
| submission_final.csv | Modèle intermédiaire | 7.965 | 8.042 |
| submission_random_forest.csv | Random Forest | 7.755 | 7.783 |
| submission_10.csv | Modèle optimisé | 7.524 | 7.711 |
| 04_hgb.csv | HistGradientBoosting | 7.505 | 7.632 |
| submission_ultimate_stacking.csv | Stacking | 7.474 | 7.623 |
| final_submission.csv (officielle retenue) | Modèle final validé (Skore Hub) | 3.537 | 3.535 |
| final_submission2.csv (post-deadline) | Itération complémentaire (Skore Hub) | 3.507 | 3.501 |

Points clés :
- Réduction du RMSE privé de 16.570 à 3.535 (-78,7 %) sur la soumission officielle retenue dans les délais.
- Meilleure itération post-deadline : 3.501 (-78,9 % par rapport à la baseline).
- Cohérence très forte entre les scores publics et privés, confirmant l'absence de surapprentissage et la robustesse de la validation croisée GroupKFold par patient.
## Architecture du modèle final (`ParkinsonStack.py`)

Un modèle « une ligne = une visite » plafonne autour de **7.4 – 7.6 RMSE**. En exploitant le fait que chaque patient dispose de 4 à 12 visites et que la trajectoire du score *true OFF* évolue presque linéairement avec l'âge, le modèle final (`ParkinsonStack`, estimateur scikit-learn anti-fuite) combine :

* **Modèle de mesure et *de-attenuation* :** correction du retrait vers la moyenne (pente ~0.77) avant le lissage.
* **Modèle de *prior* :** estimation de base sans utiliser les mesures `on`/`off`.
* **Correction des biais évaluateurs hors-pli :** retrait des effets fixes liés aux ~50 évaluateurs (biais allant de −10 à +2 points sur `off`).
* **Lissage longitudinal par patient :** droite, parabole, noyau gaussien et régression locale le long de l'âge.
* **Droite bayésienne hiérarchique par patient :** prise en compte de l'hétéroscédasticité (bruit qui augmente avec le score).
* **Stacking final :** combinaison linéaire positive de 2 `HistGradientBoostingRegressor` (cible brute et racine carrée), `Ridge` et `XGBoost` (si installé).

## Exécution

```bash
# Vérifier la connexion à Skore Hub
python ParkinsonStack.py --skore-test

# Validation par patient (holdout 20%), envoi du rapport Skore et génération du CSV
REPORT_KEY=10_stack python ParkinsonStack.py
## Outils et technologies
- Python (Pandas, NumPy, scikit-learn)
- Notebooks Jupyter

## Contenu du dépôt
- notebooks/ : notebooks Python d'exploration, nettoyage et modélisation
- rapport/ : présentation ou synthèse des résultats (si applicable)

Note : Par souci de confidentialité, les données brutes de santé ne sont pas publiées dans ce dépôt.
