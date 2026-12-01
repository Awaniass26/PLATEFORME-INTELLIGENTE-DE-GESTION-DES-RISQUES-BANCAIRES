# Rapport final — Plateforme intelligente de gestion des risques bancaires

## Résumé

Ce projet pédagogique réunit l'exploration de cinq jeux financiers, des
pipelines de scoring, la détection de fraude, une régression de pertes et une
segmentation client. Il privilégie les découpages temporels ou train/validation
documentés, la séparation entre jeux de données indépendants et les réserves
sur les données censurées, les coûts inconnus et les biais de représentativité.

Les notebooks `01` à `08` documentent le travail reproductible. L'application
Streamlit fournit des écrans d'exploration interactifs utilisant les artefacts
modèles stockés dans `models/`. Les données brutes ne sont pas incluses dans
Git ; l'application utilise des gabarits/entrées fournies et les modèles
versionnés.

> **Avertissement :** prototypes de démonstration uniquement. Aucun score,
> seuil, cluster ou résultat explicatif ne constitue une recommandation pour
> une décision de crédit, de fraude ou de traitement de personnes.

## Périmètre réalisé

| Étape | Résultat |
|---|---|
| 1 — Cadrage et données | Cinq datasets indépendants inventoriés ; organisation et sources documentées |
| 2 — Exploration et qualité | EDA Home Credit, UCI Credit Card, fraude, Bank Marketing et contrôles Lending Club |
| 3 — Prétraitement | Agrégats historiques Home Credit ; pipelines d'imputation, encodage, scaling ; contrôles anti-fuite |
| 4 — Scoring | Comparaison logistique, Random Forest et XGBoost sur Home Credit |
| 5 — Fraude | Modèles pondérés/SMOTE, seuil de coûts illustratif, analyse FP/FN et fenêtres temporelles |
| 6 — Régression | Perte de principal Lending Club, modèles comparés, split temporel, résidus |
| 7 — Segmentation | K-Means, silhouette, PCA, profils, Isolation Forest |
| 8 — Interprétabilité | SHAP global/local, recherche ciblée de paramètres, calibration et écarts descriptifs |
| 9 — Application | Interface Streamlit avec scoring de crédit, fraude et segmentation |
| 10 — Livrables | Rapports, manifeste d'artefacts, comparaison globale, présentation et checklist |

## Résultats de référence

- **Home Credit :** XGBoost atteint AP 0,2792 et ROC-AUC 0,7805 sur la
  validation stratifiée ; le rappel au seuil 0,5 est 68,46 %. Il n'y a pas de
  holdout temporel final dans cette première expérience.
- **Fraude :** test temporel AP 0,7972 ; au seuil 0,772606 choisi en validation
  pour un scénario FN:FP hypothétique 10:1, rappel 76 %, précision 82,61 %,
  18 fraudes manquées et 12 alertes faussement positives.
- **Lending Club :** sur le test 2016–2018, MAE 3 005,24 $, RMSE 5 495,31 $,
  R² 0,157. La sous-estimation des prêts `Charged Off` et le biais de sélection
  des dossiers clôturés sont importants.
- **Bank Marketing :** K-Means retient k=2, silhouette échantillonnée 0,2749 ;
  Isolation Forest marque 3 % selon un réglage expérimental, faute de labels
  d'anomalie.
- **Calibration fraude :** après ajustement Platt sur validation, le Brier du
  test passe de 0,000632 à 0,000400 ; cette mesure ne garantit pas une
  calibration future.

La table machine-readable est [`model-comparison.csv`](./model-comparison.csv).
Ces mesures portent sur des tâches, cibles, populations et splits distincts ;
elles ne forment pas un classement multi-critères commun.

## Architecture de livraison

- `src/` contient les chargeurs, features, évaluateurs, explications et
  schémas d'inférence.
- `notebooks/` contient les analyses exécutables.
- `app.py` sert la démonstration Streamlit.
- `models/manifest.json` liste les empreintes des modèles, leurs versions,
  leurs schémas et le seuil illustratif fraude.
- `models/*.joblib` sont de petits pipelines versionnés ; les jeux de données
  et sorties intermédiaires volumineuses restent ignorés par Git.
- `docs/` réunit les rapports, l'inventaire, la présentation et la checklist.

## Reproduction

1. Utiliser Python 3.12 recommandé (les versions de construction sont
   enregistrées dans `models/manifest.json`).
2. Créer un environnement et installer les dépendances :

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

3. Déposer les données brutes dans `data/raw/<jeu>/` conformément à
   [`inventaire-donnees.md`](./inventaire-donnees.md).
4. Lancer l'interface :

   ```bash
   streamlit run app.py
   ```

5. Pour recalculer les résultats, exécuter les notebooks depuis la racine.
   `08_interpretabilite_comparaison_globale.ipynb` s'appuie sur les données
   brutes locales et peut lire plusieurs gigaoctets au fil des blocs.
6. Vérifier les tests :

   ```bash
   python -m unittest discover -s tests -v
   ```

Les artefacts joblib sont des fichiers de confiance du dépôt ; ne jamais
charger d'artefact joblib non fiable.

## Limites de déploiement

Les prototypes n'incluent pas authentification, autorisation, audit des
utilisateurs, persistance de décisions, surveillance en production,
provisionnement sécurisé, exigences de disponibilité, validation juridique,
gestion de consentement ou protection de données d'entrée hors du processus
local. Les formulaires Home Credit omettent les historiques multi-tables et
ne sont pas un substitut à un dossier complet. La mise en production exige
une gouvernance distincte, des données autorisées, des validations
indépendantes et des contrôles de risque humain/juridique.
