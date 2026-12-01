# Artefacts de démonstration

Les pipelines joblib présents dans ce dossier sont versionnés afin que
l'application Streamlit puisse démarrer immédiatement après installation des
dépendances. `manifest.json` enregistre pour chaque artefact le type du modèle,
le nombre d'entrées, les versions de bibliothèques et son empreinte SHA-256.

| Fichier | Usage |
|---|---|
| `home_credit_best_pipeline.joblib` | Probabilité de défaut Home Credit |
| `fraud_best_pipeline.joblib` | Score brut de fraude sur les variables anonymisées |
| `fraud_probability_calibrator.joblib` | Calibration logistique ajustée sur la validation fraude |
| `lending_club_best_regressor.joblib` | Estimation de perte de principal Lending Club |
| `bank_marketing_segmentation.joblib` | Préprocesseur, K-Means et Isolation Forest |
| `manifest.json` | Schémas, versions, empreintes et seuils de démonstration |
| `decision_thresholds.json` | Seuil fraude choisi sur validation (coûts illustratifs) |

Ces fichiers sont des artefacts `joblib` de confiance, créés par ce dépôt.
Ne chargez jamais un fichier joblib provenant d'une source non fiable : son
chargement peut exécuter du code. L'empreinte du manifeste détecte une
altération accidentelle, mais ne remplace ni une signature cryptographique ni
la vérification de la provenance du dépôt.

Pour reconstruire le pipeline de segmentation, exécuter depuis la racine :

```bash
python -m scripts.build_deployment_artifacts
```

Les autres modèles sont entraînés dans les notebooks `03`, `04` et `06`.
Les versions Python et de bibliothèques consignées dans `manifest.json` sont
les versions de construction ; des changements de version sklearn/XGBoost
peuvent nécessiter de réentraîner les pipelines.
