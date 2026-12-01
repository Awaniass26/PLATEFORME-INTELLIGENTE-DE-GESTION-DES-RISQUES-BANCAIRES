# Checklist de livraison

## Code et données

- [x] Cinq datasets inventoriés et séparés par population.
- [x] Données brutes et sorties intermédiaires exclues de Git.
- [x] Pipelines prétraités dans l'entraînement pour éviter la fuite train/test.
- [x] Cibles, exclusions, périodes et seuils documentés.
- [x] Tests unitaires couvrant chargement, features, métriques, calibration et
  schémas d'entrée.

## Modèles et interprétation

- [x] Comparaisons de modèles et résultats mesurés consignés.
- [x] SHAP global/local pour Home Credit, fraude et Lending Club.
- [x] Platt scaling entraîné sur validation et évalué sur un test temporel.
- [x] Analyse de groupe documentée comme descriptive, sans conclusion de
  conformité ou causalité.
- [x] Biais de censure/sélection Lending Club et manque de labels fraude
  décrits.

## Application et artefacts

- [x] Écrans Streamlit scoring Home Credit, fraude et segmentation.
- [x] Entrées CSV vérifiées contre le schéma du modèle.
- [x] Empreintes SHA-256 et versions d'entraînement dans `models/manifest.json`.
- [x] Modèles joblib versionnés et limites de confiance/compatibilité
  documentées.
- [x] Les données importées par l'application ne sont pas écrites sur disque.

## Documentation et publication

- [x] README et instructions d'installation/démarrage.
- [x] Rapport final, rapports spécialisés et synthèse des métriques.
- [x] Trame de présentation et checklist de livraison.
- [ ] Relecture métier/juridique des coûts, variables sensibles, biais et
  conditions d'utilisation avant toute utilisation réelle.
- [ ] Recalcul des métriques sur des données récentes et validation indépendante
  avant toute mise en production.
