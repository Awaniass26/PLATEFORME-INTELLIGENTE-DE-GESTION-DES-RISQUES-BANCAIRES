# Présentation du projet — trame de démonstration

## Titre

**Plateforme intelligente de gestion des risques bancaires — projet pédagogique
de data science et de machine learning**

## Déroulé suggéré (8–10 minutes)

1. **Contexte et objectif (1 min)** — explorer différents risques bancaires
   sans fusionner des populations incompatibles ; prototypes non décisionnels.
2. **Données et qualité (1 min)** — cinq datasets publics, censure Lending
   Club, déséquilibre extrême fraude, fuite `duration` Bank Marketing.
3. **Scoring Home Credit (1 min)** — agrégations multi-tables et comparaison de
   modèles ; AP validation 0,2792, seuil 0,5 à interpréter avec précaution.
4. **Fraude (1 min)** — séparation temporelle, SMOTE/pondération, seuil
   illustratif 10:1 ; 18 FN et 12 FP au test.
5. **Perte Lending Club (1 min)** — cible nette de principal observée et split
   temporel ; MAE test 3 005,24 $, mais forte sous-estimation `Charged Off`.
6. **Segments et anomalies (1 min)** — deux profils K-Means et seuil
   Isolation Forest expérimental, sans labels d'anomalie.
7. **Interprétabilité (1–2 min)** — graphiques SHAP global/local ; contributions
   du modèle, non causes. Calibration Platt mesurée sur un test temporel.
8. **Application Streamlit (1 min)** — présenter le formulaire fictif, importer
   un fichier fraude et charger des clients Bank Marketing.
9. **Conclusion (1 min)** — expliquer biais/censure, éthique, validation
   indépendante et besoins métier avant toute expérimentation réelle.

## Message final

Un score ou une explication n'est pas une décision juste par défaut. Les
résultats dépendent de la population, des variables, des périodes observées,
de la maturité des dossiers et des coûts. La démonstration sert à rendre ces
hypothèses visibles, pas à automatiser une décision concernant une personne.
