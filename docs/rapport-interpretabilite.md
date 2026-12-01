# Rapport — interprétabilité, calibration et diagnostics globaux

Résultats du notebook
[`08_interpretabilite_comparaison_globale.ipynb`](../notebooks/08_interpretabilite_comparaison_globale.ipynb),
exécuté sur les artefacts versionnés du dépôt. Les valeurs SHAP ont été
calculées sur des échantillons de référence ; les dossiers et profils ne sont
pas des résultats causaux.

## Comparaison des modules

La synthèse mesurée est dans [`model-comparison.csv`](./model-comparison.csv).
Les modules ne sont pas classés entre eux : classification de défaut,
détection fraude, régression financière et clustering ont des cibles,
populations, splits et métriques différents.

| Module | Modèle retenu auparavant | Résultat principal observé |
|---|---|---|
| Home Credit | XGBoost | AP validation 0,2792 ; ROC-AUC 0,7805 ; rappel 68,46 % au seuil 0,5 |
| Fraude | XGBoost pondéré | AP test temporel 0,7972 ; précision 82,61 %, rappel 76,00 % au seuil validation 0,7726 |
| Lending Club | XGBoost Regressor | MAE test 3 005,24 $, RMSE 5 495,31 $, R² 0,157 |
| Bank Marketing | K-Means (k=2) | Silhouette finale échantillonnée 0,2749 |

Les autres modèles comparés et leurs métriques sont détaillés dans les rapports
spécifiques Home Credit, fraude, Lending Club et segmentation.

## Recherche ciblée d'hyperparamètres fraude

Trois configurations XGBoost ont été comparées à la référence sur les mêmes
fenêtres temporelles, avec Average Precision comme critère de sélection sur
validation. La configuration de référence a été conservée :

| Configuration | Arbres | Profondeur | Taux d'apprentissage | Lambda | AP validation |
|---|---:|---:|---:|---:|---:|
| **Référence sauvegardée** | **350** | **4** | **0,05** | **2** | **0,77894** |
| Plus d'arbres | 500 | 4 | 0,03 | 5 | 0,77832 |
| Arbres plus profonds | 280 | 5 | 0,05 | 2 | 0,77686 |
| Plus régularisé | 450 | 3 | 0,04 | 5 | 0,76905 |

La recherche est ciblée, pas exhaustive. Les paramètres du modèle Home Credit
et Lending Club sont documentés et conservés comme modèles de référence ; cette
étape ne prétend pas avoir optimisé exhaustivement leurs espaces de recherche.

## Calibration fraude

Un calibrateur logistique de Platt est ajusté uniquement à partir des scores et
étiquettes de la validation, puis comparé aux probabilités brutes sur le test
temporel final (56 962 transactions, 75 fraudes). Le Brier score et l'ECE sont
meilleurs sur ce test pour la calibration retenue :

| Probabilités test | Brier | ECE |
|---|---:|---:|
| Brutes | 0,000632 | 0,001359 |
| Platt (ajusté sur validation) | **0,000400** | **0,000137** |

Cette amélioration mesurée ne garantit pas la calibration sur d'autres périodes
ou populations. Le seuil d'alerte reste **0,772606**, choisi sur la validation
pour un ratio de coût hypothétique FN:FP de 10:1 ; les performances de test au
seuil précédemment rapportées restent 57 TP, 18 FN et 12 FP. L'application
affiche probabilités brute et calibrée mais prend la décision de démonstration
avec le seuil appliqué à la probabilité brute.

## SHAP global et local

SHAP utilise la sortie brute du modèle XGBoost, après le prétraitement ajusté.
Les importances globales sont les moyennes des valeurs absolues sur les
échantillons expliqués. Les contributions locales sont signées et exprimées
sur l'échelle brute (marge/log-odds pour classification ; dollars prédits
avant bornage pour Lending Club).

Principales variables globales mesurées :

- **Fraude :** V14 (1,444), V4 (1,113), V12 (0,966), V10 (0,747), V11 (0,622).
- **Home Credit :** `EXT_SOURCE_3` (0,325), `EXT_SOURCE_2` (0,294),
  `BUREAU_AMT_CREDIT_SUM_MIN` (0,139), `AMT_ANNUITY` (0,129),
  `PREVIOUS_CNT_PAYMENT_MAX` (0,115).
- **Lending Club :** mensualité (`installment`, 947,71 $), montant demandé
  (`loan_amnt`, 703,14 $), montant financé (`funded_amnt`, 655,67 $),
  taux (`int_rate`, 359,36 $), nombre de comptes (`total_acc`, 317,23 $).

Les figures globales et locales reproductibles sont générées par le notebook
dans `reports/generated/` (dossier local ignoré par Git) ; les tableaux et
figures exécutés sont intégrés dans le notebook. Une valeur SHAP décrit une
décomposition du modèle sous une définition de background, pas une cause ou
une justification réglementaire. Les variables corrélées et le changement de
population peuvent modifier l'attribution.

## Diagnostics descriptifs de groupes

Sur un échantillon de 600 dossiers de validation Home Credit, les résultats au
seuil 0,5 diffèrent entre les modalités observées de `CODE_GENDER` :

| Groupe | Effectif | Prévalence défaut | Taux sélection | Rappel | Taux de faux positifs |
|---|---:|---:|---:|---:|---:|
| F | 406 | 6,65 % | 25,62 % | 59,26 % | 23,22 % |
| M | 194 | 10,31 % | 44,33 % | 90,00 % | 39,08 % |

Ces écarts signalent qu'une revue plus approfondie est nécessaire ; ils ne
permettent pas d'attribuer une cause, une discrimination ou une conformité.
L'échantillon est limité, et l'observation d'un champ de genre sensible dans
les données n'est ni une approbation de son usage ni une conclusion d'équité.
Le jeu fraude est anonymisé : l'analyse par montants n'est pas une analyse
d'équité démographique.

## Risques éthiques et réserves

- Les explications globales et locales ne rendent pas les modèles causaux,
  justes ou explicables à la personne concernée.
- Les données historiques peuvent contenir des décisions, biais de sélection
  ou proxys hérités ; les performances moyennes masquent des différences par
  sous-groupe.
- Le jeu fraude ne fournit ni identité, ni coût net ni groupe démographique.
  Le coût FN:FP 10:1 est un scénario pédagogique, non un coût métier mesuré.
- La sélection des prêts Lending Club est conditionnée aux statuts clôturés ;
  la perte observée n'est pas la perte finale garantie.
- Toute calibration, seuil ou explication doit être réévalué en cas de dérive,
  de changement de population, d'horizon ou de coût.
- Ces prototypes ne doivent pas être utilisés pour accorder/refuser un crédit,
  traiter différemment des clients ou déclencher une action automatisée.
