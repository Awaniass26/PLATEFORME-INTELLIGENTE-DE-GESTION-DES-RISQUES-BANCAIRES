# Rapport — régression de perte Lending Club

Résultats du notebook
[`06_regression_lending_club.ipynb`](../notebooks/06_regression_lending_club.ipynb),
exécuté localement sur le CSV `accepted_2007_to_2018Q4.csv`. Le modèle et les
fichiers détaillés de prédictions sont des artefacts locaux ignorés par Git ;
ce rapport contient les principaux résultats reproductibles.

## Définition et périmètre de la cible

La cible est la perte de principal nette observée au snapshot du dataset :

```text
perte = min(funded_amnt, max(0, funded_amnt - total_rec_prncp - recoveries))
```

Les prêts `Fully Paid` et `Charged Off`, ainsi que les variantes de ces deux
statuts « Does not meet the credit policy », sont admissibles si la date,
le montant financé et les éléments de cible sont valides. Dans ce CSV, le
balayage par blocs a examiné 2 260 701 lignes, parmi lesquelles 1 348 059
prêts clôturés admissibles à la cible. Un échantillon uniforme, déterministe
(graine 42), de 100 000 prêts a servi à la modélisation.

Cette perte exclut intérêts, frais et valeur temporelle de l'argent. Elle
représente une observation à la date d'extraction, non une perte finale garantie.
Les cibles sont nulles pour 79,90 % de l'échantillon et positives pour 20,10 %,
ce qui rend la distribution très concentrée en zéro et fortement asymétrique.

## Variables, fuite et validation temporelle

Les 41 prédicteurs sont connus à l'octroi ou au financement, par exemple le
montant, le terme, le taux, le grade, le revenu et les caractéristiques du
dossier. Le modèle est donc défini pour estimer la perte après financement.
`issue_d` n'est utilisé que pour créer les périodes. Le statut, les remboursements,
recouvrements, paiements et autres colonnes postérieures sont exclus des
prédicteurs. Imputation, scaling et encodage sont ajustés dans chaque pipeline
sur le train uniquement.

| Période d'émission | Prêts échantillonnés | Perte moyenne | Pertes positives |
|---|---:|---:|---:|
| Entraînement, avant 2015 | 33 787 | 1 451,27 $ | 17,18 % |
| Validation, 2015 | 27 782 | 1 961,94 $ | 20,41 % |
| Test final, 2016–2018 | 38 431 | 2 543,94 $ | 22,45 % |

Cette hausse de la perte moyenne et de la fréquence des pertes positives
entre les fenêtres montre une dérive temporelle importante dans cet échantillon.

## Comparaison des modèles

Le choix est fait sur la MAE bornée de validation ; le test final n'est pas
utilisé pour choisir les paramètres ou le modèle. Toutes les valeurs sont en
dollars sauf R².

| Modèle | MAE validation | RMSE validation | R² validation |
|---|---:|---:|---:|
| **XGBoost** | **2 419,04 $** | 4 383,30 $ | 0,206 |
| Random Forest | 2 420,15 $ | 4 400,95 $ | 0,200 |
| Lasso | 2 477,23 $ | 4 496,96 $ | 0,165 |
| Ridge | 2 504,26 $ | 4 442,08 $ | 0,185 |
| Régression linéaire | 2 542,59 $ | 4 434,77 $ | 0,188 |
| Baseline moyenne train | 2 836,04 $ | 4 946,07 $ | -0,011 |

XGBoost devance la Random Forest de seulement 1,11 $ de MAE sur la validation ;
ce faible écart ne suffit pas à établir une supériorité robuste. Les prédictions
finales sont bornées entre zéro et le principal financé. Le pourcentage de
prédictions test nécessitant cette borne était de 4,30 % pour XGBoost.

## Évaluation finale et erreurs

Le modèle XGBoost choisi sur la validation obtient sur le test temporel :

| Mesure | Test final |
|---|---:|
| MAE | 3 005,24 $ |
| RMSE | 5 495,31 $ |
| R² | 0,157 |
| Nombre de prêts | 38 431 |
| Baseline moyenne train — MAE | 3 346,17 $ |
| Baseline moyenne train — RMSE | 6 083,94 $ |
| Baseline moyenne train — R² | -0,033 |

La MAE test dépasse la validation, cohérente avec l'augmentation des pertes
observées dans les millésimes plus récents. Le R² reste modeste : ces résultats
sont exploratoires, pas une mesure de performance opérationnelle.

L'erreur moyenne est réelle moins prédite ; un résidu positif signifie que le
modèle sous-estime la perte :

| Statut test | Prêts | Perte moyenne | Prédiction moyenne | Biais moyen | MAE |
|---|---:|---:|---:|---:|---:|
| Charged Off | 8 644 | 11 310,29 $ | 2 446,37 $ | +8 863,92 $ | 8 884,43 $ |
| Fully Paid | 29 787 | 0,00 $ | 1 299,13 $ | -1 299,13 $ | 1 299,13 $ |

Cette forte erreur par statut illustre la difficulté d'une régression de perte
directe avec une cible comportant près de 80 % de zéros : la prédiction moyenne
générale sous-estime fortement les pertes des prêts radiés et surestime les
prêts remboursés. La distribution des résidus et les diagnostics par grade et
année d'émission sont produits dans le notebook. Les fichiers détaillés dans
`reports/generated/` ne sont pas suivis par Git.

L'erreur moyenne test reste positive pour chacun des grades : de +225,71 $ en
grade A à +2 752,73 $ en grade F ; la MAE augmente de 925,19 $ (A) à 7 990,54 $
(G). Par millésime test, le biais moyen est de +868,04 $ en 2016, +1 237,50 $
en 2017 et +846,30 $ en 2018. Le modèle sous-estime donc les pertes dans chaque
segment, avec une erreur particulièrement importante pour les grades les plus
risqués.

## Limites d'interprétation

- Les prêts `Current`, en retard, en période de grâce ou sans issue terminale
  exploitable sont exclus ; leur résultat futur est censuré, pas égal à zéro.
  Conditionner sur les seuls prêts clôturés introduit un biais de sélection/
  survie, particulièrement pour les émissions récentes.
- Des recouvrements ultérieurs peuvent modifier la perte d'un `Charged Off`.
  La cible est la perte nette observée à la date d'extraction, non la perte à vie.
- Le CSV accepté ne permet pas de mesurer les pertes des demandes refusées.
- Le split temporel utilise des prêts clôturés appartenant à des millésimes
  différents ; l'horizon de maturité des cohortes n'est pas homogène.
- L'échantillon de 100 000 observations est reproductible mais ne remplace pas
  une évaluation sur la population complète. Les résultats restent spécifiques
  au jeu historique et aux choix de définition ci-dessus.
- Une MAE en dollars ne suffit pas pour décider d'un crédit ou tarifer un prêt.
  L'exposition, les intérêts, frais, délais de recouvrement et coûts métier ne
  sont pas modélisés. Aucun résultat ne doit être utilisé pour une décision
  réelle concernant des emprunteurs.
