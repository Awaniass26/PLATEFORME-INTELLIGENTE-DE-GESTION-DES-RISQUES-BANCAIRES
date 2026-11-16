# Rapport — segmentation et anomalies Bank Marketing

Résultats du notebook
[`07_segmentation_anomalies_bank_marketing.ipynb`](../notebooks/07_segmentation_anomalies_bank_marketing.ipynb),
exécuté localement sur la variante UCI `bank-full.csv`.

## Données et choix anti-fuite

Le dataset contient 45 211 clients et 17 colonnes. Aucun doublon ni NaN
explicite n'a été observé ; 5 289 clients (11,70 %) ont souscrit à l'offre
dans les données historiques.

K-Means et Isolation Forest utilisent 12 variables de profil/historique :
âge, solde, emploi, statut familial, éducation, défaut déclaré, prêts, nombre
de contacts antérieurs, délai depuis un contact antérieur et résultat d'une
campagne passée. Les catégories `unknown` sont conservées. `pdays=-1` signifie
« pas de contact précédent enregistré » ; une variable indicatrice distingue
ce cas du délai manquant.

La cible `y`, la durée de l'appel `duration` et les variables de contexte de la
campagne en cours (`contact`, `day`, `month`, `campaign`) sont écartées. En
particulier, `duration` n'est connue qu'après l'appel. `y` est utilisée
uniquement après la segmentation pour présenter un taux historique de
souscription, sans intervenir dans l'apprentissage des groupes.

Les soldes sont transformés par `sign(x) × log1p(abs(x))`, les nombres de
contacts et délais passés par `log1p`, puis les numériques sont imputés et
scalés de manière robuste. Les variables catégorielles sont imputées et
encodées one-hot. UMAP n'était pas présent dans l'environnement ; une PCA
scikit-learn a été retenue sans installer de dépendance supplémentaire.

## Segments K-Means

La silhouette a été comparée pour k de 2 à 8 sur un échantillon de recherche
de 20 000 clients. k=2 obtient le meilleur score ; le modèle final est réajusté
sur les 45 211 clients.

| k | Silhouette de recherche |
|---:|---:|
| **2** | **0,2820** |
| 3 | 0,2482 |
| 4 | 0,1538 |
| 5 | 0,1489 |
| 6 | 0,1441 |
| 7 | 0,1312 |
| 8 | 0,1301 |

La silhouette finale échantillonnée sur 3 000 clients est **0,2749**. Elle
reste une mesure descriptive de cohésion/séparation dans cet espace de
variables, et non une validation métier indépendante.

| Segment | Clients | Part | Âge médian | Solde médian brut | Crédit immobilier | Prêt personnel | Contacts passés moyens | Contact antérieur connu | Réponse passée réussie | Souscription historique |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 37 040 | 81,93 % | 39 | 674 | 54,64 % | 14,23 % | 0,62 | 19,54 % | 3,83 % | 12,73 % |
| 1 | 8 171 | 18,07 % | 39 | 0 | 59,85 % | 24,15 % | 0,39 | 12,48 % | 1,14 % | 7,04 % |

**Personas descriptifs :**

- **Segment 0 — solde médian positif et plus faible part de prêts personnels :**
  catégorie d'emploi la plus fréquente `management`, majoritairement mariés
  et de niveau secondaire. La souscription historique est de 12,73 %.
- **Segment 1 — solde médian nul et davantage de prêts personnels :** catégorie
  d'emploi la plus fréquente `blue-collar`, également majoritairement mariés
  et de niveau secondaire. La part de prêts personnels est de 24,15 % et la
  souscription historique de 7,04 %.

Ces libellés résument les médianes et catégories les plus fréquentes ; ils ne
sont ni des catégories officielles ni des profils exhaustifs. Les taux de
souscription sont des associations historiques, pas des effets causaux ou des
prévisions de campagne.

## Projection PCA

La PCA est ajustée pour visualisation sur un échantillon aléatoire de 5 000
clients. Les deux premières composantes expliquent **40,47 %** de la variance.
La visualisation est donc une projection partielle : les recouvrements ou
séparations vus en deux dimensions ne résument pas toutes les dimensions
utilisées par K-Means.

## Détection d'anomalies — Isolation Forest

Isolation Forest est entraîné sur les mêmes variables transformées. Avec un
paramètre de contamination exploratoire de 3 %, il signale **1 357 clients
(3,00 %)**. La contamination est un seuil de sélection du détecteur, pas une
estimation vérifiée de la proportion de clients réellement atypiques.

| Groupe | Clients | Âge médian | Solde médian | Contacts passés moyens | Contact antérieur connu | Réponse historique réussie | Souscription historique |
|---|---:|---:|---:|---:|---:|---:|---:|
| Signalés | 1 357 | 40 | 227 | 3,66 | 84,45 % | 12,75 % | 18,79 % |
| Non signalés | 43 854 | 39 | 456 | 0,49 | 16,22 % | 3,05 % | 11,48 % |

Les profils signalés ont plus souvent un historique de contacts répétés et
une issue de campagne passée renseignée ; leur taux de souscription observé
est également plus élevé. Ces observations décrivent les sorties du modèle,
elles ne prouvent pas que les clients signalés soient des erreurs, des fraudeurs
ou des risques.

| Segment | Clients | Anomalies | Taux signalé |
|---|---:|---:|---:|
| 0 | 37 040 | 895 | 2,42 % |
| 1 | 8 171 | 462 | 5,65 % |

## Limites et suites

- Il n'existe pas de labels de vérité terrain pour les anomalies ; précision,
  rappel, faux positifs et faux négatifs ne sont pas calculables. Une revue
  métier d'un échantillon de profils serait nécessaire pour évaluer leur
  utilité.
- Le taux de contamination de 3 % est un choix expérimental ; la priorité et
  le nombre de profils à examiner doivent être établis avec les responsables
  métier.
- La silhouette dépend du prétraitement, de la métrique implicite et des
  valeurs de k testées. La partition 2 groupes ne garantit pas des personas
  stables dans le temps ou dans d'autres données.
- Les données sont historiques et spécifiques à une campagne. Les taux de
  souscription ne sont pas des effets causaux et peuvent refléter des
  différences de sélection ou de traitement.
- Une anomalie statistique n'est pas une anomalie négative. Ne pas exclure,
  défavoriser ou contacter automatiquement les clients sur la seule base du
  score Isolation Forest.
