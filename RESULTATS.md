# NUMA — Rapport des résultats expérimentaux

## 1. Objectif

Évaluer les performances d'un système de reconnaissance automatique des cinq dénominations de billets FCFA de la gamme actuelle de la BCEAO.

## 2. Dataset

Le dataset comprend 150 photographies réparties entre cinq classes.

| Dénomination | Images totales | Entraînement | Test |
|---|---:|---:|---:|
| 500 FCFA | 30 | 20 | 10 |
| 1 000 FCFA | 30 | 20 | 10 |
| 2 000 FCFA | 30 | 20 | 10 |
| 5 000 FCFA | 30 | 20 | 10 |
| 10 000 FCFA | 30 | 20 | 10 |
| **Total** | **150** | **100** | **50** |

Les images de test ont été conservées séparément et n'ont pas été utilisées pendant l'entraînement.

## 3. Comparaison des architectures

Deux architectures ont été comparées : ResNet50 et DenseNet121.

| Modèle | Accuracy moyenne | Macro F1-score |
|---|---:|---:|
| ResNet50 | 90,00 % | 0,9014 |
| DenseNet121 | 76,00 % | — |

La validation a été réalisée sur cinq partitions avec les graines 42, 123, 2026, 77 et 99.

ResNet50 a été retenu en raison de ses meilleurs résultats expérimentaux et de sa meilleure stabilité sur les validations répétées.

## 4. Évaluation finale

L'évaluation finale a été réalisée sur les 50 images du jeu de test indépendant.

| Indicateur | Résultat |
|---|---:|
| Accuracy | 88,00 % |
| Macro F1-score | 87,97 % |
| Confiance moyenne | 89,20 % |
| Prédictions acceptées | 47 / 50 |
| Précision des prédictions acceptées | 89,36 % |

Le modèle a correctement classé 44 images sur 50.

## 5. Résultats par dénomination

| Dénomination | Précision | Rappel | F1-score |
|---|---:|---:|---:|
| 500 FCFA | 90,91 % | 100 % | 95,24 % |
| 1 000 FCFA | 100 % | 90 % | 94,74 % |
| 2 000 FCFA | 100 % | 70 % | 82,35 % |
| 5 000 FCFA | 75 % | 90 % | 81,82 % |
| 10 000 FCFA | 81,82 % | 90 % | 85,71 % |

## 6. Matrice de confusion

La matrice de confusion présente les prédictions correctes et incorrectes pour chacune des cinq dénominations.

![Matrice de confusion finale](results/phase6_integration/confusion_matrix_test.png)

Fichier source : `results/phase6_integration/confusion_matrix_test.png`.

## 7. Analyse de trois erreurs

Six erreurs de classification ont été observées pendant l'évaluation.

### Erreur 1 : 1 000 FCFA prédit comme 500 FCFA

- Classe réelle : 1 000 FCFA.
- Classe prédite : 500 FCFA.
- Confiance : 86,23 %.

Cette erreur montre qu'une confiance élevée ne garantit pas une classification correcte.

### Erreur 2 : 2 000 FCFA prédit comme 5 000 FCFA

- Classe réelle : 2 000 FCFA.
- Classe prédite : 5 000 FCFA.
- Confiance : 84,00 %.

Cette confusion contribue à la diminution du rappel de la classe 2 000 FCFA.

### Erreur 3 : 5 000 FCFA prédit comme 10 000 FCFA

- Classe réelle : 5 000 FCFA.
- Classe prédite : 10 000 FCFA.
- Confiance : 51,36 %.
- Décision : prédiction rejetée.

Le seuil de confiance fixé à 0,70 a permis au système de demander une nouvelle photographie.

## 8. Gestion de l'incertitude

NUMA utilise un seuil de confiance de 0,70.

Lorsque la confiance de prédiction est inférieure à ce seuil, le système demande à l'utilisateur de reprendre la photographie.

Ce mécanisme permet de limiter les prédictions incertaines, sans garantir l'absence d'erreurs.

## 9. Limites identifiées

- Le rappel de la classe 2 000 FCFA est de 70 %.
- Certaines erreurs présentent une confiance élevée.
- Le dataset reste limité en volume.
- Les conditions réelles de photographie peuvent affecter les performances.

## 10. Perspectives d'amélioration

- Enrichir le dataset avec davantage de photographies.
- Diversifier les conditions d'éclairage et les arrière-plans.
- Améliorer la reconnaissance des classes présentant des confusions.
- Évaluer le modèle sur un ensemble plus important de photographies réelles.

## 11. Conclusion

ResNet50 atteint une accuracy de 88 % sur le jeu de test de NUMA.

Les résultats montrent que le modèle reconnaît correctement la majorité des billets étudiés. Des améliorations restent nécessaires, particulièrement pour la dénomination de 2 000 FCFA.

