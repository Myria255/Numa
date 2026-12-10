# PHASE 4 — RAPPORT DU BENCHMARK COMPARATIF MULTI-ARCHITECTURES

Date : 10/12/2026
Protocole : **Comparaison séquentielle sur `dataset/train` uniquement (split stratifié 80/20 : 16 train / 4 val par classe, `SEED = 42`, padding bilinéaire `224×224`, 2 phases). `dataset/test`, les modèles existants et l'interface n'ont pas été modifiés.**

---

## 1. Tableau comparatif global (Validation, n = 20)

| Architecture | Train Acc | Train Loss | Val Acc | Val Loss | Macro F1 | Temps train | Taille `.keras` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ResNet50** | 98,75 % | 0,0494 | **85,0 %** (17/20) | **0,3593** | **0,8444** | 180,7 s | 200,84 Mo |
| **DenseNet121** | 97,50 % | 0,2870 | **85,0 %** (17/20) | 0,7056 | **0,8389** | 223,8 s | 33,20 Mo |
| **MobileNetV2** | 100,00 % | 0,0419 | 70,0 % (14/20) | 1,0532 | 0,6992 | **63,1 s** | **20,80 Mo** |
| **EfficientNetB0** | 97,50 % | 0,1151 | 65,0 % (13/20) | 0,6416 | 0,6278 | 67,1 s | 27,67 Mo |
| **InceptionV3** | 98,75 % | 0,0818 | 60,0 % (12/20) | 0,8096 | 0,5843 | 157,5 s | 123,68 Mo |

*(Note technique : chaque architecture utilise sa normalisation spécifique — `[-1, 1]` pour MobileNetV2 et InceptionV3, `[0, 255]` natif pour EfficientNetB0, normalisation ImageNet pour DenseNet121 et centrage ImageNet pour ResNet50. InceptionV3 a été évalué en `224×224` par homogénéité alors que sa résolution nominale est `299×299`.)*

---

## 2. F1-score par coupure (validation, 4 images par classe)

| Architecture | 500 FCFA | 1 000 FCFA | 2 000 FCFA | 5 000 FCFA | 10 000 FCFA |
|---|---:|---:|---:|---:|---:|
| **ResNet50** | 0,667 | 0,667 | **1,000** | **0,889** | **1,000** |
| **DenseNet121** | **0,889** | **1,000** | 0,889 | 0,750 | 0,667 |
| **MobileNetV2** | 0,750 | 0,500 | 0,889 | 0,500 | 0,857 |
| **EfficientNetB0** | 0,333 | 0,667 | 0,889 | 0,750 | 0,500 |
| **InceptionV3** | 0,333 | 0,571 | 0,750 | 0,600 | 0,667 |

---

## 3. Analyse détaillée

### Généralisation et surapprentissage
- Toutes les architectures atteignent **97,5 % à 100 %** sur les 80 images d'entraînement (signe de surapprentissage inévitable avec 16 images/classe).
- **ResNet50** présente la meilleure généralisation sur ce split (`val_loss = 0,3593`, `val_acc = 85 %`, 3 erreurs seulement), suivi de près par **DenseNet121** (`val_acc = 85 %`, `val_loss = 0,7056`, 3 erreurs).
- **EfficientNetB0** obtient une `val_loss` bien maîtrisée (`0,6416`, 2e meilleure) malgré une accuracy de 65 %, signe de probabilités mieux calibrées que MobileNetV2 (`val_loss = 1,0532`).

### Focus sur les confusions `5000 ↔ 10000` et faux positifs `5000`
- **ResNet50** : **0 confusion `10000 ↔ 5000`** (`10000` à 4/4, `5000` à 4/4) et seulement 1 faux positif `500 → 5000` (`19.40.36.jpeg`).
- **DenseNet121** : 1 confusion `10000 → 5000` (`19.40.39.jpeg` à faible confiance `28,27 %`), et 0 faux positif sur `5000` depuis les autres classes.
- **MobileNetV2 / EfficientNetB0 / InceptionV3** : restent plus sensibles aux confusions sur `5000` et `10000` (notamment `19.40.39.jpeg`, `19.37.07.jpeg` et `17.51.35.jpeg`).

### Compromis précision / taille / vitesse
- **ResNet50** : meilleure précision et perte de validation, mais **très lourd (200,8 Mo)** et le plus lent sur CPU.
- **DenseNet121** : même accuracy (85 %) et Macro F1 quasi identique (`0,839` vs `0,844`), pour une taille **6× plus légère (33,2 Mo)**.
- **MobileNetV2** : le plus léger (**20,8 Mo**) et le plus rapide à entraîner et inférer, mais en retrait de 15 pts sur ce split.

---

## 4. Limites statistiques du benchmark

- **Taille de validation = 20 images (4 par classe)** : un écart de 1 à 3 images représente 5 à 15 points d'accuracy. Ces résultats sont **exploratoires et indicatifs** : ils ne permettent pas à eux seuls de figer définitivement un modèle de production.
- **Facteur limitant** : le volume du dataset (16 images train / classe) reste la contrainte principale.

---

## 5. Deux architectures les plus prometteuses pour une phase de confirmation

1. **DenseNet121** — meilleur compromis global (**85 % val_acc**, **33,2 Mo**, excellente régularité sur 4 classes sur 5).
2. **ResNet50** — meilleure perte de validation (**0,3593**) et meilleure séparation **`5000` / `10000`**, à confirmer si la taille (~200 Mo) et la latence CPU sont acceptables pour le déploiement.

*(MobileNetV2 reste une excellente référence légère si une contrainte mobile/CPU stricte prévaut.)*

---

## 6. Artefacts générés

- Modèles sauvegardés : `models/benchmark/{mobilenetv2,efficientnetb0,resnet50,densenet121,inceptionv3}/best_model.keras` + `history.json`
- Tableau CSV : `results/phase4_benchmark/metrics_comparison.csv`
- Résumé JSON : `results/phase4_benchmark/benchmark_summary.json`
- Matrices de confusion : `results/phase4_benchmark/confusion_matrices.png`
- Courbes d'apprentissage : `results/phase4_benchmark/learning_curves.png`
