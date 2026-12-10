# PHASE 6 — INTÉGRATION RESNET50 ET ÉVALUATION FINALE (DATASET/TEST)

Date : 10/12/2026
Statut : **Intégré, vérifié techniquement et évalué une seule fois sur les 50 images de `dataset/test`.**

---

## 1. Modèle retenu et provenance

- **Source exacte** : `models/phase5_confirmation/resnet50/seed_42/best_model.keras` (copie bit-à-bit).
- **Modèle intégré** : `models/fcfa_resnet50.keras` (210,6 Mo).
- **Modèles préservés (intacts)** : `models/fcfa_mobilenetv2.keras` (V1, rollback disponible), `models/fcfa_mobilenetv2_v2.keras`, `models/benchmark/*`, `models/phase5_confirmation/*`.

---

## 2. Modifications effectuées

1. **`src/preprocessing.py`** : ajout et enregistrement sérialisable (`@keras.saving.register_keras_serializable(package="numa")`) de la couche `OfficialResNet50Preprocess` (`RGB → BGR` + centrage Caffe).
2. **`models/fcfa_resnet50.keras`** : création par copie exacte du modèle ResNet50 Phase 5 (`seed=42`).
3. **`predire.py`** :
   - Passage de `MODEL_PATH` vers `models/fcfa_resnet50.keras` et `PRESERVE_ASPECT_RATIO = True` (padding bilinéaire `224×224`, EXIF corrigé).
   - Chargement avec `custom_objects={"OfficialResNet50Preprocess": OfficialResNet50Preprocess}` et cache paresseux unique (`_MODEL_CACHE`).
   - **Rollback documenté** : remettre `MODEL_PATH = BASE_DIR / "models" / "fcfa_mobilenetv2.keras"` et `PRESERVE_ASPECT_RATIO = False` pour revenir instantanément à MobileNetV2 V1.
   - **Inchangés** : signature `predict_banknote(image_path)`, format de retour (`status`, `denomination`, `predicted_class`, `confidence`), `CONFIDENCE_THRESHOLD = 0.70`, interface Streamlit (`app.py`, `ui/*`).

---

## 3. Vérifications techniques pré-évaluation (hors `dataset/test`)

- Syntaxe (`py_compile` sur `src/preprocessing.py`, `predire.py`, `app.py`, `ui/pages/recognition.py`) : **OK**.
- Normalisation unique vérifiée dans le graphe chargé : `['resnet50_preprocess']` (aucune double normalisation Caffe) : **OK**.
- Ordre des 5 classes conforme à `models/class_names.json` (`['1000', '10000', '2000', '500', '5000']`) et sortie `(None, 5)` : **OK**.
- Entrées prétraitées vérifiées sur images portrait et paysage (`dataset/train`) : `(1, 224, 224, 3)`, `float32`, `[0, 255]`, contrat `predict_banknote` respecté : **OK**.

---

## 4. Résultats de l'évaluation finale unique (`dataset/test`, n = 50)

### Synthèse globale et comparaison avec MobileNetV2 V1

| Métrique (`dataset/test`, n = 50) | MobileNetV2 V1 (historique) | **ResNet50 (Phase 6)** | Écart |
|---|---:|---:|---:|
| **Accuracy globale** | 82,00 % (41/50) | **88,00 % (44/50)** | **+6,00 pts** |
| **Prédictions correctes / incorrectes** | 41 / 9 | **44 / 6** | **−3 erreurs** |
| **Macro F1-score** | 0,8200 | **0,8797** | **+0,0597** |
| **Confiance moyenne** | 61,90 % | **89,20 %** | **+27,30 pts** |
| **Acceptés au seuil `0,70`** | 19 / 50 (38,0 %) | **47 / 50 (94,0 %)** | **+56,0 pts** |
| **Précision sélective (`>= 0,70`)** | 89,47 % (17/19) | **89,36 % (42/47)** | Stable (+25 vrais billets acceptés) |
| **Temps moyen d'inférence CPU** | — | **88,22 ms / image** | Fluide sur CPU |

**Vérification sur le cas initial (`dataset/test/10000/WhatsApp Image 2026-12-09 at 19.13.57.jpeg`)** :
- MobileNetV2 V1 : `10000` à **54,04 %** → rejeté (`Reprends la photo`).
- **ResNet50 Phase 6** : **`10000` FCFA à 75,68 % → ACCEPTÉ**.

### Métriques par coupure (10 images par classe)

| Coupure | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| **500 FCFA** | 0,9091 | **1,0000** | **0,9524** | 10 |
| **1 000 FCFA** | **1,0000** | 0,9000 | **0,9474** | 10 |
| **2 000 FCFA** | **1,0000** | 0,7000 | 0,8235 | 10 |
| **5 000 FCFA** | 0,7500 | 0,9000 | 0,8182 | 10 |
| **10 000 FCFA** | 0,8182 | 0,9000 | **0,8571** | 10 |

---

## 5. Analyse des 6 erreurs et confusions `5 000 ↔ 10 000`

| Image (`dataset/test`) | Vraie classe | Prédite | Confiance | Acceptée (`>= 0,70`) |
|---|---|---|---:|:---:|
| `1000/WhatsApp Image 2026-12-09 at 20.00.26.jpeg` | `1000` | `500` | 86,23 % | Oui |
| `10000/WhatsApp Image 2026-12-09 at 17.51.41.jpeg` | `10000` | `5000` | 77,20 % | Oui |
| `2000/WhatsApp Image 2026-12-09 at 18.21.09 (3).jpeg` | `2000` | `5000` | 84,00 % | Oui |
| `2000/WhatsApp Image 2026-12-09 at 18.21.24.jpeg` | `2000` | `5000` | 74,98 % | Oui |
| `2000/WhatsApp Image 2026-12-09 at 19.34.42.jpeg` | `2000` | `10000` | 78,28 % | Oui |
| `5000/WhatsApp Image 2026-12-09 at 19.37.11.jpeg` | `5000` | `10000` | 51,36 % | **Non (rejetée)** |

- **Confusions `5 000 ↔ 10 000`** : seulement **2 cas sur 20 billets** (`10000 → 5000` une fois à 77,2 % ; `5000 → 10000` une fois à 51,4 %, rejeté par le seuil `0,70`).
- **Point faible restant** : le rappel sur **`2 000` FCFA** (`7/10`, 2 billets confondus avec `5000` et 1 avec `10000`), et 5 erreurs sur 6 qui franchissent le seuil `0,70` (car ResNet50 produit des probabilités beaucoup plus franches).

---

## 6. Limites observées et état de fonctionnement

- **Application NUMA** : opérationnelle immédiatement via `streamlit run app.py` et `python predire.py <photo>` sans aucune modification d'interface.
- **Limites connues** :
  1. Classifieur fermé à 5 classes (pas encore de classe « hors sujet / non-billet »).
  2. Taille du modèle `fcfa_resnet50.keras` = 210,6 Mo (réductible à ~95 Mo en réexportant avec `include_optimizer=False` si souhaité).
  3. Le seuil `0,70` n'a pas été recalibré sur ResNet50 (5 erreurs sur 6 ont une confiance entre 75 % et 86 %).

---

## 7. Artefacts générés

- `models/fcfa_resnet50.keras`
- `results/phase6_integration/confusion_matrix_test.png`
- `results/phase6_integration/test_evaluation.json`
- `results/phase6_integration/PHASE_6_FINAL_REPORT.md`
