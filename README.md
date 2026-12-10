# NUMA : Reconnaissance intelligente des billets FCFA

NUMA est une application de reconnaissance automatique des billets de banque FCFA de la gamme actuelle de la BCEAO, destinée aux huit pays de l'Union économique et monétaire ouest-africaine (UEMOA).

À partir d'une photographie du recto ou du verso d'un billet, NUMA utilise un modèle de Deep Learning basé sur **ResNet50** pour identifier sa dénomination.

## Fonctionnalités

- Reconnaissance de cinq dénominations : 500, 1 000, 2 000, 5 000 et 10 000 FCFA.
- Analyse d'une photographie du recto ou du verso.
- Prétraitement automatique des images.
- Estimation de la confiance de prédiction.
- Refus de prédiction lorsque le niveau de confiance est insuffisant.
- Interface utilisateur interactive avec Streamlit.
- Interface en ligne de commande (CLI).

## Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.12.10 | Langage principal |
| TensorFlow 2.22.0 | Deep Learning |
| ResNet50 | Modèle de classification |
| NumPy | Calcul numérique |
| Pandas | Manipulation des données |
| OpenCV | Traitement des images |
| Pillow | Chargement et manipulation des images |
| Scikit-learn | Évaluation du modèle |
| Matplotlib | Visualisation des résultats |
| Streamlit | Interface utilisateur |

## Architecture du modèle

NUMA repose sur une architecture **ResNet50**, un réseau de neurones convolutif profond utilisant des connexions résiduelles.

Le modèle a été retenu à l'issue d'une démarche expérimentale comprenant :
- Une comparaison de plusieurs architectures.
- Une phase de benchmark.
- Une validation sur plusieurs partitions.
- Une évaluation finale sur un jeu de test indépendant.

Le modèle final est enregistré dans :

`models/fcfa_resnet50.keras`

Les noms des classes sont définis dans :

`models/class_names.json`

## Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/Myria255/Numa.git
cd Numa
```

### 2. Créer un environnement virtuel

```bash
python -m venv .venv
```

### 3. Activer l'environnement

Sous Windows PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Installer les dépendances

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Utilisation

### Interface Web

Lancer l'application avec :

```bash
streamlit run app.py
```

Streamlit ouvre l'interface dans le navigateur. L'utilisateur peut alors sélectionner une photographie de billet et lancer sa reconnaissance.

### Ligne de commande

La reconnaissance peut également être effectuée directement depuis le terminal :

```bash
python predire.py chemin/vers/photo.jpg
```

Le programme retourne la dénomination prédite ou demande de reprendre la photographie lorsque le niveau de confiance est insuffisant.

## Évaluation du modèle

L'évaluation finale a été réalisée sur un jeu de test de **50 images**, soit 10 images par dénomination.

| Indicateur | Résultat |
|---|---:|
| Accuracy | 88,00 % |
| Macro Precision | 89,55 % |
| Macro Recall | 88,00 % |
| Macro F1-score | 87,97 % |
| Confiance moyenne | 89,20 % |
| Prédictions acceptées | 47 / 50 |
| Précision sur les prédictions acceptées | 89,36 % |

Ces résultats correspondent au protocole expérimental et au jeu de test utilisés. Ils ne constituent pas une garantie de performance sur toutes les photographies prises en conditions réelles.

### Matrice de confusion

La matrice de confusion de l'évaluation finale (Phase 6, 50 images de test) est disponible dans :

`results/phase6_integration/confusion_matrix_test.png`

![Matrice de confusion finale — ResNet50 (50 images de test, Accuracy 88,00 %)](results/phase6_integration/confusion_matrix_test.png)

*Matrice de confusion de l'évaluation finale du modèle ResNet50 sur les 50 images du jeu de test indépendant (44 prédictions correctes sur 50, soit 88,00 % d'accuracy).*

### Limites identifiées

L'évaluation a notamment révélé des difficultés de distinction entre certaines dénominations, particulièrement pour les billets de 2 000 FCFA.

Les performances peuvent varier selon :
- Les conditions d'éclairage.
- L'angle de prise de vue.
- La qualité et la résolution de la photographie.
- L'état physique du billet.
- Les différences entre les images d'entraînement et les images réelles.

## Structure du projet

```text
NUMA/
│
├── app.py
├── predire.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── fcfa_resnet50.keras
│   └── class_names.json
│
├── src/
│   └── preprocessing.py
│
├── ui/
│   ├── __init__.py
│   ├── icons.py
│   ├── styles.css
│   └── components.py
│
├── .streamlit/
│   └── config.toml
│
├── notebooks/
│
└── results/
    ├── classification_report.txt
    ├── confusion_matrix.png
    └── phase6_integration/
        ├── PHASE_6_FINAL_REPORT.md
        ├── confusion_matrix_test.png
        └── test_evaluation.json
```

Certains fichiers expérimentaux, données brutes et sauvegardes locales ne sont volontairement pas inclus dans le dépôt public.

## Reproductibilité

Les versions des principales dépendances sont fixées dans `requirements.txt`.

Le jeu de données utilisé pour l'entraînement et l'évaluation n'est pas distribué dans ce dépôt. Les résultats présentés correspondent à l'expérience réalisée avec le jeu de données local du projet.

## Perspectives

- Enrichir le jeu de données avec davantage de photographies réelles.
- Améliorer la reconnaissance des dénominations présentant des confusions.
- Évaluer le modèle sur des conditions de prise de vue plus variées.
- Étudier les possibilités de déploiement sur appareils mobiles.

---

**NUMA — Reconnaissance intelligente des billets FCFA**

Projet de classification d'images par Deep Learning.