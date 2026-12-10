# NUMA : Reconnaissance intelligente des billets FCFA

## Présentation

NUMA est une application de reconnaissance automatique des billets FCFA de la gamme actuelle de la BCEAO, destinée aux huit pays de l'UEMOA.

À partir d'une photographie du recto ou du verso, NUMA utilise un modèle de Deep Learning basé sur ResNet50 pour identifier la dénomination du billet.

## Fonctionnalités

- Reconnaissance de cinq dénominations : 500, 1 000, 2 000, 5 000 et 10 000 FCFA.
- Analyse du recto et du verso.
- Prétraitement automatique des images.
- Estimation du niveau de confiance.
- Demande de reprise de photo lorsque la confiance est insuffisante.
- Interface graphique avec Streamlit.
- Interface en ligne de commande.

## Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Langage principal |
| TensorFlow | Deep Learning |
| ResNet50 | Classification des billets |
| NumPy | Calcul numérique |
| OpenCV | Traitement des images |
| Pillow | Manipulation des images |
| Scikit-learn | Évaluation du modèle |
| Matplotlib | Visualisation |
| Streamlit | Interface utilisateur |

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

### Interface Streamlit

```bash
streamlit run app.py
```

### Ligne de commande

```bash
python predire.py chemin/vers/photo.jpg
```

Le programme affiche la dénomination reconnue ou demande de reprendre la photographie lorsque le niveau de confiance est insuffisant.

## Structure du projet

```text
NUMA/
├── app.py
├── predire.py
├── requirements.txt
├── README.md
├── RESULTATS.md
├── models/
│   ├── fcfa_resnet50.keras
│   └── class_names.json
├── src/
│   └── preprocessing.py
├── ui/
├── .streamlit/
└── results/
    └── phase6_integration/
        ├── PHASE_6_FINAL_REPORT.md
        ├── confusion_matrix_test.png
        └── test_evaluation.json
```

Les données brutes et les sauvegardes expérimentales ne sont pas incluses dans le dépôt public.

## Résultats

Consultez le fichier [RESULTATS.md](RESULTATS.md) pour découvrir le protocole expérimental et les performances du modèle.

---

**NUMA — Reconnaissance intelligente des billets FCFA**

Projet individuel de classification d'images par Deep Learning.
