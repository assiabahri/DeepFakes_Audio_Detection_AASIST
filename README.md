# DeepFake Audio Detection - AASIST
## Description
Ce projet a pour objectif de détecter si un fichier audio est **authentique (Bonafide)** ou **généré/manipulé (Spoof / Deepfake)**.
Le projet utilise le modèle **AASIST (Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks)**, entraîné et évalué sur le dataset **ASVspoof 2019 LA (Logical Access)**.
Une interface **Streamlit** permet également de tester le modèle sur des fichiers audio ou sur un enregistrement réalisé avec un microphone.
---
## Structure du projet
```text
DeepFakes_Audio_Detection_AASIST/
│
├── checkpoints/
│   └── Modèles entraînés et checkpoints
│
├── config/
│   └── AASIST.conf
│       Configuration du modèle AASIST
│
├── data/
│   └── Données du projet
│
├── docs/
│   └── Documentation du projet
│
├── notebooks/
│   └── Notebooks utilisés pour l'exploration,
│       la préparation des données et les expérimentations
│       des modèles AASIST et CNN
│
├── src/
│   └── models/
│       └── AASIST.py
│           Implémentation du modèle AASIST
│
├── app.py
│   └── Interface Streamlit pour effectuer l'inférence
│
├── style.css
│   └── Styles de l'interface Streamlit
│
├── requirements.txt
│   └── Dépendances Python du projet
│
├── .gitignore
│   └── Fichiers et dossiers exclus de Git
│
└── README.md
    └── Documentation principale du projet
```
---
## Installation
### 1. Installer les dépendances
Depuis le dossier racine du projet :
```bash
pip install -r requirements.txt
```
---
## Exécution de l'interface
L'interface Streamlit permet d'utiliser le modèle AASIST déjà entraîné pour effectuer des prédictions sur des fichiers audio.
### 1. Vérifier les fichiers nécessaires
Le checkpoint du modèle doit être présent dans :
```text
checkpoints/best_aasist_model.pth
```
La configuration du modèle doit être présente dans :
```text
config/AASIST.conf
```
### 2. Lancer l'application
Depuis le dossier racine du projet :
```bash
streamlit run app.py
```
L'application Streamlit s'ouvre ensuite dans le navigateur.
---
## Fonctionnement de l'inférence
Lorsqu'un utilisateur analyse un audio, l'application effectue les étapes suivantes :
```text
Audio
   ↓
Prétraitement
   ↓
Conversion en mono
   ↓
Resampling à 16 kHz
   ↓
Ajustement à 64600 samples
   ↓
Modèle AASIST
   ↓
Authentic (Bonafide) / Spoof (Deepfake)
```
L'application permet de :
- enregistrer un audio avec le microphone ;
- importer des fichiers audio `.flac` ;
- prétraiter automatiquement les fichiers audio ;
- effectuer l'inférence avec AASIST ;
- afficher la prédiction **Authentic (Bonafide)** ou **Spoof (Deepfake)** ;
- afficher les probabilités associées à chaque classe ;
- analyser plusieurs fichiers audio.
---
## Modèle AASIST
AASIST est un modèle de détection d'attaques de type **audio spoofing**. Il exploite des représentations **spectro-temporelles** et des mécanismes de **Graph Attention** afin de distinguer les audios authentiques des audios falsifiés.
Le modèle utilisé pour l'inférence est le checkpoint :
```text
checkpoints/best_aasist_model.pth
```
La configuration de l'architecture est définie dans :
```text
config/AASIST.conf
```
---
## Dataset
Le projet utilise le dataset :
**ASVspoof 2019 - Logical Access (LA)**
Le protocole LA contient des audios **Bonafide** et des audios **Spoof**, correspondant notamment à des attaques de synthèse vocale et de conversion de voix.
---
## Résultats
Les performances obtenues avec le modèle AASIST sur le jeu d'évaluation sont :
| Metric   | AASIST |
| -------- | -----: |
| Accuracy | 95.26% |
| F1-Score | 97.29% |
| EER      |  3.56% |
Le modèle AASIST a également été comparé à un modèle CNN 2D.
---
## Technologies utilisées
- Python
- PyTorch
- TorchAudio
- AASIST
- Streamlit
- Scikit-learn
- SoundFile
- NumPy
- ASVspoof 2019 LA
