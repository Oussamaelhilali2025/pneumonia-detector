# 🫁 Automated Lung Disease Detection from Chest X-Ray Images

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.x-red?logo=keras&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.x-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![ENSAF](https://img.shields.io/badge/ENSAF-3IACN2-navy)

**Détection automatique de la pneumonie par Deep Learning sur radiographies thoraciques**

*ENSAF — Filière 3IACN2 — Module : Deep Learning & NLP — A.U. 2025/2026*

Réalisé par **Oussama Hilali** & **Ayoub Lakssir** — Encadrant : **M. Oussama El Gannour**

</div>

---

## 📋 Table des matières

- [Vue d'ensemble](#-vue-densemble)
- [Résultats](#-résultats)
- [Architecture du projet](#-architecture-du-projet)
- [Prérequis](#-prérequis)
- [Installation](#-installation)
- [Téléchargement du modèle (obligatoire)](#-téléchargement-du-modèle-obligatoire)
- [Lancement du backend API](#-lancement-du-backend-api)
- [Lancement de l'interface web](#-lancement-de-linterface-web)
- [Reproduire l'entraînement](#-reproduire-lentraînement)
- [Structure du dépôt](#-structure-du-dépôt)
- [Environnement technique](#-environnement-technique)
- [Dataset](#-dataset)
- [Auteurs](#-auteurs)

---

## 🔍 Vue d'ensemble

Ce projet développe un **système complet de détection automatique des maladies pulmonaires** à partir de radiographies thoraciques (Chest X-Ray), en combinant :

- **Transfer Learning** sur ResNet50 (pré-entraîné sur ImageNet)
- **Explicabilité Grad-CAM** (visualisation des zones d'attention du modèle)
- **Génération automatique de rapport médical** structuré (module NLP)
- **API REST** exposée via FastAPI
- **Interface web** interactive (HTML5 / CSS3 / JavaScript / Bootstrap 5)

Le système effectue une **classification binaire** : `NORMAL` vs `PNEUMONIA`, avec un temps de réponse inférieur à 3 secondes.

---

## 📊 Résultats

| Métrique | Valeur |
|---|---|
| **Accuracy** | **93.33%** |
| **AUC-ROC** | **0.9867** |
| **F1-Score** | **0.9333** |
| **Précision (Pneumonia)** | 93.33% |
| **Rappel (Pneumonia)** | 93.33% |
| **Temps de réponse** | < 3 secondes |

### Comparaison des modèles

| Modèle | Accuracy | AUC-ROC | F1 (Pneumonia) | Params |
|---|---|---|---|---|
| Baseline CNN (scratch) | ~85% | ~0.92 | ~0.85 | ~2M |
| MobileNetV2 (TL) | ~90% | ~0.96 | ~0.90 | ~3.4M |
| ResNet50 (TL, Phase 1) | ~91% | ~0.975 | ~0.91 | ~25M |
| **ResNet50 (TL + Fine-tuning) ✅** | **93.33%** | **0.9867** | **0.9333** | **~25M** |

---

## 🏗️ Architecture du projet

```
lung-disease-detection/
├── backend/
│   ├── main.py                  # Point d'entrée FastAPI
│   ├── routes/
│   │   ├── predict.py           # Endpoint POST /predict
│   │   ├── explain.py           # Endpoint GET /explain/{id}
│   │   └── report.py            # Endpoint GET /report/{id}
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── index.html               # Interface web principale
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
├── ml/
│   ├── notebooks/
│   │   └── pneumonia_training_final.ipynb   # Notebook d'entraînement
│   ├── src/
│   │   ├── preprocess.py        # Pipeline de prétraitement
│   │   ├── model.py             # Définition architecture ResNet50
│   │   ├── gradcam.py           # Module Grad-CAM
│   │   └── nlp_report.py        # Générateur de rapport NLP
│   └── models/
│       └── .gitkeep             # ⚠️ Modèle non versionné (voir ci-dessous)
├── docker-compose.yml
└── README.md
```

---

## ⚙️ Prérequis

- Python **3.10**
- pip ≥ 23.x
- Git
- (Optionnel) GPU NVIDIA avec CUDA pour l'inférence accélérée
- (Optionnel) Docker & Docker Compose pour déploiement containerisé

---

## 🚀 Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/<votre-username>/lung-disease-detection.git
cd lung-disease-detection
```

### 2. Créer et activer un environnement virtuel

```bash
# Créer l'environnement
python -m venv venv

# Activer (Windows)
venv\Scripts\activate

# Activer (Linux / macOS)
source venv/bin/activate
```

### 3. Installer les dépendances backend

```bash
pip install -r backend/requirements.txt
```

**Contenu de `backend/requirements.txt` :**

```
tensorflow==2.20.0
keras==3.13.2
fastapi
uvicorn
python-multipart
numpy
opencv-python
matplotlib
pillow
```

---

## 📥 Téléchargement du modèle (obligatoire)

> ⚠️ **Le fichier `resnet50_final.keras` (~165 MB) n'est pas inclus dans ce dépôt GitHub** car il dépasse la limite de 100 MB imposée par Git/GitHub.

### Option A — Télécharger depuis Google Drive

Le modèle pré-entraîné est disponible à l'adresse suivante :

👉 **[Télécharger resnet50_final.keras — Google Drive](https://drive.google.com/votre-lien-ici)**

Une fois téléchargé, placez le fichier dans :

```
ml/models/resnet50_final.keras
```

### Option B — Ré-entraîner le modèle depuis zéro

Si vous souhaitez reproduire l'entraînement complet, voir la section [Reproduire l'entraînement](#-reproduire-lentraînement) ci-dessous.

---

## ▶️ Lancement du backend API

```bash
# Se placer dans le dossier backend
cd backend

# Lancer le serveur Uvicorn
uvicorn main:app --reload --port 8000
```

Le backend sera accessible à : **http://127.0.0.1:8000**

La documentation Swagger interactive est disponible à : **http://127.0.0.1:8000/docs**

### Endpoints principaux

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Vérification état de l'API |
| `POST` | `/predict` | Upload image + prédiction |
| `GET` | `/explain/{id}` | Heatmap Grad-CAM |
| `GET` | `/report/{id}` | Rapport médical textuel |
| `GET` | `/history` | Historique des prédictions |
| `GET` | `/docs` | Documentation Swagger UI |

### Exemple de requête (cURL)

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@chemin/vers/votre/image.jpg"
```

### Exemple de réponse JSON

```json
{
  "prediction": "PNEUMONIA",
  "confidence": 0.7509,
  "risk_level": "URGENT",
  "model": "ResNet50",
  "prediction_id": "a4b6f58c"
}
```

---

## 🌐 Lancement de l'interface web

L'interface web est statique (HTML/CSS/JS pur). Pour la lancer :

```bash
# Option 1 : Ouvrir directement dans le navigateur
# Double-cliquer sur frontend/index.html

# Option 2 : Serveur HTTP local (Python)
cd frontend
python -m http.server 3000
# Puis ouvrir : http://localhost:3000
```

> ⚠️ Assurez-vous que le backend FastAPI est déjà lancé sur le port 8000 avant d'utiliser l'interface web.

---

## 🔬 Reproduire l'entraînement

### 1. Télécharger le dataset Kaggle

Le dataset utilisé est le **Chest X-Ray Images (Pneumonia)** de P. Mooney :

```bash
pip install opendatasets
```

```python
import opendatasets as od
od.download('https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia')
# Vous devrez entrer votre username Kaggle et votre API key
# (Disponible sur kaggle.com → Account → Create API Token)
```

**Statistiques du dataset :**

| Ensemble | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| Entraînement | 1 341 | 3 875 | 5 216 |
| Validation | 8 | 8 | 16 |
| Test | 234 | 390 | 624 |
| **Total** | **1 583** | **4 273** | **5 856** |

### 2. Lancer le notebook d'entraînement

```bash
cd ml/notebooks
jupyter notebook pneumonia_training_final.ipynb
```

Ou directement sur **Google Colab** (recommandé pour accès GPU gratuit) :

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<votre-username>/lung-disease-detection/blob/main/ml/notebooks/pneumonia_training_final.ipynb)

### 3. Stratégie d'entraînement (2 phases)

**Phase 1 — Extraction de caractéristiques**
- Backbone ResNet50 gelé
- Optimiseur : Adam (lr = 1e-4)
- Epochs : 15 (avec EarlyStopping, patience=5)
- Batch size : 32

**Phase 2 — Fine-tuning**
- 20 dernières couches dégelées
- Optimiseur : Adam (lr = 1e-5)
- Epochs : 20 (avec EarlyStopping, patience=5)
- Batch size : 32

Le modèle entraîné sera sauvegardé automatiquement dans `ml/models/resnet50_final.keras`.

---

## 🛠️ Environnement technique

| Composant | Version |
|---|---|
| Python | 3.10 |
| TensorFlow | 2.20.0 |
| Keras | 3.13.2 |
| FastAPI | latest |
| Uvicorn | latest |
| NumPy | latest |
| OpenCV | latest |
| Matplotlib | latest |
| Bootstrap | 5.x |
| GPU (entraînement) | NVIDIA (Google Colab / Kaggle Notebook) |

---

## 📂 Dataset

- **Nom** : Chest X-Ray Images (Pneumonia)
- **Source** : [Kaggle — P. Mooney](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Licence** : CC BY 4.0
- **Format** : JPEG, 224×224 px (après prétraitement)
- **Classes** : NORMAL / PNEUMONIA (bactérienne + virale)

---

## ⚠️ Avertissement médical

> Ce système constitue une **aide à la décision** et **ne se substitue en aucun cas** au diagnostic d'un médecin radiologue qualifié. Toute décision thérapeutique doit être prise par un professionnel de santé habilité.

---

## 👨‍💻 Auteurs

| Nom | Rôle |
|---|---|
| **Oussama Hilali** | Développement modèle IA, backend API, interface web |
| **Ayoub Lakssir** | Développement modèle IA, backend API, interface web |
| **M. Oussama El Gannour** | Encadrant pédagogique |

---

*ENSAF — École Nationale des Sciences Appliquées de Fès — A.U. 2025/2026*
