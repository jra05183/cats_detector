# cats_detector

Classification binaire **chat / pas chat** par transfer learning sur **ResNet-18** (PyTorch).

## Prérequis

- **Python 3.10** (recommandé)
- Environnement virtuel conseillé

## Installation

```bash
cd cats_detector
python3.10 -m venv .venv
source .venv/bin/activate   # Linux / macOS
# .venv\Scripts\activate    # Windows

pip install --upgrade pip
pip install -r requirements.txt
```

Si l’installation de `torch` / `torchvision` échoue, suivre les instructions [PyTorch](https://pytorch.org/get-started/locally/) (CPU ou GPU), puis relancer `pip install -r requirements.txt` pour le reste.

## Données

| Dossier | Usage |
|---------|--------|
| `images/cat`, `images/no_cat` | Entraînement (TP 2) |
| `data/test_images/` | Images de test (TP 1 et évaluation) |

Les modèles entraînés sont écrits dans `models/` (créé au premier entraînement).

## Déroulé des scripts

### TP 1 — Inférence ImageNet (1000 classes)

| Fichier | Rôle |
|---------|------|
| `code_tp/TP_1/TP_pytorch_1_init.py` | Squelette avec TODO |
| `code_complet/TP_1/TP_pytorch_1_full.py` | Corrigé |

```bash
cd code_tp/TP_1
python TP_pytorch_1_init.py

cd ../../code_complet/TP_1
python TP_pytorch_1_full.py
```

### TP 2 — Fine-tuning binaire, évaluation

| Fichier | Rôle |
|---------|------|
| `code_tp/TP_2/TP_pytorch_2_training.py` | Entraînement (TODO) |
| `code_complet/TP_2/TP_pytorch_2_training_full.py` | Corrigé entraînement |
| `code_tp/utils/TP_pytorch_2_evaluation_rapide.py` | Prédiction image par image |
| `code_tp/utils/TP_pytorch_2_evaluation_full.py` | Accuracy + matrice de confusion |

```bash
cd code_complet/TP_2
python TP_pytorch_2_training_full.py

cd ../../code_tp/utils
python TP_pytorch_2_evaluation_rapide.py
python TP_pytorch_2_evaluation_full.py
```

Après un changement d’architecture (ex. passage à ResNet-18), **réentraîner** avant d’évaluer : les fichiers `models/cat_model_*.pth` ne sont pas interchangeables entre architectures.

### TP 3 — Entraînement outillé (suivi, scheduler, arrêt anticipé)

| Fichier | Rôle |
|---------|------|
| `code_tp/TP_3/TP_pytorch_3_training.py` | Entraînement (5 TODO) |
| `code_complet/TP_3/TP_pytorch_3_training_full.py` | Corrigé |

Même problème que le TP 2, avec : découpage train / validation stratifié, augmentation d’images (train seulement), scheduler de learning rate, arrêt anticipé, dégel optionnel de `layer4`, suivi TensorBoard et test final unique.

```bash
cd code_complet/TP_3
python TP_pytorch_3_training_full.py                                   # A : backbone gelé + augmentation
python TP_pytorch_3_training_full.py --run-name B --no-augmentation    # B : gelé, sans augmentation
python TP_pytorch_3_training_full.py --run-name C --unfreeze-layer4    # C : layer4 dégelé + augmentation
python TP_pytorch_3_training_full.py --run-name D --unfreeze-layer4 --no-augmentation

tensorboard --logdir ../../runs    # compare les runs sur les mêmes graphiques
```

Chaque run écrit dans `runs/<run_name>/` (`metrics.csv`, `curves.png`, matrices de confusion, `results.json`, événements TensorBoard) et exporte `models/cat_model_tp3_<run_name>.pth`. Pour l’évaluer, mettre ce nom dans `MODEL_NAME` des scripts du TP 2. Un run existant n’est jamais écrasé.

Sans TensorBoard (serveur distant sans redirection de port), ouvrir `curves.png` et `metrics.csv`.

### TP 5 — Supervisé, semi-supervisé, auto-supervisé

Fil rouge : la même tâche (chat / pas chat), le même test (`data/test_images`), et une question : **combien de labels faut-il, et peut-on s'en passer en partie ?** Chaque séance ajoute une façon d'utiliser les images sans label.

| Séance | Squelette (`code_tp/TP_5/`) | Corrigé (`code_complet/TP_5/`) | Idée |
|--------|------------------------------|---------------------------------|------|
| A | `TP_pytorch_5a_label_efficiency.py` (3 TODO) | `…5a_label_efficiency_full.py` | Supervisé : accuracy en fonction du nombre de labels (5 à 60), 10 tirages |
| B | `TP_pytorch_5b_pseudo_labels.py` (3 TODO) | `…5b_pseudo_labels_full.py` | Semi-supervisé : pseudo-labels, seuil de confiance, erreurs ajoutées |
| C | `TP_pytorch_5c_rotation_pretext.py` (3 TODO) | `…5c_rotation_pretext_full.py` | Auto-supervisé : prédire la rotation (0/90/180/270°) sans aucun label |
| C | `TP_pytorch_5d_ssl_vs_scratch.py` (3 TODO) | `…5d_ssl_vs_scratch_full.py` | Ce réseau aide-t-il quand on a peu de labels, comparé à un départ aléatoire ? |
| Bonus | `TP_pytorch_5e_n2v_dae.py` (3 TODO) | `…5e_n2v_dae_full.py` | Débruitage Noise2Void (sans image propre) contre DAE (avec image propre) |

Les fonctions communes (lecture de STL-10, features, tête linéaire) sont dans `code_tp/utils/tp5_common.py` (rien à compléter).

**STL-10** sert de réserve d'images supplémentaires (B : images « non étiquetées » ; C et bonus : images pour apprendre sans label). Il est **téléchargé automatiquement au premier lancement** dans `data/stl10/` (~2,6 Go, ignoré par git) : le dépôt reste petit. Les scripts n'en lisent que quelques milliers d'images.

```bash
cd code_complet/TP_5
python TP_pytorch_5a_label_efficiency_full.py          # ~1 min      -> plots/tp5_label_efficiency.png
python TP_pytorch_5b_pseudo_labels_full.py             # ~1 min      -> plots/tp5_pseudo_labels.png
python TP_pytorch_5b_pseudo_labels_full.py --n-labeled 10   # moins de labels : plus de marge de progression
python TP_pytorch_5c_rotation_pretext_full.py          # ~8 min CPU  -> models/tp5_rotnet_encoder.pth
python TP_pytorch_5d_ssl_vs_scratch_full.py            # ~5-10 min   -> plots/tp5_ssl_vs_scratch.png
python TP_pytorch_5e_n2v_dae_full.py                   # ~2 min      -> plots/tp5_n2v_grille.png, plots/tp5_psnr.csv
```

Les scripts C (5c) et bonus (5e) ont une option `--quick` (essai de 1 à 2 min) ; `--help` liste les autres options. Les durées sont mesurées sur un poste à 30 cœurs CPU : prévoir plus sur un portable (la séance C est la plus longue ; réduire `--n-images` ou `--epochs`).

## Support de cours

- Le support de cours est distribué séparément (il n'est pas dans le dépôt).
- Énoncés : distribués séparément (les `.docx` ne sont plus dans `code_tp/`).
