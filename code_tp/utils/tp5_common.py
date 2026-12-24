"""TP 5 - outils communs aux scripts de la seance (donnees, features, petite tete lineaire).

Ce fichier est FOURNI TEL QUEL : il n'y a rien a completer ici. Les scripts du TP 5
(code_tp/TP_5 et code_complet/TP_5) l'importent.

Il contient :
  - les chemins du projet (images/, data/test_images/, data/stl10/, models/, plots/, runs/),
  - STL-10 : telechargement (une seule fois, ~2,6 Go, hors depot git) et lecture partielle
    (on ne charge jamais les 100 000 images : seulement celles dont on a besoin),
  - le chargement des 60 images du TP (images/) et des 32 images de test (data/test_images/),
  - le tirage de k images etiquetees (stratifie, au moins 1 image par classe),
  - l'extraction de features ResNet-18 (ImageNet) et une tete lineaire entrainee sur ces features,
  - quelques utilitaires (graine, ecriture de csv).

Convention de classes (la meme que ImageFolder dans les TP 2 et 3) : 0 = cat, 1 = no_cat.
"""
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.datasets import STL10, ImageFolder
from torchvision.models import ResNet18_Weights, resnet18

# ------------------------------
# chemins relatifs au projet
utils_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(utils_dir, os.pardir, os.pardir))
images_dir = os.path.join(parent_dir, 'images')                     # 60 images d'entrainement (TP 2, 3)
test_dir = os.path.join(parent_dir, 'data', 'test_images')          # 32 images de test, jamais utilisees pour apprendre
stl_root = os.path.join(parent_dir, 'data', 'stl10')                # STL-10 (telecharge, ignore par git)
models_dir = os.path.join(parent_dir, 'models')
plots_dir = os.path.join(parent_dir, 'plots')
runs_dir = os.path.join(parent_dir, 'runs')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CAT, NO_CAT = 0, 1        # indices de classe (ordre alphabetique de ImageFolder)
CLASS_NAMES = ['cat', 'no_cat']
STL_SIZE = 96             # STL-10 : images 96 x 96
STL_CAT_LABEL = 4         # dans les fichiers .bin de STL-10 : 1 airplane, 2 bird, 3 car, 4 cat, 5 deer, ...


def set_seed(seed):
    # meme graine partout : python, numpy et torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


# ------------------------------
# STL-10 : 100 000 images non etiquetees (split "unlabeled"), 5 000 etiquetees (split "train"),
# 8 000 etiquetees (split "test"), 10 classes dont "cat". Images 96 x 96 en couleur.

def ensure_stl10():
    """Telecharge STL-10 dans data/stl10 si besoin (~2,6 Go, une seule fois). Renvoie le dossier des .bin."""
    bin_dir = os.path.join(stl_root, 'stl10_binary')
    if not os.path.exists(os.path.join(bin_dir, 'unlabeled_X.bin')):
        print(f"Telechargement de STL-10 dans {stl_root} (~2,6 Go, une seule fois)...")
        os.makedirs(stl_root, exist_ok=True)
        STL10(root=stl_root, split='train', download=True)
    return bin_dir


def stl_count(split):
    # nombre d'images d'un split, deduit de la taille du fichier (3 * 96 * 96 octets par image)
    return os.path.getsize(os.path.join(ensure_stl10(), f'{split}_X.bin')) // (3 * STL_SIZE * STL_SIZE)


def stl_images(split, indices):
    """Lit SEULEMENT les images `indices` du split ('unlabeled', 'train' ou 'test') -> uint8 (n, 96, 96, 3)."""
    raw = np.memmap(os.path.join(ensure_stl10(), f'{split}_X.bin'), dtype=np.uint8, mode='r')
    raw = raw.reshape(-1, 3, STL_SIZE, STL_SIZE)
    # les fichiers STL-10 sont ecrits "colonne par colonne" : on echange lignes et colonnes
    return np.transpose(raw[np.asarray(indices)], (0, 3, 2, 1))


def stl_cat_labels(split):
    """Etiquettes cat / no_cat (0 / 1) de tout un split etiquete ('train' ou 'test')."""
    y = np.fromfile(os.path.join(ensure_stl10(), f'{split}_y.bin'), dtype=np.uint8)
    return np.where(y == STL_CAT_LABEL, CAT, NO_CAT)


def stl_unlabeled(n, seed):
    """n images tirees au hasard dans les 100 000 images non etiquetees (aucune etiquette n'existe)."""
    rng = np.random.RandomState(seed)
    indices = np.sort(rng.choice(stl_count('unlabeled'), size=n, replace=False))
    return stl_images('unlabeled', indices)


def stl_balanced_pool(split, n, seed):
    """n images de STL-10 (n/2 chats, n/2 autres) avec leurs etiquettes cat / no_cat.

    Sert de reserve "non etiquetee" pour le semi-supervise : on CACHE les etiquettes pendant
    l'apprentissage et on ne les utilise que pour mesurer les erreurs des pseudo-labels."""
    labels = stl_cat_labels(split)
    rng = np.random.RandomState(seed)
    cats = rng.choice(np.where(labels == CAT)[0], size=n // 2, replace=False)
    others = rng.choice(np.where(labels == NO_CAT)[0], size=n - n // 2, replace=False)
    indices = np.concatenate([cats, others])
    return stl_images(split, indices), labels[indices]


# ------------------------------
# images locales du TP (60 d'entrainement, 32 de test)

def load_local(folder):
    """Charge un dossier au format ImageFolder -> (liste d'images PIL RGB, etiquettes np.array, chemins)."""
    dataset = ImageFolder(root=folder)
    assert dataset.classes == CLASS_NAMES, f"classes inattendues : {dataset.classes}"
    pil_images = [dataset.loader(path).convert('RGB') for path, _ in dataset.samples]
    targets = np.array([t for _, t in dataset.samples])
    files = [path for path, _ in dataset.samples]
    return pil_images, targets, files


def sample_labeled(targets, k, rng):
    """Choisit k indices parmi `targets` : au moins 1 image de chaque classe, le reste au hasard.

    `rng` est un random.Random(graine). Pour k = len(targets) on retourne tout."""
    chosen = []
    for cls in sorted(set(targets)):
        chosen.append(rng.choice([i for i, t in enumerate(targets) if t == cls]))
    rest = [i for i in range(len(targets)) if i not in chosen]
    rng.shuffle(rest)
    return sorted(chosen + rest[:max(0, k - len(chosen))])


# ------------------------------
# features ResNet-18 (ImageNet) : le "backbone gele" du TP 2, calcule une seule fois

def to_pil(image):
    # accepte une image PIL ou un tableau numpy uint8 (h, w, 3)
    return image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))


def extract_features(images, batch_size=32):
    """Features de la couche avant fc (512 valeurs) du ResNet-18 ImageNet, pour une liste d'images.

    Pretraitement officiel des poids (redimensionnement 256, crop 224, normalisation ImageNet).
    Les images STL-10 (96 px) sont donc agrandies : elles seront floues, c'est normal."""
    weights = ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()
    backbone = resnet18(weights=weights)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()
    feats = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = torch.stack([preprocess(to_pil(im)) for im in images[start:start + batch_size]])
            feats.append(backbone(batch.to(device)).cpu())
    return torch.cat(feats).numpy()


def cached_features(name, make_images):
    """extract_features avec cache disque (runs/tp5_cache/<name>.npy). `make_images` : fonction sans argument."""
    path = os.path.join(runs_dir, 'tp5_cache', f'{name}.npy')
    if os.path.exists(path):
        return np.load(path)
    feats = extract_features(make_images())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, feats)
    return feats


# ------------------------------
# tete lineaire sur features (equivalent du "fc" entraine seul au TP 2, mais en quelques millisecondes)

def fit_head(feats, labels, weights=None, epochs=200, lr=1e-2, weight_decay=1e-2, seed=0):
    """Entraine une couche lineaire 512 -> 2 sur des features (plein batch). Renvoie le nn.Linear.

    `weights` : poids par exemple dans la loss (utile pour donner moins d'importance aux pseudo-labels)."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(feats, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.long)
    w = torch.ones(len(y)) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
    head = nn.Linear(x.shape[1], 2)
    # meme initialisation que la derniere couche du TP 2
    nn.init.normal_(head.weight, mean=0.0, std=0.01, generator=gen)
    nn.init.zeros_(head.bias)
    optimiser = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss(reduction='none')
    for _ in range(epochs):
        loss = (loss_fn(head(x), y) * w).sum() / w.sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return head


def predict_proba(head, feats):
    """Probabilites [p(cat), p(no_cat)] pour chaque ligne de `feats`."""
    with torch.no_grad():
        return torch.softmax(head(torch.as_tensor(feats, dtype=torch.float32)), dim=1).numpy()


def accuracy(probs, labels):
    return float((np.asarray(probs).argmax(axis=1) == np.asarray(labels)).mean())


# ------------------------------
# petites images pour les reseaux entraines "depuis zero" (sessions C et D) : uint8, tout en memoire

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_small_uint8(images, size):
    """Liste d'images (PIL ou numpy) -> tenseur uint8 (n, 3, size, size) : cote court a `size`, crop centre."""
    resize = transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size)])
    out = [torch.from_numpy(np.array(resize(to_pil(im)))).permute(2, 0, 1) for im in images]
    return torch.stack(out)


def normalize(batch_uint8):
    """uint8 (n, 3, h, w) -> float normalise comme ImageNet."""
    return (batch_uint8.float() / 255 - IMAGENET_MEAN) / IMAGENET_STD


def make_resnet18(num_classes, seed):
    """ResNet-18 aux poids ALEATOIRES (pas ImageNet) avec une derniere couche a `num_classes` sorties."""
    torch.manual_seed(seed)
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
