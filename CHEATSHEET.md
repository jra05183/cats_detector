# cats_detector — cheat sheet

Classification binaire **chat / pas chat** par fine-tuning de **ResNet-18** (PyTorch).
Les scripts calculent leurs chemins depuis `__file__` : on peut les lancer depuis n'importe où, les chemins affichés ci-dessous sont ceux du dépôt.

## Installation

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

| Chemin | Contenu |
|---|---|
| `code_tp/TP_*/` | squelettes à compléter (TODO) |
| `code_complet/TP_*/` | corrigés exécutables |
| `images/cat`, `images/no_cat` | train : 28 + 32 images |
| `data/test_images/cat`, `no_cat` | test : 16 + 16 images (jamais vues à l'entraînement) |
| `data/ml-100k/` | MovieLens 100K (TP 4) |
| `models/`, `plots/`, `runs/` | modèles, figures, sorties TP 3 |

## Lancer un TP

```bash
python code_complet/TP_1/TP_pytorch_1_full.py                  # inférence ImageNet
python code_complet/TP_2/TP_pytorch_2_training_full.py         # fine-tuning simple
python code_complet/TP_3/TP_pytorch_3_training_full.py         # entraînement outillé (A)
python code_complet/TP_3/TP_pytorch_3_training_full.py --run-name C --unfreeze-layer4
python code_tp/utils/TP_pytorch_2_evaluation_rapide.py         # prédictions image par image
python code_tp/utils/TP_pytorch_2_evaluation_full.py           # accuracy + rapport + matrice
python code_complet/TP_4/TP_pytorch_4_recommandation_full.py   # reco MovieLens
```

Options TP 3 : `--run-name`, `--[no-]unfreeze-layer4`, `--[no-]augmentation`.
Les scripts d'évaluation n'ont pas d'option : `MODEL_NAME` se modifie **dans le fichier**.

---

## Mémo des commandes PyTorch des TP

Tout ce qui est réellement appelé dans `code_tp/` et `code_complet/`, par thème.

### Tenseurs

| Commande | Ce que ça fait |
|---|---|
| `torch.tensor([...])` | crée un tenseur depuis une liste Python ; `dtype=torch.long` pour des indices (users, films), `torch.float32` pour des notes |
| `torch.full((n,), v)` | tenseur de `n` cases remplies de `v` (répéter l'id d'un utilisateur face à tous les films) |
| `torch.arange(n)` | entiers 0…n−1 (tous les films d'un utilisateur) |
| `torch.cat([a, b], dim=1)` | colle des tenseurs le long d'une dimension (embedding user + embedding film) |
| `torch.sum(a == b)` | compte les éléments égaux (nombre de bonnes prédictions) |
| `torch.max(logits, 1).indices` | indice du maximum par ligne = classe prédite |
| `torch.topk(x, k)` | les k plus grandes valeurs et leurs indices (top-k films, voisins d'un embedding) |
| `torch.bincount(x, minlength=n)` | histogramme : combien de fois chaque indice apparaît (popularité des films) |
| `t.clamp(min, max)` | borne les valeurs (notes prédites ramenées dans [1, 5]) |
| `torch.sqrt(x)` | racine carrée (norme des poids ; ailleurs, la méthode `.sqrt()` appliquée à une RMSE) |
| `torch.softmax(logits, dim=1)` | transforme des logits en probabilités qui somment à 1 (les scripts d'évaluation utilisent la méthode `logits.softmax(0)`) |
| `torch.randperm(n, generator=g)` | permutation aléatoire de 0…n−1 : mélange reproductible |
| `torch.manual_seed(s)` | fixe la graine globale (init de couche, split, shuffle) |
| `torch.Generator().manual_seed(s)` | générateur aléatoire indépendant, sans toucher à la graine globale |

Conversions : `.item()` scalaire → nombre Python, `.tolist()` tenseur → liste,
`.detach().cpu().numpy()` → numpy, `.unsqueeze(0)` ajoute la dimension batch,
`.squeeze(0)` la retire.

### Device et graphe de calcul

| Commande | Ce que ça fait |
|---|---|
| `torch.device('cuda' if torch.cuda.is_available() else 'cpu')` | choisit le GPU s'il existe, sinon le CPU |
| `model.to(device)` / `x.to(device)` | place modèle et données sur le même device (obligatoire) |
| `p.requires_grad = False` / `True` | gèle / dégèle un paramètre : sans gradient il ne bouge pas (backbone gelé, `layer4` redégelé) |
| `torch.no_grad()` ou `@torch.no_grad()` | désactive la construction du graphe : inférence et validation plus rapides, moins de mémoire |
| `torch.enable_grad()` | réactive le graphe, pour écrire une seule fonction train/val |
| `model.train()` / `model.eval()` | mode entraînement (dropout, BatchNorm actifs) / inférence (statistiques figées) |
| `loss.backward()` | calcule les gradients par rétropropagation |
| `optimiser.zero_grad()` | remet les gradients à zéro avant chaque batch |
| `optimiser.step()` | applique la mise à jour des poids avec les gradients calculés |

### Couches, loss, initialisation

| Commande | Ce que ça fait |
|---|---|
| `nn.Linear(in, out)` | couche fully-connected ; on remplace `model.fc` par `nn.Linear(in_features, 2)` |
| `nn.ReLU()` | activation max(0, x) |
| `nn.Sequential(a, b, c)` | enchaîne des couches dans l'ordre (MLP) |
| `nn.Embedding(nb, dim)` | table de vecteurs appris indexée par un entier : un vecteur par utilisateur, un par film |
| `nn.BatchNorm2d` | normalisation par lot ; `isinstance` sert à la repasser en `eval()` même en entraînement |
| `nn.Module` | classe de base d'un modèle custom : `__init__` déclare les couches, `forward` définit le calcul |
| `model.state_dict()` | dictionnaire `{nom: tenseur}` des poids (sauvegarde, early stopping) |
| `nn.CrossEntropyLoss()` | loss de classification : attend des logits bruts (pas de softmax) et des labels entiers |
| `nn.MSELoss()` | erreur quadratique moyenne, pour prédire une note |
| `nn.init.normal_(t, mean, std)` / `nn.init.zeros_(t)` | réinitialise une couche en place (poids en petit bruit, biais à zéro) |
| `nn.utils.clip_grad_norm_(params, max)` | coupe les gradients dont la norme dépasse `max` : évite l'explosion |

### Optimiseurs et scheduler

| Commande | Ce que ça fait |
|---|---|
| `RMSprop(params, lr=…, weight_decay=…, momentum=…)` | optimiseur adaptatif (moyenne des gradients au carré) |
| `AdamW([{params, lr}, ...], weight_decay=...)` | optimiseur avec un learning rate par groupe : 1e-3 pour `fc`, 1e-4 pour `layer4` |
| `torch.optim.Adam(model.parameters(), lr)` | optimiseur du MLP de reco |
| `ReduceLROnPlateau(opt, mode='min', factor, patience)` | divise le learning rate par `factor` après `patience` epochs sans amélioration |
| `scheduler.step(val_loss)` | à appeler après chaque epoch avec la loss de validation |

### Données et transforms

| Commande | Ce que ça fait |
|---|---|
| `ImageFolder(root, transform=...)` | dataset image : un sous-dossier = une classe ; expose `class_to_idx`, `targets`, `samples` |
| `weights.transforms()` | preprocessing officiel des poids ResNet-18 (resize 224 + ToTensor + Normalize), à ne pas réécrire |
| `transforms.Compose([...])` | chaîne de transformations appliquées dans l'ordre |
| `transforms.RandomResizedCrop(taille, scale=(…))` | recadre aléatoirement puis redimensionne : augmentation (train seulement) |
| `transforms.RandomHorizontalFlip()` | retourne l'image horizontalement une fois sur deux |
| `transforms.ColorJitter(brightness, contrast, saturation)` | varie aléatoirement luminosité, contraste, saturation |
| `transforms.ToTensor()` | PIL → tenseur (3, H, W) avec valeurs dans [0, 1] |
| `transforms.Normalize(mean, std)` | centre et met à l'échelle par canal avec les stats ImageNet |
| `random_split(ds, [n1, n2])` | coupe aléatoire train / validation |
| `Subset(ds, indices)` | vue d'un dataset sur des indices donnés (même découpage pour train et val) |
| `DataLoader(ds, batch_size, shuffle, generator=...)` | itère par batchs, mélange si `shuffle=True` ; `generator` rend le mélange reproductible |
| `TensorDataset(u, m, n)` | emballe des tenseurs en dataset |
| `make_grid(images)` | assemble des images en grille pour TensorBoard |

### Modèle pré-entraîné (torchvision)

| Commande | Ce que ça fait |
|---|---|
| `ResNet18_Weights.DEFAULT` | jeu de poids pré-entraînés ImageNet à utiliser |
| `weights.meta['categories']` | les 1000 noms de classes ImageNet, dans l'ordre des sorties |
| `resnet18(weights=weights)` | instancie l'architecture et charge les poids |
| `model.fc` | dernière couche du ResNet (1000 sorties), celle que l'on remplace |

### Sauvegarde / chargement

| Commande | Ce que ça fait |
|---|---|
| `torch.save(model, path)` | sauvegarde l'objet modèle complet : poids + architecture + attributs (`categories`) |
| `torch.save(state_dict, path)` | sauvegarde seulement les poids (plus léger) |
| `torch.load(path, weights_only=False)` | recharge un `.pth` ; `False` car un modèle complet contient des objets Python |
| `model.load_state_dict(sd)` | injecte des poids dans une architecture recréée à l'identique |

---

## Modèle : chargement / sauvegarde

### Construire le modèle de transfer learning (TP 2, TP 3)

```python
weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()          # resize 224, ToTensor, Normalize ImageNet
model = resnet18(weights=weights)          # architecture + poids pré-entraînés

for p in model.parameters():               # backbone gelé
    p.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 2)   # 1000 classes -> 2
nn.init.normal_(model.fc.weight, mean=0.0, std=0.01)
nn.init.zeros_(model.fc.bias)
model = model.to(device)
```

TP 3 dégèle `layer4` en cours d'entraînement : `set_layer4_trainable(model, True)`.

### Sauvegarder

```python
model.categories = idx_to_class           # {0: 'cat', 1: 'no_cat'} : indispensable pour l'évaluation
torch.save(model, 'models/cat_model_init.pth')          # modèle COMPLET (TP 2)
torch.save(model.to('cpu'), 'models/cat_model_tp3_<run>.pth')  # idem (TP 3)
torch.save(best_state, 'models/reco_mlp_tp4.pth')       # state_dict seul (TP 4)
```

| Script | Sortie |
|---|---|
| TP 2 | `cat_model_init.pth` (fin), `cat_model_best.pth` (meilleure val accuracy) |
| TP 3 | `cat_model_tp3_<run>.pth` |
| TP 4 | `reco_mlp_tp4.pth` (`state_dict`) |

### Charger

```python
model = torch.load('models/cat_model_init.pth', weights_only=False)  # objet complet
model.to(device).eval()
print(model.categories)        # {0: 'cat', 1: 'no_cat'}

# state_dict : recréer l'architecture d'abord
model = RecommenderMLP(nb_users, nb_movies, 32)
model.load_state_dict(torch.load('models/reco_mlp_tp4.pth'))
```

Dans les scripts d'évaluation : `MODEL_NAME = 'cat_model_tp3_<run>.pth'`, puis le script fait `torch.load(models_dir / MODEL_NAME, weights_only=False)`.
Un `.pth` complet n'est **pas** interchangeable entre architectures → réentraîner après un changement de backbone.

---

## Dataset

### ImageFolder + transforms (TP 1, 2, 3, évaluation)

```python
dataset = ImageFolder('images', transform=preprocess)
print(dataset.class_to_idx)            # {'cat': 0, 'no_cat': 1} : ordre alphabétique
idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}
```

Une classe = un sous-dossier. `preprocess` vient des poids (`weights.transforms()`), pas d'un `Compose` maison.

### DataLoader

```python
train_loader = DataLoader(train_set, batch_size=8, shuffle=True)
val_loader   = DataLoader(val_set, batch_size=8, shuffle=False)
for x, y in train_loader:       # x : (8, 3, 224, 224), y : (8,)
    ...
```

`shuffle=True` en entraînement, `False` en évaluation (ordre stable → on retrouve le nom des images mal classées via `dataset.samples`).
Pour un mélange reproductible : `generator = torch.Generator().manual_seed(seed)` puis `DataLoader(..., generator=generator)`.

### Découpage train / validation

```python
# TP 2 : aléatoire simple
train_set, val_set = random_split(dataset, [train_size, valid_size])

# TP 3 : stratifié (même proportion de chaque classe), mêmes indices pour train et val
train_idx, val_idx = stratified_split(dataset.targets, ratio, seed)
train_set = Subset(ImageFolder('images', transform=train_transform), train_idx)
val_set   = Subset(ImageFolder('images', transform=preprocess), val_idx)
```

TP 3 construit **deux** `ImageFolder` sur le même dossier : un avec augmentation (train), un sans (validation).
Augmentation = `RandomResizedCrop`, `RandomHorizontalFlip`, `ColorJitter`, puis `ToTensor` + `Normalize`.

Jeu de test (TP 3 et évaluations) :

```python
test_set = ImageFolder('data/test_images', transform=preprocess)
assert test_set.class_to_idx == train_set.class_to_idx   # mêmes classes des deux côtés
```

### TP 4 : tenseurs en mémoire

```python
users  = torch.tensor([...], dtype=torch.long)     # indices d'embedding
movies = torch.tensor([...], dtype=torch.long)
notes  = torch.tensor([...], dtype=torch.float32)

perm = torch.randperm(len(notes), generator=torch.Generator().manual_seed(42))
train_loader = DataLoader(TensorDataset(train_u, train_m, train_n),
                          batch_size=128, shuffle=True)
```

### Alléger les images

```bash
python tools/resize_images.py                    # simulation
python tools/resize_images.py --apply            # applique (originaux sauvegardés hors dépôt)
python tools/resize_images.py --apply --max-size 640 --quality 90
```

---

## Classes et boucle d'entraînement

### Le squelette (TP 2)

```python
model.train()
for x, y in train_loader:
    x, y = x.to(device), y.to(device)

    optimiser.zero_grad()          # sinon les gradients s'accumulent
    output = model(x)              # forward
    loss = loss_fn(output, y)      # CrossEntropyLoss attend des logits bruts
    loss.backward()                # gradients
    optimiser.step()               # mise à jour des poids
```

Validation : `model.eval()` + `with torch.no_grad():`. Le TP 3 moyenne la loss pondérée par `y.size(0)` (le dernier batch est plus petit) ; le TP 2 divise par le nombre de batchs.

### `run_epoch` (TP 3) : une fonction pour les deux modes

```python
with torch.enable_grad() if training else torch.no_grad():
    for x, y in loader:
        output = model(x)
        loss = loss_fn(output, y)
        if training:
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)   # coupe les gradients trop grands
            optimiser.step()
```

`training = optimiser is not None`. La fonction renvoie `loss`, `acc`, `grad_norm`, `probs`, `labels`.

### `EarlyStopping`

```python
class EarlyStopping:
    def update(self, val_loss, model, epoch):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
            ...
```

Arrête après `patience` epochs sans progrès ; `best_state` est rechargé avant le test final (`model.load_state_dict(stopper.best_state)`).
Contrainte du script : `early_stop_patience > scheduler_patience`.

### Optimiseur, scheduler

```python
optimiser = AdamW([
    {'params': model.fc.parameters(),     'lr': 1e-3},
    {'params': model.layer4.parameters(), 'lr': 1e-4},
], weight_decay=1e-2)

scheduler = ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=3)
scheduler.step(val_loss)          # après chaque epoch
```

TP 2 utilise `RMSprop(lr=1e-4, weight_decay=1e-3)`, 4 epochs, batch 4.

### BatchNorm en mode gelé (TP 3)

```python
def set_train_mode(model):
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()     # garde les statistiques ImageNet, pas celles de mini-batchs
```

### `nn.Module` custom (TP 4)

```python
class RecommenderMLP(nn.Module):
    def __init__(self, nb_users, nb_movies, embedding_dim):
        super().__init__()
        self.user_embedding  = nn.Embedding(nb_users, embedding_dim)
        self.movie_embedding = nn.Embedding(nb_movies, embedding_dim)
        self.mlp = nn.Sequential(nn.Linear(2 * embedding_dim, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, user, movie):
        x = torch.cat([self.user_embedding(user), self.movie_embedding(movie)], dim=1)
        return self.mlp(x).squeeze(1)
```

Même boucle que le TP 2 (`MSE` + `Adam`), meilleure epoch conservée avec `copy.deepcopy(model.state_dict())`.

---

## Formes et inférence

```python
x = torch.zeros(4, 3, 224, 224)     # batch de 4 images RGB, forme (B, C, H, W)
logits = model(x)                   # (4, 2) : une ligne de scores par image
```

Une image seule : `preprocess` retire la dimension batch, il faut la remettre.

```python
image = preprocess(pil_image).unsqueeze(0)    # (3, 224, 224) -> (1, 3, 224, 224)
logits = model(image)                          # (1, 2)
```

Inférence sans graphe :

```python
model.eval()
with torch.no_grad():
    logits = model(x)
probs = logits.softmax(dim=1)          # probabilités par classe
pred  = probs.argmax(dim=1)            # indice de la classe prédite
conf  = probs.max(dim=1).values        # confiance
```

---

## TensorBoard

TP 3 journalise dans `runs/<run>/` via `SummaryWriter` (si `tensorboard` est installé) :

```python
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter(log_dir=run_dir)

writer.add_scalar('loss/val', value, epoch)          # une courbe par tag
writer.add_histogram('weights/fc.weight', param, epoch)
writer.add_figure('validation/matrice_de_confusion', fig)
writer.add_image('donnees/batch_train_apres_augmentation', grid)
writer.add_text('test/rapport', report)
writer.close()
```

Lancer l'interface :

```bash
tensorboard --logdir runs            # http://localhost:6006
tensorboard --logdir runs --port 6007
```

- Chaque sous-dossier de `runs/` = un run ; tous apparaissent côte à côte sur les mêmes graphiques.
- Tags écrits par le TP 3 : `loss/train`, `loss/val`, `acc/train`, `acc/val`, `lr/head`, `lr/layer4`, `grad_norm/train`, `weights_norm/fc`, `weights_norm/layer4`, `gap/*`.
- Serveur distant sans redirection de port : ouvrir `runs/<run>/curves.png` (loss, accuracy, lr), `metrics.csv` (une ligne par epoch) ou `results.json` (config, meilleure epoch, accuracy/AUC test, images mal classées).
- TensorBoard absent : le script continue, seuls `metrics.csv` et les `.png` sont écrits.

Comparer deux runs sans TensorBoard :

```bash
python - <<'PY'
import csv
for run in ('gele_aug', 'groupe_1'):
    rows = list(csv.DictReader(open(f'runs/{run}/metrics.csv')))
    print(run, 'best acc/val =', max(float(r['acc/val']) for r in rows))
PY
```

---

## Pièges

| Symptôme | Cause / solution |
|---|---|
| `modele introuvable` | `MODEL_NAME` faux ; le script liste le contenu de `models/` |
| `classes differentes entre train et test` | `data/test_images` doit contenir exactement `cat/` et `no_cat/` |
| Résultats incohérents après changement d'archi | ancien `.pth` incompatible → réentraîner |
| Run TP 3 « disparu » | un dossier du même nom existait : suffixe horaire ajouté |
| Courbes TP 3 non visibles en SSH | pas de TensorBoard → `curves.png` / `metrics.csv` |
| Loss de validation `NaN` | TP 3 arrête le run (`math.isfinite`) |
| `state_dict` qui ne charge pas | recréer l'architecture avant `load_state_dict` |
