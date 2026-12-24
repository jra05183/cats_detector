"""TP 5 - seance C, partie 2 : le pretexte de rotation aide-t-il vraiment ?

Squelette a completer : cherche les 3 "TODO" dans le fichier. Le script se lance meme
avant de les avoir faits (mais il ne calcule alors rien de juste).
Corrige : code_complet/TP_5/TP_pytorch_5d_ssl_vs_scratch_full.py

On a appris un ResNet-18 SANS etiquettes (TP_pytorch_5c_rotation_pretext_full.py). On le compare
maintenant, sur la tache chat / pas chat avec k labels (k = 5 ... 60), a un ResNet-18 de MEME
architecture initialise au hasard. Quatre cas, tous sans ImageNet :

    scratch_linear : encodeur aleatoire gele        + couche lineaire entrainee (reference "bruit")
    rot_linear     : encodeur pre-entraine (rotation) gele + couche lineaire  ("sonde lineaire")
    scratch_ft     : encodeur aleatoire,             tout le reseau entraine sur les k labels
    rot_ft         : encodeur pre-entraine (rotation), tout le reseau entraine ("fine-tuning")

Si "rot_*" bat "scratch_*", les representations apprises sans label servent a quelque chose.
Si ce n'est pas le cas, c'est aussi une reponse : l'auto-supervise demande beaucoup d'images
et de calcul (ici 10 000 images et quelques minutes de CPU, contre des millions en vrai).

Si plots/tp5_label_efficiency.csv existe (seance A), on trace aussi la courbe ImageNet gele pour
repere : c'est le cas "pre-entrainement SUPERVISE sur 1,2 million d'images etiquetees".

ATTENTION, piege du jeu de donnees : dans les 60 images d'entrainement les chats sont plutot plus
CLAIRS que les autres images, et c'est l'inverse dans les 32 images de test. Un reseau entraine
depuis zero sur 60 images apprend facilement "clair = chat" : il est alors MOINS bon que le hasard
sur le test (c'est un raccourci, "shortcut learning"). Le fine-tuning applique donc, en plus du
retournement, une variation aleatoire de luminosite (x0,5 a x1,5) pour limiter ce raccourci.
Le ResNet-18 ImageNet de la seance A y est bien moins sensible.

Meme protocole que la seance A : 10 tirages des k images, test sur data/test_images.
Les images (locales et STL-10) sont reduites a 64 x 64, comme pendant le pretexte.

Sorties : plots/tp5_ssl_vs_scratch.png et plots/tp5_ssl_vs_scratch.csv

Usage :
    python TP_pytorch_5d_ssl_vs_scratch_full.py
    python TP_pytorch_5d_ssl_vs_scratch_full.py --splits 5 --epochs 20
"""
import argparse
import csv
import os
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, 'code_tp', 'utils'))
import tp5_common as common  # noqa: E402

# ------------------------------
# parametres du TP
cfg = {
    'ks': [5, 10, 20, 40, 60],
    'n_splits': 10,
    'image_size': 64,        # doit etre la meme valeur que pendant le pretexte
    'ft_epochs': 30,         # epochs de fine-tuning
    'ft_lr': 1e-3,
    'ft_batch': 16,
    'encoder': 'tp5_rotnet_encoder.pth',
    'seed': 0,
}
METHODS = ['scratch_linear', 'rot_linear', 'scratch_ft', 'rot_ft']
LABELS = {'scratch_linear': 'encodeur aleatoire gele + lineaire', 'rot_linear': 'rotation gele + lineaire',
          'scratch_ft': 'aleatoire, tout entraine', 'rot_ft': 'rotation, tout entraine'}


def parse_args():
    parser = argparse.ArgumentParser(description="TP5 C : auto-supervise (rotation) contre depart aleatoire")
    parser.add_argument('--splits', type=int, default=cfg['n_splits'])
    parser.add_argument('--epochs', type=int, default=cfg['ft_epochs'])
    return parser.parse_args()


def build_model(pretrained, seed, encoder_state):
    """ResNet-18 a 2 sorties. pretrained=True : poids de l'encodeur appris par rotation (sans la couche fc)."""
    model = common.make_resnet18(num_classes=2, seed=seed)
    # TODO 1 : si pretrained, charger les poids de l'encodeur dans `model` avec model.load_state_dict(...).
    #          Pourquoi strict=False ? Parce que `encoder_state` ne contient pas la derniere couche fc,
    #          qui reste donc aleatoire (c'est la seule a apprendre de zero sur les k labels).
    #          Verifier que les seules cles manquantes sont fc.weight et fc.bias.
    return model.to(common.device)


def calibrate_batchnorm(model, images_uint8):
    """Recalcule les moyennes / variances internes du BatchNorm sur les images locales (SANS etiquettes)."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.reset_running_stats()
            module.momentum = None   # moyenne cumulee sur tous les batchs
    model.train()
    with torch.no_grad():
        for start in range(0, len(images_uint8), 32):
            model(common.normalize(images_uint8[start:start + 32]).to(common.device))
    model.eval()


def extract(model, images_uint8):
    """Features (512) de l'encodeur : la sortie juste avant la derniere couche."""
    fc, model.fc = model.fc, nn.Identity()
    model.eval()
    with torch.no_grad():
        feats = torch.cat([model(common.normalize(images_uint8[s:s + 32]).to(common.device)).cpu()
                           for s in range(0, len(images_uint8), 32)])
    model.fc = fc
    return feats.numpy()


def standardize(train_feats, other_feats):
    # centre / reduit chaque feature avec les statistiques des 60 images locales (aucune etiquette utilisee)
    # TODO 2 : moyenne et ecart-type de chaque feature (axis=0) calcules sur train_feats SEULEMENT,
    #          puis appliques aux deux tableaux : (x - moyenne) / (ecart-type + 1e-6).
    #          Pourquoi pas les statistiques du test ? Pour ne rien apprendre du test.
    return train_feats, other_feats   # <- a remplacer : ici les features ne sont pas normalisees


def fine_tune(model, images_uint8, labels, epochs, lr, batch_size, seed):
    """Entraine TOUT le reseau sur les k images etiquetees (retournement + luminosite comme augmentation)."""
    generator = torch.Generator().manual_seed(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    y_all = torch.as_tensor(labels, dtype=torch.long)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(y_all), generator=generator)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            if len(idx) < 2:
                continue   # BatchNorm a besoin d'au moins 2 images
            batch = images_uint8[idx]
            flip = torch.rand(len(idx), generator=generator) < 0.5
            batch = torch.where(flip.view(-1, 1, 1, 1), batch.flip(3), batch)
            brightness = 0.5 + torch.rand(len(idx), 1, 1, 1, generator=generator)   # facteur dans [0,5 ; 1,5]
            batch = (batch.float() * brightness).clamp(0, 255)
            # TODO 3 : un pas d'entrainement sur `batch` : prediction du modele sur common.normalize(batch),
            #          loss_fn(prediction, y_all[idx]), zero_grad, backward, step (comme au TP 2).
            pass
    return model


def test_accuracy(model, images_uint8, labels):
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(common.normalize(images_uint8[s:s + 32]).to(common.device)).cpu()
                            for s in range(0, len(images_uint8), 32)])
    return float((logits.argmax(dim=1).numpy() == labels).mean())


def imagenet_reference():
    # courbe de la seance A (ResNet-18 ImageNet gele), si elle a ete calculee
    path = os.path.join(common.plots_dir, 'tp5_label_efficiency.csv')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [int(r['k_labels']) for r in rows], [float(r['acc_mean']) for r in rows]


def main():
    args = parse_args()
    cfg.update(n_splits=args.splits, ft_epochs=args.epochs)
    torch.set_num_threads(min(torch.get_num_threads(), 8))   # evite de saturer une machine partagee
    encoder_path = os.path.join(common.models_dir, cfg['encoder'])
    if not os.path.exists(encoder_path):
        sys.exit(f"Encodeur introuvable : {encoder_path}. Lancer d'abord TP_pytorch_5c_rotation_pretext_full.py")
    encoder_state = torch.load(encoder_path, map_location='cpu')

    train_images, train_targets, _ = common.load_local(common.images_dir)
    test_images, test_y, _ = common.load_local(common.test_dir)
    train_u8 = common.to_small_uint8(train_images, cfg['image_size'])
    test_u8 = common.to_small_uint8(test_images, cfg['image_size'])
    print(f"{len(train_u8)} images d'entrainement, {len(test_u8)} de test, {cfg['image_size']} px")

    acc = {m: {k: [] for k in cfg['ks']} for m in METHODS}
    for s in range(cfg['n_splits']):
        seed = cfg['seed'] + s
        # encodeurs gele : un aleatoire (different a chaque tirage) et l'encodeur de rotation
        feats = {}
        for name, pretrained in (('scratch', False), ('rot', True)):
            model = build_model(pretrained, seed, encoder_state)
            calibrate_batchnorm(model, train_u8)
            f_train, f_test = standardize(extract(model, train_u8), extract(model, test_u8))
            feats[name] = (f_train, f_test)

        for k in cfg['ks']:
            idx = common.sample_labeled(train_targets, k, random.Random(seed))
            y = train_targets[idx]
            for name in ('scratch', 'rot'):
                f_train, f_test = feats[name]
                head = common.fit_head(f_train[idx], y, seed=seed)
                acc[f'{name}_linear'][k].append(common.accuracy(common.predict_proba(head, f_test), test_y))
                model = build_model(name == 'rot', seed, encoder_state)
                fine_tune(model, train_u8[idx], y, cfg['ft_epochs'], cfg['ft_lr'], cfg['ft_batch'], seed)
                acc[f'{name}_ft'][k].append(test_accuracy(model, test_u8, test_y))
        print(f"tirage {s + 1}/{cfg['n_splits']} termine")

    # ------------------------------
    rows = []
    print(f"\n{'k':>3} | " + " | ".join(f"{m:>16}" for m in METHODS))
    for k in cfg['ks']:
        print(f"{k:>3} | " + " | ".join(f"{np.mean(acc[m][k]):.3f} +- {np.std(acc[m][k]):.3f}" for m in METHODS))
        for m in METHODS:
            rows.append([m, k, cfg['n_splits'], f"{np.mean(acc[m][k]):.4f}", f"{np.std(acc[m][k]):.4f}"])
    common.write_csv(os.path.join(common.plots_dir, 'tp5_ssl_vs_scratch.csv'),
                     ['method', 'k_labels', 'n_splits', 'acc_mean', 'acc_std'], rows)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    styles = {'scratch_linear': ('tab:gray', '--'), 'rot_linear': ('tab:blue', '--'),
              'scratch_ft': ('tab:orange', '-'), 'rot_ft': ('tab:green', '-')}
    for m in METHODS:
        mean = np.array([np.mean(acc[m][k]) for k in cfg['ks']])
        std = np.array([np.std(acc[m][k]) for k in cfg['ks']])
        color, linestyle = styles[m]
        ax.errorbar(cfg['ks'], mean, yerr=std, color=color, linestyle=linestyle, marker='o', capsize=3,
                    label=LABELS[m])
    reference = imagenet_reference()
    if reference:
        ax.plot(*reference, color='black', linestyle=':', marker='s', label='ImageNet gele + lineaire (seance A)')
    ax.axhline(0.5, color='lightgray', linestyle=':')
    ax.set_xlabel("Nombre d'images etiquetees k")
    ax.set_ylabel('Accuracy sur data/test_images')
    ax.set_title(f"Auto-supervise (rotation) contre depart aleatoire ({cfg['n_splits']} tirages)")
    ax.legend(fontsize=8, loc='lower right')
    os.makedirs(common.plots_dir, exist_ok=True)
    path = os.path.join(common.plots_dir, 'tp5_ssl_vs_scratch.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"\nCourbe : {path}")


if __name__ == '__main__':
    main()
