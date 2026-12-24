"""TP 5 - seance A : combien de labels faut-il ? (apprentissage SUPERVISE).

Squelette a completer : cherche les 3 "TODO" dans le fichier. Le script se lance meme
avant de les avoir faits (mais il ne calcule alors rien de juste).
Corrige : code_complet/TP_5/TP_pytorch_5a_label_efficiency_full.py

Fil rouge du TP 5 : la meme tache (chat / pas chat), la meme image de test (data/test_images),
et une seule question : "quelle accuracy obtient-on avec k images etiquetees ?".

Ici on mesure la reference supervisee : le modele du TP 2 (ResNet-18 ImageNet gele + derniere
couche fc entrainee) avec k = 5, 10, 20, 40, 60 labels. Comme le backbone est gele, on calcule
ses features UNE fois, puis on n'entraine que fc (une couche lineaire) : quelques millisecondes
par entrainement, donc on peut repeter chaque point sur 10 tirages differents des k images.

Pourquoi 10 tirages ? Avec 32 images de test, une image = 3 points d'accuracy. Une seule
experience ne prouve rien ; la moyenne +- ecart-type sur 10 tirages, si.

Sorties : plots/tp5_label_efficiency.png et plots/tp5_label_efficiency.csv

Usage :
    python TP_pytorch_5a_label_efficiency_full.py
    python TP_pytorch_5a_label_efficiency_full.py --splits 20
"""
import argparse
import os
import random
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, 'code_tp', 'utils'))
import tp5_common as common  # noqa: E402

# ------------------------------
# parametres du TP
cfg = {
    'ks': [5, 10, 20, 40, 60],   # nombres de labels testes
    'n_splits': 10,              # nombre de tirages differents des k images, pour chaque k
    'seed': 0,                   # graine de base (le tirage numero s utilise la graine seed + s)
}


def parse_args():
    parser = argparse.ArgumentParser(description="TP5 A : courbe accuracy en fonction du nombre de labels")
    parser.add_argument('--splits', type=int, default=cfg['n_splits'])
    return parser.parse_args()


def run_point(train_feats, train_targets, test_feats, test_targets, k, split):
    """Un point de la courbe : tire k images etiquetees, entraine la tete, mesure l'accuracy sur le test."""
    rng = random.Random(cfg['seed'] + split)
    # TODO 1 : tirer k images etiquetees : idx = common.sample_labeled(train_targets, k, rng)
    #          (stratifie : au moins une image de chaque classe ; le reste est tire au hasard)
    idx = list(range(k))   # <- a remplacer : ici toujours les k premieres images, jamais un vrai tirage
    head = common.fit_head(train_feats[idx], train_targets[idx], seed=cfg['seed'] + split)
    # TODO 2 : renvoyer l'accuracy de `head` sur les images de test.
    #          common.predict_proba(head, test_feats) donne les probabilites,
    #          common.accuracy(probabilites, test_targets) compare au vrai label.
    return 0.0


def main():
    args = parse_args()
    cfg['n_splits'] = args.splits

    # features calculees une seule fois (backbone gele) : 60 images d'entrainement + 32 de test
    train_images, train_targets, _ = common.load_local(common.images_dir)
    test_images, test_targets, _ = common.load_local(common.test_dir)
    train_feats = common.cached_features('local_train', lambda: train_images)
    test_feats = common.cached_features('local_test', lambda: test_images)
    print(f"Entrainement : {len(train_images)} images ({np.bincount(train_targets)} chats / pas chats), "
          f"test : {len(test_images)} images")

    rows, means, stds = [], [], []
    for k in cfg['ks']:
        accs = [run_point(train_feats, train_targets, test_feats, test_targets, k, s)
                for s in range(cfg['n_splits'])]
        # TODO 3 : moyenne et ecart-type des `accs` (np.mean, np.std) : une valeur par tirage.
        #          L'ecart-type mesure a quel point le resultat depend des images etiquetees choisies.
        means.append(0.0)
        stds.append(0.0)
        rows.append([k, cfg['n_splits'], f"{means[-1]:.4f}", f"{stds[-1]:.4f}", f"{min(accs):.4f}", f"{max(accs):.4f}"])
        print(f"k = {k:2d} labels : accuracy test {means[-1]:.3f} +- {stds[-1]:.3f}  "
              f"(min {min(accs):.3f}, max {max(accs):.3f}, {cfg['n_splits']} tirages)")

    common.write_csv(os.path.join(common.plots_dir, 'tp5_label_efficiency.csv'),
                     ['k_labels', 'n_splits', 'acc_mean', 'acc_std', 'acc_min', 'acc_max'], rows)

    ks, means, stds = np.array(cfg['ks']), np.array(means), np.array(stds)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(ks, means, yerr=stds, marker='o', capsize=3, label='ResNet-18 ImageNet gele + fc (TP 2)')
    ax.fill_between(ks, means - stds, np.minimum(means + stds, 1.0), alpha=0.2)
    ax.axhline(0.5, color='gray', linestyle=':', label='hasard')
    ax.set_xlabel("Nombre d'images etiquetees k")
    ax.set_ylabel('Accuracy sur data/test_images')
    ax.set_ylim(0.4, 1.02)
    ax.set_title(f"Supervise : accuracy en fonction des labels\n(moyenne +- ecart-type, {cfg['n_splits']} tirages)")
    ax.legend(loc='lower right')
    os.makedirs(common.plots_dir, exist_ok=True)
    path = os.path.join(common.plots_dir, 'tp5_label_efficiency.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Courbe : {path}")


if __name__ == '__main__':
    main()
