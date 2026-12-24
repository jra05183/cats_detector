"""TP 5 - seance B : pseudo-labels (apprentissage SEMI-SUPERVISE).

Squelette a completer : cherche les 3 "TODO" dans le fichier. Le script se lance meme
avant de les avoir faits (mais il ne calcule alors rien de juste).
Corrige : code_complet/TP_5/TP_pytorch_5b_pseudo_labels_full.py

Meme tache, meme test que la seance A. Nouveau : on dispose de peu d'images etiquetees ET
d'images non etiquetees. Idee des pseudo-labels (self-training) :
    1. entrainer le modele sur les images etiquetees,
    2. predire les images non etiquetees,
    3. garder celles dont la confiance (probabilite max) depasse un seuil et traiter la
       prediction comme si c'etait un label,
    4. reentrainer sur etiquetees + pseudo-etiquetees, recommencer quelques tours.

Les images non etiquetees sont :
  - les 60 - n_labeled images locales que l'on "cache" (on connait leur vraie classe, ce qui
    permet de mesurer les erreurs des pseudo-labels),
  - une reserve d'images STL-10 (moitie chats, moitie autres), dont on cache aussi les etiquettes.
    STL-10 est telecharge hors depot : le depot reste petit.

Ce que l'on regarde :
  - combien d'images passent le seuil, et combien de pseudo-labels sont FAUX,
  - l'accuracy sur data/test_images (jamais utilisee pour apprendre) avec / sans pseudo-labels,
  - l'effet du seuil : trop bas -> beaucoup d'erreurs que le modele apprend a repeter (biais de
    confirmation) ; trop haut -> presque rien n'est ajoute,
  - des bornes hautes ("oracles") : le meme modele avec les VRAIS labels des 60 images locales, puis
    avec les vrais labels de TOUTES les images non etiquetees (STL-10 comprises). Attention : les
    images STL-10 sont petites (96 px, floues une fois agrandies) et leur classe "pas chat"
    contient des chiens, des cerfs, des singes... : leurs vrais labels ne sont pas forcement utiles
    pour des photos comme celles de data/test_images (pas de domaine commun).

Sorties : plots/tp5_pseudo_labels.png et plots/tp5_pseudo_labels.csv

Usage :
    python TP_pytorch_5b_pseudo_labels_full.py
    python TP_pytorch_5b_pseudo_labels_full.py --n-labeled 10
    python TP_pytorch_5b_pseudo_labels_full.py --n-stl 1000 --thresholds 0.8 0.9 0.95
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
    'n_labeled': 40,                  # images locales etiquetees (les 60 - n_labeled autres sont "non etiquetees")
    'n_stl': 400,                     # images STL-10 non etiquetees (moitie chats, moitie autres)
    'thresholds': [0.7, 0.9, 0.99],   # seuils de confiance compares
    'main_threshold': 0.9,            # seuil mis en avant dans l'affichage
    'rounds': 3,                      # nombre de tours de pseudo-labelling
    'n_splits': 10,                   # tirages differents des images etiquetees
    'seed': 0,
}


def parse_args():
    parser = argparse.ArgumentParser(description="TP5 B : pseudo-labels")
    parser.add_argument('--n-labeled', type=int, default=cfg['n_labeled'])
    parser.add_argument('--n-stl', type=int, default=cfg['n_stl'])
    parser.add_argument('--thresholds', type=float, nargs='+', default=cfg['thresholds'])
    parser.add_argument('--rounds', type=int, default=cfg['rounds'])
    parser.add_argument('--splits', type=int, default=cfg['n_splits'])
    return parser.parse_args()


def select_pseudo_labels(probs, threshold):
    """Indices des images non etiquetees dont la confiance depasse le seuil + leur pseudo-label."""
    # TODO 1 : la confiance d'une image = la probabilite de sa classe la plus probable (probs.max(axis=1)).
    #          Garder les indices des images dont la confiance est >= threshold (np.where) et renvoyer
    #          (ces indices, leur classe predite = probs[indices].argmax(axis=1)).
    return np.array([], dtype=int), np.array([], dtype=int)   # <- a remplacer : ici on ne garde rien


def self_training(lab_x, lab_y, unl_x, unl_true, test_x, test_y, threshold, rounds, seed):
    """Boucle de pseudo-labelling. Renvoie, pour chaque tour (0 = avant tout pseudo-label) :
    accuracy test, nb d'images ajoutees, nb de pseudo-labels faux parmi elles."""
    head = common.fit_head(lab_x, lab_y, seed=seed)
    history = [(common.accuracy(common.predict_proba(head, test_x), test_y), 0, 0)]
    for _ in range(rounds):
        keep, pseudo = select_pseudo_labels(common.predict_proba(head, unl_x), threshold)
        # on reentraine DEPUIS ZERO sur etiquetees + pseudo-etiquetees (pas de derive cumulative)
        # TODO 2 : construire x et y = images etiquetees + images pseudo-etiquetees (np.concatenate).
        #          Les labels des images ajoutees sont les pseudo-labels (`pseudo`), PAS unl_true.
        x, y = lab_x, lab_y   # <- a remplacer
        head = common.fit_head(x, y, seed=seed)
        # TODO 3 : compter les pseudo-labels FAUX : ceux qui different de la vraie classe unl_true[keep].
        #          (unl_true ne sert QU'A cet audit, jamais a l'entrainement : en vrai on ne la connait pas)
        n_wrong = 0
        history.append((common.accuracy(common.predict_proba(head, test_x), test_y), len(keep), n_wrong))
    return history


def main():
    args = parse_args()
    cfg.update(n_labeled=args.n_labeled, n_stl=args.n_stl, thresholds=args.thresholds,
               rounds=args.rounds, n_splits=args.splits)
    assert 0 < cfg['n_labeled'] < 60, "n_labeled doit etre entre 1 et 59 (il faut des images non etiquetees)"

    # features (backbone gele, calcul unique) : images locales, test, reserve STL-10
    train_images, train_targets, _ = common.load_local(common.images_dir)
    test_images, test_y, _ = common.load_local(common.test_dir)
    train_x = common.cached_features('local_train', lambda: train_images)
    test_x = common.cached_features('local_test', lambda: test_images)
    if cfg['n_stl'] > 0:
        stl_images, stl_y = common.stl_balanced_pool('train', cfg['n_stl'], seed=0)   # etiquettes CACHEES (audit)
        stl_x = common.cached_features(f"stl_train_pool{cfg['n_stl']}_seed0", lambda: stl_images)
    else:
        stl_x, stl_y = np.zeros((0, train_x.shape[1])), np.zeros(0, dtype=int)
    print(f"Etiquetees : {cfg['n_labeled']} images locales | non etiquetees : {60 - cfg['n_labeled']} locales "
          f"+ {cfg['n_stl']} STL-10 | test : {len(test_y)} images")

    thresholds = cfg['thresholds']
    n_rounds = cfg['rounds']
    # resultats[seuil][tour] -> liste (une valeur par tirage) de (acc, n_ajoutees, n_fausses)
    results = {t: [[] for _ in range(n_rounds + 1)] for t in thresholds}
    baseline, oracle, oracle_local = [], [], []
    for s in range(cfg['n_splits']):
        rng = random.Random(cfg['seed'] + s)
        lab = common.sample_labeled(train_targets, cfg['n_labeled'], rng)
        unl_local = [i for i in range(60) if i not in lab]
        unl_x = np.concatenate([train_x[unl_local], stl_x])
        unl_true = np.concatenate([train_targets[unl_local], stl_y])    # cachees : sert a l'audit et a l'oracle

        for t in thresholds:
            history = self_training(train_x[lab], train_targets[lab], unl_x, unl_true, test_x, test_y,
                                    t, n_rounds, seed=cfg['seed'] + s)
            for r, point in enumerate(history):
                results[t][r].append(point)
        baseline.append(results[thresholds[0]][0][-1][0])
        head = common.fit_head(np.concatenate([train_x[lab], unl_x]),
                               np.concatenate([train_targets[lab], unl_true]), seed=cfg['seed'] + s)
        oracle.append(common.accuracy(common.predict_proba(head, test_x), test_y))
        head = common.fit_head(train_x, train_targets, seed=cfg['seed'] + s)   # 60 images locales, vrais labels
        oracle_local.append(common.accuracy(common.predict_proba(head, test_x), test_y))

    # ------------------------------
    # affichage + csv
    print(f"\nSans pseudo-labels ({cfg['n_labeled']} labels seuls) : accuracy test "
          f"{np.mean(baseline):.3f} +- {np.std(baseline):.3f}")
    print(f"Oracle local (60 images locales, vrais labels): accuracy test "
          f"{np.mean(oracle_local):.3f} +- {np.std(oracle_local):.3f}")
    print(f"Oracle complet (vrais labels, STL-10 compris) : accuracy test {np.mean(oracle):.3f} +- {np.std(oracle):.3f}\n")
    n_unlabeled = 60 - cfg['n_labeled'] + cfg['n_stl']
    rows = []
    print(f"{'seuil':>6} {'tour':>4} | {'acc test':>14} | {'gain/labels seuls':>17} | {'ajoutees':>8} | {'fausses':>7} | {'% fausses':>9}")
    for t in thresholds:
        for r in range(n_rounds + 1):
            acc = np.array([p[0] for p in results[t][r]])
            gain = acc - np.array(baseline)   # difference appariee : meme tirage des images etiquetees
            added = np.array([p[1] for p in results[t][r]])
            wrong = np.array([p[2] for p in results[t][r]])
            pct = 100 * wrong.sum() / added.sum() if added.sum() else 0.0
            rows.append([t, r, f"{acc.mean():.4f}", f"{acc.std():.4f}", f"{gain.mean():.4f}", f"{gain.std():.4f}",
                         f"{added.mean():.1f}",
                         f"{wrong.mean():.1f}", f"{pct:.1f}", n_unlabeled])
            print(f"{t:>6} {r:>4} | {acc.mean():.3f} +- {acc.std():.3f} | {gain.mean():+.3f} +- {gain.std():.3f}   | "
                  f"{added.mean():>8.1f} | "
                  f"{wrong.mean():>7.1f} | {pct:>8.1f}%")
    common.write_csv(os.path.join(common.plots_dir, 'tp5_pseudo_labels.csv'),
                     ['threshold', 'round', 'acc_mean', 'acc_std', 'gain_mean', 'gain_std', 'n_added_mean', 'n_wrong_mean',
                      'pct_wrong', 'n_unlabeled'], rows)

    # ------------------------------
    # figure : accuracy par tour et pour chaque seuil + qualite des pseudo-labels au dernier tour
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    rounds_axis = np.arange(n_rounds + 1)
    for t in thresholds:
        mean = np.array([np.mean([p[0] for p in results[t][r]]) for r in rounds_axis])
        std = np.array([np.std([p[0] for p in results[t][r]]) for r in rounds_axis])
        ax1.errorbar(rounds_axis, mean, yerr=std, marker='o', capsize=3, label=f'seuil {t}')
    ax1.axhline(np.mean(oracle_local), color='green', linestyle='--', label='oracle local (60 vrais labels)')
    ax1.axhline(np.mean(oracle), color='olive', linestyle='-.', label='oracle complet (STL-10 compris)')
    ax1.axhline(np.mean(baseline), color='gray', linestyle=':', label='labels seuls')
    ax1.set_xlabel('Tour de pseudo-labelling (0 = aucun pseudo-label)')
    ax1.set_ylabel('Accuracy sur data/test_images')
    ax1.set_xticks(rounds_axis)
    ax1.set_title(f"{cfg['n_labeled']} labels + {n_unlabeled} images non etiquetees")
    ax1.legend(fontsize=8)

    width = 0.35
    pos = np.arange(len(thresholds))
    added = [np.mean([p[1] for p in results[t][n_rounds]]) for t in thresholds]
    wrong = [np.mean([p[2] for p in results[t][n_rounds]]) for t in thresholds]
    ax2.bar(pos - width / 2, added, width, label='pseudo-labels ajoutes')
    ax2.bar(pos + width / 2, wrong, width, color='tab:red', label='dont faux')
    ax2.set_xticks(pos)
    ax2.set_xticklabels([str(t) for t in thresholds])
    ax2.set_xlabel('Seuil de confiance')
    ax2.set_ylabel(f"Nombre d'images (tour {n_rounds}, sur {n_unlabeled})")
    ax2.set_title('Combien passent le seuil, combien sont fausses')
    ax2.legend(fontsize=8)
    os.makedirs(common.plots_dir, exist_ok=True)
    path = os.path.join(common.plots_dir, 'tp5_pseudo_labels.png')
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"\nFigure : {path}")


if __name__ == '__main__':
    main()
