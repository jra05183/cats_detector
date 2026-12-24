"""TP 5 - bonus : debruiter SANS image propre (Noise2Void) contre avec (DAE).

Squelette a completer : cherche les 3 "TODO" dans le fichier. Le script se lance meme
avant de les avoir faits (mais il ne calcule alors rien de juste).
Corrige : code_complet/TP_5/TP_pytorch_5e_n2v_dae_full.py

Deux entrainements du MEME petit U-Net, sur les MEMES images bruitees (bruit gaussien simule) :

  DAE (autoencodeur debruitant) : entree = image bruitee, cible = image PROPRE (supervise par paires).
  N2V (Noise2Void)              : entree = image bruitee dont quelques pixels (~1 %) sont remplaces
                                  par un voisin, cible = l'image bruitee elle-meme, loss calculee
                                  UNIQUEMENT sur les pixels remplaces. Aucune image propre !

Pourquoi N2V marche : le bruit est independant d'un pixel a l'autre. Le reseau voit les voisins
d'un pixel masque mais jamais le pixel lui-meme : il ne peut pas deviner SON bruit, seulement la
valeur "probable" donnee par le voisinage, c'est-a-dire le signal sans bruit. Mais si le masque
est trop petit, le reseau n'a presque rien a apprendre (et peut recopier l'entree) ; trop grand,
il manque de contexte.

Donnees : crops 64 x 64 tires dans N images de STL-10 non etiquetees (aucune etiquette lue).
Evaluation : les 32 images de data/test_images (jamais vues), reduites a 96 x 96, avec un bruit
FIXE (meme graine pour N2V, DAE et la reference "image bruitee"). PSNR = 10 log10(1 / MSE) sur [0, 1].

Sorties : plots/tp5_n2v_grille.png, plots/tp5_psnr.csv, plots/tp5_courbes.png,
          runs/tp5_n2v/metrics.csv, models/tp5_n2v.pth, models/tp5_dae.pth

Usage :
    python TP_pytorch_5e_n2v_dae_full.py
    python TP_pytorch_5e_n2v_dae_full.py --mask-frac 0.001      # masque trop petit : que se passe-t-il ?
    python TP_pytorch_5e_n2v_dae_full.py --quick
"""
import argparse
import os
import sys
from time import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, 'code_tp', 'utils'))
import tp5_common as common  # noqa: E402

# ------------------------------
# parametres du TP
cfg = {
    'n_train': 2000,       # images STL-10 non etiquetees dans lesquelles on tire les crops
    'crop': 64,            # cote des crops d'entrainement
    'sigma': 0.1,          # ecart-type du bruit gaussien (images dans [0, 1]) : 0.1 ~ 25 / 255
    'mask_frac': 0.01,     # N2V : part des pixels masques a chaque pas (0,5 % a 2 % conseille)
    'radius': 2,           # N2V : le pixel masque est remplace par un voisin a <= radius pixels
    'steps': 1500,
    'batch_size': 16,
    'lr': 1e-3,
    'base_channels': 16,   # largeur du U-Net
    'eval_every': 100,
    'seed': 0,
}


def parse_args():
    parser = argparse.ArgumentParser(description="TP5 bonus : N2V contre DAE")
    parser.add_argument('--steps', type=int, default=cfg['steps'])
    parser.add_argument('--mask-frac', type=float, default=cfg['mask_frac'])
    parser.add_argument('--sigma', type=float, default=cfg['sigma'])
    parser.add_argument('--n-train', type=int, default=cfg['n_train'])
    parser.add_argument('--quick', action='store_true', help="200 pas, 300 images : pour tester que tout marche")
    return parser.parse_args()


# ------------------------------
# 1 - modele : petit U-Net a 3 niveaux (64 -> 32 -> 16 pixels de cote)

def conv_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.enc1 = conv_block(3, base)
        self.enc2 = conv_block(base, 2 * base)
        self.middle = conv_block(2 * base, 4 * base)
        self.up2 = nn.ConvTranspose2d(4 * base, 2 * base, 2, stride=2)
        self.dec2 = conv_block(4 * base, 2 * base)
        self.up1 = nn.ConvTranspose2d(2 * base, base, 2, stride=2)
        self.dec1 = conv_block(2 * base, base)
        self.out = nn.Conv2d(base, 3, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        m = self.middle(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(m), e2], dim=1))    # connexions "skip" : on rejoue les details fins
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


# ------------------------------
# 2 - donnees, bruit, masquage

def random_crops(clean_images, crop, batch_size, generator):
    """batch_size crops crop x crop pris au hasard dans les images (tenseur float (n, 3, 96, 96))."""
    n, _, h, w = clean_images.shape
    idx = torch.randint(0, n, (batch_size,), generator=generator)
    ys = torch.randint(0, h - crop + 1, (batch_size,), generator=generator)
    xs = torch.randint(0, w - crop + 1, (batch_size,), generator=generator)
    return torch.stack([clean_images[i, :, y:y + crop, x:x + crop] for i, y, x in zip(idx, ys, xs)])


def add_noise(clean, sigma, generator):
    # bruit gaussien independant pour chaque pixel et chaque canal (on ne coupe PAS a [0, 1])
    return clean + sigma * torch.randn(clean.shape, generator=generator)


def n2v_mask(noisy, mask_frac, radius, generator):
    """Masquage Noise2Void : remplace ~mask_frac des pixels par la valeur d'un voisin tire au hasard.

    Renvoie (entree modifiee, masque booleen (b, 1, h, w)). Les NOUVEAUX pixels masques sont tires a
    chaque appel (a chaque pas d'entrainement), jamais une fois pour toutes."""
    b, c, h, w = noisy.shape
    mask = torch.rand(b, 1, h, w, generator=generator) < mask_frac
    # decalage aleatoire dans [-radius, radius], jamais (0, 0) : le pixel ne doit pas se voir lui-meme
    dy = torch.randint(-radius, radius + 1, (b, 1, h, w), generator=generator)
    dx = torch.randint(-radius, radius + 1, (b, 1, h, w), generator=generator)
    dx = torch.where((dy == 0) & (dx == 0), torch.ones_like(dx), dx)
    # TODO 1 : pour chaque pixel, aller chercher la valeur du voisin decale de (dy, dx) -> `neighbour`,
    #          de meme forme que `noisy`. Indices : ys = (ligne du pixel + dy), xs = (colonne + dx), tous deux
    #          ramenes dans l'image avec .clamp ; puis noisy.flatten(2).gather(2, ys * w + xs) (voir la doc de
    #          torch.gather) et .view(b, c, h, w). Sans ce remplacement, le reseau VOIT le pixel a predire.
    neighbour = noisy   # <- a remplacer : ici le pixel "masque" est identique a l'original (le reseau recopie)
    return torch.where(mask, neighbour, noisy), mask


def psnr(pred, clean):
    # PSNR moyen d'un lot d'images dans [0, 1] : 10 log10(1 / MSE), image par image
    # TODO 2 : MSE de chaque image entre pred.clamp(0, 1) et clean (moyenne sur canaux, lignes, colonnes),
    #          puis PSNR = 10 * log10(1 / MSE). Renvoyer un tableau numpy d'une valeur par image.
    return np.zeros(len(pred))


# ------------------------------
# 3 - entrainement (meme fonction pour N2V et DAE : seule la fabrication de (entree, cible, masque) change)

def train(method, train_images, test_clean, test_noisy, steps):
    common.set_seed(cfg['seed'])
    model = UNet(cfg['base_channels'])
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    # MEME graine pour N2V et DAE : memes crops, memes bruits a chaque pas. Le masque a son propre generateur.
    data_gen = torch.Generator().manual_seed(cfg['seed'])
    mask_gen = torch.Generator().manual_seed(cfg['seed'] + 1)
    history, start = [], time()
    for step in range(1, steps + 1):
        clean = random_crops(train_images, cfg['crop'], cfg['batch_size'], data_gen)
        noisy = add_noise(clean, cfg['sigma'], data_gen)
        model.train()
        if method == 'n2v':
            inputs, mask = n2v_mask(noisy, cfg['mask_frac'], cfg['radius'], mask_gen)
            pred = model(inputs)
            # loss sur les pixels masques seulement, cible = image BRUITEE (on n'utilise pas `clean`)
            # TODO 3 : MSE entre `pred` et `noisy` calculee UNIQUEMENT sur les pixels masques
            #          (indexer avec mask.expand_as(noisy)). La cible est l'image bruitee : `clean` est interdit.
            loss = ((pred - noisy) ** 2).mean()   # <- a remplacer : ici la loss porte sur tous les pixels
        else:
            pred = model(noisy)
            loss = ((pred - clean) ** 2).mean()   # cible = image PROPRE sur tous les pixels
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        if step % cfg['eval_every'] == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                score = float(psnr(model(test_noisy), test_clean).mean())
            history.append((step, loss.item(), score))
            print(f"[{method}] pas {step:5d} | loss {loss.item():.5f} | PSNR test {score:.2f} dB | {time() - start:.0f}s")
    return model, history


def save_grid(path, test_clean, test_noisy, denoised, n_show=6):
    """Grille : lignes = propre / bruitee / N2V / DAE, colonnes = images de test (avec le PSNR de chacune)."""
    rows = [('propre', test_clean, None), ('bruitee', test_noisy, test_noisy),
            ('N2V (sans image propre)', denoised['n2v'], denoised['n2v']),
            ('DAE (avec image propre)', denoised['dae'], denoised['dae'])]
    fig, axes = plt.subplots(len(rows), n_show, figsize=(2.2 * n_show, 2.4 * len(rows)))
    for r, (name, images, scored) in enumerate(rows):
        values = psnr(scored, test_clean) if scored is not None else None
        for c in range(n_show):
            ax = axes[r, c]
            ax.imshow(images[c].clamp(0, 1).permute(1, 2, 0).cpu().numpy())
            ax.set_xticks([])
            ax.set_yticks([])
            if values is not None:
                ax.set_xlabel(f"{values[c]:.1f} dB", fontsize=8)
            if c == 0:
                ax.set_ylabel(name, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def main():
    args = parse_args()
    cfg.update(steps=args.steps, mask_frac=args.mask_frac, sigma=args.sigma, n_train=args.n_train)
    if args.quick:
        cfg.update(steps=200, n_train=300, eval_every=50)
    assert 0 < cfg['mask_frac'] < 0.5, "mask_frac doit etre petit (0,005 a 0,02 conseille)"
    torch.set_num_threads(min(torch.get_num_threads(), 8))

    # donnees d'entrainement : STL-10 non etiquetee, en [0, 1]
    train_images = torch.from_numpy(common.stl_unlabeled(cfg['n_train'], cfg['seed'])).permute(0, 3, 1, 2).float() / 255
    # donnees de test : les 32 images de data/test_images reduites a 96 x 96, bruit FIXE
    test_pil, _, _ = common.load_local(common.test_dir)
    test_clean = common.to_small_uint8(test_pil, 96).float() / 255
    test_noisy = add_noise(test_clean, cfg['sigma'], torch.Generator().manual_seed(1234))
    baseline = float(psnr(test_noisy, test_clean).mean())
    print(f"Entrainement : {len(train_images)} images STL-10 (crops {cfg['crop']} px), test : {len(test_clean)} images")
    print(f"Bruit sigma = {cfg['sigma']} -> PSNR de l'image bruitee (rien fait) : {baseline:.2f} dB")
    print(f"N2V : masque {100 * cfg['mask_frac']:.2f} % des pixels, voisin a <= {cfg['radius']} pixels\n")

    models, histories, denoised = {}, {}, {}
    for method in ('n2v', 'dae'):
        models[method], histories[method] = train(method, train_images, test_clean, test_noisy, cfg['steps'])
        with torch.no_grad():
            denoised[method] = models[method].eval()(test_noisy)
    os.makedirs(common.models_dir, exist_ok=True)
    for method in ('n2v', 'dae'):
        torch.save(models[method].state_dict(), os.path.join(common.models_dir, f'tp5_{method}.pth'))

    # ------------------------------
    # resultats
    common.write_csv(os.path.join(common.runs_dir, 'tp5_n2v', 'metrics.csv'),
                     ['method', 'step', 'loss', 'psnr_test'],
                     [[m, s, f"{loss:.6f}", f"{p:.3f}"] for m in histories for s, loss, p in histories[m]])
    scores = {'bruitee (aucun traitement)': psnr(test_noisy, test_clean),
              'N2V (sans image propre)': psnr(denoised['n2v'], test_clean),
              'DAE (avec image propre)': psnr(denoised['dae'], test_clean)}
    common.write_csv(os.path.join(common.plots_dir, 'tp5_psnr.csv'), ['method', 'psnr_mean_db', 'psnr_std_db', 'n_images'],
                     [[m, f"{v.mean():.3f}", f"{v.std():.3f}", len(v)] for m, v in scores.items()])
    print("\n=== PSNR sur les images de test (plus haut = mieux) ===")
    for m, v in scores.items():
        print(f"{m:28s} {v.mean():6.2f} +- {v.std():.2f} dB")

    save_grid(os.path.join(common.plots_dir, 'tp5_n2v_grille.png'), test_clean, test_noisy, denoised)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, label in (('n2v', 'N2V'), ('dae', 'DAE')):
        steps_axis = [h[0] for h in histories[m]]
        ax1.plot(steps_axis, [h[1] for h in histories[m]], label=label)
        ax2.plot(steps_axis, [h[2] for h in histories[m]], label=label)
    ax2.axhline(baseline, color='gray', linestyle=':', label='image bruitee')
    ax1.set_title('Loss (derniere valeur du pas ; N2V : pixels masques, bruitee)')
    ax1.set_yscale('log')
    ax2.set_title('PSNR sur les images de test (dB)')
    for ax in (ax1, ax2):
        ax.set_xlabel('Pas')
        ax.legend()
    fig.savefig(os.path.join(common.plots_dir, 'tp5_courbes.png'), bbox_inches='tight')
    plt.close(fig)
    print(f"\nFigures : {os.path.join(common.plots_dir, 'tp5_n2v_grille.png')} (+ tp5_courbes.png, tp5_psnr.csv)")


if __name__ == '__main__':
    main()
