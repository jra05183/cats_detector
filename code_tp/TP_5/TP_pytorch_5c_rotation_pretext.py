"""TP 5 - seance C, partie 1 : tache "pretexte" de rotation (apprentissage AUTO-SUPERVISE).

Squelette a completer : cherche les 3 "TODO" dans le fichier. Le script se lance meme
avant de les avoir faits (mais il ne calcule alors rien de juste).
Corrige : code_complet/TP_5/TP_pytorch_5c_rotation_pretext_full.py

Aucune etiquette humaine ici. On fabrique nous-memes des etiquettes a partir des images :
chaque image est tournee de 0, 90, 180 ou 270 degres, et le reseau doit deviner de combien.
Pour reussir, il doit comprendre ce qu'est le "haut" d'un objet (un ciel en haut, des pattes en
bas, un visage droit...) : il apprend donc des representations visuelles utiles, gratuitement.

Donnees : N images de STL-10 "unlabeled" (100 000 disponibles, on en lit seulement N) et
AUCUNE de leurs etiquettes. Reseau : ResNet-18 aux poids ALEATOIRES (pas ImageNet !), entree
64 x 64 pour que ca tourne sur CPU.

Sortie : models/tp5_rotnet_encoder.pth (le ResNet-18 sans sa derniere couche), a utiliser dans la
seance suivante (TP_pytorch_5d_ssl_vs_scratch_full.py) pour verifier que ce reseau aide vraiment
quand on n'a que quelques labels.

Usage :
    python TP_pytorch_5c_rotation_pretext_full.py
    python TP_pytorch_5c_rotation_pretext_full.py --n-images 20000 --epochs 15
    python TP_pytorch_5c_rotation_pretext_full.py --quick        # test rapide (2 min)
"""
import argparse
import os
import sys
from time import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import Adam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, 'code_tp', 'utils'))
import tp5_common as common  # noqa: E402

# ------------------------------
# parametres du TP
cfg = {
    'n_images': 10000,     # images STL-10 non etiquetees utilisees pour le pretexte
    'n_val': 1000,         # images mises de cote pour mesurer l'accuracy du pretexte (jamais apprises)
    'image_size': 64,      # cote des images donnees au reseau
    'epochs': 10,
    'batch_size': 64,      # 64 images -> 256 exemples (chaque image est vue sous 4 rotations)
    'lr': 1e-3,
    'seed': 0,
}


def parse_args():
    parser = argparse.ArgumentParser(description="TP5 C : pretexte de rotation (auto-supervise)")
    parser.add_argument('--n-images', type=int, default=cfg['n_images'])
    parser.add_argument('--epochs', type=int, default=cfg['epochs'])
    parser.add_argument('--quick', action='store_true', help="2000 images, 3 epochs : pour tester que tout marche")
    return parser.parse_args()


def make_rotations(images):
    """Fabrique les etiquettes gratuites : chaque image sous ses 4 rotations (0, 90, 180, 270 degres).

    images : (B, 3, H, W)  ->  (4 B, 3, H, W) et angles (4 B,) dans {0, 1, 2, 3} (= angle / 90)."""
    # TODO 1 : empiler (torch.cat) les 4 versions du batch tournees de k * 90 degres, k = 0..3
    #          (torch.rot90(images, k, dims=(2, 3))), et fabriquer les etiquettes correspondantes :
    #          B fois 0, puis B fois 1, B fois 2, B fois 3 (torch.arange(4).repeat_interleave(B)).
    return images, torch.zeros(images.shape[0], dtype=torch.long)   # <- a remplacer : aucune rotation


def augment(batch_uint8, generator):
    """Retournement horizontal + petit decalage aleatoire (evite que le reseau apprenne des bords precis)."""
    b, _, h, w = batch_uint8.shape
    flip = torch.rand(b, generator=generator) < 0.5
    batch = torch.where(flip.view(-1, 1, 1, 1), batch_uint8.flip(3), batch_uint8)
    padded = nn.functional.pad(batch, (4, 4, 4, 4), mode='replicate')
    dy, dx = torch.randint(0, 9, (2,), generator=generator).tolist()   # meme decalage pour tout le batch
    return padded[:, :, dy:dy + h, dx:dx + w]


def run_epoch(model, data, loss_fn, batch_size, generator, optimiser=None):
    """Un passage sur `data` (uint8). Avec un optimiseur : entrainement, sinon : evaluation."""
    training = optimiser is not None
    model.train(training)
    order = torch.randperm(len(data), generator=generator) if training else torch.arange(len(data))
    total_loss, correct, n = 0.0, 0, 0
    with torch.enable_grad() if training else torch.no_grad():
        for start in range(0, len(data), batch_size):
            batch = data[order[start:start + batch_size]]
            if training:
                batch = augment(batch, generator)
            x, y = make_rotations(common.normalize(batch))
            output = model(x)
            loss = loss_fn(output, y)
            if training:
                # TODO 2 : les 3 lignes habituelles : remettre les gradients a zero, retropropager la loss,
                #          faire un pas d'optimiseur (comme au TP 2).
                pass
            total_loss += loss.item() * len(y)
            correct += int((output.argmax(dim=1) == y).sum())
            n += len(y)
    return total_loss / n, correct / n


def main():
    args = parse_args()
    cfg.update(n_images=args.n_images, epochs=args.epochs)
    if args.quick:
        cfg.update(n_images=2000, n_val=500, epochs=3)
    common.set_seed(cfg['seed'])
    torch.set_num_threads(min(torch.get_num_threads(), 8))   # evite de saturer une machine partagee

    # donnees : aucune etiquette n'est lue
    print(f"Lecture de {cfg['n_images']} images STL-10 non etiquetees...")
    images = common.stl_unlabeled(cfg['n_images'], cfg['seed'])
    data = common.to_small_uint8(images, cfg['image_size'])
    train_data, val_data = data[:-cfg['n_val']], data[-cfg['n_val']:]
    print(f"Pretexte : {len(train_data)} images d'entrainement, {len(val_data)} de validation "
          f"(x4 rotations chacune), taille {cfg['image_size']} px")

    model = common.make_resnet18(num_classes=4, seed=cfg['seed']).to(common.device)
    optimiser = Adam(model.parameters(), lr=cfg['lr'])
    loss_fn = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(cfg['seed'])

    history, rows = [], []
    start_total = time()
    for epoch in range(cfg['epochs']):
        start = time()
        train_loss, train_acc = run_epoch(model, train_data, loss_fn, cfg['batch_size'], generator, optimiser)
        val_loss, val_acc = run_epoch(model, val_data, loss_fn, cfg['batch_size'], generator)
        history.append((train_loss, train_acc, val_loss, val_acc))
        rows.append([epoch, f"{train_loss:.4f}", f"{train_acc:.4f}", f"{val_loss:.4f}", f"{val_acc:.4f}",
                     f"{time() - start:.1f}"])
        print(f"Epoch {epoch:2d} | loss train {train_loss:.3f} val {val_loss:.3f} | "
              f"accuracy rotation train {train_acc:.3f} val {val_acc:.3f} (hasard : 0.250) | {time() - start:.0f}s")
        # on ecrit le csv a chaque epoch : on peut interrompre sans tout perdre
        common.write_csv(os.path.join(common.runs_dir, 'tp5_rotation', 'metrics.csv'),
                         ['epoch', 'loss_train', 'acc_train', 'loss_val', 'acc_val', 'time_s'], rows)
    print(f"Duree totale : {time() - start_total:.0f} s")

    # encodeur seul : tous les poids sauf la derniere couche (4 angles), qui n'a plus de sens ensuite
    # TODO 3 : ne garder que les poids de l'encodeur : toutes les cles de model.state_dict() SAUF celles
    #          de la derniere couche (qui commencent par 'fc.'), car elle predit 4 angles et non chat / pas chat.
    encoder = {k: v.cpu() for k, v in model.state_dict().items()}
    os.makedirs(common.models_dir, exist_ok=True)
    path = os.path.join(common.models_dir, 'tp5_rotnet_encoder.pth')
    torch.save(encoder, path)
    print(f"Encodeur sauvegarde : {path}")

    # figure : courbes du pretexte
    os.makedirs(common.plots_dir, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    epochs = range(len(history))
    ax1.plot(epochs, [h[0] for h in history], label='train')
    ax1.plot(epochs, [h[2] for h in history], label='validation')
    ax1.set_xlabel('Epoch')
    ax1.set_title('Loss du pretexte (rotation)')
    ax1.legend()
    ax2.plot(epochs, [h[1] for h in history], label='train')
    ax2.plot(epochs, [h[3] for h in history], label='validation')
    ax2.axhline(0.25, color='gray', linestyle=':', label='hasard (4 classes)')
    ax2.set_xlabel('Epoch')
    ax2.set_title("Accuracy de prediction de l'angle")
    ax2.legend()
    fig.savefig(os.path.join(common.plots_dir, 'tp5_rotation_pretext.png'), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
