"""
train_swinunetr.py
======================
Entrainement SwinUNETR (MONAI) sur Dataset001_MultiOrgan, en comparaison a
nnU-Net -- guide §3.3.2 ("Variante Orientee Recherche") et §4.3.2.

Contrairement a nnU-Net (entraine sur Kaggle, faute de VRAM locale
suffisante -- patch 64x160x160 + batch_size=2 depasse les 6.4 Go de la
RTX 4050 locale), SwinUNETR utilise un patch plus modeste (128^3, guide
§4.3.2) qui peut tenir sur GPU local -- a verifier empiriquement avant tout
entrainement complet (voir --smoke-test).

Adaptation au dataset reel : le guide donne `out_channels=5` a titre
d'exemple generique dans sa commande SwinUNETR -- Dataset001_MultiOrgan a
NUM_CLASSES=16 classes (background + 15 organes, voir
nnUNet_raw/Dataset001_MultiOrgan/dataset.json), valeur utilisee ici a la
place.

Usage :
    python train_swinunetr.py --smoke-test        # verifie juste que le
                                                     modele + 1 batch tiennent
                                                     en VRAM (quelques
                                                     secondes, aucun
                                                     entrainement reel)
    python train_swinunetr.py --epochs 50 --val-every 5
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from monai.data import Dataset, DataLoader, list_data_collate
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import SwinUNETR
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    NormalizeIntensityd, RandCropByPosNegLabeld, RandFlipd, RandRotate90d,
    EnsureTyped, Rand3DElasticd, RandAdjustContrastd,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "nnUNet_raw" / "Dataset001_MultiOrgan"
CKPT_DIR = REPO_ROOT / "results" / "swinunetr"

NUM_CLASSES = 16  # background + 15 organes (dataset.json) -- le guide donne 5 a titre d'exemple generique

# PATCH_SIZE : le guide (§4.3.2) specifie 128^3, mais teste empiriquement sur la VRAM
# locale (RTX 4050, 6.4 Go) : a 128^3 + feature_size=48 (valeur du guide),
# le modele depasse la VRAM dediee (9.06 Go mesures) et bascule sur la memoire partagee
# Windows (tres lente -- 95s pour UN SEUL pas forward+backward, impraticable pour un
# entrainement reel). Reduit a 96^3 (feature_size=48 du guide CONSERVE -- c'est le patch
# qui est reduit, pas la capacite du modele) + precision mixte (autocast) : 2.87 Go pic,
# 3.4s/pas -- confortablement dans le budget, verifie empiriquement (voir smoke_test()).
PATCH_SIZE = (96, 96, 96)
USE_AMP = True
CACHE_DIR = REPO_ROOT / "results" / "swinunetr_cache"


def build_datalist(raw_dir: Path = RAW_DIR) -> list:
    images = sorted((raw_dir / "imagesTr").glob("*_0000.nii.gz"))
    data = []
    for img in images:
        case_id = img.name[: -len("_0000.nii.gz")]
        label = raw_dir / "labelsTr" / f"{case_id}.nii.gz"
        if label.is_file():
            data.append({"image": str(img), "label": str(label), "case_id": case_id})
    return data


def split_train_val(data: list, val_fraction: float = 0.2):
    """Split simple et reproductible (pas encore aligne sur splits_final.json de
    nnU-Net -- a faire des que ce fichier existe sur Kaggle, pour des cas de
    validation strictement identiques entre nnU-Net et SwinUNETR, condition
    necessaire a une comparaison Exp.1 rigoureuse, guide §3.4)."""
    n_val = max(1, int(len(data) * val_fraction))
    return data[n_val:], data[:n_val]


class SimpleCachedDataset(torch.utils.data.Dataset):
    """Remplace monai.data.PersistentDataset : ce dernier ecrit son cache via
    tempfile.TemporaryDirectory() + renommage, ce qui s'est revele PEU FIABLE sous Windows --
    un meme cas (meme hash de fichier) a declenche a repetition un RuntimeError lors de
    l'ecriture puis un blocage (process vivant mais plus aucune progression, checkpoint fige
    pendant 20+ min) lors d'une nouvelle tentative, probablement un verrou de fichier
    (antivirus ou OS) sur le repertoire temporaire laisse par l'echec precedent. Cette version
    ecrit directement le fichier cache (nomme par case_id, pas par hash -- plus simple a
    deboguer), sans tempfile ni renommage : moins "atomique" en theorie, mais suffisant pour
    un usage mono-machine, mono-process, et SANS la panne Windows observee."""

    def __init__(self, data: list, transform, cache_dir: Path):
        self.data = data
        self.transform = transform
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        cache_path = self.cache_dir / f"{item['case_id']}.pt"
        if cache_path.is_file():
            return torch.load(cache_path, weights_only=False)
        result = self.transform(item)
        torch.save(result, cache_path)
        return result


def build_deterministic_transforms() -> Compose:
    """Partie COUTEUSE et IDENTIQUE a chaque epoque (chargement NIfTI, reorientation,
    resampling 1mm isotrope) -- mesuree empiriquement a ~16-34s/cas, bien
    plus lente que le pas GPU lui-meme (~3.4s). Isolee ici pour etre mise en cache sur
    disque une seule fois via PersistentDataset (voir train()), au lieu d'etre refaite a
    chaque epoque pour chaque cas -- optimisation standard MONAI, necessaire vu le volume
    d'entrainement vise (potentiellement des dizaines d'epoques)."""
    keys = ["image", "label"]
    return Compose([
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=keys, pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        # float16 (image) + uint8 (label, 16 classes tiennent sur 1 octet) : le cache en
        # float32/float32 par defaut consommait 99 Go pour une fraction seulement des 212
        # cas (disque sature a 100%, seulement 4.2 Go libres -- cause reelle des blocages
        # precedents, pas un verrou Windows comme suppose initialement). Reduit la taille du
        # cache d'un facteur ~2.7x, pour un cout de precision negligeable (l'entrainement
        # utilise deja l'autocast float16, voir USE_AMP).
        EnsureTyped(keys=["image"], dtype=torch.float16),
        EnsureTyped(keys=["label"], dtype=torch.uint8),
    ])


def build_random_transforms(train: bool) -> Compose:
    """Partie RAPIDE et DIFFERENTE a chaque epoque (crop aleatoire, flips, rotations) --
    appliquee sur le resultat deja mis en cache de build_deterministic_transforms()."""
    keys = ["image", "label"]
    steps = []
    if train:
        steps += [
            RandCropByPosNegLabeld(keys=keys, label_key="label", spatial_size=PATCH_SIZE,
                                    pos=1, neg=1, num_samples=1, image_key="image"),
            RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
            RandRotate90d(keys=keys, prob=0.5, max_k=3),
            # Le guide S3.3.2 demande elastic deformation + gamma correction.
            # Mixup NON
            # ajoute : necessite >=2 echantillons par batch pour melanger deux cas, or
            # batch_size=1 est une contrainte VRAM dure (RTX 4050 6 Go) -- documente
            # comme limite assumee plutot que simule artificiellement.
            Rand3DElasticd(keys=keys, sigma_range=(5, 7), magnitude_range=(50, 150),
                            prob=0.2, mode=("bilinear", "nearest")),
            RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.7, 1.5)),
        ]
    else:
        # pas de crop aleatoire en validation -- sliding_window_inference gere le volume complet
        pass
    steps += [EnsureTyped(keys=keys)]
    return Compose(steps)


def build_transforms(train: bool) -> Compose:
    """Pipeline complet (deterministe + aleatoire), SANS cache -- utilise uniquement par
    smoke_test() pour un test ponctuel rapide. train() utilise la version mise en cache
    (build_deterministic_transforms + build_random_transforms separement)."""
    det = build_deterministic_transforms()
    rnd = build_random_transforms(train)
    return Compose(list(det.transforms) + list(rnd.transforms))


def build_model(device: torch.device) -> SwinUNETR:
    # NOTE : la signature SwinUNETR de MONAI 1.6.0 n'accepte plus
    # `img_size` (version utilisee par le guide, plus ancienne) -- l'architecture est
    # desormais entierement convolutive/dynamique, la taille d'entree est determinee
    # au moment du forward (doit juste etre divisible par les facteurs de downsampling).
    # use_checkpoint=True (gradient checkpointing) : reduit la VRAM au prix d'un
    # entrainement plus lent -- necessaire vu le budget serre (6.4 Go, RTX 4050 locale).
    return SwinUNETR(in_channels=1, out_channels=NUM_CLASSES, feature_size=48,
                      use_checkpoint=True).to(device)


def load_pretrained_backbone(model: SwinUNETR, checkpoint_path: Path) -> None:
    """Charge l'encodeur Swin + le decodeur CNN depuis un modele SwinUNETR deja
    entraine (officiel MONAI, BTCV, feature_size=48) --
    SAUF la couche de sortie finale ('out.*'), qui depend du nombre de classes
    (14 pour BTCV officiel vs 16 ici) et serait donc incompatible en forme.
    Equivalent pour SwinUNETR de ce que nnU-Net fait nativement avec
    -pretrained_weights (skip des seg_layers)."""
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_dict = model.state_dict()
    transferred, skipped = 0, []
    filtered = {}
    for k, v in raw.items():
        if k.startswith("out."):
            continue
        if k not in model_dict:
            skipped.append(k)
            continue
        if model_dict[k].shape != v.shape:
            skipped.append(f"{k} (forme {v.shape} != {model_dict[k].shape})")
            continue
        filtered[k] = v
        transferred += 1
    model_dict.update(filtered)
    model.load_state_dict(model_dict)
    print(f"Backbone pre-entraine charge : {transferred} tenseurs transferes, "
          f"{len(skipped)} ignores (couche de sortie + incompatibilites).")
    if skipped:
        print("  Ignores :", skipped[:5], "..." if len(skipped) > 5 else "")


def load_ssl_pretrained_backbone(model: SwinUNETR, checkpoint_path: Path) -> None:
    """Charge l'encodeur Swin UNIQUEMENT depuis le checkpoint SSL officiel MONAI
    (model_swinvit.pt, papier Tang et al. CVPR 2022 -- Project-MONAI/
    MONAI-extra-test-data, release 0.8.1) -- c'est le pre-entrainement
    auto-supervise (reconstruction d'images masquees, contrastif) demande par
    le guide S3.3.2, different du checkpoint supervise BTCV (load_pretrained_backbone,
    qui transfere encodeur+decodeur). Ce checkpoint SSL ne
    contient QUE l'encodeur (pretextes de reconstruction/rotation/contrastif,
    pas de decodeur de segmentation) -- verifie empiriquement : 134 tenseurs,
    prefixe 'module.' (DistributedDataParallel), dont 'rotation_head.*' /
    'contrastive_head.*' / 'convTrans3d.*' (tetes de pretexte SSL, ignorees
    ici) + le reste correspondant exactement a swinViT.* de notre modele."""
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = raw["state_dict"] if "state_dict" in raw else raw
    model_dict = model.state_dict()
    transferred, skipped = 0, []
    filtered = {}
    for k, v in state_dict.items():
        if not k.startswith("module."):
            skipped.append(k)
            continue
        new_key = "swinViT." + k[len("module."):]
        if new_key not in model_dict:
            skipped.append(k)  # tetes de pretexte SSL (rotation/contrastif/convTrans3d)
            continue
        if model_dict[new_key].shape != v.shape:
            skipped.append(f"{k} (forme {v.shape} != {model_dict[new_key].shape})")
            continue
        filtered[new_key] = v
        transferred += 1
    model_dict.update(filtered)
    model.load_state_dict(model_dict)
    print(f"Backbone SSL (encodeur seul) charge : {transferred} tenseurs transferes, "
          f"{len(skipped)} ignores (tetes de pretexte SSL + incompatibilites) -- "
          f"decodeur CNN reste initialise aleatoirement (pas fourni par ce checkpoint).",
          flush=True)
    if skipped:
        print("  Ignores :", skipped[:5], "..." if len(skipped) > 5 else "", flush=True)


def smoke_test(device: torch.device):
    """Verifie que le modele + un batch tiennent en memoire GPU, sans entrainement
    reel -- a executer AVANT tout engagement sur un entrainement complet (plusieurs
    heures), surtout sur une VRAM locale limitee (6.4 Go, RTX 4050)."""
    print(f"Device : {device}")
    if device.type == "cuda":
        print(torch.cuda.get_device_name(0), "-",
              round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "Go VRAM")
        torch.cuda.reset_peak_memory_stats()

    data = build_datalist()
    print(f"{len(data)} cas trouves sous {RAW_DIR}")
    if not data:
        print("ERREUR : aucun cas trouve -- verifier RAW_DIR.")
        return

    ds = Dataset(data=data[:1], transform=build_transforms(train=True))
    loader = DataLoader(ds, batch_size=1, num_workers=0, collate_fn=list_data_collate)

    model = build_model(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    t0 = time.time()
    batch = next(iter(loader))
    images = batch["image"].to(device)
    labels = batch["label"].to(device)
    print("Shapes -- image :", tuple(images.shape), "label :", tuple(labels.shape))

    model.train()
    optimizer.zero_grad()
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP and device.type == "cuda")
    with torch.autocast(device_type=device.type, dtype=torch.float16,
                         enabled=USE_AMP and device.type == "cuda"):
        outputs = model(images)
        loss = loss_fn(outputs, labels)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    elapsed = time.time() - t0

    print(f"Forward+backward OK -- loss={loss.item():.4f} -- {elapsed:.1f}s")
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Pic VRAM utilise : {peak:.2f} Go / {total:.1f} Go disponibles "
              f"({'OK, tient en memoire' if peak < total * 0.9 else 'ATTENTION : proche de la limite'})")
    print("Smoke test reussi -- le pipeline (donnees + modele + 1 pas d'entrainement) est fonctionnel.")


def _dice_sans_onehot(pred_labels: torch.Tensor, true_labels: torch.Tensor, num_classes: int) -> float:
    """Dice moyen (classes 1..num_classes-1, fond exclu) calcule via des masques booleens
    PAR CLASSE, sans jamais materialiser de tenseur one-hot complet.

    NOTE : une version precedente utilisait AsDiscrete(to_onehot=...) +
    DiceMetric -- sur un volume de validation a pleine resolution (potentiellement
    300x400x400+), le one-hot a 16 canaux en float32 demande plusieurs Go d'un coup
    (5.48 Go mesures empiriquement) et depasse la RAM disponible (CPU, pas GPU cette
    fois -- DefaultCPUAllocator), meme apres avoir deja deplace le calcul du GPU vers le
    CPU pour la raison inverse (VRAM). Cette version n'alloue jamais rien de plus grand
    que le volume original (masques booleens, meme taille, 1 octet/voxel) -- environ 16x
    moins de memoire que l'approche one-hot, pour un resultat mathematiquement identique."""
    dices = []
    for c in range(1, num_classes):
        pred_c = pred_labels == c
        true_c = true_labels == c
        union = pred_c.sum().item() + true_c.sum().item()
        if union == 0:
            continue  # classe absente du volume ET non predite -- ne compte pas dans la moyenne
        intersection = (pred_c & true_c).sum().item()
        dices.append(2.0 * intersection / union)
    return sum(dices) / len(dices) if dices else 0.0


def validate(model, val_loader, device, roi_size=PATCH_SIZE):
    """L'inference (sliding_window_inference) reste sur GPU ; le post-traitement (argmax +
    Dice par classe, voir _dice_sans_onehot) se fait sur CPU, sans one-hot complet -- voir
    docstring de _dice_sans_onehot pour la raison (deux OOM differents rencontres : VRAM
    GPU d'abord, puis RAM CPU avec l'approche one-hot standard de MONAI)."""
    model.eval()
    dices = []
    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            labels = batch["label"]
            # autocast necessaire ici aussi : les images mises en cache sont en float16
            # (voir build_deterministic_transforms) alors que les poids du modele sont en
            # float32 -- sans autocast, conv3d refuse le melange de types (RuntimeError).
            # device=cpu : sliding_window_inference RECONSTRUIT par defaut le
            # volume de sortie complet (16 canaux, taille originale potentiellement
            # 300x400x400+) SUR LE GPU avant de le renvoyer -- CUDA OutOfMemoryError
            # confirme empiriquement (7.67 Go demandes sur 6 Go). Chaque fenetre glissante
            # reste calculee sur GPU (rapide), seule l'ACCUMULATION du resultat final est
            # deplacee sur CPU.
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                 enabled=USE_AMP and device.type == "cuda"):
                outputs = sliding_window_inference(images, roi_size, sw_batch_size=1, predictor=model,
                                                     device=torch.device("cpu"))
            pred_labels = outputs.argmax(dim=1).cpu()  # (1, D, H, W), pas de one-hot
            true_labels = labels[:, 0]  # retire le canal (1, D, H, W) -- deja des indices de classe
            dices.append(_dice_sans_onehot(pred_labels, true_labels, NUM_CLASSES))
            del images, outputs, pred_labels
            torch.cuda.empty_cache()
    return sum(dices) / len(dices) if dices else 0.0


def train(epochs: int, val_every: int, device: torch.device,
          ckpt_dir: Path = CKPT_DIR, pretrained_backbone: Path = None,
          ssl_backbone: Path = None, mixup: bool = False, grad_accum_steps: int = 1):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    data = build_datalist()
    train_files, val_files = split_train_val(data)
    print(f"{len(train_files)} cas entrainement, {len(val_files)} cas validation.")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    det_transforms = build_deterministic_transforms()
    train_cached = SimpleCachedDataset(data=train_files, transform=det_transforms,
                                        cache_dir=CACHE_DIR / "train")
    val_cached = SimpleCachedDataset(data=val_files, transform=det_transforms,
                                      cache_dir=CACHE_DIR / "val")
    train_ds = Dataset(data=train_cached, transform=build_random_transforms(train=True))
    val_ds = Dataset(data=val_cached, transform=build_random_transforms(train=False))
    # num_workers=1 (pas plus) : num_workers=4 a cause un RuntimeError CPU OOM
    # (~2.6 Go demandes d'un coup par Spacingd/affine_grid_generator) --
    # charger/resampler plusieurs volumes CT 3D complets EN PARALLELE sature la RAM (15.7 Go
    # ici), meme avec un nombre de workers modeste. Lecon identique appliquee : un seul
    # worker, sequentiel pour le chargement (le GPU, lui, reste bien en dessous de sa
    # limite -- voir smoke_test()).
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=1,
                               collate_fn=list_data_collate, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=1, collate_fn=list_data_collate)

    model = build_model(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    initial_lr = 1e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP and device.type == "cuda")

    ckpt_path = ckpt_dir / "checkpoint_latest.pth"
    best_path = ckpt_dir / "checkpoint_best.pth"
    start_epoch = 0
    best_dice = -1.0
    if ckpt_path.is_file():
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"] + 1
        best_dice = state.get("best_dice", -1.0)
        print(f"Checkpoint repris -- epoque {start_epoch}, meilleur Dice jusqu'ici {best_dice:.4f}", flush=True)
    elif pretrained_backbone is not None:
        # Chargement UNIQUEMENT au tout premier demarrage (pas de checkpoint_latest.pth
        # encore) -- voir load_pretrained_backbone().
        load_pretrained_backbone(model, pretrained_backbone)
    elif ssl_backbone is not None:
        # Alternative au checkpoint supervise BTCV : le vrai pre-entrainement SSL
        # du guide S3.3.2 (voir load_ssl_pretrained_backbone()).
        load_ssl_pretrained_backbone(model, ssl_backbone)

    for epoch in range(start_epoch, epochs):
        # Decroissance polynomiale du learning rate (meme formule que nnU-Net :
        # lr = lr_initial * (1 - epoch/epochs)^0.9) -- un LR fixe a 1e-4 tout au long de
        # l'entrainement et causait des oscillations du Dice de validation en
        # fin d'entrainement (le modele ne pouvait pas affiner finement). Calcul
        # pur fonction de (epoch, epochs) -- pas d'etat de scheduler a restaurer,
        # donc une reprise depuis checkpoint_latest.pth retombe exactement sur la
        # bonne valeur sans discontinuite.
        current_lr = initial_lr * (1 - epoch / epochs) ** 0.9
        for g in optimizer.param_groups:
            g["lr"] = current_lr

        model.train()
        t0 = time.time()
        epoch_loss = 0.0
        n_steps = 0
        optimizer.zero_grad()
        accum_counter = 0
        train_iter = iter(train_loader)
        n_remaining = len(train_loader)
        while n_remaining > 0:
            batch1 = next(train_iter)
            n_remaining -= 1
            images = batch1["image"].to(device)
            labels1 = batch1["label"].to(device).long()  # one_hot interne a DiceCELoss exige int64

            # Mixup (guide S3.3.2) -- non implementable avec un batch litteral >1
            # (contrainte VRAM) : on melange plutot DEUX echantillons
            # batch_size=1 consecutifs directement (lambda*img1 + (1-lambda)*img2,
            # loss = lambda*L(out,y1) + (1-lambda)*L(out,y2)), mathematiquement
            # equivalent au mixup standard, sans augmenter la taille du tenseur
            # d'entree -- donc sans cout VRAM supplementaire.
            do_mix = mixup and n_remaining > 0 and np.random.rand() < 0.5
            if do_mix:
                batch2 = next(train_iter)
                n_remaining -= 1
                images2 = batch2["image"].to(device)
                labels2 = batch2["label"].to(device).long()
                lam = float(np.random.beta(0.2, 0.2))
                images = lam * images + (1 - lam) * images2

            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                 enabled=USE_AMP and device.type == "cuda"):
                outputs = model(images)
                if do_mix:
                    loss = lam * loss_fn(outputs, labels1) + (1 - lam) * loss_fn(outputs, labels2)
                else:
                    loss = loss_fn(outputs, labels1)

            # Accumulation de gradient (simule un batch effectif de grad_accum_steps
            # sans cout VRAM supplementaire -- chaque passage avant reste a batch
            # physique 1) : la loss est divisee par grad_accum_steps pour que la
            # moyenne des gradients accumules equivaille a une vraie moyenne de
            # batch, puis optimizer.step() n'est appele qu'une fois sur
            # grad_accum_steps pas.
            scaler.scale(loss / grad_accum_steps).backward()
            accum_counter += 1
            if accum_counter % grad_accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            epoch_loss += loss.item()
            n_steps += 1
        if accum_counter % grad_accum_steps != 0:
            # derniers gradients accumules de l'epoque, pas encore appliques
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        epoch_loss /= max(1, n_steps)
        # flush=True sur tous les print() de cette boucle : stdout redirige
        # vers un fichier (pas un terminal) est bufferise plus agressivement
        # par Python, ce qui peut faire croire a un blocage alors que
        # l'entrainement progresse normalement (seul l'AFFICHAGE est gele,
        # pas le calcul).
        print(f"[Epoque {epoch + 1}/{epochs}] loss={epoch_loss:.4f} lr={current_lr:.6f} -- "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "best_dice": best_dice}, ckpt_path)

        if (epoch + 1) % val_every == 0 or epoch == epochs - 1:
            # try/except ajoute suite a 2 crashs GPU distincts (OOM puis
            # CUDNN_STATUS_EXECUTION_FAILED) survenus tous les deux DANS
            # sliding_window_inference pendant validate(), jamais pendant
            # l'entrainement -- carte 6 Go VRAM sous-dimensionnee pour cette
            # operation precise. Le checkpoint epoque courante est deja
            # sauvegarde (ligne au-dessus) donc rien n'est perdu si la
            # validation echoue : on vide le cache CUDA et on continue
            # l'entrainement plutot que de tout arreter pour une erreur
            # transitoire au niveau de la validation seule.
            try:
                dice = validate(model, val_loader, device)
                print(f"  Dice validation : {dice:.4f}", flush=True)
                if dice > best_dice:
                    best_dice = dice
                    torch.save({"model": model.state_dict(), "epoch": epoch, "dice": dice}, best_path)
                    print(f"  Nouveau meilleur modele sauvegarde ({best_path})", flush=True)
            except RuntimeError as e:
                print(f"  Validation echouee (erreur GPU transitoire, entrainement non affecte) : {e}",
                      flush=True)
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true",
                         help="Verifie juste que le pipeline tient en VRAM (quelques secondes), sans entrainer.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--ckpt-dir", type=str, default=None,
                         help="Dossier de checkpoints (defaut : results/swinunetr). "
                              "Utiliser un dossier distinct pour un run separe "
                              "(ex. depuis un backbone pre-entraine).")
    parser.add_argument("--pretrained-backbone", type=str, default=None,
                         help="Chemin vers un checkpoint SwinUNETR complet (encodeur+"
                              "decodeur) a charger au tout premier demarrage -- ignore "
                              "si --ckpt-dir contient deja un checkpoint_latest.pth "
                              "(reprise normale). Voir load_pretrained_backbone().")
    parser.add_argument("--ssl-backbone", type=str, default=None,
                         help="Alternative a --pretrained-backbone : checkpoint SSL officiel "
                              "MONAI (model_swinvit.pt, encodeur seul, pre-entrainement par "
                              "reconstruction/rotation/contrastif -- guide S3.3.2). Voir "
                              "load_ssl_pretrained_backbone(). Ignore un si l'autre est donne.")
    parser.add_argument("--mixup", action="store_true",
                         help="Mixup entre 2 echantillons consecutifs (batch_size reste 1, "
                              "aucun cout VRAM supplementaire) -- tentative d'implementer "
                              "l'augmentation du guide S3.3.2 non faisable avec un batch litteral.")
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                         help="Accumulation de gradient (defaut 1 = comportement actuel). "
                              "Simule un batch effectif plus grand sans cout VRAM.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.smoke_test:
        smoke_test(device)
    else:
        ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else CKPT_DIR
        pretrained = Path(args.pretrained_backbone) if args.pretrained_backbone else None
        ssl_backbone = Path(args.ssl_backbone) if args.ssl_backbone else None
        train(args.epochs, args.val_every, device, ckpt_dir=ckpt_dir, pretrained_backbone=pretrained,
              ssl_backbone=ssl_backbone, mixup=args.mixup, grad_accum_steps=args.grad_accum_steps)


if __name__ == "__main__":
    main()
