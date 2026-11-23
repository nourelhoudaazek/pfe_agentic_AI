"""
train_nnunet_local.py
======================
Entrainement local de nnU-Net (Dataset001_MultiOrgan, fold au choix,
nnUNetTrainer_250epochs, 3d_fullres) sur le GPU local (RTX 4050, 6 Go VRAM).

Reprend automatiquement depuis checkpoint_latest.pth si present dans
nnUNet_results (continue_training=True). Compatible avec les checkpoints
deja produits sur Kaggle (meme trainer/plans/dataset) pour le fold 0.

Necessite les variables d'environnement nnUNet_raw, nnUNet_preprocessed,
nnUNet_results pointant vers les dossiers locaux du projet.

Usage :
    python train_nnunet_local.py [fold]   (fold par defaut : 0)
"""

import os
import sys
import time
import torch
import torch.backends.cudnn as cudnn
from nnunetv2.run.run_training import get_trainer_from_args, maybe_load_checkpoint


def main():
    fold = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    print("CUDA disponible :", torch.cuda.is_available())
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0), "-",
              round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "Go VRAM")
    print(f"Fold : {fold}")

    results_dir = os.path.join(
        os.environ["nnUNet_results"], "Dataset001_MultiOrgan",
        "nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres", f"fold_{fold}",
    )
    has_checkpoint = os.path.isfile(os.path.join(results_dir, "checkpoint_final.pth")) or \
        os.path.isfile(os.path.join(results_dir, "checkpoint_latest.pth"))

    trainer = get_trainer_from_args(
        "1", "3d_fullres", fold, "nnUNetTrainer_250epochs", "nnUNetPlans",
        continue_training=has_checkpoint, device=torch.device("cuda"),
    )
    maybe_load_checkpoint(trainer, has_checkpoint, False, None)

    if torch.cuda.is_available():
        cudnn.deterministic = False
        cudnn.benchmark = True

    start_epoch = trainer.current_epoch
    print(f"Epoque de depart : {start_epoch} / {trainer.num_epochs}")

    t0 = time.time()
    trainer.run_training()
    elapsed = time.time() - t0
    n_done = trainer.current_epoch - start_epoch
    print(f"Entrainement termine -- {n_done} epoque(s) executee(s) "
          f"({start_epoch} -> {trainer.current_epoch}) en {elapsed / 60:.1f} min "
          f"({elapsed / max(n_done, 1) / 60:.2f} min/epoque).")
    if torch.cuda.is_available():
        print("VRAM max utilisee :", round(torch.cuda.max_memory_allocated() / 1e9, 2), "Go")


if __name__ == "__main__":
    main()
