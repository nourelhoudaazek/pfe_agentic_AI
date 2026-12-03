"""
evaluation.py
==============
Module d'evaluation generique (guide, Mois 4, chapitre 7.1 -- livrable
evaluation.py) : calcule Dice, HD95 (distance de Hausdorff au 95e
percentile) et ASD (distance de surface moyenne, symetrique) entre un
dossier de masques predits et un dossier de masques de reference,
classe par classe. Independant du modele (nnU-Net, SwinUNETR, agent) --
utilise par les rapports de comparaison agent-vs-statique et par la
validation multi-fold.

S'appuie sur monai.metrics (DiceMetric / HausdorffDistanceMetric /
SurfaceDistanceMetric), qui gerent correctement l'espacement physique
(mm) des voxels via l'affine NIfTI -- indispensable pour que HD95/ASD
soient comparables a la litterature (sinon on obtient des distances en
"voxels", pas en mm).

Usage (CLI) :
    python evaluation.py --pred-dir .../validation --gt-dir .../labelsTr \\
        --classes 1:rein,2:tumeur --output metrics.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
import pandas as pd
import torch
from monai.metrics import DiceMetric, HausdorffDistanceMetric, SurfaceDistanceMetric


def _one_hot_single(mask: np.ndarray, c: int) -> torch.Tensor:
    """(X,Y,Z) int -> (1, 1, X,Y,Z) float, UNE SEULE classe a la fois.

    Une version precedente empilait les N classes en
    un seul tenseur (1, N, X,Y,Z) -- sur un dataset a 15 classes (multi-organe,
    Dataset001), un volume CT a pleine resolution (ex. 512x512x317) demande
    alors ~4.6 Go d'un coup (N x volume x 4 octets, float32), ce qui a cause
    un crash memoire repete (numpy._core._exceptions._ArrayMemoryError) MEME
    en executant evaluation.py seul (aucune autre tache en parallele). Cette
    version ne construit jamais plus qu'UN SEUL canal a la fois (~300 Mo pour
    le meme volume) -- ~15x moins de memoire de pic, peu importe le nombre de
    classes evaluees."""
    layer = (mask == c).astype(np.float32)
    return torch.from_numpy(layer).unsqueeze(0).unsqueeze(0)


def compute_case_metrics(pred_path: Path, gt_path: Path, class_ids: list[int],
                          class_names: dict[int, str] | None = None) -> dict:
    """Calcule Dice/HD95/ASD pour un cas, une classe a la fois (voir
    _one_hot_single -- evite de materialiser toutes les classes en memoire
    simultanement). Retourne un dict plat {"<nom_classe>_Dice": ..., ...}."""
    class_names = class_names or {c: str(c) for c in class_ids}

    pred_nii = nib.load(str(pred_path))
    gt_nii = nib.load(str(gt_path))
    pred = np.asarray(pred_nii.dataobj).astype(np.int16)
    gt = np.asarray(gt_nii.dataobj).astype(np.int16)
    # Norme de chaque colonne de l'affine (pas np.diag) : donne le vrai
    # espacement physique par axe voxel meme si l'affine n'est pas purement
    # diagonale (permutation/rotation d'axes) -- identique a np.diag pour une
    # affine diagonale (verifie sur 30 cas reels Dataset001/002, 0 ecart),
    # mais correct aussi dans le cas general. Coherent avec le meme correctif
    # applique a feature_extraction.py.
    spacing = [float(np.linalg.norm(gt_nii.affine[:3, i])) for i in range(3)]

    dice_metric = DiceMetric(include_background=True, reduction="none")
    hd95_metric = HausdorffDistanceMetric(include_background=True, percentile=95, reduction="none")
    asd_metric = SurfaceDistanceMetric(include_background=True, symmetric=True, reduction="none")

    row = {}
    for c in class_ids:
        pred_oh = _one_hot_single(pred, c)
        gt_oh = _one_hot_single(gt, c)

        name = class_names[c]
        row[f"{name}_Dice"] = float(dice_metric(pred_oh, gt_oh)[0, 0])
        row[f"{name}_HD95_mm"] = float(hd95_metric(pred_oh, gt_oh, spacing=spacing)[0, 0])
        row[f"{name}_ASD_mm"] = float(asd_metric(pred_oh, gt_oh, spacing=spacing)[0, 0])
        # reset() : les objets metric MONAI accumulent un buffer interne a
        # chaque appel (pour un .aggregate() final qu'on n'utilise pas ici) --
        # sans reset, ce buffer grossirait sans fin sur toute l'evaluation
        # (tous cas x toutes classes).
        dice_metric.reset(); hd95_metric.reset(); asd_metric.reset()
        del pred_oh, gt_oh
    return row


def evaluate_folder(pred_dir: Path, gt_dir: Path, class_ids: list[int],
                     class_names: dict[int, str] | None = None,
                     pattern: str = "*.nii.gz") -> pd.DataFrame:
    """Evalue tous les cas presents a la fois dans pred_dir et gt_dir (match
    par nom de fichier). Retourne un DataFrame (1 ligne/cas)."""
    rows = []
    for pred_path in sorted(pred_dir.glob(pattern)):
        if pred_path.name == "summary.json":
            continue
        gt_path = gt_dir / pred_path.name
        if not gt_path.exists():
            continue
        row = compute_case_metrics(pred_path, gt_path, class_ids, class_names)
        row["case_id"] = pred_path.stem.replace(".nii", "")
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Moyenne + ecart-type par metrique, sur les cas valides (exclut les
    NaN/inf que peut produire HD95/ASD quand une classe est absente des 2
    volumes -- cas sans organe segmente, ni predit ni reel)."""
    numeric = df.drop(columns=["case_id"]).replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame({"mean": numeric.mean(skipna=True), "std": numeric.std(skipna=True),
                          "n_valid": numeric.notna().sum()})


def main():
    parser = argparse.ArgumentParser(description="Evaluation Dice/HD95/ASD generique")
    parser.add_argument("--pred-dir", type=str, required=True)
    parser.add_argument("--gt-dir", type=str, required=True)
    parser.add_argument("--classes", type=str, required=True,
                         help="ex: 1:rein,2:tumeur")
    parser.add_argument("--output", type=str, default=None, help="CSV par-cas")
    args = parser.parse_args()

    class_ids, class_names = [], {}
    for item in args.classes.split(","):
        cid, name = item.split(":")
        class_ids.append(int(cid))
        class_names[int(cid)] = name

    df = evaluate_folder(Path(args.pred_dir), Path(args.gt_dir), class_ids, class_names)
    print(f"{len(df)} cas evalues.\n")
    summary = summarize(df)
    print(summary.to_string())

    if args.output:
        df.to_csv(args.output, index=False)
        print(f"\nDetail par cas -> {args.output}")


if __name__ == "__main__":
    main()
