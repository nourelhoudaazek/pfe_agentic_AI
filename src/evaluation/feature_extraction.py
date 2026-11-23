"""
feature_extraction.py
======================
Extraction de descripteurs cliniques a partir d'un masque de segmentation
(guide, Mois 5, chapitre 7.1 -- livrable feature_extraction.py) : volume
(mL) et centroide (mm, repere physique via l'affine NIfTI) par classe,
plus un ratio tumeur/rein clinique (charge tumorale relative).

Usage :
    from feature_extraction import extract_features
    features = extract_features(mask, affine, class_ids=[1, 2],
                                 class_names={1: "rein", 2: "tumeur"})

    python feature_extraction.py --input-dir <dossier_masques> \\
        --classes 1:rein,2:tumeur --output features.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
import pandas as pd


def extract_features(mask: np.ndarray, affine: np.ndarray, class_ids: list[int],
                      class_names: dict[int, str] | None = None) -> dict:
    class_names = class_names or {c: str(c) for c in class_ids}
    voxel_volume_mm3 = abs(np.linalg.det(affine[:3, :3]))

    row = {}
    volumes_ml = {}
    for c in class_ids:
        binary = mask == c
        n_voxels = int(binary.sum())
        volume_ml = n_voxels * voxel_volume_mm3 / 1000.0
        volumes_ml[c] = volume_ml
        name = class_names[c]
        row[f"{name}_volume_ml"] = volume_ml

        if n_voxels > 0:
            coords_vox = np.argwhere(binary)
            centroid_vox = coords_vox.mean(axis=0)
            centroid_mm = nib.affines.apply_affine(affine, centroid_vox)
            row[f"{name}_centroide_x_mm"] = float(centroid_mm[0])
            row[f"{name}_centroide_y_mm"] = float(centroid_mm[1])
            row[f"{name}_centroide_z_mm"] = float(centroid_mm[2])
        else:
            row[f"{name}_centroide_x_mm"] = np.nan
            row[f"{name}_centroide_y_mm"] = np.nan
            row[f"{name}_centroide_z_mm"] = np.nan

    # Charge tumorale relative -- descripteur clinique derive (pas directement
    # dans le guide, mais utile pour la validation Bland-Altman : un ratio est
    # plus stable qu'un volume absolu face aux variations de taille patient).
    if 1 in volumes_ml and 2 in volumes_ml and volumes_ml[1] > 0:
        row["ratio_tumeur_rein"] = volumes_ml[2] / volumes_ml[1]
    else:
        row["ratio_tumeur_rein"] = np.nan

    return row


def extract_features_folder(input_dir: Path, class_ids: list[int],
                             class_names: dict[int, str] | None = None,
                             pattern: str = "*.nii.gz") -> pd.DataFrame:
    rows = []
    for path in sorted(input_dir.glob(pattern)):
        if path.name == "summary.json":
            continue
        nii = nib.load(str(path))
        mask = np.asarray(nii.dataobj).astype(np.int16)
        row = extract_features(mask, nii.affine, class_ids, class_names)
        row["case_id"] = path.stem.replace(".nii", "")
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Extraction de descripteurs cliniques")
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--classes", type=str, required=True, help="ex: 1:rein,2:tumeur")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    class_ids, class_names = [], {}
    for item in args.classes.split(","):
        cid, name = item.split(":")
        class_ids.append(int(cid))
        class_names[int(cid)] = name

    df = extract_features_folder(Path(args.input_dir), class_ids, class_names)
    print(f"{len(df)} cas traites.")
    print(df.describe().to_string())

    if args.output:
        df.to_csv(args.output, index=False)
        print(f"\nDetail par cas -> {args.output}")


if __name__ == "__main__":
    main()
