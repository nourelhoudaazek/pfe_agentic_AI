"""
feature_extraction.py
======================
Extraction de descripteurs cliniques a partir d'un masque de segmentation
(guide, Mois 5, chapitre 7.1 -- livrable feature_extraction.py, section
3.5 "Etape 4 -- Extraction des Descripteurs Anatomiques") : volume (mL),
centroide (mm) par classe, plus les descripteurs derives cites explicitement
par le guide (ratio tumeur/rein, localisation de la tumeur dans le rein,
distance tumeur-bord du rein, dimensions/volume ellipsoide de la prostate,
PSA density) -- tous DESACTIVES par defaut (None) et actives uniquement si
l'appelant fournit explicitement les roles d'organe correspondants.

CORRECTIF IMPORTANT : une version precedente de ce
module calculait un "ratio_tumeur_rein" en supposant TOUJOURS que la classe
1 = rein et la classe 2 = tumeur (vrai uniquement pour Phase 2,
Dataset002_KidneyFinetune). pipeline_main.py (Phase 1, Dataset001_MultiOrgan)
appelle extract_features() avec class_ids=[1..15] ou 1=rate et 2=rein_droit
-- le ratio aurait ete calcule SILENCIEUSEMENT comme rein_droit/rate, sans
aucune erreur ni avertissement, et serait apparu comme une colonne valide
dans le CSV de sortie du pipeline. Corrige en rendant tous les descripteurs
derives explicitement opt-in via des parametres nommes (kidney_class=,
tumor_class=, prostate_class=, bladder_class=) qui ne s'activent jamais par
coincidence d'ID de classe.

EPAISSEUR DE PAROI VESICALE (guide 3.5, "2-5mm normal, >5mm anormal") --
VERIFIE PUIS DELIBEREMENT NON IMPLEMENTE : la formule du guide
(distance entre surface interne/lumiere et surface externe de la paroi, par
erosion morphologique) suppose un masque de la PAROI SEULE (un anneau creux).
Nos datasets (Dataset001_MultiOrgan/Dataset002_KidneyFinetune) annotent la
classe "bladder" comme l'ORGANE PLEIN (lumiere + paroi confondues, volumes
observes ~60-100 mL -- coherent avec un organe plein, pas un anneau de
quelques mL) : une erosion sur ce masque plein mesurerait la taille globale
de l'organe, pas l'epaisseur reelle de sa paroi -- un chiffre fabrique, pas
une mesure clinique. Ajouter ce descripteur demanderait une annotation
dediee de la paroi (hors donnees disponibles), pas juste du code -- laisse
volontairement absent plutot que de produire une valeur trompeuse.

Localisation de la tumeur dans le rein (pole superieur/moyen/inferieur,
guide section 3.5) : implementee via l'axe anatomique Superieur-Inferieur
reel (deduit des cosinus directeurs de l'affine NIfTI, PAS en supposant
que le 3e axe voxel = axe cranio-caudal -- cette hypothese casserait
silencieusement selon la convention d'orientation du dataset). Idem pour
les dimensions prostatiques (longueur cranio-caudale / largeur transverse /
hauteur antero-posterieure) : mappees aux vrais axes R-L / A-P / S-I via
l'affine, pas aux axes voxel bruts.

Usage :
    from feature_extraction import extract_features
    features = extract_features(mask, affine, class_ids=[1, 2],
                                 class_names={1: "rein", 2: "tumeur"},
                                 kidney_class=1, tumor_class=2)

    python feature_extraction.py --input-dir <dossier_masques> \\
        --classes 1:rein,2:tumeur --output features.csv \\
        --kidney-class 1 --tumor-class 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
import pandas as pd
from scipy import ndimage

# Index du monde physique RAS (convention nibabel : world = affine @ voxel) :
# 0 = axe Droite(+)/Gauche(-), 1 = axe Anterieur(+)/Posterieur(-), 2 = axe Superieur(+)/Inferieur(-).
_WORLD_LABELS = ["LR", "AP", "SI"]


def _voxel_axes_to_world(affine: np.ndarray) -> dict[str, tuple[int, float]]:
    """Pour chaque axe physique (LR, AP, SI), trouve l'axe voxel qui lui
    correspond le mieux et le signe (direction_sign > 0 si un indice voxel
    croissant va vers R/A/S, < 0 si vers L/P/I). Suppose un volume
    quasi axis-aligned (vrai pour les 4 corpus de ce projet -- CT/IRM
    acquis axialement, pas d'acquisition oblique)."""
    directions = affine[:3, :3]
    result = {}
    for world_idx, label in enumerate(_WORLD_LABELS):
        best_voxel_axis = int(np.argmax(np.abs(directions[world_idx, :])))
        sign = float(np.sign(directions[world_idx, best_voxel_axis]))
        result[label] = (best_voxel_axis, sign if sign != 0 else 1.0)
    return result


def _bbox_voxel(binary: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    coords = np.argwhere(binary)
    if coords.size == 0:
        return None
    return coords.min(axis=0), coords.max(axis=0)


def extract_features(
    mask: np.ndarray,
    affine: np.ndarray,
    class_ids: list[int],
    class_names: dict[int, str] | None = None,
    *,
    kidney_class: int | None = None,
    tumor_class: int | None = None,
    prostate_class: int | None = None,
    psa_serique_ng_ml: float | None = None,
) -> dict:
    class_names = class_names or {c: str(c) for c in class_ids}
    voxel_volume_mm3 = abs(np.linalg.det(affine[:3, :3]))
    spacing = np.array([np.linalg.norm(affine[:3, i]) for i in range(3)])  # mm/voxel par axe voxel
    world_axes = _voxel_axes_to_world(affine)

    row: dict = {}
    volumes_ml: dict[int, float] = {}
    binaries: dict[int, np.ndarray] = {}
    for c in class_ids:
        binary = mask == c
        binaries[c] = binary
        n_voxels = int(binary.sum())
        volume_ml = n_voxels * voxel_volume_mm3 / 1000.0
        volumes_ml[c] = volume_ml
        name = class_names[c]
        row[f"{name}_volume_ml"] = volume_ml

        if n_voxels > 0:
            centroid_vox = np.argwhere(binary).mean(axis=0)
            centroid_mm = nib.affines.apply_affine(affine, centroid_vox)
            row[f"{name}_centroide_x_mm"] = float(centroid_mm[0])
            row[f"{name}_centroide_y_mm"] = float(centroid_mm[1])
            row[f"{name}_centroide_z_mm"] = float(centroid_mm[2])
        else:
            row[f"{name}_centroide_x_mm"] = np.nan
            row[f"{name}_centroide_y_mm"] = np.nan
            row[f"{name}_centroide_z_mm"] = np.nan

    # --- Ratio tumeur/rein + localisation + distance au bord (guide 3.5) --
    # Actif UNIQUEMENT si l'appelant precise explicitement les 2 roles --
    # jamais par coincidence d'ID de classe.
    if (kidney_class is not None and tumor_class is not None
            and kidney_class in volumes_ml and tumor_class in volumes_ml):
        vol_tumeur = volumes_ml[tumor_class]
        vol_rein = volumes_ml[kidney_class]
        ratio = vol_tumeur / vol_rein if vol_rein > 0 else np.nan
        row["ratio_tumeur_rein"] = ratio
        row["ratio_parenchyme_sain"] = (1 - ratio) if vol_rein > 0 else np.nan

        kidney_bbox = _bbox_voxel(binaries[kidney_class])
        tumor_bbox = _bbox_voxel(binaries[tumor_class])
        if kidney_bbox is not None and tumor_bbox is not None:
            k_min, k_max = kidney_bbox
            extent = np.maximum(k_max - k_min, 1)
            tumor_centroid_vox = np.argwhere(binaries[tumor_class]).mean(axis=0)

            si_axis, si_sign = world_axes["SI"]
            if si_sign > 0:  # indice voxel croissant = plus Superieur
                frac_from_superior = (k_max[si_axis] - tumor_centroid_vox[si_axis]) / extent[si_axis]
            else:  # indice voxel croissant = plus Inferieur
                frac_from_superior = (tumor_centroid_vox[si_axis] - k_min[si_axis]) / extent[si_axis]
            frac_from_superior = float(np.clip(frac_from_superior, 0.0, 1.0))
            row["tumeur_position_normalisee_SI"] = frac_from_superior
            if frac_from_superior < 0.33:
                row["tumeur_localisation"] = "pole_superieur"
            elif frac_from_superior > 0.66:
                row["tumeur_localisation"] = "pole_inferieur"
            else:
                row["tumeur_localisation"] = "tiers_moyen"

            # Distance tumeur -> bord du rein (guide 4.4.2). ADAPTATION
            # NECESSAIRE par rapport au pseudo-code litteral du guide
            # (EDT(mask==rein) seul) : dans nos datasets reels (KiTS/
            # Dataset002), rein et tumeur sont des classes DISJOINTES (un
            # voxel tumeur n'est jamais aussi voxel rein) -- EDT(rein seul)
            # vaudrait toujours 0 aux positions tumeur (par definition hors
            # du masque rein), ce qui ne mesurerait rien d'utile. La surface
            # cliniquement pertinente est celle de l'ORGANE COMBINE
            # (rein + tumeur, cf. guide : "surface externe du parenchyme
            # renal" vue de l'exterieur inclut la tumeur si elle fait
            # saillie) -- on calcule donc l'EDT sur l'UNION rein|tumeur,
            # echantillonnee aux positions tumeur, minimum. Une tumeur
            # exophytique (en surface) aura un minimum proche de 0 ;
            # une tumeur endophytique (profonde) un minimum eleve.
            organe_combine = binaries[kidney_class] | binaries[tumor_class]
            dist_map = ndimage.distance_transform_edt(organe_combine, sampling=spacing)
            dist_at_tumor = dist_map[binaries[tumor_class]]
            row["dist_tumeur_bord_rein_mm"] = float(dist_at_tumor.min()) if dist_at_tumor.size else np.nan
        else:
            row["tumeur_position_normalisee_SI"] = np.nan
            row["tumeur_localisation"] = None
            row["dist_tumeur_bord_rein_mm"] = np.nan

    # --- Dimensions prostatiques + volume ellipsoide (guide 3.5) ----------
    if prostate_class is not None and prostate_class in binaries:
        bbox = _bbox_voxel(binaries[prostate_class])
        if bbox is not None:
            v_min, v_max = bbox
            extents_vox = (v_max - v_min + 1).astype(float)  # +1 : bbox inclusive
            dims_mm = {}
            for label in _WORLD_LABELS:
                voxel_axis, _ = world_axes[label]
                dims_mm[label] = extents_vox[voxel_axis] * spacing[voxel_axis]
            row["prostate_longueur_cranio_caudale_mm"] = dims_mm["SI"]
            row["prostate_largeur_transverse_mm"] = dims_mm["LR"]
            row["prostate_hauteur_anteroposterieure_mm"] = dims_mm["AP"]
            row["prostate_volume_ellipsoide_cm3"] = (
                np.pi / 6 * dims_mm["SI"] * dims_mm["LR"] * dims_mm["AP"] / 1000.0
            )
        else:
            row["prostate_longueur_cranio_caudale_mm"] = np.nan
            row["prostate_largeur_transverse_mm"] = np.nan
            row["prostate_hauteur_anteroposterieure_mm"] = np.nan
            row["prostate_volume_ellipsoide_cm3"] = np.nan

        # PSA density = PSA serique / volume prostatique (guide 2.4 et 3.5).
        # N'est calculable que si le PSA serique est fourni en entree (donnee
        # clinique externe, non deductible de l'image).
        if psa_serique_ng_ml is not None:
            vol_prostate = volumes_ml.get(prostate_class, np.nan)
            row["PSA_density"] = (
                psa_serique_ng_ml / vol_prostate if vol_prostate and vol_prostate > 0 else np.nan
            )

    return row


def extract_features_folder(
    input_dir: Path,
    class_ids: list[int],
    class_names: dict[int, str] | None = None,
    pattern: str = "*.nii.gz",
    **kwargs,
) -> pd.DataFrame:
    rows = []
    for path in sorted(input_dir.glob(pattern)):
        if path.name == "summary.json":
            continue
        nii = nib.load(str(path))
        mask = np.asarray(nii.dataobj).astype(np.int16)
        row = extract_features(mask, nii.affine, class_ids, class_names, **kwargs)
        row["case_id"] = path.stem.replace(".nii", "")
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Extraction de descripteurs cliniques")
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--classes", type=str, required=True, help="ex: 1:rein,2:tumeur")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--kidney-class", type=int, default=None,
                         help="ID de la classe rein -- active ratio/localisation/distance")
    parser.add_argument("--tumor-class", type=int, default=None,
                         help="ID de la classe tumeur -- active ratio/localisation/distance")
    parser.add_argument("--prostate-class", type=int, default=None,
                         help="ID de la classe prostate -- active dimensions/volume ellipsoide/PSA density")
    parser.add_argument("--psa-serique", type=float, default=None,
                         help="PSA serique (ng/mL), pour calculer la PSA density (necessite --prostate-class)")
    args = parser.parse_args()

    class_ids, class_names = [], {}
    for item in args.classes.split(","):
        cid, name = item.split(":")
        class_ids.append(int(cid))
        class_names[int(cid)] = name

    df = extract_features_folder(
        Path(args.input_dir), class_ids, class_names,
        kidney_class=args.kidney_class, tumor_class=args.tumor_class,
        prostate_class=args.prostate_class, psa_serique_ng_ml=args.psa_serique,
    )
    print(f"{len(df)} cas traites.")
    print(df.describe().to_string())

    if args.output:
        df.to_csv(args.output, index=False)
        print(f"\nDetail par cas -> {args.output}")


if __name__ == "__main__":
    main()
