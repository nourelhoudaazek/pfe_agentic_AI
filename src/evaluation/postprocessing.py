"""
postprocessing.py
==================
Post-traitement des masques de segmentation predits (guide, Mois 4,
chapitre 7.1 -- livrable postprocessing.py) : composantes connexes 3D
(CCA) + remplissage de trous, applique independamment du modele qui a
produit le masque (nnU-Net, SwinUNETR, agent).

Choix de conception (anatomique, pas un seuil arbitraire) : on NE garde
PAS seulement "la plus grande composante" par classe, car un patient a
normalement 2 reins et peut avoir plusieurs tumeurs par rein (KiTS) --
un seuil absolu couperait a tort un organe reel. A la place, on retire
les composantes dont la taille est inferieure a une fraction relative
de la plus grande composante de la meme classe (defaut 10%), ce qui
elimine les petits blobs de faux-positifs sans supposer un nombre fixe
de composantes attendues.

VALIDATION EMPIRIQUE (2026-11-22, 36 cas reels, Phase 2 fold_0) : contrairement
a l'intuition initiale, le remplissage de trous n'est PAS sans risque sur ce
jeu de donnees -- il degrade rein_HD95 (5.56mm -> 7.26mm) sans ameliorer
aucune autre metrique. Cause identifiee : il comble partiellement le SINUS
RENAL (concavite anatomique reelle ou entrent les vaisseaux/l'uretere), ce
qui cree une legere excroissance qui ne change presque pas le Dice (volume
marginal) mais deplace le point le plus eloigne de la surface de reference
-- or HD95 est une metrique de percentile, tres sensible a un seul point
extreme. La suppression de composantes (CCA) seule capture DEJA tout le gain
mesure sur la tumeur (tumeur_HD95 66.4mm -> 36.4mm, -45%, identique avec ou
sans remplissage de trous) sans ce cout. fill_holes=False est donc le
defaut recommande pour ce cas d'usage (rein+tumeur) ; a reevaluer si ce
module est reutilise sur un autre organe (ex. vessie) dont la geometrie
interne n'a pas cette meme concavite physiologique.

Usage (une seule classe/volume) :
    from postprocessing import postprocess_volume
    cleaned = postprocess_volume(mask, class_ids=[1, 2])

Usage (dossier entier, CLI) :
    python postprocessing.py --input-dir results/.../validation \\
        --output-dir results/.../validation_postprocessed \\
        --classes 1,2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage


def postprocess_volume(
    mask: np.ndarray,
    class_ids: list[int],
    min_relative_size: float = 0.10,
    fill_holes: bool = False,
) -> np.ndarray:
    """
    Nettoie un masque de segmentation multiclasse (une seule valeur entiere
    par voxel, 0 = fond). Traite chaque classe independamment (les classes
    sont par construction disjointes dans ce type de masque).

    min_relative_size : une composante connexe de la classe c est supprimee
        si sa taille (en voxels) est < min_relative_size * taille de la plus
        grande composante de la classe c. 0.0 desactive ce filtre (aucune
        composante retiree, seul le remplissage de trous s'applique).
    """
    cleaned = np.zeros_like(mask)
    for c in class_ids:
        binary = mask == c
        if not binary.any():
            continue

        labeled, n_components = ndimage.label(binary)
        if n_components > 1 and min_relative_size > 0:
            sizes = ndimage.sum(binary, labeled, index=range(1, n_components + 1))
            threshold = sizes.max() * min_relative_size
            keep_labels = [i + 1 for i, s in enumerate(sizes) if s >= threshold]
            binary = np.isin(labeled, keep_labels)

        if fill_holes:
            binary = ndimage.binary_fill_holes(binary)

        cleaned[binary] = c

    return cleaned


def postprocess_folder(
    input_dir: Path,
    output_dir: Path,
    class_ids: list[int],
    min_relative_size: float = 0.10,
    fill_holes: bool = False,
    pattern: str = "*.nii.gz",
) -> list[dict]:
    """Applique postprocess_volume() a chaque fichier NIfTI de input_dir,
    sauvegarde le resultat dans output_dir (meme nom), retourne un rapport
    par cas (voxels avant/apres, pour verifier que rien d'anormal n'a ete
    retire)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for path in sorted(input_dir.glob(pattern)):
        if path.name == "summary.json":
            continue
        nii = nib.load(str(path))
        mask = np.asarray(nii.dataobj).astype(np.int16)

        n_before = {c: int((mask == c).sum()) for c in class_ids}
        cleaned = postprocess_volume(mask, class_ids, min_relative_size, fill_holes)
        n_after = {c: int((cleaned == c).sum()) for c in class_ids}

        nib.save(nib.Nifti1Image(cleaned.astype(np.uint8), nii.affine), output_dir / path.name)
        report.append({"case_id": path.stem.replace(".nii", ""), "n_before": n_before, "n_after": n_after})

    return report


def main():
    parser = argparse.ArgumentParser(description="Post-traitement CCA + remplissage de trous")
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--classes", type=str, required=True, help="ex: 1,2")
    parser.add_argument("--min-relative-size", type=float, default=0.10)
    parser.add_argument("--fill-holes", action="store_true",
                         help="Deconseille par defaut pour rein+tumeur (voir docstring du module : "
                              "degrade rein_HD95 en comblant le sinus renal). A activer seulement "
                              "si valide empiriquement sur le jeu de donnees/organe concerne.")
    args = parser.parse_args()

    class_ids = [int(c) for c in args.classes.split(",")]
    report = postprocess_folder(
        Path(args.input_dir), Path(args.output_dir), class_ids,
        min_relative_size=args.min_relative_size, fill_holes=args.fill_holes,
    )

    print(f"{len(report)} cas traites -> {args.output_dir}")
    for r in report:
        deltas = {c: r["n_after"][c] - r["n_before"][c] for c in class_ids}
        if any(d != 0 for d in deltas.values()):
            print(f"  {r['case_id']:30s} delta_voxels={deltas}")


if __name__ == "__main__":
    main()
