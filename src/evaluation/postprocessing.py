"""
postprocessing.py
==================
Post-traitement des masques de segmentation predits (guide, Mois 4,
chapitre 7.1 -- livrable postprocessing.py) : composantes connexes 3D
(CCA) + remplissage de trous, applique independamment du modele qui a
produit le masque (nnU-Net, SwinUNETR, agent).

Choix de conception (anatomique, pas un seuil arbitraire) : par defaut, on
NE garde PAS seulement "la plus grande composante" par classe, car une
classe peut legitimement contenir PLUSIEURS structures reelles (ex. Phase 2
"rein" quand les 2 reins sont fusionnes dans une seule classe, ou "tumeur"
avec plusieurs tumeurs par rein, KiTS) -- un seuil absolu couperait a tort
un organe reel. Le defaut retire donc les composantes dont la taille est
inferieure a une fraction relative de la plus grande composante de la meme
classe (defaut 10%).

keep_largest_only : a utiliser QUAND la
classe represente anatomiquement UNE SEULE structure par patient (ex.
Dataset001_MultiOrgan : rein droit et rein gauche sont deja des classes
SEPAREES -- chacune designe un organe singulier, de meme pour vessie,
prostate/uterus, foie, rate, etc.). Decouvert sur AMOS_amos_0348 (Phase 1,
rein gauche) : la prediction (deja filtree par CCA a 10%) contenait 2
composantes -- la vraie (160983 voxels, centroide colle au GT) et une
fausse zone ailleurs dans le volume (31529 voxels, soit 19.6% de la "bonne"
composante -- juste AU-DESSUS du seuil relatif, donc jamais retiree). Dice
reste bon (0.887, la "bonne" composante domine le volume total) mais HD95
explose a 330mm (la fausse zone, a l'autre bout du volume, devient le point
le plus eloigne de la verite-terrain -- HD95 est une metrique de percentile,
extremement sensible a UN SEUL point aberrant). Pour une classe anatomiquement
singuliere, ne garder que la composante la plus grande est strictement
correct (jamais de vrai 2e "rein gauche" a preserver) et elimine ce type
d'erreur par construction.

VALIDATION EMPIRIQUE (36 cas reels, Phase 2 fold_0) : contrairement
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
interne n'a pas cette meme concavite physiologique. Le remplissage de
trous (binary_fill_holes) reste disponible via --fill-holes car le guide
le demande explicitement -- seul le defaut est desactive, par preuve
empirique et non par omission.

keep_top_n : implementation LITTERALE de
l'algorithme du guide ("on garde seulement les N plus gros : rein -> 2,
prostate -> 1, vessie -> 1"), plus generale que keep_largest_only (qui est
le cas particulier N=1). A utiliser quand le NOMBRE de structures reelles
par classe est connu et fixe par patient -- ex. Phase 2 "rein" = exactement
2 reins fusionnes dans une seule classe (N=2, cas explicitement cite par le
guide), ou Phase 1 rein droit/gauche/vessie/prostate deja separes en classes
singulieres (N=1, equivalent a keep_largest_only). min_relative_size reste
preferable pour une classe au NOMBRE de structures variable d'un patient a
l'autre (ex. "tumeur" KiTS : 0, 1 ou plusieurs tumeurs par rein) ou ce N fixe
n'existe pas.

Smooth median 3D (optionnel comme indique
dans le guide) : scipy.ndimage.median_filter applique au masque binaire de
chaque classe (apres CCA/keep, avant hole filling) pour lisser les contours
pixelises, sans changer la topologie (pas de fusion/suppression de
composantes). Taille de fenetre configurable (--smooth-median-size, defaut
3x3x3) ; 0 desactive (comportement par defaut inchange).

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
    keep_largest_only: list[int] | bool = False,
    keep_top_n: dict[int, int] | None = None,
    smooth_median_size: int = 0,
) -> np.ndarray:
    """
    Nettoie un masque de segmentation multiclasse (une seule valeur entiere
    par voxel, 0 = fond). Traite chaque classe independamment (les classes
    sont par construction disjointes dans ce type de masque).

    min_relative_size : une composante connexe de la classe c est supprimee
        si sa taille (en voxels) est < min_relative_size * taille de la plus
        grande composante de la classe c. 0.0 desactive ce filtre (aucune
        composante retiree, seul le remplissage de trous s'applique).
    keep_largest_only : liste des classes pour lesquelles ne garder QUE la
        plus grande composante (ignore min_relative_size pour ces classes) --
        a reserver aux classes anatomiquement singulieres (voir docstring du
        module). True = l'appliquer a toutes les classes de class_ids.
        Equivalent a keep_top_n[c] = 1.
    keep_top_n : {classe: N} -- ne garder que les N plus grandes composantes
        de cette classe (algorithme du guide : rein->2, prostate->1,
        vessie->1). Prioritaire sur keep_largest_only/min_relative_size pour
        les classes listees ici.
    smooth_median_size : taille (cote du cube) du filtre median 3D applique
        au masque binaire de chaque classe apres CCA/keep, avant remplissage
        de trous (guide : "smooth des contours, optionnel"). 0 = desactive.
    """
    if keep_largest_only is True:
        keep_largest_only = list(class_ids)
    elif not keep_largest_only:
        keep_largest_only = []
    keep_top_n = keep_top_n or {}

    cleaned = np.zeros_like(mask)
    for c in class_ids:
        binary = mask == c
        if not binary.any():
            continue

        labeled, n_components = ndimage.label(binary)
        if n_components > 1:
            sizes = ndimage.sum(binary, labeled, index=range(1, n_components + 1))
            if c in keep_top_n:
                n = max(1, keep_top_n[c])
                order = np.argsort(sizes)[::-1][:n]
                keep_labels = [int(i) + 1 for i in order]
            elif c in keep_largest_only:
                keep_labels = [int(np.argmax(sizes)) + 1]
            elif min_relative_size > 0:
                threshold = sizes.max() * min_relative_size
                keep_labels = [i + 1 for i, s in enumerate(sizes) if s >= threshold]
            else:
                keep_labels = list(range(1, n_components + 1))
            binary = np.isin(labeled, keep_labels)

        if smooth_median_size > 1:
            binary = ndimage.median_filter(binary, size=smooth_median_size)

        if fill_holes:
            binary = ndimage.binary_fill_holes(binary)

        cleaned[binary] = c

    return cleaned


def check_anatomical_coherence(
    mask: np.ndarray,
    class_ids: list[int],
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    kidney_class: int | None = None,
    tumor_class: int | None = None,
    max_tumor_kidney_distance_mm: float = 20.0,
) -> dict:
    """
    Controles de plausibilite anatomique appliques APRES postprocess_volume()
    (Chapitre 2, S2.4.3) : ne corrige jamais le masque, se contente de
    signaler d'eventuelles anomalies pour revue -- un controle QA, pas un
    diagnostic medical.

    Pour chaque classe de class_ids, verifie :
      - presence : au moins un voxel de cette classe dans le masque ;
      - volume_voxels / volume_mm3 : taille de la classe ;
      - n_components : nombre de composantes connexes RESTANTES apres
        post-traitement -- une classe anatomiquement singuliere (ex. vessie,
        prostate, rein droit/gauche deja separes, voir postprocess_volume,
        docstring module) ne devrait en principe en garder qu'une seule ;
        plus d'une est une alerte, pas une erreur bloquante.

    Si kidney_class et tumor_class sont tous deux fournis et presents dans le
    masque, verifie en complement la coherence inter-classes demandee par le
    guide (tumeur predite sans rein associe a proximite) : distance minimale,
    en mm, entre tout voxel de tumor_class et le rein le plus proche
    (distance_transform_edt sur le complementaire du masque renal, ponderee
    par l'espacement physique reel -- meme principe que la distance
    tumeur-bord rein de feature_extraction.py, mais ici entre deux classes
    distinctes plutot qu'a l'interieur d'un organe combine). Au-dela de
    max_tumor_kidney_distance_mm, ou si aucun rein n'est present du tout,
    l'alerte "tumeur_sans_rein_proche" est levee.

    Retourne {"classes": {c: {...}}, "alertes": [str, ...]} -- la liste
    d'alertes reste vide si rien d'anormal n'est detecte.
    """
    report = {"classes": {}, "alertes": []}
    voxel_volume_mm3 = float(np.prod(spacing))

    for c in class_ids:
        binary = mask == c
        present = bool(binary.any())
        n_components = 0
        if present:
            _, n_components = ndimage.label(binary)
        volume_voxels = int(binary.sum())
        report["classes"][c] = {
            "present": present,
            "volume_voxels": volume_voxels,
            "volume_mm3": round(volume_voxels * voxel_volume_mm3, 2),
            "n_components": n_components,
        }
        if not present:
            report["alertes"].append(f"classe {c} absente du masque")
        elif n_components > 1:
            report["alertes"].append(
                f"classe {c} : {n_components} composantes connexes apres post-traitement "
                "(attendu 1 si organe anatomiquement singulier)")

    if kidney_class is not None and tumor_class is not None:
        kidney_binary = mask == kidney_class
        tumor_binary = mask == tumor_class
        if tumor_binary.any():
            if not kidney_binary.any():
                report["alertes"].append("tumeur presente sans aucun rein dans le volume")
                report["distance_tumeur_rein_mm"] = None
            else:
                dist_from_kidney = ndimage.distance_transform_edt(~kidney_binary, sampling=spacing)
                min_distance = float(dist_from_kidney[tumor_binary].min())
                report["distance_tumeur_rein_mm"] = round(min_distance, 2)
                if min_distance > max_tumor_kidney_distance_mm:
                    report["alertes"].append(
                        f"tumeur isolee : rein le plus proche a {min_distance:.1f} mm "
                        f"(seuil {max_tumor_kidney_distance_mm} mm)")

    return report


def postprocess_folder(
    input_dir: Path,
    output_dir: Path,
    class_ids: list[int],
    min_relative_size: float = 0.10,
    fill_holes: bool = False,
    keep_largest_only: list[int] | bool = False,
    keep_top_n: dict[int, int] | None = None,
    smooth_median_size: int = 0,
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
        cleaned = postprocess_volume(mask, class_ids, min_relative_size, fill_holes,
                                      keep_largest_only, keep_top_n, smooth_median_size)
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
    parser.add_argument("--keep-largest-only", type=str, default=None,
                         help="Classes (ex: 2,3,14,15) pour lesquelles ne garder que la plus "
                              "grande composante -- reserve aux organes anatomiquement singuliers "
                              "(1 seule structure par patient). 'all' pour l'appliquer a toutes "
                              "les classes de --classes. "
                              "Equivalent a --keep-top-n c:1 pour ces classes.")
    parser.add_argument("--keep-top-n", type=str, default=None,
                         help="Algorithme litteral du guide : classe:N separes par des virgules "
                              "(ex. '2:2,14:1,15:1' -- rein fusionne N=2, vessie N=1, prostate "
                              "N=1). Prioritaire sur --keep-largest-only/--min-relative-size pour "
                              "les classes listees.")
    parser.add_argument("--smooth-median-size", type=int, default=0,
                         help="Taille du filtre median 3D pour lisser les contours (guide : "
                              "optionnel). 0 = desactive (defaut). Suggestion si active : 3.")
    args = parser.parse_args()

    class_ids = [int(c) for c in args.classes.split(",")]
    if args.keep_largest_only == "all":
        keep_largest_only = True
    elif args.keep_largest_only:
        keep_largest_only = [int(c) for c in args.keep_largest_only.split(",")]
    else:
        keep_largest_only = False

    keep_top_n = None
    if args.keep_top_n:
        keep_top_n = {}
        for pair in args.keep_top_n.split(","):
            c, n = pair.split(":")
            keep_top_n[int(c)] = int(n)

    report = postprocess_folder(
        Path(args.input_dir), Path(args.output_dir), class_ids,
        min_relative_size=args.min_relative_size, fill_holes=args.fill_holes,
        keep_largest_only=keep_largest_only, keep_top_n=keep_top_n,
        smooth_median_size=args.smooth_median_size,
    )

    print(f"{len(report)} cas traites -> {args.output_dir}")
    for r in report:
        deltas = {c: r["n_after"][c] - r["n_before"][c] for c in class_ids}
        if any(d != 0 for d in deltas.values()):
            print(f"  {r['case_id']:30s} delta_voxels={deltas}")


if __name__ == "__main__":
    main()
