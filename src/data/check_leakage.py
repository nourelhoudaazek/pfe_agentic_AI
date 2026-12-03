"""
check_leakage.py
===================
Vérifie qu'aucun patient ne se trouve à la fois dans KiTS (utilisé en
Phase 2, rein+tumeur) et dans FLARE22 (utilisé en Phase 1, rein
générique) -- ce qui invaliderait toute évaluation ultérieure, puisque
le modèle aurait "déjà vu" ce patient pendant l'entraînement.

Comme les deux corpus n'ont ni le même nommage ni le même identifiant
de patient, la comparaison ne peut PAS se faire sur les noms de fichiers
-- elle se fait sur une EMPREINTE du contenu réel de chaque image :
un histogramme normalisé des intensités, calculé sur un sous-échantillon
du volume (rapide, et indépendant de la résolution exacte de chaque
corpus). Deux images du même patient produiront des empreintes très
proches ; deux patients différents, des empreintes nettement différentes.

threshold (seuil) = 0.97 (prise en compte des bruits)

Ce script ne prétend pas être une preuve formelle -- une similarité
élevée est un SIGNAL À VÉRIFIER MANUELLEMENT (par exemple en comparant
visuellement les deux volumes dans 3D Slicer), pas une certitude
automatique.

Usage :
    python check_leakage.py --root "C:\\chemin\\vers\\Datasets"
    python check_leakage.py --root "..." --threshold 0.97
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import nibabel as nib

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from dataset_utils import list_kits_patients, list_flare_pairs


def compute_fingerprint(volume_path: Path, n_bins: int = 32) -> np.ndarray:
    """
    Calcule une empreinte légère du contenu d'un volume CT : un
    histogramme normalisé des intensités sur la plage utile des tissus
    mous et de l'os (-200 à 400 HU environ), sur un sous-échantillon
    pour rester rapide. Indépendant de la résolution ou du nombre de
    coupes exact -- seule la DISTRIBUTION des intensités compte.
    """
    vol = nib.load(str(volume_path)).get_fdata()
    while vol.ndim > 3:
        vol = vol[..., 0]
    small = vol[::4, ::4, ::4] #sous echantillone: 1 voxel sur 4 dans chaque direction
    hist, _ = np.histogram(small, bins=n_bins, range=(-200, 400)) #plage unité hounsfield (tissus mous et os)
    total = hist.sum()
    if total == 0:
        return np.zeros(n_bins)
    return hist / total #normaliser en pourcentage et non en comtage brute


def fingerprint_similarity(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """Corrélation entre deux empreintes -- proche de 1.0 = très similaire."""
    if fp1.std() == 0 or fp2.std() == 0:
        return 0.0
    return float(np.corrcoef(fp1, fp2)[0, 1])  #corrcoef: calcule le coef de pearson entre 2 empreintes (-1 ou 1)


def main():
    parser = argparse.ArgumentParser(description="Vérifie l'absence de fuite de patients entre KiTS et FLARE22")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.97,
                         help="Seuil de similarité au-dessus duquel un couple est signalé (défaut 0.97)")
    parser.add_argument("--output", type=str, default=None,
                         help="Fichier de rapport texte (défaut : leakage_report.txt à côté de ce script)")
    args = parser.parse_args()
    root = Path(args.root)
    out_path = Path(args.output) if args.output else (SCRIPT_DIR / "leakage_report.txt")

    if not root.exists():
        print(f"[ERREUR] {root} n'existe pas.")
        return

    print("#" * 74)
    print("#  Vérification de fuite de patients -- KiTS <-> FLARE22")
    print("#" * 74)

    print("\n  Indexation des empreintes KiTS...")
    kits_patients = list_kits_patients(root)
    kits_fingerprints = {}
    for p in kits_patients:
        try:
            fp = compute_fingerprint(p["image_paths"][0])
            kits_fingerprints[p["patient_id"]] = fp
        except Exception as e:
            print(f"    [ATTENTION] {p['patient_id']} ignoré ({e})")
    print(f"  {len(kits_fingerprints)} empreintes KiTS calculées.")

    print("\n  Indexation des empreintes FLARE22...")
    flare_pairs = [p for p in list_flare_pairs(root, check_content=True) if p["valid"]]
    flare_fingerprints = {}
    for p in flare_pairs:
        try:
            fp = compute_fingerprint(p["image_path"])
            flare_fingerprints[p["case_id"]] = fp
        except Exception as e:
            print(f"    [ATTENTION] {p['case_id']} ignoré ({e})")
    print(f"  {len(flare_fingerprints)} empreintes FLARE22 calculées.")

    print(f"\n  Comparaison croisée ({len(kits_fingerprints)} x {len(flare_fingerprints)} paires)...")
    suspects = []
    for kits_id, kits_fp in kits_fingerprints.items():
        for flare_id, flare_fp in flare_fingerprints.items():
            sim = fingerprint_similarity(kits_fp, flare_fp)
            if sim >= args.threshold:
                suspects.append((kits_id, flare_id, sim))

    suspects.sort(key=lambda x: -x[2])

    print("\n" + "#" * 74)
    if suspects:
        print(f"#  {len(suspects)} COUPLE(S) SUSPECT(S) TROUVÉ(S) -- vérification manuelle recommandée")
        print("#" * 74)
        for kits_id, flare_id, sim in suspects:
            print(f"    KiTS {kits_id}  <->  FLARE22 {flare_id}   (similarité = {sim:.4f})")
    else:
        print(f"#  AUCUN couple suspect trouvé (seuil {args.threshold}) -- pas de fuite détectée")
        print("#" * 74)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"Rapport de vérification de fuite -- KiTS <-> FLARE22\n")
        f.write(f"Seuil de similarité : {args.threshold}\n")
        f.write(f"Patients KiTS analysés : {len(kits_fingerprints)}\n")
        f.write(f"Cas FLARE22 analysés : {len(flare_fingerprints)}\n\n")
        if suspects:
            f.write(f"{len(suspects)} couple(s) suspect(s) :\n")
            for kits_id, flare_id, sim in suspects:
                f.write(f"  KiTS {kits_id}  <->  FLARE22 {flare_id}   (similarité = {sim:.4f})\n")
        else:
            f.write("Aucun couple suspect trouvé.\n")

    print(f"\n  Rapport sauvegardé : {out_path.resolve()}")


if __name__ == "__main__":
    main()