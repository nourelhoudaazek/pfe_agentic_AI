"""
test_correction_tools.py
===========================
Tests de régression pour les 3 outils de correction (apply_gaussian_filter,
normalize_robust_hu, normalize_mri_zscore) -- absents de toute couverture
jusqu'ici (seuls les 4 outils d'analyse sont testés dans test_Analyze_tools.py).
Exigé par le guide (Mois 2, S6) : "Tests de régression sur volumes synthétiques
et réels."

deux modes:
1. Volumes synthétiques ciblés, un par propriété à vérifier (un par fonction)
2. Cas réels (3 par corpus par défaut, via collecter_cas_reels de
   test_Analyze_tools.py) : vérifie l'absence de crash/NaN/Inf sur les 3
   corrections -- comme pour les outils d'analyse, pas de "bonne réponse"
   connue sur données réelles, seulement un comportement attendu.

Usage :
    python test_correction_tools.py
    python test_correction_tools.py --root "C:\\chemin\\vers\\Datasets" --n 3
"""

import argparse
import sys
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from agent_tools import (
    _apply_gaussian_filter, _normalize_robust_hu_impl, _normalize_mri_zscore_impl,
    HU_RANGES,
)
from test_Analyze_tools import collecter_cas_reels


def section(title):
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def check(cond, msg_ok, msg_fail):
    print(f"  [{'OK' if cond else 'ECHEC'}] {msg_ok if cond else msg_fail}")
    return cond


# ============================================================
# Tests synthétiques -- un par outil de correction
# ============================================================

def test_gaussian_filter():
    section("apply_gaussian_filter -- reduction du bruit")
    rng = np.random.RandomState(0)
    volume = np.full((30, 30, 20), 100.0) + rng.normal(0, 10.0, (30, 30, 20))
    std_avant = volume.std()

    filtered = _apply_gaussian_filter(volume, sigma=1.5)
    std_apres = filtered.std()

    print(f"  Ecart-type avant filtrage : {std_avant:.2f}")
    print(f"  Ecart-type apres filtrage (sigma=1.5) : {std_apres:.2f}")

    checks = []
    checks.append(check(
        std_apres < std_avant * 0.6,
        f"le filtre reduit nettement le bruit ({std_apres:.2f} < {std_avant * 0.6:.2f})",
        f"le filtre ne reduit pas assez le bruit ({std_apres:.2f} >= {std_avant * 0.6:.2f})"))
    checks.append(check(
        filtered.shape == volume.shape,
        "la forme du volume est preservee",
        f"forme modifiee : {filtered.shape} != {volume.shape}"))
    checks.append(check(
        not np.isnan(filtered).any(),
        "aucun NaN introduit",
        "des NaN sont apparus apres filtrage"))

    # sigma plus fort => bruit encore plus reduit (comportement monotone attendu)
    filtered_fort = _apply_gaussian_filter(volume, sigma=3.0)
    checks.append(check(
        filtered_fort.std() < std_apres,
        f"sigma=3.0 lisse davantage que sigma=1.5 ({filtered_fort.std():.2f} < {std_apres:.2f})",
        "un sigma plus fort ne lisse pas davantage"))
    return checks


def test_normalize_robust_hu():
    section("normalize_robust_hu -- clipping + min-max")
    hu_min, hu_max = HU_RANGES["Kidney"]  # (-100.0, 300.0)

    # valeurs choisies pour couvrir : bien en-dessous, bord bas, milieu, bord haut, bien au-dessus
    valeurs = np.array([-1000.0, hu_min, (hu_min + hu_max) / 2, hu_max, 1500.0])
    volume = valeurs.reshape(5, 1, 1)

    out = _normalize_robust_hu_impl(volume, hu_min, hu_max)
    attendu = np.array([0.0, 0.0, 0.5, 1.0, 1.0])

    print(f"  Plage HU (Kidney) : [{hu_min}, {hu_max}]")
    print(f"  Valeurs en entree    : {valeurs.tolist()}")
    print(f"  Valeurs normalisees  : {out.flatten().round(4).tolist()}")
    print(f"  Valeurs attendues    : {attendu.tolist()}")

    checks = []
    checks.append(check(
        np.allclose(out.flatten(), attendu, atol=1e-6),
        "clipping + normalisation min-max corrects aux 5 points testes",
        "valeurs normalisees inattendues"))
    checks.append(check(
        bool((out >= 0.0).all() and (out <= 1.0).all()),
        "toutes les valeurs de sortie sont dans [0, 1]",
        "des valeurs de sortie sortent de [0, 1]"))
    return checks


def test_normalize_mri_zscore():
    section("normalize_mri_zscore -- centrage-reduction sur voxels non nuls")
    rng = np.random.RandomState(1)
    volume = np.zeros((30, 30, 20))
    # ROI non nulle avec moyenne/ecart-type connus, fond a 0 autour
    volume[10:20, 10:20, 5:15] = rng.normal(50.0, 10.0, (10, 10, 10))

    out = _normalize_mri_zscore_impl(volume)
    mask = volume > 0
    roi_apres = out[mask]
    fond_apres = out[~mask]

    print(f"  Voxels non nuls (ROI) apres z-score : moyenne={roi_apres.mean():.3f}, ecart-type={roi_apres.std():.3f}")
    print(f"  Voxels de fond (etaient a 0) : min={fond_apres.min()}, max={fond_apres.max()}")

    checks = []
    checks.append(check(
        abs(roi_apres.mean()) < 0.05,
        f"moyenne des voxels ROI proche de 0 ({roi_apres.mean():.3f})",
        f"moyenne des voxels ROI trop eloignee de 0 ({roi_apres.mean():.3f})"))
    checks.append(check(
        abs(roi_apres.std() - 1.0) < 0.05,
        f"ecart-type des voxels ROI proche de 1 ({roi_apres.std():.3f})",
        f"ecart-type des voxels ROI trop eloigne de 1 ({roi_apres.std():.3f})"))
    checks.append(check(
        bool(np.allclose(fond_apres, 0.0)),
        "le fond (voxels a 0) reste inchange",
        "le fond a ete modifie alors qu'il devrait rester a 0"))

    # cas degenere : volume entierement a 0 => ne doit pas planter
    volume_vide = np.zeros((10, 10, 10))
    out_vide = _normalize_mri_zscore_impl(volume_vide)
    checks.append(check(
        bool(np.allclose(out_vide, 0.0)),
        "volume entierement vide : gere sans crash, reste a 0",
        "volume vide mal gere"))
    return checks


# ============================================================
# Mode réel -- absence de crash/NaN sur cas réels (pas de verite terrain)
# ============================================================

def tester_corrections_reelles(root: Path, n_per_corpus: int):
    """
    Applique les 3 corrections sur des cas reels (meme echantillonnage que
    test_Analyze_tools.py : n_per_corpus cas par corpus, via
    collecter_cas_reels). Verifie l'absence de crash/NaN/Inf -- comme pour
    les outils d'analyse, il n'y a pas de "bonne reponse" connue sur
    donnees reelles, seulement un comportement attendu (pas de plantage,
    plages de valeurs sensees).
    """
    import nibabel as nib

    section(f"MODE REEL -- corrections sur {n_per_corpus} cas par corpus sous {root}")
    cas, comptes = collecter_cas_reels(root, n_per_corpus)
    print("  Cas disponibles par corpus : " + ", ".join(f"{k}={v}" for k, v in comptes.items()))
    if not cas:
        print(f"  Aucun cas trouve sous {root} -- verifie le chemin.")
        return

    print(f"\n  {'#':3s}{'Corpus':10s}{'Cas':22s}{'Gaussien':12s}{'HU robuste':14s}{'Z-score IRM':12s}")
    print("  " + "-" * 74)

    n_ok = 0
    for i, c in enumerate(cas, 1):
        try:
            vol = nib.load(str(c["image_path"])).get_fdata()
            while vol.ndim > 3:
                vol = vol[..., 0]
            vol = vol.astype(np.float64)
        except Exception as e:
            print(f"  {i:<3d}{c['corpus']:10s}{c['case_id']:22s} [ATTENTION] echec de chargement : {e}")
            continue

        resultats = {}
        try:
            g = _apply_gaussian_filter(vol, sigma=1.0)
            resultats["gauss"] = "OK" if np.isfinite(g).all() else "NaN/Inf"
        except Exception as e:
            resultats["gauss"] = f"ECHEC ({e})"

        try:
            hu_min, hu_max = HU_RANGES["Kidney"]
            h = _normalize_robust_hu_impl(vol, hu_min, hu_max)
            ok_range = bool((h >= 0.0).all() and (h <= 1.0).all())
            resultats["hu"] = "OK" if np.isfinite(h).all() and ok_range else "hors plage/NaN"
        except Exception as e:
            resultats["hu"] = f"ECHEC ({e})"

        try:
            z = _normalize_mri_zscore_impl(vol)
            resultats["z"] = "OK" if np.isfinite(z).all() else "NaN/Inf"
        except Exception as e:
            resultats["z"] = f"ECHEC ({e})"

        print(f"  {i:<3d}{c['corpus']:10s}{c['case_id']:22s}{resultats['gauss']:12s}{resultats['hu']:14s}{resultats['z']:12s}")
        if all(v == "OK" for v in resultats.values()):
            n_ok += 1

    section("BILAN -- mode reel")
    print(f"  {n_ok}/{len(cas)} cas traites SANS ERREUR sur les 3 corrections (pas de NaN, pas de crash,")
    print(f"  plages de valeurs sensees). Pas de 'bonne reponse' verifiee ici -- voir le mode synthetique pour ca.")
    return n_ok, len(cas)


def main():
    parser = argparse.ArgumentParser(description="Tests de regression -- 3 outils de correction")
    parser.add_argument("--root", type=str, default=None,
                         help="Dossier racine pour tester sur de vrais fichiers .nii/.nii.gz (optionnel)")
    parser.add_argument("--n", type=int, default=3,
                         help="Nombre de cas reels a tester PAR CORPUS (defaut 3, soit 12 au total)")
    args = parser.parse_args()

    if args.root:
        tester_corrections_reelles(Path(args.root), args.n)
        return

    section("Tests de regression -- 3 outils de correction (volumes synthetiques)")

    tous_checks = []
    tous_checks += test_gaussian_filter()
    tous_checks += test_normalize_robust_hu()
    tous_checks += test_normalize_mri_zscore()

    section("BILAN")
    print(f"  {sum(tous_checks)}/{len(tous_checks)} verifications reussies sur les 3 outils de correction.")
    if all(tous_checks):
        print("  Livrable tests outils de correction satisfait (guide Mois 2, S6).")


if __name__ == "__main__":
    main()
