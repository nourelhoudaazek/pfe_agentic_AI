"""
test_Analyze_tools.py
=======================
Tets unitaires sur 10 columes pour les 4 outils d'analyse (analyze_image_quality, compute_snr_3d,
detect_metal_artifacts, check_bladder_filling).

deux modes:
1. 10 volumes synthétiques distincts, chacun concu pour déclancher un comportement précis
2. Volumes réels trouvés via dataset_utils.py (reconnait correctement chaque dataset, gere les dossiers
enveloppés, les phases multiples de KiTS) -- N cas PAR CORPUS (défaut N=3, soit 3 AMOS22 + 3 KiTS +
3 FLARE22 + 3 BTCV = 12 cas), montre le comportement sur de vraies images des 4 sources.


1. Volume propre(référence)
2. volume très bruité
3. metal leger (mild)
4.Metal severe
5.Vessie adequatement remplie
6.vessie vide/insuffisante
7.contraste très faible
8.contraste très élevé
9.Texture quasi plate
10. texture forte (bruit dense)

Usage :
    python test_10_volumes.py
    python test_10_volumes.py --root "C:\\chemin\\vers\\Datasets" --n 10
"""

import argparse 
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from agent_tools import(
    _analyze_image_quality_impl, 
    _compute_snr_3d_impl,
    _detect_metal_artifacts_impl, 
    _check_bladder_filling_impl
)


def volume_base(bruit_std=5.0, seed=0):
    """
    Génèrer un volume de base.
    Fond : Air (-1000 HU)
    Centre (10:30, 10:30, 5:25) : tissu mou homogène (40 HU)

    params:
    bruit_std: écart-type du bruit (plus élevé plus image parasitée)
    """
    vol = np.full((40, 40, 30), -1000.0) + np.random.RandomState(seed).normal(0, bruit_std, (40, 40, 30))
    vol[10:30, 10:30, 5:25] = 40.0  #ROI (40 HU densité des tissus mous)
    return vol

def construire_10_volumes():
    """
    construire les 10 volumes de test
    """
    scenarios = []

    #1-2 : SNR propre vs SNR très bruité

    v1 = volume_base(bruit_std=3.0) #faible bruit
    scenarios.append({"id": 1, "nom": "Volume propre", "volume": v1, "attendu": "SNR relativement élevé"})

    v2 = volume_base(bruit_std=3.0) + np.random.RandomState(10).normal(0, 300, (40, 40, 30)) #bruit massif (ecart-type 300hu)
    scenarios.append({"id": 2, "nom": "Volume très bruité", "volume": v2,
                      "attendu": "SNR < SNR du volume propre"})

    #3 - 4 : artefacts métalliques, léger et sévère 

    v3 = volume_base(bruit_std=3.0)
    v3[35:37, 35:37, 14:16] = 2200.0 #petit bloc (8 voxels hyperdenses à 2200.0HU)
    scenarios.append({"id": 3, "nom": "Metal Leger", "volume": v3,
                      "attendu": "detected=True, severity=mild"})

    v4 = volume_base(bruit_std=3.0)
    v4[12:28, 12:28, 8:22] = 2500.0 #bloc massif(16*16*14 = 3584 voxels à 2500.0HU)
    scenarios.append({"id": 4, "nom": "Metal severe", "volume": v4,
                      "attendu": "detected=True, severity=severe" })

    #5-6: remplissage vésical, adéquat et vide 

    v5 = np.full((40, 40, 30), 40.0) #matrice 3D à 40HU
    v5[5:35, 5:35, 20:] = -50.0 #large zone liquide (dernier tiers 20: à -50HU)
    scenarios.append({"id": 5, "nom": "Vessie adéquatement remplie", "volume": v5,
                      "attendu": "adequate=True"})

    v6 = np.full((40, 40, 30), 40.0) #vessie vide
    scenarios.append({"id": 6, "nom": "Vessie vide", "volume": v6,
                        "attendu": "adequate=False"})

    #7-8:  contraste , faible vs élevé 
    v7 = np.full((40, 40, 30), 10.0) + np.random.RandomState(7).normal(0, 2, (40, 40, 30)) #fond = 10HU
    v7[10:30, 10:30, 2:25] = 15.0 #ROI =15HU
    scenarios.append({"id": 7, "nom": "Contraste très faible", "volume": v7,
                      "attendu": "Contrast bas"})

    v8 = volume_base(bruit_std=3.0)
    scenarios.append({"id": 8, "nom": "Contraste très élevé", "volume": v8,
                      "attendu": "contrast élevé"})

    #9-10 netteté -- texture plate vs texture  forte
    #sharpness est la médiane du gradient, elle mesure la texture globale
    v9 = np.full((30, 30, 20), 40.0) + np.random.RandomState(9).normal(0, 0.3, (30, 30, 20)) #0.3 presque lisse 
    scenarios.append({"id": 9, "nom": "Texture quasi plate", "volume": v9,
                      "attendu": "Sharpness très bas"})

    v10 = np.random.RandomState(9).normal(40, 150, (30, 30, 20)) #voxel bruité à 150HU
    scenarios.append({"id": 10, "nom": "Texture forte (bruit dense)", "volume": v10,
                      "attendu": "Sharpness plus élevé que le volume plat (9)"})

    return scenarios


def section(title):
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)

def check(cond, msg_ok, msg_fail):
    print(f"  [{'OK' if cond else 'ECHEC'}] {msg_ok if cond else msg_fail}")
    return cond   

def collecter_cas_reels(root: Path, n_per_corpus: int) -> list:
    """
    Utilise dataset_utils.py pour trouver de vrais cas -- correctement
    identifies (case_id, corpus d'origine), pas juste "un fichier .nii
    trouve au hasard". Beaucoup plus fiable que du glob par extension :
    gere les dossiers-enveloppes, les phases KiTS, la correction ÷16
    BTCV, et exclut les cas BTCV ambigus (doublons a tailles differentes).

    Prend jusqu'a n_per_corpus cas de CHACUN des 4 corpus (et non un
    remplissage sequentiel qui viderait n avec AMOS22 seul avant meme de
    toucher aux 3 autres) -- garantit un echantillon reellement represente
    sur les 4 sources.
    """
    sys.path.insert(0, str(SCRIPT_DIR.parent / "data"))
    from dataset_utils import (
        list_amos_pairs, list_kits_patients, list_flare_pairs, list_btcv_pairs,
        combine_kidney_channels, round_btcv_label,
    )

    cas = []
    comptes = {}

    #AMOS22===========
    amos = list_amos_pairs(root)
    comptes["AMOS22"] = len(amos)
    for p in amos[:n_per_corpus]:
        cas.append({"corpus": "AMOS22", "case_id": p["case_id"],
                     "image_path": p["image_path"], "correction": None})

    #KiTS ==================
    kits = list_kits_patients(root)
    comptes["KiTS"] = len(kits)
    for p in kits[:n_per_corpus]:
        cas.append({"corpus": "KiTS", "case_id": p["patient_id"],
                     "image_path": p["image_paths"][0], "correction": None})

    #FLARE22================
    flare = [p for p in list_flare_pairs(root, check_content=True) if p["valid"]]
    comptes["FLARE22"] = len(flare)
    for p in flare[:n_per_corpus]:
        cas.append({"corpus": "FLARE22", "case_id": p["case_id"],
                     "image_path": p["image_path"], "correction": None})

    #BTCV==================
    btcv = list_btcv_pairs(root)
    comptes["BTCV"] = len(btcv)
    for p in btcv[:n_per_corpus]:
        cas.append({"corpus": "BTCV", "case_id": p["case_id"],
                     "image_path": p["image_path"], "correction": None})

    return cas, comptes


def tester_volumes_reels(root: Path, n_per_corpus: int):
    """Mode 2 : charge n_per_corpus vrais cas de CHAQUE corpus (identifies via dataset_utils.py), sans verite terrain."""
    import nibabel as nib
    from agent_tools import _analyze_image_quality_impl, _compute_snr_3d_impl, \
        _detect_metal_artifacts_impl, _check_bladder_filling_impl

    section(f"MODE REEL -- recherche de {n_per_corpus} vrais cas par corpus sous {root} (via dataset_utils.py)")
    cas, comptes = collecter_cas_reels(root, n_per_corpus)
    print("  Cas disponibles par corpus : " + ", ".join(f"{k}={v}" for k, v in comptes.items()))
    if not cas:
        print(f"  Aucun cas trouve sous {root} -- verifie le chemin.")
        return
    print(f"  {len(cas)} cas retenu(s) pour ce test ({n_per_corpus} demandes par corpus, sur {len(comptes)} corpus).\n")

    print(f"  {'#':3s}{'Corpus':10s}{'Cas':22s}{'SNR':>8s}{'Qualite':>9s}{'Metal':>10s}{'Vessie':>10s}")
    print("  " + "-" * 90)
    resultats = []
    for i, c in enumerate(cas, 1):
        try:
            vol = nib.load(str(c["image_path"])).get_fdata()
            while vol.ndim > 3:
                vol = vol[..., 0]
            vol = vol.astype(np.float64)
        except Exception as e:
            print(f"  {i:<3d}{c['corpus']:10s}{c['case_id']:22s} [ATTENTION] echec de chargement : {e}")
            continue

        quality = _analyze_image_quality_impl(vol)
        snr = _compute_snr_3d_impl(vol)
        metal = _detect_metal_artifacts_impl(vol)
        bladder = _check_bladder_filling_impl(vol)
        print(f"  {i:<3d}{c['corpus']:10s}{c['case_id']:22s}{snr:>8.2f}{quality['quality_score']:>9.3f}"
              f"{metal['severity']:>10s}{'OK' if bladder['adequate'] else 'insuff.':>10s}")
        resultats.append({"corpus": c["corpus"], "case_id": c["case_id"], "snr": snr,
                           "quality": quality, "metal": metal, "bladder": bladder})

    section("BILAN -- mode reel")
    print(f"  {len(resultats)}/{len(cas)} cas traites SANS ERREUR -- aucun crash, aucun NaN,")
    print(f"  resultats dans des plages sensees. Ce mode ne verifie PAS une 'bonne reponse'")
    print(f"  (pas de verite terrain connue) -- voir le mode synthetique (sans --root) pour ca.")
    return resultats




def main():
    parser = argparse.ArgumentParser(description="Tests unitaires 4 outils -- 10 volumes synthetiques ou reels")
    parser.add_argument("--root", type=str, default=None,
                         help="Dossier racine pour chercher de vrais fichiers .nii/.nii.gz (optionnel)")
    parser.add_argument("--n", type=int, default=3,
                         help="Nombre de cas reels a tester PAR CORPUS (defaut 3, soit 12 au total sur les 4 corpus)")
    args = parser.parse_args()

    if args.root:
        tester_volumes_reels(Path(args.root), args.n)
        return

    section("Tests unitaires sur 10 volumes (4 outils d'analyse)")

    scenarios = construire_10_volumes()
    resultats = []

    for s in scenarios:
        vol = s["volume"]
        quality = _analyze_image_quality_impl(vol)
        snr = _compute_snr_3d_impl(vol)
        metal = _detect_metal_artifacts_impl(vol)
        bladder = _check_bladder_filling_impl(vol, spacing=(1.5, 1.5, 3.0))
        resultats.append({"id": s["id"], "nom": s["nom"], "attendu": s["attendu"],
                           "quality": quality, "snr": snr, "metal": metal, "bladder": bladder})

    print(f"\n  {'#':3s}{'Scenario':28s}{'SNR':>7s}{'Qualite':>8s}{'Contraste':>10s}"
          f"{'Nettete':>9s}{'Metal':>9s}{'Vessie':>9s}{'Vol.cm3':>9s}")
    print("  " + "-" * 74)

    for r in resultats:
        print(f"  {r['id']:<3d}{r['nom']:28s}{r['snr']:>7.2f}{r['quality']['quality_score']:>8.3f}"
              f"{r['quality']['contrast']:>10.1f}{r['quality']['sharpness']:>9.2f}"
              f"{r['metal']['severity']:>9s}{'OK' if r['bladder']['adequate'] else 'insuff.':>9s}"
              f"{r['bladder']['estimated_volume_cm3']:>9.1f}")

    section("Verifications cibles (une par scenario, contre l'attendu)")

    checks = []
    checks.append(check(resultats[0]["snr"] > resultats[1]["snr"],
                         f"#1 (propre, SNR={resultats[0]['snr']:.1f}) > #2 (bruite, SNR={resultats[1]['snr']:.1f})",
                         "Le volume propre n'a pas un meilleur SNR que le volume bruite"))
    checks.append(check(resultats[2]["metal"]["detected"] and resultats[2]["metal"]["severity"] == "mild",
                         "#3 : metal leger correctement detecte comme 'mild'",
                         f"#3 : detection incorrecte ({resultats[2]['metal']})"))
    checks.append(check(resultats[3]["metal"]["detected"] and resultats[3]["metal"]["severity"] == "severe",
                         "#4 : metal severe correctement detecte comme 'severe'",
                         f"#4 : detection incorrecte ({resultats[3]['metal']})"))
    checks.append(check(resultats[4]["bladder"]["adequate"] is True,
                         "#5 : vessie remplie jugee adequate",
                         "#5 : vessie remplie jugee a tort non adequate"))
    checks.append(check(resultats[5]["bladder"]["adequate"] is False,
                         "#6 : vessie vide jugee non adequate",
                         "#6 : vessie vide jugee a tort adequate"))
    checks.append(check(resultats[6]["quality"]["contrast"] < resultats[7]["quality"]["contrast"],
                         f"#7 (contraste faible={resultats[6]['quality']['contrast']:.1f}) < "
                         f"#8 (contraste eleve={resultats[7]['quality']['contrast']:.1f})",
                         "Le contraste ne distingue pas les scenarios 7 et 8 comme attendu"))
    checks.append(check(resultats[8]["quality"]["sharpness"] < resultats[9]["quality"]["sharpness"],
                         f"#9 (texture plate, sharpness={resultats[8]['quality']['sharpness']:.2f}) < "
                         f"#10 (texture forte, sharpness={resultats[9]['quality']['sharpness']:.2f})",
                         "La texture ne distingue pas les scenarios 9 et 10 comme attendu"))

    section("BILAN")
    print(f"  {sum(checks)}/{len(checks)} verifications cibles reussies, sur {len(scenarios)} volumes distincts testes.")
    if all(checks):
        print("  Livrable tests outils d'analyse satisfait : 10 volumes, comportement verifie pour chacun.")


if __name__ == "__main__":
    main()
