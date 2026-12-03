"""
test_dataset_utils.py
========================
Teste directement chaque fonction de _dataset_utils.py sur tes VRAIES
données, avec des critères de réussite explicites 

Usage :
    python C:\\Users\\USER\\Desktop\\pfe_agentic_AI\\src\\data\\test_dataset_utils.py --root "C:\\Users\\USER\\Desktop\\Sujet 1 nour\\Datasets"
"""

import argparse
from pathlib import Path

from dataset_utils import (
    list_amos_pairs, list_kits_patients, combine_kidney_channels,
    list_flare_pairs, list_btcv_pairs, round_btcv_label,
)


def section(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def check(condition: bool, success_msg: str, fail_msg: str) -> bool:
    """Affiche un OK ou un ECHEC selon le résultat, et retourne le booléen tel quel."""
    if condition:
        print(f"  [OK]   {success_msg}")
    else:
        print(f"  [ECHEC] {fail_msg}")
    return condition


# ============================================================
# TEST 1 : AMOS22
# ============================================================
def test_amos(root: Path) -> bool:
    section("TEST 1 -- AMOS22 : list_amos_pairs()")
    pairs = list_amos_pairs(root)
    print(f"  {len(pairs)} paires trouvées")

    ok = check(len(pairs) > 0, "Au moins une paire trouvée",
               "Aucune paire -- vérifie le chemin --root et la présence du dossier Amos22")

    if pairs:
        p = pairs[0]
        print(f"  Exemple vérifié : case_id = {p['case_id']}")
        ok &= check(p["image_path"].exists(), "Le fichier image existe réellement sur le disque",
                    "Chemin image invalide")
        ok &= check(p["label_path"].exists(), "Le fichier label existe réellement sur le disque",
                    "Chemin label invalide")
        ok &= check(p["image_path"].stat().st_size > 0, "L'image n'est pas vide",
                    "Image à 0 octet -- problème réel à investiguer")
        ok &= check(p["label_path"].stat().st_size > 0, "Le label n'est pas vide",
                    "Label à 0 octet -- problème réel à investiguer")
    return ok


# ============================================================
# TEST 2 : KiTS
# ============================================================
def test_kits(root: Path) -> bool:
    section("TEST 2 -- KiTS : list_kits_patients() + combine_kidney_channels()")
    patients = list_kits_patients(root)
    print(f"  {len(patients)} patients complets trouvés")

    ok = check(len(patients) > 0, "Au moins un patient trouvé",
               "Aucun patient -- vérifie le chemin --root et la présence de C4KC-KiTS")

    if patients:
        p = patients[0]
        print(f"  Exemple vérifié : {p['patient_id']}, {p['n_phases']} phase(s) d'image")
        ok &= check(p["label_path"].exists(), "Le fichier de masque existe réellement",
                    "Chemin de masque invalide")
        for img in p["image_paths"]:
            ok &= check(img.exists(), f"La phase {img.name} existe réellement",
                        f"Phase {img.name} introuvable")

        import nibabel as nib
        vol4d = nib.load(str(p["label_path"])).get_fdata()
        print(f"  Forme réelle du masque : {vol4d.shape}")
        shape_ok = check(vol4d.ndim == 4 and vol4d.shape[-1] == 2,
                          "Forme 4D à 2 canaux (dernier axe) confirmée",
                          f"Forme inattendue {vol4d.shape} -- combine_kidney_channels échouera")
        ok &= shape_ok
        if shape_ok:
            combined = combine_kidney_channels(vol4d)
            classes = sorted(set(combined.flatten().tolist()))
            print(f"  Après combinaison des 2 canaux : forme {combined.shape}, classes = {classes}")
            ok &= check(classes == [0, 1] or classes == [0], "Masque binaire",
                        f"Classes inattendues {classes}")
    return ok


# ============================================================
# TEST 3 : FLARE22
# ============================================================
def test_flare(root: Path) -> bool:
    section("TEST 3 -- FLARE22 : list_flare_pairs()")
    pairs = list_flare_pairs(root, check_content=True)
    n_valid = sum(1 for p in pairs if p["valid"])
    n_invalid = len(pairs) - n_valid
    print(f"  {len(pairs)} paires trouvées ({n_valid} valides, {n_invalid} invalides)")

    ok = check(len(pairs) > 0, "Au moins une paire trouvée",
               "Aucune paire -- vérifie le chemin --root et la présence de Flare22Train")
    ok &= check(n_valid > 0, f"{n_valid} label(s) avec du contenu réel confirmé",
                "TOUS les labels sont vides")

    if n_invalid > 0:
        print(f"  ATTENTION : {n_invalid} cas encore signalés invalides")
        for p in pairs:
            if not p["valid"]:
                print(f"    - {p['case_id']} : {p['label_path']}")
    return ok


# ============================================================
# TEST 4 : BTCV
# ============================================================
def test_btcv(root: Path) -> bool:
    section("TEST 4 -- BTCV : list_btcv_pairs() + round_btcv_label()")
    pairs = list_btcv_pairs(root)
    print(f"  {len(pairs)} paires trouvées")

    ok = check(len(pairs) > 0, "Au moins une paire trouvée",
               "Aucune paire -- vérifie le chemin --root et la présence de BTCV")
    #ok &= check(all(p["pairing_verified"] is False for p in pairs),
                #"Le champ pairing_verified est bien présent sur toutes les entrées",
                #"Incohérence inattendue dans le champ pairing_verified")

    if pairs:
        import nibabel as nib
        import numpy as np
        p = pairs[0]
        print(f"  Exemple vérifié : {p['case_id']}")
        vol = nib.load(str(p["label_path"])).get_fdata()
        raw_classes = sorted(set(np.unique(vol).astype(int).tolist()))
        print(f"  Classes brutes (avant correction) : {raw_classes[:10]}"
              f"{'...' if len(raw_classes) > 10 else ''}")

        corrected = round_btcv_label(vol)
        corrected_classes = sorted(set(np.unique(corrected).tolist()))
        print(f"  Classes après correction /16       : {corrected_classes}")
        ok &= check(max(corrected_classes) < 20, "Les classes corrigées sont de petits entiers plausibles",
                    "Les classes corrigées restent grandes")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Teste chaque fonction de dataset_utils.py sur tes vraies données")
    parser.add_argument("--root", type=str, required=True)
    args = parser.parse_args()
    root = Path(args.root)

    if not root.exists():
        print(f"[ERREUR] Le chemin {root} n'existe pas. Vérifie --root.")
        return

    results = {
        "AMOS22": test_amos(root),
        "KiTS": test_kits(root),
        "FLARE22": test_flare(root),
        "BTCV": test_btcv(root),
    }

    section("BILAN FINAL")
    for name, ok in results.items():
        marker = "OK" if ok else "PROBLEME"
        print(f"  {name:10s} : {marker}")

    if all(results.values()):
        print("\n  Tous les tests sont passés. dataset_utils.py fonctionne correctement")
    else:
        print("\n  Au moins un test a échoué.")
        

if __name__ == "__main__":
    main()