"""
inspect_labels.py
====================
Inspecte les labels des 4 corpus (AMOS22, KiTS, FLARE22, BTCV) et
rapporte les classes RÉELLEMENT présentes dans chacun -- après avoir
appliqué les corrections nécessaires (combinaison des 2 canaux pour
KiTS, correction du facteur d'échelle x16 pour BTCV). Sans ces
corrections, cette inspection donnerait des résultats faux (déjà
rencontré : masques KiTS "vides" avant combinaison, classes BTCV à
16, 32, 48... avant division).

Usage :
    python inspect_labels.py --root "C:\\chemin\\vers\\Datasets"
    python inspect_labels.py --root "..." --sample 15
"""

import argparse
import sys
from pathlib import Path
from collections import Counter
import numpy as np
import nibabel as nib

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from dataset_utils import (
    list_amos_pairs, list_kits_patients, list_flare_pairs, list_btcv_pairs,
    combine_kidney_channels, round_btcv_label,
)


def inspect_corpus(name: str, label_paths: list, correction: str = None, sample: int = 15):
    print(f"\n{'=' * 70}")
    print(f"  {name} -- inspection de {min(sample, len(label_paths))}/{len(label_paths)} cas")
    print(f"{'=' * 70}")

    class_presence = Counter() #counter un dict qui compte des occurreces: sur combien de cas chaque classe apparaît
    n_inspected = 0
    for path in label_paths[:sample]:
        try:
            vol = nib.load(str(path)).get_fdata()
            if correction == "kits":
                vol = combine_kidney_channels(vol)
            elif correction == "btcv":
                vol = round_btcv_label(vol)
            classes_here = set(np.unique(vol).astype(int).tolist())
            for c in classes_here:
                class_presence[c] += 1
            n_inspected += 1
        except Exception as e:
            print(f"    [ATTENTION] {path.name} ignoré ({e})")

    if n_inspected == 0:
        print("  Aucun cas inspecté avec succès.")
        return set()

    print(f"  Classes trouvées (sur {n_inspected} cas inspectés) :")
    for c in sorted(class_presence.keys()):
        count = class_presence[c]
        pct = round(100 * count / n_inspected, 1)
        print(f"    classe {c:3d} : présente dans {count}/{n_inspected} cas ({pct}%)")

    return set(class_presence.keys())


def main():
    parser = argparse.ArgumentParser(description="Inspecte les classes réelles des 4 corpus")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--sample", type=int, default=15,
                         help="Nb de cas inspectés par corpus (défaut 15)")
    args = parser.parse_args()
    root = Path(args.root)

    if not root.exists():
        print(f"[ERREUR] {root} n'existe pas.")
        return

    print("#" * 74)
    print("#  Inspection des classes réelles -- 4 corpus")
    print("#" * 74)

    results = {}

    amos_pairs = list_amos_pairs(root)
    if amos_pairs:
        results["AMOS22"] = inspect_corpus(
            "AMOS22", [p["label_path"] for p in amos_pairs], correction=None, sample=args.sample)
    else:
        print("\n  AMOS22 : aucune paire trouvée -- vérifie --root.")

    kits_patients = list_kits_patients(root)
    if kits_patients:
        results["KiTS"] = inspect_corpus(
            "KiTS", [p["label_path"] for p in kits_patients], correction="kits", sample=args.sample)
    else:
        print("\n  KiTS : aucun patient trouvé -- vérifie --root.")

    flare_pairs = [p for p in list_flare_pairs(root, check_content=True) if p["valid"]]
    if flare_pairs:
        results["FLARE22"] = inspect_corpus(
            "FLARE22", [p["label_path"] for p in flare_pairs], correction=None, sample=args.sample)
    else:
        print("\n  FLARE22 : aucune paire valide trouvée -- vérifie --root.")

    btcv_pairs = list_btcv_pairs(root)
    if btcv_pairs:
        results["BTCV"] = inspect_corpus(
            "BTCV", [p["label_path"] for p in btcv_pairs], correction="btcv", sample=args.sample)
    else:
        print("\n  BTCV : aucune paire trouvée -- vérifie --root.")

    print("\n" + "#" * 74)
    print("#  RÉSUMÉ -- classes par corpus")
    print("#" * 74)
    for name, classes in results.items():
        print(f"  {name:10s} : {sorted(classes)}")


if __name__ == "__main__":
    main()