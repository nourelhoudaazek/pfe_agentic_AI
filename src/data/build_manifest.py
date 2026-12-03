"""
build_manifest.py
====================
Construit le manifeste consolidé des 4 corpus : un fichier JSON listant
chaque cas exploitable, sa source, ses chemins réels, et les classes
annotées par cette source -- l'information nécessaire à la fonction de
coût masquée lors de l'entraînement Phase 1 (labels partiels, voir
l'architecture guide §1.3) et à l'assemblage nnU-Net (§1.4).

Ce script NE COPIE AUCUN FICHIER -- il se contente de lister et de
vérifier. La copie effective vers le format nnU-Net est le rôle de
prepare_nnunet.py (prochaine étape).

Usage :
    python build_manifest.py --root "C:\\chemin\\vers\\Datasets" --output manifest.json
"""

import argparse
import json
from pathlib import Path

from dataset_utils import (
    list_amos_pairs, list_kits_patients, list_flare_pairs, list_btcv_pairs,
)

# Classes annotées PAR CORPUS (pas par cas individuel), telles que
# confirmées pendant l'exploration. À utiliser pour la fonction de coût
# masquée : un corpus ne doit être pénalisé que sur les classes qu'il
# annote réellement.
ANNOTATED_CLASSES_BY_SOURCE = {
    "amos22": ["background", "kidney_right", "kidney_left", "bladder", "prostate_uterus",
               "spleen", "liver", "stomach", "gallbladder", "esophagus", "aorta",
               "postcava", "pancreas", "adrenal_right", "adrenal_left", "duodenum"],
    "kits": ["background", "kidney"],  # binaire -- PAS de tumeur (voir §3.5)
    "flare22": ["background", "kidney", "liver", "spleen"],  # à confirmer une fois les labels réparés
    "btcv": ["background", "kidney", "liver", "spleen"],  # 10 classes confirmées, noms à finaliser
}


def build_amos_entries(root: Path) -> list:
    pairs = list_amos_pairs(root)
    entries = []
    for pair in pairs:
        entries.append({
            "case_id": f"amos_{pair['case_id']}",
            "source": "amos22",
            "image_path": str(pair["image_path"]),
            "label_path": str(pair["label_path"]),
            "annotated_classes": ANNOTATED_CLASSES_BY_SOURCE["amos22"],
            "status": "ok",
        })
    return entries


def build_kits_entries(root: Path) -> list:
    patients = list_kits_patients(root)
    entries = []
    for patient in patients:
        entries.append({
            "case_id": f"kits_{patient['patient_id']}",
            "source": "kits",
            # Une image par phase disponible -- l'assemblage nnU-Net devra
            # choisir laquelle utiliser (ou les traiter comme des cas séparés).
            "image_paths": [str(p) for p in patient["image_paths"]],
            "n_phases": patient["n_phases"],
            "label_path": str(patient["label_path"]),
            "label_note": "2 canaux (rein D/G) sur le dernier axe -- combiner par OU logique",
            "annotated_classes": ANNOTATED_CLASSES_BY_SOURCE["kits"],
            "status": "ok_phase1_only",  # pas de tumeur -> insuffisant pour Phase 2
        })
    return entries


def build_flare_entries(root: Path) -> list:
    pairs = list_flare_pairs(root, check_content=True)
    entries = []
    for pair in pairs:
        status = "ok" if pair["valid"] else "blocked_empty_label"
        entries.append({
            "case_id": f"flare_{pair['case_id']}",
            "source": "flare22",
            "image_path": str(pair["image_path"]),
            "label_path": str(pair["label_path"]),
            "annotated_classes": ANNOTATED_CLASSES_BY_SOURCE["flare22"],
            "status": status,
        })
    return entries


def build_btcv_entries(root: Path) -> list:
    pairs = list_btcv_pairs(root)
    entries = []
    for pair in pairs:
        entries.append({
            "case_id": f"btcv_{pair['case_id']}",
            "source": "btcv",
            "image_path": str(pair["image_path"]),
            "label_path": str(pair["label_path"]),
            "label_note": "valeurs à corriger : classe = round(valeur / 16)",
            "annotated_classes": ANNOTATED_CLASSES_BY_SOURCE["btcv"],
            "status": "ok_pairing_unverified",
        })
    return entries


def main():
    parser = argparse.ArgumentParser(description="Construit le manifeste consolidé des 4 corpus")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--output", type=str, default="manifest.json")
    args = parser.parse_args()
    root = Path(args.root)
    assert root.exists(), f"Dossier introuvable : {root}"

    print("Construction du manifeste...")
    all_entries = []
    all_entries += build_amos_entries(root)
    print(f"  AMOS22  : {len(all_entries)} entrées cumulées")
    n_before = len(all_entries)
    all_entries += build_kits_entries(root)
    print(f"  KiTS    : +{len(all_entries) - n_before} entrées")
    n_before = len(all_entries)
    all_entries += build_flare_entries(root)
    print(f"  FLARE22 : +{len(all_entries) - n_before} entrées")
    n_before = len(all_entries)
    all_entries += build_btcv_entries(root)
    print(f"  BTCV    : +{len(all_entries) - n_before} entrées")

    n_ok = sum(1 for e in all_entries if e["status"].startswith("ok"))
    n_blocked = sum(1 for e in all_entries if e["status"] == "blocked_empty_label")

    manifest = {
        "total_entries": len(all_entries),
        "n_ready": n_ok,
        "n_blocked": n_blocked,
        "annotated_classes_by_source": ANNOTATED_CLASSES_BY_SOURCE,
        "entries": all_entries,
    }

    Path(args.output).write_text(json.dumps(manifest, indent=2))

    print("\n" + "=" * 60)
    print(f"Manifeste écrit : {args.output}")
    print(f"  Total : {len(all_entries)} cas")
    print(f"  Prêts : {n_ok}")
    print(f"  Bloqués (label vide) : {n_blocked}")
    print("=" * 60)
    if n_blocked:
        print(f"\n{n_blocked} cas FLARE22 restent bloqués -- retélécharge les labels")
        print("puis relance ce script pour mettre à jour le manifeste.")


if __name__ == "__main__":
    main()