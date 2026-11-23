"""
prepare_nnunet_phase1.py
=============================
Mois 3, Phase 1 (guide §3.3.1) : convertit AMOS22 + FLARE22 + BTCV vers UN
SEUL dataset nnU-Net v2 multi-organes (nnUNet_raw/Dataset001_MultiOrgan/),
pour l'entrainement general ("le modele apprend a segmenter tous les
organes abdominaux", objectif Dice moyen > 0.85).

LEGENDE CIBLE (= legende officielle AMOS22, la plus complete des 3) :
    1 spleen        6 liver          11 right_adrenal_gland
    2 right_kidney  7 stomach        12 left_adrenal_gland
    3 left_kidney   8 aorta          13 duodenum
    4 gallbladder   9 postcava(IVC)  14 bladder
    5 esophagus    10 pancreas       15 prostate_uterus

Chaque corpus utilise SA PROPRE numerotation de classes -- confirmee
empiriquement via inspect_labels.py (voir RAPPORT_LEGENDES ci-dessous)
avant d'ecrire ce script, pas supposee :
    AMOS22  : classes 0-15, deja = legende cible (remap = identite)
    FLARE22 : classes 0-13, legende officielle FLARE22 (remap_flare)
    BTCV    : classes OBSERVEES = {0,1,2,3,4,5,8,10,12,14} seulement --
              PAS la legende Synapse standard complete (1-13) : le foie
              (classe 6) et l'estomac (classe 7) sont absents de 100%
              des 20 cas inspectes, ce qui est biologiquement implausible
              pour un scanner abdominal et confirme empiriquement le doute
              deja documente dans dataset_utils.list_btcv_pairs() sur la
              fiabilite de l'appariement image/label de ce corpus
              ("pairing_verified": False, jamais verifie sous 3D Slicer).

DECISION FINALE (2026-11-06) -- BTCV EXCLU, preuve technique a l'appui,
pas seulement un doute theorique :
  1. Legende de classes non standard (voir plus haut : foie/estomac
     absents de 100% des cas).
  2. EN PLUS, et plus grave : la forme du fichier label ne correspond
     PAS a celle de l'image -- ecart exactement x4 sur un axe
     (ex. image (512,512,147), label (588,512,512), 588 = 147*4), observe
     sur TOUS les cas testes (3/3). Deux hypotheses de reconstruction
     testees par superposition visuelle image+masque (voir
     btcv_slabs_check.png / btcv_interleave_check.png, generes le
     2026-11-06) : (a) 4 blocs contigus de Z coupes chacun, (b) 4 volumes
     entrelaces (stride 4). AUCUNE des deux ne produit de masque
     anatomiquement coherent avec l'image correspondante (juste du bruit
     eparse en bordure) -- confirme sur plusieurs profondeurs de coupe.
  Conclusion : le fichier label BTCV ne peut pas etre associe a son image
  par une transformation de forme simple, et aucune verite terrain
  n'existe pour trancher. Continuer aurait signifie inventer une
  correspondance non verifiee. BTCV est donc EXCLU de la Phase 1, malgre
  la demande initiale de l'utilisateur de suivre le guide a la lettre
  (le guide suppose implicitement des donnees exploitables, ce qui n'est
  pas le cas ici) -- A MENTIONNER EXPLICITEMENT au memoire (Chapitre 2,
  limites methodologiques) comme une limite de donnees prouvee, pas un
  choix de confort.

MODALITE : AMOS22 restreint au sous-ensemble CT (FLARE22/BTCV sont 100% CT).

SPLIT TRAIN/TEST : identique a prepare_nnunet.py -- fraction par corpus
mise de cote avant toute conversion (imagesTs/labelsTs), jamais vue par
nnU-Net, pour evaluation.py (Mois 4).

Usage :
    python prepare_nnunet_phase1.py --root "C:\\...\\Datasets" --dry-run
    python prepare_nnunet_phase1.py --root "C:\\...\\Datasets" --limit 5
    python prepare_nnunet_phase1.py --root "C:\\...\\Datasets"
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import nibabel as nib

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "data"))
sys.path.insert(0, str(REPO_ROOT / "src" / "data" / "exploration"))

from dataset_utils import (  # noqa: E402
    list_amos_pairs, list_flare_pairs, list_btcv_pairs, round_btcv_label,
)
from explore_resolution import guess_modality  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "nnUNet_raw"
DATASET_ID = 1
DATASET_NAME = "MultiOrgan"

TARGET_LABELS = {
    "background": 0, "spleen": 1, "right_kidney": 2, "left_kidney": 3,
    "gallbladder": 4, "esophagus": 5, "liver": 6, "stomach": 7, "aorta": 8,
    "postcava": 9, "pancreas": 10, "right_adrenal_gland": 11,
    "left_adrenal_gland": 12, "duodenum": 13, "bladder": 14,
    "prostate_uterus": 15,
}

# FLARE22 (legende officielle du challenge) -> legende cible (AMOS22)
FLARE_TO_TARGET = {
    0: 0, 1: 6, 2: 2, 3: 1, 4: 10, 5: 8, 6: 9, 7: 11, 8: 12, 9: 4,
    10: 5, 11: 7, 12: 13, 13: 3,
}

# BTCV (legende Synapse standard, APRES round_btcv_label) -> legende cible
# -- seules les classes empiriquement confirmees (voir docstring) sont
# mappees vers un organe reel ; 10 et 14 -> fond (voir justification ci-dessus)
BTCV_TO_TARGET = {
    0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9,
    10: 0, 11: 10, 12: 11, 13: 12, 14: 0,
}


def _remap(label_arr: np.ndarray, mapping: dict) -> np.ndarray:
    out = np.zeros_like(label_arr, dtype=np.uint8)
    for raw_val, target_val in mapping.items():
        if raw_val == 0 or target_val == 0:
            continue
        out[label_arr == raw_val] = target_val
    return out


def _remap_identity(label_arr: np.ndarray) -> np.ndarray:
    return np.clip(np.round(label_arr), 0, 15).astype(np.uint8)


def _remap_flare(label_arr: np.ndarray) -> np.ndarray:
    return _remap(np.round(label_arr).astype(np.int32), FLARE_TO_TARGET)


def _remap_btcv(label_arr: np.ndarray) -> np.ndarray:
    corrected = round_btcv_label(label_arr)  # corrige le facteur x16 d'abord
    return _remap(corrected.astype(np.int32), BTCV_TO_TARGET)


# ------------------------------------------------------------------
# Collecte des cas
# ------------------------------------------------------------------

def collect_cases(root: Path, limit: int = None) -> list:
    cases = []

    amos_pairs = [p for p in list_amos_pairs(root) if guess_modality(p["image_path"]) == "CT"]
    if limit:
        amos_pairs = amos_pairs[:limit]
    for p in amos_pairs:
        cases.append({"corpus": "AMOS22", "case_id": f"AMOS_{p['case_id'].split('.')[0]}",
                      "image_path": p["image_path"], "label_path": p["label_path"],
                      "remap_fn": _remap_identity})

    flare_pairs = [p for p in list_flare_pairs(root) if p["valid"]]
    if limit:
        flare_pairs = flare_pairs[:limit]
    for p in flare_pairs:
        cases.append({"corpus": "FLARE22", "case_id": f"FLARE_{p['case_id']}",
                      "image_path": p["image_path"], "label_path": p["label_path"],
                      "remap_fn": _remap_flare})

    # BTCV EXCLU -- voir docstring (ecart de forme x4 image/label confirme
    # sur 3/3 cas testes, aucune reconstruction plausible trouvee).

    return cases


# ------------------------------------------------------------------
# Conversion d'un cas
# ------------------------------------------------------------------

def convert_case(case: dict, out_images_dir: Path, out_labels_dir: Path) -> dict:
    case_id = case["case_id"]
    try:
        img_nii = nib.load(str(case["image_path"]))
        image = np.asarray(img_nii.dataobj, dtype=np.float32)
        while image.ndim > 3:
            image = image[..., 0]

        lbl_nii = nib.load(str(case["label_path"]))
        lbl_raw = np.asarray(lbl_nii.dataobj, dtype=np.float32)
        while lbl_raw.ndim > 3:
            lbl_raw = lbl_raw[..., 0]

        remapped = case["remap_fn"](lbl_raw)

        if remapped.shape != image.shape:
            return {"ok": False, "n_voxels_organes": 0, "n_classes": 0,
                     "erreur": f"formes incompatibles image={image.shape} label={remapped.shape}"}

        n_voxels = int((remapped > 0).sum())
        n_classes = int(len(np.unique(remapped)) - 1)  # hors fond
        if n_voxels == 0:
            return {"ok": False, "n_voxels_organes": 0, "n_classes": 0,
                     "erreur": "aucun organe cible apres remapping -- cas ecarte"}

        nib.save(nib.Nifti1Image(image, img_nii.affine), out_images_dir / f"{case_id}_0000.nii.gz")
        nib.save(nib.Nifti1Image(remapped, img_nii.affine), out_labels_dir / f"{case_id}.nii.gz")
        return {"ok": True, "n_voxels_organes": n_voxels, "n_classes": n_classes, "erreur": None}

    except Exception as e:
        return {"ok": False, "n_voxels_organes": 0, "n_classes": 0, "erreur": f"{type(e).__name__}: {e}"}


def write_dataset_json(dataset_dir: Path, num_training: int) -> None:
    import json
    content = {
        "channel_names": {"0": "CT"},
        "labels": TARGET_LABELS,
        "numTraining": num_training,
        "file_ending": ".nii.gz",
    }
    with open(dataset_dir / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="Phase 1 : AMOS22+FLARE22+BTCV -> nnU-Net multi-organes")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--limit", type=int, default=None,
                         help="Plafonne le nombre de cas PAR CORPUS (test rapide)")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"[ERREUR] {root} n'existe pas.")
        return

    dataset_dir = Path(args.output) / f"Dataset{DATASET_ID:03d}_{DATASET_NAME}"

    print("#" * 78)
    print(f"#  Preparation nnU-Net -- PHASE 1 multi-organes -> {dataset_dir.name}")
    print("#" * 78)

    cases = collect_cases(root, limit=args.limit)
    if not cases:
        print("[ERREUR] Aucun cas trouve -- verifie --root.")
        return

    by_corpus = {}
    for c in cases:
        by_corpus.setdefault(c["corpus"], []).append(c)
    print("\nCas trouves par corpus :")
    for corpus, lst in by_corpus.items():
        print(f"  {corpus:10s} : {len(lst)} cas")
    print(f"  TOTAL      : {len(cases)} cas")

    rng = random.Random(args.seed)
    train_cases, test_cases = [], []
    for corpus, lst in by_corpus.items():
        shuffled = lst[:]
        rng.shuffle(shuffled)
        n_test = max(1, round(len(shuffled) * args.val_fraction)) if len(shuffled) > 1 else 0
        test_cases.extend(shuffled[:n_test])
        train_cases.extend(shuffled[n_test:])

    print(f"\nSplit (seed={args.seed}, val_fraction={args.val_fraction}) : "
          f"{len(train_cases)} train (imagesTr) / {len(test_cases)} test (imagesTs)")

    if args.dry_run:
        print("\n[DRY-RUN] Rien n'a ete ecrit sur le disque.")
        return

    images_tr = dataset_dir / "imagesTr"
    labels_tr = dataset_dir / "labelsTr"
    images_ts = dataset_dir / "imagesTs"
    labels_ts = dataset_dir / "labelsTs"
    for d in (images_tr, labels_tr, images_ts, labels_ts):
        d.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    n_ok_tr, n_ok_ts = 0, 0

    for split_name, split_cases, img_dir, lbl_dir in (
        ("train", train_cases, images_tr, labels_tr),
        ("test", test_cases, images_ts, labels_ts),
    ):
        print(f"\n--- Conversion split '{split_name}' ({len(split_cases)} cas) ---")
        for c in split_cases:
            report = convert_case(c, img_dir, lbl_dir)
            status = "OK" if report["ok"] else "ECARTE"
            print(f"  [{status}] {c['corpus']:8s} {c['case_id']:30s} "
                  f"{report['n_voxels_organes']:>10d} voxels, {report['n_classes']} classes"
                  + (f" -- {report['erreur']}" if report["erreur"] else ""))
            if report["ok"]:
                if split_name == "train":
                    n_ok_tr += 1
                else:
                    n_ok_ts += 1
            manifest_rows.append({
                "case_id": c["case_id"], "corpus": c["corpus"], "split": split_name,
                "ok": report["ok"], "n_voxels_organes": report["n_voxels_organes"],
                "n_classes": report["n_classes"], "erreur": report["erreur"] or "",
                "src_image": str(c["image_path"]), "src_label": str(c["label_path"]),
            })

    write_dataset_json(dataset_dir, n_ok_tr)

    manifest_path = dataset_dir / "manifest_conversion.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\n" + "#" * 78)
    print(f"#  BILAN : {n_ok_tr} cas convertis dans imagesTr/, {n_ok_ts} dans imagesTs/")
    print(f"#  dataset.json ecrit : {dataset_dir / 'dataset.json'}")
    print(f"#  manifeste : {manifest_path}")
    print("#" * 78)


if __name__ == "__main__":
    main()
