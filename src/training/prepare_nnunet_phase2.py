"""
prepare_nnunet_phase2.py
=============================
Mois 3, Phase 2 (guide §3.3.1) : fine-tuning specialise sur le rein ET la
tumeur, a partir du modele general de la Phase 1. Convertit C4KC-KiTS vers
nnUNet_raw/Dataset002_KidneyFinetune/ (segmentation 3 classes : fond/rein/
tumeur).

CORRECTION (2026-11-17, voir Decision 30/31 du journal) : la decision du
2026-11-06 ci-dessous etait basee sur une verification incomplete (le
masque C4KC-KiTS a 2 canaux avait ete lu comme un seul volume aplati,
masquant le fait que les 2 canaux sont en realite REIN (canal 0) et
TUMEUR (canal 1), pas "rein droit/gauche" comme suppose a l'epoque).
Confirmation : voxels tumeur presents et plausibles sur plusieurs cas
(KiTS-00000 : 18491 voxels, coherent avec kits19 officiel ; KiTS-00021 :
6993 ; KiTS-00024 : 51442), verification visuelle sur CT (masse renale
heterogene correspondant exactement au masque, voir
memoire/journal_decisions_mois3/figures/verification_tumeur_visuelle.png).
L'objectif complet du guide (Dice rein >= 0.90 ET Dice tumeur >= 0.80)
est donc de nouveau possible avec les donnees locales deja presentes --
AUCUN telechargement externe necessaire.

Ancienne decision (2026-11-06, maintenue ici pour tracabilite) : "le
C4KC-KiTS reellement present dans ce depot (verifie sur 8 patients :
masque a 2 canaux strictement binaires 0/1, aucune 3e classe) est la
cohorte TCIA de DONNEURS RENAUX VIVANTS... objectif tumeur retire" --
CETTE CONCLUSION ETAIT INCORRECTE, voir correction ci-dessus.

Usage :
    python prepare_nnunet_phase2.py --root "C:\\...\\Datasets" --dry-run
    python prepare_nnunet_phase2.py --root "C:\\...\\Datasets" --limit 5
    python prepare_nnunet_phase2.py --root "C:\\...\\Datasets"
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

from dataset_utils import list_kits_patients, split_kidney_tumor_channels  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "nnUNet_raw"
DATASET_ID = 2
DATASET_NAME = "KidneyFinetune"


def collect_cases(root: Path, limit: int = None) -> list:
    """
    CORRECTION 2026-11-06 : chaque patient C4KC-KiTS a PLUSIEURS phases
    d'image (scan "three_phase_abdomen" -- a/b/c, voir metadonnees DICOM
    deja documentees dans prepare_nnunet_phase2.py). list_kits_patients()
    renvoie toutes les phases dans "image_paths" SANS garantir un ordre
    correspondant au label. Prendre image_paths[0] en aveugle (version
    precedente) causait 67/208 cas (32%) rejetes pour incompatibilite de
    forme (ex. image 44 coupes vs label 99 -- un ratio IRREGULIER, pas un
    facteur constant comme le probleme BTCV -- ce qui confirme que c'est
    juste la mauvaise phase choisie, pas une corruption de donnees).
    On garde maintenant TOUTES les phases par patient ; convert_case()
    choisit celle dont le nombre de coupes correspond reellement au label.
    """
    patients = list_kits_patients(root)
    if limit:
        patients = patients[:limit]
    return [{"corpus": "KiTS", "case_id": f"KITS_{p['patient_id']}",
             "image_paths": p["image_paths"], "label_path": p["label_path"]}
            for p in patients]


def _n_slices(path) -> int:
    """Lit uniquement l'en-tete NIfTI (pas les voxels) -- rapide."""
    return nib.load(str(path)).header.get_data_shape()[2]


def convert_case(case: dict, out_images_dir: Path, out_labels_dir: Path) -> dict:
    case_id = case["case_id"]
    try:
        lbl_nii = nib.load(str(case["label_path"]))
        label_n_slices = lbl_nii.header.get_data_shape()[2]

        # CORRECTION (2026-11-19, voir Decision 36) : en cas d'ambiguite (plusieurs
        # phases ayant le meme nombre de coupes que le label), preferer la phase 'b'
        # (arterielle) -- c'est la phase sur laquelle TCIA documente que la
        # segmentation C4KC-KiTS a ete dessinee (deja confirme visuellement,
        # verification_tumeur_visuelle.png). L'ancienne version prenait la premiere
        # correspondance dans l'ordre de decouverte du filesystem (souvent 'a' ou
        # 'c', pas forcement 'b') -- analyse post-hoc sur les 36 cas de validation
        # Phase 2 : Dice tumeur moyen par phase reellement utilisee = b:0.834,
        # a:0.719, c:0.420, confirmant que les cas tombes sur 'c' (ou 'a' au lieu de
        # 'b' quand ambigu) sont nettement moins bons. 19/208 patients (9%) sont
        # concernes par cette ambiguite.
        chosen_image_path = None
        candidate_counts = []
        matching = []
        for cand in case["image_paths"]:
            n = _n_slices(cand)
            candidate_counts.append(n)
            if n == label_n_slices:
                matching.append(cand)
        if matching:
            preferred = [c for c in matching if c.name[-5] == "b"]
            chosen_image_path = preferred[0] if preferred else matching[0]
        if chosen_image_path is None:
            return {"ok": False, "n_voxels_rein": 0, "n_voxels_tumeur": 0, "chosen_image_path": "",
                    "erreur": f"aucune phase d'image ne correspond au label "
                              f"(label={label_n_slices} coupes, phases disponibles={candidate_counts})"}

        img_nii = nib.load(str(chosen_image_path))
        image = np.asarray(img_nii.dataobj, dtype=np.float32)
        while image.ndim > 3:
            image = image[..., 0]

        lbl_raw = np.asarray(lbl_nii.dataobj, dtype=np.float32)
        multiclass = split_kidney_tumor_channels(lbl_raw).astype(np.uint8)

        if multiclass.shape != image.shape:
            return {"ok": False, "n_voxels_rein": 0, "n_voxels_tumeur": 0,
                    "chosen_image_path": str(chosen_image_path),
                    "erreur": f"formes incompatibles image={image.shape} label={multiclass.shape}"}

        n_rein = int((multiclass == 1).sum())
        n_tumeur = int((multiclass == 2).sum())
        if n_rein == 0 and n_tumeur == 0:
            return {"ok": False, "n_voxels_rein": 0, "n_voxels_tumeur": 0,
                    "erreur": "masque vide -- cas ecarte", "chosen_image_path": str(chosen_image_path)}

        nib.save(nib.Nifti1Image(image, img_nii.affine), out_images_dir / f"{case_id}_0000.nii.gz")
        nib.save(nib.Nifti1Image(multiclass, img_nii.affine), out_labels_dir / f"{case_id}.nii.gz")
        return {"ok": True, "n_voxels_rein": n_rein, "n_voxels_tumeur": n_tumeur, "erreur": None,
                "chosen_image_path": str(chosen_image_path)}

    except Exception as e:
        return {"ok": False, "n_voxels_rein": 0, "n_voxels_tumeur": 0,
                "erreur": f"{type(e).__name__}: {e}", "chosen_image_path": ""}


def write_dataset_json(dataset_dir: Path, num_training: int) -> None:
    import json
    content = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "kidney": 1, "tumor": 2},
        "numTraining": num_training,
        "file_ending": ".nii.gz",
    }
    with open(dataset_dir / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="Phase 2 : C4KC-KiTS -> nnU-Net fine-tuning rein")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--limit", type=int, default=None)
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
    print(f"#  Preparation nnU-Net -- PHASE 2 fine-tuning rein -> {dataset_dir.name}")
    print("#" * 78)

    cases = collect_cases(root, limit=args.limit)
    if not cases:
        print("[ERREUR] Aucun cas trouve -- verifie --root.")
        return
    print(f"\nCas trouves : {len(cases)} (C4KC-KiTS, rein + tumeur -- voir correction 2026-11-17 dans le docstring)")

    rng = random.Random(args.seed)
    shuffled = cases[:]
    rng.shuffle(shuffled)
    n_test = max(1, round(len(shuffled) * args.val_fraction))
    test_cases = shuffled[:n_test]
    train_cases = shuffled[n_test:]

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
            print(f"  [{status}] {c['case_id']:30s} rein={report['n_voxels_rein']:>9d} "
                  f"tumeur={report['n_voxels_tumeur']:>7d} voxels"
                  + (f" -- {report['erreur']}" if report["erreur"] else ""))
            if report["ok"]:
                if split_name == "train":
                    n_ok_tr += 1
                else:
                    n_ok_ts += 1
            manifest_rows.append({
                "case_id": c["case_id"], "corpus": c["corpus"], "split": split_name,
                "ok": report["ok"], "n_voxels_rein": report["n_voxels_rein"],
                "n_voxels_tumeur": report["n_voxels_tumeur"],
                "erreur": report["erreur"] or "", "src_image": report.get("chosen_image_path", ""),
                "n_phases_disponibles": len(c["image_paths"]),
                "src_label": str(c["label_path"]),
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
