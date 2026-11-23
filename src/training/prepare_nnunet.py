"""
prepare_nnunet.py
=====================
Mois 3, premiere etape (guide §3.3-3.4) : convertit les corpus bruts vers
le format attendu par nnU-Net v2 (nnUNet_raw/DatasetXXX_Nom/{imagesTr,
labelsTr,imagesTs,labelsTs}/ + dataset.json), pour UN organe cible a la
fois (--organ kidney|bladder|prostate).

CORPUS UTILISES, PAR ORGANE :
  - kidney   : AMOS22 (sous-ensemble CT uniquement -- voir plus bas),
               C4KC-KiTS, FLARE22. Legendes de classes officielles,
               deja confirmees empiriquement sur ce depot (inspect_labels.py) :
                 AMOS22  : classe 2 = rein droit, 3 = rein gauche
                 FLARE22 : classe 2 = rein droit, 13 = rein gauche
                 KiTS    : masque a 2 canaux (droit/gauche) -- combine_kidney_channels()
  - bladder  : AMOS22 uniquement (seul corpus avec ce label -- classe 14)
  - prostate : AMOS22 uniquement (seul corpus avec ce label -- classe 15,
               "prostate/uterus" dans la legende officielle AMOS, car la
               cohorte inclut des patientes -- limitation documentee,
               non filtree ici)

BTCV EXCLU DELIBEREMENT (pas un oubli) :
  explore_btcv.py documente deja (voir son docstring) que (1) la
  correspondance image/label de BTCV n'a JAMAIS ete verifiee formellement
  (appariement par numero de fichier, pas par identifiant patient reel) et
  (2) les classes reellement observees vont jusqu'a 14 et sautent plusieurs
  valeurs -- incompatible avec la legende standard Synapse a 13 organes
  (1-13 seulement). Entrainer un modele sur des labels dont on ne sait pas
  avec certitude qu'ils correspondent au bon organe, sans le temps de
  verifier manuellement sous 3D Slicer (hors budget avant la soutenance de
  fin novembre), serait une erreur methodologique silencieuse pire que de
  s'en passer. AMOS22+KiTS+FLARE22 suffisent largement en volume (240+208+50
  cas) pour un pool rein credible. A mentionner explicitement dans le
  memoire (Chapitre 2, limites methodologiques) comme un choix assume.

MODALITE : seul AMOS22 melange CT/IRM -- restreint au sous-ensemble CT
(via explore_resolution.guess_modality, deja valide empiriquement) pour
rester coherent avec KiTS/FLARE22 (100% CT) et avec les seuils HU deja
codes dans preprocessing_agent.py. Les cas IRM d'AMOS22 restent
disponibles pour une extension future (dataset nnU-Net separe), non
traites ici faute de temps.

SPLIT TRAIN/TEST : une fraction (--val-fraction, defaut 0.15) de CHAQUE
corpus est mise de cote AVANT toute conversion, dans imagesTs/labelsTs --
jamais vue par nnU-Net pendant l'entrainement/la validation croisee interne
(qui ne porte que sur imagesTr/labelsTr). C'est notre propre jeu de test
final, pour evaluation.py (Mois 4). labelsTs n'est pas une convention
nnU-Net standard (nnU-Net n'exige pas de labels pour imagesTs) mais on les
garde en parallele pour calculer nos propres metriques (Dice, etc.).

ATTENTION -- A croiser avec leakage_report.txt (check_leakage.py) avant de
faire confiance a ce split : ce script ne revérifie PAS lui-meme les fuites
potentielles entre corpus (deja un script dedie, voir son docstring).

Usage :
    python prepare_nnunet.py --root "C:\\...\\Datasets" --organ kidney --dry-run
    python prepare_nnunet.py --root "C:\\...\\Datasets" --organ kidney --limit 5
    python prepare_nnunet.py --root "C:\\...\\Datasets" --organ kidney
    python prepare_nnunet.py --root "C:\\...\\Datasets" --organ bladder
    python prepare_nnunet.py --root "C:\\...\\Datasets" --organ prostate
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import traceback
from pathlib import Path

import numpy as np
import nibabel as nib

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "data"))
sys.path.insert(0, str(REPO_ROOT / "src" / "data" / "exploration"))

from dataset_utils import (  # noqa: E402
    list_amos_pairs, list_kits_patients, list_flare_pairs, combine_kidney_channels,
)
from explore_resolution import guess_modality  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "nnUNet_raw"

# classes officielles confirmees (voir docstring) -- jamais a modifier sans
# re-verifier via inspect_labels.py
AMOS_KIDNEY = {2, 3}
AMOS_BLADDER = {14}
AMOS_PROSTATE = {15}
FLARE_KIDNEY = {2, 13}

DATASET_IDS = {"kidney": 1, "bladder": 2, "prostate": 3}
DATASET_NAMES = {"kidney": "Kidney", "bladder": "Bladder", "prostate": "Prostate"}


def _isin_mask(label_arr: np.ndarray, classes: set) -> np.ndarray:
    return np.isin(label_arr, list(classes)).astype(np.uint8)


# ------------------------------------------------------------------
# Collecte des cas par organe -- chaque entree porte sa propre fonction
# de binarisation (label_fn), car la legende differe par corpus.
# ------------------------------------------------------------------

def collect_cases(organ: str, root: Path, limit: int = None) -> list:
    cases = []

    if organ == "kidney":
        amos_pairs = [p for p in list_amos_pairs(root) if guess_modality(p["image_path"]) == "CT"]
        if limit:
            amos_pairs = amos_pairs[:limit]
        for p in amos_pairs:
            cases.append({"corpus": "AMOS22", "case_id": f"AMOS_{p['case_id'].split('.')[0]}",
                          "image_path": p["image_path"], "label_path": p["label_path"],
                          "label_fn": lambda arr: _isin_mask(arr, AMOS_KIDNEY), "is_4d_label": False})

        kits_patients = list_kits_patients(root)
        if limit:
            kits_patients = kits_patients[:limit]
        for p in kits_patients:
            cases.append({"corpus": "KiTS", "case_id": f"KITS_{p['patient_id']}",
                          "image_path": p["image_paths"][0], "label_path": p["label_path"],
                          "label_fn": combine_kidney_channels, "is_4d_label": True})

        flare_pairs = [p for p in list_flare_pairs(root) if p["valid"]]
        if limit:
            flare_pairs = flare_pairs[:limit]
        for p in flare_pairs:
            cases.append({"corpus": "FLARE22", "case_id": f"FLARE_{p['case_id']}",
                          "image_path": p["image_path"], "label_path": p["label_path"],
                          "label_fn": lambda arr: _isin_mask(arr, FLARE_KIDNEY), "is_4d_label": False})

    elif organ in ("bladder", "prostate"):
        classes = AMOS_BLADDER if organ == "bladder" else AMOS_PROSTATE
        amos_pairs = [p for p in list_amos_pairs(root) if guess_modality(p["image_path"]) == "CT"]
        if limit:
            amos_pairs = amos_pairs[:limit]
        for p in amos_pairs:
            cases.append({"corpus": "AMOS22", "case_id": f"AMOS_{p['case_id'].split('.')[0]}",
                          "image_path": p["image_path"], "label_path": p["label_path"],
                          "label_fn": lambda arr, c=classes: _isin_mask(arr, c), "is_4d_label": False})
    else:
        raise ValueError(f"organe inconnu : {organ!r} (attendu : kidney, bladder, prostate)")

    return cases


# ------------------------------------------------------------------
# Conversion d'un cas
# ------------------------------------------------------------------

def convert_case(case: dict, out_images_dir: Path, out_labels_dir: Path) -> dict:
    """
    Convertit UN cas vers le format nnU-Net. Renvoie un petit rapport
    {ok, n_voxels_organe, erreur} -- jamais d'exception laissee remonter
    (voir boucle appelante : un cas corrompu ne doit pas arreter tout le lot,
    meme principe deja applique dans preprocessing_agent.main()).
    """
    case_id = case["case_id"]
    try:
        img_nii = nib.load(str(case["image_path"]))
        image = np.asarray(img_nii.dataobj, dtype=np.float32)

        lbl_nii = nib.load(str(case["label_path"]))
        lbl_raw = np.asarray(lbl_nii.dataobj, dtype=np.float32)
        binary = case["label_fn"](lbl_raw).astype(np.uint8)

        if binary.shape != image.shape:
            return {"ok": False, "n_voxels_organe": 0,
                    "erreur": f"formes incompatibles image={image.shape} label={binary.shape}"}

        n_voxels = int(binary.sum())
        if n_voxels == 0:
            return {"ok": False, "n_voxels_organe": 0,
                    "erreur": "masque organe vide apres binarisation -- cas ecarte"}

        nib.save(nib.Nifti1Image(image, img_nii.affine), out_images_dir / f"{case_id}_0000.nii.gz")
        nib.save(nib.Nifti1Image(binary, img_nii.affine), out_labels_dir / f"{case_id}.nii.gz")
        return {"ok": True, "n_voxels_organe": n_voxels, "erreur": None}

    except Exception as e:
        return {"ok": False, "n_voxels_organe": 0, "erreur": f"{type(e).__name__}: {e}"}


# ------------------------------------------------------------------
# dataset.json (format nnU-Net v2)
# ------------------------------------------------------------------

def write_dataset_json(dataset_dir: Path, organ: str, num_training: int) -> None:
    import json
    content = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, organ: 1},
        "numTraining": num_training,
        "file_ending": ".nii.gz",
    }
    with open(dataset_dir / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)


# ------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Convertit les corpus bruts vers le format nnU-Net v2")
    parser.add_argument("--root", type=str, required=True, help="Dossier racine Datasets/")
    parser.add_argument("--organ", type=str, required=True, choices=["kidney", "bladder", "prostate"])
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT),
                         help=f"Dossier nnUNet_raw de sortie (defaut {DEFAULT_OUTPUT})")
    parser.add_argument("--dataset-id", type=int, default=None,
                         help="ID numerique nnU-Net (defaut : mapping fixe par organe, voir DATASET_IDS)")
    parser.add_argument("--limit", type=int, default=None,
                         help="Plafonne le nombre de cas PAR CORPUS (test rapide avant lancement complet)")
    parser.add_argument("--val-fraction", type=float, default=0.15,
                         help="Fraction de chaque corpus mise de cote comme test final (imagesTs/labelsTs)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true",
                         help="N'ecrit rien sur le disque -- affiche seulement les comptes par corpus/split")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"[ERREUR] {root} n'existe pas.")
        return

    dataset_id = args.dataset_id if args.dataset_id is not None else DATASET_IDS[args.organ]
    organ_name = DATASET_NAMES[args.organ]
    dataset_dir = Path(args.output) / f"Dataset{dataset_id:03d}_{organ_name}"

    print("#" * 78)
    print(f"#  Preparation nnU-Net -- organe : {args.organ}  ->  {dataset_dir.name}")
    print("#" * 78)

    cases = collect_cases(args.organ, root, limit=args.limit)
    if not cases:
        print("[ERREUR] Aucun cas trouve -- verifie --root et la structure Datasets/.")
        return

    by_corpus = {}
    for c in cases:
        by_corpus.setdefault(c["corpus"], []).append(c)
    print("\nCas trouves par corpus :")
    for corpus, lst in by_corpus.items():
        print(f"  {corpus:10s} : {len(lst)} cas")
    print(f"  TOTAL      : {len(cases)} cas")

    # split train/test PAR CORPUS (pas global) -- garde la proportion de
    # chaque source dans les deux ensembles, evite qu'un corpus entier
    # disparaisse du test final par hasard de tirage
    rng = random.Random(args.seed)
    train_cases, test_cases = [], []
    for corpus, lst in by_corpus.items():
        shuffled = lst[:]
        rng.shuffle(shuffled)
        n_test = max(1, round(len(shuffled) * args.val_fraction)) if len(shuffled) > 1 else 0
        test_cases.extend(shuffled[:n_test])
        train_cases.extend(shuffled[n_test:])

    print(f"\nSplit (seed={args.seed}, val_fraction={args.val_fraction}) : "
          f"{len(train_cases)} train (imagesTr) / {len(test_cases)} test (imagesTs, non vu par nnU-Net)")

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
                  f"{report['n_voxels_organe']:>10d} voxels organe"
                  + (f" -- {report['erreur']}" if report["erreur"] else ""))
            if report["ok"]:
                if split_name == "train":
                    n_ok_tr += 1
                else:
                    n_ok_ts += 1
            manifest_rows.append({
                "case_id": c["case_id"], "corpus": c["corpus"], "split": split_name,
                "ok": report["ok"], "n_voxels_organe": report["n_voxels_organe"],
                "erreur": report["erreur"] or "", "src_image": str(c["image_path"]),
                "src_label": str(c["label_path"]),
            })

    write_dataset_json(dataset_dir, args.organ, n_ok_tr)

    manifest_path = dataset_dir / "manifest_conversion.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\n" + "#" * 78)
    print(f"#  BILAN : {n_ok_tr} cas convertis dans imagesTr/, {n_ok_ts} dans imagesTs/")
    print(f"#  dataset.json ecrit : {dataset_dir / 'dataset.json'}")
    print(f"#  manifeste (tracabilite, a croiser avec leakage_report.txt) : {manifest_path}")
    print("#" * 78)


if __name__ == "__main__":
    main()
