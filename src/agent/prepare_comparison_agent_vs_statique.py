"""
prepare_comparison_agent_vs_statique.py
=========================================
Prepare la partie "preprocessing" de l'Exp. 2 du guide (S3.4 : "Impact de
l'agent adaptatif", comparaison pipeline statique vs pipeline agentique).
Regenere, pour chaque cas deja traite par l'agent (agent_logs/*.json,
lot du 2026-11-14), DEUX volumes pretraites :

  1. "agent"    : rejoue EXACTEMENT la decision deja prise par l'agent
                  (parameters.tool_calls du log, applique directement via
                  agent_tools.py -- deterministe, pas de nouvel appel LLM,
                  aucun cout, aucune variabilite).
  2. "statique" : une politique FIXE, non-adaptative, la meme pour tous les
                  cas d'un meme couple (modalite, organe) -- pas de
                  detection d'artefact, pas d'escalade Reflexion, pas de
                  reglage au cas par cas. C'est le pipeline "sans agent"
                  auquel l'agent doit etre compare.

Choix de conception du pipeline statique (justification) : pour isoler ce
que l'agent apporte VRAIMENT (sa capacite a detecter/corriger un probleme
specifique a un cas -- bruit, artefact), le pipeline statique recoit le
MEME point de depart raisonnable (fenetre HU standard par organe, visible
dans agent_tools.HU_RANGES) plutot qu'un pipeline volontairement degrade.
Sans cela, un ecart de Dice mesure ensuite melangerait deux effets
(normalisation de base vs adaptation fine) au lieu d'isoler le second.

CORRECTION PHASE KiTS (voir Decision 36, prepare_nnunet_phase2.py) : les
cas KiTS de collecter_cas_reels() (test_Analyze_tools.py) prenaient
image_paths[0] en aveugle -- meme bug de phase que celui corrige en
Decision 36. Ce script reutilise la meme regle (preferer la phase 'b',
arterielle) pour ne pas re-introduire ce biais ici.

GPU : AUCUN -- ce script ne fait que du pretraitement (filtres image, pas
de reseau de neurones). L'inference de segmentation (nnU-Net) qui suit,
necessaire pour completer la comparaison en Dice/HD95, est differee tant
que le GPU est occupe par un autre entrainement (voir journal).

Usage :
    python prepare_comparison_agent_vs_statique.py --root "C:\\...\\Datasets" \\
        --log-dir ../../agent_logs --output-dir ../../scratchpad/comparaison_agent_statique
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "data"))

from agent_tools import (  # noqa: E402
    HU_RANGES, _normalize_robust_hu_impl, _normalize_mri_zscore_impl, _apply_gaussian_filter,
)
from dataset_utils import (  # noqa: E402
    list_amos_pairs, list_kits_patients, list_flare_pairs, list_btcv_pairs,
)

REPO_ROOT = SCRIPT_DIR.parents[1]
FRENCH_TO_ENGLISH_ORGAN = {"rein": "Kidney", "prostate": "Prostate", "vessie": "Bladder"}

TOOL_IMPL = {
    "normalize_robust_hu": _normalize_robust_hu_impl,
    "normalize_mri_zscore": lambda volume, **kw: _normalize_mri_zscore_impl(volume),
    "apply_gaussian_filter": _apply_gaussian_filter,
}


def _n_slices(path) -> int:
    return nib.load(str(path)).header.get_data_shape()[2]


def _kits_image_path(patient: dict) -> Path:
    """Meme correction qu'en Decision 36 : preferer la phase 'b' (arterielle)
    si plusieurs phases existent -- image_paths[0] (ordre de decouverte du
    filesystem) n'est pas fiable."""
    paths = patient["image_paths"]
    if len(paths) == 1:
        return paths[0]
    preferred = [p for p in paths if p.name[-5] == "b"]
    return preferred[0] if preferred else paths[0]


def collecter_cas_40(root: Path, n_per_corpus: int = 10) -> list:
    """Reconstruit la MEME liste de 40 cas que le lot agent deja execute
    (meme ordre, meme regle de selection par corpus que
    test_Analyze_tools.collecter_cas_reels), avec la correction de phase
    KiTS appliquee."""
    cas = []

    amos = list_amos_pairs(root)
    for p in amos[:n_per_corpus]:
        cas.append({"corpus": "AMOS22", "case_id": p["case_id"], "image_path": p["image_path"]})

    kits = list_kits_patients(root)
    for p in kits[:n_per_corpus]:
        cas.append({"corpus": "KiTS", "case_id": p["patient_id"], "image_path": _kits_image_path(p)})

    flare = [p for p in list_flare_pairs(root, check_content=True) if p["valid"]]
    for p in flare[:n_per_corpus]:
        cas.append({"corpus": "FLARE22", "case_id": p["case_id"], "image_path": p["image_path"]})

    btcv = list_btcv_pairs(root)
    for p in btcv[:n_per_corpus]:
        cas.append({"corpus": "BTCV", "case_id": p["case_id"], "image_path": p["image_path"]})

    return cas


def rejouer_agent(volume: np.ndarray, log: dict) -> np.ndarray:
    """Applique exactement les tool_calls deja decides par l'agent (log
    JSON), dans l'ordre enregistre -- deterministe, pas de LLM."""
    out = volume
    for call in log["parameters"]["tool_calls"]:
        fn = TOOL_IMPL[call["tool"]]
        out = fn(out, **call["args"])
    return out


def appliquer_statique(volume: np.ndarray, modality: str, target_organ: str) -> np.ndarray:
    """Politique fixe (voir docstring du module) : une seule normalisation
    standard par (modalite, organe), aucune adaptation au cas par cas."""
    if modality == "IRM":
        return _normalize_mri_zscore_impl(volume)
    organ_en = FRENCH_TO_ENGLISH_ORGAN.get(target_organ.strip().lower(), "Kidney")
    hu_min, hu_max = HU_RANGES[organ_en]
    return _normalize_robust_hu_impl(volume, hu_min, hu_max)


def main():
    parser = argparse.ArgumentParser(description="Prepare agent vs statique (40 cas)")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--log-dir", type=str, default=str(REPO_ROOT / "agent_logs"))
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--n-per-corpus", type=int, default=10)
    args = parser.parse_args()

    root = Path(args.root)
    log_dir = Path(args.log_dir)
    out_dir = Path(args.output_dir)
    (out_dir / "agent").mkdir(parents=True, exist_ok=True)
    (out_dir / "statique").mkdir(parents=True, exist_ok=True)

    cas = collecter_cas_40(root, args.n_per_corpus)
    print(f"{len(cas)} cas a traiter.")

    n_ok, n_sans_log = 0, 0
    for c in cas:
        patient_id = f"{c['corpus']}_{c['case_id']}"
        log_path = log_dir / f"{patient_id}.json"
        if not log_path.is_file():
            print(f"  [SANS LOG] {patient_id} -- ignore (jamais traite par l'agent)")
            n_sans_log += 1
            continue
        log = json.load(open(log_path, encoding="utf-8"))

        img_nii = nib.load(str(c["image_path"]))
        volume = np.asarray(img_nii.dataobj, dtype=np.float32)
        while volume.ndim > 3:
            volume = volume[..., 0]

        agent_vol = rejouer_agent(volume, log)
        static_vol = appliquer_statique(volume, log["modality"], log["target_organ"])

        nib.save(nib.Nifti1Image(agent_vol.astype(np.float32), img_nii.affine),
                  out_dir / "agent" / f"{patient_id}.nii.gz")
        nib.save(nib.Nifti1Image(static_vol.astype(np.float32), img_nii.affine),
                  out_dir / "statique" / f"{patient_id}.nii.gz")
        print(f"  [OK] {patient_id:30s} strategie agent={log['strategy']}")
        n_ok += 1

    print(f"\n{n_ok} cas traites (agent + statique) -> {out_dir}")
    if n_sans_log:
        print(f"{n_sans_log} cas ignores (pas de log agent existant).")


if __name__ == "__main__":
    main()
