"""
pipeline_main.py
=================
Script principal end-to-end (guide, chapitre 7.1 -- livrable
pipeline_main.py) : entree = chemin NIfTI -> sortie = masque de
segmentation (NIfTI) + descripteurs anatomiques (CSV) + log de decision
de l'agent (JSON). Chronometre le temps d'inference total (objectif
guide chapitre 7.2 : <10 min/patient sur RTX 3090 -- ce poste utilise une
RTX 4050 laptop, 6 Go VRAM, nettement plus modeste, a noter dans le
memoire si le seuil n'est pas atteint sur CETTE machine).

Etapes (reutilise les modules deja valides individuellement, aucune
nouvelle logique de segmentation/evaluation -- uniquement l'orchestration
bout-en-bout qui manquait) :
    1. Lecture du volume NIfTI brut (SimpleITKIO -- meme lecteur que
       l'entrainement, garantit la meme convention d'axes).
    2. Agent adaptatif de pretraitement (preprocessing_agent.run_agent) --
       decision loggee en JSON (traçabilite, objectif guide "100% des
       decisions journalisees").
    3. Segmentation nnU-Net Phase 1 (ensemble fold 0 + fold 1,
       Dataset001_MultiOrgan) -- couvre en un seul modele les 3 organes
       cibles du projet (rein, prostate, vessie) + 12 autres organes
       abdominaux. Methode d'inference 100% synchrone, sans aucun
       multiprocessing (la methode standard de nnU-Net causait des
       crashs repetes sur cette machine).
    4. Post-traitement (postprocessing.py) : CCA + keep_largest_only sur
       les 15 classes (chacune est une structure anatomique singuliere
       dans ce dataset -- gain HD95 confirme -45% a -82% selon l'organe).
    5. Extraction de descripteurs anatomiques (feature_extraction.py) :
       volume (mL) + centroide (mm) par organe.
    6. Sauvegarde : masque post-traite (NIfTI), CSV de descripteurs, log
       de decision agent (JSON, deja ecrit par run_agent a l'etape 2).

Usage :
    python pipeline_main.py --input scan.nii.gz --modality CT \\
        --target-organ rein --output-dir resultats_patient/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "agent"))
sys.path.insert(0, str(SCRIPT_DIR / "evaluation"))

PHASE1_MODEL_DIR = (SCRIPT_DIR.parent / "nnUNet_results" / "Dataset001_MultiOrgan" /
                     "nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres")
PHASE1_CLASS_NAMES = {
    1: "spleen", 2: "right_kidney", 3: "left_kidney", 4: "gallbladder",
    5: "esophagus", 6: "liver", 7: "stomach", 8: "aorta", 9: "postcava",
    10: "pancreas", 11: "right_adrenal_gland", 12: "left_adrenal_gland",
    13: "duodenum", 14: "bladder", 15: "prostate_uterus",
}

# Phase 2 (Dataset002_KidneyFinetune, rein+tumeur, dataset.json : background/
# kidney/tumor) -- modele specialise, distinct de Phase 1, optionnel (case a
# cocher cote dashboard) : double le temps d'inference sur une carte 6 Go deja
# tendue, donc jamais lance automatiquement pour chaque scan.
PHASE2_MODEL_DIR = (SCRIPT_DIR.parent / "nnUNet_results" / "Dataset002_KidneyFinetune" /
                     "nnUNetTrainer_250epochs__nnUNetPlansFromDataset1__3d_fullres")
PHASE2_CLASS_NAMES = {1: "kidney", 2: "tumor"}


def run_pipeline(input_path: Path, modality: str, target_organ: str, output_dir: Path,
                  log_dir: Path = None, use_folds: tuple = (0, 1), fast: bool = False,
                  run_phase2_tumor: bool = False) -> dict:
    """Execute le pipeline complet sur UN patient. Retourne un dict resume
    (chemins de sortie + temps par etape) -- aussi sauvegarde en JSON dans
    output_dir/pipeline_summary.json."""
    import os
    os.environ.setdefault("nnUNet_raw", str(SCRIPT_DIR.parent / "nnUNet_raw"))
    os.environ.setdefault("nnUNet_preprocessed", str(SCRIPT_DIR.parent / "nnUNet_preprocessed"))
    os.environ.setdefault("nnUNet_results", str(SCRIPT_DIR.parent / "nnUNet_results"))

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    from preprocessing_agent import run_agent
    from postprocessing import postprocess_volume
    from feature_extraction import extract_features

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = log_dir or (output_dir / "agent_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    patient_id = input_path.stem.replace(".nii", "")
    timings = {}
    t_total = time.time()

    # --- 1. Lecture ---------------------------------------------------
    t0 = time.time()
    reader = SimpleITKIO()
    data, props = reader.read_images([str(input_path)])
    volume = data[0].astype(np.float64)
    timings["lecture_s"] = time.time() - t0

    # --- 2. Agent adaptatif de pretraitement ---------------------------
    t0 = time.time()
    decision_log, processed_volume = run_agent(
        volume, patient_id=patient_id, modality=modality, target_organ=target_organ,
        spacing=tuple(float(x) for x in props.get("spacing", (1.0, 1.0, 1.0))),
        log_dir=log_dir,
    )
    timings["agent_s"] = time.time() - t0

    # --- 3. Segmentation (nnU-Net Phase 1, synchrone) --
    # output_file_truncated REEL (pas None) : laisse nnU-Net ecrire lui-meme
    # le NIfTI brut via son propre writer (coherent avec la convention d'axes
    # SimpleITK utilisee en interne) -- puis on le relit avec nibabel pour le
    # post-traitement. Recuperer le tableau retourne directement
    # (output_file_truncated=None) et le sauver avec une affine nibabel
    # separee n'a JAMAIS ete teste et risquerait un mauvais alignement
    # d'axes (SimpleITK vs nibabel).
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # fast=True (usage dashboard demo) : tile_step_size=1.0 (pas
    # de recouvrement entre tuiles, au lieu de 0.5) + use_mirroring=False (pas de
    # test-time augmentation par miroir, qui multiplie le cout par 8) -- memes
    # reglages deja valides pour la comparaison agent/statique/brut (perte de
    # precision mineure, gain de temps majeur), utiles ici pour une demo reactive.
    tile_step_size = 1.0 if fast else 0.5
    use_mirroring = not fast
    predictor = nnUNetPredictor(tile_step_size=tile_step_size, use_gaussian=True,
                                 use_mirroring=use_mirroring,
                                 perform_everything_on_device=False, device=device,
                                 verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(PHASE1_MODEL_DIR), use_folds=use_folds,
                                                    checkpoint_name="checkpoint_final.pth")
    # BUG CORRIGE : utiliser processed_volume (sortie de l'agent, DEJA
    # normalisee [0,1] par normalize_robust_hu, ou centree/reduite par
    # normalize_mri_zscore) ici causait une DOUBLE NORMALISATION. nnU-Net
    # applique SA PROPRE normalisation interne (CTNormalization, calibree
    # sur les statistiques HU brutes du jeu d'entrainement) a l'interieur
    # de predict_single_npy_array -- lui donner une entree DEJA normalisee
    # produit un signal degenere (confirme : masque final 100% fond, 0
    # voxel detecte sur les 15 classes, amos_0001). Fix : nnU-Net recoit
    # le volume BRUT (`volume`, HU original, jamais touche par l'agent) --
    # coherent avec TOUTES les validations fold0/fold1 de ce projet, qui
    # segmentent toujours sur du HU brut. L'agent continue de tourner
    # integralement (decision loggee, SNR/qualite mesures -- c'est deja la
    # preuve de contribution retenue) ; seule l'entree DU MODELE DE
    # SEGMENTATION change.
    pred_array = np.expand_dims(volume.astype(np.float32), axis=0)
    raw_mask_path = output_dir / f"{patient_id}_mask_brut"
    predictor.predict_single_npy_array(pred_array, props, output_file_truncated=str(raw_mask_path))
    timings["segmentation_s"] = time.time() - t0

    # --- 4. Post-traitement (CCA + keep_largest_only) ----
    t0 = time.time()
    class_ids = list(PHASE1_CLASS_NAMES.keys())
    raw_nii = nib.load(str(raw_mask_path) + ".nii.gz")
    raw_mask = np.asarray(raw_nii.dataobj).astype(np.int16)
    clean_mask = postprocess_volume(raw_mask, class_ids, keep_largest_only=True)
    mask_path = output_dir / f"{patient_id}_mask.nii.gz"
    nib.save(nib.Nifti1Image(clean_mask.astype(np.uint8), raw_nii.affine), mask_path)
    (Path(str(raw_mask_path) + ".nii.gz")).unlink(missing_ok=True)  # masque brut intermediaire, pas un livrable
    timings["postprocessing_s"] = time.time() - t0

    # --- 5. Descripteurs anatomiques ----------------------------------
    t0 = time.time()
    # prostate_class=15 (prostate_uterus) : active les descripteurs dimensions/
    # volume ellipsoide (guide 3.5) quand la classe est presente dans le masque.
    # kidney_class/tumor_class delibrement NON fournis : Phase 1 (Dataset001)
    # n'a pas de classe tumeur -- les activer sur des IDs sans rapport
    # produirait un ratio_tumeur_rein invalide (voir feature_extraction.py).
    features = extract_features(clean_mask, raw_nii.affine, class_ids, PHASE1_CLASS_NAMES,
                                 prostate_class=15)
    features["patient_id"] = patient_id
    timings["descripteurs_s"] = time.time() - t0

    # --- 5bis. Phase 2 optionnelle (rein+tumeur) -----------------------
    # Desactivee par defaut (run_phase2_tumor=False) : double le temps
    # d'inference pour un second modele, a reserver aux cas ou l'analyse
    # tumorale est explicitement demandee (case a cocher dashboard).
    phase2_mask_path = None
    if run_phase2_tumor:
        t0 = time.time()
        # Liberer la VRAM de Phase 1 avant de charger Phase 2 -- 6 Go de
        # VRAM ne suffisent pas a garder les deux modeles charges en meme
        # temps (meme prudence que partout ailleurs dans ce projet).
        del predictor
        torch.cuda.empty_cache()
        predictor2 = nnUNetPredictor(tile_step_size=tile_step_size, use_gaussian=True,
                                      use_mirroring=use_mirroring,
                                      perform_everything_on_device=False, device=device,
                                      verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        predictor2.initialize_from_trained_model_folder(str(PHASE2_MODEL_DIR), use_folds=use_folds,
                                                         checkpoint_name="checkpoint_final.pth")
        pred_array2 = np.expand_dims(volume.astype(np.float32), axis=0)
        raw_mask2_path = output_dir / f"{patient_id}_phase2_mask_brut"
        predictor2.predict_single_npy_array(pred_array2, props, output_file_truncated=str(raw_mask2_path))
        del predictor2
        torch.cuda.empty_cache()

        raw_nii2 = nib.load(str(raw_mask2_path) + ".nii.gz")
        raw_mask2 = np.asarray(raw_nii2.dataobj).astype(np.int16)
        # keep_top_n={1: 2} (rein) : jusqu'a 2 composantes (rein droit +
        # gauche, Dataset002 ne distingue pas les cotes). Tumeur : filtre
        # min_relative_size seulement (pas de keep_largest_only) -- une
        # tumeur renale peut etre multifocale, retirer silencieusement les
        # foyers secondaires serait une omission clinique, pas un nettoyage.
        clean_mask2 = postprocess_volume(raw_mask2, [1, 2], keep_top_n={1: 2}, min_relative_size=0.10)
        phase2_mask_path = output_dir / f"{patient_id}_phase2_mask.nii.gz"
        nib.save(nib.Nifti1Image(clean_mask2.astype(np.uint8), raw_nii2.affine), phase2_mask_path)
        (Path(str(raw_mask2_path) + ".nii.gz")).unlink(missing_ok=True)

        tumor_features = extract_features(clean_mask2, raw_nii2.affine, [1, 2], PHASE2_CLASS_NAMES,
                                           kidney_class=1, tumor_class=2)
        features.update(tumor_features)
        timings["phase2_tumeur_s"] = time.time() - t0

    csv_path = output_dir / f"{patient_id}_descripteurs.csv"
    import pandas as pd
    pd.DataFrame([features]).to_csv(csv_path, index=False)

    timings["total_s"] = time.time() - t_total

    summary = {
        "patient_id": patient_id,
        "scan_source": str(input_path),
        "masque": str(mask_path),
        "descripteurs_csv": str(csv_path),
        "log_decision_json": str(log_dir / f"{patient_id}.json"),
        "masque_phase2_tumeur": str(phase2_mask_path) if phase2_mask_path else None,
        "strategie_agent": decision_log.strategy,
        "temps_secondes": timings,
        "objectif_guide_10min_respecte": timings["total_s"] < 600,
    }
    with open(output_dir / f"{patient_id}_pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, required=True, help="Chemin du scan NIfTI (.nii/.nii.gz)")
    parser.add_argument("--modality", type=str, default="CT", choices=["CT", "IRM"])
    parser.add_argument("--target-organ", type=str, default="rein",
                         help="rein | prostate | vessie (influence la strategie de l'agent)")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--fast", action="store_true",
                         help="Reglages d'inference accelerees (precision legerement reduite)")
    parser.add_argument("--phase2-tumor", action="store_true",
                         help="Lance aussi le modele Phase 2 (rein+tumeur) -- double le temps "
                              "d'inference, desactive par defaut")
    args = parser.parse_args()

    summary = run_pipeline(Path(args.input), args.modality, args.target_organ, Path(args.output_dir),
                            fast=args.fast, run_phase2_tumor=args.phase2_tumor)

    print(f"\n=== Pipeline termine pour {summary['patient_id']} ===")
    print(f"Strategie agent : {summary['strategie_agent']}")
    print(f"Masque           : {summary['masque']}")
    if summary.get("masque_phase2_tumeur"):
        print(f"Masque Phase 2   : {summary['masque_phase2_tumeur']}")
    print(f"Descripteurs     : {summary['descripteurs_csv']}")
    print(f"Log de decision  : {summary['log_decision_json']}")
    print(f"Temps total      : {summary['temps_secondes']['total_s']:.1f} s "
          f"({'OK' if summary['objectif_guide_10min_respecte'] else 'DEPASSE'} -- objectif guide <10min/patient)")
    for step, t in summary["temps_secondes"].items():
        if step != "total_s":
            print(f"  {step:20s} {t:.1f} s")


if __name__ == "__main__":
    main()
