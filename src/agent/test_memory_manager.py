"""
test_memory_manager.py
==========================
Tests de memory_manager.py (memoire vectorielle ChromaDB) -- exige par le
guide (Mois 2, S8) : "Tests de sauvegarde et recherche de similarite."

Sauve 6 decisions synthetiques couvrant des cas distincts (modalite x
organe x niveau de bruit x artefact), puis verifie que la recherche de
similarite se comporte raisonnablement :
    - une requete proche d'un groupe de cas connus retrouve en priorite
      des decisions DE CE GROUPE (meme modalite + organe),
    - une requete tres differente de tout ce qui est stocke obtient une
      distance nettement plus grande qu'une requete proche.

Utilise une base ChromaDB TEMPORAIRE (jamais la memoire par defaut de
l'agent) pour rester isole et reproductible d'une execution a l'autre.

Usage :
    python test_memory_manager.py
"""

import gc
import shutil
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from memory_manager import AgentMemoryManager


def section(title):
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def check(cond, msg_ok, msg_fail):
    print(f"  [{'OK' if cond else 'ECHEC'}] {msg_ok if cond else msg_fail}")
    return cond


# 6 decisions synthetiques couvrant des combinaisons modalite/organe/bruit/artefact distinctes
DECISIONS = [
    {
        "features": {"modality": "CT", "target_organ": "rein", "snr": 22.0,
                      "quality_score": 0.85, "metal_artifact": False},
        "strategy": "clipping standard [-100,300 HU], pas de correction supplementaire",
        "outcome": {"success": True, "quality_after": 0.85},
    },
    {
        "features": {"modality": "IRM", "target_organ": "prostate", "snr": 6.0,
                      "quality_score": 0.35, "metal_artifact": False},
        "strategy": "normalize_mri_zscore puis apply_gaussian_filter(sigma=1.0)",
        "outcome": {"success": True, "quality_after": 0.58},
    },
    {
        "features": {"modality": "CT", "target_organ": "vessie", "snr": 9.0,
                      "quality_score": 0.40, "metal_artifact": True, "metal_severity": "severe"},
        "strategy": "fenetrage HU personnalise [-50,250], eviter filtre gaussien fort",
        "outcome": {"success": True, "quality_after": 0.55},
    },
    {
        "features": {"modality": "CT", "target_organ": "rein", "snr": 7.5,
                      "quality_score": 0.42, "metal_artifact": False},
        "strategy": "apply_gaussian_filter(sigma=1.0) puis clipping [-100,300 HU]",
        "outcome": {"success": True, "quality_after": 0.60},
    },
    {
        "features": {"modality": "IRM", "target_organ": "prostate", "snr": 25.0,
                      "quality_score": 0.88, "metal_artifact": False},
        "strategy": "normalize_mri_zscore seul",
        "outcome": {"success": True, "quality_after": 0.88},
    },
    {
        "features": {"modality": "CT", "target_organ": "rein", "snr": 15.0,
                      "quality_score": 0.60, "metal_artifact": True, "metal_severity": "mild"},
        "strategy": "fenetrage HU standard, verifier SNR apres correction",
        "outcome": {"success": True, "quality_after": 0.65},
    },
]


def main():
    section("Tests memory_manager.py -- sauvegarde + recherche de similarite")

    # tempfile.TemporaryDirectory() echoue a la sortie sous Windows : ChromaDB
    # garde ses fichiers d'index ouverts (verrou de fichier), donc rmtree() lors
    # du __exit__ automatique leve PermissionError. On nettoie donc nous-memes,
    # en liberant explicitement les objets ChromaDB avant de supprimer le dossier.
    tmp = tempfile.mkdtemp(prefix="test_memory_manager_")
    try:
        manager = AgentMemoryManager(db_path=Path(tmp) / "chroma_db",
                                      collection_name="test_decisions")

        print("  Sauvegarde de 6 decisions synthetiques...")
        ids = []
        for d in DECISIONS:
            decision_id = manager.save_decision(d["features"], d["strategy"], d["outcome"])
            ids.append(decision_id)
        print(f"  {len(ids)} decisions sauvegardees.")

        checks = []

        # --- Test 1 : requete proche d'un groupe connu (CT rein bruite) ---
        section("Test 1 -- requete proche : CT rein, SNR=8 (bruite)")
        requete_proche = {"modality": "CT", "target_organ": "rein", "snr": 8.0,
                           "quality_score": 0.40, "metal_artifact": False}
        resultats_proches = manager.retrieve_similar(requete_proche, k=3)
        for r in resultats_proches:
            print(f"    distance={r['distance']:.4f}  strategie={r['strategy']}")
            print(f"      ({r['description']})")

        checks.append(check(
            len(resultats_proches) == 3,
            "3 resultats retournes (k=3, 6 decisions stockees)",
            f"{len(resultats_proches)} resultats retournes au lieu de 3"))

        top = resultats_proches[0]
        checks.append(check(
            top["metadata"].get("feature_modality") == "CT" and top["metadata"].get("feature_target_organ") == "rein",
            f"le resultat le plus proche est bien CT/rein ({top['strategy']})",
            f"le resultat le plus proche n'est pas CT/rein : {top['metadata']}"))

        # --- Test 2 : requete tres differente de tout ce qui est stocke ---
        section("Test 2 -- requete eloignee : modalite/organe non representes")
        requete_eloignee = {"modality": "IRM", "target_organ": "vessie", "snr": 30.0,
                             "quality_score": 0.95, "metal_artifact": False}
        resultats_eloignes = manager.retrieve_similar(requete_eloignee, k=1)
        dist_eloignee = resultats_eloignes[0]["distance"]
        dist_proche = resultats_proches[0]["distance"]
        print(f"    distance (requete proche, test 1)   : {dist_proche:.4f}")
        print(f"    distance (requete eloignee, test 2) : {dist_eloignee:.4f}")

        checks.append(check(
            dist_eloignee > dist_proche,
            f"la requete eloignee a une distance plus grande ({dist_eloignee:.4f} > {dist_proche:.4f})",
            f"la requete eloignee n'a pas une distance plus grande ({dist_eloignee:.4f} <= {dist_proche:.4f})"))

        # --- Test 3 : memoire vide ---
        section("Test 3 -- memoire vide : pas de crash, liste vide")
        manager_vide = AgentMemoryManager(db_path=Path(tmp) / "chroma_db_vide",
                                           collection_name="test_vide")
        resultats_vides = manager_vide.retrieve_similar(requete_proche, k=3)
        checks.append(check(
            resultats_vides == [],
            "retrieve_similar() sur une memoire vide renvoie une liste vide, sans crash",
            f"comportement inattendu sur memoire vide : {resultats_vides}"))

        section("BILAN")
        print(f"  {sum(checks)}/{len(checks)} verifications reussies.")
        if all(checks):
            print("  Livrable tests memory_manager.py satisfait (guide Mois 2, S8).")
    finally:
        manager = None
        manager_vide = None
        gc.collect()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
