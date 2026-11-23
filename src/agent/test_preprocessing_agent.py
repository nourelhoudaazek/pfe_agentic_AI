"""
test_preprocessing_agent.py
===============================
Tests de preprocessing_agent.py qui NE nécessitent PAS de clé API -- tout
ce qui touche réellement au LLM (agent.invoke(), donc run_agent() de bout
en bout) attend qu'une clé soit renseignée dans .env (voir .env.example,
LLM_PROVIDER="google" par défaut -- Gemini gratuit en attendant une clé
OpenAI payante) et sera testé séparément (guide Mois 2, S7 : "test du
raisonnement sur 5 cas").

Ce qui EST testé ici, sans LLM :
    1. _build_case_tools() : le point d'architecture le plus delicat du
       module (voir sa docstring) -- un LLM ne peut pas recevoir un
       volume 3D comme argument d'outil, donc les outils sont "fermes"
       sur un état Python partagé. Vérifie que :
         - les outils d'analyse lisent bien le volume COURANT (pas une
           copie figée au moment de la construction),
         - les outils de correction MUTENT l'état partagé,
         - un outil d'analyse appelé APRES une correction reflète bien
           le volume corrige (c'est ce qui implemente la phase
           "Verification" du guide sans outil dedie).
    2. _build_user_message() : formatage correct du rapport initial +
       du contexte mémoire (cas similaires).
    3. run_agent() échoue PROPREMENT (erreur claire du fournisseur LLM
       configuré, pas un crash interne) quand aucune clé API n'est
       configurée -- seul le dernier maillon (l'appel LLM lui-même) doit
       échouer, jamais la construction (perception, mémoire ChromaDB,
       message).

Usage :
    python test_preprocessing_agent.py
"""

import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import agent_tools
from test_Analyze_tools import volume_base
from preprocessing_agent import _build_case_tools, _build_user_message, run_agent


def section(title):
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def check(cond, msg_ok, msg_fail):
    print(f"  [{'OK' if cond else 'ECHEC'}] {msg_ok if cond else msg_fail}")
    return cond


def test_case_tools_lecture_volume_courant():
    section("_build_case_tools -- les outils d'analyse lisent le volume COURANT")
    vol = volume_base(bruit_std=3.0, seed=0)
    state = {"volume": vol, "spacing": (1.0, 1.0, 1.0)}
    tools = {t.name: t for t in _build_case_tools(state)}

    checks = []
    noms_attendus = {"analyze_image_quality", "compute_snr_3d", "detect_metal_artifacts",
                      "check_bladder_filling", "apply_gaussian_filter", "normalize_robust_hu",
                      "normalize_mri_zscore"}
    checks.append(check(
        set(tools.keys()) == noms_attendus,
        "les 7 outils attendus sont construits",
        f"outils inattendus : {set(tools.keys())}"))

    q1 = tools["analyze_image_quality"].invoke({})
    checks.append(check(
        isinstance(q1, dict) and "quality_score" in q1,
        "analyze_image_quality() renvoie un dict avec quality_score, sans argument volume",
        f"reponse inattendue : {q1}"))

    # on modifie l'etat DIRECTEMENT (simule ce qu'un outil de correction ferait)
    # et on verifie que l'outil d'analyse, rappele, voit bien le nouveau volume
    state["volume"] = agent_tools._apply_gaussian_filter(vol, sigma=2.0)
    q2 = tools["analyze_image_quality"].invoke({})
    checks.append(check(
        q2["sharpness"] != q1["sharpness"],
        f"l'outil relit bien l'etat courant apres modification externe (nettete {q1['sharpness']:.3f} -> {q2['sharpness']:.3f})",
        "l'outil semble avoir capture une copie figee du volume au lieu de l'etat partage"))
    return checks


def test_case_tools_mutation_par_correction():
    section("_build_case_tools -- un outil de correction MUTE l'etat partage (si la qualite s'ameliore)")
    import numpy as np

    vol = volume_base(bruit_std=20.0, seed=5)
    state = {"volume": vol, "spacing": (1.0, 1.0, 1.0)}
    tools = {t.name: t for t in _build_case_tools(state)}

    id_avant = id(state["volume"])
    resultat = tools["apply_gaussian_filter"].invoke({"sigma": 1.0})
    id_apres = id(state["volume"])

    checks = []
    checks.append(check(
        id_avant != id_apres,
        "apply_gaussian_filter() remplace bien state['volume'] par le volume corrige quand la qualite s'ameliore",
        "state['volume'] n'a pas change -- la correction n'a pas ete appliquee a l'etat partage"))
    checks.append(check(
        isinstance(resultat, dict) and resultat.get("annule") is False
        and "qualite_apres" in resultat and "quality_score" in resultat["qualite_apres"],
        "l'outil de correction renvoie annule=False et la qualite mesuree apres coup (JSON-serialisable, pas le volume brut)",
        f"reponse inattendue : {resultat}"))

    attendu = agent_tools._apply_gaussian_filter(vol, sigma=1.0)
    checks.append(check(
        bool(np.allclose(state["volume"], attendu)),
        "le volume mute correspond exactement a agent_tools._apply_gaussian_filter(vol, sigma=1.0)",
        "le volume mute ne correspond pas au resultat attendu"))
    return checks


def test_case_tools_garde_fou_sur_correction():
    """Garde-fou ajoute le 2026-11-15 (suite a rapport_comparaison_agent_40cas.py,
    4/40 cas reels degrades par un empilement de filtres gaussiens -- voir
    preprocessing_agent.apply_gaussian_filter) : une correction qui DEGRADE le
    quality_score doit etre annulee, pas appliquee silencieusement."""
    section("_build_case_tools -- une correction qui DEGRADE la qualite est annulee (garde-fou sur-correction)")
    import numpy as np

    # bruit_std=15/sigma=1.5 degrade reellement la qualite ici (flou qui ecrase la
    # nettete plus qu'il ne reduit le bruit) -- confirme empiriquement, c'est le
    # meme regime que les 4 cas reels sur-corriges par le LLM.
    vol = volume_base(bruit_std=15.0, seed=2)
    state = {"volume": vol, "spacing": (1.0, 1.0, 1.0)}
    tools = {t.name: t for t in _build_case_tools(state)}

    id_avant = id(state["volume"])
    resultat = tools["apply_gaussian_filter"].invoke({"sigma": 1.5})

    checks = []
    checks.append(check(
        id(state["volume"]) == id_avant and bool(np.allclose(state["volume"], vol)),
        "state['volume'] est INCHANGE quand le filtre degraderait la qualite",
        "le volume degrade a ete applique malgre la baisse de qualite -- garde-fou inoperant"))
    checks.append(check(
        isinstance(resultat, dict) and resultat.get("annule") is True and "raison" in resultat,
        "l'outil signale explicitement l'annulation (annule=True, raison) au lieu d'un succes silencieux",
        f"reponse inattendue : {resultat}"))
    checks.append(check(
        "qualite_avant" in resultat and "qualite_apres_tentative" in resultat
        and resultat["qualite_apres_tentative"] < resultat["qualite_avant"],
        "la reponse documente la degradation mesuree (qualite_avant > qualite_apres_tentative)",
        f"valeurs de qualite incoherentes : {resultat}"))
    return checks


def test_build_user_message():
    section("_build_user_message -- formatage du rapport initial + memoire")
    quality = {"quality_score": 0.42, "contrast": 100.0, "sharpness": 5.0}
    metal = {"detected": True, "severity": "severe", "location": [1.0, 2.0, 3.0]}
    bladder = {"adequate": False, "estimated_volume_cm3": 10.0}
    similar = [{"description": "CT rein -- SNR=8.0 (bruite)", "strategy": "apply_gaussian_filter(sigma=1.0)"}]

    msg = _build_user_message("patient_x", "CT", "rein", quality, 7.5, metal, bladder, similar)

    checks = []
    checks.append(check("patient_x" in msg and "CT" in msg and "rein" in msg,
                         "identifiant patient, modalite et organe cible presents",
                         "informations patient manquantes dans le message"))
    checks.append(check("severe" in msg,
                         "severite de l'artefact metallique presente",
                         "severite metal manquante"))
    checks.append(check("INSUFFISANT" in msg,
                         "etat du remplissage vesical signale clairement",
                         "etat vessie manquant ou peu clair"))
    checks.append(check("apply_gaussian_filter(sigma=1.0)" in msg,
                         "strategie du cas similaire (memoire) incluse dans le message",
                         "contexte memoire absent du message"))

    # sans cas similaire -- ne doit pas planter, doit le signaler clairement
    msg_vide = _build_user_message("patient_y", "IRM", "prostate", quality, 25.0, {"detected": False, "severity": "none", "location": None}, None, [])
    checks.append(check("Aucun cas similaire" in msg_vide,
                         "absence de cas similaire geree et signalee explicitement",
                         "cas sans memoire mal gere"))
    return checks


def test_run_agent_echoue_proprement_sans_cle():
    """
    Simule l'ABSENCE de cle, meme si .env en fournit une reelle (cas normal
    une fois les tests end-to-end en place) -- sans ca, ce test ne teste
    plus rien des que .env contient une vraie cle valide. Retire
    temporairement les variables d'environnement de credentials ET le
    modele mis en cache (_cached_model), puis les restaure.
    """
    import preprocessing_agent as pa_module

    section("run_agent -- echec propre (pas un crash interne) sans cle API")
    vol = volume_base(bruit_std=5.0, seed=0)
    checks = []

    cles_credentials = ["OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"]
    valeurs_sauvegardees = {k: os.environ.pop(k, None) for k in cles_credentials}
    modele_cache_sauvegarde = pa_module._cached_model
    pa_module._cached_model = None

    try:
        run_agent(vol, patient_id="test_sans_cle", modality="CT", target_organ="rein")
        checks.append(check(False, "", "run_agent() a reussi sans cle API -- inattendu"))
    except Exception as e:
        # on veut une erreur issue du client LLM (credentials manquants, quel que soit le
        # fournisseur -- google/openai/...), pas une AttributeError/TypeError qui trahirait
        # un bug dans notre propre code
        nom = type(e).__name__
        msg = str(e).lower()
        mots_cles_credentials = ("api_key", "api key", "credentials", "openai", "google_api_key",
                                  "gemini_api_key")
        checks.append(check(
            any(mot in msg for mot in mots_cles_credentials) or "OpenAI" in nom,
            f"echec attribuable a l'absence de cle API ({nom}: {e})",
            f"echec inattendu, potentiellement un bug interne ({nom}: {e})"))
    finally:
        # restaure l'etat reel (cle(s) de .env + modele mis en cache) pour ne pas
        # perturber le reste du processus (ex. si ce test tourne avant d'autres)
        for k, v in valeurs_sauvegardees.items():
            if v is not None:
                os.environ[k] = v
        pa_module._cached_model = modele_cache_sauvegarde
    return checks


def main():
    section("Tests preprocessing_agent.py -- parties sans LLM (pas de cle API requise)")

    tous_checks = []
    tous_checks += test_case_tools_lecture_volume_courant()
    tous_checks += test_case_tools_mutation_par_correction()
    tous_checks += test_case_tools_garde_fou_sur_correction()
    tous_checks += test_build_user_message()
    tous_checks += test_run_agent_echoue_proprement_sans_cle()

    section("BILAN")
    print(f"  {sum(tous_checks)}/{len(tous_checks)} verifications reussies.")
    print("  Rappel : run_agent() de bout en bout (avec appel LLM reel) necessite une cle")
    print("  API dans .env -- non teste ici, voir .env.example.")
    if all(tous_checks):
        print("  Toutes les parties testables sans cle API sont validees.")


if __name__ == "__main__":
    main()
