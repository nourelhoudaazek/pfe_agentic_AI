"""
preprocessing_agent.py
==========================
Agent ReAct (LangChain/LangGraph) de pretraitement adaptatif -- coeur du
Mois 2 du guide (§3.2, "Etape 1 - Agent Adaptatif de Pretraitement").

ARCHITECTURE -- pourquoi ce fichier ne se contente pas de passer
agent_tools.ALL_TOOLS a un agent :
    Les 7 outils de agent_tools.py prennent `volume: np.ndarray` en
    parametre direct -- parfait pour les appeler depuis du code Python
    (verify_and_apply, reflexion_loop, les scripts de test...), mais
    IMPOSSIBLE a utiliser tel quel par un vrai LLM : un modele de langage
    ne peut pas generer un tableau 3D de plusieurs millions de voxels
    comme argument JSON d'un appel d'outil. _build_case_tools() resout ca
    en construisant, POUR CHAQUE CAS, une nouvelle version fermee
    (closure) des 7 outils : le volume COURANT vit dans un dict Python
    partage (`state`), invisible du LLM, et les outils de correction ne
    renvoient jamais le volume lui-meme -- seulement les metriques de
    qualite mesurees APRES la correction (deja JSON-serialisables). C'est
    aussi ce qui implemente naturellement la phase "Verification" du
    guide (§3.2.3) : le LLM voit directement l'effet de son action au
    tour suivant, sans outil de verification separe.

Flux (guide §3.2.3, 5 phases) :
    1. PERCEPTION initiale : calculee cote Python (pas besoin du LLM pour
       lancer les 4 outils d'analyse une premiere fois).
    2. MEMOIRE : memory_manager.retrieve_similar() AVANT l'appel LLM --
       les cas similaires sont injectes dans le message utilisateur.
    3-4. RAISONNEMENT + ACTION/VERIFICATION : boucle ReAct geree par
       langchain.agents.create_agent (API non depreciee -- remplace
       langgraph.prebuilt.create_react_agent, marque deprecated dans la
       version installee ici).
    5. MEMOIRE (sauvegarde) : apres la boucle, la qualite finale est
       RECALCULEE cote Python (jamais de confiance aveugle au texte du
       LLM) ; si elle s'est reellement amelioree, memory_manager.save_decision().

FOURNISSEUR LLM CONFIGURABLE (LLM_PROVIDER dans .env) : le guide prevoit
GPT-4, mais l'API OpenAI est payante et aucune carte n'est disponible pour
l'instant -- en attendant, l'agent tourne sur Google Gemini (AI Studio,
gratuit, sans carte, function calling natif), documente comme contrainte
de ressources. _get_model() ne code PAS le fournisseur en dur : il lit
LLM_PROVIDER ("google" par defaut, "openai" quand la cle sera disponible)
et choisit le bon client LangChain -- passer a GPT-4 plus tard ne demandera
qu'un changement dans .env, aucune modification de code.

Necessite une cle API (voir .env.example) -- le module s'importe et toutes
ses fonctions se CONSTRUISENT sans cle (la cle n'est verifiee qu'au moment
du premier appel reel au modele, dans run_agent()).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

import agent_tools
import memory_manager as memory_manager_module

load_dotenv()  # charge .env si present -- ne plante jamais si absent/incomplet

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_DIR = REPO_ROOT / "agent_logs"

# Fournisseur LLM : "google" (gratuit, Gemini, utilise en attendant une cle
# OpenAI) ou "openai" (GPT-4.1, conforme au guide, des que la cle sera
# disponible -- voir .env.example). Change via LLM_PROVIDER dans .env, PAS
# en modifiant ce fichier.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "google").strip().lower()
MODEL_NAMES = {
    "google": "gemini-2.5-flash",
    # "gpt-4" est retire de l'API OpenAI depuis fevrier 2026 -- gpt-4.1 est
    # le remplacement recommande par OpenAI (verifie avant implementation).
    "openai": "gpt-4.1",
}
MAX_ITERATIONS_DEFAULT = 6

SYSTEM_PROMPT_TEMPLATE = """Tu es un agent clinique de pretraitement d'images medicales (CT/IRM) \
avant segmentation 3D (rein, prostate, vessie). Ton role : analyser CHAQUE scan individuellement \
et adapter la strategie de pretraitement en consequence -- jamais une correction statique \
identique pour tous les cas.

OUTILS DISPONIBLES (ils agissent sur le volume COURANT de ce cas -- tu n'as jamais besoin de \
passer le volume toi-meme, seulement les parametres numeriques) :
  - analyze_image_quality(), compute_snr_3d(), detect_metal_artifacts(), check_bladder_filling(), \
estimate_window_clipping_fraction(hu_min, hu_max) : outils d'analyse, ne modifient rien.
  - apply_gaussian_filter(sigma), normalize_robust_hu(hu_min, hu_max), normalize_mri_zscore(), \
normalize_percentile_adaptive(lo_pct, hi_pct) : outils de correction -- modifient le volume ET \
renvoient la qualite mesuree APRES correction.

CHOIX DE LA NORMALISATION CT : le fenetrage HU fixe par organe \
(normalize_robust_hu) suppose une plage HU identique pour tous les cas -- ca echoue parfois \
gravement (Dice rein observe jusqu'a 0.006 sur donnees reelles bruitees) quand ce cas precis a une \
phase de contraste ou un niveau de bruit qui ne correspond pas a la plage supposee. AVANT \
d'appliquer normalize_robust_hu, appelle estimate_window_clipping_fraction(hu_min, hu_max) avec la \
plage de l'organe cible (voir ci-dessous) : si fraction_clippee > 0.15-0.20, le fenetrage fixe est \
risque pour ce cas -- prefere normalize_percentile_adaptive(lo_pct=0.5, hi_pct=99.5) a la place, \
qui s'adapte automatiquement a la distribution reelle de CE volume. Si fraction_clippee est basse, \
le fenetrage fixe standard reste le choix par defaut (plus specifique a l'organe cible).

SEUILS DE QUALITE (recalibres -- l'ancien SNR \
base sur l'ecart-type du fond etait structurellement insensible au bruit reel une fois le fenetrage \
applique, car le fond se clippe systematiquement a une valeur quasi-constante ; le SNR est desormais \
base sur le bruit LOCAL mesure dans le tissu lui-meme, sensible au bruit reel) :
  - SNR > 3 : bon. SNR < 1.5 : bruite, correction recommandee. Le SNR reste un indicateur \
informatif AVANT et APRES normalize_robust_hu, mais sa VALEUR ABSOLUE change d'echelle entre les deux \
(ne compare pas directement un SNR avant-fenetrage a un SNR apres-fenetrage sans tenir compte de ce \
changement d'echelle -- compare plutot chaque valeur a son seuil approprie sur son propre contexte). \
ATTENTION, EXCEPTION IMPORTANTE : apres normalize_mri_zscore, le SNR N'EST PLUS FIABLE DU TOUT -- un \
z-score centre le tissu sur une moyenne de 0 par definition, ce qui effondre mecaniquement le SNR \
(base sur la moyenne) meme pour une normalisation parfaitement reussie. Ne compare JAMAIS le SNR \
avant/apres normalize_mri_zscore.
  - quality_score vise idealement >= 0.6, mais SEULEMENT comme indicateur sur le volume BRUT (avant \
toute normalisation). ATTENTION : une fois normalize_robust_hu ou normalize_mri_zscore appliquee, le \
volume passe a une autre echelle -- le contraste et la nettete (50% du score) s'effondrent \
mecaniquement, meme si l'image est bonne. Un quality_score proche de 0.5 APRES normalize_robust_hu, \
combine a un SNR > 3, est un BON resultat -- ne cherche PAS a depasser 0.6 apres normalisation, \
c'est hors de portee par construction et inutile de t'acharner dessus.

FENETRAGE HU PAR ORGANE (pour normalize_robust_hu, CT uniquement) :
  - Rein     : hu_min=-100, hu_max=300
  - Prostate : hu_min=-50,  hu_max=200
  - Vessie   : hu_min=-50,  hu_max=250

REGLES DE DECISION :
  - Modalite IRM -> utilise normalize_mri_zscore (jamais normalize_robust_hu, qui suppose des \
unites HU qui n'existent pas en IRM). IMPORTANT : NE JUGE PAS le resultat avec le SNR apres \
normalize_mri_zscore -- un z-score CENTRE le tissu sur une moyenne de 0 par definition, donc le \
SNR (base sur la moyenne) s'effondre mecaniquement meme quand la normalisation reussit \
parfaitement. Une fois normalize_mri_zscore applique avec succes (pas d'erreur), considere la \
normalisation terminee ; n'ajoute un filtre gaussien ensuite QUE si le volume semblait deja tres \
bruite AVANT normalisation (SNR initial tres bas, <2).
  - Artefact metallique severe (CT) -> fenetrage HU resserre sur l'organe cible, EVITE un filtre \
gaussien fort (sigma>=2.0) qui estomperait les contours utiles sans retirer l'artefact.
  - Image deja de bonne qualite (SNR>3, pas d'artefact) -> contente-toi du fenetrage HU standard \
de l'organe cible (CT) ou de normalize_mri_zscore (IRM) ; n'applique pas de filtre gaussien inutile.
  - Une fois le fenetrage HU (ou normalize_mri_zscore) applique ET le SNR > 3 obtenu, N'AJOUTE PAS \
de filtre gaussien supplementaire dans l'espoir de faire encore monter quality_score -- ca ne marchera \
pas (voir SEUILS DE QUALITE) et ca gaspille ton budget pour rien. Un filtre gaussien apres \
normalisation n'est justifie que si le SNR reste bas (<1.5).
  - Apres CHAQUE correction, la qualite mesuree apres coup t'est deja renvoyee -- juge la satisfaction \
PAR LE SNR en priorite une fois une normalisation appliquee (voir SEUILS DE QUALITE) ; si le SNR reste \
bas, essaie une autre strategie plutot que de t'arreter.
  - Tu disposes d'un budget limite d'environ {max_iterations} actions -- arrete-toi des que le \
resultat est satisfaisant, ne multiplie pas les corrections inutiles.

Quand tu as fini (qualite satisfaisante ou budget d'actions epuise), conclus par UNE PHRASE claire \
en francais resumant la strategie suivie et son resultat -- ce texte sera archive dans le log de \
decision clinique (traçabilite)."""


# ------------------------------------------------------------------
# Modele LLM -- construit paresseusement (verifie la cle API seulement
# au premier appel reel, jamais a l'import du module).
# ------------------------------------------------------------------
_cached_model = None



def _get_model():
    global _cached_model
    if _cached_model is None:
        if LLM_PROVIDER == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI
            _cached_model = ChatGoogleGenerativeAI(model=MODEL_NAMES["google"])
        elif LLM_PROVIDER == "openai":
            from langchain_openai import ChatOpenAI
            _cached_model = ChatOpenAI(model=MODEL_NAMES["openai"])
        else:
            raise ValueError(
                f"LLM_PROVIDER={LLM_PROVIDER!r} inconnu -- valeurs acceptees : "
                f"{sorted(MODEL_NAMES)} (voir .env.example)")
    return _cached_model


# ------------------------------------------------------------------
# Outils "fermes" sur le cas courant (voir docstring du module)
# ------------------------------------------------------------------

def _build_case_tools(state: dict) -> list:
    """
    Construit une nouvelle instance des 7 outils, fermee sur state["volume"].

    Les masques ROI/fond sont RECALCULES a chaque appel, sur le volume COURANT (pas
    figes depuis le volume initial). Ca a ete change puis annule le meme jour -- les
    deux essais sont documentes ici pour ne pas reproduire l'erreur :

    TENTATIVE (annulee) : masques figes, calcules une fois sur le volume brut et
    reutilises partout, dans l'idee d'eviter une instabilite du seuillage d'Otsu d'un
    appel a l'autre. Resultat sur donnees reelles : CASSE normalize_robust_hu sur 40
    des 71 cas reels testes -- le clipping HU envoie TOUT le fond (air, tres negatif)
    sur la meme valeur plancher (ex. -100 -> 0.0 apres rescaling), rendant son
    ecart-type nul avec le masque de fond FIGE (calcule avant clipping, donc plus large
    que la vraie plage de fond post-clipping) -- SNR degenere a 0.0 par la garde
    integree de _compute_snr_3d_impl (`noise_std < 1e-8`).

    Les 2 problemes qui avaient motive cet essai sont en realite deja regles
    AUTREMENT, independamment de la fraicheur des masques :
      1. BTCV training_shard_0_000 (Otsu qui bascule table/corps) -- deja corrige le
         30/10 par le garde-fou de taille dans agent_tools._isolate_body_component
         (confirme SEUL, avant tout essai de masques figes).
      2. normalize_mri_zscore (SNR qui s'effondre) -- PAS un probleme de masque du
         tout : le z-score centre le tissu sur une moyenne de 0 par definition, donc
         |moyenne(ROI)| s'effondre quelle que soit la facon dont le ROI est defini.
         Regle separement dans run_agent() (critere de succes specifique au z-score).

    Donc : masques frais a chaque appel, en s'appuyant sur le seuillage d'Otsu +
    isolation du corps deja robustes de agent_tools.py -- comportement d'origine.
    """

    @tool
    def analyze_image_quality() -> dict:
        """Calcule un score de qualite d'image globale [0,1] (SNR, contraste, nettete) sur le volume courant."""
        return agent_tools._analyze_image_quality_impl(state["volume"])

    @tool
    def compute_snr_3d() -> float:
        """Calcule le rapport SNR (signal/bruit) 3D du volume courant."""
        return agent_tools._compute_snr_3d_impl(state["volume"])

    @tool
    def detect_metal_artifacts() -> dict:
        """Detecte les artefacts metalliques (CT uniquement) sur le volume courant."""
        return agent_tools._detect_metal_artifacts_impl(state["volume"])

    @tool
    def check_bladder_filling() -> dict:
        """Estime le remplissage vesical (cm3) sur le volume courant."""
        return agent_tools._check_bladder_filling_impl(state["volume"], spacing=state.get("spacing", (1.0, 1.0, 1.0)))

    @tool
    def apply_gaussian_filter(sigma: float) -> dict:
        """Applique un lissage gaussien 3D (0.5=leger, 1.0=modere, 2.0=fort) au volume courant ; renvoie la qualite mesuree apres correction."""
        # GARDE-FOU : sur 4/40 cas reels (SNR initial quasi nul -- BTCV_006, BTCV_008, KiTS_00005,
        # KiTS_00011), le LLM empilait des filtres gaussiens croissants malgre
        # l'instruction du prompt ("n'ajoute pas de filtre gaussien supplementaire..."),
        # degradant le quality_score (flou croissant) jusqu'a epuisement du budget.
        # Le prompt seul ne suffisait pas a arreter ce comportement de facon fiable --
        # l'action degradante est maintenant REJETEE deterministement cote code : le
        # volume n'est pas mute, et le LLM recoit un retour explicite lui demandant de
        # changer de strategie plutot qu'un simple score qui aurait pu l'inciter a
        # reessayer un sigma different en esperant un meilleur resultat.
        volume_avant = state["volume"]
        quality_avant = agent_tools._analyze_image_quality_impl(volume_avant)["quality_score"]
        volume_apres = agent_tools._apply_gaussian_filter(volume_avant, sigma=sigma)
        quality_apres_dict = agent_tools._analyze_image_quality_impl(volume_apres)
        if quality_apres_dict["quality_score"] < quality_avant:
            return {"applique": "apply_gaussian_filter", "sigma": sigma, "annule": True,
                    "raison": ("qualite DEGRADEE par ce filtre -- action annulee, volume "
                               "INCHANGE. N'insiste pas avec un autre filtre gaussien : "
                               "essaie une autre strategie ou arrete-toi si le budget est epuise."),
                    "qualite_avant": round(quality_avant, 3),
                    "qualite_apres_tentative": round(quality_apres_dict["quality_score"], 3)}
        state["volume"] = volume_apres
        return {"applique": "apply_gaussian_filter", "sigma": sigma, "annule": False,
                "qualite_apres": quality_apres_dict}

    @tool
    def normalize_robust_hu(hu_min: float, hu_max: float) -> dict:
        """Normalise le volume CT courant (clip [hu_min,hu_max] puis min-max vers [0,1]) ; renvoie la qualite mesuree apres correction."""
        state["volume"] = agent_tools._normalize_robust_hu_impl(state["volume"], hu_min, hu_max)
        return {"applique": "normalize_robust_hu", "hu_min": hu_min, "hu_max": hu_max,
                "qualite_apres": agent_tools._analyze_image_quality_impl(state["volume"])}

    @tool
    def normalize_mri_zscore() -> dict:
        """Normalise le volume IRM courant par z-score (voxels non nuls) ; renvoie la qualite mesuree apres correction."""
        state["volume"] = agent_tools._normalize_mri_zscore_impl(state["volume"])
        return {"applique": "normalize_mri_zscore",
                "qualite_apres": agent_tools._analyze_image_quality_impl(state["volume"])}

    @tool
    def estimate_window_clipping_fraction(hu_min: float, hu_max: float) -> dict:
        """Calcule la fraction de voxels DANS LA ROI (corps/tissu, pas l'air de fond) du volume courant qui seraient ecrases par le fenetrage [hu_min, hu_max] -- appeler AVANT normalize_robust_hu pour decider si ce fenetrage fixe convient a ce cas."""
        # Restreint a la ROI, pas le volume entier -- voir docstring de
        # _estimate_window_clipping_fraction_impl.
        # Masque frais (pas fige), meme logique que les autres outils de cette
        # fonction -- voir docstring de _build_case_tools.
        roi_mask, _ = agent_tools.estimate_roi_background_masks(state["volume"])
        fraction = agent_tools._estimate_window_clipping_fraction_impl(
            state["volume"], hu_min, hu_max, roi_mask=roi_mask)
        return {"hu_min": hu_min, "hu_max": hu_max, "fraction_clippee": round(fraction, 4)}

    @tool
    def normalize_percentile_adaptive(lo_pct: float = 0.5, hi_pct: float = 99.5) -> dict:
        """Normalise le volume CT courant par percentile adaptatif (alternative robuste a normalize_robust_hu quand le fenetrage fixe est risque) ; renvoie la qualite mesuree apres correction."""
        # Percentiles restreints a la ROI, pas le volume entier (evite la
        # regression observee sur AMOS_amos_0006 avec le volume entier) --
        # voir docstring
        # de _normalize_percentile_hu_impl.
        roi_mask, _ = agent_tools.estimate_roi_background_masks(state["volume"])
        state["volume"] = agent_tools._normalize_percentile_hu_impl(
            state["volume"], lo_pct, hi_pct, roi_mask=roi_mask)
        return {"applique": "normalize_percentile_adaptive", "lo_pct": lo_pct, "hi_pct": hi_pct,
                "qualite_apres": agent_tools._analyze_image_quality_impl(state["volume"])}

    return [analyze_image_quality, compute_snr_3d, detect_metal_artifacts, check_bladder_filling,
            apply_gaussian_filter, normalize_robust_hu, normalize_mri_zscore,
            estimate_window_clipping_fraction, normalize_percentile_adaptive]


# ------------------------------------------------------------------
# Construction du message utilisateur (rapport initial + memoire)
# ------------------------------------------------------------------

def _build_user_message(patient_id: str, modality: str, target_organ: str,
                         quality: dict, snr: float, metal: dict, bladder: Optional[dict],
                         similar_cases: list) -> str:
    parts = [
        f"Nouveau cas a pretraiter : patient {patient_id}, modalite {modality}, organe cible {target_organ}.",
        "",
        "Rapport de qualite initial (deja calcule) :",
        f"  - SNR = {snr:.2f}",
        f"  - quality_score = {quality['quality_score']:.3f} "
        f"(contraste={quality['contrast']:.1f}, nettete={quality['sharpness']:.2f})",
        f"  - artefact metallique : {metal['severity']}"
        + (f" (localisation approx. {metal['location']})" if metal.get("location") else ""),
    ]
    if bladder is not None:
        etat = "adequat" if bladder["adequate"] else "INSUFFISANT"
        parts.append(f"  - remplissage vesical : {etat} ({bladder['estimated_volume_cm3']} cm3)")

    parts.append("")
    if similar_cases:
        parts.append("Cas similaires deja traites avec succes (memoire de l'agent) :")
        for c in similar_cases:
            parts.append(f"  - {c['description']} -> strategie : {c['strategy']}")
    else:
        parts.append("Aucun cas similaire en memoire -- c'est un nouveau type de scan pour l'agent.")

    parts.append("")
    parts.append("Analyse ce cas et applique la strategie de pretraitement appropriee.")
    return "\n".join(parts)


# ------------------------------------------------------------------
# Orchestration principale
# ------------------------------------------------------------------

def run_agent(volume: np.ndarray, patient_id: str, modality: str, target_organ: str,
              spacing: tuple = (1.0, 1.0, 1.0), max_iterations: int = MAX_ITERATIONS_DEFAULT,
              log_dir: Optional[Path] = None, save_to_memory: bool = True):
    """
    Lance l'agent ReAct complet sur un volume. Retourne (decision_log, volume_final).

    Necessite une cle API OpenAI valide (voir .env.example) -- leve
    l'exception d'origine d'OpenAI/LangChain si la cle manque ou est
    invalide, PAS d'avalage silencieux d'erreur.
    """
    from langchain.agents import create_agent

    state = {"volume": np.asarray(volume, dtype=np.float64), "spacing": spacing}
    is_ct = modality.strip().upper() == "CT"

    # --- Phase 1 : perception initiale (cote Python) ---
    # masques ROI/fond recalcules ici (pas figes -- voir _build_case_tools pour
    # pourquoi des masques figes ont ete essayes puis annules le meme jour)
    quality_before = agent_tools._analyze_image_quality_impl(state["volume"])
    snr_before = agent_tools._compute_snr_3d_impl(state["volume"])
    metal = (agent_tools._detect_metal_artifacts_impl(state["volume"]) if is_ct
             else {"detected": False, "severity": "none", "location": None})
    # accepte le nom francais ("vessie", utilise partout ailleurs dans ce depot --
    # system prompt, DecisionLog, main()) ET l'anglais, pour ne pas rater
    # silencieusement ce controle si l'appelant utilise la convention francaise
    bladder = (agent_tools._check_bladder_filling_impl(state["volume"], spacing=spacing)
               if target_organ.strip().lower() in ("bladder", "vessie") else None)

    features = {
        "modality": modality, "target_organ": target_organ,
        "snr": snr_before, "quality_score": quality_before["quality_score"],
        "metal_artifact": bool(metal["detected"]), "metal_severity": metal["severity"],
    }
    if bladder is not None:
        # ratio au seuil minimal (50 cm3, meme defaut que
        # agent_tools._check_bladder_filling_impl) -- comble un champ que
        # memory_manager._describe_features sait deja lire
        # ("bladder_filling_ratio") mais qui n'etait jamais rempli ici, alors
        # que le guide (§3.2.3, phase Memoire) l'inclut explicitement dans
        # l'exemple de vecteur de caracteristiques ("remplissage_vessie=0.8").
        features["bladder_filling_ratio"] = round(bladder["estimated_volume_cm3"] / 50.0, 3)

    # --- Phase 2 : memoire -- cas similaires AVANT le raisonnement ---
    similar_cases = memory_manager_module.retrieve_similar(features, k=3)

    user_message = _build_user_message(patient_id, modality, target_organ,
                                        quality_before, snr_before, metal, bladder, similar_cases)

    # --- Phases 3-4 : boucle ReAct (raisonnement + action/verification) ---
    case_tools = _build_case_tools(state)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(max_iterations=max_iterations)
    agent = create_agent(model=_get_model(), tools=case_tools, system_prompt=system_prompt)

    result = agent.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config={"recursion_limit": max_iterations * 2 + 2},
    )

    messages = result.get("messages", [])
    final_text = messages[-1].content if messages else ""
    strategy_steps = []
    tool_calls_detail = []
    for msg in messages:
        for tc in (getattr(msg, "tool_calls", None) or []):
            strategy_steps.append(f"{tc['name']}({tc.get('args', {})})")
            tool_calls_detail.append({"tool": tc["name"], "args": tc.get("args", {})})
    strategy = " -> ".join(strategy_steps) if strategy_steps else "aucune correction appliquee"

    # --- Phase 4 (suite) : verification OBJECTIVE independante du texte du LLM ---
    quality_after = agent_tools._analyze_image_quality_impl(state["volume"])
    snr_after = agent_tools._compute_snr_3d_impl(state["volume"])

    # ATTENTION (bug corrige) : comparer quality_score avant/apres n'est valide que si
    # aucune normalisation n'a ete appliquee. Des qu'une normalisation (HU ou z-score) a
    # lieu, le volume change d'echelle -- contraste et nettete (50% de quality_score,
    # voir agent_tools._analyze_image_quality_impl) s'effondrent MECANIQUEMENT, meme pour
    # une excellente strategie (c'est explicitement documente dans SYSTEM_PROMPT_TEMPLATE,
    # section "SEUILS DE QUALITE", qui demande au LLM de juger par le SNR dans ce cas).
    # Avec l'ancien critere (quality_score seul), presque CHAQUE cas normalise -- la
    # quasi-totalite des cas reels -- etait marque success=False : fausses ALERTEs dans
    # les logs de decision, et memory_manager.save_decision() jamais declenche (ligne
    # plus bas, conditionnee par success) -- la memoire ChromaDB restait vide meme quand
    # l'agent choisissait exactement la bonne strategie.
    was_hu_normalized = any(step.startswith("normalize_robust_hu") for step in strategy_steps)
    was_percentile_normalized = any(step.startswith("normalize_percentile_adaptive") for step in strategy_steps)
    was_zscored = any(step.startswith("normalize_mri_zscore") for step in strategy_steps)

    if was_zscored:
        # DEUXIEME bug corrige, plus profond que le premier : meme avec des masques
        # ROI/fond FIXES (voir _build_case_tools), le SNR mesure s'effondre
        # systematiquement apres normalize_mri_zscore (confirme sur 5/5 cas IRM reels :
        # -4 a -17 points, avant ET apres l'ajout des masques fixes -- donc PAS un
        # probleme d'estimation de masque). Cause reelle : compute_snr_3d = |moyenne
        # (ROI)| / ecart-type(fond) ; or normalize_mri_zscore CENTRE delibarement le
        # tissu sur une moyenne de 0 (definition meme d'un z-score). |moyenne(ROI)|
        # s'effondre donc vers 0 PAR CONSTRUCTION MATHEMATIQUE, quelle que soit la
        # qualite reelle de l'image -- comparer le SNR avant/apres un z-score n'a tout
        # simplement pas de sens avec cette formule. Verification adaptee : le z-score
        # a-t-il produit les proprietes statistiques attendues (meme critere que
        # test_correction_tools.py -- moyenne proche de 0, ecart-type proche de 1) ?
        #
        # PREMIERE tentative de ce fix (gardee en commentaire pour tracabilite) : tester
        # sur `roi_mask` (masque Otsu fixe) -- ECHOUAIT encore, pour une raison differente
        # de l'estimation de masque : roi_mask ne couvre QUE les tissus les plus BRILLANTS
        # (c'est la definition d'Otsu), un sous-ensemble BIAISE de la population reellement
        # utilisee par normalize_mri_zscore (tous les voxels > 0, tissus sombres inclus).
        # Verifie empiriquement sur amos_0514 : sur roi_mask, moyenne post-zscore = 1.09
        # (pas 0, a cause du biais) ; sur volume > 0 (la vraie population du z-score),
        # moyenne = 0.000000 exactement, comme attendu. Le bon masque de verification est
        # donc celui de normalize_mri_zscore lui-meme (volume != 0), pas roi_mask.
        masque_zscore = state["volume"] != 0
        zscore_vals = state["volume"][masque_zscore]
        success = bool(zscore_vals.size > 0 and abs(zscore_vals.mean()) < 0.3 and 0.5 < zscore_vals.std() < 2.0)
    elif was_hu_normalized or was_percentile_normalized:
        # Seuil recalibre : l'ancien SNR (ecart-type du fond) etait
        # structurellement insensible au bruit apres fenetrage HU (le fond se clippe
        # systematiquement a une valeur quasi-constante) -- SNR>20 etait donc atteint
        # par ~98% des cas reels independamment de la qualite reelle. Le nouveau SNR
        # (bruit local mesure dans le tissu, _estimate_local_noise_std) est sensible au
        # vrai bruit ; nouveau seuil calibre sur 12 cas reels propres vs degrades (std
        # propre=5.46, std degrade(120HU)=1.42) : >3 bon.
        success = (snr_after >= snr_before) or (snr_after > 3.0)
    else:
        success = quality_after["quality_score"] >= quality_before["quality_score"]

    log = agent_tools.DecisionLog(
        patient_id=patient_id, modality=modality, target_organ=target_organ,
        artifacts_detected=([f"metal_{metal['severity']}"] if metal["detected"] else []),
        snr_before=round(snr_before, 3), snr_after=round(snr_after, 3),
        quality_before=quality_before["quality_score"], quality_after=quality_after["quality_score"],
        strategy=strategy,
        # BUG CORRIGE : etait fige a {} -- le guide (§3.2.4) exige explicitement
        # "parametres appliques" comme champ structure du log JSON, distinct du
        # resume textuel `strategy`. Les parametres existaient deja (dans
        # strategy_steps, juste formates en string) mais n'etaient jamais
        # recuperes sous forme structuree.
        parameters={"tool_calls": tool_calls_detail},
        n_iterations=len(strategy_steps),
        llm_decision_text=final_text,
    )
    if not success:
        log.add_verification_step(
            f"ALERTE : qualite non amelioree ({quality_before['quality_score']:.3f} -> "
            f"{quality_after['quality_score']:.3f}) -- revue humaine recommandee.")

    # --- Phase 5 : memorisation si succes reel ---
    if success and save_to_memory and strategy_steps:
        memory_manager_module.save_decision(
            features, strategy, {"success": True, "quality_after": quality_after["quality_score"]})

    log_dir = Path(log_dir) if log_dir else DEFAULT_LOG_DIR
    log.save(log_dir)

    return log, state["volume"]


# ------------------------------------------------------------------
# Test manuel en ligne de commande (guide Mois 2, S7 : "test du
# raisonnement sur 5 cas") -- necessite une cle API valide dans .env.
# ------------------------------------------------------------------

def main():
    import argparse
    import nibabel as nib
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    from test_Analyze_tools import collecter_cas_reels

    parser = argparse.ArgumentParser(description="Test manuel de preprocessing_agent.py sur des cas reels")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--n", type=int, default=3,
                         help="Nombre de cas a tester PAR CORPUS (defaut 3, soit 12 au total sur les "
                              "4 corpus -- meme convention que test_Analyze_tools.py/test_correction_tools.py)")
    args = parser.parse_args()

    cas, comptes = collecter_cas_reels(Path(args.root), args.n)
    print(f"Cas disponibles par corpus : {comptes}")
    print(f"{len(cas)} cas retenus ({args.n} par corpus).")

    # try/except par cas : sur un lot de 50+ cas (validation Mois 2, guide S8), une
    # seule erreur transitoire (quota API, timeout reseau, fichier NIfTI corrompu) ne
    # doit pas annuler tous les logs deja produits pour les cas precedents.
    for c in cas:
        print(f"\n{'=' * 70}\n  Cas : {c['corpus']} -- {c['case_id']}\n{'=' * 70}")
        try:
            vol = nib.load(str(c["image_path"])).get_fdata()
            while vol.ndim > 3:
                vol = vol[..., 0]
            vol = vol.astype(np.float64)

            # Les 4 corpus testes ici (AMOS22, KiTS, FLARE22, BTCV) sont tous
            # majoritairement CT et axes rein pour ce projet (voir guide, Phase 1) --
            # AMOS22 melange CT/IRM (limitation deja documentee, non distinguee ici).
            log, _ = run_agent(vol, patient_id=f"{c['corpus']}_{c['case_id']}",
                                modality="CT", target_organ="rein")
            print(log.clinical_summary())
        except Exception as e:
            print(f"  [ATTENTION] {c['corpus']} -- {c['case_id']} ignore -- echec : {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
