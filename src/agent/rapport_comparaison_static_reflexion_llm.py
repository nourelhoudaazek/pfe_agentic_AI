"""
rapport_comparaison_static_reflexion_llm.py
================================================
Ablation a 3 strategies de pretraitement, sur les 40 memes cas reels deja
traites par l'agent LLM (voir rapport_comparaison_agent_40cas.py) :

    1. STATIQUE   : une seule regle fixe (normalize_robust_hu, fenetrage rein)
                    appliquee a TOUS les cas, sans verification ni adaptation --
                    represente un pipeline de pretraitement non adaptatif
                    "classique" (type nnU-Net par defaut).
    2. REFLEXION  : agent_tools.reflexion_loop() -- orchestrateur DETERMINISTE
                    (pas de LLM) qui essaie une cascade fixe de strategies et
                    verifie objectivement (SNR >= 3, seuil recalibre empiriquement)
                    avant d'accepter,
                    escaladant sinon vers la strategie suivante. Isole la
                    valeur de la VERIFICATION/ESCALADE seule, sans raisonnement
                    contextuel.
    3. LLM        : l'agent ReAct complet (preprocessing_agent.py, GPT-4.1) --
                    logs deja produits, REUTILISES ici sans nouvel appel API.

Objectif scientifique : isoler ce que le LLM apporte VRAIMENT par rapport a
une simple boucle de verification deterministe (Reflexion) et par rapport a
l'absence totale d'adaptation (Statique) -- guide §3.2 (justification de
l'architecture agentique), et materiau direct pour le chapitre Resultats du
memoire (comparaison a 3 branches, pas seulement agent vs statique).

NOTE : agent_tools.reflexion_loop() recalculait a l'origine ses
masques ROI/fond UNE SEULE FOIS sur le volume brut, puis les reutilisait pour
chaque strategie testee -- le meme bug deja identifie et corrige pour la
boucle LLM (_build_case_tools() dans preprocessing_agent.py) : des masques
figes avant clipping HU cassent le calcul du SNR sur la majorite des cas
reels. Corrige directement dans agent_tools.py (reflexion_loop recalcule
desormais les masques sur le volume corrige a chaque tentative), pour que
cette comparaison ne soit pas faussee par un bug deja connu par ailleurs.

Usage :
    python rapport_comparaison_static_reflexion_llm.py --root "C:\\...\\Datasets"
"""

import argparse
import json
import statistics
import sys
from functools import partial
from pathlib import Path

import numpy as np
import nibabel as nib
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "data"))

import agent_tools  # noqa: E402
from test_Analyze_tools import collecter_cas_reels  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_LOG_DIR = REPO_ROOT / "agent_logs"

NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
SUMMARY_BG = colors.HexColor("#ebf4fb")
WARN_BG = colors.HexColor("#fdf3d7")
GREEN = colors.HexColor("#22543d")
RED = colors.HexColor("#9b2c2c")

HU_REIN = (-100, 300)
# Seuil recalibre : l'ancien SNR_CIBLE=20.0 reposait sur un critere
# (ecart-type du fond) devenu structurellement invalide apres fenetrage
# HU. Doit rester identique au seuil "bon" de
# SYSTEM_PROMPT_TEMPLATE (preprocessing_agent.py) et de _analyze_image_quality_impl
# (agent_tools.py), sous peine de forcer artificiellement la branche Reflexion a
# escalader toute la cascade sur presque chaque cas (gain_requis ~15-18 au lieu de
# quelques points, car les nouvelles valeurs de SNR evoluent sur une echelle ~3-10
# et non plus ~20-100).
SNR_CIBLE = 3.0  # meme seuil absolu que SYSTEM_PROMPT_TEMPLATE (preprocessing_agent.py)

CASCADE_REFLEXION = [
    ("HU_rein", partial(agent_tools._normalize_robust_hu_impl, hu_min=HU_REIN[0], hu_max=HU_REIN[1])),
    ("HU_rein+gauss0.5", lambda v: agent_tools._apply_gaussian_filter(
        agent_tools._normalize_robust_hu_impl(v, *HU_REIN), sigma=0.5)),
    ("HU_rein+gauss1.0", lambda v: agent_tools._apply_gaussian_filter(
        agent_tools._normalize_robust_hu_impl(v, *HU_REIN), sigma=1.0)),
    ("HU_rein+gauss2.0", lambda v: agent_tools._apply_gaussian_filter(
        agent_tools._normalize_robust_hu_impl(v, *HU_REIN), sigma=2.0)),
]


def styles_rapport():
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("T", parent=styles["Title"], textColor=NAVY, spaceAfter=4),
        "sub": ParagraphStyle("S", parent=styles["Normal"], textColor=colors.HexColor("#4A5568")),
        "h2": ParagraphStyle("H2", parent=styles["Heading2"], textColor=NAVY, spaceBefore=16, spaceAfter=8),
        "normal": ParagraphStyle("N", parent=styles["Normal"], fontSize=9.5, leading=13),
        "summary": ParagraphStyle("Sum", parent=styles["Normal"], fontSize=9.5, leading=14,
                                   backColor=SUMMARY_BG, borderPadding=8),
        "warn": ParagraphStyle("W", parent=styles["Normal"], fontSize=9.5, leading=14,
                                backColor=WARN_BG, borderPadding=8),
    }


def charger_volume(image_path: Path) -> np.ndarray:
    vol = nib.load(str(image_path)).get_fdata()
    while vol.ndim > 3:
        vol = vol[..., 0]
    return vol.astype(np.float64)


def traiter_cas(volume: np.ndarray) -> dict:
    """Calcule les 2 branches non-LLM (statique, reflexion) sur un volume."""
    quality_before = agent_tools._analyze_image_quality_impl(volume)
    snr_before = quality_before["snr"]

    # --- Statique : une regle fixe, aucune verification ---
    static_corrected = agent_tools._normalize_robust_hu_impl(volume, *HU_REIN)
    q_static = agent_tools._analyze_image_quality_impl(static_corrected)

    # --- Reflexion : cascade deterministe avec verification objective ---
    # seuil absolu SNR>=20 encode comme gain minimal dynamique (relatif au snr_before
    # de CE cas), car reflexion_loop() verifie un GAIN par rapport au volume de depart,
    # pas une valeur absolue -- voir docstring du module pour la justification complete.
    gain_requis = max(0.0, SNR_CIBLE - snr_before)
    resultat_reflexion = agent_tools.reflexion_loop(
        volume, CASCADE_REFLEXION, min_snr_gain=gain_requis, min_quality_gain=0.0)
    q_reflexion = agent_tools._analyze_image_quality_impl(resultat_reflexion.volume)

    return {
        "snr_before": snr_before,
        "quality_before": quality_before["quality_score"],
        "static_snr_after": q_static["snr"],
        "static_quality_after": q_static["quality_score"],
        "reflexion_snr_after": q_reflexion["snr"],
        "reflexion_quality_after": q_reflexion["quality_score"],
        "reflexion_strategy": resultat_reflexion.strategy_used,
        "reflexion_n_tentatives": len(resultat_reflexion.attempts),
        "reflexion_alert": resultat_reflexion.alert,
    }


def charger_log_llm(patient_id: str, log_dir: Path) -> dict:
    log_path = log_dir / f"{patient_id}.json"
    if not log_path.is_file():
        return None
    with open(log_path, encoding="utf-8") as f:
        return json.load(f)


def table_comparaison(lignes: list) -> Table:
    data = [["Patient", "SNR avant", "Statique", "Reflexion", "LLM",
             "Tentatives\n(Refl. / LLM)"]]
    rows_hard = []
    for i, r in enumerate(lignes, start=1):
        data.append([
            r["patient_id"], f"{r['snr_before']:.2f}",
            f"{r['static_snr_after']:.1f}", f"{r['reflexion_snr_after']:.1f}",
            f"{r['llm_snr_after']:.1f}",
            f"{r['reflexion_n_tentatives']} / {r['llm_n_iterations']}",
        ])
        if r["reflexion_n_tentatives"] > 1 or r["llm_n_iterations"] > 1:
            rows_hard.append(i)
    t = Table(data, colWidths=[4.5 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 3.0 * cm])
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    for i in rows_hard:
        style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fdf3d7")))
    t.setStyle(TableStyle(style))
    return t


def build_pdf(lignes: list, out_path: Path):
    S = styles_rapport()
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.4 * cm, rightMargin=1.4 * cm,
                             topMargin=1.4 * cm, bottomMargin=1.4 * cm)
    story = []

    story.append(Paragraph("Ablation -- Statique vs Reflexion vs Agent LLM", S["title"]))
    story.append(Paragraph(
        f"{len(lignes)} cas reels (memes cas que rapport_comparaison_agent_40cas.py). "
        f"Isole la contribution du raisonnement LLM par rapport a une simple boucle de "
        f"verification deterministe (Reflexion, agent_tools.reflexion_loop) et a l'absence "
        f"totale d'adaptation (Statique, une regle fixe pour tous les cas).", S["sub"]))
    story.append(Spacer(1, 0.4 * cm))

    n_hard_reflexion = sum(1 for r in lignes if r["reflexion_n_tentatives"] > 1)
    n_hard_llm = sum(1 for r in lignes if r["llm_n_iterations"] > 1)
    n_accord = sum(1 for r in lignes if (r["reflexion_n_tentatives"] > 1) == (r["llm_n_iterations"] > 1))
    n_alert_reflexion = sum(1 for r in lignes if r["reflexion_alert"])

    snr_static = statistics.mean(r["static_snr_after"] for r in lignes)
    snr_reflexion = statistics.mean(r["reflexion_snr_after"] for r in lignes)
    snr_llm = statistics.mean(r["llm_snr_after"] for r in lignes)

    story.append(Paragraph("Synthese", S["h2"]))
    story.append(Paragraph(
        f"SNR final moyen -- Statique : <b>{snr_static:.1f}</b> · "
        f"Reflexion : <b>{snr_reflexion:.1f}</b> · LLM : <b>{snr_llm:.1f}</b>.<br/><br/>"
        f"Cas juges \"difficiles\" (escalade necessaire, &gt;1 tentative) : "
        f"<b>{n_hard_reflexion}/{len(lignes)}</b> par Reflexion, "
        f"<b>{n_hard_llm}/{len(lignes)}</b> par le LLM -- "
        f"accord sur {n_accord}/{len(lignes)} cas quant a savoir si une escalade etait necessaire. "
        f"Reflexion a declare {n_alert_reflexion} cas en echec total (aucune strategie de la "
        f"cascade n'a atteint SNR&ge;{SNR_CIBLE:.0f}).<br/><br/>"
        f"<b>Lecture :</b> si Statique echoue souvent la ou Reflexion et LLM reussissent tous les "
        f"deux de maniere comparable, la valeur ajoutee vient surtout de la VERIFICATION/ESCALADE "
        f"(peu couteuse, sans LLM) plutot que du raisonnement contextuel. Si le LLM reussit la ou "
        f"Reflexion echoue (ou l'inverse), c'est la preuve directe d'une valeur ajoutee -- ou d'une "
        f"limite -- propre au raisonnement LLM par rapport a une cascade fixe.",
        S["summary"]))
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("Detail par cas (lignes surlignees = escalade cote Reflexion et/ou LLM)", S["h2"]))
    story.append(table_comparaison(lignes))

    doc.build(story)
    print(f"Rapport genere : {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--log-dir", type=str, default=str(DEFAULT_LOG_DIR))
    parser.add_argument("--output", type=str,
                         default=str(SCRIPT_DIR / "rapport_comparaison_static_reflexion_llm.pdf"))
    args = parser.parse_args()

    root = Path(args.root)
    log_dir = Path(args.log_dir)
    cas, comptes = collecter_cas_reels(root, args.n)
    print(f"Cas disponibles par corpus : {comptes}")
    print(f"{len(cas)} cas retenus.")

    lignes = []
    manquants_llm = []
    for i, c in enumerate(cas, start=1):
        patient_id = f"{c['corpus']}_{c['case_id']}"
        log_llm = charger_log_llm(patient_id, log_dir)
        if log_llm is None:
            manquants_llm.append(patient_id)
            continue

        volume = charger_volume(c["image_path"])
        resultat = traiter_cas(volume)
        resultat["patient_id"] = patient_id
        resultat["corpus"] = c["corpus"]
        resultat["llm_snr_after"] = log_llm["snr_after"]
        resultat["llm_quality_after"] = log_llm["quality_after"]
        resultat["llm_n_iterations"] = log_llm["n_iterations"]
        lignes.append(resultat)
        print(f"  [{i}/{len(cas)}] {patient_id} -- "
              f"statique={resultat['static_snr_after']:.1f} "
              f"reflexion={resultat['reflexion_snr_after']:.1f} "
              f"(tentatives={resultat['reflexion_n_tentatives']}) "
              f"llm={resultat['llm_snr_after']:.1f}")

    if manquants_llm:
        print(f"ATTENTION : {len(manquants_llm)} cas sans log LLM existant, ignores : {manquants_llm}")

    build_pdf(lignes, Path(args.output))


if __name__ == "__main__":
    main()
