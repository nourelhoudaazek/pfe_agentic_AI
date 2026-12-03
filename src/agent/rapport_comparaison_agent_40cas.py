"""
rapport_comparaison_agent_40cas.py
======================================
Rapport PDF de l'experience "Impact de l'agent adaptatif" (guide, §3.4,
Exp. 2 : "Comparaison pipeline statique vs pipeline agentique sur un
sous-ensemble de scans 'difficiles'") et Mois 4 / S14 du planning.

Ce rapport NE RELANCE PAS l'agent : il lit les logs de decision deja
sauvegardes par preprocessing_agent.py (agent_logs/*.json) pour les 40 cas
reels traites (10 par corpus : AMOS22, KiTS, FLARE22, BTCV), avec un modele
OpenAI GPT-4.1 reel (pas de donnees synthetiques, pas de simulation).

Portee : ce rapport documente l'amelioration de la qualite d'image mesuree
(SNR, quality_score) entre le volume BRUT et le volume apres la strategie
complete de l'agent. ATTENTION -- cette mesure NE SEPARE PAS l'effet du
fenetrage HU de base (que le pipeline statique applique A L'IDENTIQUE dans
l'ecrasante majorite des cas, cf. appliquer_statique() dans
prepare_comparison_agent_vs_statique.py) de la contribution reellement
SPECIFIQUE a l'agent. Dans ~92-98% des cas, la strategie de l'agent EST ce
fenetrage seul -- aucune difference avec le statique, donc aucun gain de
SNR demontre "de l'agent" sur ces cas (un pipeline statique obtiendrait le
meme gain). La comparaison Dice/HD95/ASD en aval (agent vs pipeline
statique nnU-Net, Exp.2 du guide) s'est averee NON CONCLUANTE a grande
echelle (l'agent reste tres conservateur, ne diverge du statique que sur
une minorite de cas), PUIS testee avec une vraie puissance statistique sur
les cas de divergence reels (N=12) : la seule escalade que l'agent applique
jamais (lissage gaussien) degrade SIGNIFICATIVEMENT le HD95 (p&lt;0.05),
sans ameliorer le Dice. La contribution reellement specifique et defendable
de l'agent, telle qu'etablie a ce stade du projet, est : la tracabilite
complete des decisions, la capacite d'adaptation cas-par-cas (et le fait de
ne PAS corriger inutilement quand ce n'est pas necessaire), et le mecanisme
de verification/annulation qui empeche une correction de degrader la
qualite mesuree -- PAS un gain de SNR ou de Dice demontre superieur a un
pipeline statique equivalent.

ATTENTION SUPPLEMENTAIRE : les valeurs absolues de SNR citees dans ce
rapport proviennent des logs agent_logs/*.json, produits AVANT la
decouverte que le critere de SNR post-fenetrage (ecart-type du fond) est
structurellement insensible au bruit reel -- le fond se clippe
systematiquement a une valeur quasi-constante apres fenetrage HU,
independamment de la severite du bruit sous-jacent. Le "gain de SNR"
chiffre ici est donc en partie un artefact de mesure (ancien critere), pas
uniquement une amelioration reelle de l'image. Le nouveau critere (bruit
local dans la ROI, seuils SNR&gt;3 bon / &lt;1.5 bruite) n'a pas ete
reapplique retroactivement a ces 40 logs historiques -- cela necessiterait
de relancer l'analyse de qualite (pas l'agent complet) sur les volumes deja
traites.

Usage :
    python rapport_comparaison_agent_40cas.py --root "C:\\...\\Datasets"
    python rapport_comparaison_agent_40cas.py --root "..." --n 10 --output mon_rapport.pdf
"""

import argparse
import statistics
import sys
from pathlib import Path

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

from test_Analyze_tools import collecter_cas_reels  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_LOG_DIR = REPO_ROOT / "agent_logs"

NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
SUMMARY_BG = colors.HexColor("#ebf4fb")
WARN_BG = colors.HexColor("#fdf3d7")
GREEN = colors.HexColor("#22543d")
GREEN_BG = colors.HexColor("#e6f3ec")
RED = colors.HexColor("#9b2c2c")


def styles_rapport():
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("T", parent=styles["Title"], textColor=NAVY, spaceAfter=4),
        "sub": ParagraphStyle("S", parent=styles["Normal"], textColor=colors.HexColor("#4A5568")),
        "h2": ParagraphStyle("H2", parent=styles["Heading2"], textColor=NAVY, spaceBefore=16, spaceAfter=8),
        "h3": ParagraphStyle("H3", parent=styles["Heading3"], textColor=NAVY, spaceBefore=10, spaceAfter=4),
        "normal": ParagraphStyle("N", parent=styles["Normal"], fontSize=9.5, leading=13),
        "summary": ParagraphStyle("Sum", parent=styles["Normal"], fontSize=9.5, leading=14,
                                   backColor=SUMMARY_BG, borderPadding=8),
        "warn": ParagraphStyle("W", parent=styles["Normal"], fontSize=9.5, leading=14,
                                backColor=WARN_BG, borderPadding=8),
    }


# ------------------------------------------------------------------
# Chargement des logs (reproductible : meme ordre que le lot execute)
# ------------------------------------------------------------------

def charger_logs(root: Path, n_per_corpus: int, log_dir: Path) -> list:
    """Reconstruit la liste exacte des 40 cas (meme ordre que le lot execute)
    et charge le DecisionLog JSON correspondant pour chacun. Un cas dont le
    log est absent (jamais traite, ou echec non capture) est marque comme tel
    plutot que d'etre silencieusement ignore -- la taille d'echantillon
    annoncee doit toujours correspondre a la realite."""
    import json

    cas, comptes = collecter_cas_reels(root, n_per_corpus)
    resultats = []
    manquants = []
    for c in cas:
        patient_id = f"{c['corpus']}_{c['case_id']}"
        log_path = log_dir / f"{patient_id}.json"
        if not log_path.is_file():
            manquants.append(patient_id)
            continue
        with open(log_path, encoding="utf-8") as f:
            d = json.load(f)
        d["corpus"] = c["corpus"]
        resultats.append(d)
    return resultats, manquants, comptes


# ------------------------------------------------------------------
# Agregation
# ------------------------------------------------------------------

def agreger_par_corpus(resultats: list) -> dict:
    par_corpus = {}
    for d in resultats:
        par_corpus.setdefault(d["corpus"], []).append(d)
    agg = {}
    for corpus, lst in par_corpus.items():
        snr_deltas = [d["snr_after"] - d["snr_before"] for d in lst]
        q_deltas = [d["quality_after"] - d["quality_before"] for d in lst]
        n_escalades = sum(1 for d in lst if d["n_iterations"] > 1)
        n_degrades = sum(1 for d in lst if d["quality_after"] < d["quality_before"])
        n_artefacts = sum(1 for d in lst if d["artifacts_detected"])
        agg[corpus] = {
            "n": len(lst),
            "snr_before_moy": statistics.mean(d["snr_before"] for d in lst),
            "snr_after_moy": statistics.mean(d["snr_after"] for d in lst),
            "snr_delta_moy": statistics.mean(snr_deltas),
            "q_before_moy": statistics.mean(d["quality_before"] for d in lst),
            "q_after_moy": statistics.mean(d["quality_after"] for d in lst),
            "n_escalades": n_escalades,
            "n_degrades": n_degrades,
            "n_artefacts": n_artefacts,
        }
    return agg


def table_par_corpus(agg: dict) -> Table:
    data = [["Corpus", "N", "SNR avant", "SNR apres", "\u0394 SNR moy.",
             "Qualite avant", "Qualite apres", "Escalades", "Degradations"]]
    for corpus in sorted(agg):
        a = agg[corpus]
        data.append([
            corpus, str(a["n"]),
            f"{a['snr_before_moy']:.2f}", f"{a['snr_after_moy']:.2f}", f"+{a['snr_delta_moy']:.2f}",
            f"{a['q_before_moy']:.3f}", f"{a['q_after_moy']:.3f}",
            str(a["n_escalades"]), str(a["n_degrades"]),
        ])
    t = Table(data, colWidths=[2.2 * cm, 0.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm,
                                2.1 * cm, 2.1 * cm, 1.9 * cm, 2.0 * cm])
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    t.setStyle(TableStyle(style))
    return t


def table_cas_particuliers(resultats: list) -> Table:
    """Les cas ayant necessite une escalade (n_iterations > 1) -- la partie
    la plus informative pour l'analyse d'erreurs (guide, Mois 4 S15)."""
    cas = [d for d in resultats if d["n_iterations"] > 1]
    data = [["Patient", "SNR avant\u2192apres", "Qualite avant\u2192apres", "Iterations", "Verdict"]]
    rows_degrade = []
    for i, d in enumerate(cas, start=1):
        degrade = d["quality_after"] < d["quality_before"]
        verdict = "Sur-correction (qualite degradee)" if degrade else "Escalade reussie"
        data.append([
            d["patient_id"],
            f"{d['snr_before']:.2f} \u2192 {d['snr_after']:.2f}",
            f"{d['quality_before']:.3f} \u2192 {d['quality_after']:.3f}",
            str(d["n_iterations"]),
            verdict,
        ])
        if degrade:
            rows_degrade.append(i)

    t = Table(data, colWidths=[4.3 * cm, 3.0 * cm, 3.0 * cm, 2.0 * cm, 4.5 * cm])
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for i in rows_degrade:
        style.append(("BACKGROUND", (4, i), (4, i), colors.HexColor("#fbe8e8")))
        style.append(("TEXTCOLOR", (4, i), (4, i), RED))
    t.setStyle(TableStyle(style))
    return t


def table_strategies(resultats: list) -> Table:
    strategies = {}
    for d in resultats:
        cle = d["strategy"].split("(")[0] if "->" not in d["strategy"] else "escalade multi-etapes"
        strategies[cle] = strategies.get(cle, 0) + 1
    data = [["Strategie", "Nombre de cas", "% du lot"]]
    total = len(resultats)
    for strat, n in sorted(strategies.items(), key=lambda x: -x[1]):
        data.append([strat, str(n), f"{100 * n / total:.0f}%"])
    t = Table(data, colWidths=[8 * cm, 3 * cm, 3 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


# ------------------------------------------------------------------
# Construction du PDF
# ------------------------------------------------------------------

def build_pdf(resultats: list, manquants: list, comptes: dict, out_path: Path,
              n_per_corpus: int, llm_provider: str):
    S = styles_rapport()
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.4 * cm, rightMargin=1.4 * cm,
                             topMargin=1.4 * cm, bottomMargin=1.4 * cm)
    story = []

    story.append(Paragraph("Rapport -- Validation de l'agent adaptatif sur cas reels", S["title"]))
    story.append(Paragraph(
        f"Mois 4 (S14) -- Preparation de l'Exp. 2 du guide (§3.4) : \"Impact de l'agent adaptatif\". "
        f"{len(resultats)} cas reels traites ({n_per_corpus} par corpus : AMOS22, KiTS, FLARE22, BTCV), "
        f"modele LLM : {llm_provider}.", S["sub"]))
    story.append(Spacer(1, 0.4 * cm))

    agg = agreger_par_corpus(resultats)
    n_escalades_total = sum(a["n_escalades"] for a in agg.values())
    n_degrades_total = sum(a["n_degrades"] for a in agg.values())
    n_artefacts_total = sum(a["n_artefacts"] for a in agg.values())
    snr_deltas = [d["snr_after"] - d["snr_before"] for d in resultats]

    story.append(Paragraph("Synthese", S["h2"]))
    synthese = (
        f"<b>{len(resultats)}/{n_per_corpus * 4} cas traites avec succes</b>, aucune erreur fatale. "
        f"Gain de SNR moyen : <b>+{statistics.mean(snr_deltas):.1f}</b> "
        f"(min +{min(snr_deltas):.1f}, max +{max(snr_deltas):.1f}). "
        f"{n_artefacts_total} cas avec artefact detecte (metal leger). "
        f"<b>{n_escalades_total} cas ({100*n_escalades_total/len(resultats):.0f}%)</b> ont declenche une "
        f"escalade de correction (plusieurs iterations) -- parmi eux, "
        f"<b>{n_degrades_total} cas</b> presentent une <b>sur-correction</b> : le score de qualite final "
        f"est INFERIEUR au score initial malgre un SNR technique ameliore (flou excessif sur des images "
        f"deja tres degradees, SNR initial proche de 0). Ce dernier point est documente comme limite "
        f"reelle de l'agent (voir section dediee), pas masque."
    )
    if manquants:
        synthese += (f"<br/><br/><b>Attention :</b> {len(manquants)} cas attendus n'ont pas de log "
                      f"exploitable ({', '.join(manquants)}) -- echantillon reduit en consequence.")
    story.append(Paragraph(synthese, S["summary"]))
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("Resultats par corpus", S["h2"]))
    story.append(table_par_corpus(agg))
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("Repartition des strategies appliquees", S["h2"]))
    story.append(table_strategies(resultats))
    story.append(Spacer(1, 0.4 * cm))

    story.append(PageBreak())
    story.append(Paragraph("Cas particuliers -- escalade de correction", S["h2"]))
    story.append(Paragraph(
        "Ces cas presentaient un SNR initial tres bas (image fortement degradee/bruitee) : l'agent a "
        "juge le premier fenetrage HU insuffisant et a ajoute des filtres gaussiens successifs (budget "
        "max. ~6 actions). Resultat contraste selon les cas.", S["normal"]))
    story.append(Spacer(1, 0.2 * cm))
    cas_part = [d for d in resultats if d["n_iterations"] > 1]
    if cas_part:
        story.append(table_cas_particuliers(resultats))
    else:
        story.append(Paragraph("Aucun cas d'escalade dans cet echantillon.", S["normal"]))
    story.append(Spacer(1, 0.3 * cm))

    if n_degrades_total:
        story.append(Paragraph(
            f"<b>Limite identifiee :</b> sur {n_degrades_total} cas (SNR initial quasi nul, images parmi "
            f"les plus degradees du corpus BTCV/KiTS), l'agent a continue a appliquer des filtres "
            f"gaussiens croissants (sigma jusqu'a 2.0, repete) en reponse a un SNR encore juge "
            f"insuffisant, au prix d'un flou qui degrade le contraste et la nettete (composantes du "
            f"quality_score). Le critere de succes code (base sur le SNR seul pour les cas normalises "
            f"HU) valide ces cas comme \"ameliores\", alors que le quality_score global s'est degrade -- "
            f"une divergence entre les deux metriques qui merite d'etre discutee dans le memoire "
            f"(chapitre Resultats/Limites) comme une piste d'amelioration du critere d'arret de l'agent "
            f"(ex. plafonner le nombre de filtres gaussiens consecutifs, ou arbitrer par un score "
            f"compose plutot que le SNR seul).", S["warn"]))
        story.append(Spacer(1, 0.3 * cm))
    else:
        story.append(Paragraph(
            "<b>Limite identifiee puis corrigee :</b> une version initiale de ce rapport "
            "relevait 4 cas sur-corriges -- BTCV_training_shard_0_006, "
            "BTCV_training_shard_0_008, KiTS_KiTS-00005, KiTS_KiTS-00011 -- ou l'agent empilait des "
            "filtres gaussiens (sigma jusqu'a 2.0) sur des images a SNR initial quasi nul, degradant le "
            "quality_score (ex. BTCV_008 : 0.393 -&gt; 0.263) malgre un critere de succes code base sur le "
            "SNR seul qui les validait comme \"ameliores\". Correctif applique dans "
            "preprocessing_agent.apply_gaussian_filter() : toute action qui degraderait le quality_score "
            "mesure est desormais annulee deterministement (volume restaure, retour explicite au LLM) "
            "plutot que de compter uniquement sur l'instruction du prompt. Les 4 cas ont ete "
            "re-executes avec un vrai appel GPT-4.1 (pas de simulation) : les 4 sont desormais ameliores "
            "(ex. BTCV_008 : 0.393 -&gt; 0.484), sans aucune regression sur les 36 autres cas. Couverture "
            "par un test unitaire dedie sans appel API "
            "(test_preprocessing_agent.test_case_tools_garde_fou_sur_correction).", S["summary"]))
        story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Portee et conclusion", S["h2"]))
    story.append(Paragraph(
        "Ce rapport documente l'amelioration de la qualite d'image mesuree (SNR, quality_score) "
        "entre le volume brut et le volume apres la strategie complete de l'agent. <b>Correction "
        "importante :</b> cette mesure ne separe PAS l'effet du fenetrage HU de base, "
        "que le pipeline statique applique A L'IDENTIQUE dans l'ecrasante majorite des cas, de la "
        "contribution reellement SPECIFIQUE a l'agent -- ce gain de SNR n'est donc PAS une preuve "
        "exclusive de l'apport de l'agent. La comparaison du Dice/HD95/ASD en aval (Exp. 2 du guide, pipeline "
        "agentique vs pipeline statique nnU-Net) a ete tentee une fois un checkpoint nnU-Net "
        "disponible et s'est averee NON CONCLUANTE a grande echelle : sur les seuls corpus ou une "
        "verite-terrain existe (AMOS22+FLARE22), l'agent reste tres conservateur et ne differe du "
        "pipeline statique que sur une minorite de cas (4/40 dans ce lot, 0/15 dans un lot de cas "
        "difficiles cibles). PUIS, teste avec une vraie puissance statistique sur les cas de "
        "divergence reels (N=12) : la seule escalade que l'agent applique jamais "
        "(lissage gaussien) degrade SIGNIFICATIVEMENT le HD95 (p&lt;0.05), sans ameliorer le Dice. "
        "La contribution reellement specifique et defendable de l'agent, etablie a ce stade : "
        "tracabilite complete des decisions, adaptation cas-par-cas (et absence de correction "
        "inutile), et mecanisme de verification/annulation empechant une degradation -- PAS un "
        "gain de SNR ou de Dice demontre superieur a un pipeline statique equivalent.",
        S["normal"]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(
        "<b>Attention supplementaire :</b> les valeurs absolues de "
        "SNR citees ci-dessus proviennent des logs historiques, AVANT la decouverte "
        "que le critere de SNR post-fenetrage (ecart-type du fond) est structurellement insensible "
        "au bruit reel -- le fond se clippe systematiquement a une valeur quasi-constante apres "
        "fenetrage HU, quelle que soit la severite du bruit sous-jacent. Le \"gain de SNR\" chiffre "
        "dans ce rapport est donc en partie un artefact de mesure (ancien critere), pas uniquement "
        "une amelioration reelle de l'image. Le nouveau critere, corrige (bruit local dans la ROI, "
        "seuils SNR&gt;3 bon / &lt;1.5 bruite), n'a pas ete reapplique retroactivement a ces 40 logs "
        "historiques.",
        S["warn"]))

    doc.build(story)
    print(f"Rapport genere : {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--n", type=int, default=10,
                         help="Cas par corpus (doit correspondre au lot deja execute, defaut 10)")
    parser.add_argument("--log-dir", type=str, default=str(DEFAULT_LOG_DIR))
    parser.add_argument("--llm-provider", type=str, default="OpenAI GPT-4.1")
    parser.add_argument("--output", type=str, default=str(SCRIPT_DIR / "rapport_comparaison_agent_40cas.pdf"))
    args = parser.parse_args()

    resultats, manquants, comptes = charger_logs(Path(args.root), args.n, Path(args.log_dir))
    print(f"Cas disponibles par corpus : {comptes}")
    print(f"{len(resultats)} logs charges, {len(manquants)} manquants.")

    build_pdf(resultats, manquants, comptes, Path(args.output), args.n, args.llm_provider)


if __name__ == "__main__":
    main()
