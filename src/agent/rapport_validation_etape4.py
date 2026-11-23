"""
rapport_validation_etape4.py
================================
Rapport PDF de validation finale de l'agent -- Mois 2, Etape 4 (guide,
livrable "Rapport de validation de l'agent"). Lit TOUS les logs JSON de
decision produits par preprocessing_agent.py (agent_logs/, guide : "50+
logs JSON de decisions") et en tire des statistiques agregees : taux de
succes, gain de SNR moyen, strategies choisies, cas difficiles (alertes).

Contrairement a rapport_validation_agent.py (Etapes 1-2, sortie console
brute pour tracabilite technique) et rapport_avancement_mois2.py
(narratif, avant que l'agent ait reellement tourne sur des cas reels),
celui-ci analyse le RESULTAT du fonctionnement reel de l'agent sur des
dizaines de cas.

Usage :
    python rapport_validation_etape4.py
    python rapport_validation_etape4.py --logs-dir ../../agent_logs --output mon_rapport.pdf
"""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage,
)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_LOGS_DIR = REPO_ROOT / "agent_logs"

CORPUS_CONNUS = ["AMOS22", "KiTS", "FLARE22", "BTCV"]

NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
SUMMARY_BG = colors.HexColor("#ebf4fb")
WARN_BG = colors.HexColor("#fdf3d7")
GREEN = colors.HexColor("#22543d")
GREEN_BG = colors.HexColor("#e6f3ec")
RED = colors.HexColor("#9b2c2c")
RED_BG = colors.HexColor("#fbe8e8")


def styles_rapport():
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("T", parent=styles["Title"], textColor=NAVY, spaceAfter=4),
        "sub": ParagraphStyle("S", parent=styles["Normal"], textColor=colors.HexColor("#4A5568")),
        "h2": ParagraphStyle("H2", parent=styles["Heading2"], textColor=NAVY, spaceBefore=16, spaceAfter=8),
        "h3": ParagraphStyle("H3", parent=styles["Heading3"], textColor=NAVY, spaceBefore=10, spaceAfter=4),
        "normal": ParagraphStyle("N", parent=styles["Normal"], fontSize=9.6, leading=13.5),
        "summary": ParagraphStyle("Sum", parent=styles["Normal"], fontSize=9.6, leading=14,
                                   backColor=SUMMARY_BG, borderPadding=9),
        "warn": ParagraphStyle("W", parent=styles["Normal"], fontSize=9.3, leading=13,
                                backColor=WARN_BG, borderPadding=8),
        "mono": ParagraphStyle("Mono", fontName="Courier", fontSize=7.8, leading=10,
                                textColor=colors.HexColor("#1a202c")),
    }


def corpus_de(patient_id: str) -> str:
    for c in CORPUS_CONNUS:
        if patient_id.startswith(c + "_"):
            return c
    return "AUTRE"


def charger_logs(logs_dir: Path) -> list:
    records = []
    for p in sorted(logs_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"  [ATTENTION] {p.name} illisible, ignore ({e})")
            continue
        d["_corpus"] = corpus_de(d.get("patient_id", ""))
        d["_alerte"] = any("ALERTE" in step for step in d.get("verification_steps", []))
        d["_outils_utilises"] = [step.split("(")[0] for step in d.get("strategy", "").split(" -> ")]
        records.append(d)
    return records


def construire_table(data, col_widths, header_bg=NAVY):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8.8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def make_snr_gain_chart(records: list, out_path: Path):
    gains = [r["snr_after"] - r["snr_before"] for r in records]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    ax.hist(gains, bins=15, color="#1F3A5F", edgecolor="white")
    ax.set_xlabel("Gain de SNR (apres - avant)")
    ax.set_ylabel("Nombre de cas")
    ax.set_title("Distribution du gain de SNR sur l'ensemble des cas", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def make_corpus_bar_chart(records: list, out_path: Path):
    par_corpus = Counter(r["_corpus"] for r in records)
    alertes_par_corpus = Counter(r["_corpus"] for r in records if r["_alerte"])
    corpus = [c for c in CORPUS_CONNUS if par_corpus.get(c)]
    totaux = [par_corpus[c] for c in corpus]
    alertes = [alertes_par_corpus.get(c, 0) for c in corpus]
    ok = [t - a for t, a in zip(totaux, alertes)]

    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    x = range(len(corpus))
    ax.bar(x, ok, label="Reussis", color="#1F3A5F")
    ax.bar(x, alertes, bottom=ok, label="Alerte (revue humaine)", color="#c05621")
    ax.set_xticks(list(x))
    ax.set_xticklabels(corpus)
    ax.set_ylabel("Nombre de cas")
    ax.set_title("Cas traites par corpus", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def build_pdf(records: list, out_path: Path, tmp_dir: Path):
    S = styles_rapport()
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.4 * cm, rightMargin=1.4 * cm,
                             topMargin=1.4 * cm, bottomMargin=1.4 * cm)
    story = []

    n_total = len(records)
    n_alertes = sum(1 for r in records if r["_alerte"])
    n_succes = n_total - n_alertes
    gains_snr = [r["snr_after"] - r["snr_before"] for r in records]
    gain_snr_moyen = sum(gains_snr) / n_total if n_total else 0.0
    iterations_moyennes = sum(r["n_iterations"] for r in records) / n_total if n_total else 0.0

    outils_count = Counter()
    for r in records:
        for outil in r["_outils_utilises"]:
            outils_count[outil] += 1

    story.append(Paragraph("Rapport de validation -- Agent adaptatif (Mois 2, Étape 4)", S["title"]))
    story.append(Paragraph("Résultats sur l'ensemble des cas réels traités par l'agent", S["sub"]))
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"Généré le {date.today().strftime('%d/%m/%Y')}", S["sub"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph(
        f"<b>{n_total} cas traités</b> par l'agent ReAct complet (perception, mémoire ChromaDB, "
        f"raisonnement LLM, vérification objective) -- {'conforme' if n_total >= 50 else 'EN DESSOUS'} "
        f"à l'exigence du guide (50+ logs JSON de décisions). <b>{n_succes}/{n_total}</b> cas résolus "
        f"sans alerte, <b>{n_alertes}</b> cas signalés pour revue humaine. Gain de SNR moyen : "
        f"<b>+{gain_snr_moyen:.1f}</b>. Nombre moyen d'itérations par cas : {iterations_moyennes:.1f}.",
        S["summary"]))
    story.append(Spacer(1, 12))

    # --- repartition par corpus ---
    story.append(Paragraph("Répartition par corpus", S["h2"]))
    data = [["Corpus", "Cas traités", "Réussis", "Alertes"]]
    for c in CORPUS_CONNUS:
        sous = [r for r in records if r["_corpus"] == c]
        if not sous:
            continue
        a = sum(1 for r in sous if r["_alerte"])
        data.append([c, str(len(sous)), str(len(sous) - a), str(a)])
    story.append(construire_table(data, [4 * cm, 4 * cm, 4 * cm, 4 * cm]))
    story.append(Spacer(1, 10))

    chart1 = tmp_dir / "corpus_bar.png"
    make_corpus_bar_chart(records, chart1)
    story.append(RLImage(str(chart1), width=16 * cm, height=16 * cm * 3.2 / 8.5))
    story.append(Spacer(1, 10))

    # --- strategies choisies ---
    story.append(Paragraph("Stratégies choisies par l'agent", S["h2"]))
    story.append(Paragraph(
        "Nombre de fois où chaque outil a été appelé, sur l'ensemble des cas (un cas peut appeler "
        "plusieurs outils en séquence).", S["normal"]))
    story.append(Spacer(1, 6))
    data2 = [["Outil", "Appels"]]
    for outil, n in outils_count.most_common():
        data2.append([outil, str(n)])
    story.append(construire_table(data2, [10 * cm, 6 * cm]))
    story.append(Spacer(1, 12))

    # --- distribution du gain SNR ---
    story.append(PageBreak())
    story.append(Paragraph("Amélioration du SNR", S["h2"]))
    chart2 = tmp_dir / "snr_gain.png"
    make_snr_gain_chart(records, chart2)
    story.append(RLImage(str(chart2), width=16 * cm, height=16 * cm * 3.2 / 8.5))
    story.append(Spacer(1, 10))

    # --- cas difficiles / alertes ---
    story.append(Paragraph("Cas difficiles (analyse d'erreurs)", S["h2"]))
    alertes = [r for r in records if r["_alerte"]]
    if not alertes:
        story.append(Paragraph("Aucun cas signalé -- tous les cas ont atteint un résultat jugé "
                                "satisfaisant par la vérification objective.", S["normal"]))
    else:
        story.append(Paragraph(
            "Le guide (Mois 4) demande une analyse des cas où le modèle échoue. Ces cas sont "
            "signalés automatiquement par le pipeline (vérification objective indépendante du "
            "texte du LLM) et conservés pour revue humaine, pas masqués.", S["normal"]))
        story.append(Spacer(1, 6))
        for r in alertes:
            story.append(Paragraph(
                f"<b>{r['patient_id']}</b> ({r['_corpus']}) -- SNR {r['snr_before']:.2f} → "
                f"{r['snr_after']:.2f}, qualité {r['quality_before']:.3f} → {r['quality_after']:.3f}",
                S["h3"]))
            story.append(Paragraph(r.get("llm_decision_text", ""), S["warn"]))
            story.append(Spacer(1, 8))

    # --- extraits de resumes cliniques ---
    story.append(PageBreak())
    story.append(Paragraph("Extraits de résumés cliniques (échantillon)", S["h2"]))
    story.append(Paragraph(
        "Exemples de logs de décision, un par corpus -- traçabilité clinique exigée par le guide "
        "(§3.2.4).", S["normal"]))
    story.append(Spacer(1, 8))
    for c in CORPUS_CONNUS:
        exemple = next((r for r in records if r["_corpus"] == c and not r["_alerte"]), None)
        if not exemple:
            continue
        resume = (
            f"Patient {exemple['patient_id']} ({exemple['modality']}, organe cible : "
            f"{exemple['target_organ']}). SNR : {exemple['snr_before']:.2f} -> "
            f"{exemple['snr_after']:.2f}. Stratégie : {exemple['strategy']}."
        )
        story.append(Paragraph(f"<b>{c}</b>", S["h3"]))
        story.append(Paragraph(resume, S["normal"]))
        story.append(Spacer(1, 6))

    doc.build(story)


def main():
    import tempfile

    parser = argparse.ArgumentParser(description="Rapport de validation PDF -- Mois 2, Etape 4")
    parser.add_argument("--logs-dir", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir) if args.logs_dir else DEFAULT_LOGS_DIR
    out_path = Path(args.output) if args.output else (SCRIPT_DIR / "rapport_validation_etape4.pdf")

    print(f"Lecture des logs dans {logs_dir} ...")
    records = charger_logs(logs_dir)
    print(f"{len(records)} logs charges.")
    if not records:
        print("[ERREUR] Aucun log trouve -- verifie --logs-dir.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        build_pdf(records, out_path, Path(tmp))

    print(f"\nRapport genere : {out_path.resolve()}")


if __name__ == "__main__":
    main()
