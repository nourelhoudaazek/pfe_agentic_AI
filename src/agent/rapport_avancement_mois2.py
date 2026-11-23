"""
rapport_avancement_mois2.py
===============================
Rapport PDF de progression -- Mois 2 du guide (chapitre 5, "Agent +
Donnees") : etat des 4 etapes (agent_tools.py, memory_manager.py,
preprocessing_agent.py, validation), decisions d'architecture prises et
pourquoi, et ce qui reste bloque en attendant une cle API OpenAI.

Contrairement a rapport_validation_agent.py (sortie console brute, pour
tracabilite technique) ou rapport_correction_tools.py (visuel avant/apres),
ce rapport est un etat d'avancement narratif -- destine a etre relu (ou
partage avec l'encadrante) sans avoir a parcourir le code ou la
conversation.

Usage :
    python rapport_avancement_mois2.py
    python rapport_avancement_mois2.py --output mon_rapport.pdf
"""

import argparse
from datetime import date
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
)

SCRIPT_DIR = Path(__file__).resolve().parent

NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
SUMMARY_BG = colors.HexColor("#ebf4fb")
WARN_BG = colors.HexColor("#fdf3d7")
GREEN = colors.HexColor("#22543d")
GREEN_BG = colors.HexColor("#e6f3ec")
ORANGE = colors.HexColor("#c05621")
ORANGE_BG = colors.HexColor("#fdf1de")


def styles_rapport():
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("T", parent=styles["Title"], textColor=NAVY, spaceAfter=4),
        "sub": ParagraphStyle("S", parent=styles["Normal"], textColor=colors.HexColor("#4A5568")),
        "h2": ParagraphStyle("H2", parent=styles["Heading2"], textColor=NAVY, spaceBefore=16, spaceAfter=8),
        "h3": ParagraphStyle("H3", parent=styles["Heading3"], textColor=NAVY, spaceBefore=10, spaceAfter=4),
        "normal": ParagraphStyle("N", parent=styles["Normal"], fontSize=9.8, leading=14),
        "bullet": ParagraphStyle("B", parent=styles["Normal"], fontSize=9.8, leading=14, leftIndent=12),
        "summary": ParagraphStyle("Sum", parent=styles["Normal"], fontSize=9.8, leading=14,
                                   backColor=SUMMARY_BG, borderPadding=9),
        "warn": ParagraphStyle("W", parent=styles["Normal"], fontSize=9.8, leading=14,
                                backColor=WARN_BG, borderPadding=9),
        "code": ParagraphStyle("Code", fontName="Courier", fontSize=8.3, leading=11,
                                textColor=colors.HexColor("#1a202c")),
    }


def table_statut_etapes() -> Table:
    data = [
        ["Etape", "Contenu (guide, Mois 2)", "Statut"],
        ["1. agent_tools.py", "4 outils d'analyse + 3 outils de correction, tests S5/S6", "TERMINEE"],
        ["2. memory_manager.py", "Memoire vectorielle ChromaDB, tests S8", "TERMINEE"],
        ["3. preprocessing_agent.py", "Agent ReAct LangChain/GPT-4, prompt systeme, test S7", "CONSTRUITE -- test LLM bloque (cle API)"],
        ["4. Validation", "50+ logs JSON, rapport de validation de l'agent", "BLOQUEE (depend de l'etape 3)"],
    ]
    t = Table(data, colWidths=[4.2 * cm, 8.3 * cm, 5.5 * cm])
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    statuts = {1: GREEN_BG, 2: GREEN_BG, 3: ORANGE_BG, 4: colors.HexColor("#fbe8e8")}
    couleurs_texte = {1: GREEN, 2: GREEN, 3: ORANGE, 4: colors.HexColor("#9b2c2c")}
    for i in statuts:
        style.append(("BACKGROUND", (2, i), (2, i), statuts[i]))
        style.append(("TEXTCOLOR", (2, i), (2, i), couleurs_texte[i]))
    t.setStyle(TableStyle(style))
    return t


def table_fichiers() -> Table:
    data = [
        ["Fichier", "Type"],
        ["src/agent/agent_tools.py", "modifie (fix ROI)"],
        ["src/agent/test_correction_tools.py", "nouveau"],
        ["src/agent/rapport_correction_tools.py", "nouveau"],
        ["src/agent/rapport_validation_agent.py", "nouveau"],
        ["src/agent/memory_manager.py", "nouveau"],
        ["src/agent/test_memory_manager.py", "nouveau"],
        ["src/agent/preprocessing_agent.py", "nouveau"],
        ["src/agent/test_preprocessing_agent.py", "nouveau"],
        [".env.example", "nouveau"],
        ["requirements.txt", "mis a jour (sentence-transformers)"],
        ["README.md", "mis a jour (sections Mois 2)"],
    ]
    t = Table(data, colWidths=[11 * cm, 7 * cm], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("FONTNAME", (0, 1), (0, -1), "Courier"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def build_pdf(out_path: Path):
    S = styles_rapport()
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.4 * cm, rightMargin=1.4 * cm,
                             topMargin=1.4 * cm, bottomMargin=1.4 * cm)
    story = []

    story.append(Paragraph("Rapport d'avancement -- Mois 2", S["title"]))
    story.append(Paragraph("Agent adaptatif de pretraitement -- Agentic AI for Healthcare", S["sub"]))
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"Genere le {date.today().strftime('%d/%m/%Y')}", S["sub"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "Les Etapes 1 a 3 du Mois 2 (guide, chapitre 5) sont construites et validees dans la "
        "mesure du possible sans cle API. L'Etape 3 (agent ReAct) est complete cote code mais son "
        "test reel et l'Etape 4 entiere attendent une cle API OpenAI valide.", S["summary"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Statut par etape", S["h2"]))
    story.append(table_statut_etapes())
    story.append(Spacer(1, 10))

    # --- Etape 1 ---
    story.append(PageBreak())
    story.append(Paragraph("Etape 1 -- agent_tools.py : fix ROI + tests de correction", S["h2"]))

    story.append(Paragraph("Probleme identifie", S["h3"]))
    story.append(Paragraph(
        "Le seuillage d'Otsu seul (methode specifiee par le guide, §3.4) classe la table de "
        "scanner tantot comme ROI, tantot comme fond, selon sa densite relative au seuil -- de "
        "facon incoherente d'un cas a l'autre. Confirme visuellement : table comptee dans le ROI "
        "sur AMOS22 (amos_0001), exclue sur KiTS (KiTS-00000). Pollue le SNR/la qualite mesures "
        "avec une structure qui n'est ni tissu ni air.", S["normal"]))

    story.append(Paragraph("Solution", S["h3"]))
    story.append(Paragraph(
        "Ajout de <font name='Courier'>_isolate_body_component()</font> : parmi les composantes "
        "connexes 3D du masque brut, ne garder que la plus grande qui ne touche pas les bords X/Y "
        "de l'image (le patient forme une silhouette centrale entouree d'air ; la table traverse "
        "tout le champ de vue, donc touche systematiquement un bord). L'axe Z n'est volontairement "
        "pas verifie -- un volume peut legitimement etre coupe aux limites du patient. Repli sur le "
        "comportement d'origine si aucune composante interieure n'existe (volumes synthetiques de "
        "test, sans marge d'air).", S["normal"]))

    story.append(Paragraph("Resultats mesures", S["h3"]))
    for ligne in [
        "Tests d'analyse (non-regression) : 7/7",
        "Tests de correction -- synthetique (nouveau fichier test_correction_tools.py, gap S6 comble) : 10/10",
        "Tests de correction -- reel (12 cas, 4 corpus) : 12/12",
        "Confirmation visuelle avant/apres sur AMOS22 et KiTS (voir rapport_validation_agent_mois2.pdf)",
    ]:
        story.append(Paragraph(f"&bull; {ligne}", S["bullet"]))
    story.append(Spacer(1, 10))

    # --- Etape 2 ---
    story.append(Paragraph("Etape 2 -- memory_manager.py : memoire vectorielle ChromaDB", S["h2"]))
    story.append(Paragraph(
        "Le vecteur de caracteristiques du scan (SNR, artefact metal, modalite, organe, qualite) "
        "est transforme en courte description textuelle, encodee par "
        "<font name='Courier'>SentenceTransformer('all-MiniLM-L6-v2')</font> (modele recommande "
        "par le guide) plutot que par une metrique de distance definie a la main sur des champs "
        "heterogenes. ChromaDB (<font name='Courier'>PersistentClient</font>) stocke ces "
        "embeddings. Interface exactement celle demandee par le guide : "
        "<font name='Courier'>save_decision(features, strategy, outcome)</font> et "
        "<font name='Courier'>retrieve_similar(features, k=3)</font>.", S["normal"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Validation concrete : une requete « CT rein, SNR=8 (bruite) » retrouve en "
        "premier resultat le cas stocke « CT rein, SNR=7.5 (bruite) » avec une distance "
        "de 0.042, contre 0.26 et 0.57 pour les 2 autres resultats -- et une requete tres "
        "differente (IRM vessie, SNR=30) obtient une distance de 0.61, nettement plus grande. La "
        "recherche semantique fonctionne reellement, pas seulement « ne plante pas ». "
        "4/4 verifications reussies (test_memory_manager.py).", S["normal"]))
    story.append(Spacer(1, 10))

    # --- Etape 3 ---
    story.append(PageBreak())
    story.append(Paragraph("Etape 3 -- preprocessing_agent.py : l'agent ReAct", S["h2"]))

    story.append(Paragraph("Probleme d'architecture decouvert", S["h3"]))
    story.append(Paragraph(
        "Un LLM appelle un outil en generant du JSON -- il ne peut PAS generer un tableau 3D de "
        "plusieurs millions de voxels comme argument. Les 7 outils de agent_tools.py (qui prennent "
        "<font name='Courier'>volume</font> en parametre direct) sont donc inutilisables tels "
        "quels par un vrai agent LLM ; ils ne fonctionnent que pour du code Python qui les appelle "
        "directement (verify_and_apply, reflexion_loop, les scripts de test).", S["normal"]))

    story.append(Paragraph("Solution", S["h3"]))
    story.append(Paragraph(
        "<font name='Courier'>_build_case_tools()</font> construit, pour CHAQUE cas traite, une "
        "nouvelle version fermee (closure) des 7 outils : le volume courant vit dans un etat "
        "Python partage, invisible du LLM. Le LLM ne voit que les petits parametres (sigma, "
        "hu_min, hu_max) ; les outils de correction renvoient non pas le volume mais la qualite "
        "mesuree APRES correction -- ce qui donne au LLM, au tour suivant, la preuve de l'effet de "
        "son action sans outil de verification separe. Valide par test direct : une correction "
        "modifie bien l'etat partage, et un outil d'analyse rappele juste apres reflete bien le "
        "volume corrige.", S["normal"]))

    story.append(Paragraph("Decision technique : create_agent plutot que create_react_agent", S["h3"]))
    story.append(Paragraph(
        "Le plan initial prevoyait <font name='Courier'>langgraph.prebuilt.create_react_agent</font>. "
        "Verification de la signature avant implementation (plutot que de supposer) : cette "
        "fonction est marquee DEPRECIEE dans la version installee, au profit de "
        "<font name='Courier'>langchain.agents.create_agent</font> -- l'API recommandee "
        "actuellement par l'equipe LangChain elle-meme. Decision adoptee en consequence.", S["warn"]))

    story.append(Paragraph("Flux complet de run_agent()", S["h3"]))
    for ligne in [
        "1. Perception initiale -- calculee cote Python (4 outils d'analyse, pas besoin du LLM pour ce premier passage).",
        "2. Memoire -- retrieve_similar() AVANT l'appel LLM, cas similaires injectes dans le message utilisateur.",
        "3-4. Raisonnement + Action/Verification -- boucle ReAct geree par create_agent (budget d'iterations limite, garde-fou contre les boucles infinies).",
        "4 (suite). Verification finale INDEPENDANTE -- la qualite est recalculee cote Python, jamais de confiance aveugle au texte du LLM, pour decider si la strategie est un succes.",
        "5. Memorisation -- si succes reel, save_decision() ; log JSON (DecisionLog) toujours sauvegarde, succes ou echec.",
    ]:
        story.append(Paragraph(f"&bull; {ligne}", S["bullet"]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Ce qui est valide sans cle API (test_preprocessing_agent.py, 12/12)", S["h3"]))
    for ligne in [
        "Les closures d'outils lisent bien l'etat courant et le mutent correctement.",
        "Le message utilisateur (rapport initial + contexte memoire) se construit correctement.",
        "run_agent() echoue PROPREMENT (erreur OpenAI claire : identifiants manquants) et non par un bug interne -- confirme que tout le pipeline (perception, ChromaDB, construction du message) fonctionne jusqu'au dernier maillon.",
    ]:
        story.append(Paragraph(f"&bull; {ligne}", S["bullet"]))
    story.append(Spacer(1, 10))

    # --- Etape 4 ---
    story.append(Paragraph("Etape 4 -- Validation (non commencee)", S["h2"]))
    story.append(Paragraph(
        "Bloquee par construction : necessite une cle API OpenAI fonctionnelle pour faire tourner "
        "l'agent sur 50+ cas reels (4 corpus) et produire les logs JSON + le rapport de validation "
        "exiges par le guide. Rien a signaler avant ce point de blocage.", S["warn"]))
    story.append(Spacer(1, 12))

    # --- Prochaines etapes ---
    story.append(Paragraph("Prochaines etapes", S["h2"]))
    for ligne in [
        "Obtenir une cle API OpenAI (platform.openai.com), la renseigner dans .env (deja exclu par .gitignore).",
        "python src/agent/preprocessing_agent.py --root <racine> --n 5 -- test du raisonnement sur 5 cas (guide, S7).",
        "Si concluant : lancer l'Etape 4 (50+ cas, logs JSON, rapport de validation de l'agent).",
    ]:
        story.append(Paragraph(f"&bull; {ligne}", S["bullet"]))
    story.append(Spacer(1, 14))

    # --- Annexe fichiers ---
    story.append(PageBreak())
    story.append(Paragraph("Annexe -- fichiers crees ou modifies ce Mois 2", S["h2"]))
    story.append(table_fichiers())

    doc.build(story)


def main():
    parser = argparse.ArgumentParser(description="Rapport PDF d'avancement -- Mois 2")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    out_path = Path(args.output) if args.output else (SCRIPT_DIR / "rapport_avancement_mois2.pdf")

    build_pdf(out_path)
    print(f"Rapport genere : {out_path.resolve()}")


if __name__ == "__main__":
    main()
