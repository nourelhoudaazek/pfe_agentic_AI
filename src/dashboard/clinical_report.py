"""
clinical_report.py -- Interpretation clinique indicative + rapport PDF par patient.
=====================================================================================
Rapport par patient avec les descripteurs anatomiques et leur interpretation,
presente pour faciliter le travail du medecin.

IMPORTANT (honnetete scientifique, cf. standard du projet) : les plages de reference
ci-dessous proviennent de la litterature radiologique publiee (sources citees dans
REFERENCES ci-dessous), PAS de valeurs inventees. Elles servent d'aide a la lecture
("dans la plage habituelle" / "a verifier") et ne remplacent JAMAIS une interpretation
clinique par un radiologue -- ce point est rappele explicitement dans l'UI et le PDF.
Seuls les organes pour lesquels une plage publiee et sourcee a ete trouvee sont
notes (rein, prostate) ; la vessie affiche la valeur brute SANS statut (voir
SANS_REFERENCE_LABELS), faute de reference fiable identifiee -- pas de plage
fabriquee. Rate/foie, hors perimetre clinique urologique de ce projet, ne sont
pas interpretes ici (voir reference ecartee ci-dessous).

REFERENCES (verifiees individuellement le 2026-12-03 -- DOI/URL resolus, tableaux
lus directement dans le texte integral des articles, voir journal de decisions) :
  [1] Ozcan et al. "Age, Sex, and Laterality-Based Evaluation of Renal Volume and
      Surface Area Using CT-Based Three-Dimensional Segmentation." Life.
      2026;16(8):1347. doi:10.3390/life16081347 -- DOI verifie, article reel, PMC
      PMC13514506. Etude CT (meme modalite que ce pipeline), 291 sujets / 582 reins,
      segmentation 3D automatisee. Table 2 ("All Ages"), valeurs moyenne+/-ecart-
      type exactes lues dans le texte integral :
        Femme : droit 142.52+/-30.71 mL, gauche 146.36+/-32.89 mL
        Homme : droit 165.70+/-33.33 mL, gauche 170.25+/-33.58 mL
      -> rein (par cote) : moyenne +/- 2 ecarts-types par sexe/cote, enveloppe
         combinee (min des bornes basses, max des bornes hautes), arrondie
         [80, 240] mL.
      Recoupement independant (non utilise comme source principale, modalite IRM
      differente de ce pipeline CT, mais valeurs concordantes -- renforce la
      confiance) : Dabers/Sass et al. (cohorte SHIP-TREND), "Age- and Sex-Specific
      Reference Values for Renal Volume... An MRI-Based Study." J Clin Med.
      2024;13(3):769. doi:10.3390/jcm13030769, PMC PMC10856696, N=1815. Medianes
      (toutes ages) lues dans Table 2 : femme droit 138 mL / gauche 144 mL,
      homme droit 174 mL / gauche 180 mL -- du meme ordre que Ozcan et al.
  [2] American Urological Association (AUA), "Management of Benign Prostatic
      Hyperplasia/Lower Urinary Tract Symptoms (BPH/LUTS) Guideline", 2021
      (amendee 2023). https://www.auanet.org/guidelines/guidelines/benign-prostatic-
      hyperplasia-(bph)-guideline -- recommande (preuve de grade A) de proposer un
      inhibiteur de la 5-alpha-reductase lorsque le volume prostatique estime est
      > 30 cc, pour reduire le risque de PROGRESSION de l'HBP -- seuil de decision
      therapeutique chez un patient deja suivi pour HBP, PAS un seuil diagnostique
      de l'HBP elle-meme. Utilise ici comme simple seuil d'alerte (volume mesure),
      avec cette nuance. Le Merck Manual, cite dans une version anterieure de ce
      fichier, a ete retire : son wording exact n'a pas pu etre verifie
      independamment.

  Reference ecartee lors de la verification (2026-12-03) : Kim DW, Ha J, Lee SS,
  et al., Radiology. 2021;301(2):339-347 (foie/rate) -- article reel (DOI verifie)
  mais SANS RAPPORT avec ce fichier : foie et rate ne sont plus interpretes ici
  (hors perimetre clinique urologique du projet) -- citation orpheline supprimee.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
GREEN = colors.HexColor("#22543d")
GREEN_BG = colors.HexColor("#e6f3ec")
ORANGE = colors.HexColor("#92400e")
ORANGE_BG = colors.HexColor("#fdf3d7")
GREY_TXT = colors.HexColor("#64748b")

# {cle_colonne_csv: (label, (min_mL, max_mL), source)}
# Recentre sur les 3 organes cibles du projet (rein, prostate, vessie) --
# rate/foie retires (hors perimetre clinique de ce pipeline urologique).
REFERENCE_RANGES: dict[str, tuple[str, tuple[float, float], str]] = {
    "right_kidney_volume_ml": ("Rein droit", (80.0, 240.0), "Ozcan et al., 2026 (CT)"),
    "left_kidney_volume_ml": ("Rein gauche", (80.0, 240.0), "Ozcan et al., 2026 (CT)"),
}
# Seuil unilateral (alerte au-dessus seulement) : decision therapeutique HBP (AUA),
# pas un seuil diagnostique -- voir nuance dans le docstring du module.
THRESHOLD_ABOVE: dict[str, tuple[str, float, str]] = {
    "prostate_uterus_volume_ml": ("Prostate", 30.0, "AUA Guideline 2021/2023 (seuil HBP)"),
}

# Libelles francais des organes sans plage sourcee (volume affiche a titre
# informatif uniquement, voir SANS_REFERENCE ci-dessous).
SANS_REFERENCE_LABELS = {
    "bladder": "Vessie",
}
SANS_REFERENCE = list(SANS_REFERENCE_LABELS.keys())

# ---------------------------------------------------------------------------
# Descripteurs au-dela du volume (demande utilisatrice -- rapport recentre sur
# les 3 organes cibles du projet : rein, prostate, vessie). Noms de colonnes
# EXACTS produits par feature_extraction.py -- rien n'est invente ici ; si une
# colonne est absente du CSV (ex. descripteurs tumeur, qui exigent le modele
# Phase 2 rein+tumeur, non branche dans pipeline_main.py/Phase 1 actuel), la
# ligne correspondante est simplement omise du rapport plutot que de produire
# une valeur fabriquee.
# ---------------------------------------------------------------------------

def interpret_descriptors(features: dict) -> list[dict]:
    """Retourne une ligne par organe interprete : {organe, volume_mL, plage,
    statut (normal/a_verifier/sans_reference), source}."""
    rows = []
    for col, (label, (lo, hi), source) in REFERENCE_RANGES.items():
        vol = features.get(col)
        if vol is None or float(vol) <= 0:
            continue
        vol = float(vol)
        statut = "normal" if lo <= vol <= hi else "a_verifier"
        rows.append({"organe": label, "volume_mL": vol, "plage": f"{lo:.0f}-{hi:.0f}",
                     "statut": statut, "source": source})
    for col, (label, seuil, source) in THRESHOLD_ABOVE.items():
        vol = features.get(col)
        if vol is None or float(vol) <= 0:
            continue
        vol = float(vol)
        statut = "a_verifier" if vol > seuil else "normal"
        rows.append({"organe": label, "volume_mL": vol, "plage": f"< {seuil:.0f}",
                     "statut": statut, "source": source})
    for organe_prefix in SANS_REFERENCE:
        col = f"{organe_prefix}_volume_ml"
        vol = features.get(col)
        if vol is None or float(vol) <= 0:
            continue
        label = SANS_REFERENCE_LABELS[organe_prefix]
        # Pas de "source" ici -- le statut "sans_reference" (colonne Statut) dit deja
        # clairement qu'aucune plage n'a ete trouvee ; la colonne Source reste reservee
        # aux organes avec une reference clinique reelle (rein, prostate) pour eviter
        # toute confusion entre "source citee" et "absence de source".
        rows.append({"organe": label, "volume_mL": float(vol), "plage": "--",
                     "statut": "sans_reference", "source": "--"})
    return rows


def interpret_kidney_tumor(features: dict) -> dict | None:
    """Descripteurs rein/tumeur (ratio, localisation, distance au bord) --
    None si absents du CSV (necessite le modele Phase 2 rein+tumeur, pas
    branche dans le pipeline Phase 1 actuel -- voir note dans le dashboard)."""
    ratio = features.get("ratio_tumeur_rein")
    if ratio is None:
        return None
    ratio = float(ratio)
    if ratio < 0.3:
        chirurgie = "Nephrectomie partielle envisageable (ratio < 0.3)"
    elif ratio > 0.5:
        chirurgie = "Nephrectomie totale probable (ratio > 0.5)"
    else:
        chirurgie = "Zone intermediaire (0.3-0.5) -- a discuter au cas par cas"
    localisation = features.get("tumeur_localisation")
    dist = features.get("dist_tumeur_bord_rein_mm")
    if dist is not None:
        dist = float(dist)
        if dist < 5:
            type_tumeur = "Exophytique (< 5mm) -- chirurgie plus simple"
        elif dist > 20:
            type_tumeur = "Endophytique (> 20mm) -- chirurgie complexe, risque de perte renale"
        else:
            type_tumeur = "Mesophytique (5-20mm)"
    else:
        type_tumeur = None
    return {
        "ratio_tumeur_rein": ratio,
        "ratio_parenchyme_sain": features.get("ratio_parenchyme_sain"),
        "chirurgie_indicative": chirurgie,
        "localisation": localisation,
        "distance_bord_mm": dist,
        "type_tumeur": type_tumeur,
    }


def interpret_prostate(features: dict) -> dict | None:
    """Dimensions prostatiques + PSA density -- None si prostate absente du
    masque (patiente de sexe feminin, ou organe hors champ de vue)."""
    vol = features.get("prostate_volume_ellipsoide_cm3")
    if vol is None:
        return None
    psa_density = features.get("PSA_density")
    psa_statut = None
    if psa_density is not None:
        psa_statut = "a_verifier" if float(psa_density) > 0.15 else "normal"
    return {
        "longueur_mm": features.get("prostate_longueur_cranio_caudale_mm"),
        "largeur_mm": features.get("prostate_largeur_transverse_mm"),
        "hauteur_mm": features.get("prostate_hauteur_anteroposterieure_mm"),
        "volume_ellipsoide_cm3": float(vol),
        "psa_density": psa_density,
        "psa_statut": psa_statut,
    }


def agent_interpretation_text(log: dict) -> str:
    """Phrase en langage clair resumant la decision de l'agent, pour un lecteur
    non technicien (medecin) -- pas de nouveau calcul, relit le log existant."""
    snr_before = log.get("snr_before")
    snr_after = log.get("snr_after")
    strategy = log.get("strategy", "N/A")
    if snr_before is None or snr_after is None:
        return "Decision de l'agent non disponible pour ce cas."
    if strategy and strategy.lower() not in ("aucun_traitement_supplementaire", "none", "n/a"):
        return (f"Image jugee initialement bruitee ou de qualite incertaine "
                f"(SNR={snr_before:.2f}). L'agent a applique : {strategy}. "
                f"SNR apres traitement = {snr_after:.2f}.")
    return (f"Image jugee de bonne qualite d'emblee (SNR={snr_before:.2f}) -- "
            f"aucun traitement correctif supplementaire applique.")


def build_patient_report_pdf(output_path: Path, patient_id: str, features: dict,
                               decision_log: dict | None, strategy_summary: str | None = None) -> None:
    """Genere un rapport PDF 1-2 pages par patient (volumes + interpretation
    indicative + decision de l'agent) -- meme palette que les rapports
    rapport_comparaison_*.py du projet, pour coherence visuelle."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Title"], textColor=NAVY, spaceAfter=4)
    sub_style = ParagraphStyle("S", parent=styles["Normal"], textColor=GREY_TXT)
    h2_style = ParagraphStyle("H2", parent=styles["Heading2"], textColor=NAVY, spaceBefore=14, spaceAfter=6)
    normal_style = ParagraphStyle("N", parent=styles["Normal"], fontSize=9.5, leading=13)
    warn_style = ParagraphStyle("W", parent=styles["Normal"], fontSize=8.5, leading=12,
                                  textColor=GREY_TXT, backColor=LIGHT, borderPadding=6)

    doc = SimpleDocTemplate(str(output_path), pagesize=A4,
                             leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                             topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    story = [
        Paragraph("Rapport patient -- Pipeline agentique de segmentation", title_style),
        Paragraph(f"Patient : {patient_id}  --  Genere le "
                  f"{datetime.now().strftime('%Y-%m-%d %H:%M')}", sub_style),
        Spacer(1, 10),
        Paragraph("Document d'aide a la lecture issu d'un pipeline automatique de "
                  "recherche (segmentation nnU-Net + agent de pretraitement adaptatif). "
                  "NE CONSTITUE PAS UN DIAGNOSTIC -- toute anomalie signalee doit etre "
                  "confirmee par un radiologue a partir des images sources.", warn_style),
    ]

    story.append(Paragraph("Volumes par organe et interpretation indicative", h2_style))
    interp = interpret_descriptors(features)
    if not interp:
        story.append(Paragraph("Aucun descripteur de volume disponible pour ce patient.", normal_style))
    else:
        STATUT_LABEL = {"normal": "Dans la plage habituelle", "a_verifier": "A verifier",
                        "sans_reference": "Pas de plage sourcee"}
        data = [["Organe", "Volume (mL)", "Plage indicative", "Statut", "Source"]]
        row_colors = []
        for row in interp:
            data.append([row["organe"], f"{row['volume_mL']:.1f}", row["plage"],
                         STATUT_LABEL[row["statut"]], row["source"]])
            row_colors.append(row["statut"])
        table = Table(data, colWidths=[3.2 * cm, 2.4 * cm, 3.0 * cm, 3.4 * cm, 4.8 * cm])
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ]
        for i, statut in enumerate(row_colors, start=1):
            if statut == "a_verifier":
                style_cmds.append(("BACKGROUND", (3, i), (3, i), ORANGE_BG))
                style_cmds.append(("TEXTCOLOR", (3, i), (3, i), ORANGE))
            elif statut == "normal":
                style_cmds.append(("BACKGROUND", (3, i), (3, i), GREEN_BG))
                style_cmds.append(("TEXTCOLOR", (3, i), (3, i), GREEN))
        table.setStyle(TableStyle(style_cmds))
        story.append(table)
        story.append(Spacer(1, 6))
        story.append(Paragraph(
            "Plages indicatives issues de la litterature radiologique (adultes), non "
            "ajustees au sexe/taille de ce patient specifique -- voir sources dans "
            "clinical_report.py. \"Pas de plage sourcee\" = volume affiche a titre "
            "informatif uniquement, aucun seuil clinique fiable identifie.",
            warn_style))

    tumor = interpret_kidney_tumor(features)
    if tumor:
        story.append(Paragraph("Rein -- analyse tumorale", h2_style))
        data = [["Descripteur", "Valeur", "Lecture indicative"]]
        data.append(["Ratio tumeur/rein", f"{tumor['ratio_tumeur_rein']:.2f}",
                     tumor["chirurgie_indicative"]])
        if tumor.get("localisation"):
            data.append(["Localisation (pole)", tumor["localisation"], "Influence la voie d'abord chirurgicale"])
        if tumor.get("distance_bord_mm") is not None:
            data.append(["Distance tumeur-bord (mm)", f"{tumor['distance_bord_mm']:.1f}",
                         tumor.get("type_tumeur") or "--"])
        t = Table(data, colWidths=[4.5 * cm, 3.5 * cm, 8.8 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ]))
        story.append(t)
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            "Indications chirurgicales a titre d'aide a la lecture uniquement (seuils "
            "de la litterature urologique generale) -- decision therapeutique reservee "
            "au chirurgien/urologue.", warn_style))

    prostate = interpret_prostate(features)
    if prostate:
        story.append(Paragraph("Prostate", h2_style))
        data = [["Descripteur", "Valeur"]]
        if prostate.get("longueur_mm") is not None:
            data.append(["Longueur cranio-caudale (mm)", f"{prostate['longueur_mm']:.1f}"])
            data.append(["Largeur transverse (mm)", f"{prostate['largeur_mm']:.1f}"])
            data.append(["Hauteur antero-posterieure (mm)", f"{prostate['hauteur_mm']:.1f}"])
        data.append(["Volume ellipsoide (cm3)", f"{prostate['volume_ellipsoide_cm3']:.1f}"])
        if prostate.get("psa_density") is not None:
            label = "PSA density (ng/mL/cm3)"
            val = f"{prostate['psa_density']:.3f}"
            if prostate["psa_statut"] == "a_verifier":
                val += "  (> 0.15 -- a verifier)"
            data.append([label, val])
        t = Table(data, colWidths=[8.5 * cm, 8.3 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ]))
        story.append(t)

    if any(features.get(f"{k}_volume_ml", 0) for k in ("bladder",)):
        story.append(Paragraph("Vessie", h2_style))
        story.append(Paragraph(
            "Volume disponible ci-dessus. L'epaisseur de la paroi vesicale "
            "n'est PAS calculee par ce pipeline : les jeux de donnees utilises "
            "annotent la vessie comme organe plein (lumiere et paroi "
            "confondues), pas comme un anneau separe -- une mesure "
            "d'epaisseur a partir de cette annotation produirait un chiffre "
            "sans valeur clinique reelle plutot qu'une mesure fiable. "
            "Choix assume, pas un oubli.", warn_style))

    story.append(Paragraph("Decision de l'agent de pretraitement", h2_style))
    if decision_log:
        story.append(Paragraph(agent_interpretation_text(decision_log), normal_style))
    else:
        story.append(Paragraph("Log de decision non disponible pour ce patient.", normal_style))
    if strategy_summary:
        story.append(Spacer(1, 4))
        story.append(Paragraph(strategy_summary, normal_style))

    doc.build(story)
