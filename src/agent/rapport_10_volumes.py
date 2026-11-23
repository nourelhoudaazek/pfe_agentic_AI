"""
rapport_10_volumes.py
=============================================
Générer un rapport PDF visuel 

1. Sans --root : 10 scénarios synthétiques
2. Avec --root: N vrais cas PAR CORPUS (défaut N=3, soit 3 AMOS22 + 3 KiTS + 3 FLARE22 + 3 BTCV = 12 cas).

Pour chaque cas (synthétique ou réel), le rapport montre:
    -la coupe choisie (variance max), avec taille 
    -les masques ROI (tisuu, vert) et fond(air, rouge pointillé) superposés sur l'image
    -Toutes les mesures: SNR, Qualité, Contraste, Netteté, Métal (sévérité + localistaion), Vessie (adéquation + volume cm3)
    -taille du volume complet, nbre voxels ROI / fond

Usage :
    python rapport_10_volumes.py
    python rapport_10_volumes.py --root "C:\\chemin\\vers\\Datasets" --n 3
    python rapport_10_volumes.py --output mon_rapport.pdf
"""

import argparse
import sys
import tempfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot  as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from test_Analyze_tools import construire_10_volumes, collecter_cas_reels
from agent_tools import (
    _analyze_image_quality_impl, _compute_snr_3d_impl,
    _detect_metal_artifacts_impl, _check_bladder_filling_impl,
    estimate_roi_background_masks,
)


NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
SUMMARY_BG = colors.HexColor("#ebf4fb")
WARN_BG = colors.HexColor("#fdf3d7")

def meilleure_coupe(volume: np.ndarray) -> int:
    """
    L'indice de la Coupe(numéro) avec la plus grande variance (plus de détails)
    """
    variances = [volume[:, :, z].var() for z in range(volume.shape[2])]  #liste de nombre (variance de chaque image 2D située à Z (nbre de coupes))
    return int(np.argmax(variances))

def analyser_cas_complet(volume: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> dict:
    """
    Calcule toutes les mesures + les masques ROI et fond pour volume donné
    """
    roi_mask, bg_mask = estimate_roi_background_masks(volume)
    quality = _analyze_image_quality_impl(volume, roi_mask=roi_mask, bg_mask=bg_mask)
    snr = _compute_snr_3d_impl(volume, roi_mask=roi_mask, bg_mask=bg_mask)
    metal = _detect_metal_artifacts_impl(volume)
    bladder = _check_bladder_filling_impl(volume, spacing=spacing)

    return {
        "quality": quality, "snr": snr, "metal": metal, "bladder": bladder,
        "roi_mask": roi_mask, "bg_mask": bg_mask,
        "shape": volume.shape,
        "n_roi_voxels": int(roi_mask.sum()), "n_bg_voxels": int(bg_mask.sum())
    }


def generate_image_details(volume: np.ndarray, resultats: dict, titre: str, idx: int, tmp_dir: Path) -> Path:
    """
    Générer une image à 2 coupes : coupe brute , coupe avec les masques ROI(vert) et fond(rouge pointillé) superposés
    """

    z = meilleure_coupe(volume)
    coupe = volume[:, :, z]
    roi_coupe = resultats["roi_mask"][:, :, z]
    bg_coupe = resultats["bg_mask"][:, :, z]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))

    axes[0].imshow(coupe.T, cmap="gray", origin="lower")
    axes[0].set_title(f"Coupe brute {z}/{volume.shape[2]-1}\nforme du volume : {volume.shape}", fontsize=9)
    axes[0].axis("off")

    axes[1].imshow(coupe.T, cmap="gray", origin="lower")
    if roi_coupe.any():
        axes[1].contour(roi_coupe.T, levels=[0.5], colors="#27ae60", linewidths=2)
    if bg_coupe.any():
        axes[1].contour(bg_coupe.T, levels=[0.5], colors="#e74c3c", linewidths=1, linestyles="dashed")

    axes[1].set_title(f"ROI (vert, {resultats['n_roi_voxels']} vox.) / "
                        f"fond (rouge pointille, {resultats['n_bg_voxels']} vox.)", fontsize=9)
    axes[1].axis("off")

    fig.suptitle(titre, fontsize=11, fontweight="bold")
    fig.tight_layout()

    png_path = tmp_dir / f"cas_{idx:02d}.png"
    fig.savefig(png_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return png_path


def construire_table_mesures(resultats: dict) -> Table:
    styles = getSampleStyleSheet()
    cell_style = ParagraphStyle("Cell", parent=styles["Normal"], fontSize=7.5, leading=9)

    metal, bladder = resultats["metal"], resultats["bladder"]
    lignes_brutes = [
        ["Mesure", "Valeur"],
        ["Forme du volume", str(resultats["shape"])],
        ["SNR (ratio simple)", f"{resultats['snr']:.2f}"],
        ["Score de qualite", f"{resultats['quality']['quality_score']:.3f}"],
        ["Contraste", f"{resultats['quality']['contrast']:.1f}"],
        ["Nettete (texture)", f"{resultats['quality']['sharpness']:.2f}"],
        ["Voxels ROI / fond", f"{resultats['n_roi_voxels']} / {resultats['n_bg_voxels']}"],
        ["Metal detecte", f"{metal['detected']} ({metal['severity']})"],
        ["Localisation metal", str(metal["location"]) if metal["location"] else "--"],
        ["Vessie adequate", str(bladder["adequate"])],
        ["Volume vesical estime", f"{bladder['estimated_volume_cm3']} cm3"],
    ]

    table_data = [[Paragraph(str(c), cell_style) for c in ligne] for ligne in lignes_brutes]

    t = Table(table_data, colWidths=[3.6 * cm, 4.4 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))

    return t

def build_pdf_syn(scenarios: list, tmp_dir: Path, out_path: Path):

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Title"], textColor=NAVY, spaceAfter=4)
    sub_style = ParagraphStyle("S", parent=styles["Normal"], textColor=colors.HexColor("#4A5568"))
    h2_style = ParagraphStyle("H2", parent=styles["Heading2"], textColor=NAVY, spaceBefore=14, spaceAfter=8)
    normal = ParagraphStyle("N", parent=styles["Normal"], fontSize=9.5, leading=13)
    summary_style = ParagraphStyle("Sum", parent=normal, backColor=SUMMARY_BG, borderPadding=8, leading=15)

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.3*cm, rightMargin=1.3*cm,
                             topMargin=1.3*cm, bottomMargin=1.3*cm)
    story = [
        Paragraph("Rapport detaille -- 10 volumes synthetiques", title_style),
        Paragraph("4 outils d'analyse (Perception) -- masques ROI/fond visualises", sub_style),
        Spacer(1, 10),
        Paragraph("<b>10 scenarios</b>, chacun isolant UNE variable -- verite attendue connue pour chacun.",
                   summary_style),
        Spacer(1, 12),
    ]
 

    for i, s in enumerate(scenarios, 1):
        vol = s["volume"]
        resultats = analyser_cas_complet(vol, spacing=(1.5, 1.5, 3.0))
        titre = f"#{s['id']} -- {s['nom']}"
        png = generate_image_details(vol, resultats, titre, i, tmp_dir)
 
        story.append(Paragraph(titre, h2_style))
        story.append(Paragraph(f"<i>Attendu : {s['attendu']}</i>", normal))
        story.append(Spacer(1, 4))
        img = RLImage(str(png), width=13 * cm, height=6.5 * cm)
        table = construire_table_mesures(resultats)
        cote_a_cote = Table([[img, table]], colWidths=[13.2 * cm, 5.5 * cm])
        cote_a_cote.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(cote_a_cote)
        story.append(Spacer(1, 14))

    doc.build(story)


def build_pdf_reel(cas_reels: list, tmp_dir: Path, out_path: Path, root: str):
    import nibabel as nib

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Title"], textColor=NAVY, spaceAfter=4)
    sub_style = ParagraphStyle("S", parent=styles["Normal"], textColor=colors.HexColor("#4A5568"))

    h2_style = ParagraphStyle("H2", parent=styles["Heading2"], textColor=NAVY, spaceBefore=14, spaceAfter=8)

    normal = ParagraphStyle("N", parent=styles["Normal"], fontSize=9.5, leading=13)
    summary_style = ParagraphStyle("Sum", parent=normal, backColor=SUMMARY_BG, borderPadding=8, leading=15)
    warn_style = ParagraphStyle("W", parent=normal, backColor=WARN_BG, borderPadding=8, leading=15)

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.3*cm, rightMargin=1.3*cm,
                             topMargin=1.3*cm, bottomMargin=1.3*cm)

    story = [
        Paragraph("Rapport detaille -- cas reels", title_style),
        Paragraph(f"Source : {root} -- 4 outils d'analyse (Perception)", sub_style),

        Spacer(1, 10),
        Paragraph(f"<b>{len(cas_reels)} cas reels</b> trouves via dataset_utils.py.", summary_style),
        Spacer(1, 8),
        Paragraph("Contrairement au mode synthetique, la 'bonne reponse' n'est PAS connue ici -- "
                  "ce rapport montre le comportement reel des outils, pas une verification.", warn_style),
        Spacer(1, 12),
    ]

    for i, c in enumerate(cas_reels, 1):
        try:
            vol = nib.load(str(c["image_path"])).get_fdata()
            while vol.ndim > 3:
                vol = vol[..., 0]
            vol = vol.astype(np.float64)
        except Exception as e:
            story.append(Paragraph(f"{c['corpus']} -- {c['case_id']} : ECHEC DE CHARGEMENT ({e})", normal))
            continue

        resultats = analyser_cas_complet(vol)
        titre = f"{c['corpus']} -- {c['case_id']}"
        png = generate_image_details(vol, resultats, titre, i, tmp_dir)

        story.append(Paragraph(titre, h2_style))
        story.append(Paragraph(f"<i>Fichier : {Path(c['image_path']).name}</i>", normal))
        story.append(Spacer(1, 4))
        img = RLImage(str(png), width=13 * cm, height=6.5 * cm)
        table = construire_table_mesures(resultats)
        cote_a_cote = Table([[img, table]], colWidths=[13.2 * cm, 5.5 * cm])
        cote_a_cote.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(cote_a_cote)
        story.append(Spacer(1, 14))
 
    doc.build(story)



def main():
    parser = argparse.ArgumentParser(description="Rapport PDF detaille -- synthetique ou reel")
    parser.add_argument("--root", type=str, default=None, help="Dossier racine pour de vrais cas (optionnel)")
    parser.add_argument("--n", type=int, default=3,
                         help="Nombre de cas reels a inclure PAR CORPUS (defaut 3, soit 12 au total sur les 4 corpus)")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        if args.root:
            out_path = Path(args.output) if args.output else (SCRIPT_DIR / "rapport_Analyze_Tools_Reel.pdf")
            print(f"Recherche de {args.n} vrais cas par corpus sous {args.root}...")
            cas, comptes = collecter_cas_reels(Path(args.root), args.n)
            print(f"Cas disponibles par corpus : {comptes}")
            print(f"{len(cas)} cas retenus. Generation du rapport...")
            build_pdf_reel(cas, tmp_dir, out_path, args.root)
        else:
            out_path = Path(args.output) if args.output else (SCRIPT_DIR / "rapport_Analyze_Tools_Syn.pdf")
            print("Construction des 10 volumes synthetiques...")
            scenarios = construire_10_volumes()
            print("Generation du rapport...")
            build_pdf_syn(scenarios, tmp_dir, out_path)

    print(f"\nRapport genere : {out_path.resolve()}")


if __name__ == "__main__":
    main()