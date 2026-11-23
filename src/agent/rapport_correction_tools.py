"""
rapport_correction_tools.py
===============================
Rapport PDF visuel pour les 3 outils de correction (apply_gaussian_filter,
normalize_robust_hu, normalize_mri_zscore) -- même esprit que
rapport_10_volumes.py (outils d'analyse), mais montre ici l'effet AVANT/APRÈS
de chaque correction sur une coupe, avec les statistiques associées.

1. Sans --root : 5 scénarios synthétiques, chacun isolant une correction
2. Avec --root : N vrais cas PAR CORPUS (défaut N=3) -- les 3 corrections
   sont appliquées à chaque cas (vérification de comportement, pas de
   "bonne réponse" organe-spécifique connue sur données réelles).

Usage :
    python rapport_correction_tools.py
    python rapport_correction_tools.py --root "C:\\chemin\\vers\\Datasets" --n 3
    python rapport_correction_tools.py --output mon_rapport.pdf
"""

import argparse
import sys
import tempfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from test_Analyze_tools import volume_base, collecter_cas_reels
from agent_tools import (
    _apply_gaussian_filter, _normalize_robust_hu_impl, _normalize_mri_zscore_impl,
    HU_RANGES,
)

NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
SUMMARY_BG = colors.HexColor("#ebf4fb")
WARN_BG = colors.HexColor("#fdf3d7")


def meilleure_coupe(volume: np.ndarray) -> int:
    """L'indice de la coupe avec la plus grande variance (plus de détails)."""
    variances = [volume[:, :, z].var() for z in range(volume.shape[2])]
    return int(np.argmax(variances))


# ============================================================
# Mode synthétique -- 5 scénarios, chacun isolant une correction
# ============================================================

def construire_scenarios_correction():
    scenarios = []

    # 1-2 : lissage gaussien, sigma leger vs fort, meme volume bruite
    v_bruite = volume_base(bruit_std=20.0, seed=3)
    scenarios.append({
        "id": 1, "nom": "Lissage gaussien leger (sigma=0.5)",
        "volume": v_bruite, "correction": "gaussian", "params": {"sigma": 0.5},
    })
    scenarios.append({
        "id": 2, "nom": "Lissage gaussien fort (sigma=2.5)",
        "volume": v_bruite, "correction": "gaussian", "params": {"sigma": 2.5},
    })

    # 3 : normalisation HU, fenetrage rein
    v_ct = volume_base(bruit_std=3.0, seed=0)
    hu_min, hu_max = HU_RANGES["Kidney"]
    scenarios.append({
        "id": 3, "nom": f"Normalisation HU -- fenetre rein [{hu_min:.0f}, {hu_max:.0f}]",
        "volume": v_ct, "correction": "hu", "params": {"hu_min": hu_min, "hu_max": hu_max},
    })

    # 4 : normalisation HU, fenetrage vessie (meme volume, fenetre differente -- montre l'effet du choix d'organe)
    hu_min_v, hu_max_v = HU_RANGES["Bladder"]
    scenarios.append({
        "id": 4, "nom": f"Normalisation HU -- fenetre vessie [{hu_min_v:.0f}, {hu_max_v:.0f}]",
        "volume": v_ct, "correction": "hu", "params": {"hu_min": hu_min_v, "hu_max": hu_max_v},
    })

    # 5 : z-score IRM (fond a 0, ROI gaussienne)
    rng = np.random.RandomState(1)
    v_irm = np.zeros((40, 40, 30))
    v_irm[10:30, 10:30, 5:25] = rng.normal(60.0, 15.0, (20, 20, 20))
    scenarios.append({
        "id": 5, "nom": "Normalisation z-score IRM",
        "volume": v_irm, "correction": "zscore", "params": {},
    })

    return scenarios


def appliquer_correction(volume, correction, params):
    if correction == "gaussian":
        return _apply_gaussian_filter(volume, sigma=params["sigma"])
    if correction == "hu":
        return _normalize_robust_hu_impl(volume, params["hu_min"], params["hu_max"])
    if correction == "zscore":
        return _normalize_mri_zscore_impl(volume)
    raise ValueError(correction)


def stats_correction(volume_avant, volume_apres, correction):
    if correction == "gaussian":
        return {
            "Ecart-type avant": f"{volume_avant.std():.2f}",
            "Ecart-type apres": f"{volume_apres.std():.2f}",
            "Reduction du bruit": f"{100 * (1 - volume_apres.std() / volume_avant.std()):.1f}%",
        }
    if correction == "hu":
        return {
            "Plage avant (min/max)": f"{volume_avant.min():.0f} / {volume_avant.max():.0f} HU",
            "Plage apres (min/max)": f"{volume_apres.min():.3f} / {volume_apres.max():.3f}",
            "Moyenne apres": f"{volume_apres.mean():.3f}",
        }
    if correction == "zscore":
        mask = volume_avant > 0
        return {
            "Moyenne ROI avant": f"{volume_avant[mask].mean():.2f}",
            "Moyenne ROI apres": f"{volume_apres[mask].mean():.4f}",
            "Ecart-type ROI apres": f"{volume_apres[mask].std():.4f}",
        }
    return {}


def generate_image_synthetique(scenario, volume_apres, idx, tmp_dir):
    volume_avant = scenario["volume"]
    z = meilleure_coupe(volume_avant)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
    vmin, vmax = volume_avant.min(), volume_avant.max()
    axes[0].imshow(volume_avant[:, :, z].T, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Avant -- coupe {z}", fontsize=9)
    axes[0].axis("off")

    titre_apres = "Apres"
    if scenario["correction"] == "zscore":
        # le fond reste exactement a 0 (verifie dans test_correction_tools.py), mais le
        # z-score produit des valeurs negatives -- avec une echelle de gris symetrique
        # autour de 0, le fond apparait gris moyen (pas noir) : attendu, pas un bug.
        borne = float(np.abs(volume_apres).max())
        axes[1].imshow(volume_apres[:, :, z].T, cmap="gray", origin="lower", vmin=-borne, vmax=borne)
        titre_apres = "Apres (fond=0 -> gris moyen, echelle centree sur 0)"
    else:
        axes[1].imshow(volume_apres[:, :, z].T, cmap="gray", origin="lower")
    axes[1].set_title(titre_apres, fontsize=9)
    axes[1].axis("off")

    fig.suptitle(f"#{scenario['id']} -- {scenario['nom']}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    png_path = tmp_dir / f"corr_syn_{idx:02d}.png"
    fig.savefig(png_path, dpi=105, bbox_inches="tight")
    plt.close(fig)
    return png_path


def construire_table_stats(stats: dict) -> Table:
    styles = getSampleStyleSheet()
    cell_style = ParagraphStyle("Cell", parent=styles["Normal"], fontSize=8, leading=10)
    data = [["Mesure", "Valeur"]]
    for k, v in stats.items():
        data.append([Paragraph(k, cell_style), Paragraph(str(v), cell_style)])
    t = Table(data, colWidths=[5.5 * cm, 4.5 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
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

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.3 * cm, rightMargin=1.3 * cm,
                             topMargin=1.3 * cm, bottomMargin=1.3 * cm)
    story = [
        Paragraph("Rapport detaille -- outils de correction (volumes synthetiques)", title_style),
        Paragraph("3 outils de correction (Action) -- comparaison avant/apres", sub_style),
        Spacer(1, 10),
        Paragraph("<b>5 scenarios</b>, chacun isolant UNE correction (lissage gaussien x2, "
                  "normalisation HU x2 fenetres, z-score IRM).", summary_style),
        Spacer(1, 12),
    ]

    for i, s in enumerate(scenarios, 1):
        volume_apres = appliquer_correction(s["volume"], s["correction"], s["params"])
        png = generate_image_synthetique(s, volume_apres, i, tmp_dir)
        stats = stats_correction(s["volume"], volume_apres, s["correction"])

        story.append(Paragraph(f"#{s['id']} -- {s['nom']}", h2_style))
        img = RLImage(str(png), width=12.5 * cm, height=6 * cm)
        table = construire_table_stats(stats)
        cote_a_cote = Table([[img, table]], colWidths=[12.7 * cm, 6 * cm])
        cote_a_cote.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(cote_a_cote)
        story.append(Spacer(1, 14))

    doc.build(story)


# ============================================================
# Mode réel -- les 3 corrections appliquées a chaque cas
# ============================================================

def generate_image_reel(volume, titre, idx, tmp_dir):
    z = meilleure_coupe(volume)
    hu_min, hu_max = HU_RANGES["Kidney"]
    v_gauss = _apply_gaussian_filter(volume, sigma=1.0)
    v_hu = _normalize_robust_hu_impl(volume, hu_min, hu_max)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    axes[0].imshow(volume[:, :, z].T, cmap="gray", origin="lower")
    axes[0].set_title(f"Brut -- coupe {z}", fontsize=9); axes[0].axis("off")

    axes[1].imshow(v_gauss[:, :, z].T, cmap="gray", origin="lower")
    axes[1].set_title("+ Gaussien (sigma=1.0)", fontsize=9); axes[1].axis("off")

    axes[2].imshow(v_hu[:, :, z].T, cmap="gray", origin="lower")
    axes[2].set_title(f"+ HU normalise [{hu_min:.0f},{hu_max:.0f}]", fontsize=9); axes[2].axis("off")

    fig.suptitle(titre, fontsize=11, fontweight="bold")
    fig.tight_layout()
    png_path = tmp_dir / f"corr_reel_{idx:02d}.png"
    fig.savefig(png_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    z_score = _normalize_mri_zscore_impl(volume)
    mask = volume > 0
    stats = {
        "Ecart-type (brut -> gaussien)": f"{volume.std():.1f} -> {v_gauss.std():.1f}",
        "Plage HU (brut)": f"{volume.min():.0f} / {volume.max():.0f}",
        "Plage apres norm. HU": f"{v_hu.min():.2f} / {v_hu.max():.2f}",
        "Z-score IRM (a titre indicatif)": f"moyenne={z_score[mask].mean():.2f}, ecart-type={z_score[mask].std():.2f}" if mask.any() else "n/a",
    }
    return png_path, stats


def build_pdf_reel(cas_reels: list, tmp_dir: Path, out_path: Path, root: str):
    import nibabel as nib

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Title"], textColor=NAVY, spaceAfter=4)
    sub_style = ParagraphStyle("S", parent=styles["Normal"], textColor=colors.HexColor("#4A5568"))
    h2_style = ParagraphStyle("H2", parent=styles["Heading2"], textColor=NAVY, spaceBefore=14, spaceAfter=8)
    normal = ParagraphStyle("N", parent=styles["Normal"], fontSize=9.5, leading=13)
    summary_style = ParagraphStyle("Sum", parent=normal, backColor=SUMMARY_BG, borderPadding=8, leading=15)
    warn_style = ParagraphStyle("W", parent=normal, backColor=WARN_BG, borderPadding=8, leading=15)

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.3 * cm, rightMargin=1.3 * cm,
                             topMargin=1.3 * cm, bottomMargin=1.3 * cm)
    story = [
        Paragraph("Rapport detaille -- outils de correction (cas reels)", title_style),
        Paragraph(f"Source : {root}", sub_style),
        Spacer(1, 10),
        Paragraph(f"<b>{len(cas_reels)} cas reels</b> trouves via dataset_utils.py.", summary_style),
        Spacer(1, 8),
        Paragraph("Les 3 corrections sont appliquees a chaque cas pour verifier le COMPORTEMENT "
                  "(pas de crash, valeurs sensees) -- il n'y a pas de fenetrage HU \"correct\" "
                  "universel sans connaitre l'organe cible reel de chaque cas ; le z-score IRM est "
                  "montre a titre indicatif meme sur des corpus CT, par souci d'exhaustivite.",
                  warn_style),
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

        titre = f"{c['corpus']} -- {c['case_id']}"
        png, stats = generate_image_reel(vol, titre, i, tmp_dir)

        story.append(Paragraph(titre, h2_style))
        img = RLImage(str(png), width=17.5 * cm, height=6 * cm)
        story.append(img)
        story.append(Spacer(1, 4))
        table = construire_table_stats(stats)
        story.append(table)
        story.append(Spacer(1, 14))

    doc.build(story)


def main():
    parser = argparse.ArgumentParser(description="Rapport PDF detaille -- outils de correction, synthetique ou reel")
    parser.add_argument("--root", type=str, default=None, help="Dossier racine pour de vrais cas (optionnel)")
    parser.add_argument("--n", type=int, default=3, help="Nombre de cas reels par corpus (defaut 3)")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        if args.root:
            out_path = Path(args.output) if args.output else (SCRIPT_DIR / "rapport_correction_tools_reel.pdf")
            print(f"Recherche de {args.n} vrais cas par corpus sous {args.root}...")
            cas, comptes = collecter_cas_reels(Path(args.root), args.n)
            print(f"Cas disponibles par corpus : {comptes}")
            print(f"{len(cas)} cas retenus. Generation du rapport...")
            build_pdf_reel(cas, tmp_dir, out_path, args.root)
        else:
            out_path = Path(args.output) if args.output else (SCRIPT_DIR / "rapport_correction_tools_syn.pdf")
            print("Construction des 5 scenarios synthetiques...")
            scenarios = construire_scenarios_correction()
            print("Generation du rapport...")
            build_pdf_syn(scenarios, tmp_dir, out_path)

    print(f"\nRapport genere : {out_path.resolve()}")


if __name__ == "__main__":
    main()
