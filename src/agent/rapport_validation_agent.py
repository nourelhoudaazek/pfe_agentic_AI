"""
rapport_validation_agent.py
===============================
Rapport PDF de traçabilité pour le Mois 2, Étapes 1 et 2 (guide, chapitre 5) :
    - Étape 1 : fix ROI/table de scanner dans estimate_roi_background_masks()
      + tests de régression des 3 outils de correction.
    - Étape 2 : memory_manager.py (mémoire vectorielle ChromaDB).

Ce rapport NE RÉIMPLÉMENTE PAS la logique testée : il exécute les scripts
de test existants (test_Analyze_tools.py, test_correction_tools.py,
test_memory_manager.py) comme sous-processus, capture leur sortie console
EXACTE, et l'intègre telle quelle (section "Annexe -- sortie console
complète") -- garantit que le rapport reflète fidèlement ce qui a
réellement tourné, pas une réinterprétation. Seule la comparaison visuelle
avant/après du fix ROI est calculée spécifiquement pour ce rapport (la
"version d'avant" n'existe plus dans le code -- elle est reconstituée ici
en appliquant juste le seuillage d'Otsu, sans l'isolation du corps, pour
illustrer precisement ce qui a change).

Usage :
    python rapport_validation_agent.py --root "C:\\chemin\\vers\\Datasets"
    python rapport_validation_agent.py --root "..." --output mon_rapport.pdf
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.filters import threshold_otsu

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage,
    PageBreak, Preformatted,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "data"))

from agent_tools import estimate_roi_background_masks
from dataset_utils import list_amos_pairs, list_kits_patients

PYTHON_EXE = sys.executable

NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
SUMMARY_BG = colors.HexColor("#ebf4fb")
WARN_BG = colors.HexColor("#fdf3d7")
GREEN = colors.HexColor("#22543d")
GREEN_BG = colors.HexColor("#e6f3ec")
RED = colors.HexColor("#9b2c2c")


# ============================================================
# Execution des scripts de test existants (sous-processus) --
# capture la sortie console EXACTE pour traçabilité.
# ============================================================

def run_script(args: list, timeout: int = 600) -> tuple:
    """Execute un script Python (liste d'arguments apres l'executable) et retourne (stdout, code_retour)."""
    cmd = [PYTHON_EXE] + args
    print(f"  Execution : {' '.join(Path(a).name if Path(a).exists() else a for a in args)} ...")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(SCRIPT_DIR))
    return proc.stdout + proc.stderr, proc.returncode


def parse_bilan(output: str, pattern: str) -> tuple:
    """Extrait (x, y) depuis une ligne 'x/y ...' du type 'BILAN' des scripts de test."""
    m = re.search(pattern, output)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


# ============================================================
# Comparaison visuelle avant/apres du fix ROI (Etape 1)
# ============================================================

def roi_masks_avant_fix(volume: np.ndarray, erosion_iterations: int = 2):
    """
    Reconstitue la logique D'AVANT le fix (seuillage d'Otsu seul, sans
    isolation du corps) -- ce code n'existe plus dans agent_tools.py,
    il est reproduit ici UNIQUEMENT pour illustrer la comparaison.
    """
    volume = np.asarray(volume, dtype=np.float64)
    finite_vals = volume[np.isfinite(volume)]
    thresh = threshold_otsu(finite_vals)
    raw_roi = volume > thresh

    roi_mask = ndimage.binary_erosion(raw_roi, iterations=erosion_iterations)
    if not roi_mask.any():
        roi_mask = raw_roi
    bg_mask = ndimage.binary_erosion(~raw_roi, iterations=erosion_iterations)
    if not bg_mask.any():
        bg_mask = ~raw_roi
    return roi_mask, bg_mask


def meilleure_coupe(volume: np.ndarray) -> int:
    variances = [volume[:, :, z].var() for z in range(volume.shape[2])]
    return int(np.argmax(variances))


def generer_comparaison_roi(volume: np.ndarray, titre: str, idx: int, tmp_dir: Path) -> dict:
    """Genere une image avant/apres (meme coupe) et retourne des statistiques."""
    z = meilleure_coupe(volume)
    coupe = volume[:, :, z]

    roi_avant, bg_avant = roi_masks_avant_fix(volume)
    roi_apres, bg_apres = estimate_roi_background_masks(volume)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, roi, bg, label in (
        (axes[0], roi_avant, bg_avant, "AVANT (Otsu seul)"),
        (axes[1], roi_apres, bg_apres, "APRES (isolation du corps)"),
    ):
        ax.imshow(coupe.T, cmap="gray", origin="lower")
        r2d, b2d = roi[:, :, z], bg[:, :, z]
        if r2d.any():
            ax.contour(r2d.T, levels=[0.5], colors="#27ae60", linewidths=2)
        if b2d.any():
            ax.contour(b2d.T, levels=[0.5], colors="#e74c3c", linewidths=1, linestyles="dashed")
        ax.set_title(f"{label}\nROI : {int(roi.sum()):,} voxels".replace(",", " "), fontsize=10)
        ax.axis("off")

    fig.suptitle(titre, fontsize=12, fontweight="bold")
    fig.tight_layout()
    png_path = tmp_dir / f"roi_comparaison_{idx:02d}.png"
    fig.savefig(png_path, dpi=105, bbox_inches="tight")
    plt.close(fig)

    voxels_retires = int(roi_avant.sum()) - int(roi_apres.sum())
    return {
        "png_path": png_path,
        "titre": titre,
        "roi_avant": int(roi_avant.sum()),
        "roi_apres": int(roi_apres.sum()),
        "voxels_retires": voxels_retires,
        "pct_retire": round(100 * voxels_retires / max(int(roi_avant.sum()), 1), 1),
    }


def collecter_cas_roi(root: Path) -> list:
    """Les 2 cas qui ont servi a diagnostiquer puis valider le fix (AMOS22 amos_0001, KiTS-00000)."""
    cas = []
    amos = list_amos_pairs(root)
    amos_0001 = next((p for p in amos if "0001" in p["case_id"]), amos[0] if amos else None)
    if amos_0001:
        cas.append(("AMOS22 -- " + amos_0001["case_id"], amos_0001["image_path"]))

    kits = list_kits_patients(root)
    kits_00000 = next((p for p in kits if p["patient_id"] == "KiTS-00000"), kits[0] if kits else None)
    if kits_00000:
        cas.append(("KiTS -- " + kits_00000["patient_id"], kits_00000["image_paths"][0]))

    return cas


# ============================================================
# Construction du PDF
# ============================================================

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
        "mono": ParagraphStyle("Mono", fontName="Courier", fontSize=6.8, leading=8.4,
                                textColor=colors.HexColor("#1a202c")),
    }


def table_bilan(lignes: list) -> Table:
    """lignes : liste de (nom, x, y, ok)"""
    data = [["Composant", "Résultat", "Statut"]]
    for nom, x, y, ok in lignes:
        resultat = f"{x}/{y}" if x is not None else "n/a"
        data.append([nom, resultat, "OK" if ok else "ECHEC"])

    t = Table(data, colWidths=[9 * cm, 3 * cm, 3 * cm])
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for i, (_, _, _, ok) in enumerate(lignes, start=1):
        color = GREEN_BG if ok else colors.HexColor("#fbe8e8")
        style.append(("BACKGROUND", (2, i), (2, i), color))
        style.append(("TEXTCOLOR", (2, i), (2, i), GREEN if ok else RED))
    t.setStyle(TableStyle(style))
    return t


def build_pdf(root: str, out_path: Path, roi_results: list, bilans: list, sorties: dict, tmp_dir: Path):
    S = styles_rapport()
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.4 * cm, rightMargin=1.4 * cm,
                             topMargin=1.4 * cm, bottomMargin=1.4 * cm)
    story = []

    story.append(Paragraph("Rapport de validation -- Agent adaptatif (Mois 2, Étapes 1-2)", S["title"]))
    story.append(Paragraph("Fix ROI/table de scanner -- outils de correction -- mémoire ChromaDB", S["sub"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Ce rapport documente le ré-test complet du code produit pour le Mois 2, Étapes 1 et 2, "
        "avant de passer à l'Étape 3 (agent ReAct). Les sections 2 à 4 exécutent les scripts de "
        "test existants comme sous-processus et en reproduisent la sortie console exacte en "
        f"annexe, pour traçabilité. Données réelles utilisées : <font name='Courier'>{root}</font>.",
        S["summary"]))
    story.append(Spacer(1, 14))

    story.append(Paragraph("Résumé", S["h2"]))
    story.append(table_bilan(bilans))
    story.append(Spacer(1, 10))

    # --- Section 1 : fix ROI ---
    story.append(PageBreak())
    story.append(Paragraph("1. Fix ROI / table de scanner", S["h2"]))
    story.append(Paragraph(
        "Défaut corrigé : le seuillage d'Otsu seul (méthode spécifiée par le guide, §3.4) classe "
        "la table de scanner tantôt comme ROI, tantôt comme fond, selon sa densité relative au "
        "seuil -- de façon incohérente d'un cas à l'autre. Correction : isolation du corps du "
        "patient via la plus grande composante connexe qui ne touche pas les bords X/Y de l'image "
        "(voir <font name='Courier'>_isolate_body_component()</font> dans agent_tools.py).",
        S["normal"]))
    story.append(Spacer(1, 10))

    for r in roi_results:
        story.append(Paragraph(r["titre"], S["h3"]))
        img = RLImage(str(r["png_path"]), width=16 * cm, height=8 * cm)
        story.append(img)
        evolution = (f"{r['voxels_retires']:,} voxels retirés du ROI ({r['pct_retire']}%)"
                     if r["voxels_retires"] > 0 else "aucun changement (déjà correct avant le fix)")
        story.append(Paragraph(
            f"ROI avant : {r['roi_avant']:,} voxels -- ROI après : {r['roi_apres']:,} voxels -- "
            f"{evolution}.".replace(",", " "), S["normal"]))
        story.append(Spacer(1, 12))

    # --- Section 2 : outils de correction ---
    story.append(PageBreak())
    story.append(Paragraph("2. Outils de correction -- test_correction_tools.py", S["h2"]))
    story.append(Paragraph(
        "Tests de régression exigés par le guide (Mois 2, S6) pour apply_gaussian_filter, "
        "normalize_robust_hu et normalize_mri_zscore -- absents avant cette étape.", S["normal"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Sortie console -- mode synthétique", S["h3"]))
    story.append(Preformatted(sorties["correction_synth"].strip(), S["mono"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Sortie console -- mode réel (3 cas par corpus)", S["h3"]))
    story.append(Preformatted(sorties["correction_reel"].strip(), S["mono"]))

    # --- Section 3 : mémoire ChromaDB ---
    story.append(PageBreak())
    story.append(Paragraph("3. Mémoire vectorielle -- test_memory_manager.py", S["h2"]))
    story.append(Paragraph(
        "Tests de sauvegarde et recherche de similarité exigés par le guide (Mois 2, S8), sur une "
        "base ChromaDB temporaire et isolée (jamais la mémoire réelle de l'agent).", S["normal"]))
    story.append(Spacer(1, 8))
    story.append(Preformatted(sorties["memory"].strip(), S["mono"]))

    # --- Section 4 : non-régression Mois 1 ---
    story.append(PageBreak())
    story.append(Paragraph("4. Non-régression -- outils d'analyse (Mois 1)", S["h2"]))
    story.append(Paragraph(
        "Les 4 outils d'analyse (déjà testés au Mois 2 S5) dépendent de "
        "estimate_roi_background_masks() -- revérifiés après le fix ROI pour confirmer l'absence "
        "de régression.", S["normal"]))
    story.append(Spacer(1, 8))
    story.append(Preformatted(sorties["analyse"].strip(), S["mono"]))

    doc.build(story)


def main():
    parser = argparse.ArgumentParser(description="Rapport de validation PDF -- Mois 2, Etapes 1-2")
    parser.add_argument("--root", type=str, required=True, help="Racine des 4 corpus (pour le fix ROI)")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    root = Path(args.root)
    out_path = Path(args.output) if args.output else (SCRIPT_DIR / "rapport_validation_agent_mois2.pdf")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        print("Generation des comparaisons avant/apres (fix ROI)...")
        cas_roi = collecter_cas_roi(root)
        roi_results = []
        for i, (titre, image_path) in enumerate(cas_roi, 1):
            vol = nib.load(str(image_path)).get_fdata()
            while vol.ndim > 3:
                vol = vol[..., 0]
            vol = vol.astype(np.float64)
            roi_results.append(generer_comparaison_roi(vol, titre, i, tmp_dir))

        print("\nExecution des scripts de test (sous-processus, peut prendre plusieurs minutes)...")
        out_analyse, _ = run_script(["test_Analyze_tools.py"])
        out_corr_synth, _ = run_script(["test_correction_tools.py"])
        out_corr_reel, _ = run_script(["test_correction_tools.py", "--root", str(root)])
        out_memory, _ = run_script(["test_memory_manager.py"])

        sorties = {
            "analyse": out_analyse,
            "correction_synth": out_corr_synth,
            "correction_reel": out_corr_reel,
            "memory": out_memory,
        }

        x1, y1 = parse_bilan(out_analyse, r"(\d+)/(\d+) verifications cibles reussies")
        x2, y2 = parse_bilan(out_corr_synth, r"(\d+)/(\d+) verifications reussies sur les 3 outils")
        x3, y3 = parse_bilan(out_corr_reel, r"(\d+)/(\d+) cas traites SANS ERREUR")
        x4, y4 = parse_bilan(out_memory, r"(\d+)/(\d+) verifications reussies\.")

        bilans = [
            ("Outils d'analyse (non-regression, Mois 1)", x1, y1, x1 == y1 if x1 is not None else False),
            ("Outils de correction -- synthetique", x2, y2, x2 == y2 if x2 is not None else False),
            ("Outils de correction -- reel (12 cas)", x3, y3, x3 == y3 if x3 is not None else False),
            ("Memoire ChromaDB", x4, y4, x4 == y4 if x4 is not None else False),
        ]

        print("\nGeneration du PDF...")
        build_pdf(str(root), out_path, roi_results, bilans, sorties, tmp_dir)

    print(f"\nRapport genere : {out_path.resolve()}")
    print("\nResume :")
    for nom, x, y, ok in bilans:
        marqueur = "OK" if ok else "ECHEC"
        print(f"  [{marqueur}] {nom} : {x}/{y}" if x is not None else f"  [ATTENTION] {nom} : non detecte")


if __name__ == "__main__":
    main()
