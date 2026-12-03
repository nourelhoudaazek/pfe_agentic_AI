"""
Exploration COMPLÈTE du corpus AMOS22 : liste intégrale des paires,
statistiques détaillées, visuels image+label+superposition, et un
RAPPORT PDF structuré regroupant tout, en un seul fichier autonome.

Usage :
    python explore_amos22.py --root "C:\\chemin\\vers\\Datasets"
    python explore_amos22.py --root "..." --sample 15 --output mon_rapport
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")  # pas de fenêtre interactive -- on enregistre en fichier
import matplotlib.pyplot as plt
from PIL import Image as PILImage

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, PageBreak,
)



SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent)) #on ajoute src/data au emplacements où python cherche les modules 

from dataset_utils import list_amos_pairs

# Correspondance officielle (dictionnaire) des classes AMOS22 (0 = fond + 15 organes)
AMOS_CLASS_NAMES = {
    0: "Fond", 1: "Rate", 2: "Rein droit", 3: "Rein gauche", 4: "Vésicule biliaire",
    5: "Œsophage", 6: "Foie", 7: "Estomac", 8: "Aorte", 9: "Veine cave inférieure",
    10: "Pancréas", 11: "Surrénale droite", 12: "Surrénale gauche", 13: "Duodénum",
    14: "Vessie", 15: "Prostate / utérus",
}

NAVY = colors.HexColor("#1F3A5F")
TEAL_BG = colors.HexColor("#e6f2f2")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
SUMMARY_BG = colors.HexColor("#ebf4fb")
GREEN = colors.HexColor("#22543d")
RED = colors.HexColor("#9b2c2c")


def best_slice_index(label_vol: np.ndarray) -> int:
    """Choisit la coupe où le label occupe le plus de voxels non nuls."""
    counts = [(label_vol[:, :, z] != 0).sum() for z in range(label_vol.shape[2])]
    return int(np.argmax(counts))


def analyze_and_visualize(pair: dict, out_dir: Path, idx: int) -> dict:
    """Charge le volume complet, génère le visuel PNG, et calcule les statistiques."""
    img_vol = nib.load(str(pair["image_path"])).get_fdata()
    label_vol = nib.load(str(pair["label_path"])).get_fdata()
    while img_vol.ndim > 3:
        img_vol = img_vol[..., 0]
    while label_vol.ndim > 3:
        label_vol = label_vol[..., 0]

    z = best_slice_index(label_vol) #meilleure coupe 
    img_slice, label_slice = img_vol[:, :, z], label_vol[:, :, z]

    values, counts = np.unique(label_vol, return_counts=True)
    total_voxels = counts.sum()
    class_stats = []
    for v, c in zip(values, counts): #associe 2 listes, elt par elt
        name = AMOS_CLASS_NAMES.get(int(v), f"classe inconnue {int(v)}")
        class_stats.append({"id": int(v), "name": name, "voxels": int(c),
                             "pct": round(100 * c / total_voxels, 3)})

    img_stats = {
        "shape": img_vol.shape,
        "min": round(float(img_vol.min()), 1), "max": round(float(img_vol.max()), 1),
        "mean": round(float(img_vol.mean()), 1), "std": round(float(img_vol.std()), 1),
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    axes[0].imshow(img_slice.T, cmap="gray", origin="lower")
    axes[0].set_title("Image (CT)"); axes[0].axis("off")

    axes[1].imshow(label_slice.T, cmap="nipy_spectral", origin="lower", vmin=0, vmax=15)
    axes[1].set_title("Label (15 organes)"); axes[1].axis("off")

    axes[2].imshow(img_slice.T, cmap="gray", origin="lower")
    masked = np.ma.masked_where(label_slice == 0, label_slice) #dans le cas de fond, matplotlib rendra transparentes plutôt que de les colorer
    axes[2].imshow(masked.T, cmap="nipy_spectral", alpha=0.55, origin="lower", vmin=0, vmax=15)
    axes[2].set_title("Superposition"); axes[2].axis("off")

    fig.suptitle(f"{pair['case_id']}  --  coupe {z} (la plus riche en annotations)", fontsize=11)
    fig.tight_layout()
    png_name = f"amos_{idx:03d}_{pair['case_id'].replace('.nii', '')}.png"
    png_path = out_dir / png_name
    fig.savefig(png_path, dpi=105, bbox_inches="tight")
    plt.close(fig)

    return {
        "case_id": pair["case_id"], "png_path": png_path, "slice": z,
        "img_stats": img_stats, "class_stats": class_stats,
        "shape_match": img_vol.shape == label_vol.shape,
        "label_shape": label_vol.shape,
    }


def build_pdf_report(all_pairs_table: list, detailed_results: list, wide_stats: str,
                      total: int, out_path: Path):
    """ le rapport PDF final """
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], textColor=NAVY, spaceAfter=4)
    sub_style = ParagraphStyle("SubCustom", parent=styles["Normal"], textColor=colors.HexColor("#4A5568"))
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], textColor=NAVY,
                               spaceBefore=14, spaceAfter=8, borderColor=TEAL_BG)
    h3_style = ParagraphStyle("H3Custom", parent=styles["Heading3"], textColor=NAVY, spaceBefore=10)
    normal = ParagraphStyle("NormalCustom", parent=styles["Normal"], fontSize=9.5, leading=13)
    summary_style = ParagraphStyle("Summary", parent=normal, backColor=SUMMARY_BG,
                                    borderPadding=8, leading=15)

    doc = SimpleDocTemplate(str(out_path), pagesize=A4,
                             leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                             topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    story = []

    # --- En-tête ---
    story.append(Paragraph("Rapport d'exploration détaillée - Corpus AMOS22", title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(f"<b>{total} paires image/label trouvées au total.</b><br/>{wide_stats}",
                            summary_style))
    story.append(Spacer(1, 12))

    # --- Section 1 : liste complète ---
    story.append(Paragraph(f"1. Liste complète des {total} paires", h2_style))
    table_data = [["#", "Case ID", "Image", "Label", "Taille img", "Taille lbl"]]
    for i, row in enumerate(all_pairs_table):
        table_data.append([str(i + 1), row["case_id"], row["image_name"], row["label_name"],
                            f"{row['img_mb']:.1f} Mo", f"{row['lbl_mb']:.1f} Mo"])
    full_table = Table(table_data, repeatRows=1,
                        colWidths=[1.1 * cm, 3.0 * cm, 4.6 * cm, 4.6 * cm, 2.2 * cm, 2.2 * cm])
    full_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(full_table)
    story.append(PageBreak())

    # --- Section 2 : détail visuel ---
    story.append(Paragraph(f"2. Détail visuel et statistique ({len(detailed_results)} cas échantillonnés)",
                            h2_style))
    for r in detailed_results:
        badge_color = GREEN if r["shape_match"] else RED
        badge_text = "Formes concordantes" if r["shape_match"] else "FORMES DIFFERENTES -- A VERIFIER"
        story.append(Paragraph(
            f"{r['case_id']} &nbsp;&nbsp; <font color='{badge_color.hexval()}'><b>[{badge_text}]</b></font>",
            h3_style))

        with PILImage.open(r["png_path"]) as im:
            w_px, h_px = im.size
        target_w = 17.5 * cm
        target_h = target_w * h_px / w_px
        story.append(RLImage(str(r["png_path"]), width=target_w, height=target_h))
        story.append(Spacer(1, 4))

        s = r["img_stats"]
        story.append(Paragraph(
            f"<b>Image</b> -- forme {s['shape']} | intensités : min={s['min']}, max={s['max']}, "
            f"moyenne={s['mean']}, écart-type={s['std']}", normal))
        story.append(Paragraph(
            f"<b>Label</b> -- forme {r['label_shape']} | coupe affichée : {r['slice']} "
            f"(la plus riche en annotations)", normal))
        story.append(Spacer(1, 6))

        cls_data = [["Classe", "Organe", "Voxels", "% volume"]]
        for c in sorted(r["class_stats"], key=lambda x: -x["voxels"]):
            cls_data.append([str(c["id"]), c["name"], f"{c['voxels']:,}", f"{c['pct']}%"])
        cls_table = Table(cls_data, colWidths=[2 * cm, 6 * cm, 4 * cm, 3 * cm])
        cls_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(cls_table)
        story.append(Spacer(1, 18))

    doc.build(story)


def main():
    parser = argparse.ArgumentParser(description="Exploration complète et rapport PDF pour AMOS22")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--sample", type=int, default=8,
                         help="Nb de cas avec visuel + statistiques complètes")
    parser.add_argument("--output", type=str, default=None,
                         help="Dossier de sortie pour le rapport et les images intermédiaires")
    args = parser.parse_args()
    root = Path(args.root)
    out_dir = Path(args.output) if args.output else (SCRIPT_DIR / "rapport_amos22")
    out_dir.mkdir(exist_ok=True, parents=True)

    if not root.exists():
        print(f"[ERREUR] {root} n'existe pas.")
        return

    print("#" * 74)
    print("#  AMOS22 -- exploration complète (rapport PDF)")
    print("#" * 74)

    pairs = list_amos_pairs(root)
    total = len(pairs)
    print(f"\n  {total} paires trouvées.\n")

    if total == 0:
        print("  Aucune paire -- vérifie --root et la présence du dossier Amos22.")
        return

    print("  --- Liste complète des paires ---")
    all_pairs_table = []
    for p in pairs:
        img_mb = p["image_path"].stat().st_size / (1024 * 1024)
        lbl_mb = p["label_path"].stat().st_size / (1024 * 1024)
        all_pairs_table.append({"case_id": p["case_id"], "image_name": p["image_path"].name,
                                 "label_name": p["label_path"].name, "img_mb": img_mb, "lbl_mb": lbl_mb})
        print(f"    {p['case_id']:22s} image={p['image_path'].name:28s} "
              f"label={p['label_path'].name:28s} ({img_mb:5.1f} Mo / {lbl_mb:5.1f} Mo)")

    shapes = [nib.load(str(p["image_path"])).shape[:3] for p in pairs]
    n_slices = [s[2] for s in shapes]
    wide_stats = (f"Resolution dans le plan : {shapes[0][0]}x{shapes[0][1]} -- "
                  f"Nombre de coupes (axe Z) : min={min(n_slices)}, max={max(n_slices)}, "
                  f"moyenne={sum(n_slices)/len(n_slices):.0f}")
    print(f"\n  --- Statistiques d'ensemble (sur les {total} paires) ---")
    print(f"  {wide_stats}")

    sample_n = min(args.sample, total)
    print(f"\n  --- Génération du détail visuel sur {sample_n} cas (peut prendre un moment) ---")
    detailed_results = []
    for i, p in enumerate(pairs[:sample_n]):
        print(f"    [{i+1}/{sample_n}] {p['case_id']} ...")
        r = analyze_and_visualize(p, out_dir, i)
        marker = "OK" if r["shape_match"] else "DIFFERENT"
        print(f"        forme image/label : {marker}, coupe choisie = {r['slice']}, "
              f"{len(r['class_stats'])} classe(s) présente(s)")
        detailed_results.append(r)

    pdf_path = out_dir / "rapport_amos22.pdf"
    build_pdf_report(all_pairs_table, detailed_results, wide_stats, total, pdf_path)

    print("\n" + "#" * 74)
    print(f"#  RAPPORT PDF GÉNÉRÉ : {pdf_path.resolve()}")
    print("#  Un seul fichier autonome -- les PNG intermédiaires peuvent être ignorés.")
    print("#" * 74)


if __name__ == "__main__":
    main()