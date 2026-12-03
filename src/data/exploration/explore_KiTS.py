"""
Exploration COMPLÈTE du corpus C4KC-KiTS : liste intégrale des patients,
statistiques détaillées, visuels image+label+superposition, et un
RAPPORT PDF structuré regroupant tout, en un seul fichier autonome.

Usage :
    python explore_kits.py --root "C:\\chemin\\vers\\Datasets"
    python explore_kits.py --root "..." --sample 5 --wide 30
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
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
sys.path.insert(0, str(SCRIPT_DIR.parent))

from dataset_utils import list_kits_patients, combine_kidney_channels

KITS_CLASS_NAMES = {0: "Fond", 1: "Rein (droit + gauche combines)"}

NAVY = colors.HexColor("#1F3A5F")
TEAL_BG = colors.HexColor("#e6f2f2")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
SUMMARY_BG = colors.HexColor("#ebf4fb")
WARN_BG = colors.HexColor("#fdf3d7")
WARN_BD = colors.HexColor("#d69e2e")
GREEN = colors.HexColor("#22543d")
RED = colors.HexColor("#9b2c2c")


def best_slice_index(label_vol: np.ndarray) -> int:
    """Choisit la coupe ou le label occupe le plus de voxels non nuls."""
    counts = [(label_vol[:, :, z] != 0).sum() for z in range(label_vol.shape[2])]
    return int(np.argmax(counts))


def analyze_and_visualize(patient: dict, out_dir: Path, idx: int) -> dict:
    """
    Charge le masque et TOUTES les phases disponibles pour ce patient, genere
    un visuel avec une colonne par phase + le label + la superposition.
    """
    raw_label = nib.load(str(patient["label_path"])).get_fdata()
    lbl_vol = combine_kidney_channels(raw_label)

    z_label = best_slice_index(lbl_vol)
    z_ratio = z_label / max(lbl_vol.shape[2] - 1, 1)  # position relative, ex: 0.82
    lbl_slice = lbl_vol[:, :, z_label]

    phases_info = []
    matching_img_slice = None  # pour la superposition -- la 1ere phase de forme identique au label
    for img_path in sorted(patient["image_paths"], key=lambda p: p.name):
        img_vol = nib.load(str(img_path)).get_fdata()
        while img_vol.ndim > 3:
            img_vol = img_vol[..., 0]

        z_this = min(int(round(z_ratio * (img_vol.shape[2] - 1))), img_vol.shape[2] - 1)
        matches = (img_vol.shape == lbl_vol.shape)
        phase_letter = img_path.name.replace(".nii", "")[-1]

        phases_info.append({
            "letter": phase_letter, "name": img_path.name, "shape": img_vol.shape,
            "slice_2d": img_vol[:, :, z_this], "z_used": z_this, "matches_label": matches,
            "min": round(float(img_vol.min()), 1), "max": round(float(img_vol.max()), 1),
            "mean": round(float(img_vol.mean()), 1), "std": round(float(img_vol.std()), 1),
        })
        if matches and matching_img_slice is None:
            matching_img_slice = img_vol[:, :, z_label]

    # --- Classes du masque (sur le volume entier) ---
    values, counts = np.unique(lbl_vol, return_counts=True)
    total_voxels = counts.sum()
    class_stats = []
    for v, c in zip(values, counts):
        name = KITS_CLASS_NAMES.get(int(v), f"classe inconnue {int(v)}")
        class_stats.append({"id": int(v), "name": name, "voxels": int(c),
                             "pct": round(100 * c / total_voxels, 3)})

    # --- Visuel : une colonne par phase, + label, + superposition ---
    n_panels = len(phases_info) + 2
    fig, axes = plt.subplots(1, n_panels, figsize=(4.3 * n_panels, 4.3))
    if n_panels == 1:
        axes = [axes]

    for i, ph in enumerate(phases_info):
        axes[i].imshow(ph["slice_2d"].T, cmap="gray", origin="lower")
        marker = "OK" if ph["matches_label"] else "forme differente"
        axes[i].set_title(f"Phase {ph['letter']} ({marker})\ncoupe {ph['z_used']}/{ph['shape'][2]-1}",
                           fontsize=9)
        axes[i].axis("off")

    axes[len(phases_info)].imshow(lbl_slice.T, cmap="nipy_spectral", origin="lower", vmin=0, vmax=1)
    axes[len(phases_info)].set_title("Label (binaire : rein)", fontsize=9)
    axes[len(phases_info)].axis("off")

    overlay_ax = axes[len(phases_info) + 1]
    if matching_img_slice is not None:
        overlay_ax.imshow(matching_img_slice.T, cmap="gray", origin="lower")
        masked = np.ma.masked_where(lbl_slice == 0, lbl_slice)
        overlay_ax.imshow(masked.T, cmap="nipy_spectral", alpha=0.55, origin="lower", vmin=0, vmax=1)
        overlay_ax.set_title("Superposition", fontsize=9)
    else:
        overlay_ax.text(0.5, 0.5, "Aucune phase de forme\nidentique au label\n-- superposition impossible",
                         ha="center", va="center", fontsize=8, transform=overlay_ax.transAxes)
    overlay_ax.axis("off")

    n_matching = sum(1 for p in phases_info if p["matches_label"])
    fig.suptitle(f"{patient['patient_id']}  --  {len(phases_info)} phase(s), "
                 f"{n_matching} de forme identique au masque {lbl_vol.shape}", fontsize=11)
    fig.tight_layout()
    png_name = f"kits_{idx:03d}_{patient['patient_id']}.png"
    png_path = out_dir / png_name
    fig.savefig(png_path, dpi=105, bbox_inches="tight")
    plt.close(fig)

    return {
        "patient_id": patient["patient_id"], "png_path": png_path,
        "n_phases": patient["n_phases"], "phases_info": phases_info,
        "n_matching": n_matching, "class_stats": class_stats,
        "label_shape": lbl_vol.shape, "raw_label_shape": raw_label.shape,
        "skipped": False,
    }


def build_pdf_report(all_patients_table: list, detailed_results: list, wide_stats: str,
                      total: int, out_path: Path):
    """Assemble le rapport PDF final -- un seul fichier autonome."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], textColor=NAVY, spaceAfter=4)
    sub_style = ParagraphStyle("SubCustom", parent=styles["Normal"], textColor=colors.HexColor("#4A5568"))
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], textColor=NAVY,
                               spaceBefore=14, spaceAfter=8, borderColor=TEAL_BG)
    h3_style = ParagraphStyle("H3Custom", parent=styles["Heading3"], textColor=NAVY, spaceBefore=10)
    normal = ParagraphStyle("NormalCustom", parent=styles["Normal"], fontSize=9.5, leading=13)
    summary_style = ParagraphStyle("Summary", parent=normal, backColor=SUMMARY_BG,
                                    borderPadding=8, leading=15)
    warn_style = ParagraphStyle("Warn", parent=normal, backColor=WARN_BG, borderPadding=8, leading=15)

    doc = SimpleDocTemplate(str(out_path), pagesize=A4,
                             leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                             topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    story = []

    story.append(Paragraph("Rapport d'exploration détaillée - Corpus C4KC-KiTS", title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(f"<b>{total} patients complets trouvés au total.</b><br/>{wide_stats}",
                            summary_style))
    story.append(Spacer(1, 12))

    story.append(Paragraph(f"1. Liste complète des {total} patients", h2_style))
    table_data = [["#", "Patient ID", "Phases", "Masque", "Taille (1ère phase)"]]
    for i, row in enumerate(all_patients_table):
        table_data.append([str(i + 1), row["patient_id"], str(row["n_phases"]),
                            row["label_name"], f"{row['img_mb']:.1f} Mo"])
    full_table = Table(table_data, repeatRows=1,
                        colWidths=[1.1 * cm, 3.5 * cm, 2.2 * cm, 5.5 * cm, 3.5 * cm])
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

    story.append(Paragraph(f"2. Détail visuel et statistique ({len(detailed_results)} patients échantillonnés)",
                            h2_style))
    for r in detailed_results:
        badge_color = GREEN if r["n_matching"] == r["n_phases"] else (
            GREEN if r["n_matching"] > 0 else RED)
        badge_text = f"{r['n_matching']}/{r['n_phases']} phase(s) de forme identique au masque"
        story.append(Paragraph(
            f"{r['patient_id']} &nbsp;&nbsp; <font color='{badge_color.hexval()}'><b>[{badge_text}]</b></font>",
            h3_style))

        with PILImage.open(r["png_path"]) as im:
            w_px, h_px = im.size
        target_w = 17.5 * cm
        target_h = target_w * h_px / w_px
        story.append(RLImage(str(r["png_path"]), width=target_w, height=target_h))
        story.append(Spacer(1, 4))

        # --- Tableau détaillé de chaque phase ---
        phase_data = [["Phase", "Forme", "Identique au masque ?", "Intensités (min/max/moyenne)"]]
        for ph in r["phases_info"]:
            match_text = "Oui" if ph["matches_label"] else "Non"
            phase_data.append([ph["letter"], str(ph["shape"]), match_text,
                                f"{ph['min']} / {ph['max']} / {ph['mean']}"])
        phase_table = Table(phase_data, colWidths=[1.5 * cm, 4 * cm, 4 * cm, 7.5 * cm])
        phase_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(phase_table)
        story.append(Spacer(1, 4))

        story.append(Paragraph(
            f"<b>Label</b> -- forme brute (4D) {r['raw_label_shape']} &rarr; "
            f"forme après combinaison {r['label_shape']}", normal))
        story.append(Spacer(1, 6))

        cls_data = [["Classe", "Signification", "Voxels", "% volume"]]
        for c in sorted(r["class_stats"], key=lambda x: -x["voxels"]):
            cls_data.append([str(c["id"]), c["name"], f"{c['voxels']:,}", f"{c['pct']}%"])
        cls_table = Table(cls_data, colWidths=[2 * cm, 7 * cm, 4 * cm, 3 * cm])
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
    parser = argparse.ArgumentParser(description="Exploration complète et rapport PDF pour KiTS")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--sample", type=int, default=4,
                         help="Nb de patients en lecture complète (volumes lourds, defaut 4)")
    parser.add_argument("--wide", type=int, default=20,
                         help="Nb de patients en lecture d'en-tete (rapide)")
    parser.add_argument("--output", type=str, default=None,
                         help="Dossier de sortie (par defaut : 'rapport_kits' a cote de ce script)")
    args = parser.parse_args()
    root = Path(args.root)
    out_dir = Path(args.output) if args.output else (SCRIPT_DIR / "rapport_kits")
    out_dir.mkdir(exist_ok=True, parents=True)

    if not root.exists():
        print(f"[ERREUR] {root} n'existe pas.")
        return

    print("#" * 74)
    print("#  KiTS -- exploration complete (rapport PDF)")
    print("#" * 74)
    print(f"\n  Dossier de sortie : {out_dir.resolve()}")

    patients = list_kits_patients(root)
    total = len(patients)
    print(f"\n  {total} patients complets trouves.\n")

    if total == 0:
        print("  Aucun patient -- verifie --root et la presence de C4KC-KiTS.")
        return

    print("  --- Liste complete des patients ---")
    all_patients_table = []
    for p in patients:
        img_mb = p["image_paths"][0].stat().st_size / (1024 * 1024)
        all_patients_table.append({"patient_id": p["patient_id"], "n_phases": p["n_phases"],
                                    "label_name": p["label_path"].name, "img_mb": img_mb})
        print(f"    {p['patient_id']:15s} phases={p['n_phases']}  "
              f"masque={p['label_path'].name:20s} (1ere phase : {img_mb:6.1f} Mo)")

    wide_n = min(args.wide, total)
    print(f"\n  --- Statistiques d'ensemble (en-tetes, {wide_n} patients) ---")
    shapes, n_phases_list = [], []
    for p in patients[:wide_n]:
        img = nib.load(str(p["image_paths"][0]))
        shapes.append(img.shape[:3])
        n_phases_list.append(p["n_phases"])
    n_slices = [s[2] for s in shapes]
    wide_stats = (f"Resolution dans le plan : {shapes[0][0]}x{shapes[0][1]} -- "
                  f"Nombre de coupes (axe Z) : min={min(n_slices)}, max={max(n_slices)}, "
                  f"moyenne={sum(n_slices)/len(n_slices):.0f} -- "
                  f"Phases par patient : min={min(n_phases_list)}, max={max(n_phases_list)}")
    print(f"  {wide_stats}")

    sample_n = min(args.sample, total)
    print(f"\n  --- Generation du detail visuel sur {sample_n} patients (volumes lourds, patience) ---")
    detailed_results = []
    for i, p in enumerate(patients[:sample_n]):
        print(f"    [{i+1}/{sample_n}] {p['patient_id']} ...")
        r = analyze_and_visualize(p, out_dir, i)
        print(f"        {r['n_matching']}/{r['n_phases']} phase(s) de forme identique au masque, "
              f"classes = {[c['name'] for c in r['class_stats']]}")
        detailed_results.append(r)

    print(f"\n  {len(detailed_results)} patients analyses (aucun ignore -- la nouvelle methode")
    print(f"  affiche chaque phase a sa position relative, sans jamais depasser les bornes).")

    pdf_path = out_dir / "rapport_kits.pdf"
    build_pdf_report(all_patients_table, detailed_results, wide_stats, total, pdf_path)

    print("\n" + "#" * 74)
    print(f"#  RAPPORT PDF GENERE : {pdf_path.resolve()}")
    print("#  Rappel : masques binaires -- Phase 1 (rein) seulement, pas Phase 2 (tumeur)")
    print("#" * 74)


if __name__ == "__main__":
    main()