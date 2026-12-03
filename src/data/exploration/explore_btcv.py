"""
explore_btcv.py
==================
Exploration COMPLÈTE du corpus BTCV : liste intégrale des paires,
statistiques détaillées, visuels image+label+superposition, et un
RAPPORT PDF structuré -- avec une différence importante par rapport
à AMOS22/KiTS/FLARE22 : la correspondance image/label de BTCV n'a
JAMAIS été formellement vérifiée (voir _dataset_utils.py), donc ce
rapport le rappelle explicitement partout, plutôt que de présenter
une confiance qu'on n'a pas.

Ce que ce script produit :
  1. Dans la console : la liste COMPLÈTE des paires (case_id, fichiers,
     tailles) -- toutes les paires trouvées, aucune limite.
  2. Des statistiques d'ensemble calculées sur toutes les paires.
  3. Pour un échantillon détaillé : image / label (corrigé /16) /
     tentative de superposition, avec un avertissement systématique
     sur la fiabilité de l'appariement.
  4. Un rapport PDF final (rapport_btcv.pdf).

Dépendances supplémentaires :
    pip install reportlab pillow

Particularités BTCV gérées automatiquement (voir _dataset_utils.py) :
  - Dossiers dupliqués imbriqués, perces par descente recursive
  - Nommage non standard en "shards" (training_shard_S_image_N.nii)
  - Labels multiplies par 16 pour l'affichage -- corriges par round_btcv_label()
  - Correspondance image/label par numero de fichier NON VERIFIEE

Classes : les classes reellement detectees sont affichees sous forme
generique ("classe N"), car on ne peut pas affirmer avec certitude
qu'elles suivent l'ordre standard du benchmark Synapse/BTCV (rate,
rein droit, rein gauche, vesicule biliaire, oesophage, foie, estomac,
aorte, veine cave inferieure, veine porte+splenique, pancreas,
surrenale droite, surrenale gauche) -- cette liste est fournie en
reference dans le rapport, a verifier manuellement.

Usage :
    python explore_btcv.py --root "C:\\chemin\\vers\\Datasets"
    python explore_btcv.py --root "..." --sample 8 --output mon_rapport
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
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
    Image as RLImage,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

from dataset_utils import list_btcv_pairs, round_btcv_label, find_btcv_duplicates

BTCV_REFERENCE_ORGANS = [
    (1, "Rate"), (2, "Rein droit"), (3, "Rein gauche"), (4, "Vésicule biliaire"),
    (5, "Œsophage"), (6, "Foie"), (7, "Estomac"), (8, "Aorte"),
    (9, "Veine cave inférieure"), (10, "Veine porte + splénique"),
    (11, "Pancréas"), (12, "Surrénale droite"), (13, "Surrénale gauche"),
]

NAVY = colors.HexColor("#1F3A5F")
TEAL_BG = colors.HexColor("#e6f2f2")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
SUMMARY_BG = colors.HexColor("#ebf4fb")
WARN_BG = colors.HexColor("#fdf3d7")
GREEN = colors.HexColor("#22543d")
ORANGE = colors.HexColor("#c05621")


def best_slice_index(label_vol: np.ndarray) -> int:
    counts = [(label_vol[:, :, z] != 0).sum() for z in range(label_vol.shape[2])]
    return int(np.argmax(counts))


def analyze_and_visualize(pair: dict, out_dir: Path, idx: int) -> dict:
    """
    Charge le volume, corrige le label (/16), génère le visuel, calcule les stats.

    Robuste aux cas où l'image et le label n'ont PAS le même nombre de coupes
    (découvert sur de vraies données, ex. training_shard_0_000 : 147 coupes
    côté image, davantage côté label) -- un écart de ce type est d'ailleurs en
    soi une preuve supplémentaire que l'appariement mérite vérification. Plutôt
    que d'indexer l'image à la MEME coupe que le label (ce qui peut dépasser
    ses bornes et planter), chacun est lu à sa propre position RELATIVE.
    """
    img_vol = nib.load(str(pair["image_path"])).get_fdata()
    raw_lbl = nib.load(str(pair["label_path"])).get_fdata()
    while img_vol.ndim > 3:
        img_vol = img_vol[..., 0]

    lbl_vol = round_btcv_label(raw_lbl)

    z_label = best_slice_index(lbl_vol)
    z_ratio = z_label / max(lbl_vol.shape[2] - 1, 1)
    z_img = min(int(round(z_ratio * (img_vol.shape[2] - 1))), img_vol.shape[2] - 1)

    img_slice = img_vol[:, :, z_img]
    lbl_slice = lbl_vol[:, :, z_label]
    shape_match = img_vol.shape == lbl_vol.shape

    values, counts = np.unique(lbl_vol, return_counts=True)
    total_voxels = counts.sum()
    class_stats = []
    for v, c in zip(values, counts):
        class_stats.append({"id": int(v), "voxels": int(c),
                             "pct": round(100 * c / total_voxels, 3)})

    img_stats = {
        "shape": img_vol.shape,
        "min": round(float(img_vol.min()), 1), "max": round(float(img_vol.max()), 1),
        "mean": round(float(img_vol.mean()), 1), "std": round(float(img_vol.std()), 1),
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    axes[0].imshow(img_slice.T, cmap="gray", origin="lower")
    axes[0].set_title(f"Image (CT) -- coupe {z_img}/{img_vol.shape[2]-1}"); axes[0].axis("off")

    axes[1].imshow(lbl_slice.T, cmap="nipy_spectral", origin="lower", vmin=0, vmax=14)
    axes[1].set_title(f"Label corrigé (/16) -- coupe {z_label}/{lbl_vol.shape[2]-1}"); axes[1].axis("off")

    axes[2].imshow(img_slice.T, cmap="gray", origin="lower")
    masked = np.ma.masked_where(lbl_slice == 0, lbl_slice)
    axes[2].imshow(masked.T, cmap="nipy_spectral", alpha=0.55, origin="lower", vmin=0, vmax=14)
    superp_note = "correspondance NON vérifiée" if shape_match else "formes DIFFÉRENTES -- prudence renforcée"
    axes[2].set_title(f"Superposition ({superp_note})", fontsize=9, color="#c05621")
    axes[2].axis("off")

    fig.suptitle(f"{pair['case_id']}  --  positions relatives identiques "
                 f"({'formes identiques' if shape_match else 'formes DIFFERENTES'})", fontsize=11)
    fig.tight_layout()
    png_name = f"btcv_{idx:03d}_{pair['case_id']}.png"
    png_path = out_dir / png_name
    fig.savefig(png_path, dpi=105, bbox_inches="tight")
    plt.close(fig)

    return {
        "case_id": pair["case_id"], "png_path": png_path, "slice": z_label,
        "z_img": z_img, "z_label": z_label,
        "img_stats": img_stats, "class_stats": class_stats,
        "shape_match": shape_match,
        "label_shape": lbl_vol.shape,
    }


def build_pdf_report(all_pairs_table: list, detailed_results: list, wide_stats: str,
                      total: int, out_path: Path, duplicates: dict = None):
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], textColor=NAVY, spaceAfter=4)
    sub_style = ParagraphStyle("SubCustom", parent=styles["Normal"], textColor=colors.HexColor("#4A5568"))
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], textColor=NAVY,
                               spaceBefore=14, spaceAfter=8, borderColor=TEAL_BG)
    normal = ParagraphStyle("NormalCustom", parent=styles["Normal"], fontSize=9.5, leading=13)
    summary_style = ParagraphStyle("Summary", parent=normal, backColor=SUMMARY_BG, borderPadding=8, leading=15)
    warn_style = ParagraphStyle("Warn", parent=normal, backColor=WARN_BG, borderPadding=8, leading=15)
    alert_style = ParagraphStyle("Alert", parent=normal, backColor=colors.HexColor("#fdecea"),
                                  borderPadding=8, leading=15, textColor=colors.HexColor("#9b2c2c"))

    doc = SimpleDocTemplate(str(out_path), pagesize=A4,
                             leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                             topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    story = []

    story.append(Paragraph("Rapport d'exploration détaillée", title_style))
    story.append(Paragraph("Corpus BTCV &mdash; généré automatiquement par explore_btcv.py", sub_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(f"<b>{total} paires trouvées au total.</b><br/>{wide_stats}", summary_style))
    story.append(Spacer(1, 8))

    if duplicates:
        dup_lines = "<br/>".join(
            f"&nbsp;&nbsp;• <b>{name}</b> trouvé à {len(paths)} emplacements différents"
            for name, paths in duplicates.items()
        )
        story.append(Paragraph(
            f"<b>ALERTE -- FICHIERS EN DOUBLE DÉTECTÉS :</b> {len(duplicates)} nom(s) de fichier "
            f"existent à plusieurs emplacements sur le disque, avec des TAILLES DIFFÉRENTES -- "
            f"probablement une synchronisation Google Drive incomplète. Ces cas ont été EXCLUS "
            f"des paires ci-dessous par sécurité (mieux vaut un cas manquant qu'un mauvais "
            f"appariement silencieux). Vérifie manuellement lequel exemplaire garder :<br/>"
            f"{dup_lines}", alert_style))
        story.append(Spacer(1, 8))

    story.append(Paragraph(
        "<b>AVERTISSEMENT IMPORTANT :</b> la correspondance entre une image et son label "
        "repose uniquement sur un numéro de fichier partagé (convention non standard en "
        "\"shards\"). Cette correspondance n'a JAMAIS été formellement vérifiée -- le numéro "
        "pourrait être un simple compteur indépendant par type plutôt qu'un identifiant de "
        "patient partagé. Vérifie visuellement quelques cas dans 3D Slicer avant tout usage "
        "en entraînement. Par ailleurs, les classes de labels sont affichées de façon "
        "générique (numéro seul) : leur correspondance avec les 13 organes standards du "
        "benchmark Synapse/BTCV n'est pas confirmée pour cette version repackagée.",
        warn_style))
    story.append(Spacer(1, 12))

    story.append(Paragraph(f"1. Liste complète des {total} paires", h2_style))
    table_data = [["#", "Case ID", "Image", "Label", "Appariement"]]
    for i, row in enumerate(all_pairs_table):
        table_data.append([str(i + 1), row["case_id"], row["image_name"], row["label_name"],
                            "Non vérifié"])
    full_table = Table(table_data, repeatRows=1,
                        colWidths=[1.1 * cm, 3.5 * cm, 5.2 * cm, 5.2 * cm, 2.5 * cm])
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

    story.append(Paragraph("2. Correspondance de référence Synapse/BTCV (hypothèse)", h2_style))
    story.append(Paragraph(
        "Liste standard publiée pour le benchmark Synapse/BTCV -- fournie à titre indicatif. "
        "Nos classes corrigées observées vont jusqu'à 14 et sautent plusieurs valeurs "
        "attendues : cette correspondance n'est donc <b>pas confirmée</b> pour cette version "
        "repackagée du corpus. À croiser avec un dataset.json si disponible.", normal))
    ref_data = [["ID", "Organe (standard Synapse/BTCV)"]]
    for id_, name in BTCV_REFERENCE_ORGANS:
        ref_data.append([str(id_), name])
    ref_table = Table(ref_data, colWidths=[2 * cm, 8 * cm])
    ref_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(ref_table)
    story.append(PageBreak())

    story.append(Paragraph(f"3. Détail visuel et statistique ({len(detailed_results)} cas échantillonnés)",
                            h2_style))
    for r in detailed_results:
        story.append(Paragraph(
            f"<font size=12><b>{r['case_id']}</b></font> &nbsp;&nbsp; "
            f"<font color='{ORANGE.hexval()}'><b>[Appariement non vérifié]</b></font>", normal))

        with PILImage.open(r["png_path"]) as im:
            w_px, h_px = im.size
        target_w = 17.5 * cm
        target_h = target_w * h_px / w_px
        story.append(RLImage(str(r["png_path"]), width=target_w, height=target_h))
        story.append(Spacer(1, 4))

        s = r["img_stats"]
        shape_note = ("formes identiques -- signal faible en faveur d'un bon appariement, "
                       "non concluant seul" if r["shape_match"] else
                       "formes DIFFÉRENTES -- appariement douteux pour ce cas")
        story.append(Paragraph(
            f"<b>Image</b> -- forme {s['shape']} | intensités : min={s['min']}, max={s['max']}, "
            f"moyenne={s['mean']}, écart-type={s['std']}", normal))
        story.append(Paragraph(
            f"<b>Label</b> -- forme {r['label_shape']} ({shape_note})", normal))
        story.append(Spacer(1, 6))

        cls_data = [["Classe (numéro brut)", "Voxels", "% du volume"]]
        for c in sorted(r["class_stats"], key=lambda x: -x["voxels"]):
            cls_data.append([str(c["id"]), f"{c['voxels']:,}", f"{c['pct']}%"])
        cls_table = Table(cls_data, colWidths=[5 * cm, 5 * cm, 5 * cm])
        cls_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(cls_table)
        story.append(Spacer(1, 18))

    doc.build(story)


def main():
    parser = argparse.ArgumentParser(description="Exploration complète et rapport PDF pour BTCV")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--sample", type=int, default=8)
    parser.add_argument("--output", type=str, default=None,
                         help="Dossier de sortie (par défaut : 'rapport_btcv' à côté de ce script)")
    args = parser.parse_args()
    root = Path(args.root)
    out_dir = Path(args.output) if args.output else (SCRIPT_DIR / "rapport_btcv")
    out_dir.mkdir(exist_ok=True, parents=True)

    if not root.exists():
        print(f"[ERREUR] {root} n'existe pas.")
        return

    print("#" * 74)
    print("#  BTCV -- exploration complète (rapport PDF)")
    print("#" * 74)
    print(f"\n  Dossier de sortie : {out_dir.resolve()}")
    print(f"\n  RAPPEL : appariement image/label NON vérifié pour ce corpus (voir rapport).")

    duplicates = find_btcv_duplicates(root)
    if duplicates:
        print(f"\n  [ALERTE] {len(duplicates)} nom(s) de fichier trouvé(s) à PLUSIEURS emplacements "
              f"avec des tailles différentes -- exclus des paires par sécurité :")
        for name, paths in duplicates.items():
            print(f"    {name} :")
            for p in paths:
                print(f"      - {p}")
        print("  Vérifie manuellement lequel est le bon avant de l'utiliser.")

    pairs = list_btcv_pairs(root)
    total = len(pairs)
    print(f"\n  {total} paires trouvées.\n")
    if total == 0:
        print("  Aucune paire -- vérifie --root et la présence de BTCV.")
        return

    print("  --- Liste complète des paires ---")
    all_pairs_table = []
    for p in pairs:
        all_pairs_table.append({"case_id": p["case_id"], "image_name": p["image_path"].name,
                                 "label_name": p["label_path"].name})
        print(f"    {p['case_id']:28s} image={p['image_path'].name:28s} label={p['label_path'].name}")

    shapes = [nib.load(str(p["image_path"])).shape[:3] for p in pairs]
    n_slices = [s[2] for s in shapes]
    wide_stats = (f"Résolution dans le plan : {shapes[0][0]}x{shapes[0][1]} -- "
                  f"Nombre de coupes (axe Z) : min={min(n_slices)}, max={max(n_slices)}, "
                  f"moyenne={sum(n_slices)/len(n_slices):.0f}")
    print(f"\n  --- Statistiques d'ensemble ---\n  {wide_stats}")

    sample_n = min(args.sample, total)
    print(f"\n  --- Génération du détail visuel sur {sample_n} cas ---")
    detailed_results = []
    for i, p in enumerate(pairs[:sample_n]):
        print(f"    [{i+1}/{sample_n}] {p['case_id']} ...")
        r = analyze_and_visualize(p, out_dir, i)
        marker = "formes identiques" if r["shape_match"] else "formes DIFFERENTES"
        print(f"        {marker}, coupe = {r['slice']}, "
              f"classes brutes = {[c['id'] for c in r['class_stats']]}")
        detailed_results.append(r)

    pdf_path = out_dir / "rapport_btcv.pdf"
    build_pdf_report(all_pairs_table, detailed_results, wide_stats, total, pdf_path, duplicates=duplicates)

    print("\n" + "#" * 74)
    print(f"#  RAPPORT PDF GÉNÉRÉ : {pdf_path.resolve()}")
    print("#  RAPPEL : verifie visuellement l'appariement avant tout usage en entrainement.")
    print("#" * 74)


if __name__ == "__main__":
    main()