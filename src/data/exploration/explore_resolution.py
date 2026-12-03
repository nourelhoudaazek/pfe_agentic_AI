"""
explore_resolution.py
============================
Exploration de la RESOLUTION PHYSIQUE (voxel spacing) des 4 corpus
(AMOS22, KiTS, FLARE22, BTCV) -- pour l'INTEGRALITE de chaque corpus,
pas un echantillon.

=== Pourquoi ce script existe ===
Le guide insiste sur "la resolution spatiale et
l'isotropie : importance de la resolution isotrope a 1 mm3 pour la
segmentation 3D", et liste comme erreur frequente a eviter  :
"Oublier de resampler les volumes a une resolution isotrope avant
l'entrainement -> degradation significative des performances."
Les scripts explore_*.py existants (un par corpus) rapportent la FORME
matricielle (nx, ny, nz) et le nombre de coupes, mais jamais la taille
PHYSIQUE reelle d'un voxel (dx, dy, dz en mm) -- c'est cette lacune que
ce script comble, pour LES 4 CORPUS A LA FOIS, avant l'etape
d'entrainement nnU-Net/SwinUNETR  ou le choix d'un
"target spacing" de resampling est decisif.

=== Pourquoi l'integralite du corpus, pas un echantillon ===
Les scripts explore_*.py se limitent a un echantillon (--sample, souvent
8-15 cas) car ils doivent CHARGER LES VOXELS pour produire des visuels
(image + label + superposition) -- couteux en memoire et en temps sur
des volumes 3D de plusieurs centaines de Mo.
Ici, on ne s'interesse qu'a l'EN-TETE du fichier NIfTI. nib.load() lit
l'en-tete immediatement mais NE CHARGE PAS les voxels -- ceux-ci restent
"paresseux" (lazy) tant qu'on n'appelle pas .get_fdata() ou qu'on
n'indice pas .dataobj. Lire un en-tete coute quelques millisecondes,
qu'il y ait 30 ou 2000+ volumes -- ce script couvre donc l'INTEGRALITE
de chaque corpus, ce qui donne une vraie distribution statistique
plutot qu'un apercu partiel.

=== Comment la taille physique d'un voxel est calculee ===
Deux sources coexistent dans un fichier NIfTI et DEVRAIENT concorder :
  1) header.get_zooms() : les champs "pixdim" de l'en-tete -- la methode
     la plus commune, mais qui peut etre obsolete ou incoherente avec
     la matrice affine dans de rares fichiers mal formes.
  2) L'AFFINE (4x4) qui transforme un indice de voxel (i,j,k) en
     coordonnee monde (x,y,z) en mm. Les 3 COLONNES de son bloc 3x3
     donnent, chacune, le deplacement en mm induit par un pas d'une
     unite sur l'axe voxel correspondant -- leur NORME est donc la
     taille physique du voxel sur cet axe. C'est la methode la plus
     fiable (elle reflete ce qui determine reellement les coordonnees
     monde), et nibabel l'expose directement via
     nibabel.affines.voxel_sizes(affine).
Ce script calcule LES DEUX pour chaque cas et signale (sans jamais
planter) tout ecart relatif > 1% entre les deux -- un signal de
metadonnees suspectes a verifier manuellement, dans le meme esprit que
les verifications deja presentes dans dataset_utils.py (pairing_verified
pour BTCV, doublons a tailles differentes...).

=== La question de la modalite (CT vs IRM) pour AMOS22 ===
Le guide (chapitre 1.1.2) precise qu'AMOS22 est le SEUL des 4 corpus a
melanger CT et IRM. Melanger les deux sans distinction fausserait les
statistiques de resolution (les protocoles IRM et CT n'ont pas du tout
la meme epaisseur de coupe typique). Les identifiants de fichiers
AMOS22 ne codent pas explicitement la modalite dans ce depot -- plutot
que de supposer une convention numerique non verifiee sur ce poste
(risque d'erreur silencieuse), elle est DEVINEE par une heuristique sur
le contenu : un scanner CT a un plancher d'intensite tres negatif
(l'air vaut environ -1000 UH, guide 1.1.1), alors qu'un volume IRM brut
n'a pas d'echelle physique fixe et descend rarement sous 0 (guide
1.1.2). Cette heuristique lit un sous-echantillon grossier des voxels
(1 sur 8 dans chaque direction, comme dans check_leakage.py) -- PAS le
volume entier -- pour rester rapide sur les ~500-600 cas AMOS22.
Elle est signalee comme telle dans le rapport : A CONFIRMER
MANUELLEMENT (3D Slicer) sur quelques cas limites avant tout usage
critique (ex. choix entre normalize_robust_HU et normalize_mri_zscore).

=== KiTS : plusieurs phases par patient ===
list_kits_patients() renvoie plusieurs chemins d'image par patient
(phases noncontrast/arterial/late, cf. guide et dataset_utils.py).
Seule la phase 0 est utilisee ici comme representative : toutes les
phases d'un meme examen partagent en principe la geometrie du meme
scanner et du meme protocole d'acquisition.

Usage :
    python explore_resolution.py --root "C:\\chemin\\vers\\Datasets"
    python explore_resolution.py --root "..." --output mon_dossier
    python explore_resolution.py --root "..." --no-modality-check
"""

import argparse
import csv
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import nibabel as nib
from nibabel.affines import voxel_sizes

import matplotlib
matplotlib.use("Agg")  # pas de fenetre interactive -- on enregistre en fichier
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))  # src/data -- pour importer dataset_utils

from dataset_utils import (
    list_amos_pairs, list_kits_patients, list_flare_pairs, list_btcv_pairs,
)


# ============================================================
# Palette -- identique aux autres rapports du projet (coherence visuelle)
# ============================================================
NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
SUMMARY_BG = colors.HexColor("#ebf4fb")
WARN_BG = colors.HexColor("#fdf3d7")


# ============================================================
# Constantes -- chaque seuil est documente car il encode un jugement
# medical/technique, pas un simple detail d'implementation.
# ============================================================

# Tolerance relative au-dela de laquelle un ecart header/affine est
# signale. 1% absorbe les arrondis flottants habituels tout en
# reperant les vraies incoherences de metadonnees.
HEADER_AFFINE_MISMATCH_TOL = 0.01

# Un volume est juge "isotrope (forme)" si le rapport spacing_max/spacing_min
# entre ses 3 axes ne depasse pas cette tolerance -- peu importe la taille
# absolue du voxel (un volume 0.8x0.8x0.8mm est isotrope au meme titre
# qu'un volume 2x2x2mm). Voir aussi NEAR_1MM_TOL pour la cible specifique
# du guide.
ISOTROPY_SHAPE_TOL = 1.10

# Le guide (1.1.1) recommande specifiquement une resolution isotrope A
# 1mm3. Un volume est juge "proche de 1mm isotrope" si ses 3 axes sont
# tous dans [1 - NEAR_1MM_TOL, 1 + NEAR_1MM_TOL] mm -- distinct de
# l'isotropie de forme ci-dessus (un volume 3x3x3mm est isotrope en
# FORME mais pas proche de 1mm).
NEAR_1MM_TOL = 0.15  # mm, de part et d'autre de 1.0mm

# Tranches d'epaisseur de coupe (dz) usuelles en radiologie, pour
# regrouper la distribution en categories lisibles plutot qu'un
# histogramme brut.
SLICE_THICKNESS_BUCKETS = [
    (0.0, 1.5, "fine (<=1.5mm)"),
    (1.5, 2.5, "standard (1.5-2.5mm)"),
    (2.5, 4.0, "epaisse (2.5-4mm)"),
    (4.0, 6.0, "tres epaisse (4-6mm)"),
    (6.0, float("inf"), "extreme (>6mm)"),
]

# Seuil d'intensite minimale utilise pour distinguer CT (air ~ -1000 UH,
# donc min tres negatif) d'IRM (pas d'echelle HU fixe, min rarement
# < -500) -- voir la note "modalite" dans le docstring du module.
CT_AIR_FLOOR_THRESHOLD = -500.0


# ============================================================
# Geometrie par cas -- lecture d'en-tete uniquement (rapide)
# ============================================================

def inspect_volume_geometry(path: Path) -> dict:
    """
    Ouvre un volume NIfTI et en extrait la geometrie SANS charger les
    voxels (nib.load() ne lit que l'en-tete -- rapide et leger en
    memoire, meme pour un volume de plusieurs centaines de Mo).

    Retourne un dict avec :
      - shape          : (nx, ny, nz) -- dimensions en nombre de voxels
      - spacing_affine : (dx, dy, dz) en mm, calcule depuis l'affine
                         (methode de reference, voir docstring du module)
      - spacing_header : (dx, dy, dz) en mm, lu depuis header.get_zooms()
      - mismatch       : True si les deux methodes divergent de plus de
                         HEADER_AFFINE_MISMATCH_TOL (relatif) sur un axe
      - fov_mm         : (Lx, Ly, Lz) en mm -- champ de vue physique total
                         (dimension x spacing), utile pour reperer un
                         volume tronque ou une metadonnee aberrante
                         (ex. FOV de 10m -- impossible pour un scan
                         abdominal)
    """
    img = nib.load(str(path))
    shape = tuple(int(v) for v in img.shape[:3])

    spacing_a = tuple(float(v) for v in voxel_sizes(img.affine)[:3])
    spacing_h = tuple(float(v) for v in img.header.get_zooms()[:3])

    mismatch = any(
        abs(a - h) / max(a, 1e-6) > HEADER_AFFINE_MISMATCH_TOL
        for a, h in zip(spacing_a, spacing_h)
    )

    fov_mm = tuple(round(s * n, 1) for s, n in zip(spacing_a, shape))

    return {
        "shape": shape,
        "spacing_affine": spacing_a,
        "spacing_header": spacing_h,
        "mismatch": mismatch,
        "fov_mm": fov_mm,
    }


def guess_modality(path: Path, stride: int = 8) -> str:
    """
    Devine CT vs IRM a partir d'un sous-echantillon grossier des voxels
    (1 voxel sur `stride` dans chaque direction -- PAS le volume entier),
    en s'appuyant sur le plancher d'intensite : l'air vaut environ
    -1000 UH en CT (guide 1.1.1), une valeur qu'une IRM brute n'atteint
    normalement jamais (pas d'echelle physique fixe, guide 1.1.2).

    HEURISTIQUE, PAS UNE CERTITUDE -- voir la note "modalite" dans le
    docstring du module. Retourne "CT", "IRM (probable)" ou
    "indetermine" (volume vide/constant, aucun signal exploitable).
    """
    img = nib.load(str(path))
    # img.dataobj est un proxy paresseux : cette slice ne lit du disque
    # que les voxels reellement echantillonnes, jamais le volume entier.
    sample = np.asarray(img.dataobj[::stride, ::stride, ::stride])
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        return "indetermine"
    return "CT" if float(finite.min()) < CT_AIR_FLOOR_THRESHOLD else "IRM (probable)"


# ============================================================
# Collecte par corpus
# ============================================================

def collect_corpus_rows(corpus_name: str, cases: list, path_key: str,
                         fixed_modality: str = None, check_modality: bool = False) -> list:
    """
    Parcourt une liste de cas (dicts renvoyes par dataset_utils.py) et
    construit une ligne de geometrie par cas. Chaque erreur de lecture
    est geree INDIVIDUELLEMENT (un fichier corrompu ne doit pas
    interrompre l'analyse des ~2000+ autres cas de FLARE22 par exemple).

    fixed_modality : utilise pour les corpus mono-modalite (KiTS,
        FLARE22, BTCV sont tous CT d'apres le guide, chapitre 1.2.1) --
        evite de deviner ce qui est deja connu avec certitude.
    check_modality : active la devinette par heuristique (voir
        guess_modality) -- reserve a AMOS22, seul corpus mixte.
    """
    rows = []
    for case in cases:
        path = case[path_key]
        # KiTS : image_paths est une LISTE (plusieurs phases) -- on ne
        # garde que la phase 0, voir la note "KiTS" du docstring module.
        if isinstance(path, list):
            path = path[0]

        case_id = case.get("case_id", case.get("patient_id"))
        try:
            geom = inspect_volume_geometry(path)
        except Exception as e:
            print(f"    [ATTENTION] {corpus_name} {case_id} ignore "
                  f"(lecture en-tete impossible : {e})")
            continue

        if fixed_modality is not None:
            modality = fixed_modality
        elif check_modality:
            try:
                modality = guess_modality(path)
            except Exception as e:
                print(f"    [ATTENTION] {corpus_name} {case_id} : devinette de modalite "
                      f"impossible ({e}), marque 'indetermine'")
                modality = "indetermine"
        else:
            modality = "non verifie"

        dx, dy, dz = geom["spacing_affine"]
        rows.append({
            "corpus": corpus_name,
            "case_id": case_id,
            "modality": modality,
            "shape": geom["shape"],
            "dx": dx, "dy": dy, "dz": dz,
            "spacing_header": geom["spacing_header"],
            "mismatch": geom["mismatch"],
            "fov_mm": geom["fov_mm"],
            "isotropic_shape": (max(dx, dy, dz) / max(min(dx, dy, dz), 1e-6)) <= ISOTROPY_SHAPE_TOL,
            "near_1mm": all(abs(v - 1.0) <= NEAR_1MM_TOL for v in (dx, dy, dz)),
        })
    return rows


# ============================================================
# Agregation statistique
# ============================================================

def summarize_axis(values: list) -> dict:
    """Statistiques descriptives (min/max/moyenne/mediane/ecart-type) d'une liste de floats."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "min": None, "max": None, "mean": None, "median": None, "std": None}
    return {
        "n": int(arr.size),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
        "mean": round(float(arr.mean()), 3),
        "median": round(float(np.median(arr)), 3),
        "std": round(float(arr.std()), 3),
    }


def bucket_slice_thickness(dz_values: list) -> Counter:
    """Regroupe les epaisseurs de coupe (dz) dans les SLICE_THICKNESS_BUCKETS."""
    counts = Counter()
    for dz in dz_values:
        for lo, hi, label in SLICE_THICKNESS_BUCKETS:
            if lo <= dz < hi:
                counts[label] += 1
                break
    return counts


def aggregate_group(rows: list) -> dict:
    """Agrege les statistiques d'un groupe de lignes (un corpus, ou un sous-ensemble par modalite)."""
    if not rows:
        return None

    dz_values = [r["dz"] for r in rows]
    n = len(rows)
    n_isotropic = sum(1 for r in rows if r["isotropic_shape"])
    n_near_1mm = sum(1 for r in rows if r["near_1mm"])
    n_mismatch = sum(1 for r in rows if r["mismatch"])
    extremes = sorted(rows, key=lambda r: r["dz"])

    return {
        "n": n,
        "dx": summarize_axis([r["dx"] for r in rows]),
        "dy": summarize_axis([r["dy"] for r in rows]),
        "dz": summarize_axis(dz_values),
        "fov_x": summarize_axis([r["fov_mm"][0] for r in rows]),
        "fov_y": summarize_axis([r["fov_mm"][1] for r in rows]),
        "fov_z": summarize_axis([r["fov_mm"][2] for r in rows]),
        "pct_isotropic_shape": round(100 * n_isotropic / n, 1),
        "pct_near_1mm": round(100 * n_near_1mm / n, 1),
        "n_mismatch": n_mismatch,
        "thickness_buckets": bucket_slice_thickness(dz_values),
        "thinnest_case": extremes[0],
        "thickest_case": extremes[-1],
    }


# ============================================================
# Export CSV -- donnees brutes par cas, reutilisables par d'autres
# scripts (ex. build_manifest.py, ou le choix du target spacing pour
# nnUNetv2_plan_and_preprocess) sans tout relire.
# ============================================================

def export_csv(all_rows: list, out_path: Path) -> None:
    fieldnames = [
        "corpus", "case_id", "modality", "nx", "ny", "nz",
        "dx_mm", "dy_mm", "dz_mm", "dx_header_mm", "dy_header_mm", "dz_header_mm",
        "mismatch_header_affine", "fov_x_mm", "fov_y_mm", "fov_z_mm",
        "isotropic_shape", "near_1mm_isotropic",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            writer.writerow({
                "corpus": r["corpus"], "case_id": r["case_id"], "modality": r["modality"],
                "nx": r["shape"][0], "ny": r["shape"][1], "nz": r["shape"][2],
                "dx_mm": round(r["dx"], 4), "dy_mm": round(r["dy"], 4), "dz_mm": round(r["dz"], 4),
                "dx_header_mm": round(r["spacing_header"][0], 4),
                "dy_header_mm": round(r["spacing_header"][1], 4),
                "dz_header_mm": round(r["spacing_header"][2], 4),
                "mismatch_header_affine": r["mismatch"],
                "fov_x_mm": r["fov_mm"][0], "fov_y_mm": r["fov_mm"][1], "fov_z_mm": r["fov_mm"][2],
                "isotropic_shape": r["isotropic_shape"], "near_1mm_isotropic": r["near_1mm"],
            })


# ============================================================
# Rapport console
# ============================================================

def print_group_summary(label: str, agg: dict) -> None:
    if agg is None:
        print(f"\n  {label} : aucun cas exploitable.")
        return
    print(f"\n  --- {label} ({agg['n']} cas) ---")
    for axis_name, key in (("dx (largeur voxel)", "dx"), ("dy (hauteur voxel)", "dy"),
                            ("dz (epaisseur coupe)", "dz")):
        s = agg[key]
        print(f"    {axis_name:24s} min={s['min']:.2f}  max={s['max']:.2f}  "
              f"moyenne={s['mean']:.2f}  mediane={s['median']:.2f}  ecart-type={s['std']:.2f}  (mm)")
    print(f"    Isotrope (forme, tol. {int((ISOTROPY_SHAPE_TOL - 1) * 100)}%) : "
          f"{agg['pct_isotropic_shape']}%  --  proche de 1mm isotrope : {agg['pct_near_1mm']}%")
    if agg["n_mismatch"]:
        print(f"    [ATTENTION] {agg['n_mismatch']} cas ou header et affine ne concordent pas "
              f"(> {HEADER_AFFINE_MISMATCH_TOL * 100:.0f}% d'ecart) -- metadonnees a verifier")
    print("    Repartition de l'epaisseur de coupe (dz) :")
    for _, _, name in SLICE_THICKNESS_BUCKETS:
        c = agg["thickness_buckets"].get(name, 0)
        if c:
            print(f"      {name:24s} {c:4d} cas ({100 * c / agg['n']:.1f}%)")


# ============================================================
# Rapport PDF
# ============================================================

def _safe_filename(label: str) -> str:
    """Convertit un libelle de groupe en nom de fichier sur (pas d'espaces/caracteres speciaux)."""
    kept = [c if c.isalnum() else "_" for c in label]
    return "".join(kept).strip("_").lower()


def make_dz_histogram(dz_values: list, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    n_bins = min(20, max(5, len(dz_values) // 3 or 1))
    ax.hist(dz_values, bins=n_bins, color="#1F3A5F", edgecolor="white")
    ax.set_xlabel("Epaisseur de coupe dz (mm)")
    ax.set_ylabel("Nombre de cas")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def make_comparison_boxplot(groups_dz: dict, out_path: Path) -> None:
    """
    groups_dz : {libelle_groupe: [valeurs dz]}
    Un seul graphique comparant la dispersion de dz entre tous les
    corpus -- vue d'ensemble utile pour discuter, dans le memoire, le
    choix du resampling (guide chapitre 4.3.1 -- nnUNetv2_plan_and_preprocess).
    """
    labels = list(groups_dz.keys())
    data = [groups_dz[l] for l in labels]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.boxplot(data, tick_labels=labels, showfliers=True)
    ax.set_ylabel("Epaisseur de coupe dz (mm)")
    ax.set_title("Comparaison de l'epaisseur de coupe entre corpus", fontsize=11)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def build_pdf_report(groups: dict, aggregates: dict, pdf_path: Path,
                      tmp_dir: Path, check_modality: bool) -> None:
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], textColor=NAVY, spaceAfter=4)
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], textColor=NAVY,
                               spaceBefore=14, spaceAfter=8)
    normal = ParagraphStyle("NormalCustom", parent=styles["Normal"], fontSize=9.5, leading=13)
    summary_style = ParagraphStyle("Summary", parent=normal, backColor=SUMMARY_BG,
                                    borderPadding=8, leading=15)
    warn_style = ParagraphStyle("Warn", parent=normal, backColor=WARN_BG, borderPadding=8, leading=15)

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4,
                             leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                             topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    story = []

    story.append(Paragraph("Rapport de resolution physique (voxel spacing) -- 4 corpus", title_style))
    story.append(Spacer(1, 10))
    methodo = (
        "Ce rapport couvre l'INTEGRALITE de chaque corpus (pas un echantillon) : la taille "
        "physique du voxel (dx, dy, dz en mm) est lue depuis l'en-tete NIfTI de chaque volume, "
        "une operation quasi instantanee qui ne charge jamais les voxels eux-memes. Le spacing "
        "est calcule depuis la matrice affine (norme des colonnes du bloc 3x3, via "
        "nibabel.affines.voxel_sizes) et recoupe avec header.get_zooms() -- tout ecart entre les "
        "deux au-dela de 1% est signale comme anomalie de metadonnees. Pour KiTS (plusieurs "
        "phases par patient), seule la phase 0 est utilisee comme representative."
    )
    if check_modality:
        methodo += (
            " Pour AMOS22 (seul corpus mixte CT+IRM, guide 1.1.2), la modalite est devinee par "
            "une heuristique sur un sous-echantillon grossier des voxels (plancher d'intensite "
            "< -500 UH = CT) -- A CONFIRMER MANUELLEMENT sur quelques cas limites avant tout usage "
            "critique (ex. choix de normalisation HU vs z-score)."
        )
    story.append(Paragraph(methodo, summary_style))
    story.append(Spacer(1, 14))

    for label, agg in aggregates.items():
        rows = groups[label]
        if agg is None or agg["n"] == 0:
            continue
        story.append(Paragraph(f"{label} ({agg['n']} cas)", h2_style))

        stats_data = [["Axe", "Min", "Max", "Moyenne", "Mediane", "Ecart-type"]]
        for axis_label, key in (("dx (mm)", "dx"), ("dy (mm)", "dy"), ("dz (mm)", "dz")):
            s = agg[key]
            stats_data.append([axis_label, f"{s['min']:.2f}", f"{s['max']:.2f}",
                                f"{s['mean']:.2f}", f"{s['median']:.2f}", f"{s['std']:.2f}"])
        t = Table(stats_data, colWidths=[3.2 * cm, 2.6 * cm, 2.6 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(t)
        story.append(Spacer(1, 6))

        story.append(Paragraph(
            f"Isotrope (forme, ecart <= {int((ISOTROPY_SHAPE_TOL - 1) * 100)}% entre axes) : "
            f"<b>{agg['pct_isotropic_shape']}%</b> &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"Proche de 1mm isotrope (guide 1.1.1, +/- {NEAR_1MM_TOL}mm) : "
            f"<b>{agg['pct_near_1mm']}%</b>", normal))
        if agg["n_mismatch"]:
            story.append(Spacer(1, 4))
            story.append(Paragraph(
                f"[ATTENTION] {agg['n_mismatch']} cas presentent un ecart header/affine superieur "
                f"a {HEADER_AFFINE_MISMATCH_TOL * 100:.0f}% -- metadonnees a verifier.",
                warn_style))
        story.append(Spacer(1, 6))

        bucket_row = ["Epaisseur de coupe (dz)"] + [name for _, _, name in SLICE_THICKNESS_BUCKETS]
        bucket_counts = ["Nb de cas"] + [str(agg["thickness_buckets"].get(name, 0))
                                          for _, _, name in SLICE_THICKNESS_BUCKETS]
        bt = Table([bucket_row, bucket_counts], colWidths=[3.6 * cm] + [2.8 * cm] * 5)
        bt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), NAVY),
            ("TEXTCOLOR", (0, 0), (0, -1), colors.white),
            ("BACKGROUND", (1, 0), (-1, 0), LIGHT),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ]))
        story.append(bt)
        story.append(Spacer(1, 8))

        dz_values = [r["dz"] for r in rows]
        if len(dz_values) >= 2 and len(set(round(v, 3) for v in dz_values)) > 1:
            png_path = tmp_dir / f"hist_dz_{_safe_filename(label)}.png"
            make_dz_histogram(dz_values, f"Distribution de l'epaisseur de coupe -- {label}", png_path)
            story.append(RLImage(str(png_path), width=16 * cm, height=16 * cm * 3.2 / 8))
            story.append(Spacer(1, 6))

        thin, thick = agg["thinnest_case"], agg["thickest_case"]
        story.append(Paragraph(
            f"Cas le plus fin : <b>{thin['case_id']}</b> (dz={thin['dz']:.2f}mm) "
            f"&nbsp;&nbsp;|&nbsp;&nbsp; Cas le plus epais : <b>{thick['case_id']}</b> "
            f"(dz={thick['dz']:.2f}mm) -- a verifier visuellement si en situation limite.", normal))
        story.append(Spacer(1, 16))

    story.append(PageBreak())
    story.append(Paragraph("Comparaison entre corpus", h2_style))
    story.append(Paragraph(
        "Cette vue d'ensemble compare la dispersion de l'epaisseur de coupe (dz) entre tous les "
        "groupes -- utile pour discuter, dans le chapitre Resultats du memoire, le choix du "
        "'target spacing' de resampling. nnU-Net l'auto-configure (nnUNetv2_plan_and_preprocess, "
        "guide 4.3.1), mais comprendre l'heterogeneite sous-jacente reste necessaire pour "
        "interpreter et justifier ce choix.", normal))
    story.append(Spacer(1, 8))
    box_groups = {label: [r["dz"] for r in rows] for label, rows in groups.items() if rows}
    if len(box_groups) >= 1:
        box_png = tmp_dir / "comparaison_dz_boxplot.png"
        make_comparison_boxplot(box_groups, box_png)
        story.append(RLImage(str(box_png), width=17 * cm, height=17 * cm * 4 / 9))

    doc.build(story)


# ============================================================
# Point d'entree
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Exploration de la resolution physique (voxel spacing) des 4 corpus"
    )
    parser.add_argument("--root", type=str, required=True,
                         help="Dossier racine contenant les 4 corpus (Amos22, C4KC-KiTS, "
                              "Flare22Train, BTCV)")
    parser.add_argument("--output", type=str, default=None,
                         help="Dossier de sortie (defaut : rapport_resolution/ a cote de ce script)")
    parser.add_argument("--no-modality-check", action="store_true",
                         help="Desactive la lecture (sous-echantillonnee) des voxels AMOS22 pour "
                              "deviner CT/IRM -- plus rapide, mais AMOS22 reste un seul groupe "
                              "non distingue par modalite")
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.output) if args.output else (SCRIPT_DIR / "rapport_resolution")
    out_dir.mkdir(exist_ok=True, parents=True)

    if not root.exists():
        print(f"[ERREUR] {root} n'existe pas.")
        return

    print("#" * 74)
    print("#  Exploration de la resolution physique (voxel spacing) -- 4 corpus")
    print("#" * 74)

    check_modality = not args.no_modality_check

    print("\n  --- AMOS22 ---")
    amos_pairs = list_amos_pairs(root)
    print(f"  {len(amos_pairs)} paires trouvees. Lecture des en-tetes"
          + (" + devinette de modalite (sous-echantillonnee)..." if check_modality
             else " (sans verification de modalite)..."))
    amos_rows = collect_corpus_rows("AMOS22", amos_pairs, "image_path", check_modality=check_modality)
    amos_ct_rows = [r for r in amos_rows if r["modality"] == "CT"]
    amos_mri_rows = [r for r in amos_rows if r["modality"] == "IRM (probable)"]
    amos_other_rows = [r for r in amos_rows if r["modality"] not in ("CT", "IRM (probable)")]

    print("\n  --- KiTS ---")
    kits_patients = list_kits_patients(root)
    print(f"  {len(kits_patients)} patients trouves (phase 0 utilisee pour chacun). "
          f"Lecture des en-tetes...")
    kits_rows = collect_corpus_rows("KiTS", kits_patients, "image_paths", fixed_modality="CT")

    print("\n  --- FLARE22 ---")
    flare_pairs = [p for p in list_flare_pairs(root, check_content=True) if p["valid"]]
    print(f"  {len(flare_pairs)} paires valides trouvees. Lecture des en-tetes...")
    flare_rows = collect_corpus_rows("FLARE22", flare_pairs, "image_path", fixed_modality="CT")

    print("\n  --- BTCV ---")
    btcv_pairs = list_btcv_pairs(root)
    print(f"  {len(btcv_pairs)} paires trouvees. Lecture des en-tetes...")
    btcv_rows = collect_corpus_rows("BTCV", btcv_pairs, "image_path", fixed_modality="CT")

    all_rows = amos_rows + kits_rows + flare_rows + btcv_rows
    if not all_rows:
        print("\n  Aucun cas exploitable au total -- verifie --root.")
        return

    groups = {
        "AMOS22 - CT": amos_ct_rows,
        "AMOS22 - IRM (probable)": amos_mri_rows,
        "KiTS": kits_rows,
        "FLARE22": flare_rows,
        "BTCV": btcv_rows,
    }
    if amos_other_rows:
        groups["AMOS22 - indetermine"] = amos_other_rows
    # Regroupement Phase 1 (guide 3.3.1) : entrainement general sur
    # AMOS22 + FLARE22 + BTCV. On n'y inclut QUE la portion CT d'AMOS22 --
    # sa portion IRM n'a pas d'echelle HU comparable (guide 1.1.2, et
    # l'erreur frequente listee en 9.2), donc la melanger ici fausserait
    # la lecture de l'heterogeneite de spacing pertinente pour le
    # resampling CT.
    groups["Pool Phase 1 (AMOS-CT + FLARE22 + BTCV)"] = amos_ct_rows + flare_rows + btcv_rows

    print("\n" + "#" * 74)
    print("#  STATISTIQUES PAR GROUPE")
    print("#" * 74)
    aggregates = {}
    for label, rows in groups.items():
        agg = aggregate_group(rows)
        aggregates[label] = agg
        print_group_summary(label, agg)

    csv_path = out_dir / "resolution_stats.csv"
    export_csv(all_rows, csv_path)
    print(f"\n  Donnees brutes par cas exportees : {csv_path.resolve()}")

    pdf_path = out_dir / "rapport_resolution.pdf"
    build_pdf_report(groups, aggregates, pdf_path, out_dir, check_modality)
    print(f"  Rapport PDF genere : {pdf_path.resolve()}")

    print("\n" + "#" * 74)
    print("#  TERMINE")
    print("#" * 74)


if __name__ == "__main__":
    main()
