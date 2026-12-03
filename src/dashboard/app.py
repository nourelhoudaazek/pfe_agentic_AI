"""
app.py -- Dashboard clinique interactif
=========================================
Innovation du projet (guide §3.1/S20 : "demo fonctionnelle" du pipeline
complet). Reunit dans une seule interface web locale
(Streamlit) les sorties deja produites par pipeline_main.py pour un
patient : masque de segmentation (overlay 2D interactif, surface 3D
interactive), descripteurs anatomiques (CSV), et log de decision de
l'agent adaptatif (JSON, tracabilite) -- objectif : rendre le pipeline
"demontrable" en soutenance sans avoir a lire des fichiers bruts.

Reutilise les fonctions deja validees de visualize_patient.py (extract_mesh)
et feature_extraction.py -- aucune nouvelle logique de calcul, uniquement
de la presentation interactive.

Onglet "Lancer le pipeline" : execute pipeline_main.
run_pipeline() directement depuis l'interface (import direct, pas de
sous-processus -- on recupere le dict de resume tel quel, deja teste et
valide) sur un nouveau scan, sans passer par la ligne de
commande. Operation BLOQUANTE (quelques minutes, GPU) -- un spinner
Streamlit indique la progression ; ne jamais lancer en parallele d'une
autre tache GPU (training, autre inference) sur cette machine (6 Go VRAM).

Fonctionnalites principales :
  - Garde-fou GPU : lit nvidia-smi avant d'autoriser le lancement du pipeline
    (un crash CUDA OOM reel a ete observe en cliquant ce bouton pendant qu'un
    autre job GPU tournait) -- bloque le bouton avec un message clair, sauf
    override explicite.
  - Mode rapide (case a cocher) : tile_step_size=1.0 / sans mirroring, pour une
    demo plus reactive (cf. pipeline_main.run_pipeline(fast=True)).
  - Coupes 2D : fenetrage (contraste) reglable, mode contour vs remplissage,
    legende couleur par organe.
  - Nouvel onglet "Rapport patient" (clinical_report.py) : interpretation
    indicative des volumes par organe (plages issues de la litterature
    radiologique, sources citees dans clinical_report.py), phrase en langage
    clair resumant la decision de l'agent, et export PDF -- objectif : rendre
    la lecture par un medecin plus directe, SANS remplacer son interpretation.

Usage :
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "evaluation"))
from visualize_patient import extract_mesh, _color_for, PALETTE  # noqa: E402
from clinical_report import (  # noqa: E402
    agent_interpretation_text, build_patient_report_pdf, interpret_descriptors,
    interpret_kidney_tumor, interpret_prostate,
)

REPO_ROOT = SCRIPT_DIR.parents[1]

# Seuil de VRAM (Mio) au-dela duquel on considere qu'un AUTRE job GPU tourne deja
# (training, autre inference) -- cette machine a 6 Go de VRAM au total, un process
# Python idle/residuel occupe typiquement <100 Mio. Garde-fou necessaire : un crash
# CUDA OOM survient en cliquant "Lancer le pipeline" pendant qu'un autre job GPU
# (training, autre inference) tourne deja.
GPU_BUSY_THRESHOLD_MIB = 300


def gpu_memory_used_mib() -> int | None:
    """Lit la VRAM utilisee via nvidia-smi. Retourne None si indisponible (pas de
    GPU NVIDIA, driver absent) -- dans ce cas on n'affiche aucun garde-fou plutot
    que de bloquer a tort."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode != 0:
            return None
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None

def build_decision_diagram(log: dict):
    """Diagramme de decision simplifie (guide, Etape 6, point 4 : "arbre de
    decision : quel artefact detecte -> quel outil appele"). Pas une vraie
    bibliotheque de graphes (pas de nouvelle dependance) -- boites plotly
    reliees par des fleches, suffisant pour une demo en soutenance.

    Les boites precedentes avaient une largeur fixe (150px) alors que le
    texte (notamment les parametres de l'outil, ex. "robust_hu({'hu_min':
    -100, ...}") pouvait etre bien plus long, d'ou le debordement. Ici :
    label court dans la boite (le detail complet des parametres est deja
    affiche juste en dessous, section "Correction appliquee" -- pas besoin
    de le dupliquer), largeur de boite calculee a partir du texte reel, et
    boites dessinees en shapes (controle exact de taille/position) plutot
    qu'en annotations avec bordercolor implicite.
    """
    snr_before, snr_after = log.get("snr_before"), log.get("snr_after")
    quality_before = log.get("quality_before", "?")
    quality_after = log.get("quality_after", "?")
    strategy_full = log.get("strategy", "N/A")
    applied = bool(strategy_full) and strategy_full.lower() not in (
        "aucun_traitement_supplementaire", "none", "n/a")
    # Nom court de l'outil (avant la premiere parenthese) -- le reste des
    # parametres reste disponible au survol (hovertext) et dans la section
    # "Correction appliquee" juste en dessous du diagramme.
    strategy_short = strategy_full.split("(")[0].strip() if applied else strategy_full

    steps = [
        ("1", "Image chargee", None),
        ("2", "Qualite initiale",
         f"SNR = {snr_before:.2f} ({quality_before})" if snr_before is not None else "SNR = N/A"),
    ]
    if applied:
        steps.append(("3", "Correction appliquee", strategy_short))
    steps.append((str(len(steps) + 1), "Qualite finale",
                  f"SNR = {snr_after:.2f} ({quality_after})" if snr_after is not None else "SNR = N/A"))

    BOX_H = 0.74
    GAP = 0.55
    CHAR_W = 0.095  # largeur approx. par caractere, en unites d'axe
    MIN_W = 1.9

    widths = []
    for _, title, subtitle in steps:
        longest = max(len(title), len(subtitle or ""))
        widths.append(max(MIN_W, longest * CHAR_W))

    fig = go.Figure()
    x = 0.0
    centers = []
    for (num, title, subtitle), w in zip(steps, widths):
        is_first = num == steps[0][0]
        is_last = num == steps[-1][0]
        is_tool = title == "Correction appliquee"
        bg = "#1F3A5F" if is_first else ("#e6f3ec" if is_last else ("#fdf3d7" if is_tool else "#eef2f7"))
        border = "#1F3A5F" if is_first else ("#1f8a5c" if is_last else ("#c9941a" if is_tool else "#64748b"))
        fg = "white" if is_first else "#1e293b"
        cx = x + w / 2
        centers.append(cx)
        fig.add_shape(type="rect", x0=x, x1=x + w, y0=-BOX_H / 2, y1=BOX_H / 2,
                      line=dict(color=border, width=1.5), fillcolor=bg, layer="below")
        label = f"<b>{title}</b>" + (f"<br>{subtitle}" if subtitle else "")
        fig.add_annotation(x=cx, y=0, text=label, showarrow=False,
                            font=dict(color=fg, size=12), align="center",
                            hovertext=(strategy_full if is_tool else None))
        # Badge numerote au-dessus de la boite.
        fig.add_annotation(x=cx, y=BOX_H / 2 + 0.28, text=num, showarrow=False,
                            font=dict(color="#94a3b8", size=11))
        x += w + GAP

    for c_from, c_to in zip(centers[:-1], centers[1:]):
        fig.add_annotation(x=c_to, y=0, ax=c_from, ay=0, axref="x", ayref="y",
                            xref="x", yref="y", showarrow=True, arrowhead=2,
                            arrowsize=1.1, arrowwidth=1.6, arrowcolor="#94a3b8", text="")

    total_w = x - GAP
    fig.update_xaxes(visible=False, range=[-0.3, total_w + 0.3], fixedrange=True)
    fig.update_yaxes(visible=False, range=[-1.1, 1.1], fixedrange=True)
    fig.update_layout(height=190, margin=dict(l=10, r=10, t=30, b=10),
                       plot_bgcolor="white", paper_bgcolor="white", showlegend=False)
    return fig


# Recentre sur les 3 organes cibles du projet (rein, prostate, vessie) :
# le modele Phase 1 segmente 15
# organes, mais seuls ceux-ci sont cliniquement pertinents pour ce pipeline
# urologique. Les 11 autres classes existent toujours dans les masques NIfTI
# (rien n'est perdu), elles ne sont simplement plus proposees par defaut ici.
PHASE1_CLASS_NAMES = {
    2: "right_kidney", 3: "left_kidney", 14: "bladder", 15: "prostate_uterus",
}
ORGAN_LABELS_FR = {
    2: "Rein droit", 3: "Rein gauche", 14: "Vessie", 15: "Prostate",
}
# Couleurs a connotation medicale (plutot qu'une palette arc-en-ciel generique) --
# teintes inspirees des atlas d'imagerie : reins bruns-rouges (parenchyme vascularise),
# vessie jaune-or (urine), prostate bleu-violet (zone pelvienne).
ORGAN_COLORS = {
    2: "#b5651d", 3: "#d2884a", 14: "#e8c547", 15: "#7b6fd6",
}

def _organ_color(class_id: int) -> str:
    """Couleur a connotation medicale pour nos 4 organes cibles, repli sur la
    palette generique (_color_for) pour toute autre classe (mode avance)."""
    return ORGAN_COLORS.get(class_id, _color_for(class_id))


def _organ_label(class_id: int) -> str:
    return ORGAN_LABELS_FR.get(class_id, ALL_PHASE1_CLASS_NAMES.get(class_id, str(class_id)))


ALL_PHASE1_CLASS_NAMES = {
    1: "spleen", 2: "right_kidney", 3: "left_kidney", 4: "gallbladder",
    5: "esophagus", 6: "liver", 7: "stomach", 8: "aorta", 9: "postcava",
    10: "pancreas", 11: "right_adrenal_gland", 12: "left_adrenal_gland",
    13: "duodenum", 14: "bladder", 15: "prostate_uterus",
}

APP_NAME = "UroVision AI"

st.set_page_config(page_title=f"{APP_NAME} -- Dossier patient", layout="wide",
                    page_icon="\U0001FA7A")


@st.cache_data(show_spinner="Chargement des volumes...")
def load_case(mask_path: str, image_path: str | None, gt_path: str | None = None):
    mask_nii = nib.load(mask_path)
    mask = np.asarray(mask_nii.dataobj).astype(np.int16)
    image = None
    if image_path and Path(image_path).is_file():
        image = np.asarray(nib.load(image_path).dataobj).astype(np.float64)
    gt = None
    if gt_path and Path(gt_path).is_file():
        gt = np.asarray(nib.load(gt_path).dataobj).astype(np.int16)
    return mask, mask_nii.affine, image, gt


@st.cache_data(show_spinner=False)
def load_phase2_mask(phase2_mask_path: str | None):
    """Masque Phase 2 (rein+tumeur, classes 1/2) optionnel -- None si l'analyse
    tumorale n'a pas ete demandee pour ce patient (voir case["phase2_mask"])."""
    if not phase2_mask_path:
        return None
    nii = nib.load(phase2_mask_path)
    return np.asarray(nii.dataobj).astype(np.int16)


# nnU-Net ajoute un suffixe de canal ("_0000") aux fichiers d'imagesTr -- le
# patient_id derive par pipeline_main.py (input_path.stem) le contient encore
# si le scan source venait directement d'un dossier imagesTr. On l'enleve pour
# retrouver le nom de base utilise par labelsTr/imagesTr.
def _strip_channel_suffix(patient_id: str) -> str:
    return patient_id[:-5] if patient_id.endswith("_0000") else patient_id


def _find_source_image(patient_id: str, mask_path: Path) -> Path | None:
    """Retrouve automatiquement le scan source d'un patient, par ordre de
    confiance, pour ne plus jamais avoir a coller un chemin a la
    main. 1) pipeline_summary.json (scan_source, fiable -- sauvegarde par
    run_pipeline()) ; 2) convention imagesTr/{id}_0000.nii.gz des deux
    datasets du projet ; 3) fichier voisin du masque."""
    summary_path = mask_path.parent / f"{patient_id}_pipeline_summary.json"
    if summary_path.is_file():
        try:
            scan_source = json.loads(summary_path.read_text(encoding="utf-8")).get("scan_source")
            if scan_source and Path(scan_source).is_file():
                return Path(scan_source)
        except Exception:
            pass
    base_id = _strip_channel_suffix(patient_id)
    for dataset_dir in (REPO_ROOT / "nnUNet_raw").glob("Dataset*"):
        candidate = dataset_dir / "imagesTr" / f"{base_id}_0000.nii.gz"
        if candidate.is_file():
            return candidate
    for candidate_name in (f"{patient_id}_image.nii.gz", f"{patient_id}.nii.gz"):
        candidate = mask_path.parent / candidate_name
        if candidate.is_file():
            return candidate
    return None


def _find_ground_truth(patient_id: str) -> Path | None:
    """Retrouve la verite terrain (labelsTr) du patient si ce cas fait partie
    des jeux d'entrainement du projet -- active la comparaison prediction/GT
    (guide, Etape 6, point 2). None si le patient n'est pas un cas connu
    (scan reellement nouveau, traite via "Lancer le pipeline") -- pas de GT
    disponible dans ce cas, ce qui est normal et attendu."""
    base_id = _strip_channel_suffix(patient_id)
    for dataset_dir in (REPO_ROOT / "nnUNet_raw").glob("Dataset*"):
        candidate = dataset_dir / "labelsTr" / f"{base_id}.nii.gz"
        if candidate.is_file():
            return candidate
    return None


def find_cases(root: Path) -> dict[str, dict]:
    """Cherche recursivement des sorties de pipeline_main.py (triplet
    masque+CSV+log) sous root. Retourne {patient_id: {mask, csv, log, image,
    gt}} -- image/gt sont auto-detectes (voir _find_source_image/
    _find_ground_truth), plus besoin de les saisir a la main."""
    cases = {}
    for mask_path in root.rglob("*_mask.nii.gz"):
        # Exclut les masques Phase 2 (xxx_phase2_mask.nii.gz) du glob principal --
        # "*_mask.nii.gz" les matcherait aussi, creant un faux "patient" en double
        # (voir detection phase2_mask ci-dessous, rattachee au vrai patient).
        if mask_path.name.endswith("_phase2_mask.nii.gz"):
            continue
        patient_id = mask_path.name.replace("_mask.nii.gz", "")
        csv_path = mask_path.parent / f"{patient_id}_descripteurs.csv"
        log_path = mask_path.parent / "agent_logs" / f"{patient_id}.json"
        phase2_mask_path = mask_path.parent / f"{patient_id}_phase2_mask.nii.gz"
        cases[patient_id] = {
            "mask": mask_path,
            "phase2_mask": phase2_mask_path if phase2_mask_path.is_file() else None,
            "csv": csv_path if csv_path.is_file() else None,
            "log": log_path if log_path.is_file() else None,
            "image": _find_source_image(patient_id, mask_path),
            "gt": _find_ground_truth(patient_id),
        }
    return cases


# ------------------------------------------------------------------
# En-tete / identite visuelle (point 2 -- nom + logo du dashboard)
# ------------------------------------------------------------------
st.markdown(
    f"""
    <div style="display:flex;align-items:center;gap:14px;padding:4px 0 2px 0;">
        <div style="font-size:42px;line-height:1;">\U0001FA7A</div>
        <div>
            <div style="font-size:30px;font-weight:800;color:#1F3A5F;letter-spacing:-0.5px;">
                {APP_NAME}
            </div>
            <div style="font-size:14px;color:#64748b;margin-top:-4px;">
                Aide a la lecture par IA -- segmentation renale, prostatique et vesicale
            </div>
        </div>
    </div>
    <hr style="margin:8px 0 18px 0;border:none;border-top:1px solid #e2e8f0;">
    """,
    unsafe_allow_html=True,
)
st.caption(
    "Outil de recherche : segmentation automatique + mesures anatomiques pour le rein, "
    "la prostate et la vessie. Ne remplace pas l'interpretation d'un radiologue.")

with st.sidebar:
    st.markdown(f"### \U0001FA7A {APP_NAME}")
    st.header("Dossier patient")
    # Parametres techniques regroupes dans UN SEUL expander (point 5 : pas de
    # "cuisine interne" visible par defaut, modifiable seulement en mode avance).
    manual_image = ""
    with st.expander("Parametres avances"):
        search_root = st.text_input("Dossier de recherche des cas traites",
                                     value=str(REPO_ROOT / "scratchpad"))
        manual_image = st.text_input("Chemin manuel de l'image (si besoin)", value="")
    cases = find_cases(Path(search_root)) if Path(search_root).is_dir() else {}
    patient_id = None
    case = None
    if not cases:
        st.info("Aucun patient traite pour le moment -- utilisez l'onglet "
                "\"Nouveau scan\" pour en analyser un.")
    else:
        # Filtre par prefixe -- evite de faire defiler une longue liste quand
        # plusieurs jeux de donnees (AMOS/FLARE/KiTS) sont melanges.
        prefixes = sorted({pid.split("_")[0] for pid in cases})
        prefix_choice = (st.selectbox("Jeu de donnees", ["Tous"] + prefixes)
                         if len(prefixes) > 1 else "Tous")
        visible_ids = sorted(
            pid for pid in cases
            if prefix_choice == "Tous" or pid.startswith(prefix_choice)
        )
        patient_id = st.selectbox(f"Patients ({len(visible_ids)})", visible_ids)
        case = cases[patient_id]
        if case["image"] is None:
            st.caption("Image source introuvable automatiquement (vue 2D indisponible).")
        if case["gt"] is not None:
            st.caption("Reference experte disponible pour ce patient (comparaison activable en Coupes 2D).")

    st.header("Organes affiches")
    selected_classes = st.multiselect(
        "Selection",
        options=list(PHASE1_CLASS_NAMES.keys()),
        default=list(PHASE1_CLASS_NAMES.keys()),
        format_func=_organ_label,
    )

image_path_resolved = None
if case is not None:
    if manual_image:
        image_path_resolved = manual_image
    elif case["image"] is not None:
        image_path_resolved = str(case["image"])

mask, affine, image, gt_mask = (
    load_case(str(case["mask"]), image_path_resolved, str(case["gt"]) if case and case["gt"] else None)
    if case is not None else (None, None, None, None)
)
phase2_mask = load_phase2_mask(str(case["phase2_mask"])) if case is not None and case.get("phase2_mask") else None

tab_run, tab_3d, tab_2d, tab_desc, tab_agent, tab_report = st.tabs(
    ["\U0001F4C2 Nouveau scan", "\U0001F9CA Vue 3D", "\U0001FA7B Coupes 2D", "\U0001F4CA Mesures",
     "\U0001F916 Decision de l'IA", "\U0001F4CB Rapport patient"])

# ------------------------------------------------------------------
# Onglet "Nouveau scan" -- glisser-deposer un fichier, aucun chemin technique
# a connaitre (point 3 : faciliter la selection independamment du dossier
# projet, en vue d'un futur deploiement). Patient identifie par un nom
# significatif plutot qu'un identifiant technique (point 4).
# ------------------------------------------------------------------
with tab_run:
    st.subheader("Analyser un nouveau scanner ou IRM")
    st.caption("Deposez un fichier image (.nii ou .nii.gz) -- l'analyse combine "
               "detection automatique de la qualite d'image, correction adaptative "
               "si necessaire, puis segmentation des organes cibles.")

    gpu_used = gpu_memory_used_mib()
    gpu_busy = gpu_used is not None and gpu_used > GPU_BUSY_THRESHOLD_MIB
    # Pas de cadre rouge technique (point 6) -- message neutre, sans jargon VRAM/CUDA.
    override = True
    if gpu_busy:
        st.warning("Une autre analyse est deja en cours sur cette machine -- "
                   "veuillez patienter avant d'en lancer une nouvelle.")
        override = st.checkbox("Lancer quand meme (peut ralentir ou interrompre l'analyse en cours)",
                                value=False)

    uploaded = st.file_uploader(
        "Glissez-deposez le fichier ici, ou cliquez pour parcourir",
        type=["nii", "gz"],
        help="Formats acceptes : .nii, .nii.gz",
    )
    col_id, col_organ = st.columns(2)
    with col_id:
        patient_label = st.text_input(
            "Identifiant patient (optionnel)",
            value="", placeholder="ex. Dupont_J_2026-11-27",
            help="Sert a retrouver facilement ce dossier plus tard. Laisse vide : "
                 "un identifiant est genere automatiquement.")
    with col_organ:
        new_organ = st.selectbox("Organe cible", ["rein", "prostate", "vessie"])
    new_modality = st.radio("Type d'examen", ["Scanner (CT)", "IRM"], horizontal=True)
    new_modality_code = "CT" if new_modality.startswith("Scanner") else "IRM"

    phase2_tumor = False
    if new_organ == "rein":
        phase2_tumor = st.checkbox(
            "Analyser aussi la tumeur renale (Phase 2) -- double le temps d'inference",
            value=False,
            help="Lance un second modele specialise (rein+tumeur) en plus de la "
                 "segmentation standard -- ratio tumeur/rein, localisation, distance "
                 "au bord du rein, utile pour une decision chirurgicale.")

    with st.expander("Parametres avances"):
        new_output_dir = st.text_input("Dossier de sortie", value=str(REPO_ROOT / "scratchpad" / "dashboard_runs"))
        fast_mode = st.checkbox(
            "Mode rapide (resultat plus vite, precision legerement reduite)", value=True)

    if st.button("▶ Lancer l'analyse", type="primary", disabled=gpu_busy and not override):
        if uploaded is None:
            st.error("Deposez d'abord un fichier image.")
        else:
            import re
            import time as _time
            safe_label = re.sub(r"[^A-Za-z0-9_-]+", "_", patient_label.strip()) or None
            auto_id = safe_label or f"patient_{_time.strftime('%Y%m%d_%H%M%S')}"
            uploads_dir = Path(new_output_dir) / "uploads"
            uploads_dir.mkdir(parents=True, exist_ok=True)
            suffix = ".nii.gz" if uploaded.name.endswith(".nii.gz") else ".nii"
            input_path = uploads_dir / f"{auto_id}{suffix}"
            input_path.write_bytes(uploaded.getvalue())

            with st.spinner("Analyse en cours -- quelques minutes, merci de patienter "
                             "sans fermer cette page..."):
                try:
                    sys.path.insert(0, str(REPO_ROOT / "src"))
                    from pipeline_main import run_pipeline
                    summary = run_pipeline(input_path, new_modality_code, new_organ, Path(new_output_dir),
                                            fast=fast_mode, run_phase2_tumor=phase2_tumor)
                    st.success(f"Analyse terminee : {summary['patient_id']}")
                    with st.expander("Details techniques de l'execution"):
                        st.json(summary)
                    st.info("Selectionnez ce patient dans le menu de gauche (rechargez la "
                            "page si besoin) pour consulter les resultats.")
                except Exception as e:
                    st.error("L'analyse a echoue. Verifiez que le fichier est une image "
                             "medicale 3D valide (.nii/.nii.gz).")
                    with st.expander("Details de l'erreur (technique)"):
                        st.exception(e)

# ------------------------------------------------------------------
# Onglet 3D
# ------------------------------------------------------------------
with tab_3d:
    if case is None:
        st.info("Aucun patient selectionne -- commencez par l'onglet \"Nouveau scan\" "
                "ou choisissez un patient deja analyse dans le menu de gauche.")
    elif not selected_classes:
        st.info("Selectionnez au moins un organe dans la barre laterale.")
    else:
        fig = go.Figure()
        for i, c in enumerate(selected_classes):
            verts, faces = extract_mesh(mask, c, affine, downsample=2)
            if verts is None:
                continue
            fig.add_trace(go.Mesh3d(
                x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                color=_organ_color(c), opacity=0.92, name=_organ_label(c),
                showlegend=True, flatshading=True,
                # Couleurs plates (un ombrage directionnel donne un aspect
                # brillant/plastique) -- ambient=1 desactive de fait tout effet
                # de lumiere directionnelle, la couleur affichee reste celle de
                # `color` quel que soit l'angle.
                lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0),
            ))
        if phase2_mask is not None:
            # Tumeur (classe 2 du masque Phase 2) -- rouge, couleur reservee
            # a cet usage (aucun des 15 organes Phase 1 ne l'utilise), pour
            # qu'elle ressorte clairement par-dessus le rein.
            verts_t, faces_t = extract_mesh(phase2_mask, 2, affine, downsample=2)
            if verts_t is not None:
                fig.add_trace(go.Mesh3d(
                    x=verts_t[:, 0], y=verts_t[:, 1], z=verts_t[:, 2],
                    i=faces_t[:, 0], j=faces_t[:, 1], k=faces_t[:, 2],
                    color="#d62728", opacity=0.95, name="Tumeur (Phase 2)",
                    showlegend=True, flatshading=True,
                    lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0),
                ))
        fig.update_layout(
            scene=dict(xaxis_title="X (mm)", yaxis_title="Y (mm)", zaxis_title="Z (mm)",
                       aspectmode="data", bgcolor="#f8fafc"),
            height=700, margin=dict(l=0, r=0, t=30, b=0),
            legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.85)"),
            paper_bgcolor="#f8fafc",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Rendu 3D de(s) organe(s) selectionne(s) -- cliquer-glisser pour "
                   "tourner, molette pour zoomer.")

# ------------------------------------------------------------------
# Onglet 2D
# ------------------------------------------------------------------
with tab_2d:
    if image is None:
        st.info("Image source introuvable automatiquement pour ce patient -- "
                 "renseignez son chemin dans \"Parametres avances\" (barre "
                 "laterale) pour afficher les coupes avec overlay.")
    else:
        spacing = np.array([np.linalg.norm(affine[:3, i]) for i in range(3)])
        axis_label = st.radio("Axe de coupe", ["Axiale (Z)", "Coronale (Y)", "Sagittale (X)"],
                               horizontal=True)
        axis_idx = {"Axiale (Z)": 2, "Coronale (Y)": 1, "Sagittale (X)": 0}[axis_label]
        max_idx = image.shape[axis_idx] - 1
        default_idx = max_idx // 2
        for c in selected_classes:
            coords = np.argwhere(mask == c)
            if coords.size:
                default_idx = int(coords[:, axis_idx].mean())
                break
        slice_idx = st.slider("Position de la coupe", 0, max_idx, default_idx)

        col_win1, col_mode, col_gt = st.columns(3)
        with col_win1:
            lo_pct, hi_pct = st.slider(
                "Fenetrage (percentiles de contraste)", 0, 100, (1, 99),
                help="Equivalent d'un reglage fenetre/niveau -- diminuer l'ecart "
                     "augmente le contraste local.")
        with col_mode:
            overlay_mode = st.radio("Overlay", ["Remplissage", "Contour"], horizontal=True,
                                      help="Contour = seulement les bords de chaque organe, "
                                           "plus facile pour juger la justesse du contourage.")
        with col_gt:
            compare_gt = st.checkbox(
                "Comparer a la verite terrain", value=False, disabled=gt_mask is None,
                help="Vert = accord prediction/verite terrain, rouge = erreur "
                     "(guide, Etape 6). Disponible uniquement pour les cas issus "
                     "des jeux d'entrainement (verite terrain connue).")

        def get_slice(vol, axis, idx):
            if axis == 0:
                return vol[idx, :, :]
            if axis == 1:
                return vol[:, idx, :]
            return vol[:, :, idx]

        if compare_gt and gt_mask is not None and selected_classes:
            pred_full = np.isin(mask, selected_classes)
            gt_full = np.isin(gt_mask, selected_classes)
            inter = int((pred_full & gt_full).sum())
            denom = int(pred_full.sum() + gt_full.sum())
            dice_global = (2 * inter / denom) if denom > 0 else float("nan")
            st.metric("Dice (organes selectionnes, volume entier)", f"{dice_global:.3f}")

        img_slice = get_slice(image, axis_idx, slice_idx)
        mask_slice = get_slice(mask, axis_idx, slice_idx)
        lo, hi = np.percentile(image, [lo_pct, hi_pct])
        img_norm = np.clip((img_slice - lo) / max(hi - lo, 1e-6), 0, 1)

        other_axes = [a for a in range(3) if a != axis_idx]
        aspect = spacing[other_axes[1]] / spacing[other_axes[0]]

        fig2d = go.Figure()
        fig2d.add_trace(go.Heatmap(z=img_norm.T, colorscale="gray", showscale=False))

        if compare_gt and gt_mask is not None and selected_classes:
            # Comparaison prediction/verite terrain (guide, Etape 6, point 2) --
            # union des organes selectionnes : vert = accord, rouge = erreur
            # (FP ou FN). Volontairement binaire (pas par organe) pour rester
            # lisible -- c'est la lecture demandee par le guide.
            gt_slice = get_slice(gt_mask, axis_idx, slice_idx)
            pred_bin = np.isin(mask_slice, selected_classes)
            gt_bin = np.isin(gt_slice, selected_classes)
            agree = np.where((pred_bin & gt_bin).T, 1.0, np.nan)
            error = np.where((pred_bin ^ gt_bin).T, 1.0, np.nan)
            fig2d.add_trace(go.Heatmap(z=agree, showscale=False, opacity=0.5,
                                        colorscale=[[0, "#22c55e"], [1, "#22c55e"]], name="Accord"))
            fig2d.add_trace(go.Heatmap(z=error, showscale=False, opacity=0.6,
                                        colorscale=[[0, "#ef4444"], [1, "#ef4444"]], name="Erreur"))
        else:
            for c in selected_classes:
                organ_mask = (mask_slice == c)
                if overlay_mode == "Contour":
                    from scipy import ndimage as _ndi
                    eroded = _ndi.binary_erosion(organ_mask, iterations=1)
                    organ_mask = organ_mask & ~eroded
                layer = np.where(organ_mask.T, 1.0, np.nan)
                fig2d.add_trace(go.Heatmap(z=layer, showscale=False,
                                            opacity=0.95 if overlay_mode == "Contour" else 0.55,
                                            colorscale=[[0, _organ_color(c)], [1, _organ_color(c)]],
                                            name=_organ_label(c)))
            if phase2_mask is not None:
                tumor_slice = get_slice(phase2_mask, axis_idx, slice_idx)
                tumor_mask_2d = (tumor_slice == 2)
                if overlay_mode == "Contour":
                    from scipy import ndimage as _ndi
                    eroded_t = _ndi.binary_erosion(tumor_mask_2d, iterations=1)
                    tumor_mask_2d = tumor_mask_2d & ~eroded_t
                tumor_layer = np.where(tumor_mask_2d.T, 1.0, np.nan)
                fig2d.add_trace(go.Heatmap(z=tumor_layer, showscale=False,
                                            opacity=0.95 if overlay_mode == "Contour" else 0.6,
                                            colorscale=[[0, "#d62728"], [1, "#d62728"]],
                                            name="Tumeur (Phase 2)"))
        fig2d.update_layout(height=650, margin=dict(l=0, r=0, t=10, b=0),
                             yaxis=dict(scaleanchor="x", scaleratio=aspect, autorange="reversed"),
                             xaxis=dict(visible=False), showlegend=False)
        fig2d.update_yaxes(visible=False)
        st.plotly_chart(fig2d, use_container_width=True)

        if compare_gt and gt_mask is not None:
            st.markdown(
                '<span style="display:inline-block;width:12px;height:12px;'
                'background:#22c55e;border-radius:2px;margin-right:4px;"></span>Accord '
                '&nbsp;&nbsp; <span style="display:inline-block;width:12px;height:12px;'
                'background:#ef4444;border-radius:2px;margin-right:4px;"></span>Erreur '
                '(faux positif ou faux negatif)', unsafe_allow_html=True)
        elif selected_classes or phase2_mask is not None:
            legend_items = [
                f'<span style="display:inline-block;width:12px;height:12px;'
                f'background:{_organ_color(c)};border-radius:2px;margin-right:4px;"></span>'
                f'{_organ_label(c)}'
                for c in selected_classes
            ]
            if phase2_mask is not None:
                legend_items.append(
                    '<span style="display:inline-block;width:12px;height:12px;'
                    'background:#d62728;border-radius:2px;margin-right:4px;"></span>Tumeur (Phase 2)')
            st.markdown(" &nbsp;&nbsp; ".join(legend_items), unsafe_allow_html=True)

# ------------------------------------------------------------------
# Onglet descripteurs
# ------------------------------------------------------------------
with tab_desc:
    if case is None:
        st.info("Aucun patient selectionne.")
    elif case["csv"] is None:
        st.info("Pas de mesures disponibles pour ce patient.")
    else:
        features = pd.read_csv(case["csv"]).iloc[0].to_dict()
        # Recentre sur les organes cibles (point 7/11) -- volumes affiches
        # uniquement pour rein/prostate/vessie, avec libelles francais.
        target_cols = {"right_kidney_volume_ml": "Rein droit", "left_kidney_volume_ml": "Rein gauche",
                       "bladder_volume_ml": "Vessie", "prostate_uterus_volume_ml": "Prostate"}
        rows = [{"organe": label, "volume_mL": float(features[col])}
                for col, label in target_cols.items()
                if features.get(col) is not None and float(features[col]) > 0]
        st.subheader("Volumes mesures (mL)")
        if rows:
            vol_df = pd.DataFrame(rows).sort_values("volume_mL", ascending=False)
            st.bar_chart(vol_df.set_index("organe"))
        else:
            st.info("Aucun des organes cibles n'a ete detecte pour ce patient.")

        tumor = interpret_kidney_tumor(features)
        if tumor:
            st.subheader("Analyse renale")
            c1, c2, c3 = st.columns(3)
            c1.metric("Ratio tumeur / rein", f"{tumor['ratio_tumeur_rein']:.2f}")
            c2.metric("Localisation", tumor.get("localisation") or "--")
            if tumor.get("distance_bord_mm") is not None:
                c3.metric("Distance au bord (mm)", f"{tumor['distance_bord_mm']:.1f}")
            st.caption(tumor["chirurgie_indicative"] +
                       (f" -- {tumor['type_tumeur']}" if tumor.get("type_tumeur") else ""))

        prostate = interpret_prostate(features)
        if prostate:
            st.subheader("Mesures prostatiques")
            c1, c2, c3 = st.columns(3)
            if prostate.get("longueur_mm") is not None:
                c1.metric("Longueur (mm)", f"{prostate['longueur_mm']:.1f}")
                c2.metric("Largeur (mm)", f"{prostate['largeur_mm']:.1f}")
                c3.metric("Hauteur (mm)", f"{prostate['hauteur_mm']:.1f}")
            st.metric("Volume (cm3)", f"{prostate['volume_ellipsoide_cm3']:.1f}")
            if prostate.get("psa_density") is not None:
                st.metric("PSA density (ng/mL/cm3)", f"{prostate['psa_density']:.3f}",
                          delta="a verifier (> 0.15)" if prostate["psa_statut"] == "a_verifier" else "normal",
                          delta_color="inverse" if prostate["psa_statut"] == "a_verifier" else "normal")

        with st.expander("Toutes les mesures (detail technique)"):
            st.dataframe(pd.DataFrame([features]).T.rename(columns={0: "valeur"}).astype(str),
                         use_container_width=True)

# ------------------------------------------------------------------
# Onglet agent
# ------------------------------------------------------------------
with tab_agent:
    if case is None:
        st.info("Aucun patient selectionne.")
    elif case["log"] is None:
        st.info("Pas de decision enregistree pour ce patient.")
    else:
        log = json.loads(case["log"].read_text(encoding="utf-8"))
        snr_before, snr_after = log.get("snr_before"), log.get("snr_after")
        improved = (snr_before is not None and snr_after is not None and snr_after >= snr_before)

        st.markdown(
            f"""<div style="background:#f0f9f4;border-left:4px solid #22c55e;
                 padding:12px 16px;border-radius:6px;font-size:15px;">
                 \U0001F916 <b>Resume</b> -- {agent_interpretation_text(log)}
                 </div>""",
            unsafe_allow_html=True)
        st.write("")

        st.subheader("Etapes de l'analyse")
        st.plotly_chart(build_decision_diagram(log), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Qualite du signal -- avant", f"{snr_before:.2f}" if snr_before is not None else "N/A")
        with col2:
            delta = None
            if snr_before is not None and snr_after is not None:
                delta = f"{snr_after - snr_before:+.2f}"
            st.metric("Qualite du signal -- apres", f"{snr_after:.2f}" if snr_after is not None else "N/A",
                      delta=delta, delta_color="normal" if improved else "off")

        strategy = log.get("strategy", "N/A")
        applied = bool(strategy) and strategy.lower() not in ("aucun_traitement_supplementaire", "none", "n/a")
        st.subheader("Correction appliquee")
        if applied:
            st.success(f"✓ {strategy}")
        else:
            st.info("Image jugee de bonne qualite d'emblee -- aucune correction necessaire.")

        if log.get("artifacts_detected"):
            st.subheader("Points d'attention detectes")
            for a in log["artifacts_detected"]:
                st.warning(f"⚠️ {a}")

        with st.expander("Raisonnement detaille de l'IA"):
            if log.get("llm_decision_text"):
                st.write(log["llm_decision_text"])
            else:
                st.caption("Non disponible.")
        with st.expander("Journal technique complet (tracabilite)"):
            st.json(log)

# ------------------------------------------------------------------
# Onglet rapport patient : interpretation indicative des
# descripteurs + export PDF, pour faciliter la lecture par un medecin -- voir
# clinical_report.py pour les sources des plages de reference utilisees).
# ------------------------------------------------------------------
with tab_report:
    if case is None:
        st.info("Aucun patient selectionne.")
    elif case["csv"] is None:
        st.info("Pas de mesures disponibles pour ce patient -- rapport impossible.")
    else:
        st.markdown(
            """<div style="background:#fef3c7;border-left:4px solid #d97706;
                 padding:10px 14px;border-radius:6px;font-size:13.5px;color:#78350f;">
                 ⚠️ Document d'aide a la lecture issu d'un outil de recherche --
                 <b>ne constitue pas un diagnostic</b>. Les plages indicatives proviennent
                 de la litterature publiee, non ajustees a ce patient. Toute anomalie
                 doit etre confirmee par un radiologue sur les images sources.
                 </div>""",
            unsafe_allow_html=True)
        st.write("")

        features = pd.read_csv(case["csv"]).iloc[0].to_dict()
        interp_rows = interpret_descriptors(features)
        if interp_rows:
            STATUT_LABEL = {"normal": "Dans la plage habituelle", "a_verifier": "A verifier",
                            "sans_reference": "Pas de plage sourcee"}
            STATUT_ICON = {"normal": "\U0001F7E2", "a_verifier": "\U0001F7E0",
                           "sans_reference": "⚪"}
            disp_df = pd.DataFrame([
                {"Organe": r["organe"], "Volume (mL)": f"{r['volume_mL']:.1f}",
                 "Plage indicative": r["plage"],
                 "Statut": f"{STATUT_ICON[r['statut']]} {STATUT_LABEL[r['statut']]}",
                 "Source": r["source"]}
                for r in interp_rows
            ])
            st.dataframe(disp_df, use_container_width=True, hide_index=True)
        else:
            st.info("Aucun descripteur de volume exploitable pour ce patient.")

        tumor = interpret_kidney_tumor(features)
        if tumor:
            st.subheader("Rein -- analyse tumorale")
            st.table(pd.DataFrame([
                {"Descripteur": "Ratio tumeur/rein", "Valeur": f"{tumor['ratio_tumeur_rein']:.2f}",
                 "Lecture indicative": tumor["chirurgie_indicative"]},
            ] + ([{"Descripteur": "Localisation (pole)", "Valeur": tumor["localisation"],
                   "Lecture indicative": "Influence la voie d'abord chirurgicale"}]
                 if tumor.get("localisation") else []) + ([
                {"Descripteur": "Distance tumeur-bord (mm)", "Valeur": f"{tumor['distance_bord_mm']:.1f}",
                 "Lecture indicative": tumor.get("type_tumeur") or "--"}]
                if tumor.get("distance_bord_mm") is not None else [])
            ).set_index("Descripteur"))

        prostate = interpret_prostate(features)
        if prostate:
            st.subheader("Prostate")
            rows_p = []
            if prostate.get("longueur_mm") is not None:
                rows_p += [
                    {"Descripteur": "Longueur cranio-caudale (mm)", "Valeur": f"{prostate['longueur_mm']:.1f}"},
                    {"Descripteur": "Largeur transverse (mm)", "Valeur": f"{prostate['largeur_mm']:.1f}"},
                    {"Descripteur": "Hauteur antero-posterieure (mm)", "Valeur": f"{prostate['hauteur_mm']:.1f}"},
                ]
            rows_p.append({"Descripteur": "Volume ellipsoide (cm3)",
                           "Valeur": f"{prostate['volume_ellipsoide_cm3']:.1f}"})
            if prostate.get("psa_density") is not None:
                suffix = "  (> 0.15 -- a verifier)" if prostate["psa_statut"] == "a_verifier" else ""
                rows_p.append({"Descripteur": "PSA density (ng/mL/cm3)",
                               "Valeur": f"{prostate['psa_density']:.3f}{suffix}"})
            st.table(pd.DataFrame(rows_p).set_index("Descripteur"))

        if features.get("bladder_volume_ml", 0) and float(features["bladder_volume_ml"]) > 0:
            st.subheader("Vessie")
            st.caption(
                "Volume disponible dans le tableau ci-dessus. L'epaisseur de la paroi "
                "vesicale n'est pas calculee par cet outil : les donnees d'entrainement "
                "annotent la vessie comme un organe plein (lumiere et paroi confondues), "
                "pas comme un anneau separe -- une mesure d'epaisseur a partir de cette "
                "annotation ne serait pas fiable. Choix assume, pas un oubli.")

        log = (json.loads(case["log"].read_text(encoding="utf-8")) if case["log"] else None)
        st.subheader("Decision de l'agent de pretraitement")
        st.write(agent_interpretation_text(log) if log else "Log de decision non disponible.")

        if st.button("Generer le rapport PDF", type="primary"):
            out_dir = REPO_ROOT / "scratchpad" / "dashboard_reports"
            out_dir.mkdir(parents=True, exist_ok=True)
            pdf_path = out_dir / f"{patient_id}_rapport.pdf"
            build_patient_report_pdf(pdf_path, patient_id, features, log)
            st.success(f"Rapport genere : {pdf_path}")
            with open(pdf_path, "rb") as f:
                st.download_button("Telecharger le PDF", f.read(),
                                    file_name=f"{patient_id}_rapport.pdf", mime="application/pdf")
