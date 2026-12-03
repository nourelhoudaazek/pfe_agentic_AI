"""
_dataset_utils.py
====================
Module partagé, unique source de vérité pour naviguer dans les 4 corpus.

Toute la logique ici a été VALIDÉE empiriquement pendant la phase
d'exploration (voir docs/Recapitulatif_Exploration_Datasets.docx) :
  - Les fragments Google Drive et leur imbrication
  - Les conventions de nommage réelles de chaque corpus
  - Les corrections apportées après les bugs découverts en cours de route

Ne pas dupliquer cette logique ailleurs -- tout script qui a besoin de
lister les fichiers d'un corpus doit importer ce module.
"""

import re
from pathlib import Path
from collections import defaultdict


# ============================================================
# Navigation générique dans les archives Google Drive fragmentées
# ============================================================

def find_all_fragments(root: Path, dataset_folder: str, archive_prefix: str, inner_path: list) -> list:
    """
    Descend dans root/dataset_folder/, trouve tous les fragments Drive
    (archive_prefix*), puis redescend jusqu'au vrai dossier de données
    dans chaque fragment.
    """
    base = root / dataset_folder
    if not base.exists():
        return []
    found = []
    for archive_folder in sorted(base.glob(f"{archive_prefix}*")):
        if not archive_folder.is_dir():
            continue
        target = archive_folder
        for part in inner_path:
            target = target / part
        if target.exists():
            found.append(target)
    return found


def descend_to_files(start: Path, extensions=(".nii", ".gz"), max_depth: int = 6) -> list:
    """
    Descend automatiquement à travers des dossiers imbriqués (y compris
    dupliqués, cf. BTCV) jusqu'à trouver de vrais fichiers.
    """
    current = start
    for _ in range(max_depth):
        try:
            items = list(current.iterdir())
        except (PermissionError, FileNotFoundError):
            return []
        files = [f for f in items if f.is_file() and any(f.name.endswith(ext) for ext in extensions)]
        if files:
            return sorted(files)
        subdirs = [d for d in items if d.is_dir()]
        if len(subdirs) == 1:
            current = subdirs[0]
            continue
        elif len(subdirs) > 1:
            all_files = []
            for sd in subdirs:
                all_files.extend(descend_to_files(sd, extensions, max_depth - 1))
            return sorted(all_files)
        else:
            return []
    return []


# ============================================================
# AMOS22 -- deux conventions de préfixe pour les labels (découvert §2.2)
# ============================================================

def list_amos_pairs(root: Path) -> list:
    """
    Retourne une liste de dicts {case_id, image_path, label_path} pour
    chaque paire complète trouvée dans AMOS22.

    Règle validée : images préfixées "imagesTr_" ; labels soit sans
    préfixe ("amos_XXXX.nii"), soit préfixés "labelsTr_".
    """
    fragments = find_all_fragments(root, "Amos22", "Amos22", ["Amos22", "amos22_Tr"])
    all_files = []
    for frag in fragments:
        all_files.extend(frag.glob("*.nii*"))

    images, labels = {}, {}
    for f in all_files:
        name = f.name
        resolved = _resolve_real_file(f)
        if resolved is None:
            continue
        if name.startswith("imagesTr_"):
            images[name[len("imagesTr_"):]] = resolved
        elif name.startswith("labelsTr_"):
            labels[name[len("labelsTr_"):]] = resolved
        elif name.startswith("amos_"):
            labels[name] = resolved

    pairs = []
    for cid in sorted(set(images) & set(labels)):
        pairs.append({"case_id": cid, "image_path": images[cid], "label_path": labels[cid]})
    return pairs


# ============================================================
# KiTS -- absence de lettre = label ; lettre = phase d'image (§3.1)
# ============================================================

def list_kits_patients(root: Path) -> list:
    """
    Retourne une liste de dicts {patient_id, label_path, image_paths,
    n_phases} pour chaque patient complet (label + au moins une phase).

    Règle validée : "KiTS-XXXXX.nii" (sans lettre) = masque ;
    "KiTS-XXXXXa.nii" etc. (avec lettre) = phase d'image.

    IMPORTANT : certains éléments sont des dossiers-enveloppes autour
    d'un fichier du même nom, D'AUTRES sont déjà des fichiers plats --
    de façon incohérente et sans lien avec la présence d'une lettre
    (vérifié par capture d'écran). On utilise _resolve_real_file pour
    gérer les deux cas uniformément, sans jamais ignorer silencieusement
    un fichier plat comme le faisait la version précédente.
    """
    fragments = find_all_fragments(root, "C4KC-KiTS", "C4KC-KiTS", ["C4KC-KiTS"])
    pattern = re.compile(r"^(KiTS-\d+)([a-z]?)\.nii$")

    groups = defaultdict(lambda: {"label": None, "images": []})
    for frag in fragments:
        for entry in frag.glob("*.nii"):
            m = pattern.match(entry.name)
            if not m:
                continue
            base_id, letter = m.groups()
            resolved = _resolve_real_file(entry)  # gère dossier-enveloppe OU fichier plat
            if resolved is None:
                continue
            if letter == "":
                groups[base_id]["label"] = resolved
            else:
                groups[base_id]["images"].append(resolved)

    patients = []
    for pid, g in sorted(groups.items()):
        if g["label"] is not None and g["images"]:
            patients.append({
                "patient_id": pid,
                "label_path": g["label"],
                "image_paths": g["images"],
                "n_phases": len(g["images"]),
            })
    return patients


def combine_kidney_channels(label_volume_4d):
    """
    Le masque KiTS (C4KC-KiTS) a 2 canaux sur le dernier axe.

    CORRECTION : une docstring anterieure supposait a tort qu'il
    s'agissait de "rein droit / rein gauche" -- jamais verifie empiriquement.
    Verification reelle (voxels non nuls, 3 cas KiTS-00000/00021/00024,
    recoupee avec la geometrie de la segmentation officielle KiTS19/TCIA
    pour ces memes patients) : canal 0 = REIN (les deux reins deja combines
    nativement dans le SEG DICOM source), canal 1 = TUMEUR (volume bien plus
    petit, verifie visuellement plausible sur CT -- voir
    memoire/journal_decisions_mois3/figures/verification_tumeur_visuelle.png).
    Combiner les deux par OU logique (ce que
    fait cette fonction) reste une option valide si on veut juste un masque
    "rein + tumeur confondus" generique (ex. Phase 1 multi-organes), mais
    PAS pour la Phase 2 (fine-tuning specialise) qui a besoin de distinguer
    les deux classes -- utiliser split_kidney_tumor_channels() pour cela.
    """
    import numpy as np
    if label_volume_4d.ndim != 4 or label_volume_4d.shape[-1] != 2:
        raise ValueError(f"Forme inattendue : {label_volume_4d.shape}, 2 canaux attendus sur le dernier axe")
    return np.logical_or(label_volume_4d[..., 0] > 0, label_volume_4d[..., 1] > 0).astype(np.uint8)


def split_kidney_tumor_channels(label_volume_4d):
    """
    Extrait les 2 classes reelles du masque KiTS (voir correction documentee
    dans combine_kidney_channels ci-dessus) : canal 0 = rein, canal 1 =
    tumeur. Retourne un masque multi-classe nnU-Net standard (0=fond,
    1=rein, 2=tumeur) -- la tumeur ecrase le rein en cas de chevauchement
    (un voxel tumeur est un voxel de tissu renal malade, pas du fond).
    """
    import numpy as np
    if label_volume_4d.ndim != 4 or label_volume_4d.shape[-1] != 2:
        raise ValueError(f"Forme inattendue : {label_volume_4d.shape}, 2 canaux attendus sur le dernier axe")
    kidney = label_volume_4d[..., 0] > 0
    tumor = label_volume_4d[..., 1] > 0
    out = np.zeros(label_volume_4d.shape[:-1], dtype=np.uint8)
    out[kidney] = 1
    out[tumor] = 2
    return out


# ============================================================
# FLARE22 -- correction de l'extraction d'ID (§4.1)
# ============================================================

def _flare_case_id(filename: str) -> str:
    """Retire le suffixe de canal SEULEMENT s'il y a un segment en trop."""
    stem = filename.split(".")[0]
    parts = stem.split("_")
    return "_".join(parts[:-1]) if len(parts) >= 4 else stem


def _resolve_real_file(path: Path) -> Path:
    """
    Certains éléments listés sont en réalité des DOSSIERS contenant un
    fichier unique du même nom (découvert d'abord sur KiTS, puis aussi
    sur les labels FLARE22 -- voir capture d'écran de vérification).
    Cette fonction redescend d'un niveau si nécessaire.
    """
    if path.is_dir():
        inner = path / path.name
        if inner.exists() and inner.is_file():
            return inner
        candidates = list(path.glob("*.nii*"))
        return candidates[0] if candidates else None
    return path


def list_flare_pairs(root: Path, check_content: bool = True) -> list:
    """
    Retourne une liste de dicts {case_id, image_path, label_path, valid}
    pour chaque paire FLARE22Train.

    Le champ "valid" est False si le fichier de label est réellement vide
    une fois résolu (voir _resolve_real_file) -- à ne pas confondre avec
    le cas, plus fréquent, où l'élément est un dossier-enveloppe autour
    d'un fichier bien rempli.
    """
    image_fragments = find_all_fragments(root, "Flare22Train", "FLARE22Train", ["FLARE22Train", "images"])
    label_fragments = find_all_fragments(root, "Flare22Train", "FLARE22Train", ["FLARE22Train", "labels"])

    raw_images = []
    for frag in image_fragments:
        raw_images.extend(frag.glob("*.nii*"))
    raw_labels = []
    for frag in label_fragments:
        raw_labels.extend(frag.glob("*.nii*"))

    images = {}
    for f in raw_images:
        resolved = _resolve_real_file(f)
        if resolved:
            images[_flare_case_id(f.name)] = resolved  # l'ID vient du nom d'origine (dossier ou fichier)

    labels = {}
    for f in raw_labels:
        resolved = _resolve_real_file(f)
        if resolved:
            labels[_flare_case_id(f.name)] = resolved

    pairs = []
    for cid in sorted(set(images) & set(labels)):
        label_path = labels[cid]
        valid = True
        if check_content:
            valid = label_path.stat().st_size > 0
        pairs.append({"case_id": cid, "image_path": images[cid], "label_path": label_path, "valid": valid})
    return pairs


# ============================================================
# BTCV -- descente auto-dupliquée + AVERTISSEMENT sur la correspondance
# ============================================================

def find_all_btcv_files(root: Path):
    """
    Recherche RÉCURSIVE de tous les fichiers BTCV (training_shard_*,
    validation_shard_*), n'importe où sous root/BTCV/, quelle que soit
    la profondeur d'imbrication -- plus robuste que de supposer une
    structure de fragments fixe.

    Pourquoi ce changement : decouvert sur donnees reelles qu'un meme
    nom de fichier (ex. training_shard_0_image_004.nii) peut exister a
    PLUSIEURS emplacements differents sur le disque (dans un fragment
    imbrique ET directement sous BTCV/), probablement a cause d'une
    synchronisation Google Drive qui a fusionne ou duplique des dossiers.
    L'ancienne approche (un seul chemin fixe par fragment) choisissait
    silencieusement un des deux fichiers, au risque d'associer une image
    et un label qui ne viennent pas du meme exemplaire.

    Un dossier-enveloppe autour d'un fichier du meme nom (comme pour
    KiTS/FLARE22) est traverse naturellement par la recursion : rglob()
    trouve a la fois le dossier (ignore via is_file()) et le vrai fichier
    a l'interieur (retenu), sans logique separee necessaire.

    Retourne (fichiers_uniques, doublons) :
      - fichiers_uniques : {nom_fichier: chemin} pour les noms sans ambiguite
        (ou dont les multiples exemplaires ont la meme taille -- tres
        probablement une vraie duplication du meme contenu)
      - doublons : {nom_fichier: [chemins]} pour les noms trouves a
        plusieurs emplacements avec des TAILLES DIFFERENTES -- signale
        explicitement, jamais choisi silencieusement.
    """
    base = root / "BTCV"
    if not base.exists():
        return {}, {}

    pattern = re.compile(r"^(training|validation)_shard_\d+_(image|label)_\d+\.nii$")
    found_by_name = defaultdict(list)

    for entry in base.rglob("*.nii"):
        if not entry.is_file():
            continue  # les dossiers-enveloppes portent le meme nom -- on ne garde que le vrai fichier
        if not pattern.match(entry.name):
            continue
        found_by_name[entry.name].append(entry)

    unique_files = {}
    duplicates = {}
    for name, paths in found_by_name.items():
        distinct = sorted(set(paths))
        if len(distinct) == 1:
            unique_files[name] = distinct[0]
            continue
        sizes = {p.stat().st_size for p in distinct}
        if len(sizes) == 1:
            unique_files[name] = distinct[0]  # memes tailles -- probable duplication du meme contenu
        else:
            duplicates[name] = distinct  # tailles differentes -- vrai conflit a signaler

    return unique_files, duplicates


def find_btcv_duplicates(root: Path) -> dict:
    """
    Retourne les noms de fichiers BTCV trouves a plusieurs emplacements
    AVEC DES TAILLES DIFFERENTES -- a signaler explicitement a
    l'utilisateur, jamais a choisir silencieusement lequel garder.
    """
    _, duplicates = find_all_btcv_files(root)
    return {name: [str(p) for p in paths] for name, paths in duplicates.items()}


def list_btcv_pairs(root: Path) -> list:
    """
    Retourne une liste de dicts {case_id, image_path, label_path}.

    ATTENTION -- correspondance NON formellement vérifiée : le numéro de
    fichier ("shard_S_image_N" / "shard_S_label_N") pourrait être un
    simple compteur interne à chaque type plutôt qu'un identifiant de
    patient partagé. À vérifier visuellement (3D Slicer) avant tout usage
    en entraînement. Chaque entrée porte un champ "pairing_verified": False
    pour tracer cette réserve dans le manifeste.

    Voir aussi find_btcv_duplicates() : si des fichiers de meme nom mais
    de tailles differentes existent, ils sont EXCLUS d'ici (ni image ni
    label) plutot que de risquer un mauvais appariement silencieux --
    verifie find_btcv_duplicates() separement pour les recuperer a la main.
    """
    unique_files, _ = find_all_btcv_files(root)

    def shard_key(name: str) -> str:
        # "training_shard_0_image_006.nii" -> "training_shard_0_006"
        return re.sub(r"_(image|label)_", "_", name.split(".")[0])

    images = {shard_key(name): path for name, path in unique_files.items() if "_image_" in name}
    labels = {shard_key(name): path for name, path in unique_files.items() if "_label_" in name}

    pairs = []
    for key in sorted(set(images) & set(labels)):
        pairs.append({
            "case_id": key, "image_path": images[key], "label_path": labels[key],
            "pairing_verified": False,
        })
    return pairs


def round_btcv_label(label_volume):
    """
    Corrige le facteur d'échelle x16 découvert sur les labels BTCV
    (voir §5.3-5.4). Absorbe le bruit d'interpolation (valeurs 63/65
    autour de la vraie classe 64).
    """
    import numpy as np
    return np.round(label_volume / 16.0).astype(np.uint8)