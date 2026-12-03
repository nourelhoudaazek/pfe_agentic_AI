"""
visualize_patient.py
=====================
Visualisations 3D (surface meshes) et 2D (overlays) par patient -- guide,
Mois 5, S19 ("Visualisations 3D (surface meshes) et 2D (overlays)").

Deux sorties independantes, reutilisables separement :

1. Overlays 2D (plot_2d_overlay) : 3 coupes (axiale, coronale, sagittale,
   passant par le centroide de la premiere classe non vide pour centrer la
   vue sur l'anatomie segmentee plutot que sur le centre geometrique du
   volume) avec le masque colore en transparence sur l'image CT/IRM en
   niveaux de gris. Une figure matplotlib standard, aucune dependance
   nouvelle.

2. Meshes 3D (extract_mesh / plot_3d_meshes / save_mesh_obj) : surface de
   chaque organe extraite par Marching Cubes (skimage.measure.marching_cubes,
   deja une dependance du projet) en coordonnees PHYSIQUES (mm, via
   l'affine NIfTI -- pas en coordonnees voxel brutes, pour que les
   proportions entre organes soient correctes). Rendu matplotlib 3D (figure
   statique pour le memoire) ET export .obj (format texte simple, lisible
   par 3D Slicer -- guide S13 : "Validation visuelle dans 3D Slicer").

Usage :
    from visualize_patient import plot_2d_overlay, plot_3d_meshes, save_mesh_obj

    python visualize_patient.py --image scan.nii.gz --mask masque.nii.gz \\
        --classes "2:rein_droit,3:rein_gauche,14:vessie,15:prostate" \\
        --output-dir figures_patient/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy import ndimage
from skimage import measure

# Palette fixe (distinguable, jusqu'a 15 classes -- assez pour Dataset001_MultiOrgan)
PALETTE = [
    "#e63946", "#2a9d8f", "#f4a261", "#264653", "#e76f51",
    "#8ecae6", "#ffb703", "#9b5de5", "#00b4d8", "#06d6a0",
    "#ef476f", "#118ab2", "#ffd166", "#073b4c", "#b5179e",
]


def _color_for(idx: int) -> str:
    return PALETTE[idx % len(PALETTE)]


def plot_2d_overlay(image: np.ndarray, mask: np.ndarray, class_ids: list[int],
                     class_names: dict[int, str] | None = None,
                     output_path: Path | None = None, alpha: float = 0.45,
                     affine: np.ndarray | None = None):
    """
    Figure a 3 coupes (axiale/coronale/sagittale) centrees sur le centroide
    de la premiere classe non vide de class_ids (ou le centre du volume si
    toutes vides), image en niveaux de gris + masque colore en transparence.

    affine : si fournie, corrige le rapport d'aspect de chaque coupe selon
    l'espacement physique reel des voxels (mm/axe) -- indispensable pour les
    volumes anisotropes (ex. 0.57mm en plan, 5mm entre coupes) : sans cette
    correction, les coupes sagittale/coronale apparaissent visuellement
    aplaties/etirees (demontre visuellement avant ce correctif), rendant
    l'anatomie difficile a interpreter.
    """
    class_names = class_names or {c: str(c) for c in class_ids}
    spacing = (np.array([np.linalg.norm(affine[:3, i]) for i in range(3)])
               if affine is not None else np.ones(3))

    center = np.array(image.shape) // 2
    for c in class_ids:
        coords = np.argwhere(mask == c)
        if coords.size:
            center = coords.mean(axis=0).astype(int)
            break

    # Fenetrage simple en niveaux de gris (percentiles 1-99, robuste aux outliers HU)
    lo, hi = np.percentile(image, [1, 99])
    img_norm = np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 7))
    # aspect imshow = (hauteur physique par pixel-ligne) / (largeur physique par pixel-colonne)
    slices = [
        (img_norm[center[0], :, :], mask[center[0], :, :], "Sagittale", spacing[2] / spacing[1]),
        (img_norm[:, center[1], :], mask[:, center[1], :], "Coronale", spacing[2] / spacing[0]),
        (img_norm[:, :, center[2]], mask[:, :, center[2]], "Axiale", spacing[1] / spacing[0]),
    ]
    for ax, (img_slice, mask_slice, title, aspect) in zip(axes, slices):
        ax.imshow(img_slice.T, cmap="gray", origin="lower", aspect=aspect)
        for i, c in enumerate(class_ids):
            binary = (mask_slice == c).T
            if not binary.any():
                continue
            overlay = np.zeros((*binary.shape, 4))
            overlay[binary] = (*_hex_to_rgb(_color_for(i)), alpha)
            ax.imshow(overlay, origin="lower", aspect=aspect)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    handles = [plt.Rectangle((0, 0), 1, 1, color=_color_for(i)) for i in range(len(class_ids))]
    labels = [class_names[c] for c in class_ids]
    fig.legend(handles, labels, loc="lower center", ncol=min(len(class_ids), 6), fontsize=8.5)
    fig.suptitle("Overlay segmentation (coupes centrees sur l'anatomie segmentee)", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def extract_mesh(mask: np.ndarray, class_id: int, affine: np.ndarray, downsample: int = 2):
    """
    Marching Cubes sur mask==class_id, sommets convertis en coordonnees
    PHYSIQUES (mm) via l'affine NIfTI. Retourne (vertices_mm, faces) ou
    (None, None) si la classe est absente ou trop petite pour Marching
    Cubes (besoin d'au moins quelques voxels contigus).

    downsample : facteur de sous-echantillonnage du masque binaire AVANT
    Marching Cubes (ordre 0, preserve la forme binaire -- pas d'interpolation
    floue). La complexite d'un maillage Marching Cubes croit avec le carre de
    la resolution ; sur un volume haute resolution (ex. 0.57mm en plan),
    1 (pas de reduction) produit des .obj de plusieurs Mo par organe (ex.
    foie ~12 Mo, verifie empiriquement) -- inutilement lourd pour une
    inspection visuelle (guide S13/S19). downsample=2 (defaut) reduit la
    taille de fichier d'environ 4x avec une perte de detail visuellement
    negligeable pour ce cas d'usage (compare visuellement avant adoption en
    defaut). L'affine est mise a l'echelle en consequence pour garder les
    coordonnees de sortie en mm physiques correctes.
    """
    binary = (mask == class_id).astype(np.uint8)
    if binary.sum() < 8:
        return None, None
    if downsample > 1:
        binary = ndimage.zoom(binary, 1.0 / downsample, order=0)
        if binary.sum() < 8:
            return None, None
        scaled_affine = affine.copy()
        scaled_affine[:3, :3] *= downsample
    else:
        scaled_affine = affine
    try:
        verts_vox, faces, _, _ = measure.marching_cubes(binary, level=0.5)
    except (RuntimeError, ValueError):
        return None, None
    verts_mm = nib.affines.apply_affine(scaled_affine, verts_vox)
    return verts_mm, faces


def save_mesh_obj(vertices: np.ndarray, faces: np.ndarray, path: Path):
    """Export .obj minimal (texte, compatible 3D Slicer / MeshLab / Blender)."""
    with open(path, "w", encoding="utf-8") as f:
        for v in vertices:
            f.write(f"v {v[0]:.3f} {v[1]:.3f} {v[2]:.3f}\n")
        for face in faces:
            f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")


def plot_3d_meshes(mask: np.ndarray, class_ids: list[int], affine: np.ndarray,
                    class_names: dict[int, str] | None = None,
                    output_path: Path | None = None, mesh_dir: Path | None = None,
                    downsample: int = 2):
    """
    Rendu matplotlib 3D de toutes les classes de class_ids (surfaces Marching
    Cubes superposees, couleur par organe). Si mesh_dir est fourni, exporte
    aussi chaque organe en .obj separe dans ce dossier (pour 3D Slicer).
    downsample : voir extract_mesh -- reduit la taille des .obj exportes.
    """
    class_names = class_names or {c: str(c) for c in class_ids}
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")

    handles, labels = [], []
    all_verts = []
    for i, c in enumerate(class_ids):
        verts, faces = extract_mesh(mask, c, affine, downsample=downsample)
        if verts is None:
            continue
        color = _color_for(i)
        mesh = Poly3DCollection(verts[faces], alpha=0.85, facecolor=color, edgecolor="none")
        ax.add_collection3d(mesh)
        all_verts.append(verts)
        handles.append(plt.Rectangle((0, 0), 1, 1, color=color))
        labels.append(class_names[c])

        if mesh_dir is not None:
            mesh_dir.mkdir(parents=True, exist_ok=True)
            save_mesh_obj(verts, faces, mesh_dir / f"{class_names[c]}.obj")

    if all_verts:
        stacked = np.concatenate(all_verts, axis=0)
        mins, maxs = stacked.min(axis=0), stacked.max(axis=0)
        ax.set_xlim(mins[0], maxs[0]); ax.set_ylim(mins[1], maxs[1]); ax.set_zlim(mins[2], maxs[2])

    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)"); ax.set_zlabel("Z (mm)")
    ax.legend(handles, labels, loc="upper left", fontsize=8.5, bbox_to_anchor=(1.02, 1.0))
    ax.set_title("Surfaces 3D (Marching Cubes)", fontsize=12)
    ax.view_init(elev=20, azim=-60)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=str, required=True, help="Volume NIfTI (CT/IRM brut)")
    parser.add_argument("--mask", type=str, required=True, help="Masque de segmentation NIfTI")
    parser.add_argument("--classes", type=str, required=True, help="ex: 2:rein_droit,3:rein_gauche")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--export-obj", action="store_true",
                         help="Exporte aussi chaque organe en .obj (3D Slicer)")
    parser.add_argument("--downsample", type=int, default=2,
                         help="Facteur de sous-echantillonnage avant Marching Cubes "
                              "(reduit la taille des .obj ~facteur^2, defaut 2). 1 = desactive.")
    args = parser.parse_args()

    class_ids, class_names = [], {}
    for item in args.classes.split(","):
        cid, name = item.split(":")
        class_ids.append(int(cid))
        class_names[int(cid)] = name

    image_nii = nib.load(args.image)
    mask_nii = nib.load(args.mask)
    image = np.asarray(image_nii.dataobj).astype(np.float64)
    mask = np.asarray(mask_nii.dataobj).astype(np.int16)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_2d_overlay(image, mask, class_ids, class_names, output_dir / "overlay_2d.png",
                     affine=mask_nii.affine)
    print(f"Overlay 2D -> {output_dir / 'overlay_2d.png'}")

    mesh_dir = (output_dir / "meshes_obj") if args.export_obj else None
    plot_3d_meshes(mask, class_ids, mask_nii.affine, class_names,
                    output_dir / "mesh_3d.png", mesh_dir=mesh_dir, downsample=args.downsample)
    print(f"Mesh 3D -> {output_dir / 'mesh_3d.png'}")
    if mesh_dir:
        print(f".obj par organe -> {mesh_dir}/")


if __name__ == "__main__":
    main()
