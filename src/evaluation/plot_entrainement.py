"""
plot_entrainement.py
=====================
Genere les figures de suivi d'entrainement (nnU-Net Phase 1 + SwinUNETR) a
partir des logs reels deja produits -- rien n'est simule ni extrapole.

Sources :
  - nnU-Net : tous les fichiers training_log_*.txt du fold 0 (plusieurs a
    cause des reprises -- Decisions 15/17-22/25), parses directement.
  - SwinUNETR : aucun fichier de log par epoque n'existe (le script
    d'entrainement n'ecrit que sur stdout, non capture) -- les points
    utilises sont ceux mesures et documentes dans le journal de decisions
    (Decision 19 : epoques 50-100 completees avec succes). Valeurs reprises
    telles quelles, pas de point invente entre deux mesures.

A relancer tel quel une fois l'entrainement nnU-Net termine (ou a une
epoque ulterieure) pour mettre a jour les figures avec les derniers logs.

Usage :
    python plot_entrainement.py
"""

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
NNUNET_FOLD0_DIR = (PROJECT_ROOT / "nnUNet_results" / "Dataset001_MultiOrgan"
                    / "nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres" / "fold_0")
OUT_DIR = PROJECT_ROOT / "results" / "figures"

# -- Palette (dataviz skill -- references/palette.md, slots 1/2/3, mode clair) --
BLEU = "#2a78d6"      # slot 1 -- nnU-Net
ORANGE = "#eb6834"    # slot 2 -- SwinUNETR / val_loss
AQUA = "#1baf7a"       # slot 3 -- train_loss
ENCRE_PRIMAIRE = "#0b0b0b"
ENCRE_SECONDAIRE = "#52514e"
ENCRE_MUTED = "#898781"
GRILLE = "#e1e0d9"
AXE = "#c3c2b7"
SURFACE = "#fcfcfb"

CIBLE_GUIDE_DICE = 0.85  # guide, Section 3.3.1 -- cible indicative nnU-Net

# Mapping classe -> organe (dataset.json de Dataset001_MultiOrgan, labels 1..15 ;
# le tableau "Pseudo dice" de nnU-Net est dans cet ordre, background exclu)
ORGANES = [
    "Rate", "Rein droit", "Rein gauche", "Vesicule biliaire", "Oesophage",
    "Foie", "Estomac", "Aorte", "Veine cave", "Pancreas",
    "Surrenale droite", "Surrenale gauche", "Duodenum", "Vessie",
    "Prostate / uterus",
]

# SwinUNETR -- Dice de validation mesures et documentes (journal_decisions_mois3,
# Decision 19). Pas de fichier log par epoque disponible pour ce modele.
SWINUNETR_DICE = {
    50: 0.0661, 55: 0.0932, 60: 0.0944, 65: 0.1016, 70: 0.1091,
    75: 0.1461, 80: 0.1288, 85: 0.1361, 90: 0.1530, 95: 0.1752, 100: 0.1903,
}


def parle_nnunet_logs(fold0_dir: Path):
    """Parse tous les training_log_*.txt (ordre chronologique) et renvoie
    3 dicts indexes par numero d'epoque : ema_dice, train_loss, val_loss,
    et un dict epoque -> liste de 15 pseudo-dice par organe."""
    log_files = sorted(fold0_dir.glob("training_log_*.txt"))
    if not log_files:
        raise FileNotFoundError(f"Aucun training_log_*.txt trouve dans {fold0_dir}")

    ema_dice, train_loss, val_loss, pseudo_par_organe = {}, {}, {}, {}
    epoque_courante = None
    for log_file in log_files:
        texte = log_file.read_text(encoding="utf-8", errors="replace")
        for ligne in texte.splitlines():
            m_epoque = re.search(r"\bEpoch (\d+)\s*$", ligne)
            if m_epoque:
                epoque_courante = int(m_epoque.group(1))
                continue
            if epoque_courante is None:
                continue
            m_train = re.search(r"train_loss ([\-0-9.]+)", ligne)
            if m_train:
                train_loss[epoque_courante] = float(m_train.group(1))
            m_val = re.search(r"val_loss ([\-0-9.]+)", ligne)
            if m_val:
                val_loss[epoque_courante] = float(m_val.group(1))
            m_pseudo = re.search(r"Pseudo dice \[(.+)\]", ligne)
            if m_pseudo:
                valeurs = [float(x) for x in re.findall(r"np\.float32\(([\-0-9.]+)\)", m_pseudo.group(1))]
                pseudo_par_organe[epoque_courante] = valeurs
            m_ema = re.search(r"New best EMA pseudo Dice: ([0-9.]+)", ligne)
            if m_ema:
                ema_dice[epoque_courante] = float(m_ema.group(1))
    return ema_dice, train_loss, val_loss, pseudo_par_organe


def fig_courbes_dice(ema_dice: dict, out_path: Path):
    epoques_nnunet = sorted(ema_dice)
    derniere_epoque = epoques_nnunet[-1]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.plot(epoques_nnunet, [ema_dice[e] for e in epoques_nnunet],
             color=BLEU, linewidth=2, label="nnU-Net (Phase 1, EMA pseudo-Dice)", zorder=3)
    ax.plot(derniere_epoque, ema_dice[derniere_epoque], "o", color=BLEU,
             markersize=7, zorder=4)
    ax.annotate(f"ep.{derniere_epoque} -- en cours\n{ema_dice[derniere_epoque]:.3f}",
                (derniere_epoque, ema_dice[derniere_epoque]), textcoords="offset points",
                xytext=(8, -18), fontsize=8.5, color=ENCRE_SECONDAIRE)

    epoques_swin = sorted(SWINUNETR_DICE)
    ax.plot(epoques_swin, [SWINUNETR_DICE[e] for e in epoques_swin],
             color=ORANGE, linewidth=2, label="SwinUNETR (100/100 epoques, termine)", zorder=3)
    ax.plot(epoques_swin[-1], SWINUNETR_DICE[epoques_swin[-1]], "s", color=ORANGE,
            markersize=7, zorder=4)
    ax.annotate(f"ep.100 -- final\n{SWINUNETR_DICE[100]:.3f}",
                (epoques_swin[-1], SWINUNETR_DICE[epoques_swin[-1]]), textcoords="offset points",
                xytext=(-70, 10), fontsize=8.5, color=ENCRE_SECONDAIRE)

    ax.axhline(CIBLE_GUIDE_DICE, color=ENCRE_MUTED, linewidth=1.2, linestyle="--", zorder=1)
    ax.text(2, CIBLE_GUIDE_DICE + 0.012, "Cible indicative du guide (Section 3.3.1, Dice > 0.85)",
            fontsize=8, color=ENCRE_MUTED)

    ax.set_xlabel("Epoque", color=ENCRE_SECONDAIRE)
    ax.set_ylabel("Dice (pseudo-Dice nnU-Net / Dice validation SwinUNETR)", color=ENCRE_SECONDAIRE)
    ax.set_title("Progression du Dice au fil de l'entrainement -- nnU-Net vs SwinUNETR",
                 color=ENCRE_PRIMAIRE, fontsize=12, fontweight="bold", loc="left")
    ax.set_ylim(0, 1.08)
    ax.grid(True, color=GRILLE, linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXE)
    ax.tick_params(colors=ENCRE_SECONDAIRE)
    legend = ax.legend(loc="upper left", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(ENCRE_SECONDAIRE)

    fig.text(0.01, 0.01,
              "Sources : training_log_*.txt (fold 0, nnU-Net local) ; journal_decisions_mois3 "
              "Decision 19 (SwinUNETR, pas de log par epoque capture). Aucune valeur extrapolee.",
              fontsize=6.5, color=ENCRE_MUTED)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure enregistree : {out_path}")


def fig_dice_par_organe(pseudo_par_organe: dict, out_path: Path):
    derniere_epoque = max(pseudo_par_organe)
    valeurs = pseudo_par_organe[derniere_epoque]
    paires = sorted(zip(ORGANES, valeurs), key=lambda p: p[1], reverse=True)
    noms = [p[0] for p in paires]
    scores = [p[1] for p in paires]

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    y_pos = range(len(noms))
    ax.barh(list(y_pos), scores, color=BLEU, height=0.62, zorder=3)
    for y, score in zip(y_pos, scores):
        ax.text(score + 0.015, y, f"{score:.3f}", va="center", fontsize=8.5, color=ENCRE_PRIMAIRE)

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(noms, color=ENCRE_SECONDAIRE, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Pseudo-Dice (interne, validation nnU-Net)", color=ENCRE_SECONDAIRE)
    ax.set_title(f"Dice par organe -- nnU-Net Phase 1, epoque {derniere_epoque}/250 (resultat intermediaire)",
                 color=ENCRE_PRIMAIRE, fontsize=12, fontweight="bold", loc="left")
    ax.axvline(CIBLE_GUIDE_DICE, color=ENCRE_MUTED, linewidth=1.2, linestyle="--", zorder=1)
    ax.grid(True, axis="x", color=GRILLE, linewidth=0.8, zorder=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(AXE)
    ax.tick_params(colors=ENCRE_SECONDAIRE)

    fig.text(0.01, 0.01,
              f"Source : training_log_*.txt (fold 0), epoque {derniere_epoque}. Entrainement non "
              "termine -- resultat intermediaire, a regenerer en fin d'entrainement.",
              fontsize=6.5, color=ENCRE_MUTED)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure enregistree : {out_path}")


def fig_pertes_nnunet(train_loss: dict, val_loss: dict, out_path: Path):
    epoques = sorted(set(train_loss) & set(val_loss))

    fig, ax = plt.subplots(figsize=(8.5, 4))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.plot(epoques, [train_loss[e] for e in epoques], color=AQUA, linewidth=2,
             label="Perte entrainement (train_loss)", zorder=3)
    ax.plot(epoques, [val_loss[e] for e in epoques], color=ORANGE, linewidth=2,
             label="Perte validation (val_loss)", zorder=3)

    ax.set_xlabel("Epoque", color=ENCRE_SECONDAIRE)
    ax.set_ylabel("Perte (Dice + CE, nnU-Net)", color=ENCRE_SECONDAIRE)
    ax.set_title("nnU-Net Phase 1 -- perte entrainement vs validation",
                 color=ENCRE_PRIMAIRE, fontsize=12, fontweight="bold", loc="left")
    ax.grid(True, color=GRILLE, linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXE)
    ax.tick_params(colors=ENCRE_SECONDAIRE)
    legend = ax.legend(loc="upper right", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(ENCRE_SECONDAIRE)

    fig.text(0.01, 0.01, "Source : training_log_*.txt (fold 0, nnU-Net local).",
              fontsize=6.5, color=ENCRE_MUTED)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure enregistree : {out_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ema_dice, train_loss, val_loss, pseudo_par_organe = parle_nnunet_logs(NNUNET_FOLD0_DIR)

    print(f"{len(ema_dice)} epoques nnU-Net avec un nouveau meilleur EMA pseudo-Dice, "
          f"derniere epoque loguee = {max(pseudo_par_organe)}")

    fig_courbes_dice(ema_dice, OUT_DIR / "courbe_dice_nnunet_vs_swinunetr.png")
    fig_dice_par_organe(pseudo_par_organe, OUT_DIR / "dice_par_organe_nnunet.png")
    fig_pertes_nnunet(train_loss, val_loss, OUT_DIR / "pertes_nnunet.png")


if __name__ == "__main__":
    main()
