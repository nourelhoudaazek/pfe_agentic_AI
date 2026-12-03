"""
agent_tools.py
==============
Boîte à outils de l'agent adaptatif de prétraitement (les actions que l'agent peut faire) 

=> C'est le répertoire d'outils.

Ce module contient:
    - les 7 outils Python que l'agent ReAct utilise pour analyser et prétraiter chaque volume avant segmentation (outils d'analyse + outils de correction)
    -Les outils d'analyse : (phase de perception)
            *analyze_image_quality() -- score de quelité global [0,1]
            *compute_snr_3d()        -- rapport signal/bruit (ratio simple )
            *detect_metal_artifacts() -- detection d'artefacts métalliques
            *check_bladder_filling()  -- remplissage vesical
    -les outils de correction: (phase Action)
            *apply_gaussion_filter()  -- lissage 3D
            *normalize_mri_zscore()   -- normalisation CT (clip + min-max)
            *normalize_robust_HU()    -- normalisation IRM (z-score)
    - 2 améliorations ajoutées: 
                *verify_and_apply: la boucle de vérification Reflexion (1 essai) : applique, vérifie, accepte ou rejette 
                                ce que LLM appelle à chaque tour de sa boucle ReAct
                *reflexion_loop(): Reflexion (essais multiples) : essaie plusieurs stratégies en cascade, alerte si toutes echouent => remplace tout LLM par liste fixe 
                *DesionLog: journal de décision explicable: journal structure + resumé clinique en langage naturel , chaque décision prise par l'agent est enregistréee -> traçabilité



ARCHITECTURE : chaque outil existe en 2 versions
        -une fonction "_impl" : la vraie logique, testable directement sans indépendance à langChain
        -une version décorée @tool (pour LangChain): interface que agent utilise dans sa boucle ReAct: le wrapper(embalage) pour les 7 fonctions.
                {tool -> Nom + desciption (docstring = ce que llm (GPT-4 lit pour décider quand utiliser l'outil)) + fonction}

Chaque outil est une fonction Python autonome qui reçoit un volume NumPy 3D (X,Y,Z) (np.ndarray).
Pour le CT, les valeurs (voxels) sont en unités Hounsfield (HU). {rein + vessie}
Pour IRM, les valeurs sont des intensités brutes du scanner (pas d'unité physique fixe){prostate}
"""


import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu
from langchain_core.tools import tool


#plage HU standard par organs -- utilisées par normalize_robust_HU() , clipping with windowing 
HU_RANGES = {
    "Kidney": (-100.0, 300.0),
    "Prostate": (-50.0, 200.0),
    "Bladder": (-50.0, 250.0),
}


### Outils d'analyse

# ------------------------------------------------------------------
# Amelioration post-guide, validee empiriquement sur donnees reelles
# (voir docstring de estimate_roi_background_masks pour la justification
# complete et le renvoi a l'evidence visuelle) : isolation du corps du
# patient, en plus du seuillage d'Otsu specifie par le guide.
# ------------------------------------------------------------------
def _isolate_body_component(raw_roi: np.ndarray) -> np.ndarray:
    """
    Corrige un defaut observe sur des volumes REELS (jamais sur les volumes
    synthetiques de test, qui n'ont pas de table de scanner) : le seuillage
    d'Otsu seul (methode specifiee par le guide pour l'estimation de la ROI,
    section 3.4) classe TOUT le corps du patient (peau+graisse+muscle+os+
    organes) comme un seul bloc "ROI", et classe la TABLE DE SCANNER
    (visible sous le patient sur les coupes CT/IRM) tantot comme ROI, tantot
    comme fond, selon que sa densite tombe au-dessus ou en-dessous du seuil
    -- de facon incoherente d'un cas a l'autre (observe : table classee ROI
    sur AMOS22 amos_0001, classee fond sur KiTS KiTS-00000, cf. images de
    validation dans le rapport). Dans les 2 cas, elle pollue les mesures de
    qualite/SNR avec une structure qui n'est ni tissu ni air.

    Solution : parmi les composantes connexes 3D de raw_roi, ne garder que
    la plus grande composante qui NE TOUCHE PAS les bords X/Y (gauche/
    droite/haut/bas) de l'image. Le patient forme une silhouette centrale
    entouree d'air (ne touche generalement pas ces bords), alors que la
    table de scanner est une structure fine qui traverse TOUT le champ de
    vue horizontalement (touche systematiquement le bord gauche et/ou
    droit). L'axe Z (coupes) n'est volontairement PAS verifie : un volume
    peut legitimement etre coupe pile aux limites superieure/inferieure du
    patient, sans rapport avec la table.

    Repli (comportement d'origine, raw_roi inchange) si aucune composante
    "interieure" n'est trouvee -- notamment le cas des volumes synthetiques
    de test ou le "tissu" occupe toute la largeur/hauteur de l'image (pas
    de marge d'air autour, contrairement a un vrai champ de vue scanner).

    Second repli (ajoute apres une anomalie observee sur BTCV
    training_shard_0_000) : certains volumes reels ont un champ de vue
    SERRE ou le corps du patient touche LUI-MEME les bords X/Y (contrairement
    a AMOS22/KiTS, qui ont une marge d'air genereuse) -- dans ce cas, le
    corps entier est exclu comme "bordant", et la plus grande composante
    interieure restante peut etre un minuscule fragment sans rapport avec
    le patient (observe : 7 a 11 000 voxels retenus sur 38,5 millions, soit
    un ROI quasi vide et une mesure de SNR/qualite non significative, au
    lieu de ~10-30% du volume pour un corps entier). Si la meilleure
    composante interieure est disproportionnellement petite par rapport au
    masque brut, elle n'est presque certainement pas le corps du patient --
    on se replie sur raw_roi (qui capture au moins le corps, quitte a
    inclure la table) plutot que produire une ROI inexploitable.
    """
    if not raw_roi.any():
        return raw_roi

    labeled, n_labels = ndimage.label(raw_roi, structure=np.ones((3, 3, 3)))
    if n_labels <= 1:
        return raw_roi

    #etiquettes presentes sur les bords X (axe 0) et Y (axe 1) -- jamais Z (axe 2)
    bordering_labels = (
        set(np.unique(labeled[[0, -1], :, :]))
        | set(np.unique(labeled[:, [0, -1], :]))
    ) - {0}

    sizes = ndimage.sum(raw_roi, labeled, index=range(1, n_labels + 1))
    interior_candidates = [
        (label, sizes[label - 1])
        for label in range(1, n_labels + 1)
        if label not in bordering_labels
    ]

    if not interior_candidates:
        return raw_roi  #aucune composante interieure -- repli sur le masque brut

    best_label, best_size = max(interior_candidates, key=lambda pair: pair[1])

    #garde-fou de taille : une "composante interieure" qui represente moins de 2% du
    #masque brut n'est presque certainement pas le corps du patient (cf. docstring)
    if best_size < 0.02 * raw_roi.sum():
        return raw_roi

    return labeled == best_label


# estimation automatique ROI / fond
def estimate_roi_background_masks(volume: np.ndarray, erosion_iterations: int = 2):
    """
    estime automatiquement un marque ROI (Region-Of-Interest = tissu/organe) et un masque de fond (air autour du patient)
    Nécessaire pour appliquer "Seuillage d'Ostu en 3D" (méthode spécifiée par le guide, section 3.4 --
    "La ROI est estimée automatiquement par un seuillage adaptatif (Otsu threshold en 3D)"), puis on a
    ajouté 2 améliorations : "isolation du corps" (exclusion de la table de scanner, voir
    _isolate_body_component -- amélioration au-delà du guide, justifiée et validée empiriquement sur
    données réelles, absente des volumes synthétiques de test) et "érosion des 2 masques" pour retirer
    les voxels de frontière entre air et tissu (zone de mélange)

    == Etape 1 : Seuillage d'Ostu (threshold_Ostu): calculer automatiquement le suil optimal qui sépare 2 classes
    en minimisant variance intra-classe (dispersion interne de la classe):  maximisant variance inter-classes

    Le seuil d'Otsu est calcule sur une version LISSEE (filtre median, noyau 5) du volume --
    la segmentation ROI/fond (et donc la mesure de signal/bruit qui s'appuie sur ces masques)
    reste sur le volume ORIGINAL, seul le calcul du SEUIL change de base. Raison : sur un cas
    reel degrade par un bruit gaussien synthetique controle (std=120 HU), le masque ROI
    re-estime a chaque appel (voir
    _build_case_tools dans preprocessing_agent.py, choix delibere pour un autre bug) se
    corrompt totalement sous ce bruit APRES fenetrage HU etroit : seulement 1,6% de
    recouvrement avec le vrai rein (181 548 voxels retenus au lieu de 11,67M), car le
    bruit haute-frequence casse la structure bimodale de l'histogramme dont Otsu a besoin.
    Verifie sur 12 cas reels : lisser avant Otsu restaure 14-56% de recouvrement sous bruit
    severe (vs 0,4-2,7% sans lissage) et fait chuter le SNR mesure sur cas degrade de la
    zone "bon" (5,5-8,6) vers la zone "bruite/intermediaire" (1,6-2,1) -- la ou il doit
    etre. Verifie aussi que ca NE CASSE RIEN sur 12 cas reels PROPRES (regression) :
    recouvrement 98,8-99,7% avec le masque non lisse, SNR legerement reduit (~15%) mais
    reste dans la meme zone "bon" (>3) dans tous les cas testes.

    == Etape 2 : Isolation du corps (amélioration -- voir _isolate_body_component) : parmi les
    composantes connexes du masque brut, ne garder QUE le plus grand blob qui ne touche pas les
    bords X/Y de l'image, pour le ROI -- exclut la table de scanner, qui sinon pollue le SNR/la
    qualité mesurés (repli sur le masque brut si le volume n'a pas de marge d'air, ex. tests synthétiques)

    == Etape 3 : Erosion morphologique(amélioration - paramétre empirique): on retire 'erosion_iterations" voxels sur la frontière/bordure (par défaut 2)
    pour exclure la zone de mélange à la frontière tissu/air

    =============
    cette fonction est nécessaire pour "compute_snr_3d" et "analyze_image_quality"
    Aussi pour l'innovation ajoutée (Reflexion dans la phase de Vérication verify_and_apply)pour comparer la qualité
    d'un volume avant et après une correction (filtre gaussien). Or un filtre gaussien AJOUTE lui-meme du flou aux
    bordures -- sans cette erosion, le SNR mesure apres correction
    pourrait sembler baisser artificiellement, non pas parce que la
    correction est mauvaise, mais parce que la mesure inclut une zone
    de bordure polluee par le flou qu'on vient nous-meme d'introduire.
    L'erosion protege cette comparaison avant/apres contre ce biais.
    ==========

    Parames:
        *volume: np.ndarray : volume 3D à analyser (CT en HU, IRM en intensités brutes)
        *erosion_iterations : int , default=2 : nbre de voxels à retirer en bordure de chaque masques

        returns:
                *tuple[np.ndarray, np.ndarray]: roi_mask, bg_mask: 2 masques de meme forme que volume
    """
    volume = np.asarray(volume, dtype=np.float64)   #forcer le tableau en type float64
    finite_vals = volume[np.isfinite(volume)]       #liste des valeurs valides (ni NAN, ni infini)
    if finite_vals.size == 0 or np.allclose(finite_vals, finite_vals.flat[0]):
        empty = np.zeros_like(volume, dtype=bool)
        return empty, empty

    # Seuil calcule sur une version lissee (voir CORRECTIF dans le docstring) --
    # robuste au bruit haute-frequence, la segmentation resultante est ensuite
    # appliquee au volume ORIGINAL (raw_roi plus bas), pas au volume lisse.
    smoothed = ndimage.median_filter(volume, size=5)
    finite_smoothed = smoothed[np.isfinite(smoothed)]
    try:
        thresh = threshold_otsu(finite_smoothed)   #recherche aut. seuil
    except ValueError:                            #si Otsu échoue => médiane
        thresh = float(np.median(finite_smoothed))
    raw_roi = smoothed > thresh                    #comparaison volume LISSE au seuil=> mask bool de même forme
    body_roi = _isolate_body_component(raw_roi)    #exclut la table de scanner (voir docstring ci-dessus)

    roi_mask = ndimage.binary_erosion(body_roi, iterations=erosion_iterations)  #rétrécire masque de erosion_iterations voxels (2)
    if not roi_mask.any():   # .any():au moins 1 true => not: érosion a tout éffacé
        roi_mask = body_roi   #masque brute (corps isole, avant érosion)

    bg_mask = ndimage.binary_erosion(~raw_roi, iterations=erosion_iterations)  #~: inverse le masque
    if not bg_mask.any():
        bg_mask = ~raw_roi

    return roi_mask, bg_mask

#===== Compute_snr_3d ============

def _estimate_local_noise_std(volume: np.ndarray, roi_mask: np.ndarray, size: int = 3) -> float:
    """
    Estime le bruit via le residu d'un filtre median LOCAL dans la ROI
    elle-meme (tissu), au lieu de l'ecart-type du fond (air). Raison du
    changement -- bug structurel verifie sur 104 cas reels + degradation
    synthetique controlee : apres un fenetrage HU (normalize_robust_hu),
    l'air de fond (~-1000 HU) est TOUJOURS clippe a la borne basse du
    fenetrage, quelle que soit la severite du bruit reellement present
    dans l'image (tant qu'elle reste physiquement realiste) -- l'ecart-
    type du fond s'effondre donc vers ~0 presque systematiquement, ce qui
    GONFLE artificiellement le SNR (verifie : 98% des cas reels de ce
    projet tombaient au-dessus du seuil de decision de 20 apres simple
    fenetrage, quelle que soit leur difficulte reelle d'origine).

    Ce nouvel estimateur est ROBUSTE a cet effet : il mesure le residu
    haute-frequence (texture) a l'interieur du tissu lui-meme (volume -
    filtre median local), insensible au clipping du fond. Valide
    empiriquement (masque ROI FIXE, pas recalcule a chaque bruit -- sinon
    le seuil d'Otsu peut deriver et confondre la mesure) : avant ET apres
    fenetrage, ce bruit mesure croit de facon monotone avec un bruit
    gaussien injecte a severite connue (0/30/60/120/200 HU) -- contrairement
    a l'ancien std(fond), qui devenait incoherent (0.0, puis des valeurs
    aberrantes de plusieurs centaines) des que le fenetrage etait applique.
    """
    smoothed = ndimage.median_filter(volume, size=size)
    residual = volume - smoothed
    return float(residual[roi_mask].std())


def _compute_snr_3d_impl(volume: np.ndarray, roi_mask: np.ndarray = None,
                         bg_mask: np.ndarray = None) -> float:
    """
    SNR = Signal-to-Noise Ratio (rapport moyenne (signal roi) / bruit LOCAL
    dans la ROI -- voir _estimate_local_noise_std pour la justification du
    changement par rapport a l'ecart-type du fond).
    Seuils recalibres sur cette nouvelle echelle (12 cas reels propres vs
    degrades a severite connue) : >3 BON, <1.5 bruite.
    ANCIENS seuils (>20/<10) INVALIDES sur cette nouvelle echelle -- ne
    jamais les reutiliser avec cette fonction.
    """
    volume = np.asarray(volume, dtype=np.float64)
    if roi_mask is None or bg_mask is None:
        roi_mask, bg_mask = estimate_roi_background_masks(volume)

    signal = volume[roi_mask]
    if signal.size == 0:
        return 0.0

    noise_std = _estimate_local_noise_std(volume, roi_mask)
    if noise_std < 1e-8:  #1e-8 pour protection contre division par une val quasiment nulle
        return 0.0

    return float(np.abs(signal.mean()) / noise_std)

@tool
def compute_snr_3d(volume: np.ndarray) -> float:
    """
    Calcule le rapport SNR (signal/bruit local dans le tissu) 3D (SNR>3 bonne,
    SNR<1.5 bruite -- seuils recalibres empiriquement). ROI estime automatiquement.
    """
    return _compute_snr_3d_impl(volume)


#===== analyse_image_quality============

def _analyze_image_quality_impl(volume: np.ndarray, roi_mask: np.ndarray = None,
                                bg_mask: np.ndarray = None) -> dict:
    """
    Evaluer quality globale (score de qualité [0,1]) et le premier outil appelé
    Conbine SNR(ratio simple), contraste (ecart-type global) et netteté (magnitude médiane du gradient) en un score de qualité [0,1]
    """
    volume = np.asarray(volume, dtype=np.float64)
    if roi_mask is None or bg_mask is None:
        roi_mask, bg_mask = estimate_roi_background_masks(volume)

    snr = _compute_snr_3d_impl(volume, roi_mask=roi_mask, bg_mask=bg_mask)
    contrast = float(volume.std())

    #Netteté = magnitude du gradient 3D, agrégée par la médiane
    #plus robute que la moyenne face à quelques voxels de bordure extrêmes
    gradients = np.gradient(volume)  # 3 tableaux chacun par direction (X,Y,Z): pour chaque voxel, calculer à quelle vitesse d'intensité change(3 directions: gauche-droite, haut-bas, avant-arrière)
    gradient_magnitude = np.sqrt(sum(g ** 2 for g in gradients))  #tableau fusion des 3 pentes: à quel pt change içi
    sharpness = float(np.median(gradient_magnitude))  #la valeur médiane sur tout volume

    #Normalisation empirique == à recalibrer les constantes de saturations
    # Constante recalibree avec le nouveau SNR base sur le bruit
    # local dans la ROI (ancienne echelle /20.0 invalide, voir _compute_snr_3d_impl) :
    # mediane observee = 5.46 sur cas propres reels, seuil "bon" = 3 -- /3.0 ici.
    snr_component = float(np.clip(snr / 3.0, 0.0, 1.0))  #snr>3 (seuil = bon) -> 1.0 parfait (clipping)
    contrast_ref = max(contrast, 1e-6) #1e-6 pour éviter division par 0
    contrast_component = float(np.clip(contrast_ref / (contrast_ref + 50.0), 0.0, 1.0))
    sharpness_component = float(np.clip(sharpness / (sharpness + 10.0), 0.0, 1.0))

    #pondération globale 
    quality_score = float(0.5 * snr_component + 0.25 * contrast_component + 0.25 *sharpness_component)

    return {
        "quality_score": round(quality_score, 4),
        "snr": round(snr, 2),
        "contrast": round(contrast, 2),
        "sharpness": round(sharpness, 4),
    }

@tool
def analyze_image_quality(volume: np.ndarray) -> dict:
    """
    calcule un score de qualité d'image globale [0,1] basé sur SNR, contraste et netteté
    """
    return _analyze_image_quality_impl(volume)



#===== detect_metal_artifacts============
def _detect_metal_artifacts_impl(volume: np.ndarray, hu_threshold: float = 2000.0) -> dict:
    """
    Détecteles artefacts métalliques pelviens (prothèses, clips chirurgicaux...) qui créent des étoiles brillantes, par seuillage HU (2000 HU) 
    + dilatation 3D + analyse morphologique des zones hyperintenses. Retourne {'detected': bool, 'severity': 'none'|'mild'|'severe', 'localion': [xx,y,z]}. 

    --- Apliquée qu'aux volumes CT (le valeurs IRM ne sont pas en HU)
    """
    volume = np.asarray(volume, dtype=np.float64)
    metal_mask = volume > hu_threshold  #masque bool seuls vals brillants valent true

    fraction = float(metal_mask.sum()) / metal_mask.size  #proportion de voxels métalliques % au volume total de l'image

    #choix pour seuil severity -- à recalibrer si nécessaire
    if fraction < 1e-5:
        severity = "none"
    elif fraction < 5e-4:
        severity = "mild"
    else:
        severity = "severe"

    location = None
    if metal_mask.any():
        #dilatation (étaler le mask de 2 voxels dans toutes directions) pour regrouper les stries typiques des artefacts
        #métalliques avant de calculer le centre de gravité géométrique de la masse métallique 
        dilated = ndimage.binary_dilation(metal_mask, iterations=2)
        cz, cy, cx = ndimage.center_of_mass(dilated)  #réorganiser les axes
        location = [round(float(cx), 1), round(float(cy), 1), round(float(cz), 1)]

    return {
        "detected": bool(fraction >= 1e-5),
        "severity": severity,
        "location": location,
        "fraction_voxels": round(fraction, 6), #champ additionnel pour objectiver le seuil "mild" et "severe"
    }


@tool
def detect_metal_artifacts(volume: np.ndarray) -> dict:
    """
    Détecte les artefacts métalliques (seuillage > 2000 HU + délatation + analyse morphologique)
    Appliquée qu'aux CT scans
    """
    return _detect_metal_artifacts_impl(volume)


#===== check_bladder_filling ============

def _check_bladder_filling_impl(volume: np.ndarray, spacing: tuple = (1.0, 1.0, 1.0),
                                min_volume_cm3: float = 50.0,
                                pelvic_fraction: float = 1.0 / 3.0) -> dict:
    """
    Estime le volume de la lumière vesicale dans la régions pelvienne. (taux de remplissage de la vessie)
    Analyse de la région pelvinne (z < h/3) :pelvic_fraction sert à découper automatiquement le volume pour ne garder que la partie basse
    +estimation du volume de la lumiere vesicale (voxels dans [-200,0] HU pour eau/urine)
    Retourne {'adequate': bool, 'estimated_volume_cm3': float}
    """
    volume = np.asarray(volume, dtype=np.float64)
    z_dim = volume.shape[2]
    z_start = int(z_dim * (1 - pelvic_fraction))
    pelvic_region = volume[:, :, z_start:]  #extraire les coupes utiles 

    lumen_mask = (pelvic_region >= -200.0) & (pelvic_region <= 0.0)  # ciblage de la lumiere vésicale (liquide) : seuillage pour eau/urine

    #calcul volume physique
    voxel_volume_cm3 = float(np.prod(spacing))  #produit des dimensiosn physiques d'1 voxel
    estimated_volume_cm3 = float(lumen_mask.sum()) * voxel_volume_cm3 * 1e-3  # nbre total voxels * volume 1 voxel => mm3 * 1e-3 => cm3


    return {
        "adequate": bool(estimated_volume_cm3 >= min_volume_cm3),
        "estimated_volume_cm3": round(estimated_volume_cm3, 1),
    }

@tool
def check_bladder_filling(volume: np.ndarray) -> dict:
    """
    Estimer le volume de remplissage vesical (cm3) dans le dernier tiers de l'axe Z
    """
    return _check_bladder_filling_impl(volume)


## Outils de correction =======================


#===== apply_gaussian_filter ============

def _apply_gaussian_filter(volume: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Lissage/floutage gaussien 3D pour réduire bruit.
    sigma=0.5 leger, sigma=1.0 modere, sigma=2.0 fort
    """
    volume = np.asarray(volume, dtype=np.float64)
    return ndimage.gaussian_filter(volume, sigma=sigma)

@tool
def apply_gaussian_filter(volume: np.ndarray, sigma: float) -> np.ndarray:
    """
    Applique un lissage gaussien 3D au volume
    """
    return _apply_gaussian_filter(volume, sigma)



#===== normalize_robust_hu============ 

def _normalize_robust_hu_impl(volume: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    """
    Normalise les intensités CT avec fenetrage personnalise (windowing) selon organe.
    Clipping vers [hu_min, hu_max] puis rescaling min-max vers[0,1]
    """
    volume = np.asarray(volume, dtype=np.float64)
    clipped = np.clip(volume, hu_min, hu_max) #clipping : se concentrer uniquement sur les organes cibles
    denom = max(hu_max - hu_min, 1e-8)  # eviter division par 0
    return (clipped - hu_min) / denom #normaliation min-max

@tool
def normalize_robust_hu(volume: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    """
    Normalise volume CT : clip puis min-max vers [0,1]
    """
    return _normalize_robust_hu_impl(volume, hu_min, hu_max)



#===== normalize_mri_zscore ============

def _normalize_mri_zscore_impl(volume: np.ndarray) -> np.ndarray:
    """
    Normalisation des intensites IRM par z-score(cnetrage-réduction)  sur voxles non nuls.
    """
    volume = np.asarray(volume, dtype=np.float64)
    #filtrage du fond : mask avec voxels non nuls 
    mask = volume > 0
    out = volume.copy()  # juste une copie de volume sans le modifier

    #pour éviter crash : si volume vide (des 0/false seulement)
    if not mask.any():
        return out

    #calcul des stats
    roi_vals = volume[mask]
    mean, std = roi_vals.mean(), roi_vals.std()

    #protection contre division par 0
    if std < 1e-8:
        return out
    out[mask] = (volume[mask] - mean) / std #transformation Z_score

    return out

@tool
def normalize_mri_zscore(volume: np.ndarray) -> np.ndarray:
    """
    Normalise un volume IRM par z-score, calcule sur voxels non nuls
    """
    return _normalize_mri_zscore_impl(volume)


#===== normalize_percentile_adaptive ============
# Le fenetrage HU FIXE par organe (meme borne pour tous les cas, normalize_robust_hu) s'est revele
# fragile sous bruit lourd -- plusieurs cas AMOS22 degrades s'effondrent
# (Dice rein jusqu'a 0.006) parce que les bornes fixes ne correspondent pas a
# la phase de contraste/au niveau de bruit REEL de ce cas precis, alors que
# "brut" (normalisation interne nnU-Net, calibree sur les donnees elles-memes)
# reste robuste sur les MEMES cas. Cet outil offre une alternative ADAPTATIVE :
# bornes de clipping calculees sur les percentiles du volume lui-meme plutot
# qu'un intervalle HU fixe suppose a priori -- a utiliser avec
# estimate_window_clipping_fraction pour decider QUAND basculer.

def _normalize_percentile_hu_impl(volume: np.ndarray, lo_pct: float = 0.5,
                                    hi_pct: float = 99.5,
                                    roi_mask: np.ndarray = None) -> np.ndarray:
    """
    Normalisation robuste par percentile : bornes de clipping calculees sur
    la distribution reelle du volume (pas un intervalle HU fixe par organe).
    Clip vers [percentile(lo_pct), percentile(hi_pct)] puis rescaling min-max
    vers [0,1].

    Des bornes percentile calculees sur le VOLUME ENTIER (os + bruit extreme
    de fond compris) causaient une perte de Dice reelle et reproductible sur
    AMOS_amos_0006 (rein_droit -0.112 apres nettoyage CCA). Diagnostic : sur
    ce cas, [lo,hi] global valait
    [-2287, 630] HU (amplitude ~2917 HU, >7x la fenetre fixe rein de 400 HU)
    -- le contraste rein/sinus renal (naturellement faible, ~100 HU au
    niveau du bassinet) se retrouve ecrase dans une bande minuscule de
    [0,1], exactement dans les coupes ou le Dice s'effondre (27-36% de
    faux negatifs, coupes Z 57-66, contre <6% ailleurs sur le meme rein).
    Si `roi_mask` est fourni, les percentiles sont calcules SEULEMENT sur
    la ROI (corps/tissu) -- resserre l'amplitude (1666 HU vs 2917 sur ce
    cas, verifie empiriquement) en excluant l'air de fond, mais reste plus
    large que la fenetre fixe (l'os dans la ROI continue a tirer les bornes
    vers l'exterieur) : attenue le probleme sans l'eliminer completement.
    Repli (roi_mask=None) sur le volume entier, pour compatibilite avec les
    appels existants qui ne passent pas de masque.
    """
    volume = np.asarray(volume, dtype=np.float64)
    if roi_mask is not None and roi_mask.any():
        values = volume[roi_mask]
        finite = values[np.isfinite(values)]
    else:
        finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return np.zeros_like(volume, dtype=np.float64)
    lo, hi = np.percentile(finite, [lo_pct, hi_pct])
    clipped = np.clip(volume, lo, hi)
    denom = max(hi - lo, 1e-8)
    return (clipped - lo) / denom

@tool
def normalize_percentile_adaptive(volume: np.ndarray, lo_pct: float = 0.5,
                                    hi_pct: float = 99.5) -> np.ndarray:
    """
    Normalise un volume CT par percentile adaptatif (alternative robuste au
    fenetrage HU fixe normalize_robust_hu) : clip aux percentiles
    [lo_pct, hi_pct] du volume lui-meme, puis min-max vers [0,1]. S'adapte
    automatiquement a la phase de contraste et au bruit reels de CE cas, au
    lieu d'un intervalle fige par organe.
    """
    return _normalize_percentile_hu_impl(volume, lo_pct, hi_pct)


#===== estimate_window_clipping_fraction ============

def _estimate_window_clipping_fraction_impl(volume: np.ndarray, hu_min: float,
                                              hu_max: float,
                                              roi_mask: np.ndarray = None) -> float:
    """
    Fraction des voxels qui tombent EN DEHORS de [hu_min, hu_max] -- et
    seraient donc ecrases aux bornes 0.0/1.0 par normalize_robust_hu. Une
    fraction elevee signale que le fenetrage fixe envisage ne correspond pas
    a ce cas precis (bruit, phase de contraste atypique) et qu'une
    normalisation adaptative (normalize_percentile_adaptive) serait plus sure.

    Une version anterieure calculait cette fraction sur le VOLUME ENTIER,
    air de fond compris. Sur un CT
    abdominal, le fond (air, ~-1000 HU, souvent 60-80% du volume) tombe
    quasi-toujours hors de la fenetre HU du rein (-100,300) -- la fraction
    mesuree etait donc dominee par la proportion d'air dans le champ de vue,
    pas par la severite reelle du bruit/decalage de contraste DANS le rein.
    Verifie empiriquement (rerun agent reel GPT-4.1, 17 cas degrades
    synthetiquement) : avec le calcul pleine-volume, l'agent choisit
    la MEME strategie (normalize_percentile_adaptive) sur 17/17 cas, y
    compris AMOS_amos_0009 qui n'avait pas besoin de correction -- preuve que
    le diagnostic ne discriminait pas. Si `roi_mask` est fourni, la fraction
    est restreinte aux voxels de la ROI (corps/tissu, voir
    estimate_roi_background_masks) -- sensible au VRAI decalage de contraste
    du rein, insensible a la proportion d'air dans le champ de vue. Repli
    (roi_mask=None ou vide) sur le volume entier, pour compatibilite avec les
    appels existants (tests) qui ne passent pas de masque.
    """
    volume = np.asarray(volume, dtype=np.float64)
    if roi_mask is not None and roi_mask.any():
        values = volume[roi_mask]
        finite = values[np.isfinite(values)]
    else:
        finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return 0.0
    out_of_range = (finite < hu_min) | (finite > hu_max)
    return float(out_of_range.mean())

@tool
def estimate_window_clipping_fraction(volume: np.ndarray, hu_min: float, hu_max: float) -> float:
    """
    Calcule la fraction de voxels qui seraient ecrases (clippes aux bornes)
    par un fenetrage HU [hu_min, hu_max]. A appeler AVANT normalize_robust_hu
    pour decider si le fenetrage fixe standard convient a ce cas, ou s'il
    faut preferer normalize_percentile_adaptive. Fraction > 0.15-0.20 :
    fenetrage fixe risque, preferer l'alternative adaptative.
    """
    return _estimate_window_clipping_fraction_impl(volume, hu_min, hu_max)


#All tools nécessaire pour processing pour l'importer et transmet à l'agent
ALL_TOOLS = [
    analyze_image_quality,
    compute_snr_3d,
    detect_metal_artifacts,
    check_bladder_filling,
    apply_gaussian_filter,
    normalize_robust_hu,
    normalize_mri_zscore,
    normalize_percentile_adaptive,
    estimate_window_clipping_fraction,
]


#Contribution: Boucle de vérification (Reflexion) -- un seul essai
@dataclass
class VerificationResult:
    """Resultat d'une tentative de correction verifiee"""
    accepted: bool   #correction validée+ acceptée ou non 
    volume: np.ndarray 
    snr_before: float
    snr_after: float
    quality_before: float
    quality_after: float
    reason: str

#Reflexion un seul essai

def verify_and_apply(volume: np.ndarray, correction_fn: Callable[[np.ndarray], np.ndarray],
                     correction_name: str, min_snr_gain: float = 0.0,
                     min_quality_gain: float = 0.0) -> VerificationResult:
    """
    Applique une correction puis vérifie qu'elle ameliore reellement la qualité mesurée (snr+score global)avant de l'accepter
    Si correction dégrade la qualité, elle est rejetée et le volume original est conservé.
    min_snr_gain, min_quality_gain: marges minimales requises pour accepter la correction 
    """
    volume = np.asarray(volume, dtype=np.float64)
    roi_mask, bg_mask = estimate_roi_background_masks(volume)

    quality_before = _analyze_image_quality_impl(volume, roi_mask=roi_mask, bg_mask=bg_mask) #les métriques de qualité : SNR, contraste et netteté
    snr_before = quality_before["snr"]

    corrected = correction_fn(volume) #exécution d'une fonction(correction) en // 

    #After correction

    quality_after = _analyze_image_quality_impl(corrected, roi_mask=roi_mask, bg_mask=bg_mask)
    snr_after = quality_after["snr"]

    snr_gain = snr_after - snr_before
    quality_gain = quality_after["quality_score"] - quality_before["quality_score"]

    accepted = (snr_gain >= min_snr_gain) and (quality_gain >= min_quality_gain)

    if accepted:
        reason = (
            f"'{correction_name}' accepté : SNR {snr_before:.2f} -> {snr_after:.2f}"
            f"({snr_gain:+.2f}), qualite {quality_before['quality_score']:.3f} ->"
            f"{quality_after['quality_score']:.3f} ({quality_gain:+.3f})."
        )
        final_volume = corrected
    else: 
        reason = (
            f"'{correction_name}' rejeté : pas de gain suffisant"
            f"(SNR {snr_gain:+.2f}, qualité {quality_gain:+.3f})."
            f"Volume original conservé."
        )

        final_volume = volume

    return VerificationResult(
        accepted=accepted, 
        volume=final_volume,
        snr_before=snr_before, 
        snr_after=snr_after,
        quality_before=quality_before["quality_score"], 
        quality_after=quality_after["quality_score"],
        reason=reason,
    )

#===== Reflexion, essais multiples

@dataclass
class ReflexionResult:
    """
    Resultat d'une boucle Reflexion complete (essais multiples).
    success=False + alert=True => aucune stratégie testée n'a amélioré la qualité => revue
    humaine est nécessaire.
    """
    success: bool
    volume: np.ndarray
    strategy_used: Optional[str]
    attempts: list
    alert: bool


def reflexion_loop(volume: np.ndarray, strategies: list,
                   min_snr_gain: float = 0.0, min_quality_gain: float = 0.0) -> ReflexionResult:
    """
    Boucle Reflexion Complète, contrairement à verify_and_apply (un seul essai).
    Essaie plusieurs stratégies en séquence --- si 1ère échoue, elle passe à la suivante.
    Si toutes échouent, alert=True signale qu'une revue humaine est nécessaire explicitement.

    c'est un orchestrateur déterministe qui simule tout le cycle "essayer, echouer, reesayer" sans solliciter
    le LLM à chaque tentative. Essaie une liste fixe.
    Utilisée en cas de tests automatisés

    startegies : liste de tuples (nom: str, fonction: callable)

    NOTE : les masques ROI/fond sont RECALCULES a chaque tentative, sur le volume
    CORRIGE par cette tentative (pas figes depuis le volume brut d'origine). Meme correctif que
    _build_case_tools() dans preprocessing_agent.py, pour la meme raison documentee la-bas : des
    masques figes (calcules avant tout clipping HU) cassent normalize_robust_hu sur une majorite
    de cas reels -- le clipping envoie tout le fond sur la meme valeur plancher, rendant son
    ecart-type nul avec un masque de fond plus large que la vraie plage de fond post-clipping
    (SNR degenere a 0.0). Necessaire pour que cette fonction donne des resultats exploitables sur
    des volumes CT reels, exactement comme pour la boucle ReAct du LLM.
    """

    volume = np.asarray(volume, dtype=np.float64)
    roi_mask, bg_mask = estimate_roi_background_masks(volume)

    quality_before = _analyze_image_quality_impl(volume, roi_mask=roi_mask, bg_mask=bg_mask)
    snr_before = quality_before["snr"]

    attempts = []
    for name, correction_fn in strategies:
        corrected = correction_fn(volume)
        roi_mask_apres, bg_mask_apres = estimate_roi_background_masks(corrected)
        quality_after = _analyze_image_quality_impl(corrected, roi_mask=roi_mask_apres, bg_mask=bg_mask_apres)
        snr_after = quality_after["snr"]

        snr_gain = snr_after - snr_before
        quality_gain = quality_after["quality_score"] - quality_before["quality_score"]
        accepted = (snr_gain >= min_snr_gain) and (quality_gain >= min_quality_gain)

        reason = (f"'{name}' : SNR {snr_before:.2f} -> {snr_after:0.2f} ({snr_gain:+0.2f}),"
                  f"qualité {quality_before['quality_score']:.3f} ->{quality_after['quality_score']:.3f}"
                  f"({quality_gain:+.3f}) -- {'ACCEPTE' if accepted else 'insuffisant, stratégie suivante'}."
                  )
        attempts.append({"strategy": name, "snr_before": snr_before, "snr_after": snr_after,
                         "quality_gain": quality_gain, "accepted": accepted, "reason": reason})

        if accepted:
            return ReflexionResult(success=True, volume=corrected, strategy_used=name,
                                   attempts=attempts, alert=False)

    return ReflexionResult(success=False, volume=volume, strategy_used=None,
                           attempts=attempts, alert=True)


#========== DecisionLog: log de décision (traçabilité + explicabilité clinique)

@dataclass
class DecisionLog:
    """
    Log Json structuré de traçabilité : resulé en langage naturel pour explicabilité clinique.

    les champs: identifiant patient, modalité,organe cible, artefacts détectés, SNR avant/aprés,
    score qualité avant/après, stratégie choisie, paramètres appliqués, nobre itérations, décision LLM
    """
    patient_id: str
    modality: str
    target_organ: str
    artifacts_detected: list = field(default_factory=list)
    snr_before: Optional[float] = None
    snr_after: Optional[float] = None
    quality_before: Optional[float] = None
    quality_after: Optional[float] = None
    strategy: str = ""
    parameters: dict = field(default_factory=dict)
    n_iterations: int =0  #nbre itération réalisées avant bonne solution
    llm_decision_text: str = ""
    verification_steps: list = field(default_factory=list)
    timestamps: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
        )


    def add_verification_step(self, reason: str) -> None:
        """ Ajoute une étape de vérification (issue de verify_and_apply)"""
        self.verification_steps.append(reason)
        self.n_iterations += 1

    #sérialisation : convert obj en dict
    def to_dict(self) -> dict:
        return asdict(self)

    def clinical_summary(self) ->str:
        """Génère le résumé en langage naturel"""

        parts = [f"Patient {self.patient_id} ({self.modality}, organe cible : {self.target_organ})."]

        if self.artifacts_detected:
            parts.append("Artefacts détestés : " + ",".join(self.artifacts_detected) + ".")
        else:
            parts.append("Aucun artefact détecté.")

        if self.snr_before is not None and self.snr_after is not None:
            parts.append(f"SNR : {self.snr_before:.2f} -> {self.snr_after:.2f}"
                         f"({self.snr_after - self.snr_before:+.2f})."

            )

        if self.quality_before is not None and self.quality_after is not None:
            parts.append(f"Score de qualité : {self.quality_before:.3f} -> {self.quality_after:.3f}.")

        parts.append(f"Stratégie appliquée : {self.strategy or 'aucune correction nécessaire'}.")

        if self.n_iterations > 1:
            parts.append(f"{self.n_iterations} itérations de vérification effectuées.")
        return " ".join(parts)


    def save(self, output_dir) -> Path:
        """Sauvegarder le log JSON sur disque: <output_dir>/<patient_id>.json"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        out_path = output_dir / f"{self.patient_id}.json"

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

        return out_path



