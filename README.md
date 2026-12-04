# pfe_agentic_AI

Mastère de Recherche RISC (ISTIC, MIRACL) — encadrante Mme Abir Masmoudi.

Pipeline agentique pour l'analyse morphologique automatisée de scans CT/IRM
urologiques (rein, prostate, vessie) : un agent adaptatif de prétraitement
(LangChain, ReAct) analyse chaque scan et adapte sa stratégie avant
segmentation 3D multi-organes (nnU-Net / SwinUNETR), post-traitement et
extraction de descripteurs anatomiques cliniquement pertinents.

Voir `Guide_Complet_PFE_Agentic_AI_Healthcare.docx` pour la spécification
complète du projet.

## Installation

Environnement Python géré via conda :

```bash
conda create -n agentic_AI python=3.10
conda activate agentic_AI
pip install -r requirements.txt
```

## Données

Les 4 corpus attendus (AMOS22, C4KC-KiTS, FLARE22Train, BTCV) doivent être
présents sous un même dossier racine, avec leurs noms de dossier d'origine :

```
<racine_datasets>/
├── Amos22/
├── C4KC-KiTS/
├── Flare22Train/
└── BTCV/
```

Toute la logique de navigation dans ces corpus (fragments Google Drive,
conventions de nommage par dataset) est centralisée dans
`src/data/dataset_utils.py` — voir sa docstring avant d'écrire un nouveau
script qui a besoin de lister des cas.

## Exploration des données (Mois 1)

```bash
# Manifeste consolidé des 4 corpus (liste + statut, sans copier de fichiers)
python src/data/build_manifest.py --root <racine_datasets> --output manifest.json

# Vérification de fuite de patients entre KiTS et FLARE22
python src/data/check_leakage.py --root <racine_datasets>

# Classes réellement présentes dans les labels de chaque corpus
python src/data/inspect_labels.py --root <racine_datasets>

# Rapports PDF détaillés par corpus (statistiques + visuels)
python src/data/exploration/explore_amos22.py --root <racine_datasets>
python src/data/exploration/explore_KiTS.py --root <racine_datasets>
python src/data/exploration/explore_btcv.py --root <racine_datasets>
python src/data/exploration/explore_flare22.py --root <racine_datasets>
python src/data/exploration/explore_json_kits.py --root <racine_datasets>
python src/data/exploration/explore_resolution.py --root <racine_datasets>
```

## Outils de l'agent de prétraitement (Mois 2)

```bash
# Tests des 4 outils d'analyse sur 10 volumes synthétiques, ou sur des cas
# réels (3 par corpus par défaut) avec --root
python src/agent/test_Analyze_tools.py
python src/agent/test_Analyze_tools.py --root <racine_datasets>

# Tests des 3 outils de correction (synthétique + réel)
python src/agent/test_correction_tools.py
python src/agent/test_correction_tools.py --root <racine_datasets>

# Rapports PDF détaillés (mêmes 2 modes pour chaque)
python src/agent/rapport_10_volumes.py --root <racine_datasets>
python src/agent/rapport_correction_tools.py --root <racine_datasets>

# Rapport de validation global (ré-exécute les 3 scripts de test ci-dessus
# comme sous-processus + comparaison visuelle avant/après du fix ROI, pour
# traçabilité)
python src/agent/rapport_validation_agent.py --root <racine_datasets>
```

### Mémoire vectorielle (ChromaDB)

```bash
python src/agent/test_memory_manager.py
```

Utilise `sentence-transformers` (`all-MiniLM-L6-v2`) pour encoder les
décisions passées ; la base persistante vit dans `agent_memory/` (ignoré
par git).

### Agent ReAct (`preprocessing_agent.py`)

Nécessite une clé API LLM. Le fournisseur est configurable via
`LLM_PROVIDER` dans `.env` (pas en dur dans le code) :
- `google` (**par défaut**) — Gemini via Google AI Studio, gratuit, sans
  carte bancaire, utilisé en attendant une clé OpenAI payante.
- `openai` — GPT-4.1 (conforme au guide), dès qu'une clé payante sera
  disponible.

```bash
cp .env.example .env   # puis renseigner GOOGLE_API_KEY (ou OPENAI_API_KEY
                        # + LLM_PROVIDER=openai) dans .env (jamais commité)

# Tests structurels sans appel LLM réel (closures d'outils, construction
# du message, échec propre si la clé manque)
python src/agent/test_preprocessing_agent.py

# Test du raisonnement sur N cas réels (guide Mois 2, S7 : N=5) -- nécessite la clé
python src/agent/preprocessing_agent.py --root <racine_datasets> --n 5
```

## Entraînement de la segmentation (Mois 3)

Deux architectures entraînées et comparées : nnU-Net v2 (baseline, 2 phases)
et SwinUNETR (MONAI, variante orientée recherche).

```bash
# Phase 1 : nnU-Net multi-organe (15 classes, AMOS22+FLARE22), 2 folds
python src/training/prepare_nnunet_phase1.py --root <racine_datasets>
python src/training/train_nnunet_local.py 0   # puis 1 pour le 2e fold

# Phase 2 : fine-tuning rein+tumeur (C4KC-KiTS), transfert depuis Phase 1
python src/training/prepare_nnunet_phase2.py --root <racine_datasets>
python src/training/train_nnunet_local.py 0   # idem, 2 folds

# SwinUNETR (variante recherche, backbone pré-entraîné MONAI/BTCV)
python src/training/train_swinunetr.py --epochs 250 --val-every 20 \
    --pretrained-backbone <checkpoint_swin_unetr_btcv>
```

## Évaluation et post-traitement (Mois 4)

```bash
# Dice / HD95 / ASD (générique, réutilisable pour tout modèle)
python src/evaluation/evaluation.py --pred-dir <dossier_predictions> \
    --gt-dir <dossier_verite_terrain> --classes "1:rein,2:tumeur" \
    --output metrics.csv

# Post-traitement : composantes connexes + (optionnel) remplissage de trous
# + (optionnel) lissage médian 3D des contours. Algorithme du guide
# ("garder les N plus gros par organe") implémenté littéralement via
# --keep-top-n (ex. rein fusionné Phase 2 -> N=2, vessie/prostate -> N=1) ;
# --keep-largest-only reste disponible comme raccourci pour N=1 sur les
# classes anatomiquement singulières (un seul rein droit/gauche/vessie/
# prostate par patient dans Dataset001_MultiOrgan). Voir le journal de
# décisions (Decision 44/45/47) pour la justification empirique complète.
python src/evaluation/postprocessing.py --input-dir <predictions_brutes> \
    --output-dir <predictions_nettoyees> --classes "1,2,...,15" \
    --keep-largest-only all

# --keep-top-n implémente littéralement l'algorithme du guide (N fixe par
# organe). Pour le rein fusionné de Phase 2 : testé sur 72 cas réels (36
# fold0 + 36 fold1) — keep_top_n=2 diffère du seuil relatif sur 2/72 cas
# seulement : 1 gain majeur (+0.048 Dice, -191mm HD95, Decision 49) et 1
# perte modeste (-0.037 Dice, Decision 47). Gain net sur la preuve
# disponible → RECOMMANDÉ, mais pas une garantie anatomique absolue comme
# keep_largest_only sur les organes singuliers déjà séparés de Phase 1
# (Decision 45) — à surveiller si de nouveaux cas révèlent un contre-exemple.
python src/evaluation/postprocessing.py --input-dir <predictions_brutes> \
    --output-dir <predictions_nettoyees> --classes "1,2" \
    --keep-top-n "1:2" --min-relative-size 0.10
    # --smooth-median-size 3 en option (lissage des contours, cf. guide,
    # testé synthétiquement seulement -- à valider empiriquement avant usage)

# Descripteurs anatomiques (volume mL, centroïde mm, + descripteurs cliniques
# dérivés du guide §3.5 si les rôles d'organe sont fournis explicitement :
# ratio tumeur/rein, localisation pôle sup/moy/inf, distance tumeur-bord du
# rein, dimensions + volume ellipsoïde prostatique, PSA density). Les rôles
# ne s'activent JAMAIS par coïncidence d'ID de classe (Decision 48 — bug
# corrigé où pipeline_main.py aurait silencieusement calculé un faux ratio
# "tumeur/rein" à partir des classes Phase 1 rate/rein_droit).
python src/evaluation/feature_extraction.py --input-dir <dossier_masques> \
    --classes "1:rein,2:tumeur" --output features.csv \
    --kidney-class 1 --tumor-class 2
    # --prostate-class <id> --psa-serique <ng/mL> pour les descripteurs prostate

# Visualisations par patient (guide §3.5/S19) : overlay 2D (3 coupes) +
# surfaces 3D (Marching Cubes, export .obj pour 3D Slicer). Voir Decision 51.
python src/evaluation/visualize_patient.py --image scan.nii.gz --mask masque.nii.gz \
    --classes "2:rein_droit,3:rein_gauche,14:vessie,15:prostate" \
    --output-dir figures_patient/ --export-obj
```

**Résultats clés (validation officielle, 2 folds, voir le journal de
décisions pour le détail complet par organe)** :
- **Phase 1** (multi-organe) : après post-traitement (CCA +
  `--keep-largest-only`), le HD95 du rein atteint l'objectif du guide
  (**< 5 mm**) dans les 2 folds et pour les 2 reins (3.1–5.0 mm, contre
  13.7–20.0 mm sur les prédictions brutes) — gain obtenu sans dégrader le Dice.
- **Phase 2** (rein+tumeur, fine-tuning KiTS) : fold0 et fold1 tous deux
  entraînés à 250 époques (Dice rein ≈0.93–0.95, tumeur ≈0.74–0.75 bruts).
  Après post-traitement (CCA + `--keep-top-n "1:2"`), le HD95 médian du rein
  descend à **3.7 mm** (fold1 ; sous l'objectif du guide), la moyenne restant
  tirée par quelques cas anatomiquement atypiques (hors-distribution,
  confirmés non corrigibles par post-traitement — voir Decision 49).

## Pipeline complet (`pipeline_main.py`)

Script end-to-end : un scan NIfTI en entrée → masque de segmentation + CSV de
descripteurs + log de décision de l'agent (JSON) en sortie. Enchaîne
agent adaptatif → segmentation (nnU-Net Phase 1, ensemble 2 folds) →
post-traitement → extraction de descripteurs, et chronomètre le temps total
(objectif guide : < 10 min/patient).

```bash
python src/pipeline_main.py --input scan.nii.gz --modality CT \
    --target-organ rein --output-dir resultats_patient/
```

**Validé end-to-end (Decision 50)** sur un cas réel (AMOS_amos_0001, vérité-terrain
disponible) : erreur relative médiane de **3.65 %** sur les volumes des 15
organes (ex. foie 1449.5 mL vs 1461.9 mL réel, estomac quasi exact). Temps
total mesuré : 15.5 min — dépasse l'objectif du guide (< 10 min, calibré pour
une RTX 3090 24 Go) sur cette machine (RTX 4050 laptop, 6 Go VRAM), limite
matérielle attendue et documentée, pas un défaut du pipeline.

## Résultat principal : gain de l'agent adaptatif vs pipeline statique

Objectif central du projet (guide, §7.2, Table 11 : *"Gain Dice ≥ +10 points sur
les scans difficiles"*). Protocole : sur des cas **jamais vus par aucun fold
d'entraînement** (`imagesTs`/`labelsTs`, confirmé via `splits_final.json`), un
bruit gaussien synthétique contrôlé (std=120 HU, seed déterministe par cas) est
ajouté, puis 3 branches sont comparées : brut, pipeline **statique**
(fenêtrage HU fixe par organe) et **agent adaptatif** (LLM réel, outils de
`agent_tools.py`). Déviation méthodologique assumée : le mirroring (TTA) du
prédicteur nnU-Net est désactivé sur ces runs (contrainte GPU, RTX 4050 6 Go) —
appliquée identiquement aux 3 branches, donc sans biais sur la comparaison
*relative* agent vs statique.

| Organe | Corpus (jeu held-out) | Gain Dice (moyenne) | p (t-test) | Significatif |
|---|---|---|---|---|
| Rein (droit+gauche, N=38 chacun) | AMOS/FLARE | +9,2 pts (droit +11,6 / gauche +6,8) | 0,0016 / 0,0080 | Oui |
| Prostate (N=29) | AMOS/FLARE | +46,6 pts | <0,0001 | Oui |
| Vessie (N=30) | AMOS/FLARE | +38,7 pts | <0,0001 | Oui |
| Tumeur rénale (N=31) | KiTS (Phase 2) | +10,6 pts | 0,0068 | Oui |
| Rein (N=31) | KiTS (Phase 2) | +1,7 pt | 0,191 | Non |

**Mécanisme identifié** : sous bruit, la fenêtre HU fixe du pipeline statique
peut tomber hors de l'intervalle de contraste réel du scan et effondrer
totalement la prédiction (ex. Dice médian prostate statique = 0,005) ; l'agent
choisit alors systématiquement une normalisation percentile **adaptative** à
l'histogramme réel, ce qui le garde proche du niveau "sans bruit". 4/5
combinaisons organe/corpus sont significatives ; la seule exception (rein sur
KiTS) est conservée et expliquée plutôt que masquée : ce jeu de cas ne montre
pas d'échec du pipeline statique à corriger, le gain n'a donc rien à récupérer
ici. Détail complet et figures : journal de décisions (Décisions 67/70/71).

## Dashboard interactif (`src/dashboard/app.py`)

Innovation du projet (autorisée explicitement, voir Decision 54) : interface
web locale (Streamlit) qui réunit, pour un patient issu de `pipeline_main.py`,
la vue 3D interactive (rotation/zoom, surfaces Marching Cubes), les coupes 2D
avec overlay, les descripteurs anatomiques et le log de décision de l'agent —
pour une démonstration du pipeline sans lire de fichiers bruts. Un onglet
« Lancer le pipeline » (Decision 56) permet aussi de traiter un nouveau scan
directement depuis l'interface, sans repasser par la ligne de commande.

```bash
streamlit run src/dashboard/app.py
```

### Captures d'écran

| Coupes 2D (overlay rein/tumeur) | Vue 3D (rein, tumeur, vessie, prostate) | Rapport patient |
|---|---|---|
| ![Coupes 2D](docs/screenshots/coupes_2d.png) | ![Vue 3D](docs/screenshots/vue_3d.png) | ![Rapport patient](docs/screenshots/rapport_patient.png) |
