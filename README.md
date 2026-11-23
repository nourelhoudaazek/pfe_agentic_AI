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
