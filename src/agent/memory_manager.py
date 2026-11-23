"""
memory_manager.py
====================
Mémoire vectorielle de l'agent (ChromaDB) -- phase 5 du guide (§3.2.3) :
"Si la stratégie est réussie (qualité >= seuil), le vecteur de
caractéristiques et la stratégie sont sauvegardés dans ChromaDB [...] Pour
un nouveau scan, on cherche les cas similaires [...] Si un cas similaire
existe avec une bonne décision -> on réutilise directement la stratégie."

Vecteur de caractéristiques (guide §3.2.3, exemple) :
    [SNR, artefact_métal (0/1), modalité (CT/IRM), organe_cible,
     remplissage_vessie, score_qualité]
Il n'est pas encodé numériquement à la main : il est transformé en une
courte description textuelle, puis encodée par un modèle d'embedding léger
(SentenceTransformer 'all-MiniLM-L6-v2', recommandé par le guide) -- ce qui
permet à ChromaDB de retrouver des cas "sémantiquement" proches (ex. "CT
rein bruit élevé" proche de "CT rein bruit fort") sans avoir à définir à la
main une métrique de distance sur des champs hétérogènes (catégoriels +
numériques).

Interface demandée par le guide (table des livrables, Mois 2) :
    save_decision(features, strategy, outcome)
    retrieve_similar(features, k=3)

ARCHITECTURE : AgentMemoryManager encapsule le client ChromaDB persistant +
le modèle d'embedding. Des fonctions de module (save_decision,
retrieve_similar) exposent une instance par défaut pour un usage simple
depuis preprocessing_agent.py, conformément à l'interface du guide.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

#racine du depot = 2 niveaux au-dessus de src/agent/memory_manager.py
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "agent_memory" / "chroma_db"
DEFAULT_COLLECTION = "preprocessing_decisions"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def _describe_features(features: dict) -> str:
    """
    Traduit le vecteur de caracteristiques du scan (guide §3.2.3) en une
    courte description textuelle, pour l'embedding semantique. Les champs
    absents sont ignores plutot que de planter -- un scan peut ne pas avoir
    toutes les mesures renseignees.
    """
    modality = features.get("modality", "modalite inconnue")
    organ = features.get("target_organ", "organe inconnu")
    parts = [f"{modality} {organ}"]

    snr = features.get("snr")
    if snr is not None:
        niveau = "bon" if snr > 20 else ("bruite" if snr < 10 else "moyen")
        parts.append(f"SNR={snr:.1f} ({niveau})")

    quality = features.get("quality_score")
    if quality is not None:
        parts.append(f"qualite={quality:.2f}")

    if features.get("metal_artifact"):
        severity = features.get("metal_severity", "present")
        parts.append(f"artefact metallique {severity}")

    bladder = features.get("bladder_filling_ratio")
    if bladder is not None:
        parts.append(f"remplissage vesical={bladder:.2f}")

    return " -- ".join(parts)


class AgentMemoryManager:
    """
    Memoire vectorielle persistante, une collection ChromaDB. Chaque
    document = une decision passee de l'agent (features -> strategie ->
    resultat), retrouvable par similarite semantique.
    """

    def __init__(self, db_path: Path = DEFAULT_DB_PATH,
                 collection_name: str = DEFAULT_COLLECTION,
                 embedding_model_name: str = EMBEDDING_MODEL_NAME):
        import chromadb
        from sentence_transformers import SentenceTransformer

        db_path = Path(db_path)
        db_path.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=str(db_path))
        self._collection = self._client.get_or_create_collection(name=collection_name)
        self._embedder = SentenceTransformer(embedding_model_name)

    def _encode(self, text: str) -> list:
        return self._embedder.encode(text, normalize_embeddings=True).tolist()

    def save_decision(self, features: dict, strategy: str, outcome: dict,
                       decision_id: Optional[str] = None) -> str:
        """
        Sauvegarde une decision reussie (features du scan + strategie
        choisie + resultat mesure) pour reutilisation future sur des cas
        similaires. Retourne l'identifiant du document cree.
        """
        description = _describe_features(features)
        if decision_id is None:
            decision_id = f"decision_{uuid.uuid4().hex[:12]}"

        #ChromaDB n'accepte que des metadonnees "plates" (str/int/float/bool) --
        #les champs non scalaires (ex. listes d'artefacts) sont ignores ici.
        metadata = {"strategy": strategy}
        metadata.update({f"feature_{k}": v for k, v in features.items()
                          if isinstance(v, (str, int, float, bool))})
        metadata.update({f"outcome_{k}": v for k, v in outcome.items()
                          if isinstance(v, (str, int, float, bool))})

        self._collection.add(
            ids=[decision_id],
            embeddings=[self._encode(description)],
            documents=[description],
            metadatas=[metadata],
        )
        return decision_id

    def retrieve_similar(self, features: dict, k: int = 3) -> list:
        """
        Cherche les k decisions passees les plus proches semantiquement du
        scan decrit par `features`. Retourne une liste de dicts
        {description, strategy, metadata, distance}, triee par similarite
        decroissante (distance croissante). Liste vide si la memoire est
        vide.
        """
        n_stored = self._collection.count()
        if n_stored == 0:
            return []

        description = _describe_features(features)
        results = self._collection.query(
            query_embeddings=[self._encode(description)],
            n_results=min(k, n_stored),
        )

        similar = []
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]
        for doc, meta, dist in zip(docs, metas, dists):
            similar.append({
                "description": doc,
                "strategy": meta.get("strategy"),
                "metadata": meta,
                "distance": float(dist),
            })
        return similar


#instance par defaut, creee paresseusement (chargement du modele d'embedding
#couteux -- on evite de le faire a l'import si le module n'est pas utilise)
_default_manager: Optional[AgentMemoryManager] = None


def _get_default_manager() -> AgentMemoryManager:
    global _default_manager
    if _default_manager is None:
        _default_manager = AgentMemoryManager()
    return _default_manager


def save_decision(features: dict, strategy: str, outcome: dict) -> str:
    """Interface simple demandee par le guide (Mois 2) -- utilise l'instance par defaut."""
    return _get_default_manager().save_decision(features, strategy, outcome)


def retrieve_similar(features: dict, k: int = 3) -> list:
    """Interface simple demandee par le guide (Mois 2) -- utilise l'instance par defaut."""
    return _get_default_manager().retrieve_similar(features, k=k)
