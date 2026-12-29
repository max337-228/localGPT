from pathlib import Path
from typing import Dict, List
from hypertree_sdk import HyperbolicRAG


class HyperTreeLocalGPTRetriever:
    """Нативный Drop-in адаптер HyperTreeSearch (8D Шар Пуанкаре) для LocalGPT."""

    def __init__(self, rag_engine: HyperbolicRAG, top_k: int = 4):
        self.rag_engine = rag_engine
        self.top_k = top_k

    def retrieve(self, query: str) -> List[Dict]:
        """Возвращает релевантные чанки в формате LocalGPT retrieval pipeline."""
        hits = self.rag_engine.retrieve(query, top_k=self.top_k)
        return [
            {
                "text": f"[{h['title']}]\n{h['snippet']}",
                "source": h["path"],
                "score": round(1.0 / (1.0 + h["distance"]), 4),
                "poincare_distance": h["distance"],
                "node_type": h["type"],
            }
            for h in hits
        ]


def build_hyperbolic_index(
    source_dir: str = ".",
    index_path: str = "hyperbolic_index.htree",
    dim: int = 8,
    epochs: int = 200,
) -> HyperbolicRAG:
    """Индексирует папку с документами/кодом в 8-мерный шар Пуанкаре и сохраняет .htree."""
    rag = HyperbolicRAG(dim=dim, model_name="all-MiniLM-L6-v2")
    stats = rag.ingest_folder(source_dir, link_imports=True, epochs=epochs)
    rag.save(index_path)
    print(f"[HyperTreeSearch] Индекс построен: {stats}")
    return rag


def load_hyperbolic_retriever(
    index_path: str = "hyperbolic_index.htree", top_k: int = 4
) -> HyperTreeLocalGPTRetriever:
    """Загружает компактный .htree индекс без LanceDB и возвращает ретривер."""
    if not Path(index_path).exists():
        raise FileNotFoundError(
            f"Индекс {index_path} не найден. Сначала запустите индексацию!"
        )
    rag = HyperbolicRAG.load(index_path)
    return HyperTreeLocalGPTRetriever(rag_engine=rag, top_k=top_k)



