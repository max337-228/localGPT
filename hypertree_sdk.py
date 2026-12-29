import os
import time
from typing import Dict, List
import warnings

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "true"
warnings.filterwarnings("ignore")

from hypertree import HyperTreeSearch, _PoincareProjector
import torch

class HyperbolicRAG:
    """Developer SDK для сжатого RAG-поиска в пространстве Пуанкаре."""
    def ingest_table(self, filepath: str, epochs: int = 300) -> Dict:
        """Универсальный загрузчик иерархий из стандартных CSV или JSON файлов.

        Ожидаемые поля: id, parent_id, title, text
        """
        import csv
        import json
        from pathlib import Path

        t0 = time.perf_counter()
        p = Path(filepath)
        records = []

        if p.suffix.lower() == ".json":
            records = json.loads(p.read_text(encoding="utf-8"))
        elif p.suffix.lower() == ".csv":
            with p.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                records = list(reader)
        else:
            raise ValueError("Поддерживаются только форматы .csv и .json")

        self.engine.nodes.clear()
        self.engine.edges.clear()
        ext_to_idx = {}

        for rec in records:
            ext_id = str(rec["id"]).strip()
            title = str(rec.get("title", ext_id)).strip()
            text = str(rec.get("text", title)).strip()
            idx = self.engine._add_node(
                title=f"{ext_id}: {title}" if ext_id != title else title,
                text=f"{title}. {text[:800]}",
                path=ext_id,
                node_type="table_record",
                depth=1,
            )
            ext_to_idx[ext_id] = idx

        for rec in records:
            ext_id = str(rec["id"]).strip()
            pid = rec.get("parent_id")
            if pid is not None and str(pid).strip() in ext_to_idx:
                self.engine.edges.append((ext_to_idx[str(pid).strip()], ext_to_idx[ext_id]))

        stats = self.engine._fit_embeddings(epochs=epochs)
        stats["build_time_sec"] = round(time.perf_counter() - t0, 2)
        return stats

    def __init__(
        self,
        dim: int = 8,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        curvature: float = 1.0,
    ):
        self.engine = HyperTreeSearch(
            model_name=model_name,
            target_dim=dim,
            curvature=curvature,
        )
        self.model_name = model_name
        self.dim = dim

    def ingest_folder(self, folder_path: str, link_imports: bool = True, epochs: int = 300) -> Dict:
        t0 = time.perf_counter()
        stats = self.engine.index_folder(folder_path, link_imports=link_imports, epochs=epochs)
        stats["build_time_sec"] = round(time.perf_counter() - t0, 2)
        return stats

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict]:
        return self.engine.search(query, top_k=top_k)

    def get_context(self, query: str, top_k: int = 4, max_chars: int = 2000) -> str:
        """Готовый текстовый контекст для вставки в промпт любой LLM."""
        hits = self.retrieve(query, top_k=top_k)
        chunks, total_len = [], 0
        for h in hits:
            block = f"[Источник: {h['title']} | Путь: {h['path']}]\n{h['snippet']}"
            if total_len + len(block) > max_chars:
                break
            chunks.append(block)
            total_len += len(block)
        return "\n\n---\n\n".join(chunks)

    def save(self, filepath: str):
        if self.engine.index_vectors is None:
            raise RuntimeError("Индекс пуст. Сначала вызовите ingest_folder().")
        torch.save(
            {
                "dim": self.dim,
                "model_name": self.model_name,
                "curvature": float(self.engine.projector.manifold.c.item()),
                "state_dict": self.engine.projector.state_dict(),
                "index_vectors": self.engine.index_vectors.cpu(),
                "nodes": self.engine.nodes,
                "edges": self.engine.edges,
            },
            filepath,
        )

    @classmethod
    def load(cls, filepath: str) -> "HyperbolicRAG":
        data = torch.load(filepath, map_location="cpu")
        instance = cls(dim=data["dim"], model_name=data["model_name"], curvature=data["curvature"])
        in_dim = data["state_dict"]["net.0.weight"].shape[1]
        projector = _PoincareProjector(in_dim, data["dim"], c=data["curvature"]).to(instance.engine.device)
        projector.load_state_dict(data["state_dict"])
        projector.eval()

        instance.engine.projector = projector
        instance.engine.index_vectors = data["index_vectors"].to(instance.engine.device)
        instance.engine.nodes = data["nodes"]
        instance.engine.edges = data["edges"]
        return instance
