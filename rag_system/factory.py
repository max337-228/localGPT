import copy
import os
from pathlib import Path

from dotenv import load_dotenv


def _build_llm_client():
    """Create the LLM client and its config for the active LLM_BACKEND."""
    from rag_system.main import LLM_BACKEND, OLLAMA_CONFIG, WATSONX_CONFIG

    if LLM_BACKEND.lower() == "watsonx":
        from rag_system.utils.watsonx_client import WatsonXClient

        if not WATSONX_CONFIG["api_key"] or not WATSONX_CONFIG["project_id"]:
            raise ValueError("Watson X configuration incomplete.")

        client = WatsonXClient(
            api_key=WATSONX_CONFIG["api_key"],
            project_id=WATSONX_CONFIG["project_id"],
            url=WATSONX_CONFIG["url"],
        )
        return client, WATSONX_CONFIG

    from rag_system.utils.ollama_client import OllamaClient

    return OllamaClient(host=OLLAMA_CONFIG["host"]), OLLAMA_CONFIG


class _HyperbolicIndexingPipeline:
    """Drop-in замена LanceDB IndexingPipeline для веб-интерфейса и API на базе 8D шара Пуанкаре."""

    def __init__(self, default_table: str = "text_pages_v4"):
        self.default_table = default_table
        os.makedirs("index_store/htree", exist_ok=True)

    def run(self, file_paths, **kwargs):
        from hyperbolic_retriever import build_hyperbolic_index

        table_name = kwargs.get("table_name") or self.default_table
        htree_path = os.path.join("index_store", "htree", f"{table_name}.htree")

        # Определяем общую папку загруженных документов или индексируем список файлов
        paths = [Path(p) for p in file_paths if os.path.exists(p)]
        if not paths:
            return {"status": "empty", "nodes": 0}

        common_dir = str(paths[0].parent) if len(paths) == 1 else os.path.commonpath([str(p.parent) for p in paths])
        rag = build_hyperbolic_index(source_dir=common_dir, index_path=htree_path, dim=8, epochs=200)
        return {"status": "ok", "index_path": htree_path, "nodes": len(rag.engine.nodes)}


class _HyperbolicAgent:
    """Drop-in замена RAG Agent для веб-чата и REST API на базе 8D шара Пуанкаре."""

    def __init__(self, llm_client, llm_config, default_table: str = "text_pages_v4"):
        self.llm_client = llm_client
        self.llm_config = llm_config
        self.default_table = default_table

    def run(self, query: str, **kwargs):
        from hyperbolic_retriever import load_hyperbolic_retriever

        table_name = kwargs.get("table_name") or self.default_table
        htree_path = os.path.join("index_store", "htree", f"{table_name}.htree")
        top_k = int(kwargs.get("reranker_top_k", 5))

        if not os.path.exists(htree_path):
            return {
                "answer": "Индекс ещё не создан. Загрузите документы и нажмите Build Index.",
                "source_documents": [],
            }

        retriever = load_hyperbolic_retriever(index_path=htree_path, top_k=top_k)
        hits = retriever.retrieve(query)

        source_docs = [
            {
                "document_id": os.path.basename(h["source"]),
                "chunk_index": i,
                "text": h["text"],
                "score": h["score"],
                "poincare_distance": h["poincare_distance"],
            }
            for i, h in enumerate(hits)
        ]
        context_str = "\n\n".join(d["text"] for d in source_docs)

        try:
            prompt = f"Answer the question using ONLY the context below.\n\nContext:\n{context_str}\n\nQuestion: {query}"
            model_name = kwargs.get("model") or self.llm_config.get("generation_model", "")
            if hasattr(self.llm_client, "generate_completion"):
                resp = self.llm_client.generate_completion(prompt=prompt, model=model_name)
            elif hasattr(self.llm_client, "chat"):
                resp = self.llm_client.chat(messages=[{"role": "user", "content": prompt}], model=model_name)
            else:
                resp = self.llm_client.generate(prompt=prompt, model=model_name)
            answer_text = resp if isinstance(resp, str) else getattr(resp, "response", str(resp))
            if not answer_text or answer_text == "{}":
                raise RuntimeError("Offline")
        except Exception:
            answer_text = (
                f"[HyperTreeSearch 8D Poincaré Retrieval]\nTop match ({hits[0]['source']}, dist={hits[0]['poincare_distance']}):\n{hits[0]['text']}"
                if hits else "No matching documents found."
            )

        return {"answer": answer_text, "source_documents": source_docs}


def get_pipeline_config(mode: str = "hyperbolic") -> dict:
    """Return a deep copy of a pipeline profile."""
    from rag_system.main import PIPELINE_CONFIGS

    if mode == "hyperbolic":
        cfg = copy.deepcopy(PIPELINE_CONFIGS["default"])
        cfg["description"] = "HyperTreeSearch 8D Poincare Ball index (48x compression, zero LanceDB)"
        return cfg
    return copy.deepcopy(PIPELINE_CONFIGS.get(mode, PIPELINE_CONFIGS["default"]))


def get_agent(mode: str = "hyperbolic"):
    """Factory function to get an instance of the RAG agent."""
    load_dotenv()
    llm_client, llm_config = _build_llm_client()
    config = get_pipeline_config(mode)

    if mode == "hyperbolic":
        return _HyperbolicAgent(llm_client, llm_config, default_table=config["storage"]["text_table_name"])

    from rag_system.agent.loop import Agent

    return Agent(
        pipeline_configs=config,
        llm_client=llm_client,
        ollama_config=llm_config,
    )


def get_indexing_pipeline(mode: str = "hyperbolic"):
    """Factory function to get an instance of the Indexing Pipeline."""
    load_dotenv()
    config = get_pipeline_config(mode)

    if mode == "hyperbolic":
        return _HyperbolicIndexingPipeline(default_table=config["storage"]["text_table_name"])

    from rag_system.pipelines.indexing_pipeline import IndexingPipeline

    llm_client, llm_config = _build_llm_client()
    return IndexingPipeline(config, llm_client, llm_config)
