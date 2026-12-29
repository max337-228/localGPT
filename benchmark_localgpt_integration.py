import os
from pathlib import Path
import shutil
import time
import tracemalloc
import warnings

warnings.filterwarnings("ignore")

from hyperbolic_retriever import build_hyperbolic_index, load_hyperbolic_retriever


def get_dir_size_kb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / 1024
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1024


if __name__ == "__main__":
    # Проверяем на реальной папке документации/кода (например, SOURCE_DOCUMENTS или сам репозиторий)
    target_docs = "SOURCE_DOCUMENTS" if Path("SOURCE_DOCUMENTS").exists() and any(Path("SOURCE_DOCUMENTS").iterdir()) else "."
    print(f"=== ИНТЕГРАЦИОННЫЙ ТЕСТ В localGPT НА ПАПКЕ: '{target_docs}' ===\n")

    # 1. Замер HyperTreeSearch (наш 8D движок)
    tracemalloc.start()
    t0 = time.perf_counter()
    htree_file = "hyperbolic_index.htree"
    build_hyperbolic_index(source_dir=target_docs, index_path=htree_file, dim=8, epochs=200)
    build_time = time.perf_counter() - t0

    retriever = load_hyperbolic_retriever(index_path=htree_file, top_k=3)
    _, peak_mem_kb = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    htree_disk_kb = get_dir_size_kb(Path(htree_file))

    print("\n--- Метрики HyperTreeSearch (8D Poincaré) в localGPT ---")
    print(f"Время индексации:          {build_time:.2f} сек")
    print(f"Размер индекса на диске:   {htree_disk_kb:.1f} КБ (один файл .htree)")
    print(f"Пиковая память Python:     {peak_mem_kb / 1024:.2f} МБ")

    # 2. Проверка совместимости с LangChain RetrievalQA (вызов .invoke())
    test_query = "How does document ingestion and retrieval work?"
    t_q = time.perf_counter()
    docs = retriever.retrieve(test_query)
    q_ms = (time.perf_counter() - t_q) * 1000

    print(f"\n--- Проверка LocalGPT Retriever.retrieve() ({q_ms:.2f} мс) ---")
    for i, d in enumerate(docs, 1):
        print(f"{i}. Источник: {d['source']} (dist={d['poincare_distance']}, score={d['score']})")
        print(f"   Фрагмент: {d['text'][:120].replace(chr(10), ' ')}...")

