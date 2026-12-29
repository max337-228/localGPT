import ast
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import warnings

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "true"
warnings.filterwarnings("ignore")

import geoopt
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import torch
import torch.nn as nn

BUILTIN_IT_TREE = [
    ("Python", None, "Язык программирования Python и его экосистема библиотек"),
    ("DataScience", "Python", "Анализ данных, статистика, научные вычисления и ИИ"),
    ("TabularData", "DataScience", "Работа с таблицами, матрицами и многомерными массивами"),
    ("numpy", "TabularData", "Быстрые многомерные массивы и линейная алгебра в Python"),
    ("pandas", "TabularData", "Анализ табличных данных, CSV, Excel и временных рядов"),
    ("DeepLearning", "DataScience", "Глубокое обучение, нейросети, тензоры и градиентный спуск"),
    ("pytorch", "DeepLearning", "Фреймворк нейронных сетей с динамическим графом и GPU"),
    ("geoopt", "DeepLearning", "Риманова оптимизация и нейросети на шаре Пуанкаре"),
    ("WebBackend", "Python", "Разработка серверов, REST API и сетевых приложений"),
    ("fastapi", "WebBackend", "Быстрый асинхронный веб-фреймворк для REST API"),
    ("Testing", "Python", "Модульное тестирование и проверка качества кода"),
    ("pytest", "Testing", "Популярный фреймворк для написания юнит-тестов в Python"),
]

class _PoincareProjector(nn.Module):
    """Проектор из касательного пространства в шар Пуанкаре с Norm Clipping."""

    def __init__(self, in_dim: int, out_dim: int, c: float = 1.0, max_norm: float = 4.0):
        super().__init__()
        self.manifold = geoopt.PoincareBall(c=c, learnable=True)
        self.max_norm = max_norm
        hidden_dim = max(64, out_dim * 4)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tangent = self.net(x)
        norms = torch.norm(tangent, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        tangent = tangent * torch.clamp(self.max_norm / norms, max=1.0)
        return self.manifold.expmap0(tangent)

class HyperTreeSearch:
    """Гиперболический RAG-движок с поддержкой кросс-папочных связей и Coarse-to-Fine поиска."""

    def __init__(
        self,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        target_dim: int = 8,
        curvature: float = 1.0,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.encoder = SentenceTransformer(model_name, device=self.device)
        self.target_dim = target_dim
        self.curvature = curvature

        self.nodes: List[Dict] = []
        self.edges: List[Tuple[int, int]] = []
        self.cross_edges: List[Tuple[int, int]] = []  # Кросс-папочные связи (импорты)
        self.raw_embs: Optional[torch.Tensor] = None
        self.projector: Optional[_PoincareProjector] = None
        self.index_vectors: Optional[torch.Tensor] = None
        self.raw_size_kb: float = 0.0
        self.compressed_size_kb: float = 0.0

    def _add_node(self, title: str, text: str, path: str, node_type: str, depth: int) -> int:
        idx = len(self.nodes)
        self.nodes.append({
            "id": idx,
            "title": title,
            "text": text,
            "path": path,
            "type": node_type,
            "depth": depth,
        })
        return idx

    def _parse_markdown(self, file_path: Path, parent_id: int, base_depth: int):
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        lines = content.splitlines()
        stack = [(0, parent_id)]
        curr_title = file_path.name
        curr_lines = []
        curr_level = 0

        def flush_section():
            nonlocal curr_lines
            body = "\n".join(curr_lines).strip()
            if body or curr_title != file_path.name:
                while len(stack) > 1 and stack[-1][0] >= curr_level:
                    stack.pop()
                p_id = stack[-1][1]
                node_id = self._add_node(
                    title=f"{file_path.name} -> {curr_title}",
                    text=f"{curr_title}: {body[:800]}",
                    path=str(file_path),
                    node_type="markdown_section",
                    depth=base_depth + len(stack),
                )
                self.edges.append((p_id, node_id))
                stack.append((curr_level, node_id))
            curr_lines = []

        for line in lines:
            match = re.match(r"^(#{1,4})\s+(.+)", line)
            if match:
                flush_section()
                curr_level = len(match.group(1))
                curr_title = match.group(2).strip()
            else:
                curr_lines.append(line)
        flush_section()

    def _parse_python(self, file_path: Path, parent_id: int, base_depth: int) -> List[str]:
        """Парсит AST файла и возвращает список импортируемых модулей для кросс-папочных связей."""
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        imports = []
        try:
            tree = ast.parse(content)
        except SyntaxError:
            return imports

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name.split(".")[-1])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.append(node.module.split(".")[-1])
                for alias in node.names:
                    imports.append(alias.name.split(".")[-1])

        for item in tree.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(item) or "Function"
                node_id = self._add_node(
                    title=f"{file_path.name} :: def {item.name}()",
                    text=f"Python function {item.name} in {file_path.name}: {doc[:600]}",
                    path=str(file_path),
                    node_type="py_function",
                    depth=base_depth + 1,
                )
                self.edges.append((parent_id, node_id))
            elif isinstance(item, ast.ClassDef):
                doc = ast.get_docstring(item) or "Class"
                class_id = self._add_node(
                    title=f"{file_path.name} :: class {item.name}",
                    text=f"Python class {item.name} in {file_path.name}: {doc[:600]}",
                    path=str(file_path),
                    node_type="py_class",
                    depth=base_depth + 1,
                )
                self.edges.append((parent_id, class_id))

        return list(set(imports))

    def index_builtin_demo(self, epochs: int = 300) -> Dict:
        self.nodes.clear()
        self.edges.clear()
        self.cross_edges.clear()
        name_to_id, depths = {}, {}

        for name, parent, desc in BUILTIN_IT_TREE:
            d = 0 if parent is None else depths[parent] + 1
            depths[name] = d
            idx = self._add_node(
                title=name,
                text=f"{name}: {desc}",
                path=f"python/{parent}/{name}" if parent else "python",
                node_type="category" if d < 3 else "library",
                depth=d,
            )
            name_to_id[name] = idx
            if parent is not None:
                self.edges.append((name_to_id[parent], idx))

        return self._fit_embeddings(epochs=epochs)

    def index_folder(self, folder_path: str, link_imports: bool = True, epochs: int = 300) -> Dict:
        """Индексирует папку, строит дерево и связывает кросс-папочные импорты AST."""
        root = Path(folder_path).resolve()
        if not root.exists():
            raise FileNotFoundError(f"Папка не найдена: {root}")

        self.nodes.clear()
        self.edges.clear()
        self.cross_edges.clear()
        path_to_id = {}
        module_stem_to_id = {}
        pending_imports: List[Tuple[int, List[str]]] = []

        root_id = self._add_node(f"{root.name}/", f"Root folder {root.name}", str(root), "folder", 0)
        path_to_id[root] = root_id
        ignore_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules", ".idea", ".vscode"}

        for curr_root, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in ignore_dirs and not d.startswith(".")]
            curr_p = Path(curr_root)
            parent_id = path_to_id[curr_p]
            curr_depth = self.nodes[parent_id]["depth"]

            for d in dirs:
                d_p = curr_p / d
                d_id = self._add_node(f"{d}/", f"Directory {d}", str(d_p), "folder", curr_depth + 1)
                path_to_id[d_p] = d_id
                self.edges.append((parent_id, d_id))

            for f in files:
                f_p = curr_p / f
                ext = f_p.suffix.lower()
                if ext in {".md", ".txt", ".py", ".rst", ".json"}:
                    content = f_p.read_text(encoding="utf-8", errors="ignore")[:800]
                    f_id = self._add_node(f, f"File {f}: {content}", str(f_p), "file", curr_depth + 1)
                    self.edges.append((parent_id, f_id))
                    if ext == ".md":
                        self._parse_markdown(f_p, f_id, curr_depth + 1)
                    elif ext == ".py":
                        module_stem_to_id[f_p.stem] = f_id
                        imps = self._parse_python(f_p, f_id, curr_depth + 1)
                        if imps:
                            pending_imports.append((f_id, imps))

        # Добавляем кросс-папочные рёбра по импортам (превращаем дерево в DAG)
        if link_imports:
            for src_id, imp_names in pending_imports:
                for mod_name in imp_names:
                    if mod_name in module_stem_to_id:
                        dst_id = module_stem_to_id[mod_name]
                        if dst_id != src_id:
                            self.edges.append((src_id, dst_id))
                            self.cross_edges.append((src_id, dst_id))

        if len(self.nodes) < 2:
            raise ValueError("Слишком мало файлов (.md, .py, .txt) для индексации.")

        return self._fit_embeddings(epochs=epochs)

    def _fit_embeddings(self, epochs: int = 300) -> Dict:
        texts = [n["text"] for n in self.nodes]
        self.raw_embs = self.encoder.encode(texts, convert_to_tensor=True).clone().detach()
        in_dim = self.raw_embs.shape[1]

        self.projector = _PoincareProjector(in_dim, self.target_dim, c=self.curvature).to(self.device)

        if len(self.edges) > 0:
            optimizer = torch.optim.AdamW(self.projector.parameters(), lr=0.005, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

            edges_t = torch.tensor(self.edges, dtype=torch.long, device=self.device)
            rev_edges = torch.stack([edges_t[:, 1], edges_t[:, 0]], dim=1)
            all_edges = torch.cat([edges_t, rev_edges], dim=0)
            num_nodes = len(self.nodes)
            k_neg = min(12, num_nodes - 1)

            self.projector.train()
            for _ in range(epochs):
                optimizer.zero_grad()
                z = self.projector(self.raw_embs)
                u, v = all_edges[:, 0], all_edges[:, 1]
                neg_v = torch.randint(0, num_nodes, (len(all_edges), k_neg), device=self.device)

                pos_d = self.projector.manifold.dist(z[u], z[v]).unsqueeze(1)
                neg_d = self.projector.manifold.dist(z[u].unsqueeze(1), z[neg_v])

                logits = -torch.cat([pos_d, neg_d], dim=1)
                targets = torch.zeros(len(all_edges), dtype=torch.long, device=self.device)
                loss = nn.CrossEntropyLoss()(logits, targets)
                loss.backward()
                optimizer.step()
                scheduler.step()

        self.projector.eval()
        with torch.no_grad():
            self.index_vectors = self.projector(self.raw_embs)

        self.raw_size_kb = self.raw_embs.numel() * 4 / 1024
        self.compressed_size_kb = self.index_vectors.numel() * 4 / 1024
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "cross_folder_edges": len(self.cross_edges),
            "raw_kb": round(self.raw_size_kb, 2),
            "comp_kb": round(self.compressed_size_kb, 2),
            "ratio": round(in_dim / self.target_dim, 1),
            "curvature": round(float(self.projector.manifold.c.item()), 3),
        }

    @torch.no_grad()
    def search(self, query: str, top_k: int = 5, rerank: bool = True, shortlist_k: int = 50) -> List[Dict]:
        """Двухэтапный поиск: быстрый отбор Top-50 в 8D Пуанкаре + точный реранкинг."""
        if self.index_vectors is None:
            return []
        q_emb = self.encoder.encode([query], convert_to_tensor=True).clone().detach()
        q_hyp = self.projector(q_emb)
        dists = self.projector.manifold.dist(q_hyp, self.index_vectors).squeeze(0).cpu().numpy()

        q_words = set(re.findall(r"\w{3,}", query.lower()))
        coarse_scores = []
        for idx, d in enumerate(dists):
            title_words = set(re.findall(r"\w{3,}", self.nodes[idx]["title"].lower()))
            overlap = len(q_words & title_words)
            coarse_scores.append(float(d) - 0.25 * overlap)

        candidates = np.argsort(coarse_scores)[: min(shortlist_k, len(self.nodes))]

        # Если включён реранкинг и доступны полные векторы — уточняем порядок в Топ-50
        if rerank and self.raw_embs is not None and len(candidates) > 1:
            cand_raw = self.raw_embs[candidates]
            cand_norm = cand_raw / cand_raw.norm(dim=1, keepdim=True).clamp(min=1e-8)
            q_norm = q_emb / q_emb.norm(dim=1, keepdim=True).clamp(min=1e-8)
            cos_sim = torch.mm(q_norm, cand_norm.T).squeeze(0).cpu().numpy()
            reranked_order = np.argsort(-cos_sim)
            best_idx = [candidates[i] for i in reranked_order[:top_k]]
        else:
            best_idx = candidates[:top_k]

        return [
            {
                "title": self.nodes[i]["title"],
                "distance": round(float(dists[i]), 3),
                "type": self.nodes[i]["type"],
                "path": self.nodes[i]["path"],
                "snippet": self.nodes[i]["text"][:220].replace("\n", " "),
            }
            for i in best_idx
        ]
