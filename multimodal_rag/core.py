import pickle
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import faiss  # type: ignore

    _FAISS_AVAILABLE = True
except Exception:  # pragma: no cover
    faiss = None
    _FAISS_AVAILABLE = False


def _as_float32_2d(arr: Any) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim == 1:
        out = out.reshape(1, -1)
    if out.ndim != 2:
        raise ValueError(f"Expected embeddings of shape (batch, dim), got {out.shape}.")
    return out


class _ModalityStore:
    def __init__(self, root: Path, name: str) -> None:
        self.root = root
        self.name = name

        self.index_path = self.root / f"{self.name}.faiss"
        self.meta_path = self.root / f"{self.name}.pkl"

        self.dim: Optional[int] = None
        self.next_int_id: int = 1
        self.id_str_to_int: Dict[str, int] = {}
        self.id_int_to_str: Dict[int, str] = {}
        self.documents: Dict[int, str] = {}
        self.metadatas: Dict[int, Dict[str, Any]] = {}

        self.vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.ids_int: np.ndarray = np.zeros((0,), dtype=np.int64)

        self._faiss_index = None
        self._load()

    def _load(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

        if self.meta_path.exists():
            with self.meta_path.open("rb") as f:
                data = pickle.load(f)

            self.dim = data.get("dim")
            self.next_int_id = int(data.get("next_int_id", 1))
            self.id_str_to_int = dict(data.get("id_str_to_int", {}))
            self.id_int_to_str = dict(data.get("id_int_to_str", {}))
            self.documents = dict(data.get("documents", {}))
            self.metadatas = dict(data.get("metadatas", {}))

            self.vectors = np.asarray(
                data.get("vectors", np.zeros((0, 0), dtype=np.float32)),
                dtype=np.float32,
            )
            self.ids_int = np.asarray(
                data.get("ids_int", np.zeros((0,), dtype=np.int64)),
                dtype=np.int64,
            )

            if self.vectors.ndim != 2:
                raise ValueError(f"Corrupt vectors in {self.meta_path}")
            if self.ids_int.ndim != 1 or self.ids_int.shape[0] != self.vectors.shape[0]:
                raise ValueError(f"Corrupt ids_int in {self.meta_path}")

        if _FAISS_AVAILABLE and self.dim is not None:
            if self.index_path.exists():
                self._faiss_index = faiss.read_index(str(self.index_path))
            else:
                self._rebuild_faiss()

    def _persist(self) -> None:
        data = {
            "dim": self.dim,
            "next_int_id": self.next_int_id,
            "id_str_to_int": self.id_str_to_int,
            "id_int_to_str": self.id_int_to_str,
            "documents": self.documents,
            "metadatas": self.metadatas,
            "vectors": self.vectors,
            "ids_int": self.ids_int,
        }
        with self.meta_path.open("wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

        if _FAISS_AVAILABLE and self._faiss_index is not None:
            faiss.write_index(self._faiss_index, str(self.index_path))

    def _rebuild_faiss(self) -> None:
        if not _FAISS_AVAILABLE or self.dim is None:
            return
        base = faiss.IndexFlatL2(int(self.dim))
        index = faiss.IndexIDMap2(base)
        if self.vectors.shape[0] > 0:
            index.add_with_ids(self.vectors, self.ids_int)
        self._faiss_index = index

    def _ensure_dim(self, vectors: np.ndarray) -> None:
        if self.dim is None:
            self.dim = int(vectors.shape[1])
            if _FAISS_AVAILABLE:
                self._rebuild_faiss()
        elif int(vectors.shape[1]) != int(self.dim):
            raise ValueError(
                f"Embedding dimension mismatch for '{self.name}': expected {self.dim}, got {vectors.shape[1]}"
            )

    def _allocate_int_ids(self, ids: Sequence[str]) -> np.ndarray:
        out: List[int] = []
        for s in ids:
            if s in self.id_str_to_int:
                raise ValueError(f"Duplicate id: {s}")
            i = int(self.next_int_id)
            self.next_int_id += 1
            self.id_str_to_int[s] = i
            self.id_int_to_str[i] = s
            out.append(i)
        return np.asarray(out, dtype=np.int64)

    def add(
        self,
        ids: Sequence[str],
        vectors: np.ndarray,
        documents: Sequence[str],
        metadatas: Sequence[Dict[str, Any]],
    ) -> None:
        vectors = _as_float32_2d(vectors)
        self._ensure_dim(vectors)

        if len(ids) != vectors.shape[0]:
            raise ValueError("Length of ids must match number of vectors.")
        if len(documents) != vectors.shape[0]:
            raise ValueError("Length of documents must match number of vectors.")
        if len(metadatas) != vectors.shape[0]:
            raise ValueError("Length of metadatas must match number of vectors.")

        ids_int = self._allocate_int_ids(ids)

        for j, iid in enumerate(ids_int.tolist()):
            self.documents[iid] = documents[j]
            self.metadatas[iid] = dict(metadatas[j])

        if self.vectors.size == 0:
            self.vectors = vectors.copy()
        else:
            self.vectors = np.vstack([self.vectors, vectors])
        self.ids_int = np.concatenate([self.ids_int, ids_int])

        if _FAISS_AVAILABLE:
            if self._faiss_index is None:
                self._rebuild_faiss()
            if self._faiss_index is not None:
                self._faiss_index.add_with_ids(vectors, ids_int)

        self._persist()

    def search(self, query_vector: np.ndarray, top_k: int) -> List[Tuple[str, float]]:
        if self.vectors.shape[0] == 0:
            return []

        q = _as_float32_2d(query_vector)
        if q.shape[0] != 1:
            raise ValueError("Query must be a single vector.")
        if self.dim is not None and q.shape[1] != int(self.dim):
            raise ValueError(
                f"Query dim mismatch for '{self.name}': expected {self.dim}, got {q.shape[1]}"
            )

        k = min(int(top_k), int(self.vectors.shape[0]))
        if k <= 0:
            return []

        if _FAISS_AVAILABLE:
            if self._faiss_index is None:
                self._rebuild_faiss()
            if self._faiss_index is not None:
                dists, ids = self._faiss_index.search(q, k)
                out: List[Tuple[str, float]] = []
                for dist, iid in zip(dists[0].tolist(), ids[0].tolist()):
                    if int(iid) == -1:
                        continue
                    sid = self.id_int_to_str.get(int(iid))
                    if sid is None:
                        continue
                    out.append((sid, float(dist)))
                return out

        diff = self.vectors - q[0]
        dists = np.einsum("ij,ij->i", diff, diff)
        order = np.argsort(dists)[:k]
        return [
            (self.id_int_to_str[int(self.ids_int[i])], float(dists[i])) for i in order
        ]

    def get_doc_meta(self, id_str: str) -> Tuple[str, Dict[str, Any]]:
        iid = self.id_str_to_int.get(id_str)
        if iid is None:
            raise KeyError(id_str)
        return self.documents.get(iid, ""), self.metadatas.get(iid, {})


class MultimodalRAG:
    """
    Lightweight multimodal RAG wrapper around a local FAISS/NumPy vector store.

    Each modality is stored in its own collection so that you can use
    different embedding models (and hence different embedding dimensions)
    per modality.

    The embed_* methods accept arbitrary model objects. A model is expected
    to either:
    - expose an `.encode(batch)` method, or
    - be directly callable `model(batch)`
    returning a 2D array-like of shape (batch_size, dim).
    """

    def __init__(
        self,
        persist_directory: str = "vector_store",
        collection_prefix: str = "mmrag",
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.collection_prefix = collection_prefix

        # Lazily created stores per modality
        self._stores: Dict[str, _ModalityStore] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _get_store(self, modality: str) -> _ModalityStore:
        name = f"{self.collection_prefix}_{modality}"
        if modality not in self._stores:
            self._stores[modality] = _ModalityStore(self.persist_directory, name=name)
        return self._stores[modality]

    @staticmethod
    def _encode_batch(model: Any, items: Sequence[Any]) -> np.ndarray:
        if hasattr(model, "encode"):
            embeddings = model.encode(items)
        elif callable(model):
            embeddings = model(items)
        else:
            raise TypeError(
                "Embedding model must be callable or expose an `.encode(batch)` method."
            )

        return _as_float32_2d(embeddings)

    @staticmethod
    def _ensure_ids(n: int, ids: Optional[Sequence[str]]) -> List[str]:
        if ids is not None:
            if len(ids) != n:
                raise ValueError("Length of ids must match length of data.")
            return list(ids)
        return [str(uuid.uuid4()) for _ in range(n)]

    @staticmethod
    def _ensure_metadatas(
        n: int, metadatas: Optional[Sequence[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        if metadatas is not None:
            if len(metadatas) != n:
                raise ValueError("Length of metadatas must match length of data.")
            return [dict(m) for m in metadatas]
        return [{} for _ in range(n)]

    # ------------------------------------------------------------------
    # Public embed methods
    # ------------------------------------------------------------------
    def embed_text(
        self,
        texts: Sequence[str],
        model: Any,
        *,
        ids: Optional[Sequence[str]] = None,
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[str]:
        """Embed text documents and store them in the local vector store."""
        if not texts:
            return []

        embeddings = self._encode_batch(model, texts)
        n = len(texts)
        ids_list = self._ensure_ids(n, ids)
        metas = self._ensure_metadatas(n, metadatas)

        store = self._get_store("text")
        store.add(ids=ids_list, vectors=embeddings, documents=list(texts), metadatas=metas)
        return ids_list

    def embed_images(
        self,
        images: Sequence[Any],
        model: Any,
        *,
        ids: Optional[Sequence[str]] = None,
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
        documents: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """
        Embed images and store them in the local vector store.

        `images` can be any type your embedding model accepts (e.g. PIL.Image).
        `documents` is an optional parallel list of textual descriptions that
        will be stored as `documents` (useful for debugging and retrieval).
        """
        if not images:
            return []

        embeddings = self._encode_batch(model, images)
        n = len(images)
        ids_list = self._ensure_ids(n, ids)
        metas = self._ensure_metadatas(n, metadatas)

        if documents is not None:
            if len(documents) != n:
                raise ValueError("Length of documents must match length of images.")
            docs = list(documents)
        else:
            docs = [f"image_{i}" for i in range(n)]

        store = self._get_store("image")
        store.add(ids=ids_list, vectors=embeddings, documents=docs, metadatas=metas)
        return ids_list

    def embed_audios(
        self,
        audios: Sequence[Any],
        model: Any,
        *,
        ids: Optional[Sequence[str]] = None,
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
        documents: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """
        Embed audio samples and store them in the local vector store.

        `audios` can be any type your embedding model accepts (e.g. dicts
        from 🤗 Datasets with `array` and `sampling_rate`).
        """
        if not audios:
            return []

        embeddings = self._encode_batch(model, audios)
        n = len(audios)
        ids_list = self._ensure_ids(n, ids)

        metas = self._ensure_metadatas(n, metadatas)
        if documents is not None:
            if len(documents) != n:
                raise ValueError("Length of documents must match length of audios.")
            docs = list(documents)
        else:
            docs = [f"audio_{i}" for i in range(n)]

        store = self._get_store("audio")
        store.add(ids=ids_list, vectors=embeddings, documents=docs, metadatas=metas)
        return ids_list

    def embed_videos(
        self,
        videos: Sequence[Any],
        model: Any,
        *,
        ids: Optional[Sequence[str]] = None,
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
        documents: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """
        Embed videos and store them in the local vector store.

        `videos` can be any type your embedding model accepts (e.g. NumPy
        arrays of frames, custom objects, or FiftyOne samples).
        """
        if not videos:
            return []

        embeddings = self._encode_batch(model, videos)
        n = len(videos)
        ids_list = self._ensure_ids(n, ids)
        metas = self._ensure_metadatas(n, metadatas)

        if documents is not None:
            if len(documents) != n:
                raise ValueError("Length of documents must match length of videos.")
            docs = list(documents)
        else:
            docs = [f"video_{i}" for i in range(n)]

        store = self._get_store("video")
        store.add(ids=ids_list, vectors=embeddings, documents=docs, metadatas=metas)
        return ids_list

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        *,
        text_model: Optional[Any] = None,
        image_model: Optional[Any] = None,
        audio_model: Optional[Any] = None,
        video_model: Optional[Any] = None,
        top_k_per_modality: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve nearest neighbors across all modalities for a text query.

        For each modality for which you provide a model, this method:
        - encodes the text query into that modality's embedding space, and
        - runs a similarity search in the corresponding collection.

        This works naturally for cross-modal models like CLIP (text+image).
        For unimodal models (e.g. pure audio encoder), you can instead pass a
        wrapper that knows how to turn text into the correct embedding space.

        Returns a flat list of results sorted by ascending distance, each
        entry having:
        - `id`, `document`, `metadata`, `distance`, and `modality`.
        """
        results: List[Dict[str, Any]] = []

        def _query_modality(
            modality: str,
            model: Any,
        ) -> None:
            store = self._get_store(modality)
            q_emb = self._encode_batch(model, [query])[0]
            hits = store.search(q_emb, top_k=top_k_per_modality)
            for sid, dist in hits:
                doc, meta = store.get_doc_meta(sid)
                results.append(
                    {
                        "id": sid,
                        "document": doc,
                        "metadata": meta,
                        "distance": dist,
                        "modality": modality,
                    }
                )

        if text_model is not None:
            _query_modality("text", text_model)
        if image_model is not None:
            _query_modality("image", image_model)
        if audio_model is not None:
            _query_modality("audio", audio_model)
        if video_model is not None:
            _query_modality("video", video_model)

        # Lower distance is better
        results.sort(key=lambda r: r["distance"])
        return results

