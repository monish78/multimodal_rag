import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from multimodal_rag import MultimodalRAG


class SimpleAudioEmbeddingModel:
    """
    Very lightweight audio embedding model for demo purposes.

    Expects each audio item to be a dict like those returned by 🤗 Datasets
    with keys `array` (1D waveform) and `sampling_rate`.
    Produces fixed-size embeddings by computing simple statistics.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def __call__(self, audios):
        feats = []
        for a in audios:
            arr = np.asarray(a["array"], dtype=np.float32)
            if arr.size == 0:
                stats = np.zeros(4, dtype=np.float32)
            else:
                stats = np.array(
                    [arr.mean(), arr.std(), arr.min(), arr.max()],
                    dtype=np.float32,
                )
            # Tile statistics to reach desired dimension
            v = np.tile(stats, self.dim // stats.size + 1)[: self.dim]
            feats.append(v)
        return np.stack(feats, axis=0)


class AudioTextModel:
    """
    Simple wrapper that uses a text embedding model (SentenceTransformer)
    for both audio *descriptions* and text queries so they live in the same space.
    """

    def __init__(self, base_model: SentenceTransformer) -> None:
        self.base_model = base_model

    def encode(self, items):
        # items are expected to be strings (audio descriptions or queries)
        return self.base_model.encode(items)


class SimpleVideoEmbeddingModel:
    """
    Very lightweight video embedding model for demo purposes.

    Designed to work with FiftyOne video samples from the
    `Voxel51/action100m_tiny_subset` dataset, where each item is a
    FiftyOne Sample. We compute a simple embedding from a few numeric
    metadata fields.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def __call__(self, videos):
        feats = []
        for sample in videos:
            # Extract simple numeric stats from the sample where available
            duration = float(getattr(sample, "full_video_duration", 0.0) or 0.0)
            view_count = float(getattr(sample, "view_count", 0.0) or 0.0)
            like_count = float(getattr(sample, "like_count", 0.0) or 0.0)
            tree_depth = float(getattr(sample, "tree_depth", 0.0) or 0.0)

            base = np.array(
                [duration, view_count, like_count, tree_depth], dtype=np.float32
            )
            # Log-scale heavy-tailed fields for stability
            base[1:] = np.log1p(base[1:])

            v = np.tile(base, self.dim // base.size + 1)[: self.dim]
            feats.append(v)
        return np.stack(feats, axis=0)


def main():
    # ------------------------------------------------------------------
    # Instantiate RAG and models
    # ------------------------------------------------------------------
    rag = MultimodalRAG(persist_directory="chroma_store")

    # Text and image models from SentenceTransformers.
    # You can replace these with any other embedding models you prefer.
    text_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    image_model = SentenceTransformer("sentence-transformers/clip-ViT-B-32")

    # We reuse the text model for audio descriptions, so audio and text
    # live in the same embedding space.
    audio_model = AudioTextModel(text_model)
    video_model = SimpleVideoEmbeddingModel(dim=384)

    # ------------------------------------------------------------------
    # Load sample data from Hugging Face
    # ------------------------------------------------------------------
    # 1) Text data (simple in-memory list)
    text_docs = [
        "A farmer inspecting bean plants for disease.",
        "Instructions for baking a chocolate cake.",
        "A person speaking into a microphone about machine learning.",
    ]

    # 2) Image data: use the small 'beans' image dataset
    beans = load_dataset("beans", split="train[:4]")
    image_items = [row["image"] for row in beans]
    image_docs = [
        f"Beans image with label {beans.features['labels'].int2str(row['labels'])}"
        for row in beans
    ]

    # 3) Audio data: simple textual descriptions that stand in for audio clips
    audio_docs = [
        "An audio clip of a farmer talking about how to keep bean plants healthy.",
        "An audio recording explaining a chocolate cake recipe.",
        "An audio lecture about machine learning fundamentals.",
        "Background farm sounds with people working in the field.",
    ]
    # We treat audio items as their textual descriptions for this demo.
    audio_items = list(audio_docs)

    # 4) Video data: small Action100M preview via FiftyOne + Hugging Face hub
    # Note: this requires the `fiftyone` extra and may take a bit to download.
    import fiftyone as fo
    from fiftyone.utils.huggingface import load_from_hub

    video_dataset = load_from_hub("Voxel51/action100m_tiny_subset", max_samples=4)
    video_samples = list(video_dataset)
    video_docs = [s.title or f"Action100M sample {i}" for i, s in enumerate(video_samples)]

    # ------------------------------------------------------------------
    # Embed everything into Chroma via our package
    # ------------------------------------------------------------------
    print("Embedding text...")
    rag.embed_text(text_docs, text_model)

    print("Embedding images...")
    rag.embed_images(image_items, image_model, documents=image_docs)

    print("Embedding audios...")
    rag.embed_audios(audio_items, audio_model, documents=audio_docs)

    print("Embedding videos...")
    rag.embed_videos(video_samples, video_model, documents=video_docs)

    # ------------------------------------------------------------------
    # Run a sample query across all modalities
    # ------------------------------------------------------------------
    query = "A farmer talking about how to grow healthy bean plants."
    print(f"\nQuery: {query}\n")

    results = rag.retrieve(
        query,
        text_model=text_model,
        image_model=image_model,  # CLIP can map text into the same space as images
        audio_model=audio_model,
        video_model=video_model,
        top_k_per_modality=3,
    )

    print("Top retrieved items across all modalities:")
    for r in results:
        print(
            f"[{r['modality']}] id={r['id']} distance={r['distance']:.4f} "
            f"document={r['document']!r}"
        )


if __name__ == "__main__":
    main()

