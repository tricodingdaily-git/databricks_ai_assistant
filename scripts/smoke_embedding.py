from config.settings import settings
from embedding.local import SentenceTransformerEmbedder

embedder = SentenceTransformerEmbedder(settings.model_name, settings.batch_size, settings.model_revision)
vectors = embedder.encode(["CPU embedding smoke check"])
print(f"model={embedder.model_version} shape={vectors.shape} norm={float((vectors[0] ** 2).sum() ** 0.5):.6f}")
