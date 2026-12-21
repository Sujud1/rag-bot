"""Calibrate the relevance threshold for EACH index, from real scores.

Why not one fixed number? Cosine scores aren't absolute: they depend on the
embedding model, the document's style and the question's wording. On the
Wikipedia sample, unrelated questions scored <= 0.27, so 0.30 looked safe;
on a research paper, perfectly reasonable questions like "What are the main
results?" scored 0.28-0.30, and the fixed threshold threw them away.

Instead we measure this index's "noise floor": how similar do 20 clearly
unrelated questions look to the best chunk? A real question should look
more relevant than ANY of them. Threshold = highest unrelated score + margin.
"""

from __future__ import annotations

import numpy as np

from rag.embedder import Embedder

OFF_TOPIC_QUESTIONS = (
    "What is the capital of France?",
    "How do I bake sourdough bread?",
    "Who won the 2022 World Cup?",
    "Explain how a TCP handshake works.",
    "How does quicksort work?",
    "What is the best way to learn the guitar?",
    "How tall is Mount Everest?",
    "What are the symptoms of the flu?",
    "Recommend a good science fiction novel.",
    "How do I change a flat tire?",
    "What is the exchange rate between dollars and euros?",
    "How do vaccines train the immune system?",
    "What is the plot of Hamlet?",
    "How do I center a div in CSS?",
    "What causes the seasons on Earth?",
    "How many calories are in an apple?",
    "Who painted the Mona Lisa?",
    "What is the difference between a virus and a bacterium?",
    "How does a car engine work?",
    "What is the tallest building in the world?",
)

MARGIN = 0.03
# Guard rails, in case a document is itself about, say, bread or the flu
# (then "unrelated" questions aren't unrelated and the floor would be huge).
MIN_THRESHOLD, MAX_THRESHOLD = 0.15, 0.45


def off_topic_scores(vectors: np.ndarray, embedder: Embedder) -> np.ndarray:
    """Best similarity each off-topic question reaches against the chunks."""
    if len(vectors) == 0:
        return np.zeros(len(OFF_TOPIC_QUESTIONS), dtype=np.float32)
    q = embedder.embed_queries(list(OFF_TOPIC_QUESTIONS))
    return (vectors @ q.T).max(axis=0)


def calibrate_threshold(vectors: np.ndarray, embedder: Embedder, margin: float = MARGIN) -> float:
    floor = float(off_topic_scores(vectors, embedder).max())
    return round(min(max(floor + margin, MIN_THRESHOLD), MAX_THRESHOLD), 3)
