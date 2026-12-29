"""Rerank the current batch using the research profile."""

import re

from loguru import logger


WATER = (
    "underwater acoustic", "underwater sound", "ship noise", "ship-radiated noise",
    "radiated noise", "passive sonar", "hydroacoustic", "deepship", "shipsear",
    "uniqueship", "acoustic ship classification",
)
GENERAL = {
    "zero-shot", "zero shot", "few-shot", "knowledge transfer", "distribution shift",
    "domain generalization", "out-of-distribution", "meta-learning", "conditional generation",
}
DIRECT = (
    "generalized zero-shot", "gzsl", "generative zero-shot", "inductive zero-shot",
    "zero-shot feature", "zero-shot audio", "zero-shot acoustic", "open-vocabulary audio",
    "feature generation for zero-shot", "episodic zero-shot",
) + WATER


def research_rank(papers, keywords):
    """Normalize weighted cosine within the batch and use the strongest keyword tier."""
    if not papers or not keywords:
        return papers
    if isinstance(keywords, str):
        keywords = [keywords]
    scores = [float(p.score) for p in papers]
    low, high = min(scores), max(scores)
    terms = [word.lower() for word in keywords]
    for paper, score in zip(papers, scores):
        text = f"{paper.title} {paper.abstract}".lower()
        embedding = (score - low) / (high - low) if high > low else 0.5
        hits = [word for word in terms if word in text]
        priority = max((0.3 if word in GENERAL else 0.7 for word in hits), default=0)
        if any(word in text for word in DIRECT):
            priority = 1.0
        domain = 0.0
        if any(word in text for word in WATER):
            domain = 1.0
        elif re.search(r"\b(audio|acoustic|sound classification|sound event)\b", text):
            domain = 0.7
        paper.score = 10 * (0.60 * embedding + 0.25 * priority + 0.15 * domain)
        logger.info(f"Rank comparison {paper.url} embedding={score:.6f} combined={paper.score:.6f}")
    return sorted(papers, key=lambda paper: paper.score, reverse=True)
