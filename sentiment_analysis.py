"""Local FinBERT inference with persistent, revision-aware score caching.

ProsusAI/finbert weights: CC BY-NC-SA 4.0; educational research only.
"""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import math
import re
import sqlite3

MODEL_ID = "ProsusAI/finbert"
SCORE_SCHEMA = "headline-v1"
LABELS = ("positive", "negative", "neutral")


def resolve_revision(revision=None):
    """Resolve a specific public Hub checkpoint; print it for reproducibility."""
    if revision is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Supply a full 40-character Hugging Face commit SHA")
        return revision
    from huggingface_hub import HfApi
    sha = HfApi().model_info(MODEL_ID, token=False).sha
    if not sha or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Cannot resolve exact FinBERT revision")
    return sha


def make_classifier(revision):
    from transformers import pipeline
    return pipeline("text-classification", model=MODEL_ID, revision=revision,
                    device=-1, trust_remote_code=False,
                    model_kwargs={"use_safetensors": True})


def _validate_scores(scores):
    if set(scores) != set(LABELS):
        raise ValueError("Expected three sentiment probabilities")
    result = tuple(float(scores[label]) for label in LABELS)
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in result):
        raise ValueError("Invalid sentiment probability")
    if not math.isclose(sum(result), 1, abs_tol=0.001):
        raise ValueError("Sentiment probabilities do not sum to one")
    return result


def score_headlines(headlines, cache_dir, *, revision=None, batch_size=16,
                    classifier_factory=make_classifier):
    """Return one probability dict per input, in input order.

    Cache scores by exact normalized text hash + immutable model revision.
    Commit each completed batch so interrupted inference can resume.
    Model imports/loading are lazy; cached inference uses no model weights.
    """
    headlines = list(headlines)
    if not all(isinstance(h, str) and h.strip() for h in headlines):
        raise ValueError("Headlines must be nonempty strings")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not headlines:
        return []
    revision = resolve_revision(revision)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_prefix = f"{MODEL_ID}:{revision}:{SCORE_SCHEMA}"
    unique = dict.fromkeys(" ".join(h.split()) for h in headlines)
    keys = {h: sha256((key_prefix + "\0" + h).encode()).hexdigest() for h in unique}
    scores = {}
    classifier = None
    with closing(sqlite3.connect(cache_dir / "sentiment.sqlite3")) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS scores
                   (key TEXT PRIMARY KEY, positive REAL NOT NULL,
                    negative REAL NOT NULL, neutral REAL NOT NULL)""")
        for text, key in keys.items():
            row = db.execute("SELECT positive, negative, neutral FROM scores WHERE key=?",
                             (key,)).fetchone()
            if row is not None:
                scores[text] = _validate_scores(dict(zip(LABELS, row)))
        missing = [text for text in unique if text not in scores]
        print(f"FinBERT revision {revision}: {len(scores):,} cache hits, "
              f"{len(missing):,} new unique headlines", flush=True)
        if missing:
            classifier = classifier_factory(revision)
        for offset in range(0, len(missing), batch_size):
            batch = missing[offset:offset + batch_size]
            output = classifier(batch, top_k=None, truncation=True, batch_size=batch_size)
            if len(output) != len(batch):
                raise ValueError("FinBERT output count does not match batch")
            records = []
            for text, predictions in zip(batch, output):
                if len(predictions) != len(LABELS):
                    raise ValueError("FinBERT must return all three labels")
                values = _validate_scores({p["label"].lower(): p["score"] for p in predictions})
                scores[text] = values
                records.append((keys[text], *values))
            with db:
                db.executemany("INSERT OR REPLACE INTO scores VALUES (?, ?, ?, ?)", records)
            done = offset + len(batch)
            if done == len(missing) or offset % (batch_size * 100) == 0:
                print(f"Scored {done:,}/{len(missing):,} new headlines", flush=True)
    return [dict(zip(LABELS, scores[" ".join(text.split())])) for text in headlines]


def main():
    from news_data import DEFAULT_NEWS_CACHE
    headlines = [
        "Apple exceeds quarterly earnings expectations.",
        "Tesla reports a significant decline in revenue.",
        "Microsoft announces its annual shareholder meeting."
    ]
    for headline, result in zip(headlines, score_headlines(headlines, DEFAULT_NEWS_CACHE)):
        print(headline)
        for label, value in result.items():
            print(f"{label}: {value:.4f}")
        print()


if __name__ == "__main__":
    main()
