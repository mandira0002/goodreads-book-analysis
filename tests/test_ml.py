import numpy as np
import pandas as pd

from goodreads.ml import _label_topics


def test_topic_labels_pick_distinctive_words_and_skip_names():
    texts = pd.Series([
        "Dragons and magic in a dark kingdom. Elara rides dragons.",
        "A kingdom of magic where dragons rule. Elara fights.",
        "Magic dragons burn the kingdom while Elara watches.",
        "A detective solves a murder in the village.",
        "Murder in a quiet village, and the detective is stuck.",
        "The detective returns to the village after a murder.",
    ])
    labels = _label_topics(texts, np.array([0, 0, 0, 1, 1, 1]), n_words=3, min_df=1, max_df=1.0)
    assert set(labels[0].split(", ")) == {"dragons", "magic", "kingdom"}
    assert set(labels[1].split(", ")) == {"detective", "murder", "village"}
    assert "elara" not in labels[0]
