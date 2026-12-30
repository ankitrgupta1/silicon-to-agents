import re
from pathlib import Path

import numpy as np

from s2a.attention import TOY, attend, attention_weights

ROOT = Path(__file__).resolve().parents[1]


def test_rows_sum_to_one_and_the_mask_hides_later_tokens():
    w = attention_weights(TOY["Q"], TOY["K"])
    assert np.allclose(w.sum(axis=1), 1)
    assert np.all(np.triu(w, k=1) == 0)
    assert attention_weights(TOY["Q"], TOY["K"], causal=False)[0, 1] > 0


def test_it_looks_at_cat():
    w = attention_weights(TOY["Q"], TOY["K"])[TOY["tokens"].index("it")]
    assert [round(100 * x) for x in w] == [3, 75, 6, 3, 13, 0, 0]


def test_a_zero_query_spreads_evenly_and_output_is_the_blend():
    w = attention_weights(np.zeros((4, 2)), np.ones((4, 2)))
    assert np.allclose(w[3], 0.25)
    V = np.arange(8.0).reshape(4, 2)
    assert np.allclose(attend(np.zeros((4, 2)), np.ones((4, 2)), V)[3], V.mean(axis=0))


def test_scaling_keeps_wide_heads_from_going_one_hot():
    rng = np.random.default_rng(0)
    Q, K = rng.normal(size=(2, 64, 512))
    top = lambda **k: attention_weights(Q, K, causal=False, **k).max(axis=1).mean()
    assert top(scale=False) > 0.8 > 0.3 > top()


def test_widget_uses_the_same_toy_vectors():
    html = (ROOT / "widgets/attention.html").read_text(encoding="utf-8")
    for name in "QK":
        js = re.search(rf"const {name} = (\[\[.*?\]\]);", html).group(1)
        assert np.allclose(np.array(eval(js)), TOY[name])
