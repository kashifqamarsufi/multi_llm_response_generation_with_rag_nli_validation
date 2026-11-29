import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ui.visuals import build_feature_heatmap, build_timeline_plot


def test_build_feature_heatmap_and_timeline():
    history = [
        {"features": {"score_a": 0.2, "score_b": 0.4}, "execution_time": 1.2},
        {"features": {"score_a": 0.8, "score_b": 0.9}, "execution_time": 2.4},
    ]

    heatmap_fig = build_feature_heatmap(history)
    timeline_fig = build_timeline_plot(history)

    assert heatmap_fig is not None
    assert timeline_fig is not None

    title_fontsize = heatmap_fig.axes[0].title.get_fontsize()
    tick_fontsizes = [tick.get_fontsize() for tick in heatmap_fig.axes[0].get_xticklabels() + heatmap_fig.axes[0].get_yticklabels()]
    annotation_fontsize = heatmap_fig.axes[0].texts[0].get_fontsize()

    assert title_fontsize >= 14
    assert max(tick_fontsizes) >= 10
    assert annotation_fontsize >= 10


def test_feature_heatmap_uses_actual_feature_values():
    history = [
        {"features": {"score_a": 0.2, "score_b": 0.4}},
        {"features": {"score_a": 0.8, "score_b": 0.9}},
    ]

    heatmap_fig = build_feature_heatmap(history)
    rendered_texts = [text.get_text() for text in heatmap_fig.axes[0].texts]

    assert "0.20" in rendered_texts
    assert "0.40" in rendered_texts
    assert "0.80" in rendered_texts
    assert "0.90" in rendered_texts
