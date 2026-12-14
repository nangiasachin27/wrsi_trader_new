"""Tweezer bottom/top and dragonfly/gravestone doji (2026-12-09)."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trader.core.candlestick import detect_patterns, net_sentiment

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config/candlestick_patterns.json").read_text())


def _cfg(**over):
    c = json.loads(json.dumps(CFG))
    for key, val in over.items():
        name, field = key.split("__")
        c[name][field] = val
    return c


def _bars(rows):
    idx = pd.bdate_range("2024-01-01", periods=len(rows))
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 1000
    return df


def _down(*last):       # 6 falling bars, then the test candle(s)
    return _bars([(100 - k, 101 - k, 99 - k, 100 - k) for k in range(6)] + list(last))


def _up(*last):
    return _bars([(100 + k, 101 + k, 99 + k, 100 + k) for k in range(6)] + list(last))


def _names(df, cfg=CFG):
    return {m.name: m for m in detect_patterns(df, len(df) - 1, cfg)}


# ---- tweezers -------------------------------------------------------------------------------

def test_tweezer_bottom_after_down_move():
    df = _down((95, 95.5, 92, 93), (93, 96, 92.05, 95.5))     # red then green, lows 92 / 92.05
    m = _names(df)
    assert "tweezer_bottom" in m and m["tweezer_bottom"].direction == "bullish" and m["tweezer_bottom"].bars_used == 2


def test_tweezer_top_after_up_move():
    df = _up((105, 108, 104.5, 107.5), (107.5, 107.95, 105, 105.5))
    m = _names(df)
    assert "tweezer_top" in m and m["tweezer_top"].direction == "bearish"


def test_tweezer_lows_too_far_apart():
    df = _down((95, 95.5, 92, 93), (93, 96, 92.6, 95.5))      # 0.6 apart, range 4 -> 15% > 10%
    assert "tweezer_bottom" not in _names(df)
    assert "tweezer_bottom" in _names(df, _cfg(tweezer__max_diff_range_pct=20.0))


def test_tweezer_colors_and_trend_switches():
    same_color = _down((95, 95.5, 92, 93), (93.5, 94, 92.05, 93.2))   # red, red
    assert "tweezer_bottom" not in _names(same_color)
    assert "tweezer_bottom" in _names(same_color, _cfg(tweezer__require_colors=False))
    after_rise = _up((106, 106.5, 103, 104), (104, 107, 103.05, 106.5))
    assert "tweezer_bottom" not in _names(after_rise)
    assert "tweezer_bottom" in _names(after_rise, _cfg(tweezer__require_trend=False))


def test_tweezer_min_body():
    df = _down((95, 95.5, 92, 94.9), (94.9, 96, 92.05, 95.5))       # first candle body 0.1/3.5
    assert "tweezer_bottom" in _names(df)
    assert "tweezer_bottom" not in _names(df, _cfg(tweezer__min_body_pct=20.0))


# ---- dragonfly / gravestone --------------------------------------------------------------------

def test_dragonfly_doji_after_down_move():
    m = _names(_down((94, 94.05, 90, 94)))        # open=close at the top, long lower shadow
    assert "dragonfly_doji" in m and m["dragonfly_doji"].direction == "bullish"
    assert "doji" in m                             # the plain neutral doji still matches too


def test_gravestone_doji_after_up_move():
    m = _names(_up((106, 110, 105.95, 106)))
    assert "gravestone_doji" in m and m["gravestone_doji"].direction == "bearish"


def test_doji_variants_trend_switch_and_shape():
    dragon_at_top = _up((106, 106.05, 102, 106))
    assert "dragonfly_doji" not in _names(dragon_at_top)
    assert "dragonfly_doji" in _names(dragon_at_top, _cfg(doji_variants__require_trend=False))
    balanced = _down((94, 96, 92, 94))           # long-legged doji: neither variant
    m = _names(balanced)
    assert "doji" in m and "dragonfly_doji" not in m and "gravestone_doji" not in m
    small_body = _down((94, 94.05, 90, 93.4))     # 15% body: not a doji at all
    assert "dragonfly_doji" not in _names(small_body)


def test_new_patterns_do_not_change_net_sentiment_by_default():
    df = _down((95, 95.5, 92, 93), (93, 96, 92.05, 95.5))
    with_new = detect_patterns(df, len(df) - 1, CFG)
    without = detect_patterns(df, len(df) - 1, {k: v for k, v in CFG.items() if k not in ("tweezer", "doji_variants")})
    assert net_sentiment(with_new) == net_sentiment(without)
