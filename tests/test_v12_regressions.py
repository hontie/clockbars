"""Regression tests for v1.2.0 bug fixes, external signs, flow columns, and CME sessions."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from clockbars import (
    BarBuilder,
    bars_to_frame,
    cme_globex_sessions,
    resample,
    synthetic_ticks,
)


def _frame(stamps: list[datetime], prices: list[float], sizes: list[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts": pl.Series(stamps).cast(pl.Datetime("ns", "UTC")),
            "price": pl.Series(prices, dtype=pl.Float64),
            "size": pl.Series(sizes, dtype=pl.Float64),
        }
    )


def test_time_chunk_does_not_merge_distinct_windows_across_chunks() -> None:
    t0 = datetime(2026, 1, 1, 10, 0, 30, tzinfo=UTC)
    df = _frame(
        [t0, t0 + timedelta(seconds=45), t0 + timedelta(seconds=105)],
        [100.0, 101.0, 102.0],
        [1.0, 2.0, 3.0],
    )
    batch = resample(df, kind="time", every="1m")

    builder = BarBuilder("time", every="1m")
    c1 = builder.push_chunk(df.slice(0, 1))
    c2 = builder.push_chunk(df.slice(1, 2))
    tail = builder.flush()
    chunked = pl.concat([c1, c2, bars_to_frame([tail] if tail else [])])

    assert chunked.equals(batch)


def test_runs_chunk_carry_survives_three_chunks_without_flips() -> None:
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)
    df = _frame(
        [t0 + timedelta(seconds=i) for i in range(10)],
        [100.0 + i for i in range(10)],
        [1.0] * 10,
    )
    batch = resample(df, kind="runs", expected_trades=18, window=10)
    builder = BarBuilder("runs", expected_trades=18, window=10)
    parts = [
        builder.push_chunk(df.slice(0, 4)),
        builder.push_chunk(df.slice(4, 3)),
        builder.push_chunk(df.slice(7, 3)),
    ]
    tail = builder.flush()
    if tail is not None:
        parts.append(bars_to_frame([tail]))
    chunked = pl.concat(parts)

    assert chunked["n_trades"].to_list() == batch["n_trades"].to_list() == [9, 1]
    assert chunked["is_partial"].to_list() == batch["is_partial"].to_list() == [False, True]


def test_runs_does_not_freeze_on_synthetic_stream() -> None:
    trades = synthetic_ticks(n_trades=50_000, n_sessions=3, seed=7)
    bars = resample(trades, kind="runs", expected_trades=60, window=100)
    assert bars.height > 500
    assert bars["n_trades"].sum() == trades.height


def test_threshold_atol_applies_to_bar_closure_across_all_paths() -> None:
    # Ten trades of 0.1 sum to 0.9999999999999999 in float64; trade 10 must
    # close bar 0 so trade 11 starts bar 1 cleanly across batch, live, and chunked.
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)
    df = _frame([t0 + timedelta(seconds=i) for i in range(11)], [100.0] * 11, [0.1] * 11)

    batch = resample(df, kind="volume", threshold=1.0)
    assert batch["n_trades"].to_list() == [10, 1]
    assert batch["is_partial"].to_list() == [False, True]

    live_builder = BarBuilder("volume", threshold=1.0)
    live_bars = live_builder.push_frame(df)
    tail = live_builder.flush()
    assert tail is not None
    live_bars.append(tail)
    live = bars_to_frame(live_bars)
    assert live["n_trades"].to_list() == [10, 1]
    assert live["is_partial"].to_list() == [False, True]

    chunk_builder = BarBuilder("volume", threshold=1.0)
    p1 = chunk_builder.push_chunk(df.slice(0, 5))
    p2 = chunk_builder.push_chunk(df.slice(5, 6))
    ctail = chunk_builder.flush()
    assert ctail is not None
    chunked = pl.concat([p1, p2, bars_to_frame([ctail])])
    assert chunked["n_trades"].to_list() == [10, 1]
    assert chunked["is_partial"].to_list() == [False, True]


def test_unknown_kind_interpolates_actual_kind_name() -> None:
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)
    df = _frame([t0], [100.0], [1.0])
    with pytest.raises(ValueError, match="zeitgeist"):
        resample(df, kind="zeitgeist", threshold=1)  # type: ignore[arg-type]


def test_time_push_frame_rejects_out_of_order_frames() -> None:
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)
    df = _frame([t0, t0 + timedelta(minutes=2)], [100.0, 101.0], [1.0, 1.0])
    builder = BarBuilder("time", every="1m")
    builder.push_frame(df.slice(1, 1))
    with pytest.raises(ValueError, match="non-decreasing"):
        builder.push_frame(df.slice(0, 1))


def test_strict_parameter_validation_on_time_and_threshold() -> None:
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)
    df = _frame([t0], [100.0], [1.0])
    with pytest.raises(ValueError, match="adaptive parameters"):
        resample(df, kind="time", every="1m", h=1.0)
    with pytest.raises(ValueError, match="adaptive parameters"):
        BarBuilder("time", every="1m", window=10)
    with pytest.raises(ValueError, match="not window"):
        BarBuilder("dollar", threshold=100.0, window=10)


def test_cusum_isolates_overnight_gaps_across_sessions() -> None:
    # Session 1 ends at 100.0; Session 2 opens at 120.0 (+20 overnight gap).
    # With h=5.0, the overnight gap must NOT trip a 1-trade CUSUM bar at open.
    s1 = datetime(2026, 1, 2, 20, 59, 0, tzinfo=UTC)
    s2 = datetime(2026, 1, 3, 14, 30, 0, tzinfo=UTC)
    df = _frame(
        [s1, s2, s2 + timedelta(seconds=1), s2 + timedelta(seconds=2)],
        [100.0, 120.0, 121.0, 126.0],
        [1.0] * 4,
    )
    batch = resample(df, kind="cusum", h=5.0, session_starts=[s2])
    assert batch["n_trades"].to_list() == [1, 3]
    assert batch["is_partial"].to_list() == [True, False]

    # Streaming and chunked must agree identically.
    live_b = BarBuilder("cusum", h=5.0)
    out = live_b.push_frame(df.slice(0, 1))
    c = live_b.close_session()
    assert c is not None
    out.append(c)
    out.extend(live_b.push_frame(df.slice(1, 3)))
    assert bars_to_frame(out).equals(batch)

    chunk_b = BarBuilder("cusum", h=5.0)
    p1 = chunk_b.push_chunk(df.slice(0, 1))
    cc = chunk_b.close_session()
    assert cc is not None
    p2 = chunk_b.push_chunk(df.slice(1, 3))
    assert pl.concat([p1, bars_to_frame([cc]), p2]).equals(batch)


def test_external_signs_drive_flow_bars_across_all_paths() -> None:
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)
    # Prices rise monotonically (tick rule = all +1), but exchange signs are all -1
    # except trade 2 which is null (unclassified -> 0).
    df = _frame(
        [t0 + timedelta(seconds=i) for i in range(6)],
        [100.0 + i for i in range(6)],
        [1.0] * 6,
    ).with_columns(pl.Series("aggr", [-1.0, -1.0, None, -1.0, -1.0, -1.0]))

    batch = resample(
        df,
        kind="tick_imbalance",
        expected_trades=2,
        expected_imbalance=-1.0,
        window=10,
        signs="aggr",
    )
    # Signed sums: -1, -2 (close bar 0, n=2); 0, -1, -2 (close bar 1, n=3); -1 (partial, n=1)
    assert batch["n_trades"].to_list() == [2, 3, 1]
    assert batch["is_partial"].to_list() == [False, False, True]

    live_b = BarBuilder(
        "tick_imbalance",
        expected_trades=2,
        expected_imbalance=-1.0,
        window=10,
        signs="aggr",
    )
    live_bars = live_b.push_frame(df)
    lt = live_b.flush()
    assert lt is not None
    live_bars.append(lt)
    assert bars_to_frame(live_bars)["n_trades"].to_list() == [2, 3, 1]

    chunk_b = BarBuilder(
        "tick_imbalance",
        expected_trades=2,
        expected_imbalance=-1.0,
        window=10,
        signs="aggr",
    )
    p1 = chunk_b.push_chunk(df.slice(0, 3))
    p2 = chunk_b.push_chunk(df.slice(3, 3))
    ct = chunk_b.flush()
    assert ct is not None
    assert pl.concat([p1, p2, bars_to_frame([ct])])["n_trades"].to_list() == [2, 3, 1]

    # Scalar push with explicit sign= and non-finite validation
    sb = BarBuilder("runs", expected_trades=4, window=10)
    assert sb.push(t0, 100.0, 1.0, sign=-1.0) is None
    closed = sb.push(t0 + timedelta(seconds=1), 101.0, 1.0, sign=-1.0)
    assert closed is not None and closed.n_trades == 2
    with pytest.raises(ValueError, match="sign must be finite"):
        sb.push(t0 + timedelta(seconds=2), 102.0, 1.0, sign=float("nan"))

    # Missing or non-finite sign column rejected
    with pytest.raises(ValueError, match="missing sign column"):
        resample(df, kind="runs", expected_trades=4, signs="nope")
    bad_df = df.with_columns(pl.Series("bad_s", [1.0, float("nan"), 1.0, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="finite"):
        resample(bad_df, kind="runs", expected_trades=4, signs="bad_s")


def test_include_flow_adds_buy_sell_delta_columns() -> None:
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)
    df = _frame(
        [t0 + timedelta(seconds=i) for i in range(4)],
        [100.0, 101.0, 99.0, 99.0],
        [2.0, 3.0, 4.0, 1.0],
    ).with_columns(pl.Series("s", [1, 1, -1, 0]))

    for bars in (
        resample(df, kind="volume", threshold=10.0, signs="s", include_flow=True),
        resample(df, kind="time", every="1m", signs="s", include_flow=True),
        resample(df, kind="cusum", h=10.0, signs="s", include_flow=True),
    ):
        assert bars.columns[-3:] == ["buy_volume", "sell_volume", "delta"]
        assert bars["buy_volume"].to_list() == [5.0]
        assert bars["sell_volume"].to_list() == [4.0]
        assert bars["delta"].to_list() == [1.0]

    # Default tick-rule signs when signs=None and include_flow=True
    t_bars = resample(df, kind="time", every="1m", include_flow=True)
    v_bars = resample(df, kind="volume", threshold=10.0, include_flow=True)
    assert t_bars["buy_volume"].to_list() == [5.0]
    assert t_bars["sell_volume"].to_list() == [5.0]
    assert t_bars["delta"].to_list() == [0.0]
    assert v_bars["delta"].to_list() == [0.0]


def test_cme_globex_sessions_handles_dst_and_weekends() -> None:
    # March 2026 US DST spring-forward is Sunday 2026-03-08 02:00 ET.
    # Thu 2026-03-05 18:00 EST = 23:00 UTC; Fri/Sat skipped; Sun 2026-03-08 18:00 EDT = 22:00 UTC.
    sessions = cme_globex_sessions("2026-03-05", date(2026, 3, 9))
    assert sessions == [
        datetime(2026, 3, 5, 23, 0, tzinfo=UTC),
        datetime(2026, 3, 8, 22, 0, tzinfo=UTC),
        datetime(2026, 3, 9, 22, 0, tzinfo=UTC),
    ]
    # Also accepts datetime inputs
    single = cme_globex_sessions(
        datetime(2026, 3, 8, 12, 0, tzinfo=UTC),
        datetime(2026, 3, 8, 23, 0, tzinfo=UTC),
    )
    assert single == [datetime(2026, 3, 8, 22, 0, tzinfo=UTC)]

    with pytest.raises(ValueError, match="on or after"):
        cme_globex_sessions("2026-03-10", "2026-03-05")
    with pytest.raises(TypeError, match="start must be"):
        cme_globex_sessions(123, "2026-03-05")  # type: ignore[arg-type]
