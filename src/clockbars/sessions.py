"""Exchange session boundary generators.

Session-aware bar construction takes explicit UTC rollover timestamps rather
than baking exchange calendars into the core engine. This module provides
DST-safe session start generators for common venues so callers do not have to
hand-roll timezone arithmetic around spring-forward and fall-back weeks.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

__all__ = ["cme_globex_sessions"]


def _as_date(value: date | datetime | str, name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise TypeError(
        f"{name} must be a date, datetime, or ISO date string, got {type(value).__name__}"
    )


def cme_globex_sessions(
    start: date | datetime | str,
    end: date | datetime | str,
    *,
    tz: str = "America/New_York",
    open_hour: int = 18,
    open_minute: int = 0,
) -> list[datetime]:
    """Return DST-safe UTC session-open timestamps for CME Globex sessions.

    CME Globex sessions open Sunday through Thursday at ``18:00`` local
    ``America/New_York`` time (corresponding to Monday through Friday trade
    dates). Daylight saving transitions are resolved via :class:`zoneinfo.ZoneInfo`,
    so openings sit at ``22:00 UTC`` in EDT and ``23:00 UTC`` in EST.

    Parameters
    ----------
    start, end
        Inclusive calendar dates (``date``, ``datetime``, or ``"YYYY-MM-DD"``)
        spanning the session opening evenings to emit.
    tz
        IANA timezone name for the exchange clock (default ``"America/New_York"``).
    open_hour, open_minute
        Local rollover time (default ``18:00``).
    """
    start_day = _as_date(start, "start")
    end_day = _as_date(end, "end")
    if end_day < start_day:
        raise ValueError(f"end ({end_day}) must be on or after start ({start_day})")

    zone = ZoneInfo(tz)
    open_t = time(open_hour, open_minute)
    sessions: list[datetime] = []
    day = start_day
    while day <= end_day:
        # CME Globex opens Sunday (6) through Thursday (3); closed Friday/Saturday evenings.
        if day.weekday() in (6, 0, 1, 2, 3):
            local_open = datetime.combine(day, open_t, tzinfo=zone)
            sessions.append(local_open.astimezone(UTC))
        day += timedelta(days=1)
    return sessions
