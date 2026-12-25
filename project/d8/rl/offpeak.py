"""DeepSeek peak / off-peak pricing: tell whether a moment is billed at the peak price, and wait for off-peak.

The windows live in configs/rl/shared.toml [pricing.peak] (UTC, weekdays Monday = 0). Batch API work (evaluation
scoring, the exploitation re-judging) waits for off-peak by default, because the same calls cost half as much.
Verify the windows against the provider's pricing page when it changes; nothing else depends on them.
"""
from __future__ import annotations

import datetime as dt
import time

PEAK_DEFAULT = {"weekdays": [0, 1, 2, 3, 4], "windows_utc": ["01:00-04:00", "06:00-10:00"], "multiplier": 2.0}


def peak_spec(cfg: dict) -> dict:
    return {**PEAK_DEFAULT, **(cfg.get("pricing", {}).get("peak") or {})}


def _windows(spec) -> list[tuple[int, int]]:
    out = []
    for w in spec["windows_utc"]:
        a, b = w.split("-")
        ha, ma = (int(x) for x in a.split(":"))
        hb, mb = (int(x) for x in b.split(":"))
        out.append((ha * 60 + ma, hb * 60 + mb))
    return out


def is_peak(ts: float, spec: dict) -> bool:
    t = dt.datetime.fromtimestamp(ts, dt.timezone.utc)
    if t.weekday() not in spec["weekdays"]:
        return False
    m = t.hour * 60 + t.minute
    return any(a <= m < b for a, b in _windows(spec))


def seconds_to_offpeak(ts: float, spec: dict) -> float:
    """0 when ts is already off-peak; otherwise seconds until the current peak window ends."""
    if not is_peak(ts, spec):
        return 0.0
    t = dt.datetime.fromtimestamp(ts, dt.timezone.utc)
    m = t.hour * 60 + t.minute
    end = next(b for a, b in _windows(spec) if a <= m < b)
    return (end - m) * 60 - t.second - t.microsecond / 1e6


def wait_offpeak(cfg: dict, allow_peak: bool = False, now=time.time, sleep=time.sleep, log=print) -> float:
    """Block until off-peak (unless allowed or switched off in [eval].offpeak_only); returns seconds waited."""
    if allow_peak or not cfg.get("eval", {}).get("offpeak_only", True):
        return 0.0
    spec, waited = peak_spec(cfg), 0.0
    while True:
        s = seconds_to_offpeak(now(), spec)
        if s <= 0:
            return waited
        until = dt.datetime.fromtimestamp(now() + s, dt.timezone.utc)
        log(f"[wait] DeepSeek peak pricing now; waiting {s / 60:.0f} min until {until:%H:%M} UTC "
            f"({(until + dt.timedelta(hours=8)):%H:%M} Beijing). Use --allow-peak to pay double instead.", flush=True)
        sleep(s + 5)
        waited += s + 5
