"""Persistence / latch / merge logic (design doc §5). Pure functions on residual sequences; no episode access.

Per rule, per working point:
  - residual None = UNKNOWN; inactive = rule not active this sample.
  - confirm: N_CONFIRM consecutive valid samples with r > tau -> raise event (time = the confirming sample). UNKNOWN / inactive / r<=tau reset.
  - latched: no re-report. Release after N_RELEASE consecutive valid samples with r < RELEASE_FRAC*tau. UNKNOWN does not release
    (and resets the release count). Becoming inactive closes the event (relation ended).
  - after release / close, a new exceedance can raise a new event.
Merge: rule events raised at the same sample form one upper-level event listing all rule ids.
"""
from __future__ import annotations

N_CONFIRM, N_RELEASE, RELEASE_FRAC = 3, 3, 0.8


def rule_events(t, active, resid, tau):
    """t: list of times; active: list[bool]; resid: list[float|None]; returns list of {t_raise, k_raise, t_end, end_reason, peak}."""
    ev, cur, pend, below = [], None, 0, 0
    for k, (tk, a, r) in enumerate(zip(t, active, resid)):
        if not a:
            if cur is not None:
                cur.update(t_end=tk, end_reason="inactive")
                ev.append(cur)
                cur = None
            pend = below = 0
            continue
        if r is None:
            pend = 0
            below = 0
            continue
        if cur is None:
            if r > tau:
                pend += 1
                if pend >= N_CONFIRM:
                    cur = {"t_raise": tk, "k_raise": k, "r_raise": r, "peak": r, "t_end": None, "end_reason": None}
                    pend = 0
            else:
                pend = 0
        else:
            cur["peak"] = max(cur["peak"], r)
            if r < RELEASE_FRAC * tau:
                below += 1
                if below >= N_RELEASE:
                    cur.update(t_end=tk, end_reason="released")
                    ev.append(cur)
                    cur, below = None, 0
            else:
                below = 0
    if cur is not None:
        cur.update(t_end=None, end_reason="open_at_episode_end")
        ev.append(cur)
    return ev


def merge(per_rule: dict) -> list:
    """per_rule: {rule_id: [events]} -> upper-level events [{t, k, rule_ids, causes}] (same-sample merge only)."""
    by_k = {}
    for rid, evs in per_rule.items():
        for e in evs:
            by_k.setdefault(e["k_raise"], {"t": e["t_raise"], "k": e["k_raise"], "rule_ids": [], "causes": []})
            by_k[e["k_raise"]]["rule_ids"].append(rid)
            by_k[e["k_raise"]]["causes"].append({"rule_id": rid, **e})
    return [by_k[k] for k in sorted(by_k)]
