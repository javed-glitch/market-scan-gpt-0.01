#!/usr/bin/env python3
"""cycle_state.py: the weekly pacing schedule for the Market Cycle Dashboard (added 20 Nov 2026).

Reads cycle_data.json (written by cycle_bot.py) and keeps cycle_state.json: for each symbol that is in an ADD or
DOUBLE DOWN zone, when its episode started, which weeks it has been active, one tranche per week (and one extra if the
zone deepens from ADD to DOUBLE DOWN inside a week), the planned total against the core and tactical caps, and what is
due this week.

It knows NOTHING about what was bought. It is a schedule derived from market data only (the same signal the page
already shows), so it exposes no holdings. "Acted" marks live elsewhere (a private store, see the page).

Rules (owner, 20 Nov 2026):
- one tranche per calendar week (Monday to Sunday, UK time) while the symbol stays in the zone;
- an episode ends when the symbol has been out of ADD / DOUBLE DOWN for 2 runs in a row;
- planned totals stop at the caps (core_total, tactical_total per symbol): the due amount shrinks, then "capped".

FLIGHT PATH (added 18 Dec 2026, owner): the same step also writes state["flight"], one entry per dashboard symbol: how long one full
market-cycle round (peak to peak, with a deep-fear phase between) has historically taken for that symbol, and where today sits on that
timeline. It uses the dashboard's own stage rules (classify_cycle read live from cycle_bot.py, so the two never drift apart) applied to
the symbol's full daily history from Yahoo. EXPERIMENTAL: daily-bar proxy of the bot's 4H stages; few completed rounds for newer
symbols; a guide, not a timer. Further validation pending (Quant SOP review item).

Safe by design: it never edits cycle_data.json, and any failure leaves the previous cycle_state.json untouched.
Usage: python cycle_state.py [cycle_data.json] [cycle_state.json]
"""
import ast
import datetime as dt
import json
import os
import sys
import time
from zoneinfo import ZoneInfo

ZONES = ("ADD", "DOUBLE DOWN")
OUT_RUNS = 2          # runs out of zone before an episode ends
LONDON = ZoneInfo("Europe/London")


def week_id(d):
    y, w, _ = d.isocalendar()
    return "%d-W%02d" % (y, w)


def week_start(d):
    return d - dt.timedelta(days=d.weekday())


def load(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def step(prev, results, now_utc):
    """Pure function: previous state + today's results -> new state."""
    today = now_utc.astimezone(LONDON).date()
    wk = week_id(today)
    old = (prev or {}).get("symbols", {})
    new = {}
    for r in results:
        sym = r.get("symbol")
        zone = r.get("cycle_zone")
        if not sym:
            continue
        p = old.get(sym)
        in_zone = zone in ZONES
        if not in_zone:
            if p and p.get("outRuns", 0) + 1 < OUT_RUNS:
                q = dict(p)
                q["outRuns"] = p.get("outRuns", 0) + 1   # still held open: one miss allowed
                q["zone"], q["stage"] = zone, r.get("stage_name")
                q["status"] = "paused"
                new[sym] = q
            continue
        core_sig = int(r.get("core_signal") or 0)
        tac_sig = int(r.get("tactical_signal") or 0)
        cap_core = int(r.get("core_total") or 0)
        cap_tac = int(r.get("tactical_total") or 0)
        e = dict(p) if p else {"episodeStart": today.isoformat(), "tranches": []}
        e.update({"zone": zone, "stage": r.get("stage_name"), "outRuns": 0, "lastSeen": today.isoformat(),
                  "capCore": cap_core, "capTactical": cap_tac})
        tr = {(t["week"], t["zone"]): t for t in e.get("tranches", [])}
        key = (wk, zone)
        # the amount for this week's tranche follows today's signal until the week ends
        tr[key] = {"week": wk, "zone": zone, "core": core_sig, "tactical": tac_sig}
        e["tranches"] = sorted(tr.values(), key=lambda t: (t["week"], t["zone"]))
        # planned so far = every tranche from earlier weeks / zones + this week's, each limited by the caps
        pc = pt = 0
        due_core = due_tac = 0
        for t in e["tranches"]:
            c = max(0, min(t["core"], cap_core - pc))
            a = max(0, min(t["tactical"], cap_tac - pt))
            t["plannedCore"], t["plannedTactical"] = c, a
            pc += c
            pt += a
            if t["week"] == wk:
                due_core += c
                due_tac += a
        e["plannedCore"], e["plannedTactical"] = pc, pt
        e["dueThisWeek"] = {"core": due_core, "tactical": due_tac, "total": due_core + due_tac}
        e["weeksActive"] = len({t["week"] for t in e["tranches"]})
        capped = pc >= cap_core and pt >= cap_tac and (cap_core + cap_tac) > 0
        e["status"] = "capped" if (capped and e["dueThisWeek"]["total"] == 0) else "due"
        new[sym] = e
    return {"version": 1, "asOf": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "week": wk,
            "weekStart": week_start(today).isoformat(),
            "note": "Schedule only, derived from the market scan. Tracking began 2026-11-20; earlier weeks are not counted.",
            "symbols": new}


# ---------------------------------------------------------------------------------------------------------------------
# Flight path (see docstring)
# ---------------------------------------------------------------------------------------------------------------------
TOP_STAGES = {"Thrill", "Euphoria"}
FEAR_STAGES = {"Capitulation", "Anger", "Depression"}      # strict: a real fear phase, not just Panic
MIN_RUN_DAYS = 1        # no noise filter: tested 1/2/3/5 on 19 Dec 2026, any filter collapsed thin names (BE 17 to 64 months, EQQQ 15 to 100) so 1 is the steadiest
FLIGHT_BUDGET_S = 420    # never hold up the daily job


def _load_classifier(path="cycle_bot.py"):
    """Read classify_cycle and the ETF thresholds straight from cycle_bot.py (no import: importing it would run its registry load)."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, path), encoding="utf-8").read()
    want = {"ETF_ADD_PCT", "ETF_TRANCHE1_PCT", "ETF_TRANCHE2_PCT"}
    body = []
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == "classify_cycle":
            body.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in want for t in node.targets):
            body.append(node)
    ns = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
    return ns["classify_cycle"]


def _registry(path="symbols_last_good.json"):
    here = os.path.dirname(os.path.abspath(__file__))
    d = load(os.path.join(here, path), {})
    return {str(e.get("sym", "")).upper(): e for e in d.get("symbols", []) if isinstance(e, dict)}


def _stage_series(h, sym, classify):
    import numpy as np
    c = h["Close"]
    d = c.diff()
    ag = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + ag / al.replace(0, np.nan))
    ma = c.rolling(200).mean()
    hi = h["High"].rolling(252, min_periods=252).max()
    ml = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = ml - ml.ewm(span=9, adjust=False).mean()
    out = []
    for i in range(len(c)):
        if i < 252 or np.isnan(ma.iloc[i]) or np.isnan(hi.iloc[i]) or np.isnan(rsi.iloc[i]):
            out.append(None)
            continue
        p = (c.iloc[i] - hi.iloc[i]) / hi.iloc[i] * 100
        out.append(classify(float(rsi.iloc[i]), float(p), bool(c.iloc[i] > ma.iloc[i]), bool(hist.iloc[i] > hist.iloc[i - 1]), sym)[0])
    return out


def _phases(stages):
    """Alternating top (T) and fear (F) phases as (start, end, kind). A run needs MIN_RUN_DAYS stage days or it is dropped as noise;
    neighbours of the same kind then merge. (19 Dec 2026 rebuild: no gap merging, so phases can no longer overlap.)"""
    runs = []
    for i, s_ in enumerate(stages):
        k = "T" if s_ in TOP_STAGES else ("F" if s_ in FEAR_STAGES else None)
        if not k:
            continue
        if runs and runs[-1][2] == k:
            runs[-1][1] = i
            runs[-1][3] += 1
        else:
            runs.append([i, i, k, 1])
    runs = [r for r in runs if r[3] >= MIN_RUN_DAYS]
    col = []
    for a, b, k, _ in runs:
        if col and col[-1][2] == k:
            col[-1] = (col[-1][0], b, k)
        else:
            col.append((a, b, k))
    return col


def flight_one(sym, h, classify, scale=1.0, etf=False):
    """One symbol: typical peak-to-peak round and today's place on it. Returns a dict, or {"rounds": 0, ...} if history is too short."""
    import numpy as np
    st = _stage_series(h, sym, classify)
    c = h["Close"].values
    n = len(c)
    col = _phases(st)
    # peak = highest close from the start of a top phase to the start of the next fear phase (or the end of the data)
    peaks = []
    for i, (a, b, k) in enumerate(col):
        if k == "T":
            stop = col[i + 1][0] if (i + 1 < len(col) and col[i + 1][2] == "F") else n - 1
            peaks.append(a + int(np.argmax(c[a:stop + 1])))
    if len(peaks) < 2:
        return {"rounds": 0, "note": "not enough history for a full round yet"}
    rl = [peaks[i + 1] - peaks[i] for i in range(len(peaks) - 1)]
    lowfr = [int(np.argmin(c[peaks[i]:peaks[i + 1] + 1])) / rl[i] for i in range(len(rl))]
    med = float(np.median(rl)) / 21.0                    # months (21 trading days)
    lowpos = float(np.median(lowfr))
    # PIT STOPS (19 Dec 2026, owner: corrections as stops along the same journey, not a second line): in each completed round, after its
    # low, the dips of 15% (stocks) / 8% (ETFs) or more from the running high before the next peak. The big fall after the peak is
    # NOT a pit stop. Position = where the dip bottomed, as a % of that round. Pooled across rounds into the usual 1 to 3 stop points.
    th = 0.08 if etf else 0.15
    allpos, depths, per_round = [], [], []     # allpos = height up the climb (0 = the round's low, 1 = its next peak), by price
    for i in range(len(peaks) - 1):
        a_, b_ = peaks[i], peaks[i + 1]
        seg = c[a_:b_ + 1]
        lo_ = int(np.argmin(seg))
        hi_, tr, cnt = float(seg[lo_]), None, 0
        for j in range(lo_ + 1, len(seg)):
            if seg[j] >= hi_:
                if tr is not None and (hi_ - seg[tr]) / hi_ >= th and seg[-1] > seg[lo_]:
                    allpos.append(min(1.0, max(0.0, (seg[tr] - seg[lo_]) / (seg[-1] - seg[lo_])))); depths.append((hi_ - seg[tr]) / hi_); cnt += 1
                hi_, tr = float(seg[j]), None
            elif tr is None or seg[j] < seg[tr]:
                tr = j
        if tr is not None and (hi_ - seg[tr]) / hi_ >= th and seg[-1] > seg[lo_]:
            allpos.append(min(1.0, max(0.0, (seg[tr] - seg[lo_]) / (seg[-1] - seg[lo_])))); depths.append((hi_ - seg[tr]) / hi_); cnt += 1
        per_round.append(cnt)
    keep = [(x, d) for x, d in zip(allpos, depths) if x >= 0.05]      # a dip back to the round's low is a retest of the bottom, not a pit stop
    allpos, depths = [x for x, _ in keep], [d for _, d in keep]
    stops = None
    if len(allpos) >= 4 and len(allpos) / len(rl) >= 0.5:      # needs a stop in at least every other round, else it is not a pattern
        k = max(1, min(3, int(round(float(np.median(per_round)))) or 1))
        stops = {"at": [round(float(np.quantile(allpos, (j + 0.5) / k)) * 100) for j in range(k)],
                 "depth": round(float(np.median(depths)) * 100), "per_round": round(len(allpos) / len(rl), 1), "n": len(allpos)}
    pk = peaks[-1]
    if col[-1][2] == "F":                 # price recovered past the last peak after a fear phase without a fresh top-stage day: that high is the peak
        cand = col[-1][1] + int(np.argmax(c[col[-1][1]:]))
        if c[cand] > c[pk]:
            pk = cand
    el = (n - 1 - pk) / 21.0
    in_top = (n - 1 - pk) <= 21 and float(c[-1]) >= 0.95 * float(c[pk])
    lo = pk + int(np.argmin(c[pk:]))
    low_seen = (col[-1][2] == "F") or ((c[-1] / c[lo] - 1) > 0.25 and lo < n - 5)
    earlier = [x for x in peaks if x < pk]
    base_i = (earlier[-1] + int(np.argmin(c[earlier[-1]:pk + 1]))) if (in_top and earlier) else lo      # at a summit the bottom shown is the last round's low
    d_pk = h.index[pk].to_pydatetime()
    nxt = d_pk + dt.timedelta(days=med * 30.4)
    rounds = len(rl)
    return {
        "rounds": rounds, "conf": "solid" if rounds >= 8 else ("fair" if rounds >= 4 else "low"),
        "typical_months": round(med, 1), "usual_low_pct": round(lowpos * 100), "usual_low_months": round(lowpos * med, 1),
        "peak": {"date": h.index[pk].strftime("%Y-%m-%d"), "px": round(float(c[pk]) * scale, 2)},
        "now_px": round(float(c[-1]) * scale, 2), "below_peak_pct": round((float(c[-1]) / float(c[pk]) - 1) * 100, 1),
        "months_since_peak": round(el, 1), "through_pct": round(el / med * 100),
        "in_top": bool(in_top),
        "base": {"date": h.index[base_i].strftime("%Y-%m-%d"), "px": round(float(c[base_i]) * scale, 2)},      # lowest close since the peak, so far
        "climb_pct": (100 if in_top or c[pk] <= c[base_i] else round(max(0.0, min(1.0, (float(c[-1]) - float(c[base_i])) / (float(c[pk]) - float(c[base_i])))) * 100)),
        "low": ({"date": h.index[lo].strftime("%Y-%m-%d"), "px": round(float(c[lo]) * scale, 2)} if (low_seen and not in_top) else None),
        "next_peak": nxt.strftime("%Y-%m"),
        "round_range_months": [round(min(rl) / 21.0, 1), round(max(rl) / 21.0, 1)],
        "stops": stops,
    }


def flight_paths(results, prev=None, now_utc=None):
    """Flight path for every symbol on the dashboard. Keeps the previous entry for any symbol that fails; never raises."""
    t0 = time.time()
    old = ((prev or {}).get("symbols") or {}) if isinstance(prev, dict) else {}
    out = dict(old)
    try:
        import yfinance as yf
        classify = _load_classifier()
        reg = _registry()
    except Exception as ex:
        print("cycle_state: flight skipped (%s)" % ex)
        return prev
    done = 0
    for r in results:
        sym = (r.get("symbol") or "").upper()
        if not sym:
            continue
        if time.time() - t0 > FLIGHT_BUDGET_S:
            print("cycle_state: flight time budget reached, kept earlier entries for the rest")
            break
        try:
            meta = reg.get(sym, {})
            code = meta.get("yahoo") or sym
            h = yf.Ticker(code).history(period="max", auto_adjust=False).dropna(subset=["Close", "High"])
            h.index = h.index.tz_localize(None)
            if len(h) < 600:
                out[sym] = {"rounds": 0, "note": "under 2.5 years of history", "ccy": meta.get("ccy") or r.get("csym") or "$"}
                continue
            e = flight_one(sym, h, classify, 0.01 if meta.get("pence") else 1.0, bool(meta.get("etf")))
            e["ccy"] = meta.get("ccy") or "$"
            out[sym] = e
            done += 1
        except Exception as ex:
            print("cycle_state: flight failed for %s (%s)" % (sym, ex))
    print("cycle_state: flight paths for %d symbols (%d s)" % (done, time.time() - t0))
    return {"asOf": (now_utc or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "method": "peak to peak, daily bars, dashboard stage rules; experimental, validation pending", "symbols": out}


def main(argv):
    src = argv[1] if len(argv) > 1 else "cycle_data.json"
    dst = argv[2] if len(argv) > 2 else "cycle_state.json"
    data = load(src, None)
    if not data or not isinstance(data.get("results"), list) or not data["results"]:
        print("cycle_state: no usable results in", src, "- leaving", dst, "unchanged")
        return 0
    prev = load(dst, {})
    state = step(prev, data["results"], dt.datetime.now(dt.timezone.utc))
    try:
        fl = flight_paths(data["results"], (prev or {}).get("flight"))
        if fl:
            state["flight"] = fl
    except Exception as ex:
        print("cycle_state: flight skipped (%s)" % ex)
        if (prev or {}).get("flight"):
            state["flight"] = prev["flight"]
    tmp = dst + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, dst)
    n = len(state["symbols"])
    print("cycle_state: %d symbols in an ADD / DOUBLE DOWN episode, week %s" % (n, state["week"]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except Exception as ex:            # never break the daily job
        print("cycle_state: skipped (%s)" % ex)
        sys.exit(0)
