"""Retrospective replay of the archived Cascade CDF-audit panel (30,720 runs).

Reads the read-only archive trials.csv.gz from methods/04 of the tensor-cuts
exploration and re-derives every number that Section 7 of the manuscript
reports. No sampler is run and no target density is evaluated.

Usage
    python3 -B -W error code/replay.py [ARCHIVE] > results/replay.txt

ARCHIVE is read from the first CLI argument or $CASCADE_ARCHIVE (defaulting to data/trials.csv.gz).
Writes results/replay_summary.csv (one row per population and cap) next to the
printed report. Standard library only.

The scores are those stored in the archive:
  imh_cross, sir_cross, local_cross   paired cross-branch CDF scores (upper)
  imh_full,  sir_full,  local_full    pooled-branch squared scores (upper)
  one_truth                           single-truth score S_1 (upper, rank form)
The lower score L_theta is computed from one_truth (Proposition 4).
"""
import csv
import gzip
import hashlib
import math
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / "data" / "trials.csv.gz"
SHA256 = "8a66e67389309c66df597c454cdf74f88e43d1ce8c5819cc30ee0e9ad9dc8c3c"

FAMS = ("Gaussian", "Logit", "Funnel", "Remote")
CAPS = (2200, 7000, 18000)
CROSS = ("imh_cross", "sir_cross", "local_cross")
POOLED = ("imh_full", "sir_full", "local_full")
UPPER = CROSS + POOLED + ("one_truth",)
TARGET = 1 / 400          # risk threshold u: root mean squared CDF error 0.05
B = 1 / 3                 # bound on every upper score
RND = 1e-12               # adverse rounding of the stored decimals
THETA = 1 / 6
LB = -THETA * (1 + THETA) / 12   # lower bound of L_theta
BET_UP, BET_LOW = 0.95, 0.25
ALPHA = 0.05
N_ORIG, N_ALL = 84, 96    # 84 original upper tests; 12 lower tests added after the fact


def lower_score(row):
    n = int(row["nchains"]) * int(row["returned"])
    if n == 0:
        return B           # missing output: charge R = L = 1/3
    return THETA * (float(row["one_truth"]) - RND - (2 + THETA) / 12) + (1 - THETA) ** 2 / (12 * n * n)


def log_e_upper(rows, name, u=TARGET):
    """Log wealth of the bet against H0: E R >= u (evidence for clearance)."""
    return math.fsum(math.log1p(BET_UP * (u - min(B, float(r[name]) + RND)) / (B - u)) for r in rows)


def log_e_lower(rows, u=TARGET):
    """Log wealth of the bet against H0: E R <= u (evidence for failure)."""
    return math.fsum(math.log1p(BET_LOW * (lower_score(r) - u) / (u - LB)) for r in rows)


def upper_limit(rows, name, ntests):
    """Smallest u at which the upper test rejects E R >= u, by bisection; B if none."""
    thr = math.log(ntests / ALPHA)
    lo, hi = 0.0, B
    for _ in range(50):
        mid = (lo + hi) / 2
        if log_e_upper(rows, name, mid) >= thr:
            hi = mid
        else:
            lo = mid
    return hi


def lower_limit(rows, ntests):
    """Largest u at which the lower test rejects E R <= u; 0 if it rejects nowhere."""
    thr = math.log(ntests / ALPHA)
    if log_e_lower(rows, 1e-9) < thr:
        return 0.0
    lo, hi = 1e-9, B
    for _ in range(50):
        mid = (lo + hi) / 2
        if log_e_lower(rows, mid) >= thr:
            lo = mid
        else:
            hi = mid
    return lo


def se(x):
    return statistics.stdev(x) / math.sqrt(len(x))


def online_calls(r):
    return int(r["warm"]) + int(r["prod"])


def main(path):
    with open(path, "rb") as raw:
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
    print("archive SHA256", digest)
    assert digest == SHA256, "archive differs from the one analysed in the manuscript"
    hist = {(f, c): [] for f in FAMS for c in CAPS}
    call_total = short = empty = 0
    with gzip.open(path, "rt") as raw:
        for r in csv.DictReader(raw):
            c = int(r["cap"])
            case = hist[r["family"], c]
            assert int(r["id"]) == len(case)
            ncalls = online_calls(r)
            assert ncalls == int(r["values"]) + int(r["grads"]) <= c
            n = int(r["nchains"]) * int(r["returned"])
            assert int(r["audit"]) == int(r["extra_local"]) == 129 * bool(n)
            short += int(r["returned"]) < int(r["wanted"])
            empty += not n
            call_total += ncalls + int(r["audit"]) + int(r["extra_local"])
            case.append(r)
            if n:
                # Rank form: a truth with k of n outputs below it has S_1 = 1/12 + (k/n - 1/2)^2.
                v = float(r["one_truth"]) - 1 / 12
                k = round(n * (0.5 + math.sqrt(max(0.0, v))))
                assert abs(v - (k / n - 0.5) ** 2) < RND
                assert lower_score(r) >= LB
    nrows = sum(len(v) for v in hist.values())
    print("runs", nrows, "| target calls", call_total, "| short returns", short, "| empty outputs", empty)
    assert (nrows, call_total, short, empty) == (30720, 222629920, 3134, 1)
    thr84, thr96 = (math.log(t / ALPHA) for t in (N_ORIG, N_ALL))
    print(f"log thresholds: 84 tests {thr84:.6f}, 96 tests {thr96:.6f}")

    out = []
    decisions = []
    for (f, c), rows in hist.items():
        assert len(rows) == 2560
        cal, test = rows[:2048], rows[2048:]
        screen = [r for r in test if int(r["returned"]) and int(r["div"]) == 0
                  and float(r["rhat_max"]) < 1.01 and float(r["ess_min"]) >= 400]
        misses = sum(float(r["loss"]) > TARGET for r in screen)
        charge = sum(online_calls(r) + int(r["audit"]) + int(r["extra_local"]) for r in cal)
        lim84 = {s: upper_limit(cal, s, N_ORIG) for s in UPPER}
        lim96 = {s: upper_limit(cal, s, N_ALL) for s in UPPER}
        e_cross = max(log_e_upper(cal, s) for s in CROSS)
        e_pool = max(log_e_upper(cal, s) for s in POOLED)
        e_truth = log_e_upper(cal, "one_truth")
        e_low = log_e_lower(cal)
        low = [lower_score(r) for r in cal]
        loss = [float(r["loss"]) for r in test]
        clear = max(e_cross, e_pool, e_truth) > thr96
        fail = e_low > thr96
        assert not (clear and fail)
        decision = "fail" if fail else "clear" if clear else "abstain"
        decisions.append((f, c, decision))
        row = dict(
            family=f, cap=c, calibration_calls=charge,
            heldout_mean_calls=statistics.mean(online_calls(r) for r in test),
            heldout_loss=statistics.mean(loss), heldout_loss_se=se(loss),
            heldout_exceed=sum(x > TARGET for x in loss),
            upper84_cross=min(lim84[s] for s in CROSS), upper84_pooled=min(lim84[s] for s in POOLED),
            upper84_truth=lim84["one_truth"],
            upper96_cross=min(lim96[s] for s in CROSS), upper96_pooled=min(lim96[s] for s in POOLED),
            lower96_truth=lower_limit(cal, N_ALL),
            mean_lower_score=statistics.mean(low), mean_lower_score_se=se(low),
            log_e_cross=e_cross, log_e_pooled=e_pool, log_e_truth=e_truth, log_e_lower=e_low,
            screen_pass=len(screen), screen_pass_inaccurate=misses, decision=decision)
        out.append(row)
    cols = list(out[0])
    print("\n" + " ".join(cols))
    for row in out:
        print(" ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row.values()))

    # Reproduce the archive's decisions with the 96-test menu.
    print("\n96-test decisions:", [(f, c, d) for f, c, d in decisions if d != "abstain"])
    assert [(f, c, d) for f, c, d in decisions if d != "abstain"] == \
        [(f, c, "clear") for f in FAMS[:2] for c in CAPS[1:]] + [("Remote", c, "fail") for c in CAPS]
    # The original 84-test menu (upper tests only): smallest cleared cap per population.
    for f in FAMS:
        caps = [row["cap"] for row in out if row["family"] == f
                and min(row["upper84_cross"], row["upper84_pooled"], row["upper84_truth"]) < TARGET]
        print(f"84-test menu, {f}: smallest cleared cap", min(caps) if caps else "none")

    # Break-even against always running the 18,000 cap with no calibration.
    print("\nAmortization (calibration calls / held-out online calls saved per dataset):")
    for f in ("Gaussian", "Logit"):
        cal_cost = sum(row["calibration_calls"] for row in out if row["family"] == f)
        long = next(r for r in out if r["family"] == f and r["cap"] == 18000)["heldout_mean_calls"]
        mid = next(r for r in out if r["family"] == f and r["cap"] == 7000)["heldout_mean_calls"]
        saved = long - mid
        print(f"  {f}: calibration {cal_cost} calls, held-out mean calls {mid:.1f} (7,000) vs "
              f"{long:.1f} (18,000), saving {saved:.1f} per dataset ({1 - mid / long:.1%}), "
              f"break-even {cal_cost / saved:.0f} datasets")
    refused = {f: sum(row["calibration_calls"] for row in out if row["family"] == f) for f in ("Funnel", "Remote")}
    print("  calibration calls spent on refused populations:", refused)
    cal_total = sum(row["calibration_calls"] for row in out)
    print("  calibration calls, all populations:", cal_total)

    target = HERE.parent / "results" / "replay_summary.csv"
    with open(target, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in out:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in row.items()})
    print("\nwrote", target.relative_to(HERE.parent))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O so that assertions are active")
    arg = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CASCADE_ARCHIVE", str(DEFAULT))
    archive_path = Path(arg)
    if not archive_path.is_file():
        raise SystemExit(
            f"Cascade archive not found at {archive_path}.\n"
            "Pass the path to trials.csv.gz as the first CLI argument or set CASCADE_ARCHIVE."
        )
    main(archive_path)
