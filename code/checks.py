"""Additional checks of the hot standby model.

1. Scenario tests: deterministic parameters, events compared with a hand-made timeline.
2. Properties on many parameter sets: boundedness, phase of control signals, every slowdown ends.
3. Independent recomputation of the two answers from the event log (not from the net counters).
"""
import itertools
import math
import random
import sys

from model import BASE_PARAMS, build_net, get_results  # noqa: E402
from petri_sim import PetriSim  # noqa: E402

COUNTERS = {"P16", "P17", "P18", "P19", "P20"}


class LogSim(PetriSim):
    """Simulator that records every step: time, transitions that fired out, transitions that fired in."""

    def __init__(self, net):
        super().__init__(net, 0.0)
        self.log = []

    def print_step(self, done, fired):
        self.log.append((self.tcurr, [t.name for t in done], [t.name for t, _ in fired]))


def run_logged(params, time_mod, seed=1, warmup=0.0):
    random.seed(seed)
    net = build_net(params)
    sim = LogSim(net)
    sim.go(time_mod, warmup)
    return net, sim, get_results(net, sim)


def entries(log, name):
    return [t for t, _, fired in log for n in fired if n == name]


def exits(log, name):
    return [t for t, done, _ in log for n in done if n == name]


# ---------------------------------------------------------------- independent recomputation
def recompute(log, time_mod):
    """tau and n from the event log only.

    slowdown episode: from T5 (switch to slowed tempo) to T7 (return when the reserve is connected)
    lost data: sent data sets (T1, T2 exits) that never produced a control signal (T11, T9 exits)
    """
    starts = entries(log, "T5")
    ends = sorted(entries(log, "T7"))
    slowed, j, longest = 0.0, 0, 0.0
    for s in starts:
        while j < len(ends) and ends[j] < s:
            j += 1
        e = ends[j] if j < len(ends) else time_mod
        slowed += e - s
        longest = max(longest, e - s)
        j += 1
    sent = len(exits(log, "T1")) + len(exits(log, "T2"))
    signals = len(exits(log, "T11")) + len(exits(log, "T9"))
    failures = len(exits(log, "T13"))
    return {"stays": len(starts), "slowed": slowed, "longest_stay": longest, "sent": sent,
            "signals": signals, "failures": failures}


# ---------------------------------------------------------------- phase of the control signal
def phase_errors(log):
    """The signal taken at a sending moment (T3) must belong to the data set sent at the previous sending,
    and at a sending moment there must be no older signal left in P6.

    Data sets are numbered in the order of sending. Processing (T8 or T9 entry) takes the last data set that was sent.
    A signal (T11 or T9 exit) carries the number of the data set whose processing ended.
    """
    sent_no = 0
    in_processing = None          # number of the data set being processed
    signal = 0                    # number carried by the signal token in P6 (initial token = data set 0)
    signal_present = True
    errors = 0
    for t, done, fired in log:
        for name in done:
            if name in ("T1", "T2"):
                if signal_present and signal != sent_no:
                    errors += 1   # an old signal is still in P6
                sent_no += 1
            if name in ("T11", "T9"):
                if signal_present:
                    errors += 1   # two signals at once
                signal, signal_present = in_processing, True
        for name in fired:
            if name in ("T8", "T9"):
                in_processing = sent_no
            if name == "T3":
                if not signal_present or signal != sent_no - 1:
                    errors += 1
                signal_present = False
    return errors


# ---------------------------------------------------------------- scenario tests
def det(**kw):
    p = dict(BASE_PARAMS)
    p.update(data_dev=0.0, slow_dev=0.0, fail_dev=0.0)
    p.update(kw)
    return p


def first_after(times, t0):
    return min(t for t in times if t > t0)


SCENARIOS = []


def scenario(f):
    SCENARIOS.append(f)
    return f


@scenario
def s1_failure_during_processing():
    """data every 10 s, failure at 301 while the data set sent at 300 is processed (300-303)"""
    net, sim, r = run_logged(det(fail_mean=301.0), 500.0)
    log = sim.log
    assert exits(log, "T13") == [301.0]
    assert entries(log, "T14") == [301.0], "main stops controlling at the failure moment"
    assert entries(log, "T12") == [303.0], "data set 300 lost in processing"
    assert entries(log, "T5") == [310.0], "slowdown at the next sending, no signal"
    assert entries(log, "T10") == [310.0, 330.0], "data at 310 and 330 lost, nobody controls"
    assert entries(log, "T16") == [330.0], "no heartbeat at 330, connection 330-335"
    assert entries(log, "T6") == [310.0, 330.0], "after T5 at 310 and at 330 (reserve not connected yet) T6 starts a slowed interval"
    assert entries(log, "T7") == [335.0], "return to the normal tempo at the moment the reserve is connected"
    assert entries(log, "T4")[:1] == [350.0], "at 350 no signal for data 330 (lost), the reserve controls"
    assert 350.0 in entries(log, "T9"), "reserve processes data from 350"
    assert exits(log, "T19") == [435.0], "main back after 100 s of repair"
    assert r["stays"] == 1 and r["failures"] == 1 and r["lost"] == 3
    assert abs(r["mean_stay"] - 25.0) < 1e-9, r["mean_stay"]
    return "slowed 310-335 = 25 s, lost 3 (1 in processing + 2 on arrival)"


@scenario
def s2_failure_after_processing():
    """failure at 305: data 300 already processed (signal at 303), data 310 lost, slowdown only at 320"""
    net, sim, r = run_logged(det(fail_mean=305.0), 500.0)
    log = sim.log
    assert 310.0 in entries(log, "T3"), "signal from 303 is still valid at 310"
    assert entries(log, "T10")[:2] == [310.0, 320.0]
    assert entries(log, "T5") == [320.0]
    assert entries(log, "T16") == [330.0]
    assert entries(log, "T7") == [335.0]
    assert entries(log, "T4")[:1] == [340.0]
    assert r["lost"] == 2 and r["stays"] == 1 and abs(r["mean_stay"] - 15.0) < 1e-9
    return "slowed 320-335 = 15 s, lost 2 (on arrival)"


@scenario
def s3_reserve_connected_before_signal_missing():
    """failure 295 after processing of 290; heartbeat check at 300 coincides with sending at 300;
    connection 300-301; at 310 the signal for data 300 is missing (it was lost), but the reserve
    already controls -> the tempo stays normal (T4), no slowdown"""
    net, sim, r = run_logged(det(fail_mean=295.0, switch_time=1.0), 500.0)
    log = sim.log
    assert 300.0 in entries(log, "T3")
    assert entries(log, "T16") == [300.0]
    assert entries(log, "T10") == [300.0]
    assert entries(log, "T4")[:1] == [310.0]
    assert 310.0 in entries(log, "T9")
    assert entries(log, "T5") == [] and entries(log, "T7") == []
    assert r["stays"] == 0 and r["lost"] == 1
    return "no slowdown, lost 1"


@scenario
def s4_failure_at_data_arrival():
    """failure exactly at 300 = sending moment = heartbeat check: T14 (priority 2) first, data 300 lost"""
    net, sim, r = run_logged(det(fail_mean=300.0), 500.0)
    log = sim.log
    assert entries(log, "T14") == [300.0]
    assert entries(log, "T10")[:1] == [300.0], "data that arrive at the failure moment are lost"
    assert entries(log, "T16") == [300.0], "failure at the check moment is detected by this check"
    assert entries(log, "T4")[:1] == [310.0], "the reserve controls from 305, no slowdown at 310"
    assert r["lost"] == 1 and r["stays"] == 0
    return "data at the failure moment lost, detected by the same check, no slowdown"


@scenario
def s5_main_returns_at_data_arrival():
    """repair 95 s: main returns at 335+95 = 430 = sending moment -> reserve (T9, priority 1) takes the data first"""
    net, sim, r = run_logged(det(fail_mean=301.0, repair_time=95.0), 600.0)
    log = sim.log
    assert exits(log, "T18") == [430.0]
    assert 430.0 in entries(log, "T9") and 430.0 in entries(log, "T19")
    assert 430.0 not in entries(log, "T10"), "no loss at the moment the main returns"
    assert 440.0 in entries(log, "T8"), "next data set is processed by the main computer"
    assert r["lost"] == 3
    return "data at the return moment processed by the reserve, no loss"


@scenario
def s6_no_failures():
    net, sim, r = run_logged(det(fail_mean=1e9), 5000.0)
    assert r["failures"] == 0 and r["stays"] == 0 and r["lost"] == 0
    assert len(entries(sim.log, "T3")) == len(exits(sim.log, "T1"))
    return "no failures -> no slowdown, no loss, every sending finds a signal"


@scenario
def s7_return_moment_and_sending():
    """failure 301, connection at 335 inside the slowed interval 330-350: the return T7 fires at 335,
    the interval 330-350 is not cut, the next interval (from 350) is normal"""
    net, sim, r = run_logged(det(fail_mean=301.0), 500.0)
    log = sim.log
    assert entries(log, "T2") == [310.0, 330.0]
    assert exits(log, "T2") == [330.0, 350.0]
    assert 350.0 in entries(log, "T1")
    assert entries(log, "T7") == [335.0]
    return "slowed intervals 310-330 and 330-350, normal tempo from 335, normal interval from 350"


@scenario
def s8_short_repair_rejected():
    """repair shorter than the longest slowed interval is outside the model (the main could return before
    the next sending, and the process would slow down after the main is back)"""
    try:
        build_net(det(fail_mean=301.0, repair_time=10.0))
    except ValueError:
        return "repair time 10 s is rejected by build_net"
    raise AssertionError("repair time 10 s was accepted")


# ---------------------------------------------------------------- parameter sets
def param_sets():
    b = dict(BASE_PARAMS)
    sets = {"base": b}

    def with_(name, **kw):
        p = dict(b)
        p.update(kw)
        sets[name] = p

    # verification runs
    with_("ver check 10", check_period=10.0)
    with_("ver check 60", check_period=60.0)
    with_("ver switch 1", switch_time=1.0)
    with_("ver switch 20", switch_time=20.0)
    with_("ver proc 1", process_time=1.0)
    with_("ver proc 6", process_time=6.0)
    with_("ver fail 600", fail_mean=600.0, fail_dev=60.0)
    with_("ver repair 200", repair_time=200.0)
    with_("ver data 15", data_mean=15.0, data_dev=3.0, slow_mean=30.0, slow_dev=6.0)
    with_("ver data det", data_dev=0.0, slow_dev=0.0)
    with_("ver fail det", fail_dev=0.0)
    # factorial plan
    for x1, x2, x3 in itertools.product((20.0, 40.0), (3.0, 7.0), (2.0, 4.0)):
        with_(f"plan {x1:g}/{x2:g}/{x3:g}", check_period=x1, switch_time=x2, process_time=x3)
    for per in range(5, 61, 5):
        with_(f"period {per}", check_period=float(per))
    for rep in (50.0, 150.0):
        with_(f"anova repair {rep:g}", repair_time=rep)
    with_("proposal 10/5", check_period=10.0)
    with_("proposal 30/1", switch_time=1.0)
    with_("proposal 10/1", check_period=10.0, switch_time=1.0)
    # all corners of the ranges in table 1.1
    for data, proc, per, sw, fail, rep in itertools.product(
            ((10.0, 2.0), (15.0, 3.0)), (1.0, 6.0), (1.0, 60.0), (0.0, 20.0), ((300.0, 30.0), (600.0, 60.0)),
            (50.0, 200.0)):
        with_(f"corner d{data[0]:g} p{proc:g} T{per:g} s{sw:g} f{fail[0]:g} r{rep:g}",
              data_mean=data[0], data_dev=data[1], slow_mean=2 * data[0], slow_dev=2 * data[1],
              process_time=proc, check_period=per, switch_time=sw, fail_mean=fail[0], fail_dev=fail[1],
              repair_time=rep)
    return sets


def check_set(args):
    name, params, time_mod, seed = args
    net, sim, r = run_logged(params, time_mod, seed)
    rc = recompute(sim.log, time_mod)
    bad_places = {k: v for k, v in r["max_marks"].items() if k not in COUNTERS and v > 1}
    slowed_net = r["mean_stay"] * r["stays"] if r["stays"] else 0.0
    # every slowdown ends: an upper bound for one stay
    bound = params["check_period"] + params["switch_time"] + params["process_time"] + \
        3 * (params["slow_mean"] + params["slow_dev"]) + 2 * (params["data_mean"] + params["data_dev"])
    return {
        "name": name,
        "bad_places": bad_places,
        "phase_errors": phase_errors(sim.log),
        "stays_equal": rc["stays"] == r["stays"],
        "slowed_diff": abs(rc["slowed"] - slowed_net),
        "lost_diff": (rc["sent"] - rc["signals"]) - r["lost"],   # 0 or 1 (a data set still in processing at the end)
        "failures_equal": rc["failures"] == r["failures"],
        "longest_stay": rc["longest_stay"],
        "bound": bound,
        "tau": r["mean_stay"],
        "n": r["lost_per_failure"],
    }


if __name__ == "__main__":
    print("=== scenario tests (deterministic parameters) ===")
    ok = 0
    for f in SCENARIOS:
        try:
            msg = f()
            print(f"OK   {f.__name__}: {msg}")
            ok += 1
        except AssertionError as e:
            print(f"FAIL {f.__name__}: {e}")
    print(f"{ok} of {len(SCENARIOS)} scenarios passed")

    from multiprocessing import Pool
    time_mod = float(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000.0
    sets = param_sets()
    print(f"\n=== properties on {len(sets)} parameter sets, {time_mod:.0f} s each ===")
    with Pool() as pool:
        res = pool.map(check_set, [(n, p, time_mod, 1) for n, p in sets.items()])
    problems = 0
    for x in res:
        flags = []
        if x["bad_places"]:
            flags.append(f"places>1 {x['bad_places']}")
        if x["phase_errors"]:
            flags.append(f"phase errors {x['phase_errors']}")
        if not x["stays_equal"] or x["slowed_diff"] > 1e-6:
            flags.append(f"slowed time differs {x['slowed_diff']}")
        if x["lost_diff"] not in (0, 1):
            flags.append(f"lost differs {x['lost_diff']}")
        if not x["failures_equal"]:
            flags.append("failures differ")
        if x["longest_stay"] > x["bound"]:
            flags.append(f"stay {x['longest_stay']:.1f} > bound {x['bound']:.1f}")
        problems += bool(flags)
        tau_text = f"{x['tau']:8.3f}" if math.isfinite(x["tau"]) else f"{'-':>8}"
        print(f"{'OK  ' if not flags else 'FAIL'} {x['name']:<36} tau={tau_text} n={x['n']:7.4f} "
              f"longest stay={x['longest_stay']:6.1f} {'; '.join(flags)}")
    if any(not math.isfinite(x["tau"]) for x in res):
        print("tau = -: no slowdowns in the run, the mean stay is not defined")
    print(f"\n{len(sets) - problems} of {len(sets)} parameter sets without problems")
