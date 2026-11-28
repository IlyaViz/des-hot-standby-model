import bisect
import math
import os
import time
from multiprocessing import Pool

import random
import statistics as st

from scipy import stats

from model import BASE_PARAMS, build_net, get_results, run_model
from petri_sim import ArcIn, ArcOut, FunRand, PetriNet, PetriSim, Place, Transition


TIME_MOD = 7000000
WARMUP = 1000
SEED = 7
COUNTERS = ["P6", "P14", "P16", "P17", "P19"]
COMPARE_KEYS = ["mean_stay", "lost_per_failure", "lost_on_arrival", "lost_in_processing", "failures_per_hour",
                "lost_per_hour", "slowed_per_hour", "detect_delay", "no_control_time", "main_share",
                "reserve_share", "no_control_share", "steps"]

RUNS = [
    ("base", {}),
    ("check period 10 s", {"check_period": 10.0}),
    ("check period 60 s", {"check_period": 60.0}),
    ("switch time 1 s", {"switch_time": 1.0}),
    ("switch time 20 s", {"switch_time": 20.0}),
    ("process time 1 s", {"process_time": 1.0}),
    ("process time 6 s", {"process_time": 6.0}),
    ("failures 600+-60 s", {"fail_mean": 600.0, "fail_dev": 60.0}),
    ("repair time 200 s", {"repair_time": 200.0}),
    ("data 15+-3 s, slow 30+-6 s", {"data_mean": 15.0, "data_dev": 3.0, "slow_mean": 30.0, "slow_dev": 6.0}),
    ("data interval deterministic", {"data_dev": 0.0, "slow_dev": 0.0}),
    ("failure time deterministic", {"fail_dev": 0.0}),
    ("no failures", {"fail_mean": 1e9, "fail_dev": 1.0}),
]

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
out_lines = []


class MultiChannelTransition(Transition):
    """General transition of the stochastic Petri net: any number of channels, the state is a sorted list of
    planned exit moments, the list holds one value inf when no exit is planned."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.moments = [math.inf]
        self.max_channels = 0

    def busy_channels(self):
        return 0 if self.moments[0] == math.inf else len(self.moments)

    def condition(self):
        for arc in self.arcs_in:
            if arc.place.mark < arc.k:
                return False
        return True

    def act_in(self, tcurr):
        for arc in self.arcs_in:
            if not arc.info:
                arc.place.mark -= arc.k
        moment = tcurr + self.get_delay()
        if self.moments[0] == math.inf:
            self.moments = [moment]
        else:
            bisect.insort(self.moments, moment)
        self.time_out = self.moments[0]
        self.max_channels = max(self.max_channels, len(self.moments))
        return moment

    def act_out(self, tcurr):
        while self.moments[0] == tcurr:
            for arc in self.arcs_out:
                arc.place.mark += arc.k
                if arc.place.mark > arc.place.max_mark:
                    arc.place.max_mark = arc.place.mark
            if len(self.moments) == 1:
                self.moments[0] = math.inf
            else:
                self.moments.pop(0)
        self.time_out = self.moments[0]


class GeneralPetriSim(PetriSim):
    """Statistics of the general algorithm: a multichannel transition can have several busy channels."""

    def do_statistics(self, t_from, t_to, warmup):
        delta = t_to - max(t_from, warmup)
        if delta <= 0:
            return
        for p in self.net.places:
            p.mark_sum += p.mark * delta
        for t in self.net.transitions:
            t.busy_sum += t.busy_channels() * delta


def log(text=""):
    print(text)
    out_lines.append(text)


def make_params(changes):
    params = dict(BASE_PARAMS)
    params.update(changes)
    return params


def fmt(value, width, digits):
    if math.isnan(value):
        return f"{'-':>{width}}"
    return f"{value:{width}.{digits}f}"


def run_one(changes):
    return run_model(make_params(changes), TIME_MOD, SEED, WARMUP)


def run_general(changes):
    # the same run with the general algorithm (multichannel transitions)
    random.seed(SEED)
    net = build_net(make_params(changes), MultiChannelTransition)
    sim = GeneralPetriSim(net)
    sim.go(TIME_MOD, WARMUP)
    return get_results(net, sim), max(t.max_channels for t in net.transitions)


def expected_values(params):
    detect = params["check_period"] / 2
    cycle = params["fail_mean"] + detect + params["switch_time"] + params["repair_time"]
    return {
        "failures_per_hour": 3600 / cycle,
        "detect_delay": detect,
        "reserve_share": params["repair_time"] / cycle,
        "no_control_share": (detect + params["switch_time"]) / cycle,
    }


def verification_table(pool):
    log(f"=============== VERIFICATION (T = {TIME_MOD} s, warm-up = {WARMUP} s, seed = {SEED}) ===============")
    log("input variables:")
    log(f"{'no':>3}  {'run':<28}{'data, s':>10}{'slow, s':>10}{'proc, s':>9}{'check, s':>10}{'switch, s':>11}"
        f"{'fail, s':>11}{'repair, s':>11}")
    for k, (title, changes) in enumerate(RUNS):
        p = make_params(changes)
        fail = "1e9" if p["fail_mean"] >= 1e8 else f"{p['fail_mean']:.0f}+-{p['fail_dev']:.0f}"
        log(f"{k + 1:>3}  {title:<28}{p['data_mean']:>6.0f}+-{p['data_dev']:<2.0f}{p['slow_mean']:>6.0f}+-{p['slow_dev']:<2.0f}"
            f"{p['process_time']:>9.0f}{p['check_period']:>10.0f}{p['switch_time']:>11.0f}{fail:>11}{p['repair_time']:>11.0f}")
    results = pool.map(run_one, [changes for title, changes in RUNS])
    general = pool.map(run_general, [changes for title, changes in RUNS])
    log("output characteristics:")
    log(f"{'no':>3}{'fail/h':>9}{'lost/fail':>11}{'stay, s':>10}{'lost/h':>9}{'slow/h, s':>11}"
        f"{'detect, s':>11}{'reserve':>9}{'no ctrl':>9}{'max M':>7}{'max |E|':>9}")
    for k, r in enumerate(results):
        max_mark = max(m for name, m in r["max_marks"].items() if name not in COUNTERS)
        log(f"{k + 1:>3}{r['failures_per_hour']:9.3f}{fmt(r['lost_per_failure'], 11, 4)}{fmt(r['mean_stay'], 10, 3)}"
            f"{r['lost_per_hour']:9.3f}{r['slowed_per_hour']:11.3f}{fmt(r['detect_delay'], 11, 3)}"
            f"{r['reserve_share']:9.4f}{r['no_control_share']:9.4f}{max_mark:7d}{general[k][1]:9d}")
    same = all(str(r[key]) == str(g[key]) for r, (g, channels) in zip(results, general) for key in COMPARE_KEYS)
    log("max M - the largest marking of a place that is not a counter, max |E| - the largest number of busy channels")
    log("of a transition when the same run is done by the general algorithm with multichannel transitions")
    log(f"results of the single-channel and the general algorithm in all runs are {'identical' if same else 'different'}")
    return results[0]


def analytic_check(r):
    log("\n=============== ANALYTIC CHECK (base parameters) ===============")
    for name, value in expected_values(BASE_PARAMS).items():
        model_value = r[name]
        error = 100 * abs(model_value - value) / value
        log(f"{name:<20} expected = {value:9.4f}   model = {model_value:9.4f}   error = {error:.2f} %")


def expected_steps(params):
    # upper estimate of the number of time steps per second of modeling time (all data sent in normal tempo)
    e = expected_values(params)
    cycle = 3600 / e["failures_per_hour"]
    main_share = params["fail_mean"] / cycle
    data = 1 / params["data_mean"] * (3 * main_share + 2 * (1 - main_share))
    checks = 2 / params["check_period"] - 1 / cycle
    failures = 6 / cycle
    return data, checks, failures


def timed_run(make_sim, time_mod, repeats):
    spent = []
    for _ in range(repeats):
        random.seed(SEED)
        sim = make_sim()
        start = time.perf_counter()
        sim.go(time_mod)
        spent.append(time.perf_counter() - start)
    return sim, sum(spent) / repeats


def complexity_check(repeats=5):
    log("\n=============== RUN TIME OF THE ALGORITHM ===============")
    data, checks, failures = expected_steps(BASE_PARAMS)
    log(f"expected steps per second: data {data:.4f} + checks {checks:.4f} + failures {failures:.4f} = "
        f"{data + checks + failures:.4f}")
    log(f"modeling time is changed, mean run time of {repeats} runs:")
    log(f"{'T, s':>10}{'steps':>10}{'entries':>10}{'time, s':>10}{'steps/s':>12}{'steps/T':>10}")
    for time_mod in [1000000, 2000000, 3000000, 4000000, 5000000]:
        sim, spent = timed_run(lambda: PetriSim(build_net(BASE_PARAMS)), time_mod, repeats)
        log(f"{time_mod:10d}{sim.steps:10d}{sim.entries:10d}{spent:10.3f}{sim.steps / spent:12.0f}"
            f"{sim.steps / time_mod:10.4f}")


def copies_net(k):
    places, transitions = [], []
    for _ in range(k):
        net = build_net(BASE_PARAMS)
        places += net.places
        transitions += net.transitions
    return PetriNet(f"{k} copies", places, transitions)


def size_check(time_mod=200000, repeats=5):
    log(f"\nsize of the net is changed (k independent copies of the net, T = {time_mod} s, "
        f"mean run time of {repeats} runs):")
    log(f"{'k':>4}{'|P|':>6}{'|T|':>6}{'steps':>10}{'time, s':>10}{'time/k^2':>10}")
    for k in [1, 2, 3, 4, 6, 8]:
        sim, spent = timed_run(lambda: PetriSim(copies_net(k)), time_mod, repeats)
        net = sim.net
        log(f"{k:4d}{len(net.places):6d}{len(net.transitions):6d}{sim.steps:10d}{spent:10.3f}{spent / k ** 2:10.4f}")


def generator_check(n=100000, bins=10):
    log("\n=============== RANDOM NUMBER GENERATOR CHECK ===============")
    random.seed(SEED)
    d, s = BASE_PARAMS["data_mean"], BASE_PARAMS["data_dev"]
    values = [FunRand.unif(d - s, d + s) for _ in range(n)]
    log(f"unif({d:.0f}, {s:.0f}), n = {n}: mean = {st.mean(values):.4f} (expected {d:.4f}), "
        f"variance = {st.variance(values):.4f} (expected {(2 * s) ** 2 / 12:.4f}), "
        f"min = {min(values):.4f}, max = {max(values):.4f}")
    counts = [0] * bins
    for v in values:
        counts[min(int((v - (d - s)) / (2 * s) * bins), bins - 1)] += 1
    chi2 = sum((c - n / bins) ** 2 / (n / bins) for c in counts)
    log(f"frequencies in {bins} equal intervals: {counts}")
    log(f"chi-square = {chi2:.3f}, critical value (alpha = 0.05, {bins - 1} degrees of freedom) = "
        f"{stats.chi2.ppf(0.95, bins - 1):.3f}")


def channels_check(repeats=5):
    log("\n=============== MULTICHANNEL AND SINGLE-CHANNEL TRANSITIONS ===============")
    variants = [("multichannel", MultiChannelTransition, GeneralPetriSim), ("single-channel", Transition, PetriSim)]
    times = {title: [] for title, transition_class, sim_class in variants}
    results = {}
    for _ in range(repeats):
        for title, transition_class, sim_class in variants:
            start = time.perf_counter()
            results[title] = run_model(BASE_PARAMS, TIME_MOD, SEED, WARMUP, transition_class=transition_class,
                                       sim_class=sim_class)
            times[title].append(time.perf_counter() - start)
    for title, transition_class, sim_class in variants:
        r = results[title]
        spread = max(times[title]) - min(times[title])
        log(f"{title:<16} mean time of {repeats} = {sum(times[title]) / repeats:7.3f} s (spread {spread:.3f} s)"
            f"   mean stay = {r['mean_stay']:.6f}   lost per failure = {r['lost_per_failure']:.6f}")
    same = all(results["multichannel"][key] == results["single-channel"][key] for key in COMPARE_KEYS)
    mean_multi = sum(times["multichannel"]) / repeats
    mean_single = sum(times["single-channel"]) / repeats
    gain = 100 * (mean_multi - mean_single) / mean_multi
    log(f"results are {'identical' if same else 'different'}, single-channel variant is faster by {gain:.1f} %")


def conflict_net(priority_a, priority_b, probability_a, probability_b):
    # test net: every second a marker comes to P2, transitions A and B are in conflict for it
    p1, p2, p3, p4 = Place("P1", 1), Place("P2"), Place("P3"), Place("P4")
    gen = Transition("T1", 1.0)
    a = Transition("A", 0.0, priority=priority_a, probability=probability_a)
    b = Transition("B", 0.0, priority=priority_b, probability=probability_b)
    ArcIn(p1, gen)
    ArcOut(gen, p1)
    ArcOut(gen, p2)
    ArcIn(p2, a)
    ArcOut(a, p3)
    ArcIn(p2, b)
    ArcOut(b, p4)
    return PetriNet("conflict test", [p1, p2, p3, p4], [gen, a, b])


def conflict_check(time_mod=100000):
    log("\n=============== CONFLICT RESOLUTION CHECK (test net, 100000 conflicts) ===============")
    log(f"{'priority A':>11}{'priority B':>12}{'prob. A':>9}{'prob. B':>9}{'share A':>10}{'share B':>10}{'expected A':>12}")
    cases = [(0, 0, 1.0, 1.0, 0.5), (0, 0, 0.3, 0.7, 0.3), (0, 0, 0.9, 0.1, 0.9), (1, 0, 1.0, 1.0, 1.0),
             (0, 1, 0.9, 0.1, 0.0)]
    for priority_a, priority_b, probability_a, probability_b, expected in cases:
        random.seed(SEED)
        net = conflict_net(priority_a, priority_b, probability_a, probability_b)
        PetriSim(net).go(time_mod)
        count_a, count_b = net.places[2].mark, net.places[3].mark
        total = count_a + count_b
        log(f"{priority_a:>11}{priority_b:>12}{probability_a:>9.1f}{probability_b:>9.1f}{count_a / total:>10.4f}"
            f"{count_b / total:>10.4f}{expected:>12.1f}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with Pool() as pool:
        base = verification_table(pool)
    analytic_check(base)
    generator_check()
    conflict_check()
    complexity_check()
    size_check()
    channels_check()
    with open(os.path.join(RESULTS_DIR, "verification.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
