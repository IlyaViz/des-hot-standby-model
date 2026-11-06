import os
import time
from multiprocessing import Pool

from model import BASE_PARAMS, run_model
from petri_sim import PetriSim


TIME_MOD = 7000000
WARMUP = 1000
SEED = 7
COUNTERS = ["P6", "P14", "P16", "P17"]
COMPARE_KEYS = ["mean_stay", "lost_per_failure", "lost_on_arrival", "lost_in_processing", "failures_per_hour",
                "lost_per_hour", "slowed_per_hour", "detect_delay", "no_control_time", "main_share",
                "reserve_share", "no_control_share", "events"]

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
    ("check 1 s, switch 0 s", {"check_period": 1.0, "switch_time": 0.0}),
    ("no failures", {"fail_mean": 1e9, "fail_dev": 1.0}),
]

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
out_lines = []


class SingleChannelSim(PetriSim):
    def find_active(self):
        return [t for t in self.net.transitions if t.probability > 0 and not t.time_out and t.condition()]


def log(text=""):
    print(text)
    out_lines.append(text)


def make_params(changes):
    params = dict(BASE_PARAMS)
    params.update(changes)
    return params


def run_one(changes):
    return run_model(make_params(changes), TIME_MOD, SEED, WARMUP)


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
        fail = "inf" if p["fail_mean"] >= 1e8 else f"{p['fail_mean']:.0f}+-{p['fail_dev']:.0f}"
        log(f"{k + 1:>3}  {title:<28}{p['data_mean']:>6.0f}+-{p['data_dev']:<2.0f}{p['slow_mean']:>6.0f}+-{p['slow_dev']:<2.0f}"
            f"{p['process_time']:>9.0f}{p['check_period']:>10.0f}{p['switch_time']:>11.0f}{fail:>11}{p['repair_time']:>11.0f}")
    results = pool.map(run_one, [changes for title, changes in RUNS])
    log("output characteristics:")
    log(f"{'no':>3}{'fail/h':>9}{'lost/fail':>11}{'stay, s':>10}{'lost/h':>9}{'slow/h, s':>11}"
        f"{'detect, s':>11}{'reserve':>9}{'no ctrl':>9}{'max M':>7}{'max |E|':>9}")
    for k, r in enumerate(results):
        max_mark = max(m for name, m in r["max_marks"].items() if name not in COUNTERS)
        log(f"{k + 1:>3}{r['failures_per_hour']:9.3f}{r['lost_per_failure']:11.4f}{r['mean_stay']:10.3f}"
            f"{r['lost_per_hour']:9.3f}{r['slowed_per_hour']:11.3f}{r['detect_delay']:11.3f}"
            f"{r['reserve_share']:9.4f}{r['no_control_share']:9.4f}{max_mark:7d}{r['max_channels']:9d}")
    return results[0]


def analytic_check(r):
    log("\n=============== ANALYTIC CHECK (base parameters) ===============")
    for name, value in expected_values(BASE_PARAMS).items():
        model_value = r[name]
        error = 100 * abs(model_value - value) / value
        log(f"{name:<20} expected = {value:9.4f}   model = {model_value:9.4f}   error = {error:.2f} %")


def complexity_check():
    log("\n=============== RUN TIME OF THE ALGORITHM ===============")
    log(f"{'T, s':>10}{'steps':>10}{'entries':>10}{'time, s':>10}{'steps/s':>12}")
    for time_mod in [1000000, 2000000, 3000000, 4000000, 5000000]:
        start = time.perf_counter()
        r = run_model(BASE_PARAMS, time_mod, SEED)
        spent = time.perf_counter() - start
        log(f"{time_mod:10d}{r['events']:10d}{r['entries']:10d}{spent:10.3f}{r['events'] / spent:12.0f}")


def channels_check(repeats=3):
    log("\n=============== MULTICHANNEL AND SINGLE-CHANNEL TRANSITIONS ===============")
    variants = [("multichannel", PetriSim), ("single-channel", SingleChannelSim)]
    times = {title: [] for title, sim_class in variants}
    results = {}
    for _ in range(repeats):
        for title, sim_class in variants:
            start = time.perf_counter()
            results[title] = run_model(BASE_PARAMS, TIME_MOD, SEED, WARMUP, sim_class=sim_class)
            times[title].append(time.perf_counter() - start)
    for title, sim_class in variants:
        r = results[title]
        log(f"{title:<16} best time of {repeats} = {min(times[title]):7.3f} s   mean stay = {r['mean_stay']:.6f}"
            f"   lost per failure = {r['lost_per_failure']:.6f}")
    same = all(results["multichannel"][key] == results["single-channel"][key] for key in COMPARE_KEYS)
    gain = 100 * (min(times["multichannel"]) - min(times["single-channel"])) / min(times["multichannel"])
    log(f"results are {'identical' if same else 'different'}, single-channel variant is faster by {gain:.1f} %")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with Pool() as pool:
        base = verification_table(pool)
    analytic_check(base)
    complexity_check()
    channels_check()
    with open(os.path.join(RESULTS_DIR, "verification.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
