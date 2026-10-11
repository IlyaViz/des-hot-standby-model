import os
import time

from model import BASE_PARAMS, run_model


TIME_MOD = 300000
WARMUP = 1000
SEED = 7
COUNTERS = ["P6", "P14"]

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


def log(text=""):
    print(text)
    out_lines.append(text)


def expected_values(params):
    detect = params["check_period"] / 2
    cycle = params["fail_mean"] + detect + params["switch_time"] + params["repair_time"]
    return {
        "failures_per_hour": 3600 / cycle,
        "detect_delay": detect,
        "reserve_share": params["repair_time"] / cycle,
        "no_control_share": (detect + params["switch_time"]) / cycle,
    }


def verification_table():
    log(f"=============== VERIFICATION (T = {TIME_MOD} s, warm-up = {WARMUP} s, seed = {SEED}) ===============")
    log(f"{'run':<30}{'fail/h':>8}{'lost/fail':>11}{'stay, s':>9}{'lost/h':>9}{'slow/h, s':>11}"
        f"{'detect, s':>11}{'reserve':>9}{'no ctrl':>9}{'max M':>7}")
    for title, changes in RUNS:
        params = dict(BASE_PARAMS)
        params.update(changes)
        r = run_model(params, TIME_MOD, SEED, WARMUP)
        max_mark = max(m for name, m in r["max_marks"].items() if name not in COUNTERS)
        log(f"{title:<30}{r['failures_per_hour']:8.3f}{r['lost_per_failure']:11.4f}{r['mean_stay']:9.3f}"
            f"{r['lost_per_hour']:9.3f}{r['slowed_per_hour']:11.3f}{r['detect_delay']:11.3f}"
            f"{r['reserve_share']:9.4f}{r['no_control_share']:9.4f}{max_mark:7d}")


def analytic_check():
    log("\n=============== ANALYTIC CHECK (base parameters) ===============")
    r = run_model(BASE_PARAMS, TIME_MOD, SEED, WARMUP)
    for name, value in expected_values(BASE_PARAMS).items():
        model_value = r[name]
        error = 100 * abs(model_value - value) / value
        log(f"{name:<20} expected = {value:9.4f}   model = {model_value:9.4f}   error = {error:.2f} %")


def complexity_check():
    log("\n=============== RUN TIME OF THE ALGORITHM ===============")
    log(f"{'T, s':>10}{'events':>10}{'time, s':>10}{'events/s':>12}")
    for time_mod in [100000, 200000, 300000, 400000, 500000]:
        start = time.perf_counter()
        r = run_model(BASE_PARAMS, time_mod, SEED)
        spent = time.perf_counter() - start
        log(f"{time_mod:10d}{r['events']:10d}{spent:10.3f}{r['events'] / spent:12.0f}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    verification_table()
    analytic_check()
    complexity_check()
    with open(os.path.join(RESULTS_DIR, "verification.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
