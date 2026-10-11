import math
import os
import random
import statistics as st
from multiprocessing import Pool

import matplotlib.pyplot as plt

from model import BASE_PARAMS, build_net, get_results, run_model
from petri_sim import PetriSim


TIME_MOD = 300000
WARMUP = 1000
BETA = 0.95
ACCURACY = 0.01
PILOT_RUNS = 20
TRANSIENT_RUNS = 5
TRANSIENT_TIME = 600000
TRANSIENT_STEP = 10000
TRANSIENT_EPS = {"mean_stay": 1.0, "lost_per_failure": 0.1}
RESPONSES = ["mean_stay", "lost_per_failure"]
RESPONSE_NAMES = {
    "mean_stay": "Середній час перебування в загальмованому стані, с",
    "lost_per_failure": "Середня кількість пропущених даних на одну відмову",
}

FACTORS = [
    ("check_period", 20.0, 40.0),
    ("switch_time", 3.0, 7.0),
    ("process_time", 2.0, 4.0),
]
CHECK_PERIODS = [5, 10, 15, 20, 30, 40, 50, 60]
REPAIR_TIMES = [50.0, 100.0, 150.0]
PROPOSALS = [
    ("base", {}),
    ("check period 10 s", {"check_period": 10.0}),
    ("switch time 1 s", {"switch_time": 1.0}),
    ("check period 10 s + switch time 1 s", {"check_period": 10.0, "switch_time": 1.0}),
]

COCHRAN_CRIT = {(8, 33): 0.2060}
STUDENT_CRIT = {264: 1.9690}
FISHER_CRIT = {(1, 264): 3.8769, (2, 264): 3.0300, (3, 264): 2.6388, (4, 264): 2.4058, (5, 264): 2.2482,
               (6, 264): 2.1330, (7, 264): 2.0444, (2, 99): 3.0882}

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
out_lines = []


def log(text=""):
    print(text)
    out_lines.append(text)


def run_one(args):
    params, seed = args
    return run_model(params, TIME_MOD, seed, WARMUP)


def run_series(pool, params, seeds):
    return pool.map(run_one, [(params, seed) for seed in seeds])


def with_params(changes):
    params = dict(BASE_PARAMS)
    params.update(changes)
    if "data_mean" in changes:
        params["slow_mean"] = 2 * params["data_mean"]
        params["slow_dev"] = 2 * params["data_dev"]
    return params


def setup_plots():
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
    plt.rcParams["font.size"] = 12


def transient_run(seed):
    random.seed(seed)
    net = build_net(BASE_PARAMS)
    sim = PetriSim(net)
    points = []
    t = TRANSIENT_STEP
    while t <= TRANSIENT_TIME:
        sim.go(t)
        r = get_results(net, sim)
        points.append((t, r["mean_stay"], r["lost_per_failure"]))
        t += TRANSIENT_STEP
    return points


def transient_study(pool):
    log("\n=============== 1. TRANSIENT PERIOD ===============")
    log(f"runs = {TRANSIENT_RUNS}, check every {TRANSIENT_STEP} s up to {TRANSIENT_TIME} s, eps = {TRANSIENT_EPS}")
    runs = pool.map(transient_run, range(1, TRANSIENT_RUNS + 1))
    times = [p[0] for p in runs[0]]
    found = {}
    for k, name in enumerate(RESPONSES):
        diffs = []
        for i in range(len(times)):
            values = [run[i][k + 1] for run in runs]
            diffs.append(max(values) - min(values))
        found[name] = times[-1]
        for i in range(len(times) - 1, -1, -1):
            if diffs[i] >= TRANSIENT_EPS[name]:
                break
            found[name] = times[i]
        log(f"{name}: max difference between runs")
        for i in range(len(times)):
            if times[i] % 50000 == 0 or times[i] <= 50000:
                values = " ".join(f"{run[i][k + 1]:8.4f}" for run in runs)
                log(f"   t = {times[i]:7d} s   diff = {diffs[i]:.4f}   values: {values}")
        log(f"   T for {name} = {found[name]} s")
    log(f"chosen modeling time T = {max(found.values())} s (used TIME_MOD = {TIME_MOD} s, warm-up = {WARMUP} s)")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    styles = ["k-", "k--", "k-.", "k:", "k-"]
    for k, name in enumerate(RESPONSES):
        ax = axes[k]
        for j, run in enumerate(runs):
            ax.plot([p[0] / 1000 for p in run], [p[k + 1] for p in run], styles[j % len(styles)],
                    linewidth=1, label=f"прогін {j + 1}")
        ax.axvline(TIME_MOD / 1000, color="0.5", linewidth=1)
        ax.set_xlabel("Час моделювання, тис. с")
        ax.set_title(("а) " if k == 0 else "б) ") + RESPONSE_NAMES[name], fontsize=10)
        ax.grid(color="0.85")
    axes[0].set_ylabel("Середній час, с")
    axes[1].set_ylabel("Кількість на одну відмову")
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "transient.png"), dpi=200)
    plt.close(fig)


def runs_count(pool):
    log("\n=============== 2. NUMBER OF RUNS ===============")
    seeds = range(101, 101 + PILOT_RUNS)
    res = run_series(pool, BASE_PARAMS, seeds)
    p_need = 1
    for name in RESPONSES:
        values = [r[name] for r in res]
        mean = st.mean(values)
        sigma = st.stdev(values)
        eps = ACCURACY * mean
        p = 20 * (sigma / eps) ** 2
        p_need = max(p_need, math.ceil(p))
        log(f"{name}: mean = {mean:.4f}, sigma = {sigma:.4f}, eps = {eps:.4f}, p = 20*(sigma/eps)^2 = {p:.2f}")
    log(f"number of runs p = {p_need}")
    return p_need


def base_results(pool, p):
    log("\n=============== 3. RESULTS FOR BASE PARAMETERS ===============")
    res = run_series(pool, BASE_PARAMS, range(1001, 1001 + p))
    names = RESPONSES + ["slowed_per_failure", "lost_on_arrival", "lost_in_processing", "failures_per_hour",
                         "lost_per_hour", "slowed_per_hour", "lost_share", "detect_delay", "no_control_time",
                         "main_share", "reserve_share", "no_control_share"]
    log(f"p = {p} runs, T = {TIME_MOD} s each")
    for name in names:
        values = [r[name] for r in res]
        mean = st.mean(values)
        sigma = st.stdev(values)
        eps = sigma / math.sqrt(p * (1 - BETA))
        log(f"{name:<20} mean = {mean:10.4f}  sigma = {sigma:8.4f}  min = {min(values):10.4f}  max = {max(values):10.4f}  eps = {eps:.4f}")


def factor_experiment(pool, p):
    log("\n=============== 4. FULL FACTORIAL EXPERIMENT 2^3 ===============")
    n = 2 ** len(FACTORS)
    plan = []
    for j in range(n):
        plan.append([1 if (j >> i) & 1 else -1 for i in range(len(FACTORS))])
    for name, low, high in FACTORS:
        log(f"factor {name}: X0 = {(low + high) / 2}, delta = {(high - low) / 2}, levels {low} / {high}")
    columns = [("b0", []), ("b1", [0]), ("b2", [1]), ("b3", [2]), ("b12", [0, 1]), ("b13", [0, 2]),
               ("b23", [1, 2]), ("b123", [0, 1, 2])]
    results = []
    for j, row in enumerate(plan):
        changes = {}
        for i, (name, low, high) in enumerate(FACTORS):
            changes[name] = high if row[i] == 1 else low
        res = run_series(pool, with_params(changes), range(10000 * (j + 1), 10000 * (j + 1) + p))
        results.append(res)
    for name in RESPONSES:
        log(f"\nresponse: {name}")
        means = []
        disps = []
        for j, row in enumerate(plan):
            values = [r[name] for r in results[j]]
            means.append(st.mean(values))
            disps.append(st.variance(values))
            log(f"  {j + 1}: x = {row}  y = {means[-1]:.4f}  D = {disps[-1]:.6f}")
        g = max(disps) / sum(disps)
        g_crit = COCHRAN_CRIT.get((n, p - 1))
        if g >= g_crit:
            log(f"  Cochran: G = {g:.4f}, G crit = {g_crit}  -> variances are not equal, regression is not built")
            continue
        log(f"  Cochran: G = {g:.4f}, G crit = {g_crit}  -> reproducible")
        d = sum(disps) / n
        t_crit = STUDENT_CRIT.get(n * (p - 1))
        coefs = []
        significant = []
        for title, idx in columns:
            b = 0.0
            for j, row in enumerate(plan):
                x = 1
                for i in idx:
                    x *= row[i]
                b += means[j] * x
            b /= n
            t_value = abs(b) * math.sqrt(n * p / d)
            coefs.append((title, idx, b))
            is_sign = t_crit is not None and t_value > t_crit
            if is_sign:
                significant.append((title, idx, b))
            log(f"  {title:<5} = {b:10.4f}   t = {t_value:9.2f}   {'significant' if is_sign else 'not significant'}")
        log(f"  Student t crit = {t_crit}")
        l_count = len(significant)
        if l_count < n:
            s_ad = 0.0
            for j, row in enumerate(plan):
                y_reg = 0.0
                for title, idx, b in significant:
                    x = 1
                    for i in idx:
                        x *= row[i]
                    y_reg += b * x
                s_ad += (means[j] - y_reg) ** 2
            d_ad = p * s_ad / (n - l_count)
            f_value = d_ad / d
            f_crit = FISHER_CRIT.get((n - l_count, n * (p - 1)))
            log(f"  Fisher: D_ad = {d_ad:.6f}, D = {d:.6f}, F = {f_value:.4f}, F crit = {f_crit}"
                f"  -> {'adequate' if f_crit and f_value < f_crit else 'not adequate'}")
        else:
            log("  all coefficients are significant, adequacy check is not needed")
        equation = " ".join(f"{b:+.4f}*x{''.join(str(i + 1) for i in idx)}" if idx else f"{b:.4f}"
                            for title, idx, b in significant)
        log(f"  regression: y = {equation}")


def check_period_study(pool, p):
    log("\n=============== 5. INFLUENCE OF CHECK PERIOD ===============")
    rows = []
    for k, period in enumerate(CHECK_PERIODS):
        res = run_series(pool, with_params({"check_period": float(period)}), range(20000 + 100 * k, 20000 + 100 * k + p))
        row = [period] + [st.mean([r[name] for r in res]) for name in RESPONSES + ["lost_per_hour", "slowed_per_hour"]]
        rows.append(row)
        log(f"check period = {period:3d} s   mean stay = {row[1]:8.4f}   lost per failure = {row[2]:7.4f}"
            f"   lost per hour = {row[3]:8.4f}   slowed per hour = {row[4]:9.4f}")
    for k, name in enumerate(RESPONSES):
        xs = [r[0] for r in rows]
        ys = [r[k + 1] for r in rows]
        x_mean = st.mean(xs)
        y_mean = st.mean(ys)
        b1 = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / sum((x - x_mean) ** 2 for x in xs)
        b0 = y_mean - b1 * x_mean
        s_res = sum((y - (b0 + b1 * x)) ** 2 for x, y in zip(xs, ys))
        s_all = sum((y - y_mean) ** 2 for y in ys)
        r_index = math.sqrt(1 - s_res / s_all)
        log(f"{name}: y = {b0:.4f} + {b1:.4f}*T_check, correlation index R = {r_index:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for k, name in enumerate(RESPONSES):
        ax = axes[k]
        ax.plot([r[0] for r in rows], [r[k + 1] for r in rows], "k-o", markerfacecolor="white")
        ax.set_xlabel("Період сигналу працездатності, с")
        ax.set_title(("а) " if k == 0 else "б) ") + RESPONSE_NAMES[name], fontsize=10)
        ax.grid(color="0.85")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Середній час, с")
    axes[1].set_ylabel("Кількість на одну відмову")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "check_period.png"), dpi=200)
    plt.close(fig)


def anova_study(pool, p):
    log("\n=============== 6. ANOVA: REPAIR TIME ===============")
    q = len(REPAIR_TIMES)
    groups = []
    for k, repair in enumerate(REPAIR_TIMES):
        groups.append(run_series(pool, with_params({"repair_time": repair}), range(30000 + 100 * k, 30000 + 100 * k + p)))
    for name in RESPONSES + ["lost_per_hour"]:
        means = [st.mean([r[name] for r in g]) for g in groups]
        total = st.mean(means)
        s_fact = p * sum((m - total) ** 2 for m in means)
        s_res = sum(sum((r[name] - means[k]) ** 2 for r in g) for k, g in enumerate(groups))
        d_fact = s_fact / (q - 1)
        d_res = s_res / (q * (p - 1))
        f_value = d_fact / d_res
        f_crit = FISHER_CRIT.get((q - 1, q * (p - 1)))
        level_text = "  ".join(f"{REPAIR_TIMES[k]:.0f} s: {means[k]:.4f}" for k in range(q))
        log(f"{name}: {level_text}")
        log(f"   S_fact = {s_fact:.6f}, S_res = {s_res:.6f}, d_fact = {d_fact:.6f}, d_res = {d_res:.6f},"
            f" F = {f_value:.4f}, F crit = {f_crit} -> {'significant' if f_crit and f_value > f_crit else 'not significant'}")


def proposals_study(pool, p):
    log("\n=============== 7. PROPOSALS (TRIAL RUNS) ===============")
    base = None
    for k, (title, changes) in enumerate(PROPOSALS):
        res = run_series(pool, with_params(changes), range(40000 + 100 * k, 40000 + 100 * k + p))
        row = {name: st.mean([r[name] for r in res]) for name in RESPONSES + ["lost_per_hour", "slowed_per_hour"]}
        if base is None:
            base = row
        changes_text = "  ".join(f"{name} = {row[name]:.4f} ({100 * (row[name] - base[name]) / base[name]:+.1f} %)" for name in row)
        log(f"{title}: {changes_text}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    setup_plots()
    with Pool() as pool:
        transient_study(pool)
        p_runs = runs_count(pool)
        base_results(pool, p_runs)
        factor_experiment(pool, p_runs)
        check_period_study(pool, p_runs)
        anova_study(pool, p_runs)
        proposals_study(pool, p_runs)
    with open(os.path.join(RESULTS_DIR, "experiments.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
