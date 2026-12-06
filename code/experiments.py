import math
import os
import random
import statistics as st
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy import stats

from model import BASE_PARAMS, build_net, get_results, run_model
from petri_sim import PetriSim


TIME_MOD = 12000000
WARMUP = 1000
BETA = 0.95
ALPHA = 0.05
ACCURACY = 0.01
PILOT_RUNS = 20
MIN_RUNS = 5
MAX_RUNS = 60
TRANSIENT_RUNS = 5
TRANSIENT_TIME = 20000000
TRANSIENT_STEP = 100000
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
CHECK_PERIODS = list(range(5, 65, 5))
REPAIR_TIMES = [50.0, 100.0, 150.0]
PROPOSALS = [
    ("base", {}),
    ("check period 10 s", {"check_period": 10.0}),
    ("switch time 1 s", {"switch_time": 1.0}),
    ("check period 10 s + switch time 1 s", {"check_period": 10.0, "switch_time": 1.0}),
]

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
out_lines = []


def log(text=""):
    print(text)
    out_lines.append(text)


def fisher_crit(f1, f2):
    return stats.f.ppf(1 - ALPHA, f1, f2)


def run_one(args):
    params, seed = args
    return run_model(params, TIME_MOD, seed, WARMUP)


def run_series(pool, params, seeds):
    return pool.map(run_one, [(params, seed) for seed in seeds])


def runs_needed(res):
    p_need = MIN_RUNS
    for name in RESPONSES:
        values = [r[name] for r in res]
        eps = ACCURACY * st.mean(values)
        p_need = max(p_need, math.ceil(st.variance(values) / (eps ** 2 * (1 - BETA))))
    return min(p_need, MAX_RUNS)


def run_point(pool, params, seed0, p_min=MIN_RUNS):
    """Runs the model until every response reaches the required accuracy (formula (4.2) for this point)."""
    res = run_series(pool, params, range(seed0, seed0 + p_min))
    p_need = max(runs_needed(res), p_min)
    while len(res) < p_need:
        res += run_series(pool, params, range(seed0 + len(res), seed0 + p_need))
        p_need = max(runs_needed(res), p_min)
    return res


def top_up(pool, groups, params_list, seeds0):
    """Makes the number of runs equal in all groups (needed for the analysis of variance)."""
    p = max(len(g) for g in groups)
    for k, g in enumerate(groups):
        if len(g) < p:
            g += run_series(pool, params_list[k], range(seeds0[k] + len(g), seeds0[k] + p))
    return p


def achieved_eps(values):
    return st.stdev(values) / math.sqrt(len(values) * (1 - BETA))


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


def comma_axes(ax):
    formatter = FuncFormatter(lambda v, pos: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)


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
    runs = pool.map(transient_run, range(1, TRANSIENT_RUNS + 1))
    times = [p[0] for p in runs[0]]
    eps = {}
    for k, name in enumerate(RESPONSES):
        eps[name] = ACCURACY * st.mean(run[-1][k + 1] for run in runs)
    log(f"runs = {TRANSIENT_RUNS}, check every {TRANSIENT_STEP} s up to {TRANSIENT_TIME} s, "
        f"eps = {ACCURACY * 100:.0f} % of the mean: " + ", ".join(f"{name} = {eps[name]:.4f}" for name in RESPONSES))
    found = {}
    for k, name in enumerate(RESPONSES):
        diffs = []
        for i in range(len(times)):
            values = [run[i][k + 1] for run in runs]
            diffs.append(max(values) - min(values))
        found[name] = None
        for i in range(len(times) - 1, -1, -1):
            if diffs[i] >= eps[name]:
                break
            found[name] = times[i]
        log(f"{name}: max difference between runs")
        for i in range(len(times)):
            if times[i] % 500000 == 0 or times[i] <= 300000:
                values = " ".join(f"{run[i][k + 1]:8.4f}" for run in runs)
                log(f"   t = {times[i]:8d} s   diff = {diffs[i]:.4f}   values: {values}")
        log(f"   T for {name} = {found[name]} s")
    if None in found.values():
        log(f"condition (4.1) is not reached up to {TRANSIENT_TIME} s")
    else:
        log(f"transient period by condition (4.1) T = {max(found.values())} s, "
            f"used run length TIME_MOD = {TIME_MOD} s, statistics collected after warm-up = {WARMUP} s")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    styles = [("-", "0.0"), ("--", "0.0"), ("-.", "0.0"), (":", "0.0"), ("-", "0.6")]
    for k, name in enumerate(RESPONSES):
        ax = axes[k]
        for j, run in enumerate(runs):
            line, color = styles[j % len(styles)]
            ax.plot([p[0] / 1e6 for p in run], [p[k + 1] for p in run], linestyle=line, color=color,
                    linewidth=1, label=f"прогін {j + 1}")
        ax.axvline(TIME_MOD / 1e6, color="0.3", linewidth=0.8, linestyle=(0, (1, 3)))
        ax.text(TIME_MOD / 1e6, ax.get_ylim()[1], " Tмод", va="top", fontsize=9)
        comma_axes(ax)
        ax.set_xlabel("Час моделювання, млн с")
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
        p = sigma ** 2 / (eps ** 2 * (1 - BETA))
        p_need = max(p_need, math.ceil(p))
        log(f"{name}: mean = {mean:.4f}, sigma = {sigma:.5f}, eps = {eps:.4f}, p = 20*(sigma/eps)^2 = {p:.2f}")
    p_runs = max(p_need, MIN_RUNS)
    log(f"number of runs by formula = {p_need}, used p = {p_runs} (not less than {MIN_RUNS})")
    return p_runs


def base_results(pool, p):
    log("\n=============== 3. RESULTS FOR BASE PARAMETERS ===============")
    # p runs by formula (4.2); if the accuracy of these runs is still worse than required, runs are added
    res = run_point(pool, BASE_PARAMS, 1001, p)
    p = len(res)
    names = RESPONSES + ["lost_on_arrival", "lost_in_processing", "slowed_per_failure", "failures_per_hour",
                         "lost_per_hour", "slowed_per_hour", "detect_delay", "no_control_time",
                         "main_share", "reserve_share", "no_control_share"]
    log(f"p = {p} runs, T = {TIME_MOD} s each")
    for name in names:
        values = [r[name] for r in res]
        mean = st.mean(values)
        sigma = st.stdev(values)
        eps = sigma / math.sqrt(p * (1 - BETA))
        log(f"{name:<20} mean = {mean:10.4f}  sigma = {sigma:8.4f}  min = {min(values):10.4f}  max = {max(values):10.4f}  eps = {eps:.4f}")


def correlation_index(ys, ys_reg):
    y_mean = st.mean(ys)
    s_res = sum((y - y_reg) ** 2 for y, y_reg in zip(ys, ys_reg))
    s_all = sum((y - y_mean) ** 2 for y in ys)
    return math.sqrt(1 - s_res / s_all)


def factor_experiment(pool):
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
        results.append(run_point(pool, with_params(changes), 10000 * (j + 1)))
    for name in RESPONSES:
        log(f"\nresponse: {name}")
        means = []
        eps_list = []
        for j, row in enumerate(plan):
            values = [r[name] for r in results[j]]
            means.append(st.mean(values))
            eps_list.append(achieved_eps(values))
            log(f"  {j + 1}: x = {row}  p = {len(values):2d}  y = {means[-1]:.4f}  sigma = {st.stdev(values):.4f}"
                f"  eps = {eps_list[-1]:.4f} ({100 * eps_list[-1] / means[-1]:.2f} %)")
        coefs = []
        for title, idx in columns:
            b = 0.0
            for j, row in enumerate(plan):
                x = 1
                for i in idx:
                    x *= row[i]
                b += means[j] * x
            b /= n
            coefs.append((title, idx, b))
        # every point is measured with accuracy not worse than eps_j = ACCURACY * y_j, so a coefficient (4.6)
        # is known with accuracy eps_b = sqrt(sum eps_j^2) / N, smaller coefficients are not distinguished from zero
        eps_b = math.sqrt(sum((ACCURACY * y) ** 2 for y in means)) / n
        log(f"  accuracy of coefficients eps_b = sqrt(sum (0.01*y_j)^2) / N = {eps_b:.4f}")
        for title, idx, b in coefs:
            mark = "kept" if not idx or abs(b) > eps_b else "less than eps_b"
            log(f"  {title:<5} = {b:10.4f}   {mark}")

        def predict(terms, row):
            y = 0.0
            for title, idx, b in terms:
                x = 1
                for i in idx:
                    x *= row[i]
                y += b * x
            return y

        linear = coefs[:len(FACTORS) + 1]
        r_linear = correlation_index(means, [predict(linear, row) for row in plan])
        kept = [c for c in coefs if not c[1] or abs(c[2]) > eps_b]
        r_kept = correlation_index(means, [predict(kept, row) for row in plan])
        names = {(): "", (0,): "x1", (1,): "x2", (2,): "x3", (0, 1): "x1*x2", (0, 2): "x1*x3", (1, 2): "x2*x3",
                 (0, 1, 2): "x1*x2*x3"}
        equation = " ".join(f"{b:+.4f}*{names[tuple(idx)]}" if idx else f"{b:.4f}" for title, idx, b in kept)
        log(f"  linear regression without interactions: correlation index R = {r_linear:.4f}")
        log(f"  regression with kept terms: y = {equation}, correlation index R = {r_kept:.4f}")


def least_squares(xs, ys, degree):
    # least squares: b = (X^T X)^-1 X^T Y
    x_matrix = np.array([[x ** d for d in range(degree + 1)] for x in xs])
    y_vector = np.array(ys)
    b = np.linalg.solve(x_matrix.T @ x_matrix, x_matrix.T @ y_vector)
    return [float(v) for v in b]


def check_period_study(pool):
    log("\n=============== 5. INFLUENCE OF CHECK PERIOD ===============")
    rows = []
    for k, period in enumerate(CHECK_PERIODS):
        res = run_point(pool, with_params({"check_period": float(period)}), 20000 + 100 * k)
        row = {"period": period, "p": len(res)}
        for name in RESPONSES + ["lost_per_hour", "slowed_per_hour"]:
            row[name] = st.mean([r[name] for r in res])
        for name in RESPONSES:
            row["eps_" + name] = achieved_eps([r[name] for r in res])
        rows.append(row)
        log(f"check period = {period:3d} s   p = {row['p']:2d}   mean stay = {row['mean_stay']:8.4f}"
            f" (eps {row['eps_mean_stay']:.4f})   lost per failure = {row['lost_per_failure']:7.4f}"
            f" (eps {row['eps_lost_per_failure']:.4f})   lost per hour = {row['lost_per_hour']:8.4f}"
            f"   slowed per hour = {row['slowed_per_hour']:9.4f}")
    x0 = (CHECK_PERIODS[0] + CHECK_PERIODS[-1]) / 2
    delta = (CHECK_PERIODS[-1] - CHECK_PERIODS[0]) / 2
    xs = [(r["period"] - x0) / delta for r in rows]
    log(f"normalized factor x = (T_check - {x0}) / {delta}")
    fits = {}
    for name in RESPONSES:
        ys = [r[name] for r in rows]
        for degree in (1, 2):
            b = least_squares(xs, ys, degree)
            r_index = correlation_index(ys, [sum(b[d] * x ** d for d in range(degree + 1)) for x in xs])
            fits[(name, degree)] = b
            terms = " ".join(f"{b[d]:+.4f}*x^{d}" if d else f"{b[d]:.4f}" for d in range(degree + 1))
            log(f"{name}: degree {degree}: y = {terms}, correlation index R = {r_index:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for k, name in enumerate(RESPONSES):
        ax = axes[k]
        ax.plot([r["period"] for r in rows], [r[name] for r in rows], "ko", markerfacecolor="white",
                label="модель")
        grid = [CHECK_PERIODS[0] + i * (CHECK_PERIODS[-1] - CHECK_PERIODS[0]) / 100 for i in range(101)]
        degree = 2 if name == "mean_stay" else 1
        b = fits[(name, degree)]
        ax.plot(grid, [sum(b[d] * ((g - x0) / delta) ** d for d in range(degree + 1)) for g in grid], "k-",
                linewidth=1, label="рівняння регресії")
        ax.set_xlabel("Період сигналу працездатності, с")
        ax.set_title(("а) " if k == 0 else "б) ") + RESPONSE_NAMES[name], fontsize=10)
        ax.grid(color="0.85")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=9)
        comma_axes(ax)
    axes[0].set_ylabel("Середній час, с")
    axes[1].set_ylabel("Кількість на одну відмову")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "check_period.png"), dpi=200)
    plt.close(fig)


def anova(groups, name, labels):
    q = len(groups)
    p = len(groups[0])
    means = [st.mean([r[name] for r in g]) for g in groups]
    total = st.mean(means)
    s_fact = p * sum((m - total) ** 2 for m in means)
    s_res = sum(sum((r[name] - means[k]) ** 2 for r in g) for k, g in enumerate(groups))
    d_fact = s_fact / (q - 1)
    d_res = s_res / (q * (p - 1))
    f_value = d_fact / d_res
    f_crit = fisher_crit(q - 1, q * (p - 1))
    f_alt = (s_fact / (q * p - 1)) / d_res
    f_alt_crit = fisher_crit(q * p - 1, q * (p - 1))
    level_text = "  ".join(f"{labels[k]}: {means[k]:.4f}" for k in range(q))
    log(f"{name}: {level_text}")
    log(f"   q = {q}, p = {p}, S_fact = {s_fact:.6f}, S_res = {s_res:.6f}, D_fact = {d_fact:.6f}, D_res = {d_res:.6f},"
        f" F = {f_value:.4f}, F crit({q - 1}; {q * (p - 1)}) = {f_crit:.4f}"
        f" -> {'significant' if f_value > f_crit else 'not significant'}")
    log(f"   with D_fact = S_fact / (q*p - 1): F = {f_alt:.4f}, F crit({q * p - 1}; {q * (p - 1)}) = {f_alt_crit:.4f}"
        f" -> {'significant' if f_alt > f_alt_crit else 'not significant'}")


def anova_study(pool):
    log("\n=============== 6. ANOVA: REPAIR TIME ===============")
    params_list = [with_params({"repair_time": repair}) for repair in REPAIR_TIMES]
    seeds0 = [30000 + 100 * k for k in range(len(REPAIR_TIMES))]
    groups = [run_point(pool, params_list[k], seeds0[k]) for k in range(len(REPAIR_TIMES))]
    p = top_up(pool, groups, params_list, seeds0)
    log(f"runs in every group p = {p}")
    for name in RESPONSES + ["lost_per_hour"]:
        anova(groups, name, [f"{repair:.0f} s" for repair in REPAIR_TIMES])


def proposals_study(pool):
    log("\n=============== 7. PROPOSALS (TRIAL RUNS) ===============")
    params_list = [with_params(changes) for title, changes in PROPOSALS]
    seeds0 = [40000 + 100 * k for k in range(len(PROPOSALS))]
    groups = [run_point(pool, params_list[k], seeds0[k]) for k in range(len(PROPOSALS))]
    p = top_up(pool, groups, params_list, seeds0)
    log(f"runs for every variant p = {p}")
    names = RESPONSES + ["lost_per_hour", "slowed_per_hour"]
    base = None
    for k, (title, changes) in enumerate(PROPOSALS):
        row = {name: st.mean([r[name] for r in groups[k]]) for name in names}
        eps = {name: achieved_eps([r[name] for r in groups[k]]) for name in RESPONSES}
        if base is None:
            base = row
        changes_text = "  ".join(f"{name} = {row[name]:.4f} ({100 * (row[name] - base[name]) / base[name]:+.1f} %)"
                                 for name in names)
        eps_text = "  ".join(f"eps {name} = {eps[name]:.4f}" for name in RESPONSES)
        log(f"{title}: {changes_text}")
        log(f"   {eps_text}")
    log("analysis of variance, factor = variant of the system:")
    for name in RESPONSES:
        anova(groups, name, [str(k + 1) for k in range(len(PROPOSALS))])


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    setup_plots()
    with Pool() as pool:
        transient_study(pool)
        p_runs = runs_count(pool)
        base_results(pool, p_runs)
        factor_experiment(pool)
        check_period_study(pool)
        anova_study(pool)
        proposals_study(pool)
    with open(os.path.join(RESULTS_DIR, "experiments.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
