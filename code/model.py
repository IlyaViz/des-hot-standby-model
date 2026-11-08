import math
import random

from petri_sim import ArcIn, ArcOut, PetriNet, PetriSim, Place, Transition


BASE_PARAMS = {
    "data_mean": 10.0,
    "data_dev": 2.0,
    "slow_mean": 20.0,
    "slow_dev": 4.0,
    "process_time": 3.0,
    "check_period": 30.0,
    "switch_time": 5.0,
    "fail_mean": 300.0,
    "fail_dev": 30.0,
    "repair_time": 100.0,
}

PLACE_TITLES = {
    "P1": "Нормальний темп",
    "P2": "Загальмований темп",
    "P3": "Керуючий сигнал отримано",
    "P4": "Дані надійшли до АСУ",
    "P5": "Дані оброблено основним",
    "P6": "Пропущені дані при надходженні",
    "P7": "Основний керує процесом",
    "P8": "Основний справний",
    "P9": "Відмова не виявлена",
    "P10": "Такт перевірки",
    "P11": "Резерв керує процесом",
    "P12": "Основний на відновленні",
    "P13": "Резерв підключився",
    "P14": "Кількість відмов",
    "P15": "Основний відновлено",
    "P16": "Кількість перебувань у загальмованому стані",
    "P17": "Пропущені дані під час обробки",
    "P18": "Момент перевірки сигналу",
    "P19": "Кількість перевірок без підключення резерву",
}

TRANSITION_TITLES = {
    "T1": "Нормальний інтервал",
    "T2": "Початок гальмування",
    "T3": "Продовження гальмування",
    "T4": "Повернення до нормального темпу",
    "T5": "Обробка основним",
    "T6": "Обробка резервним",
    "T7": "Пропуск даних (немає керуючого комп'ютера)",
    "T8": "Сигнал від основного",
    "T9": "Пропуск даних (відмова під час обробки)",
    "T10": "Відмова основного",
    "T11": "Основний перестає керувати",
    "T12": "Такт сигналу працездатності",
    "T13": "Підключення резерву",
    "T14": "Відновлення основного",
    "T15": "Повернення основного",
    "T16": "Сигнал резерву про підключення",
    "T17": "Сигнал уже є",
    "T18": "Перевірка без підключення резерву",
}


def build_net(params, transition_class=Transition):
    if params["process_time"] >= params["data_mean"] - params["data_dev"]:
        raise ValueError("process time must be less than the shortest interval between data sets")
    p = {}
    start_marks = {"P1": 1, "P3": 1, "P4": 1, "P7": 1, "P8": 1, "P10": 1}
    for name in PLACE_TITLES:
        p[name] = Place(name, start_marks.get(name, 0))

    t = {
        "T1": transition_class("T1", params["data_mean"], params["data_dev"], "unif", priority=1),
        "T2": transition_class("T2", params["slow_mean"], params["slow_dev"], "unif"),
        "T3": transition_class("T3", params["slow_mean"], params["slow_dev"], "unif"),
        "T4": transition_class("T4", params["data_mean"], params["data_dev"], "unif", priority=1),
        "T5": transition_class("T5", params["process_time"], priority=1),
        "T6": transition_class("T6", params["process_time"], priority=1),
        "T7": transition_class("T7", 0.0),
        "T8": transition_class("T8", 0.0, priority=1),
        "T9": transition_class("T9", 0.0),
        "T10": transition_class("T10", params["fail_mean"], params["fail_dev"], "unif"),
        "T11": transition_class("T11", 0.0, priority=2),
        "T12": transition_class("T12", params["check_period"]),
        "T13": transition_class("T13", params["switch_time"], priority=1),
        "T14": transition_class("T14", params["repair_time"]),
        "T15": transition_class("T15", 0.0, priority=2),
        "T16": transition_class("T16", 0.0, priority=1),
        "T17": transition_class("T17", 0.0, priority=2),
        "T18": transition_class("T18", 0.0),
    }

    ArcIn(p["P1"], t["T1"])
    ArcIn(p["P3"], t["T1"])
    ArcOut(t["T1"], p["P1"])
    ArcOut(t["T1"], p["P4"])

    ArcIn(p["P1"], t["T2"])
    ArcOut(t["T2"], p["P2"])
    ArcOut(t["T2"], p["P4"])
    ArcOut(t["T2"], p["P16"])

    ArcIn(p["P2"], t["T3"])
    ArcOut(t["T3"], p["P2"])
    ArcOut(t["T3"], p["P4"])

    ArcIn(p["P2"], t["T4"])
    ArcIn(p["P3"], t["T4"])
    ArcOut(t["T4"], p["P1"])
    ArcOut(t["T4"], p["P4"])

    ArcIn(p["P4"], t["T5"])
    ArcIn(p["P7"], t["T5"], info=True)
    ArcOut(t["T5"], p["P5"])

    ArcIn(p["P4"], t["T6"])
    ArcIn(p["P11"], t["T6"], info=True)
    ArcOut(t["T6"], p["P3"])

    ArcIn(p["P4"], t["T7"])
    ArcOut(t["T7"], p["P6"])

    ArcIn(p["P5"], t["T8"])
    ArcIn(p["P7"], t["T8"], info=True)
    ArcOut(t["T8"], p["P3"])

    ArcIn(p["P5"], t["T9"])
    ArcOut(t["T9"], p["P17"])

    ArcIn(p["P8"], t["T10"])
    ArcOut(t["T10"], p["P9"])

    ArcIn(p["P7"], t["T11"])
    ArcIn(p["P9"], t["T11"], info=True)
    ArcOut(t["T11"], p["P14"])

    ArcIn(p["P10"], t["T12"])
    ArcOut(t["T12"], p["P10"])
    ArcOut(t["T12"], p["P18"])

    ArcIn(p["P9"], t["T13"])
    ArcIn(p["P18"], t["T13"])
    ArcOut(t["T13"], p["P11"])
    ArcOut(t["T13"], p["P12"])
    ArcOut(t["T13"], p["P13"])

    ArcIn(p["P12"], t["T14"])
    ArcOut(t["T14"], p["P15"])

    ArcIn(p["P15"], t["T15"])
    ArcIn(p["P11"], t["T15"])
    ArcOut(t["T15"], p["P7"])
    ArcOut(t["T15"], p["P8"])

    ArcIn(p["P13"], t["T16"])
    ArcOut(t["T16"], p["P3"])

    ArcIn(p["P13"], t["T17"])
    ArcIn(p["P3"], t["T17"])
    ArcOut(t["T17"], p["P3"])

    ArcIn(p["P18"], t["T18"])
    ArcOut(t["T18"], p["P19"])

    return PetriNet("hot standby", list(p.values()), list(t.values()))


def get_results(net, sim):
    p = {pl.name: pl for pl in net.places}
    t = {tr.name: tr for tr in net.transitions}
    time = sim.stat_time
    failures = p["P14"].count()
    lost_on_arrival = p["P6"].count()
    lost_in_processing = p["P17"].count()
    lost = lost_on_arrival + lost_in_processing
    stays = p["P16"].count()
    slowed_time = t["T2"].busy_sum + t["T3"].busy_sum
    no_control_time = p["P9"].mark_sum + t["T13"].busy_sum
    return {
        "time": time,
        "failures": failures,
        "lost": lost,
        "stays": stays,
        "mean_stay": slowed_time / stays if stays else math.nan,
        "lost_per_failure": lost / failures if failures else math.nan,
        "lost_on_arrival": lost_on_arrival / failures if failures else math.nan,
        "lost_in_processing": lost_in_processing / failures if failures else math.nan,
        "slowed_per_failure": slowed_time / failures if failures else math.nan,
        "failures_per_hour": 3600 * failures / time,
        "lost_per_hour": 3600 * lost / time,
        "slowed_per_hour": 3600 * slowed_time / time,
        "detect_delay": p["P9"].mark_sum / failures if failures else math.nan,
        "no_control_time": no_control_time / failures if failures else math.nan,
        "main_share": p["P7"].mark_sum / time,
        "reserve_share": p["P11"].mark_sum / time,
        "no_control_share": no_control_time / time,
        "main_load": t["T5"].busy_sum / time,
        "reserve_load": t["T6"].busy_sum / time,
        "max_marks": {pl.name: pl.max_mark for pl in net.places},
        "max_channels": max(tr.max_channels for tr in net.transitions),
        "steps": sim.steps,
        "entries": sim.entries,
    }


def run_model(params, time_mod, seed, warmup=0.0, protocol_time=0.0, transition_class=Transition):
    random.seed(seed)
    net = build_net(params, transition_class)
    sim = PetriSim(net, protocol_time)
    sim.go(time_mod, warmup)
    return get_results(net, sim)


def print_results(r):
    print("\n-------------RESULTS-------------")
    print(f"modeling time (without warm-up), s       = {r['time']:.1f}")
    print(f"number of failures                       = {r['failures']}")
    print(f"stays in slowed state                    = {r['stays']}")
    print(f"data sets lost                           = {r['lost']}")
    print(f"1) mean stay in slowed state, s          = {r['mean_stay']:.4f}")
    print(f"2) mean lost data sets per failure       = {r['lost_per_failure']:.4f}")
    print(f"   lost on arrival per failure           = {r['lost_on_arrival']:.4f}")
    print(f"   lost in processing per failure        = {r['lost_in_processing']:.4f}")
    print(f"   slowed time per failure, s            = {r['slowed_per_failure']:.4f}")
    print(f"   failures per hour                     = {r['failures_per_hour']:.4f}")
    print(f"   lost data sets per hour               = {r['lost_per_hour']:.4f}")
    print(f"   slowed time per hour, s               = {r['slowed_per_hour']:.4f}")
    print(f"   mean failure detection delay, s       = {r['detect_delay']:.4f}")
    print(f"   mean time without control, s          = {r['no_control_time']:.4f}")
    print(f"   share of time main computer controls  = {r['main_share']:.4f}")
    print(f"   share of time reserve controls        = {r['reserve_share']:.4f}")
    print(f"   share of time without control         = {r['no_control_share']:.4f}")
    print(f"   load of main computer                 = {r['main_load']:.4f}")
    print(f"   load of reserve computer              = {r['reserve_load']:.4f}")
