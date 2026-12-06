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
    "P3": "Дані послано",
    "P4": "Готовність до наступної посилки",
    "P5": "Дані надійшли до АСУ",
    "P6": "Керуючий сигнал отримано",
    "P7": "Дані оброблено основним",
    "P8": "Основний керує процесом",
    "P9": "Основний справний",
    "P10": "Основний відмовив, сигнал працездатності не надсилається",
    "P11": "Такт сигналу працездатності",
    "P12": "Момент сигналу працездатності",
    "P13": "Резерв керує процесом",
    "P14": "Основний на відновленні",
    "P15": "Основний відновлено",
    "P16": "Кількість відмов",
    "P17": "Кількість переходів у загальмований стан",
    "P18": "Пропущені дані при надходженні",
    "P19": "Пропущені дані під час обробки",
    "P20": "Кількість перевірок без підключення резерву",
}

TRANSITION_TITLES = {
    "T1": "Посилка даних у нормальному темпі",
    "T2": "Посилка даних у загальмованому темпі",
    "T3": "Керуючий сигнал отримано",
    "T4": "Сигнал не отримано, але резерв керує: темп нормальний",
    "T5": "Сигнал не отримано: перехід у загальмований стан",
    "T6": "Сигнал не отримано: темп загальмований",
    "T7": "Резерв підключено: повернення до нормального темпу",
    "T8": "Обробка даних основним",
    "T9": "Обробка даних резервним",
    "T10": "Пропуск даних (немає керуючого комп'ютера)",
    "T11": "Посилка керуючого сигналу основним",
    "T12": "Пропуск даних (відмова під час обробки)",
    "T13": "Відмова основного",
    "T14": "Основний перестає керувати",
    "T15": "Такт сигналу працездатності",
    "T16": "Сигналу працездатності немає: підключення резерву",
    "T17": "Підключення резерву не потрібне",
    "T18": "Відновлення основного",
    "T19": "Повернення основного",
}


def build_net(params, transition_class=Transition):
    if params["process_time"] >= params["data_mean"] - params["data_dev"]:
        raise ValueError("process time must be less than the shortest interval between data sets")
    p = {}
    if params["slow_mean"] != 2 * params["data_mean"] or params["slow_dev"] != 2 * params["data_dev"]:
        raise ValueError("the slowed interval must be twice the normal one")
    if params["repair_time"] <= params["slow_mean"] + params["slow_dev"]:
        raise ValueError("repair time must be longer than the longest slowed interval")
    start_marks = {"P1": 1, "P4": 1, "P6": 1, "P8": 1, "P9": 1, "P11": 1}
    for name in PLACE_TITLES:
        p[name] = Place(name, start_marks.get(name, 0))

    t = {
        "T1": transition_class("T1", params["data_mean"], params["data_dev"], "unif"),
        "T2": transition_class("T2", params["slow_mean"], params["slow_dev"], "unif"),
        "T3": transition_class("T3", 0.0, priority=3),
        "T4": transition_class("T4", 0.0, priority=2),
        "T5": transition_class("T5", 0.0, priority=1),
        "T6": transition_class("T6", 0.0),
        "T7": transition_class("T7", 0.0, priority=1),
        "T8": transition_class("T8", params["process_time"], priority=1),
        "T9": transition_class("T9", params["process_time"], priority=1),
        "T10": transition_class("T10", 0.0),
        "T11": transition_class("T11", 0.0, priority=1),
        "T12": transition_class("T12", 0.0),
        "T13": transition_class("T13", params["fail_mean"], params["fail_dev"], "unif"),
        "T14": transition_class("T14", 0.0, priority=2),
        "T15": transition_class("T15", params["check_period"]),
        "T16": transition_class("T16", params["switch_time"], priority=1),
        "T17": transition_class("T17", 0.0),
        "T18": transition_class("T18", params["repair_time"]),
        "T19": transition_class("T19", 0.0),
    }

    # tempo of the process: the tempo is a state (P1 or P2), sending (T1, T2) takes the interval by this state,
    # the check at the moment of sending (T3-T6) and the return when the reserve is connected (T7)
    ArcIn(p["P4"], t["T1"])
    ArcIn(p["P1"], t["T1"], info=True)
    ArcOut(t["T1"], p["P3"])
    ArcOut(t["T1"], p["P5"])

    ArcIn(p["P4"], t["T2"])
    ArcIn(p["P2"], t["T2"], info=True)
    ArcOut(t["T2"], p["P3"])
    ArcOut(t["T2"], p["P5"])

    # at the moment of sending the conflict for the token in P3 is resolved by priorities:
    # signal received (T3) -> otherwise the reserve controls (T4) -> otherwise slowdown (T5 changes the state,
    # the token stays in P3) -> T6 lets the next interval start in the slowed tempo
    ArcIn(p["P3"], t["T3"])
    ArcIn(p["P6"], t["T3"])
    ArcOut(t["T3"], p["P4"])

    ArcIn(p["P3"], t["T4"])
    ArcIn(p["P13"], t["T4"], info=True)
    ArcOut(t["T4"], p["P4"])

    ArcIn(p["P3"], t["T5"], info=True)
    ArcIn(p["P1"], t["T5"])
    ArcOut(t["T5"], p["P2"])
    ArcOut(t["T5"], p["P17"])

    ArcIn(p["P3"], t["T6"])
    ArcOut(t["T6"], p["P4"])

    ArcIn(p["P2"], t["T7"])
    ArcIn(p["P13"], t["T7"], info=True)
    ArcOut(t["T7"], p["P1"])

    # processing of data
    ArcIn(p["P5"], t["T8"])
    ArcIn(p["P8"], t["T8"], info=True)
    ArcOut(t["T8"], p["P7"])

    ArcIn(p["P5"], t["T9"])
    ArcIn(p["P13"], t["T9"], info=True)
    ArcOut(t["T9"], p["P6"])

    ArcIn(p["P5"], t["T10"])
    ArcOut(t["T10"], p["P18"])

    ArcIn(p["P7"], t["T11"])
    ArcIn(p["P8"], t["T11"], info=True)
    ArcOut(t["T11"], p["P6"])

    ArcIn(p["P7"], t["T12"])
    ArcOut(t["T12"], p["P19"])

    # state of the main computer
    ArcIn(p["P9"], t["T13"])
    ArcOut(t["T13"], p["P10"])

    ArcIn(p["P8"], t["T14"])
    ArcIn(p["P10"], t["T14"], info=True)
    ArcOut(t["T14"], p["P16"])

    # signal of operability and connection of the reserve
    ArcIn(p["P11"], t["T15"])
    ArcOut(t["T15"], p["P11"])
    ArcOut(t["T15"], p["P12"])

    ArcIn(p["P12"], t["T16"])
    ArcIn(p["P10"], t["T16"])
    ArcOut(t["T16"], p["P13"])
    ArcOut(t["T16"], p["P14"])

    ArcIn(p["P12"], t["T17"])
    ArcOut(t["T17"], p["P20"])

    ArcIn(p["P14"], t["T18"])
    ArcOut(t["T18"], p["P15"])

    ArcIn(p["P15"], t["T19"])
    ArcIn(p["P13"], t["T19"])
    ArcOut(t["T19"], p["P8"])
    ArcOut(t["T19"], p["P9"])

    return PetriNet("hot standby", list(p.values()), list(t.values()))


def get_results(net, sim):
    p = {pl.name: pl for pl in net.places}
    t = {tr.name: tr for tr in net.transitions}
    time = sim.stat_time
    failures = p["P16"].count()
    lost_on_arrival = p["P18"].count()
    lost_in_processing = p["P19"].count()
    lost = lost_on_arrival + lost_in_processing
    stays = p["P17"].count()
    slowed_time = p["P2"].mark_sum
    no_control_time = p["P10"].mark_sum + t["T16"].busy_sum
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
        "detect_delay": p["P10"].mark_sum / failures if failures else math.nan,
        "no_control_time": no_control_time / failures if failures else math.nan,
        "main_share": p["P8"].mark_sum / time,
        "reserve_share": p["P13"].mark_sum / time,
        "no_control_share": no_control_time / time,
        "main_load": t["T8"].busy_sum / time,
        "reserve_load": t["T9"].busy_sum / time,
        "max_marks": {pl.name: pl.max_mark for pl in net.places},
        "steps": sim.steps,
        "entries": sim.entries,
    }


def run_model(params, time_mod, seed, warmup=0.0, protocol_time=0.0, transition_class=Transition, sim_class=PetriSim):
    random.seed(seed)
    net = build_net(params, transition_class)
    sim = sim_class(net, protocol_time)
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
