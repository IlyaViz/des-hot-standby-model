from model import BASE_PARAMS, PLACE_TITLES, TRANSITION_TITLES, print_results, run_model


TIME_MOD = 7000000
WARMUP = 1000
SEED = 1
PROTOCOL_TIME = 470
PROTOCOL_SEED = 165


def protocol_demo():
    print("Places:")
    for name, title in PLACE_TITLES.items():
        print(f"  {name:<4} {title}")
    print("Transitions:")
    for name, title in TRANSITION_TITLES.items():
        print(f"  {name:<4} {title}")
    print(f"\n-------------EVENT PROTOCOL (t <= {PROTOCOL_TIME})-------------")
    run_model(BASE_PARAMS, PROTOCOL_TIME, PROTOCOL_SEED, protocol_time=PROTOCOL_TIME)


def base_demo():
    result = run_model(BASE_PARAMS, TIME_MOD, SEED, WARMUP)
    print_results(result)


if __name__ == "__main__":
    protocol_demo()
    base_demo()
