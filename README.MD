# Hot Standby Control System Simulation

Coursework for "System Modeling" (KPI, Igor Sikorsky Kyiv Polytechnic Institute).

Simulation model of a process control system with a main computer and a hot standby computer, formalized as a stochastic Petri net (timed single-channel transitions, conflicts resolved by priority and firing probability, informational arcs). The state of a transition is its planned exit moment, which is infinity when the transition is free. The simulation algorithm is implemented from scratch in Python.

## Project Structure

- `code/petri_sim.py` - stochastic Petri net simulator (places, transitions, arcs, simulation loop, statistics)
- `code/model.py` - Petri net of the system and output characteristics
- `code/main.py` - event protocol and one run with base parameters
- `code/verification.py` - verification table, analytic check, random number generator check, conflict resolution check, comparison with the general algorithm (multichannel transitions)
- `code/checks.py` - additional checks: scenario tests with deterministic parameters, properties on 101 parameter sets (boundedness of places, phase of control signals, every slowdown ends), recomputation of the answers from the event log
- `code/experiments.py` - transient period, number of runs (computed for every point separately), factorial experiment with significance of coefficients, check period study, ANOVA, proposals
- `docs/` - report, presentation and diagrams (.drawio)
- `results/` - text output of verification and experiments

## How to Run

```bash
pip install -r code/requirements.txt
cd code
python main.py
python verification.py
python checks.py
python experiments.py
```

`main.py` and `verification.py` use runs of 7 000 000 s of model time (about 20 s each), `experiments.py` uses runs of 12 000 000 s found from the transient period. `main.py` needs about half a minute, `verification.py` about 10 minutes, `checks.py` about 10 minutes and `experiments.py` (parallel runs) about 2-3 hours on 2 CPU cores (less with more cores). Plots are saved to `results/`.
