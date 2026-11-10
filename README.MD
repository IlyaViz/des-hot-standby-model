# Hot Standby Control System Simulation

Coursework for "System Modeling" (KPI, Igor Sikorsky Kyiv Polytechnic Institute).

Simulation model of a process control system with a main computer and a hot standby computer, formalized as a stochastic Petri net (timed single-channel transitions, conflicts resolved by priority and firing probability, informational arcs). The state of a transition is the sorted list of its planned exit moments, which holds a single infinity when no exit is planned. The simulation algorithm is implemented from scratch in Python.

## Project Structure

- `code/petri_sim.py` - stochastic Petri net simulator (places, transitions, arcs, simulation loop, statistics)
- `code/model.py` - Petri net of the system and output characteristics
- `code/main.py` - event protocol and one run with base parameters
- `code/verification.py` - verification table, analytic check, random number generator check, run time (model time and net size), conflict resolution check, comparison with the general algorithm (multichannel transitions)
- `code/experiments.py` - transient period, number of runs (computed for every point separately), factorial experiment with significance of coefficients, check period study, ANOVA, proposals
- `docs/` - report, presentation and diagrams (.drawio)
- `results/` - text output of verification and experiments

## How to Run

```bash
pip install -r code/requirements.txt
cd code
python main.py
python verification.py
python experiments.py
```

One run is 7 000 000 s of model time and takes about 17 s, so `main.py` needs about half a minute, `verification.py` about 10 minutes and `experiments.py` (parallel runs) about 40-80 minutes depending on the number of CPU cores. Plots are saved to `results/`.
