import math
import random


class FunRand:
    @staticmethod
    def exp(time_mean):
        a = 0.0
        while a == 0.0:
            a = random.random()
        return -time_mean * math.log(a)

    @staticmethod
    def unif(time_min, time_max):
        a = 0.0
        while a == 0.0:
            a = random.random()
        return time_min + a * (time_max - time_min)


class Place:
    def __init__(self, name, mark=0):
        self.name = name
        self.mark = mark
        self.start_mark = 0
        self.mark_sum = 0.0
        self.max_mark = mark

    def count(self):
        return self.mark - self.start_mark


class Transition:
    def __init__(self, name, delay=0.0, delay_dev=0.0, distribution=None, priority=0, probability=1.0):
        self.name = name
        self.delay = delay
        self.delay_dev = delay_dev
        self.distribution = distribution
        self.priority = priority
        self.probability = probability
        self.arcs_in = []
        self.arcs_out = []
        self.time_out = math.inf
        self.quantity = 0
        self.busy_sum = 0.0

    def get_delay(self):
        if self.distribution == "unif":
            return FunRand.unif(self.delay - self.delay_dev, self.delay + self.delay_dev)
        if self.distribution == "exp":
            return FunRand.exp(self.delay)
        return self.delay

    def is_busy(self):
        return self.time_out != math.inf

    def condition(self):
        if self.is_busy():
            return False
        for arc in self.arcs_in:
            if arc.place.mark < arc.k:
                return False
        return True

    def act_in(self, tcurr):
        for arc in self.arcs_in:
            if not arc.inf:
                arc.place.mark -= arc.k
        self.time_out = tcurr + self.get_delay()
        self.quantity += 1

    def act_out(self):
        for arc in self.arcs_out:
            arc.place.mark += arc.k
            if arc.place.mark > arc.place.max_mark:
                arc.place.max_mark = arc.place.mark
        self.time_out = math.inf


class ArcIn:
    def __init__(self, place, transition, k=1, inf=False):
        self.place = place
        self.transition = transition
        self.k = k
        self.inf = inf
        transition.arcs_in.append(self)


class ArcOut:
    def __init__(self, transition, place, k=1):
        self.transition = transition
        self.place = place
        self.k = k
        transition.arcs_out.append(self)


class PetriNet:
    def __init__(self, name, places, transitions):
        self.name = name
        self.places = places
        self.transitions = transitions
        self.check()

    def check(self):
        if not self.transitions:
            raise ValueError("Petri net has no transitions")
        for t in self.transitions:
            if not [arc for arc in t.arcs_in if not arc.inf]:
                raise ValueError(f"Transition {t.name} has no ordinary input arc")
            if not t.arcs_out:
                raise ValueError(f"Transition {t.name} has no output arc")
            if t.delay < 0 or t.delay - t.delay_dev < 0:
                raise ValueError(f"Transition {t.name} can get negative delay")
        if not [t for t in self.transitions if t.delay > 0]:
            raise ValueError("Petri net has no transition with time delay")
        if not [p for p in self.places if p.mark > 0]:
            raise ValueError("Petri net has no markers")

    def place(self, name):
        for p in self.places:
            if p.name == name:
                return p
        return None

    def transition(self, name):
        for t in self.transitions:
            if t.name == name:
                return t
        return None


class PetriSim:
    def __init__(self, net, protocol_time=0.0):
        self.net = net
        self.tcurr = 0.0
        self.protocol_time = protocol_time
        self.events = 0
        self.stat_time = 0.0
        self.started = False
        self.reset_done = False

    def find_active(self):
        return [t for t in self.net.transitions if t.probability > 0 and t.condition()]

    def choose(self, active):
        top = max(t.priority for t in active)
        best = [t for t in active if t.priority == top]
        if len(best) == 1:
            return best[0]
        return random.choices(best, [t.probability for t in best])[0]

    def input(self):
        fired = []
        active = self.find_active()
        while active:
            t = self.choose(active)
            t.act_in(self.tcurr)
            fired.append(t)
            active = self.find_active()
        return fired

    def output(self):
        done = []
        for t in self.net.transitions:
            if t.time_out == self.tcurr:
                t.act_out()
                done.append(t)
        return done

    def do_statistics(self, t_from, t_to, warmup):
        delta = t_to - max(t_from, warmup)
        if delta <= 0:
            return
        for p in self.net.places:
            p.mark_sum += p.mark * delta
        for t in self.net.transitions:
            if t.is_busy():
                t.busy_sum += delta

    def reset_counters(self):
        for p in self.net.places:
            p.start_mark = p.mark
        for t in self.net.transitions:
            t.quantity = 0

    def go(self, time_mod, warmup=0.0):
        if not self.started:
            fired = self.input()
            self.print_step([], fired)
            self.started = True
            self.reset_done = warmup <= 0
        while self.tcurr < time_mod:
            tnext = min(t.time_out for t in self.net.transitions)
            if not self.reset_done and tnext > warmup:
                self.reset_counters()
                self.reset_done = True
            self.do_statistics(self.tcurr, min(tnext, time_mod), warmup)
            if tnext > time_mod:
                self.tcurr = time_mod
                break
            self.tcurr = tnext
            done = self.output()
            fired = self.input()
            self.events += 1
            self.print_step(done, fired)
        self.stat_time = time_mod - warmup

    def print_step(self, done, fired):
        if self.protocol_time <= 0 or self.tcurr > self.protocol_time:
            return
        out_text = " ".join(t.name for t in done) if done else "-"
        in_text = " ".join(f"{t.name}({t.time_out:.2f})" for t in fired) if fired else "-"
        marks = " ".join(str(p.mark) for p in self.net.places)
        print(f"{self.tcurr:9.2f} | out: {out_text:<12} | in: {in_text:<34} | M: {marks}")
