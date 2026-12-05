"""Sharing the CPU budget among the 4 base stations (used with our controllers A1 and A2).

Each base station has its own controller (A1 or A2) that asks for a CPU share. If the requests fit in the budget,
everyone gets what they asked for. If not, the "debt-first" rule decides who gives up CPU:
  * every base station keeps a debt: Q <- max(0, Q + failed - goal), i.e. failures above its allowance so far;
  * first, extra CPU (anything above the share the ML model picks) is removed, starting with the base station that
    has the LOWEST debt (it can best afford a failure); ties take turns;
  * only if that is not enough, base stations get less than the model share, again lowest debt first.
Shares are counted in units of 5% of a core; a base station gets at least 10% and at most one core.

Learning rule: a controller learns from a period only if it got the share it asked for. When the sharing rule
gave it less, a failure is caused by the budget, not by a wrong buffer, so the buffer does not change.
(On calibration traffic this lowered failures by about 0.5-1 point under a tight budget.)
"""
import numpy as np

UNIT = 0.05                  # 5% of one core
MIN_UNITS, MAX_UNITS = 2, 20  # 10% .. 100% of one core


def to_units(share):
    """CPU share -> number of 5% units, rounded up."""
    return int(np.clip(np.ceil(share / UNIT - 1e-9), MIN_UNITS, MAX_UNITS))


def debt_first(asked, need, debt, budget_units, turn):
    """Cuts the requests `asked` (units) until they fit in `budget_units`. `need` = units the ML model picks."""
    given = asked.copy()
    excess = given.sum() - budget_units
    if excess <= 0:
        return given
    order = sorted(range(len(given)), key=lambda i: (debt[i], (i - turn) % len(given)))
    for floor in (np.minimum(need, asked), np.full(len(given), MIN_UNITS)):   # 1) extra CPU, 2) below need
        for i in order:
            cut = min(given[i] - floor[i], excess)
            if cut > 0:
                given[i] -= cut
                excess -= cut
            if excess <= 0:
                return given
    return given


class SharedServer:
    """Four copies of one controller (one per base station) + the debt-first rule."""

    def __init__(self, controllers, budget_cores, goal):
        self.ctrl = controllers
        self.budget = int(round(budget_cores / UNIT))
        self.goal = goal
        self.debt = np.zeros(len(controllers))
        self.turn = 0

    def allocate(self, sids):
        """Returns (asked, given) CPU shares for the 4 base stations in this period."""
        asked = np.array([to_units(c.request(s)) for c, s in zip(self.ctrl, sids)])
        need = np.array([to_units(c.model_share[s]) for c, s in zip(self.ctrl, sids)])
        given = debt_first(asked, need, self.debt, self.budget, self.turn)
        self.turn += 1
        return asked * UNIT, given * UNIT

    def learn(self, sids, asked, given, results):
        """After the period: update the debts; each controller learns from its outcome if it got what it asked for.
        results: list of (rate ratio, decoding errors, failed?) per base station."""
        for i, (c, (_, _, failed)) in enumerate(zip(self.ctrl, results)):
            self.debt[i] = max(0.0, self.debt[i] + failed - self.goal)
            if given[i] >= asked[i] - 1e-9:
                c.learn(failed)

    def buffers(self):
        return np.array([c.buffer.value for c in self.ctrl])

    def nets(self):
        return np.array([c.buffer.net_on() for c in self.ctrl])
