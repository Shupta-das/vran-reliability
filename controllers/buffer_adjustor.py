"""Buffer adjustor: the safety buffer of one base station and how it changes after every period.

The operator sets the goal alpha (the allowed share of failed periods, e.g. 5%). The step s is fixed (0.02).

Static step
    after a failure : buffer += s * (1 - alpha)          (5% goal: +0.019)
    after a success : buffer -= s * alpha                (5% goal: -0.001)
    One failure cancels (1 - alpha) / alpha = 19 successes, so in the long run 1 period in 20 fails.

Dynamic step (uses memory of recent periods)
    r = recent failure rate, a weighted average over about `window` periods (60 periods = 20 minutes):
        r <- r + (failed - r) / window
    m = min(5, 1 + kappa * |r - alpha| / alpha)          (far from the goal lately -> bigger steps)
    both steps above are multiplied by m, so the 19-to-1 balance stays the same.

Safety net (both versions)
    debt Q <- max(0, Q + failed - alpha)   (how many failures above the goal so far)
    while Q >= 44 the base station asks for the whole core.
    This gives, for any demand: failures <= alpha * periods + 45 + (failures that happen even with the whole core).
"""
import numpy as np

STEP = 0.02         # step size s
WINDOW = 60         # memory length of the dynamic step (periods)
KAPPA = 2.0         # how strongly memory enlarges the dynamic step
MAX_MULT = 5.0      # largest step multiplier
NET_LIMIT = 44.0    # safety net: failures above the goal before the base station gets the whole core


class BufferAdjustor:
    def __init__(self, start, low, high, goal=0.05, dynamic=False):
        self.value = start                    # the buffer
        self.low, self.high = low, high       # the buffer is kept inside [low, high]
        self.goal, self.dynamic = goal, dynamic
        self.recent = goal                    # memory: recent failure rate (dynamic step only)
        self.debt = 0.0                       # safety-net counter

    def net_on(self):
        """True when the base station has used up its failure allowance by NET_LIMIT failures."""
        return self.debt >= NET_LIMIT

    def multiplier(self):
        """Step multiplier m (1 for the static step)."""
        if not self.dynamic:
            return 1.0
        return min(MAX_MULT, 1.0 + KAPPA * abs(self.recent - self.goal) / self.goal)

    def update(self, failed):
        """Learn from one period: grow the buffer after a failure, shrink it after a success."""
        e = 1.0 if failed else 0.0
        m = self.multiplier()                                   # memory from BEFORE this period
        self.value = float(np.clip(self.value + STEP * m * (e - self.goal), self.low, self.high))
        self.recent += (e - self.recent) / WINDOW
        self.debt = max(0.0, self.debt + e - self.goal)
