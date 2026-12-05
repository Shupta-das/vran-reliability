"""A1: data-rate margin buffer.

The ML predictor gives the predicted rate ratio of the setting at every CPU share. A1 lowers every prediction by a
margin b (the buffer) and asks for the smallest share whose lowered prediction still reaches 95%.
A larger b means more caution (more CPU). If no share passes, it asks for the whole core.
"""
import numpy as np

from simulator.dataset import CPU_LEVELS, FAIL_BELOW

from .buffer_adjustor import BufferAdjustor


class RateMargin:
    def __init__(self, predictor, goal, dynamic):
        self.curve = predictor.curve                       # predicted rate ratio at the 19 CPU shares
        self.model_share = predictor.model_share
        self.buffer = BufferAdjustor(predictor.start_rate_margin(goal), -1.0, 1.0, goal, dynamic)

    def request(self, sid):
        """CPU share to ask for in this period."""
        if self.buffer.net_on():
            return 1.0
        ok = np.where(self.curve[sid] - self.buffer.value >= FAIL_BELOW)[0]
        return float(CPU_LEVELS[ok[0]]) if len(ok) else 1.0

    def learn(self, failed):
        self.buffer.update(failed)
