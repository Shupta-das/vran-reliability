"""A2: CPU margin buffer.

The ML predictor picks the smallest CPU share it thinks is safe (model share). A2 adds extra CPU h (the buffer)
on top: share = min(1, model share + h). A larger h means more caution (more CPU).
"""
from .buffer_adjustor import BufferAdjustor


class CpuMargin:
    def __init__(self, predictor, goal, dynamic):
        self.model_share = predictor.model_share
        self.buffer = BufferAdjustor(predictor.start_cpu_margin(goal), 0.0, 0.9, goal, dynamic)

    def request(self, sid):
        """CPU share to ask for in this period."""
        if self.buffer.net_on():
            return 1.0
        return min(1.0, self.model_share[sid] + self.buffer.value)

    def learn(self, failed):
        self.buffer.update(failed)
