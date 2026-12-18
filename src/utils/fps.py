import time


class FPSCounter:
    """Tracks instantaneous and exponentially smoothed frames per second."""

    def __init__(self, smoothing=0.15, time_func=None):
        if not 0 < smoothing <= 1.0:
            raise ValueError("smoothing must be in the range (0, 1].")
        self.smoothing = smoothing
        self._time_func = time_func or time.perf_counter
        self._previous_time = None
        self.instant_fps = 0.0
        self.fps = 0.0

    def update(self):
        now = self._time_func()

        if self._previous_time is None:
            self._previous_time = now
            return self.fps

        elapsed = max(now - self._previous_time, 1e-6)
        self._previous_time = now
        self.instant_fps = 1.0 / elapsed

        if self.fps == 0.0:
            self.fps = self.instant_fps
        else:
            self.fps = (self.smoothing * self.instant_fps) + (
                (1.0 - self.smoothing) * self.fps
            )

        return self.fps

    def reset(self):
        self._previous_time = None
        self.instant_fps = 0.0
        self.fps = 0.0
