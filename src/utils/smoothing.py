import math


class LandmarkSmoother:
    """Velocity-adaptive exponential smoother for multi-hand 21-point landmarks.

    Suppresses small MediaPipe jitter (low alpha for tiny movements) while ramping
    smoothly up to alpha=1.0 for rapid hand motion so dragging stays lag-free.
    """

    def __init__(
        self,
        min_alpha=0.28,
        max_alpha=1.0,
        jitter_threshold=4.0,
        fast_threshold=45.0,
        match_distance=160.0,
    ):
        if not (0.0 < min_alpha <= max_alpha <= 1.0):
            raise ValueError("Require 0 < min_alpha <= max_alpha <= 1.0.")
        self.min_alpha = float(min_alpha)
        self.max_alpha = float(max_alpha)
        self.jitter_threshold = float(jitter_threshold)
        self.fast_threshold = max(self.jitter_threshold + 1.0, float(fast_threshold))
        self.match_distance = float(match_distance)

        # Active tracks: list of {"center": (cx, cy), "points": [(fx, fy), ...]}
        self._tracks = []

    @staticmethod
    def _hand_center(lmList):
        # Average wrist (0) and middle MCP (9) if present; fallback to first landmark
        if len(lmList) > 9:
            return (
                (lmList[0][1] + lmList[9][1]) / 2.0,
                (lmList[0][2] + lmList[9][2]) / 2.0,
            )
        return (float(lmList[0][1]), float(lmList[0][2]))

    def _compute_alpha(self, distance):
        if distance <= self.jitter_threshold:
            return self.min_alpha
        if distance >= self.fast_threshold:
            return self.max_alpha
        ratio = (distance - self.jitter_threshold) / (
            self.fast_threshold - self.jitter_threshold
        )
        return self.min_alpha + ratio * (self.max_alpha - self.min_alpha)

    def reset(self):
        self._tracks = []

    def smooth(self, all_hands):
        """Smooth a list of detected hands (each a list of [id, x, y])."""
        if not all_hands:
            self._tracks = []
            return []

        valid_indices = [idx for idx, hand in enumerate(all_hands) if hand]
        centers = {idx: self._hand_center(all_hands[idx]) for idx in valid_indices}

        # Match incoming hands to previous tracks by closest center distance
        candidates = []
        for h_idx in valid_indices:
            hx, hy = centers[h_idx]
            for t_idx, track in enumerate(self._tracks):
                if len(track["points"]) != len(all_hands[h_idx]):
                    continue
                tx, ty = track["center"]
                dist = math.hypot(hx - tx, hy - ty)
                if dist <= self.match_distance:
                    candidates.append((dist, h_idx, t_idx))

        candidates.sort(key=lambda item: item[0])

        matched_hands = {}
        used_tracks = set()
        for _, h_idx, t_idx in candidates:
            if h_idx in matched_hands or t_idx in used_tracks:
                continue
            matched_hands[h_idx] = t_idx
            used_tracks.add(t_idx)

        smoothed_hands = []
        new_tracks = []

        for h_idx, hand in enumerate(all_hands):
            if not hand:
                smoothed_hands.append([])
                continue

            if h_idx in matched_hands:
                prev_points = self._tracks[matched_hands[h_idx]]["points"]
                smoothed_lm = []
                new_points = []
                for (lm_id, raw_x, raw_y), (prev_x, prev_y) in zip(hand, prev_points):
                    dist = math.hypot(raw_x - prev_x, raw_y - prev_y)
                    alpha = self._compute_alpha(dist)
                    sx = alpha * raw_x + (1.0 - alpha) * prev_x
                    sy = alpha * raw_y + (1.0 - alpha) * prev_y
                    new_points.append((sx, sy))
                    smoothed_lm.append([lm_id, int(round(sx)), int(round(sy))])
            else:
                new_points = [(float(x), float(y)) for _, x, y in hand]
                smoothed_lm = [[lm_id, int(x), int(y)] for lm_id, x, y in hand]

            smoothed_hands.append(smoothed_lm)
            new_tracks.append(
                {
                    "center": self._hand_center(smoothed_lm),
                    "points": new_points,
                }
            )

        self._tracks = new_tracks
        return smoothed_hands
