from collections import deque
import math

import cv2

PINCH_GRAB_THRESHOLD = 40
PINCH_RELEASE_THRESHOLD = 50
GRAB_TRACK_RADIUS = 150


class VirtualObject:

    def __init__(
        self,
        x,
        y,
        radius=35,
        color=(0, 0, 255),
        friction=0.84,
        max_speed=28.0,
    ):
        self.x = int(x)
        self.y = int(y)
        self._fx = float(x)
        self._fy = float(y)
        self.radius = int(radius)
        self.color = color
        self.grabbed = False

        # Inertia physics & motion trail
        self.vx = 0.0
        self.vy = 0.0
        self.friction = float(friction)
        self.max_speed = float(max_speed)
        self.trail = deque(maxlen=10)

    def _clamp_speed(self, vx, vy):
        speed = math.hypot(vx, vy)
        if speed > self.max_speed and speed > 0:
            scale = self.max_speed / speed
            return vx * scale, vy * scale
        return vx, vy

    def draw(self, frame, holo_mode=True):
        if not holo_mode:
            cv2.circle(frame, (self.x, self.y), self.radius, self.color, cv2.FILLED)
            if self.grabbed:
                cv2.circle(frame, (self.x, self.y), self.radius + 4, (255, 255, 255), 2)
            return

        h, w = frame.shape[:2]

        # 1. Fading energy motion trail
        trail_len = len(self.trail)
        if trail_len >= 2:
            for idx, (tx, ty) in enumerate(self.trail):
                ratio = (idx + 1) / trail_len
                t_radius = max(3, int(self.radius * 0.38 * ratio))
                t_color = tuple(int(c * (0.25 + 0.55 * ratio)) for c in self.color)
                cv2.circle(frame, (int(tx), int(ty)), t_radius, t_color, cv2.FILLED)

        # 2. Fast ROI-scoped translucent holographic glow & core sphere
        pad = self.radius + 14
        rx1 = max(0, self.x - pad)
        ry1 = max(0, self.y - pad)
        rx2 = min(w, self.x + pad)
        ry2 = min(h, self.y + pad)

        if rx2 > rx1 and ry2 > ry1:
            roi = frame[ry1:ry2, rx1:rx2]
            cx = self.x - rx1
            cy = self.y - ry1

            # Outer translucent aura
            aura = roi.copy()
            aura_radius = self.radius + (10 if self.grabbed else 6)
            cv2.circle(aura, (cx, cy), aura_radius, self.color, cv2.FILLED)
            cv2.addWeighted(aura, 0.22, roi, 0.78, 0, roi)

            # Translucent holographic core
            core = roi.copy()
            cv2.circle(core, (cx, cy), self.radius, self.color, cv2.FILLED)
            cv2.addWeighted(core, 0.72, roi, 0.28, 0, roi)

        # 3. Crisp rim, inner specular ring, and grabbed halo
        bright_rim = tuple(min(255, int(c * 0.65 + 90)) for c in self.color)
        cv2.circle(frame, (self.x, self.y), self.radius, bright_rim, 2, cv2.LINE_AA)

        # Subtle 3D specular highlight
        spec_x = self.x - int(self.radius * 0.32)
        spec_y = self.y - int(self.radius * 0.32)
        cv2.circle(
            frame,
            (spec_x, spec_y),
            max(4, self.radius // 5),
            (245, 250, 255),
            cv2.FILLED,
            cv2.LINE_AA,
        )

        if self.grabbed:
            cv2.circle(frame, (self.x, self.y), self.radius + 5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (self.x, self.y), self.radius + 10, (0, 255, 160), 1, cv2.LINE_AA)

    def isTouched(self, finger_x, finger_y):
        distance = math.hypot(
            finger_x - self.x,
            finger_y - self.y,
        )

        return distance < self.radius + 25

    def move(self, x, y, frame_shape=None):
        if frame_shape is not None:
            h, w = frame_shape[:2]
            x = max(self.radius, min(w - self.radius, int(x)))
            y = max(self.radius, min(h - self.radius, int(y)))

        new_x = int(x)
        new_y = int(y)

        # Track blended drag velocity for smooth post-release inertia
        dx = float(new_x - self.x)
        dy = float(new_y - self.y)
        vx = 0.55 * dx + 0.45 * self.vx
        vy = 0.55 * dy + 0.45 * self.vy
        self.vx, self.vy = self._clamp_speed(vx, vy)

        self.x = new_x
        self.y = new_y
        self._fx = float(new_x)
        self._fy = float(new_y)
        self.trail.append((self.x, self.y))

    def step_physics(self, frame_shape=None):
        """Apply smooth friction glide and boundary bounce when not grabbed."""
        if self.grabbed:
            return

        speed = math.hypot(self.vx, self.vy)
        if speed < 0.4:
            self.vx = 0.0
            self.vy = 0.0
            if self.trail:
                self.trail.popleft()
            return

        self._fx += self.vx
        self._fy += self.vy

        if frame_shape is not None:
            h, w = frame_shape[:2]
            min_x, max_x = float(self.radius), float(w - self.radius)
            min_y, max_y = float(self.radius), float(h - self.radius)

            if self._fx < min_x:
                self._fx = min_x
                self.vx = -self.vx * 0.65
            elif self._fx > max_x:
                self._fx = max_x
                self.vx = -self.vx * 0.65

            if self._fy < min_y:
                self._fy = min_y
                self.vy = -self.vy * 0.65
            elif self._fy > max_y:
                self._fy = max_y
                self.vy = -self.vy * 0.65

        self.vx *= self.friction
        self.vy *= self.friction
        self.x = int(round(self._fx))
        self.y = int(round(self._fy))
        self.trail.append((self.x, self.y))


def update_virtual_objects(objects, hands_pinch, frame_shape=None):
    """Update grab state and positions for all virtual objects across all hands.

    Guarantees:
    - Each hand can hold at most one object (prevents multi-object stacking).
    - Objects are released automatically when no hand is pinching or hands leave the frame.
    - Multiple hands can independently grab and drag separate objects.
    """
    if not hands_pinch:
        for obj in objects:
            obj.grabbed = False
        return

    assigned_hands = set()
    assigned_objects = set()
    pairs = []

    # 1. Maintain existing grabs by matching each grabbed object to the closest
    #    still-pinching hand within tracking range (handles hand index swaps).
    grabbed_objects = [obj for obj in objects if obj.grabbed]
    candidate_links = []

    for obj in grabbed_objects:
        max_track_dist = max(obj.radius * 4, GRAB_TRACK_RADIUS)
        for hand_idx, (index_x, index_y, pinch_dist) in enumerate(hands_pinch):
            if pinch_dist <= PINCH_RELEASE_THRESHOLD:
                dist = math.hypot(index_x - obj.x, index_y - obj.y)
                if dist <= max_track_dist:
                    candidate_links.append((dist, hand_idx, obj))

    candidate_links.sort(key=lambda item: item[0])

    for _, hand_idx, obj in candidate_links:
        if hand_idx in assigned_hands or obj in assigned_objects:
            continue
        assigned_hands.add(hand_idx)
        assigned_objects.add(obj)
        pairs.append((hand_idx, obj))

    # Release any previously grabbed object whose hand opened or left the frame.
    for obj in grabbed_objects:
        if obj not in assigned_objects:
            obj.grabbed = False

    # 2. Allow each unassigned pinching hand to grab at most one closest touched object.
    for hand_idx, (index_x, index_y, pinch_dist) in enumerate(hands_pinch):
        if hand_idx in assigned_hands or pinch_dist >= PINCH_GRAB_THRESHOLD:
            continue

        touched = [
            (math.hypot(index_x - obj.x, index_y - obj.y), obj)
            for obj in objects
            if obj not in assigned_objects and obj.isTouched(index_x, index_y)
        ]

        if touched:
            touched.sort(key=lambda item: item[0])
            chosen_obj = touched[0][1]
            chosen_obj.grabbed = True
            assigned_hands.add(hand_idx)
            assigned_objects.add(chosen_obj)
            pairs.append((hand_idx, chosen_obj))

    # 3. Move grabbed objects to their assigned hand's index fingertip.
    for hand_idx, obj in pairs:
        index_x, index_y, _ = hands_pinch[hand_idx]
        obj.move(index_x, index_y, frame_shape=frame_shape)


def find_target_detection(all_hands, detections):
    """Return the first YOLO detection pointed to by any detected hand's index tip."""
    for lmList in all_hands:
        if len(lmList) <= 8:
            continue

        index_x = lmList[8][1]
        index_y = lmList[8][2]

        for detection in detections:
            x1, y1, x2, y2 = detection["box"]
            if x1 <= index_x <= x2 and y1 <= index_y <= y2:
                return detection

    return None
