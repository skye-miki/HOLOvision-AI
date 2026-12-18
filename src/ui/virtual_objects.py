import cv2
import math

PINCH_GRAB_THRESHOLD = 40
PINCH_RELEASE_THRESHOLD = 50
GRAB_TRACK_RADIUS = 150


class VirtualObject:

    def __init__(self, x, y, radius=35, color=(0, 0, 255)):
        self.x = x
        self.y = y
        self.radius = radius
        self.color = color
        self.grabbed = False

    def draw(self, frame):
        cv2.circle(
            frame,
            (self.x, self.y),
            self.radius,
            self.color,
            cv2.FILLED,
        )

        if self.grabbed:
            cv2.circle(
                frame,
                (self.x, self.y),
                self.radius + 4,
                (255, 255, 255),
                2,
            )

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

        self.x = int(x)
        self.y = int(y)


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