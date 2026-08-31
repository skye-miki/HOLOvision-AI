import cv2
import math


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

    def isTouched(self, finger_x, finger_y):
        distance = math.hypot(
            finger_x - self.x,
            finger_y - self.y,
        )

        return distance < self.radius + 25

    def move(self, x, y):
        self.x = x
        self.y = y