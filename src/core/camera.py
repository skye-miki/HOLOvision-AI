import cv2


class Camera:
    """Wrapper around OpenCV VideoCapture with mirror flip and context-manager cleanup."""

    def __init__(self, camera_index=0, width=640, height=480, flip=True):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.flip = flip
        self.cap = None

    def open(self):
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            self.release()
            raise RuntimeError(f"Could not open webcam (camera index {self.camera_index}).")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return self

    def is_opened(self):
        return self.cap is not None and self.cap.isOpened()

    def read(self):
        if not self.is_opened():
            return False, None

        success, frame = self.cap.read()
        if not success or frame is None:
            return False, None

        if self.flip:
            frame = cv2.flip(frame, 1)

        return True, frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False
