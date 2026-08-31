from ultralytics import YOLO


class ObjectDetector:

    def __init__(
        self,
        model_path="yolov8n.pt",
        confidence=0.50,
        image_size=512,
    ):
        self.model = YOLO(model_path)

        self.confidence = confidence
        self.image_size = image_size

    def detect(self, frame):

        results = self.model(
            frame,
            imgsz=self.image_size,
            conf=self.confidence,
            verbose=False,
        )

        detections = []

        for result in results:

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                confidence = float(box.conf[0])

                class_id = int(box.cls[0])

                class_name = self.model.names[class_id]

                detections.append(
                    {
                        "name": class_name,
                        "confidence": confidence,
                        "box": (x1, y1, x2, y2),
                    }
                )

        return detections