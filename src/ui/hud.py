import cv2


class HUD:

    def draw(
        self,
        frame,
        hand_detected,
        gesture,
        object_count,
        fps,
        finger_states=None,
    ):

        overlay = frame.copy()

        cv2.rectangle(overlay, (10, 10), (350, 320), (40, 40, 40), -1)

        cv2.addWeighted(
            overlay,
            0.45,
            frame,
            0.55,
            0,
            frame,
        )

        cv2.rectangle(frame, (10, 10), (350, 320), (255, 255, 255), 2)

        cv2.putText(
            frame,
            "HOLOVISION AI",
            (25, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        colour = (0, 255, 0) if hand_detected else (0, 0, 255)

        hand_text = "Detected" if hand_detected else "Not Detected"

        cv2.putText(frame, f"Hand : {hand_text}", (25, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

        cv2.putText(frame, f"Gesture : {gesture}", (25, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),2)

        cv2.putText(frame, f"Objects : {object_count}", (25,130),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

        cv2.putText(frame, f"FPS : {int(fps)}",(25,160),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

        if finger_states is not None:

            names = ["Thumb","Index","Middle","Ring","Pinky"]

            y = 200

            for name,state in zip(names,finger_states):

                text = "OPEN" if state else "CLOSED"

                color = (0,255,0) if state else (0,0,255)

                cv2.putText(
                    frame,
                    f"{name}: {text}",
                    (25,y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

                y += 25