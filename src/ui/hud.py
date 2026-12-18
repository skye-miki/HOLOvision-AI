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
        hand_count=None,
        target_name=None,
        scanner_status=None,
    ):

        overlay = frame.copy()

        panel_x1, panel_y1 = 10, 10
        panel_x2, panel_y2 = 235, 295

        cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), (40, 40, 40), -1)

        cv2.addWeighted(
            overlay,
            0.45,
            frame,
            0.55,
            0,
            frame,
        )

        cv2.rectangle(frame, (panel_x1, panel_y1), (panel_x2, panel_y2), (255, 255, 255), 2)

        cv2.putText(
            frame,
            "HOLOVISION AI",
            (22, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        if hand_count is None:
            hand_count = 1 if hand_detected else 0

        colour = (0, 255, 0) if hand_count > 0 else (0, 0, 255)
        if hand_count == 0:
            hand_text = "None"
        elif hand_count == 1:
            hand_text = "1 Hand"
        else:
            hand_text = f"{hand_count} Hands"

        cv2.putText(frame, f"Hands   : {hand_text}", (22, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)

        cv2.putText(frame, f"Gesture : {gesture}", (22, 84),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        cv2.putText(frame, f"Objects : {object_count}", (22, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        cv2.putText(frame, f"FPS     : {int(fps)}", (22, 132),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        target_display = target_name if target_name else "NONE"
        if scanner_status == "SCANNING":
            target_color = (255, 255, 0)
        elif scanner_status == "LOCKED":
            target_color = (0, 255, 140)
        elif target_name:
            target_color = (0, 255, 0)
        else:
            target_color = (200, 200, 200)
        cv2.putText(frame, f"Target  : {target_display}", (22, 156),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, target_color, 2)

        cv2.line(frame, (20, 168), (panel_x2 - 10, 168), (120, 120, 120), 1)

        if finger_states is not None:

            names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

            y = 192

            for name, state in zip(names, finger_states):

                text = "OPEN" if state else "CLOSED"

                color = (0, 255, 0) if state else (0, 0, 255)

                cv2.putText(
                    frame,
                    f"{name:<6}: {text}",
                    (22, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color,
                    2,
                )

                y += 22