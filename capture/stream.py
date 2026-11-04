"""
capture/stream.py

Handles getting video frames into the pipeline, regardless of source.
This is the ONLY file that should know where the video is coming from.
Everything else in the pipeline just calls get_frame() and doesn't care.

Sources supported right now:
    - "phone"  : Android phone running the IP Webcam app, streamed over wifi
    - "webcam" : your laptop's built-in/USB webcam (good for testing without a phone)
    - "file"   : a saved video file (good for testing on downloaded fish footage)

Later, adding a drone/ROV feed means adding one more branch here -- nothing
in detection/, classification/, tracking/, or main.py needs to change.
"""

import cv2


class VideoStream:
    def __init__(self, source_type="webcam", source_path=None, phone_ip=None, phone_port=8080):
        """
        source_type : "phone" | "webcam" | "file"
        source_path : path to a video file, only used when source_type == "file"
        phone_ip    : e.g. "192.168.1.42", only used when source_type == "phone"
        phone_port  : IP Webcam app default port is 8080
        """
        self.source_type = source_type
        self.cap = None

        if source_type == "phone":
            if not phone_ip:
                raise ValueError("phone_ip is required when source_type='phone'")
            url = f"http://{phone_ip}:{phone_port}/video"
            self.cap = cv2.VideoCapture(url)

        elif source_type == "webcam":
            # 0 = default built-in webcam. Try 1, 2... if you have multiple cameras.
            self.cap = cv2.VideoCapture(0)

        elif source_type == "file":
            if not source_path:
                raise ValueError("source_path is required when source_type='file'")
            self.cap = cv2.VideoCapture(source_path)

        else:
            raise ValueError(f"Unknown source_type: {source_type}")

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open video source (type={source_type}). "
                f"If using phone: check phone and laptop are on the same wifi, "
                f"and that the IP Webcam app is running and showing the URL."
            )

    def get_frame(self):
        """
        Returns (success, frame). success is False when the stream ends
        or a frame can't be read -- callers should check this every time.
        """
        success, frame = self.cap.read()
        return success, frame

    def release(self):
        if self.cap is not None:
            self.cap.release()