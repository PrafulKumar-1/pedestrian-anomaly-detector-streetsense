import cv2
import numpy as np
import time

class PedestrianAnomalyDetector:
    def __init__(self, video_path=None):
        self.video_path = video_path
        self.confidence_threshold = 0.5
        self.nms_threshold = 0.4
        self.classes = ["person"]  # Focus only on pedestrians
        self.model_weights = "yolov3.weights"  # Replace with actual path if needed
        self.model_config = "yolov3.cfg"  # Replace with actual path if needed
        self.net = cv2.dnn.readNet(self.model_weights, self.model_config)
        self.layer_names = self.net.getLayerNames()
        self.output_layers = [self.layer_names[i[0] - 1] for i in self.net.getUnconnectedOutLayers()]
        self.colors = np.random.uniform(0, 255, size=(len(self.classes), 3))
        self.pedestrian_history = {} # Store pedestrian positions over time
        self.anomaly_threshold = 50 # Distance threshold for anomaly detection

    def load_video(self):
        if self.video_path:
            self.cap = cv2.VideoCapture(self.video_path)
        else:
            # Create a dummy video capture for testing
            self.cap = self.create_dummy_video()
        if not self.cap.isOpened():
            raise IOError("Cannot open video")

    def create_dummy_video(self, width=640, height=480, duration=10):
        # Creates a dummy video with a white background and a moving black rectangle
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter('dummy_video.mp4', fourcc, 20.0, (width, height))

        for i in range(duration * 20):
            frame = np.ones((height, width, 3), dtype=np.uint8) * 255 # White background
            rect_x = int((width / 2) * np.sin(i / 10)) + width // 2 - 50
            cv2.rectangle(frame, (rect_x, height // 2 - 50), (rect_x + 100, height // 2 + 50), (0,0,0), -1) # Black rectangle
            out.write(frame)

        out.release()
        return cv2.VideoCapture('dummy_video.mp4')

    def detect_objects(self, frame):
        height, width, channels = frame.shape
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        self.net.setInput(blob)
        outs = self.net.forward(self.output_layers)

        class_ids = []
        confidences = []
        boxes = []

        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > self.confidence_threshold and self.classes[0] == self.classes[class_id]: # Check if it's a pedestrian
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)

                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        indexes = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence_threshold, self.nms_threshold)
        return boxes, confidences, class_ids, indexes

    def track_pedestrians(self, boxes, indexes):
        tracked_pedestrians = {}
        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                pedestrian_id = self.assign_id(x, y, w, h)
                tracked_pedestrians[pedestrian_id] = (x, y, w, h)
        return tracked_pedestrians

    def assign_id(self, x, y, w, h):
        # Simple ID assignment based on bounding box location
        return hash(str(x) + str(y) + str(w) + str(h))

    def detect_anomalies(self, tracked_pedestrians):
        anomalies = []
        for pedestrian_id, (x, y, w, h) in tracked_pedestrians.items():
            center_x = x + w // 2
            center_y = y + h // 2

            if pedestrian_id in self.pedestrian_history:
                last_x, last_y = self.pedestrian_history[pedestrian_id]
                distance = np.sqrt((center_x - last_x)**2 + (center_y - last_y)**2)
                if distance > self.anomaly_threshold:
                    anomalies.append((x, y, w, h)) # Anomaly detected
            self.pedestrian_history[pedestrian_id] = (center_x, center_y)
        return anomalies

    def run(self):
        self.load_video()
        font = cv2.FONT_HERSHEY_PLAIN
        frame_id = 0
        start_time = time.time()

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame_id += 1
            boxes, confidences, class_ids, indexes = self.detect_objects(frame)
            tracked_pedestrians = self.track_pedestrians(boxes, indexes)
            anomalies = self.detect_anomalies(tracked_pedestrians)

            for i in range(len(boxes)):
                if i in indexes:
                    x, y, w, h = boxes[i]
                    label = str(self.classes[class_ids[i]])
                    color = self.colors[class_ids[i]]
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, label, (x, y - 5), font, 1, color, 1)

            for x, y, w, h in anomalies:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3) # Red rectangle for anomaly

            elapsed_time = time.time() - start_time
            fps = frame_id / elapsed_time
            cv2.putText(frame, "FPS: " + str(round(fps, 2)), (10, 50), font, 2, (0, 255, 0), 2)

            cv2.imshow("StreetSense: Pedestrian Anomaly Detection", frame)

            key = cv2.waitKey(1)
            if key == 27: # ESC key to break
                break

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = PedestrianAnomalyDetector() # No video path specified, uses dummy video
    detector.run()