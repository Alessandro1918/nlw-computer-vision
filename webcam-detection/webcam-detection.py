# Computer vision tasks: classification, detection, segmentation

# MediaPipe solutions guide
# https://ai.google.dev/edge/mediapipe/solutions/guide?hl=pt-br

# MediaPipe - Object detection
# https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector?hl=pt-br

# COCO Image dataset
# https://github.com/amikelive/coco-labels/blob/master/coco-labels-2014_2017.txt

# NLW github repo:
# https://github.com/rocketseat-education/nlw-operator-computer-vision/tree/main

import os
import requests
import mediapipe as mp
import cv2

# Link para download do modelo (EfficientDet-Lite0)
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/latest/efficientdet_lite0.tflite"
MODEL_PATH = "eficientdet.tflite"

def download_model():
  if not os.path.exists(MODEL_PATH):
    print("Downloading the model...")
    response = requests.get(MODEL_URL)
    with open(MODEL_PATH, "wb") as f:
      f.write(response.content)
    print("Finished")

def main():

  download_model()

  # Init the MediaPipe Tasks model
  BaseOptions = mp.tasks.BaseOptions
  ObjectDetector = mp.tasks.vision.ObjectDetector
  ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
  VisionRunningMode = mp.tasks.vision.RunningMode

  # Detector config
  options = ObjectDetectorOptions(
    base_options = BaseOptions(model_asset_path = MODEL_PATH),
    running_mode = VisionRunningMode.VIDEO,
    score_threshold = 0.5
  )

  # Init webcam capture
  cam = cv2.VideoCapture(0)

  # Resolution setup
  cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
  cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

  print("Starting object detection... Press 'q' to quit")

  with ObjectDetector.create_from_options(options) as detector:
    while cam.isOpened():
      success, frame = cam.read()
      if not success:
        print("Error while capturing camera image")
        break

      # Note: OpenCV uses BGR as standart
      rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
      mp_image = mp.Image(
        image_format = mp.ImageFormat.SRGB,
        data = rgb_frame
      )

      # Timestamp in miliseconds (needed for VIDEO mode)
      timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)

      # Detection
      detection_result = detector.detect_for_video(mp_image, timestamp_ms)

      # Flips the frame horizontaly to get the mirror effect
      frame = cv2.flip(frame, 1)

      # Draw the results in the original frame
      for detection in detection_result.detections:
        # Bounding box
        bbox = detection.bounding_box
        start_point = int(bbox.origin_x), int(bbox.origin_y)
        end_point = int(bbox.origin_x + bbox.width), int(bbox.origin_y + bbox.height)

        # Draw the rectangle box
        cv2.rectangle(frame, start_point, end_point, (0, 255, 0), 2)

        # Identify category and score
        category = detection.categories[0]
        category_name = category.category_name
        score = round(category.score, 2)

        label = f"{category_name}: {score}"

        # Put the text label above the box
        cv2.putText(
          frame, 
          label, 
          (start_point[0], max(0, start_point[1] - 10)),
          cv2.FONT_HERSHEY_SIMPLEX, 
          0.6,
          (0, 255, 0),
          2
        )

      # Display the frame
      cv2.imshow("Object Detection - MediaPipe", frame)

      # Press 'q' to quit
      if cv2.waitKey(1) & 0xFF == ord("q"):
        break

  # Release the resources
  cam.release()
  cv2.destroyAllWindows()

if __name__ == "__main__":
  main()
