# MediaPipe solutions guide
# https://ai.google.dev/edge/mediapipe/solutions/guide?hl=pt-br

# MediaPipe - Gesture recognizer
# https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer?hl=pt-br

# NLW github repo:
# https://github.com/rocketseat-education/nlw-operator-computer-vision/tree/main

import os
import requests
import mediapipe as mp
import cv2

# Link para download do modelo
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task"
MODEL_PATH = "gesture_recognizer.task"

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
  GestureRecognizer = mp.tasks.vision.GestureRecognizer
  GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
  VisionRunningMode = mp.tasks.vision.RunningMode

  # Drawing utils
  mp_hands = mp.solutions.hands

  # Recognizer config
  options = GestureRecognizerOptions(
    base_options = BaseOptions(model_asset_path = MODEL_PATH),
    running_mode = VisionRunningMode.VIDEO,
    num_hands = 2,
    min_hand_detection_confidence = 0.5,
    min_hand_presence_confidence = 0.5,
    min_tracking_confidence = 0.5
  )

  # Init webcam capture
  cam = cv2.VideoCapture(0)

  # Resolution setup
  cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
  cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

  print("Starting gesture recognition... Press 'q' to quit")

  with GestureRecognizer.create_from_options(options) as recognizer:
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

      # Recognition
      recognition_result = recognizer.recognize_for_video(mp_image, timestamp_ms)

      # Flips the frame horizontaly to get the mirror effect
      frame = cv2.flip(frame, 1)

      # Draw the results in the original frame
      if recognition_result.gestures:
        for i, gesture in enumerate(recognition_result.gestures):
          # Get the highest probability gesture
          top_gesture = gesture[0]
          gesture_name = top_gesture.category_name
          score = round(top_gesture.score, 2)

          # Get the hand's name
          hand_label = recognition_result.handedness[i][0].category_name

          label = f"{hand_label}: {gesture_name} ({score})"

          cv2.putText(
            frame, 
            label, 
            (20, 50 + (i * 40)),
            cv2.FONT_HERSHEY_SIMPLEX, 
            1,
            (0, 255, 0),
            2
          )

          if recognition_result.hand_landmarks:

            # Draw hand landmarks
            for hand_landmarks in recognition_result.hand_landmarks:
              
              # Convert normalized landmarks to pixel coordinates
              h, w, _ = frame.shape
              landmark_points = []
              for lm in hand_landmarks:
                # x, y = int(lm.x * w), int(lm.y * h)
                x, y = int((1 - lm.x) * w), int(lm.y * h)   # Flips the landmark horizontaly to get the mirror effect
                landmark_points.append((x, y))

              # Draw keypoints (joints)
              for point in landmark_points:
                cv2.circle(frame, point, 4, (0, 255, 255), -1)

              # Draw connections (bones)
              for connection in mp_hands.HAND_CONNECTIONS:
                start_idx, end_idx = connection
                cv2.line(
                  frame,
                  landmark_points[start_idx],
                  landmark_points[end_idx],
                  (255, 0, 0),
                  2
                )

      # Display the frame
      cv2.imshow("Gesture recognizer - MediaPipe", frame)

      # Press 'q' to quit
      if cv2.waitKey(1) & 0xFF == ord("q"):
        break

  # Release the resources
  cam.release()
  cv2.destroyAllWindows()

if __name__ == "__main__":
  main()
