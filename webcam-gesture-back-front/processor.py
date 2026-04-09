import cv2
import mediapipe as mp
import numpy as np
from models import get_mediapipe_options, load_custom_models

class GestureProcessor:
  def __init__(self):
    # Carrega os modelos customizados
    self.clf, self.label_encoder = load_custom_models()
    self.options = get_mediapipe_options()
    
    # Inicializa o recognizer do MediaPipe
    # Usamos o context manager em __enter__ e __exit__ ou controlamos o ciclo
    self.recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(self.options)
    
    # Utilitários de desenho do MediaPipe
    self.mp_hands = mp.solutions.hands

  def process_frame(self, frame, draw_landmarks=True):
    """
    Processa um frame (numpy array), detecta mãos, 
    faz predições e desenha landmarks no frame.
    Retorna o frame processado e a lista de labels.
    """
    # Inverte horizontalmente e converte para RGB (MediaPipe)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # MediaPipe precisa de timestamp para o modo VIDEO
    timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
    
    # Reconhece (extrai landmarks) usando MediaPipe
    recognition_result = self.recognizer.recognize_for_video(mp_image, timestamp_ms)

    frame = cv2.flip(frame, 1)
    label = ''

    # if recognition_result.gestures:   # V1
    if recognition_result.hand_landmarks:   # V2

      # for i, gesture in enumerate(recognition_result.gestures):   # V1
      for i, hand_landmarks in enumerate(recognition_result.hand_landmarks):  # V2

        # V1 - Default model
        # Get the highest probability gesture
        # top_gesture = gesture[0]
        # gesture_name = top_gesture.category_name
        # score = round(top_gesture.score, 2)
        # Get the hand's name
        # hand_label = recognition_result.handedness[i][0].category_name
        
        # V2 - Custom model
        hand_label = recognition_result.handedness[i][0].category_name
        handedness_val = 0 if hand_label == "Left" else 1
        landmarks_array = [handedness_val]
        for lm in hand_landmarks:
          landmarks_array.extend([lm.x, lm.y, lm.z])
        # Converte para o formato esperado pelo sklearn (2D array: [1, 64])
        features = np.array(landmarks_array).reshape(1, -1)
        # Predição do modelo customizado
        prediction_idx = self.clf.predict(features)[0]
        score = np.max(self.clf.predict_proba(features))
        gesture_name = self.label_encoder.inverse_transform([prediction_idx])[0]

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
        
          h, w, _ = frame.shape

          for hand_landmarks in recognition_result.hand_landmarks:
            landmark_points = []

            # Convert normalized → pixel coords (with mirror fix)
            for lm in hand_landmarks:
              x = int((1 - lm.x) * w)  # horizontal flip
              y = int(lm.y * h)
              landmark_points.append((x, y))

            # Draw joints
            for point in landmark_points:
              cv2.circle(frame, point, 4, (0, 255, 255), -1)

            # Draw bones
            for start_idx, end_idx in self.mp_hands.HAND_CONNECTIONS:
              cv2.line(
                frame,
                landmark_points[start_idx],
                landmark_points[end_idx],
                (255, 0, 0),
                2
              )

    return frame, label

  def close(self):
    """Libera os recursos do recognizer."""
    if self.recognizer:
      self.recognizer.close()

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    self.close()
