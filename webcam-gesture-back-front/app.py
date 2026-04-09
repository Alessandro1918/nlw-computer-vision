import cv2
from processor import GestureProcessor

def main():
  print("--- Inicializando Reconhecedor de Gestos ---")

  cam = cv2.VideoCapture(0)
  cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
  cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

  if not cam.isOpened():
    print("Error: webcam not available")
    return
  
  print("Starting gesture recognition... Press 'q' to quit")

  with GestureProcessor() as processor:
    while cam.isOpened():
      success, frame = cam.read()
      if not success:
        print("Empty frame; ignoring")
        continue

      processed_frame, _ = processor.process_frame(frame)
      # processed_frame, label = processor.process_frame(frame)
      # if (label):
      #   print(label)

      cv2.imshow("Gesture Recognizer", processed_frame)

      if cv2.waitKey(1) & 0xFF == ord("q"):
        break

  cam.release()
  cv2.destroyAllWindows()

if __name__ == "__main__":
  main()
