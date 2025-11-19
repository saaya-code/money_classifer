from ultralytics import YOLO
import cv2

# Load model
model = YOLO("best.pt")

CLASS_VALUE = {
    "5": 5,
    "10": 10,
    "20": 20,
    "50": 50
}

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]

    total_amount = 0

    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        amount = int(cls_name[0:2])
        print(f"Detected: {str(amount)} TND")
        if cls_name in CLASS_VALUE:
            total_amount += amount
            cv2.putText(
            annotated,
            f"Total: {total_amount} TND",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
            )

    annotated = results.plot()



    cv2.imshow("Tunisian Money Counter", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
