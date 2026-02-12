import cv2

# 0 = default laptop camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not accessible")
    exit()

total_frames = 0
detected_frames = 0
consecutive_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    total_frames += 1

    height, width, _ = frame.shape

    # ROI: lower road area
    roi = frame[int(height * 0.65):height, 0:width]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    detected = False

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 100 < area < 10000: 
            detected = True
            break

    if detected:
        detected_frames += 1
        consecutive_count += 1
    else:
        consecutive_count = 0

    # Detection Stability Index
    dsi = detected_frames / total_frames

    # Display ROI box
    cv2.rectangle(
        frame,
        (0, int(height * 0.65)),
        (width, height),
        (255, 0, 0),
        2,
    )

    if consecutive_count >= 3 and dsi >= 0.6:
        cv2.putText(
            frame,
            "SPEED BREAKER AHEAD",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
        )

    cv2.imshow("Real-Time Speed Breaker Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
