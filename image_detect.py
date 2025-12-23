import cv2 as cv

face_cascade = cv.CascadeClassifier(
    cv.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    print("Error: Haar Cascade not loaded")
    exit()

#Face Detection in Image

def face_detection_image():
    image_path = input("Enter image path: ")

    img = cv.imread(image_path)
    if img is None:
        print("Error: Image not found")
        return

    # Preprocessing
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Face detection
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=4,
        minSize=(20, 20)
    )

    print("Number of faces detected:", len(faces))

    # Draw rectangles
    for (x, y, w, h) in faces:
        cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv.imshow("Face Detection - Image", img)
    cv.waitKey(0)
    cv.destroyAllWindows()


# Face Detection using Live Camera
def face_detection_camera():
    cap = cv.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Camera not accessible")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocessing
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # Face detection (frame-by-frame)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        # Draw rectangles
        for (x, y, w, h) in faces:
            cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv.imshow("Face Detection - Live Camera", frame)

        if cv.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv.destroyAllWindows()


print("1. Face Detection in Image")
print("2. Face Detection using Live Camera")

choice = int(input("Enter your choice (1/2): "))

if choice == 1:
    face_detection_image()
elif choice == 2:
    face_detection_camera()
else:
    print("Invalid choice")
