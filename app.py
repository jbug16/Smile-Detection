import cv2
from collections import deque

# Displays text onto screen
def put_text(img, text, org = (30, 40), scale = 1.0, color = (0, 255, 0), thick = 2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

def run_face():
    # Calling to the premade models from opencv
    face_xml = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    smile_xml = cv2.data.haarcascades + 'haarcascade_smile.xml'

    face_cascade = cv2.CascadeClassifier(face_xml)
    smile_cascade = cv2.CascadeClassifier(smile_xml)

    # Allow opencv to use webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open camera")
        return

    happy_votes = deque(maxlen = 15)

    while True:
        ok, frame = cap.read()

        # If camera is not able to read, break
        if not ok:
            break

        # Flip the camera
        frame = cv2.flip(frame, 1)

        # allow the computer to read in grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, scaleFactor = 1.1, minNeighbors = 5, minSize = (120, 120))

        # Default, "happy" or "sad"
        label = "no face"

        color = (0, 255, 0)

        # Set a rectangle around the user's face
        for (x, y, w, h) in faces[:1]:
            # Draw the rectangle
            cv2.rectangle(frame, (x, y), (x + w, y + h), (100, 200, 255), 2)

            # Get the gray and colored region
            roi_gray = gray[y:y + h, x:x + w]
            roi_color = frame[y:y + h, x:x + w]

            # Area in which the smile can be detected
            mouth_region = roi_gray[h//2:h, 0:w]

            # Get our smiles
            smiles = smile_cascade.detectMultiScale(
                mouth_region,
                scaleFactor = 1.4,
                minNeighbors = 18,
                minSize = (30, 30)
            )

            # Mark if your face is a smile or not
            is_happy = len(smiles) > 0
            happy_votes.append(1 if is_happy else 0) # keep track of how many smiles

            # Average smile score
            score = sum(happy_votes) / max(1, len(happy_votes))

            # Update the label
            label = "happy" if score >= 0.5 else "sad"
            color = (0, 255, 0) if label == "happy" else (0, 255, 255) # green and yellow

            break

        # Draw the text inside our frame
        put_text(frame, f"Expression: {label}", (30, 40), 1.0, color, 2)

        # Exit instructions in bottom corner
        put_text(frame, "Press q to quit", (30, frame.shape[0] - 20), 0.6, (0, 0, 0), 1)

        # Refresh the screen to show real time results
        cv2.imshow("Face: Happy vs Sad", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Frees up resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_face()