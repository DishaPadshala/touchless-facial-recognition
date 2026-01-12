"""Final.py is used for liveness detection and face recognition. It captures a 5 second video of a person and the detection is that person is real or a fake photo or video.
If label is real, face recognition is performed and if a name from classNames is detected, permission for entry is granted and video stops. If the person is unknown, no permission
is given. If label is fake, permission is not granted and same goes for a real and fake in same frame.
"""
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
import numpy as np
from datetime import datetime
from mtcnn.mtcnn import MTCNN
import face_recognition
import imutils
import time
import pickle
import cv2
import os

path = 'faces'
images = []
classNames = []
myList = os.listdir(path)
print(myList)
for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    images.append(curImg)
    classNames.append(os.path.splitext(cl)[0])
print(classNames)

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList

def markAttendance(name):
    with open('attendance.csv', 'r+') as f:
        myDataList = f.readlines()
        nameList = []
        for line in myDataList:
            entry = line.split(',')
            nameList.append(entry[0])

        now = datetime.now()
        date_string = now.strftime('%Y-%m-%d')  # Format date as YYYY-MM-DD
        time_string = now.strftime('%H:%M:%S')  # Format time as HH:MM:SS
        
        # Check if the name is not in the list or if the minutes of the previous entry are different
        if name not in nameList or not any(line.startswith(name) and line.split(',')[2].startswith(time_string[:5]) for line in myDataList):
            f.write(f'{name},{date_string},{time_string}\n')  # Write the new entry
            return f'{date_string} {time_string}'  # Return a string combining the date and time
        
        # If the minutes are the same in the previous entry, return None
        return None

def detect_face_and_distance(frame, detector):
    # Detect faces in the frame using MTCNN
    results = detector.detect_faces(frame)

    # If no faces are detected, return None for distance
    if len(results) == 0:
        return None, None

    # Assume only one face is detected, take the first face
    bounding_box = results[0]['box']

    # Compute the distance from the face to the camera
    distance = bounding_box[2]  # Assuming the width of the bounding box represents distance

    return bounding_box, distance
							
encodeListKnown = findEncodings(images)

folder_path = "encoding"
file_path = os.path.join(folder_path, "encodeListKnown.pickle")
#with open(file_path, 'wb') as f:
#    pickle.dump(encodeListKnown, f)
print('Encoding Complete')

dtString = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
name = "example"

video_folder = 'captured_videos'
video_path = os.path.join(video_folder, f'{name}_{dtString}.avi')

capture_duration = 5

cap = cv2.VideoCapture(0)
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(video_path, fourcc, 10.0, (640, 480))
start_time = time.time()
frame_count = 0

while( int(time.time() - start_time) < capture_duration ):
 ret, fr = cap.read()
 if ret==True:
   cv2.imshow('video', fr)
   out.write(fr)
   frame_count += 1
   cv2.waitKey(1)
 else:
   break

fps = frame_count / capture_duration
print("FPS of the recorded video:", fps)
cap.release()
out.release()
cv2.destroyAllWindows()

MODEL_PATH = 'liveness.model'
LE_PATH = 'le.pickle'

CONFIDENCE = 0.5
KNOWN_FACES_DIR = 'faces'
ATTENDANCE_FILE = 'attendance.csv'

known_face_encodings = []
known_face_names = []

for filename in os.listdir(KNOWN_FACES_DIR):
    name = os.path.splitext(filename)[0]
    image = face_recognition.load_image_file(f'{KNOWN_FACES_DIR}/{filename}')
    encoding = face_recognition.face_encodings(image)[0]
    known_face_encodings.append(encoding)
    known_face_names.append(name)

attendance_record = set()


print("[INFO] loading face detector...")

detector = MTCNN()
protoPath = 'deploy.prototxt'
modelPath = 'res10_300x300_ssd_iter_140000.caffemodel'
net = cv2.dnn.readNetFromCaffe(protoPath, modelPath)
# load the liveness detector model and label encoder from disk
print("[INFO] loading liveness detector...")
model = load_model(MODEL_PATH)
le = pickle.loads(open(LE_PATH, "rb").read())
print("[INFO] loading face recognizer...")
print("[INFO] starting video stream...")
#vs = cv2.VideoCapture(0)
vs = cv2.VideoCapture(video_path)

FACE_RECOGNITION_THRESHOLD = 0.5
id = 0
name = 'Unknown'
permission = False

while True:
    ret, frame = vs.read()
    frame = imutils.resize(frame, width=600)

    face_box, distance = detect_face_and_distance(frame, detector)
    if face_box is not None and distance > 150:
        print("Person is too close")
    else:
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,(300, 300), (104.0, 177.0, 123.0))
        net.setInput(blob)
        detections = net.forward()

        real_bboxes = []
        fake_bboxes = []

        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > CONFIDENCE:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                startX = max(0, startX)
                startY = max(0, startY)
                endX = min(w, endX)
                endY = min(h, endY)
                face = frame[startY:endY, startX:endX]
                face = cv2.resize(face, (32, 32))
                face = face.astype("float") / 255.0
                face = img_to_array(face)
                face = np.expand_dims(face, axis=0)
                preds = model.predict(face)[0]
                j = np.argmax(preds)
                label = le.classes_[j]
                if label == "real":
                    #print("Real face detected")
                    #result = "Real"
                    #confidence = np.max(preds)

                    imgS = cv2.resize(frame, (0, 0), None, 0.25, 0.25)
                    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)
                    facesCurFrame = face_recognition.face_locations(imgS)
                    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

                    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
                        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
                        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
                        matchIndex = np.argmin(faceDis)
                        if faceDis[matchIndex] < FACE_RECOGNITION_THRESHOLD:
                            # if matches[matchIndex]:
                            # name = classNames[matchIndex].upper()
                            name = known_face_names[matchIndex]
                        else:
                            name = 'Unknown'
                        print("Name:", name)
                        markAttendance(name)
                        real_bboxes.append((startX, startY, endX, endY))
                        break
                    if name in classNames:
                        permission = True
                        vs.release()
                        break

                else:
                    #print("Fake face detected")
                    #result = "Fake"
                    #confidence = np.max(preds)
                    fake_bboxes.append((startX, startY, endX, endY))
                    permission = False

        # Draw bounding boxes for both real and fake faces
        for (startX, startY, endX, endY) in real_bboxes:
            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)

        for (startX, startY, endX, endY) in fake_bboxes:
            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 0, 255), 2)

        if real_bboxes and fake_bboxes:
            permission = False
            # Draw "No access" bounding boxes for both real and fake faces
            for (startX, startY, endX, endY) in real_bboxes:
                cv2.rectangle(frame, (startX, startY), (endX, startY - 35), (0, 0, 255), cv2.FILLED)
                cv2.putText(frame, "No access", (startX + 6, startY - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
            for (startX, startY, endX, endY) in fake_bboxes:
                cv2.rectangle(frame, (startX, startY), (endX, startY - 35), (0, 0, 255), cv2.FILLED)
                cv2.putText(frame, "No access", (startX + 6, startY - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Frame", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
vs.release()
cv2.destroyAllWindows()