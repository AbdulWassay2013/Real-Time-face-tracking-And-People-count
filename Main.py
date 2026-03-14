import cv2

#load pre-trained haar cascade classifier for face detection
f_c = cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')

#initialize video capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error Could Not Open the Webcam")
    exit()
while True:
    #capture frame by frame
    ret,frame = cap.read()
    if not ret:
        print("Error Failed To capture Image")
        break
    #convert the frame to grayscale
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    #detect faces in the grayscale image
    faces = f_c.detectMultiScale(gray , scaleFactor = 1.1,minNeighbors = 5,minSize = (30,30))
    #draw rectangles around faces
    for (x,y,w,h) in faces:
        cv2.rectangle(frame , (x,y),(x+w,y+h),(255,0,0),2)
    #display the count of faces
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame,f'People Count: {len(faces)}',(10,30),font,1,(0,255,0),2,cv2.LINE_AA)
    #display the frame with face detection and people count
    cv2.imshow("Face Tracking And Counting ",frame)
    #exit the loop when q is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()