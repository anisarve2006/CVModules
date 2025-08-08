import cv2
import mediapipe as mp 
import time 
    
  
class faceDetector():
    def __init__(self, minDetectionCon=0.5):
        self.minDetectionCon = minDetectionCon
        
        self.mpFaceDetection = mp.solutions.face_detection
        self.mpDraw = mp.solutions.drawing_utils
        self.faceDetection = self.mpFaceDetection.FaceDetection(self.minDetectionCon) 
        
    def findFaces(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.faceDetection.process(imgRGB)
        bboxs = []
        if results.detections:
            if draw:
                for id, detection in enumerate(results.detections):
                    self.mpDraw. draw_detection(img, detection)
                    boundingBoxClass = detection.location_data.relative_bounding_box
                    ih, iw, ic = img.shape
                    boundingBox = int(boundingBoxClass.xmin*iw), int(boundingBoxClass.ymin*ih), int(boundingBoxClass.width*iw), int(boundingBoxClass.height*ih)
                    bboxs.append([id, boundingBox, detection.score])
                    img = self.fancyFaces(img, boundingBox)
                    cv2.putText(img, f"{int(detection.score[0]*100)}%", (boundingBox[0], boundingBox[1]-20), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 0), 1)
                    
        return img, bboxs
    
    def fancyFaces(self, img, boundingBox, l=30, t=5, rt=1):
        x, y, w, h = boundingBox
        x1, y1 = x+w, y+h
        
        cv2.rectangle(img, boundingBox, (194, 211, 5), rt)
        # Top Left
        cv2.line(img, (x, y), (x+l, y), (166, 188, 3), t)
        cv2.line(img, (x, y), (x, y+l), (166, 188, 3), t)
        return img
    
    
    
    
    
    
def main():
    cap = cv2.VideoCapture(0)
    ptime = 0
    ctime = 0
    detector = faceDetector(0.75)
    while True:
        success, img = cap.read()
        img, bboxs = detector.findFaces(img)
        ctime = time.time()
        fps = 1/(ctime-ptime)
        ptime = ctime
        cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)
        cv2.imshow("Image", img)
        cv2.waitKey(1)
    
    
if __name__ == '__main__':
    main()