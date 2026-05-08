import cv2
import pickle
import cvzone
import numpy as np


cap = cv2.VideoCapture('carPark.mp4')

with open('carParkPos','rb') as f:
        posList = pickle.load(f)

width,height = 107,48


def checkParkingSpace(img, imgPro):
    freeCount = 0
    occupiedCount = 0

    for pos in posList:
        x, y = pos

        imgCrop = imgPro[y:y + height, x:x + width]
        count = cv2.countNonZero(imgCrop)

        if count < 900:
            color = (0, 255, 0)
            thickness = 5
            freeCount += 1
        else:
            color = (0, 0, 255)
            thickness = 2
            occupiedCount += 1

        cv2.rectangle(img, pos,
                      (pos[0] + width, pos[1] + height),
                      color, thickness)

        cvzone.putTextRect(img, str(count),
                           (x, y + height - 3),
                           scale=1,
                           thickness=1,
                           offset=0)

    totalSpaces = len(posList)

    freePercent = round(((freeCount/totalSpaces)*100),2)

    
    cvzone.putTextRect(img,f'Total: {totalSpaces}',(30,30),scale=1.5,thickness=2,offset=8,colorR=(200,200,0))

    cvzone.putTextRect(img,f'Occupied: {occupiedCount}',(230,30),scale=1.5,thickness=2,offset=8,colorR=(0,0,200))

    cvzone.putTextRect(img,f'Free: {freeCount}',(470,30),scale=1.5,thickness=2,offset=8,colorR=(0,200,0))
    
    cvzone.putTextRect(img,f'Free %: {freePercent:.2f}',(650,30),scale=1.5,thickness=2,offset=8,colorR=(0,180,0))

    cvzone.putTextRect(img,f'Green - Free',(950,30),scale=1,thickness=1,offset=5,colorR=(0,200,0))

    cvzone.putTextRect(img,f'Red - Occupied',(950,70),scale=1,thickness=1,offset=5,colorR=(0,0,200))

    
        



while True:

    if cap.get(cv2.CAP_PROP_POS_FRAMES) == cap.get(cv2.CAP_PROP_FRAME_COUNT):
        cap.set(cv2.CAP_PROP_POS_FRAMES,0)

    success,img = cap.read()
    imgGray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray,(3,3),1)
    imgThreshold = cv2.adaptiveThreshold(imgBlur,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY_INV,25,16)
    imgMedian = cv2.medianBlur(imgThreshold,5)
    kernal = np.ones((3,3),np.uint8)
    imgDilate = cv2.dilate(imgMedian,kernal,iterations=1)

    checkParkingSpace(img,imgDilate)          

    
    if not success:
        break

    cv2.imshow("Image",img)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()


