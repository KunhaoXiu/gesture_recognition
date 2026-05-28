import numpy as np
import cv2
font = cv2.FONT_HERSHEY_SIMPLEX
LOWER_YCRCB = np.array([0, 133, 77])
UPPER_YCRCB = np.array([255, 173, 127])
K1 = np.ones((5, 5), np.uint8)


def Gesture_Recognize(img):
    pointNum = 1
    ycrcb_img = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb_img, LOWER_YCRCB, UPPER_YCRCB)
    mask = cv2.medianBlur(mask, 5)
    mask = cv2.dilate(mask, K1, iterations=1)
    mask = cv2.erode(mask, K1, iterations=1)
    cv2.imshow("mask", mask)

    contours,hierarchy = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    contours = list(contours)
    if len(contours) < 1:
        return 0, img

    c = max(contours, key=cv2.contourArea)
    (x0, y0, w0, h0) = cv2.boundingRect(c)
    if w0 >= 100 and h0 >= 100:
        cv2.rectangle(img, (x0, y0), (x0 + w0, y0 + h0), (255, 0, 255), 2)
        hull = cv2.convexHull(c, returnPoints=False)
        defects = cv2.convexityDefects(c, hull)

        if defects is not None:
            for i in range(defects.shape[0]):
                s, e, f, d = defects[i, 0]
                start = tuple(c[s][0])
                end = tuple(c[e][0])
                far = tuple(c[f][0])
                if d >= 13000:
                    cv2.line(img, start, end, [0, 255, 0], 3)
                    cv2.circle(img, start, 10, [0, 255, 255], 3)
                    cv2.circle(img, end, 10, [0, 255, 255], 3)
                    cv2.circle(img, far, 10, [0, 0, 255], 3)
                    pointNum += 1
        
    cv2.putText(img,'hand-%d'%pointNum,(10,35),font,1.2,(0,255,255),3)       
    return pointNum, img

if __name__ == '__main__':
    cap = cv2.VideoCapture()
    flag = cap.open(0)
    if flag:
        while True:
            ret, frame = cap.read()
            if frame is None:
                break
            cv2.imshow("frame",frame)
            num, img = Gesture_Recognize(frame)
            cv2.imshow("Gesture_Recognize",img)
            char = cv2.waitKey(10)
            if char == 27:
                break
        cv2.destroyAllWindows()
        cap.release()
    

