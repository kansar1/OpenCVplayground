import cv2

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]  # returns (error code, frame), so get 2nd element
    hsvframe = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lbound = (7, 70, 51)
    ubound = (38, 153, 150)

    mask = cv2.inRange(hsvframe, lbound, ubound)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 50:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.drawContours(frame, [contour], -1, (0, 255, 0), 1)
            # cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
    biggest_contour = max(contours, key=cv2.contourArea) if contours else None
    if biggest_contour is not None:
        (x, y), r = cv2.minEnclosingCircle(biggest_contour)
        center = (int(x), int(y))
        cv2.circle(frame, center, int(r), (0, 0, 255), 2, cv2.LINE_AA)
    
    cv2.imshow("mask", mask)
    cv2.imshow("frame", frame)
    cv2.waitKey(1) #dont need waitkey or imshow for raspberry pi