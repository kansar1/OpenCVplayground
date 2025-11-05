import cv2

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]  # returns (error code, frame), so get 2nd element
    hsvframe = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    brownlbound = (7, 70, 51)
    brownubound = (38, 153, 170)
    blacklbound = (0, 0, 0)
    blackubound = (180, 40, 75)
    whitelbound = (0, 0, 175)
    whiteubound = (30, 90, 225)
    yellowlbound = (20, 30, 100)
    yellowubound = (65, 105, 255)

    brownmask = cv2.inRange(hsvframe, brownlbound, brownubound)
    blackmask = cv2.inRange(hsvframe, blacklbound, blackubound)
    whitemask = cv2.inRange(hsvframe, whitelbound, whiteubound)
    yellowmask = cv2.inRange(hsvframe, yellowlbound, yellowubound)

    browncontours, _ = cv2.findContours(brownmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in browncontours:
        area = cv2.contourArea(contour)
        if area > 25:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.drawContours(frame, [contour], -1, (255, 100, 50), 1)

    blackcontours, _ = cv2.findContours(blackmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in blackcontours:
        area = cv2.contourArea(contour)
        if area > 25:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.drawContours(frame, [contour], -1, (200, 255, 200), 1)

    whitecontours, _ = cv2.findContours(whitemask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in whitecontours:
        area = cv2.contourArea(contour)
        if area > 25:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.drawContours(frame, [contour], -1, (50, 50, 255), 1)

    yellowcontours, _ = cv2.findContours(yellowmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in yellowcontours:
        area = cv2.contourArea(contour)
        if area > 25:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.drawContours(frame, [contour], -1, (0, 255, 255), 1)

    cv2.imshow("mask", brownmask)
    cv2.imshow("blackmask", blackmask)
    cv2.imshow("whitemask", whitemask)
    cv2.imshow("yellowmask", yellowmask)
    cv2.imshow("frame", frame)
    cv2.waitKey(1)


