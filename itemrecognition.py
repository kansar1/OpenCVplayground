from ultralytics import YOLO
import cv2
import numpy as np
from ffpyplayer.player import MediaPlayer
import asyncio

model = YOLO('yolov8n.pt')

async def process_video():
    player = MediaPlayer('video.mp4')
    while True:
        grabbed, frame = player.get_frame()
        if not grabbed:
            break
        results = model(frame)
        # Process results
    player.close()