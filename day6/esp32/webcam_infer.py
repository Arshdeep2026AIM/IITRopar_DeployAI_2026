"""Local, opt-in webcam demo. No recording or identity tracking."""
import argparse,time
from pathlib import Path
import cv2,numpy as np
from serial_infer import MCU,ROOT,labels

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--port',required=True)
    p.add_argument('--model',type=Path,default=ROOT/'models/model_int8.tflite')
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--interval',type=float,default=0.5)
    a=p.parse_args()
    if a.interval<0: p.error('--interval must be nonnegative')
    names=labels(); m=MCU(a.port,a.model); cap=None
    try:
        cap=cv2.VideoCapture(a.camera)
        if not cap.isOpened(): raise RuntimeError('Cannot open webcam')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        detector=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
        if detector.empty(): raise RuntimeError('Cannot load face detector')
        enabled=False; last=0.; msg='SPACE: start/pause | Q: quit'; count=0
        while True:
            ok,frame=cap.read()
            if not ok: raise RuntimeError('Webcam frame unavailable')
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            faces=detector.detectMultiScale(gray,1.1,5,minSize=(60,60))
            if len(faces)==1:
                x,y,w,h=map(int,faces[0]); pad=int(.15*max(w,h)); x0=max(0,x-pad); y0=max(0,y-pad); x1=min(gray.shape[1],x+w+pad); y1=min(gray.shape[0],y+h+pad)
                cv2.rectangle(frame,(x0,y0),(x1,y1),(0,255,0),2)
                if enabled and time.monotonic()-last>=a.interval:
                    crop=gray[y0:y1,x0:x1]; size=m.input_shape[0]
                    sample=cv2.resize(crop,(size,size),interpolation=cv2.INTER_AREA).astype(np.float32)[...,None]/255
                    count+=1; print(f'[{count}] Sending webcam crop to ESP32...',flush=True)
                    start=time.perf_counter(); scores,ms=m.predict(sample); rt=(time.perf_counter()-start)*1000; last=time.monotonic()
                    msg=f'{names[int(np.argmax(scores))]} | MCU {ms:.1f} ms'
                    print(f'[{count}] {msg} | round trip {rt:.1f} ms',flush=True)
            else:
                msg='One consenting face required' if enabled else 'SPACE: start/pause | Q: quit'
            cv2.putText(frame,msg,(10,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0),1,cv2.LINE_AA)
            cv2.putText(frame,'RUNNING' if enabled else 'PAUSED',(10,55),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),1)
            cv2.imshow('ESP32 local webcam inference',frame)
            key=cv2.waitKey(1)&255
            if key in (ord('q'),27): break
            if key==32: enabled=not enabled; msg='Waiting for next inference' if enabled else 'Paused'; last=0.
    finally:
        if cap is not None: cap.release()
        cv2.destroyAllWindows(); m.serial.close()
if __name__=='__main__': main()
