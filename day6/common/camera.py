"""Opt-in live demo: manually press SPACE for an individual crop, no tracking or saving."""
import argparse,sys,cv2,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import ROOT,labels

def run_camera(runner,camera_index=0):
    names=labels()
    cap=cv2.VideoCapture(camera_index)
    if not cap.isOpened(): raise RuntimeError('Cannot open camera')
    msg='Press SPACE to classify center crop; Q to quit'
    try:
        while True:
            ok,frame=cap.read()
            if not ok: raise RuntimeError('Camera frame unavailable')
            h,w=frame.shape[:2]; n=min(h,w)//2; x=(w-n)//2; y=(h-n)//2; crop=frame[y:y+n,x:x+n].copy()
            cv2.rectangle(frame,(x,y),(x+n,y+n),(0,255,0),2); cv2.putText(frame,msg,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1); cv2.imshow('Consent-only local demo',frame); k=cv2.waitKey(1)&255
            if k in (ord('q'),27): break
            if k==32:
                img=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),(runner.input_shape[1],runner.input_shape[0]),interpolation=cv2.INTER_AREA).astype(np.float32)[...,None]/255
                out,ms=runner.predict(img); msg=f'Class: {names[int(np.argmax(out))]} ({ms:.2f} ms)'
    finally: cap.release(); cv2.destroyAllWindows()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default=ROOT/'models/model_int8.tflite'); p.add_argument('--camera',type=int,default=0); a=p.parse_args()
    from common.lite import Lite
    run_camera(Lite(a.model),a.camera)

if __name__=='__main__': main()
