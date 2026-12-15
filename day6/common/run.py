import argparse,json,csv,platform
from pathlib import Path
import numpy as np
from common.io import ROOT,preprocess,labels
def arguments(default_device):
    p=argparse.ArgumentParser(); p.add_argument('--model',type=Path,default=ROOT/'models/model_int8.tflite'); p.add_argument('--device',default=default_device)
    mode=p.add_mutually_exclusive_group(); mode.add_argument('--image',type=Path); mode.add_argument('--benchmark',action='store_true'); mode.add_argument('--camera',type=int,metavar='INDEX',help='Use a camera for manual, on-demand center-crop inference')
    p.add_argument('--threads',type=int,default=1); p.add_argument('--output',type=Path); return p
def run(a,runner):
    names=labels()
    if a.camera is not None:
        from common.camera import run_camera
        run_camera(runner,a.camera); return
    if a.image:
        y,ms=runner.predict(preprocess(a.image, runner.input_shape[0])); print(json.dumps({'class_index':int(np.argmax(y)),'label':names[int(np.argmax(y))],'logits':y.tolist(),'model_ms':ms})); return
    if not a.benchmark: raise SystemExit('Choose --image or --benchmark')
    d=np.load(ROOT/'models/test_set.npz'); x,y=d['x'],d['y']; assert len(x)>0
    if tuple(x.shape[1:])!=runner.input_shape: raise ValueError('Model/test tensor shape mismatch; use matching model and test_set.npz')
    for _ in range(10): runner.predict(x[0])
    times=[]; pred=[]
    for sample in x:
        scores,ms=runner.predict(sample); pred.append(int(np.argmax(scores))); times.append(ms)
    pred=np.asarray(pred); result={'device':a.device,'model':a.model.name,'bytes':a.model.stat().st_size,'samples':len(y),'accuracy':float(np.mean(pred==y)),'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),'threads':a.threads,'platform':platform.platform()}
    print(json.dumps(result,indent=2))
    output=a.output or ROOT/'benchmark'/f'{a.device}_{a.model.stem}.json'; output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(result,indent=2))
    with output.with_suffix('.csv').open('w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['index','true','predicted','model_ms']); wr.writerows(zip(range(len(y)),y,pred,times))
def lite_main(device):
    a=arguments(device).parse_args()
    from common.lite import Lite
    run(a,Lite(a.model,a.threads))
