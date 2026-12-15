import sys,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.run import arguments,run
from common.io import labels
import json,csv,platform
from common.io import ROOT
import numpy as np,serial
class MCU:
    def __init__(self,port,model):
        import json
        self.input_shape=tuple(json.loads((ROOT/'models/labels.json').read_text()).get('input_shape',[32,32,1]))
        if self.input_shape not in ((32,32,1),(64,64,1)): raise ValueError('Unsupported image shape')
        self.serial = serial.serial_for_url(port,baudrate=115200,timeout=0.5); time.sleep(2)
        expected=hashlib.sha256(model.read_bytes()).hexdigest()
        self.serial.reset_input_buffer(); self.serial.write(bytes([0xC3])); self.serial.flush()
        end=time.monotonic()+15
        while time.monotonic()<end:
            line=self.serial.readline().decode(errors='replace').strip()
            if line.startswith('READY '):
                _,actual,arena=line.split()
                if actual!=expected: self.serial.close(); raise RuntimeError('Embedded model SHA256 mismatch')
                print('Verified embedded model SHA256; arena bytes:',arena); break
        else: self.serial.close(); raise TimeoutError('No READY response from board')
    def predict(self,x):
        if tuple(np.asarray(x).shape)!=self.input_shape: raise ValueError("Wrong input shape")
        self.serial.write(bytes([0xA5,0x5A])+np.clip(np.rint(np.asarray(x).reshape(-1)*255),0,255).astype(np.uint8).tobytes()); self.serial.flush(); end=time.monotonic()+15
        while time.monotonic()<end:
            line=self.serial.readline().decode(errors='replace').strip()
            if line.startswith('RESULT '):
                _,cls,q0,q1,us=line.split(); return np.array([float(q0),float(q1)]),int(us)/1000
            if line.startswith('ERROR'): raise RuntimeError(line)
        raise TimeoutError('No ESP32 reply; check UART0, firmware and port')
def live_benchmark(a,m):
    names=labels()
    with np.load(ROOT/'models/test_set.npz') as d:
        x,y=d['x'],d['y'].reshape(-1)
    if not len(y) or len(x)!=len(y) or tuple(x.shape[1:])!=m.input_shape:
        raise ValueError('Invalid or mismatched test set')
    print('Warming up...',flush=True)
    for i in range(10):
        m.predict(x[0]); print(f'Warm-up {i+1}/10',flush=True)
    output=a.output or ROOT/'benchmark'/f'{a.device}_{a.model.stem}.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    times=[]; totals=[]; correct=0
    with output.with_suffix('.csv').open('w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['index','true','predicted','model_ms','roundtrip_ms'])
        for i,(sample,target) in enumerate(zip(x,y),1):
            target=int(target)
            print(f'[{i}/{len(y)}] Sending image | expected: {names[target]}',flush=True)
            start=time.perf_counter(); scores,ms=m.predict(sample); rt=(time.perf_counter()-start)*1000
            pred=int(np.argmax(scores)); correct+=int(pred==target); times.append(ms); totals.append(rt)
            print(f'  Received: {names[pred]} | {"CORRECT" if pred==target else "WRONG"} | MCU {ms:.2f} ms | round trip {rt:.2f} ms | accuracy {correct/i:.2%}',flush=True)
            wr.writerow([i-1,target,pred,ms,rt]); f.flush()
    result={'device':a.device,'model':a.model.name,'bytes':a.model.stat().st_size,'samples':len(y),'accuracy':correct/len(y),'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),'median_roundtrip_ms':float(np.median(totals)),'threads':a.threads,'platform':platform.platform()}
    print(json.dumps(result,indent=2)); output.write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    p=arguments('esp32_s3'); p.add_argument('--port',required=True); a=p.parse_args(); m=MCU(a.port,a.model)
    try:
        if a.benchmark and not a.image: live_benchmark(a,m)
        else: run(a,m)
    finally: m.serial.close()
