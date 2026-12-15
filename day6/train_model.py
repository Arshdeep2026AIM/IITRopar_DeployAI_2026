"""Train one CNN, export FP32/INT8 TFLite, and generate the Arduino model header."""
import argparse, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['fairface','fairface_indian','demo'],default='fairface')
    p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--architecture',choices=['nano','tiny'],default='tiny')
    a=p.parse_args()
    if a.epochs<1: p.error('Epochs must be positive')
    labels=['Male (dataset annotation)','Female (dataset annotation)'] if a.dataset!='demo' else ['circle','square']
    def run(*args): subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)
    header=ROOT/'arduino/ESP32_Inference/model_data.h'
    header.unlink(missing_ok=True)
    run('training/train.py','--data',ROOT/'data'/a.dataset,'--epochs',a.epochs,'--architecture',a.architecture,'--label0',labels[0],'--label1',labels[1],'--mode','portrait' if a.dataset!='demo' else 'synthetic')
    run('training/export.py','--skip-onnx')
    run('training/verify_manifest.py')
    run('embed_model.py')
    print('Open arduino/ESP32_Inference/ESP32_Inference.ino in Arduino IDE.')
if __name__=='__main__': main()
