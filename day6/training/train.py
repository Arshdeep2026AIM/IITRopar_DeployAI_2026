import argparse,sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import ROOT,read_split
import numpy as np
import tensorflow as tf
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--epochs',type=int,default=50); p.add_argument('--architecture',choices=['nano','tiny'],default='tiny'); p.add_argument('--label0',required=True); p.add_argument('--label1',required=True); p.add_argument('--mode',choices=['portrait','synthetic'],required=True); a=p.parse_args()
    if a.label0==a.label1: p.error('Labels must differ')
    if a.mode=='synthetic' and (a.label0,a.label1)!=('circle','square'): p.error('Synthetic labels must be circle and square')
    tf.keras.utils.set_random_seed(42)
    size=32 if a.architecture=='nano' else 64
    x,y,_=read_split(a.data,'train',size); v,vy,_=read_split(a.data,'val',size); t,ty,paths=read_split(a.data,'test',size)
    # Low-memory, MCU-compatible ops. Logits avoid a quantized softmax requirement.
    L=tf.keras.layers
    if a.architecture=='nano':
        model=tf.keras.Sequential([
            tf.keras.Input(shape=(32,32,1),name='image'),
            L.Conv2D(8,3,strides=2,padding='same',activation='relu'), L.MaxPooling2D(2),
            L.Conv2D(16,3,padding='same',activation='relu'), L.MaxPooling2D(2),
            L.Flatten(), L.Dense(2,name='logits')])
    else:
        # Early downsampling keeps activation memory manageable on the MCU.
        model=tf.keras.Sequential([
            tf.keras.Input(shape=(64,64,1),name='image'),
            L.Conv2D(16,3,strides=2,padding='same',activation='relu'), L.MaxPooling2D(2),
            L.Conv2D(32,3,padding='same',activation='relu'), L.MaxPooling2D(2),
            L.Conv2D(64,3,padding='same',activation='relu'), L.MaxPooling2D(2),
            L.AveragePooling2D(pool_size=(4,4)), L.Flatten(),
            L.Dense(32,activation='relu'), L.Dropout(0.2), L.Dense(2,name='logits')])
        assert model.count_params()==25442
    model.compile(optimizer='adam',loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),metrics=['accuracy']); model.summary()
    history=model.fit(x,y,validation_data=(v,vy),epochs=a.epochs,batch_size=32,callbacks=[tf.keras.callbacks.EarlyStopping(patience=8 if a.architecture=='tiny' else 4,restore_best_weights=True),tf.keras.callbacks.ReduceLROnPlateau(patience=3,factor=0.5,min_lr=1e-5)])
    out=ROOT/'models'; out.mkdir(exist_ok=True)
    # Invalidate old derivatives before saving new weights.
    for name in ['model_fp32.tflite','model_int8.tflite','model_fp32.onnx','model_int8.onnx','manifest.json','model_fp16.engine','model_int8.engine']:
        (out/name).unlink(missing_ok=True)
    (ROOT/'esp32/main/model_data.h').unlink(missing_ok=True)
    (ROOT/'arduino/ESP32_Inference/model_data.h').unlink(missing_ok=True)
    model.save(out/'model.keras')
    (out/'labels.json').write_text(json.dumps({'mode':a.mode,'labels':[a.label0,a.label1],'architecture':a.architecture,'input_shape':[size,size,1]},indent=2))
    rng=np.random.default_rng(42); cal=[]
    for c in (0,1):
        idx=np.where(y==c)[0]; cal.extend(rng.choice(idx,min(100,len(idx)),replace=False))
    rng.shuffle(cal)
    np.save(out/'calibration.npy',x[cal]); np.savez(out/'test_set.npz',x=t,y=ty)
    loss,acc=model.evaluate(t,ty,verbose=0)
    metrics={'test_accuracy':float(acc),'test_count':len(ty),'parameters':model.count_params(),'mode':a.mode,'architecture':a.architecture,'input_shape':[size,size,1],'training_count':len(y),'validation_count':len(vy),'history':{name:[float(value) for value in values] for name,values in history.history.items()}}
    (out/'training_metrics.json').write_text(json.dumps(metrics,indent=2))
    print('Saved model, labels, calibration and test vectors. Test accuracy:',acc)
if __name__=='__main__': main()
