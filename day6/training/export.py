import sys,json,hashlib,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import ROOT
import numpy as np
import tensorflow as tf
def main():
    p=argparse.ArgumentParser(); p.add_argument('--skip-onnx',action='store_true'); a=p.parse_args()
    o=ROOT/'models'; model=tf.keras.models.load_model(o/'model.keras'); cal=np.load(o/'calibration.npy'); test=np.load(o/'test_set.npz')
    def representative():
        for x in cal: yield [x[None].astype(np.float32)]
    for name in ['fp32','int8']:
        c=tf.lite.TFLiteConverter.from_keras_model(model)
        if name=='int8':
            c.optimizations=[tf.lite.Optimize.DEFAULT]; c.representative_dataset=representative
            c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]; c.inference_input_type=tf.int8; c.inference_output_type=tf.int8
        blob=c.convert(); (o/f'model_{name}.tflite').write_bytes(blob)
        i=tf.lite.Interpreter(model_content=blob); i.allocate_tensors()
        if name=='int8':
            assert i.get_input_details()[0]['dtype']==np.int8 and i.get_output_details()[0]['dtype']==np.int8
            # Verify tensor types; int32 bias/shape tensors are expected.
            assert not any(d['dtype']==np.float32 for d in i.get_tensor_details()),'Unexpected float tensor'
    if not a.skip_onnx:
        import tf2onnx,onnx
        from onnxruntime.quantization import CalibrationDataReader,QuantFormat,QuantType,quantize_static
        spec=(tf.TensorSpec((1,*model.input_shape[1:]),tf.float32,name='image'),)
        tf2onnx.convert.from_keras(model,input_signature=spec,opset=13,output_path=str(o/'model_fp32.onnx'))
        onnx.checker.check_model(str(o/'model_fp32.onnx'))
        name=onnx.load(str(o/'model_fp32.onnx')).graph.input[0].name
        class Reader(CalibrationDataReader):
            def __init__(self): self.rewind()
            def rewind(self): self.it=iter([{name:x[None].astype(np.float32)} for x in cal])
            def get_next(self): return next(self.it,None)
        quantize_static(str(o/'model_fp32.onnx'),str(o/'model_int8.onnx'),Reader(),quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True,op_types_to_quantize=['Conv','MatMul','Gemm'],extra_options={'ActivationSymmetric':True,'WeightSymmetric':True})
        onnx.checker.check_model(str(o/'model_int8.onnx'))
    files=['model.keras','labels.json','model_fp32.tflite','model_int8.tflite','calibration.npy','test_set.npz']+([] if a.skip_onnx else ['model_fp32.onnx','model_int8.onnx'])
    manifest={n:{'sha256':hashlib.sha256((o/n).read_bytes()).hexdigest(),'bytes':(o/n).stat().st_size} for n in files}
    (o/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))
if __name__=='__main__': main()
