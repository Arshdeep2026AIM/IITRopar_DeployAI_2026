import numpy as np
from time import perf_counter_ns
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try: from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
class Lite:
    def __init__(self,path,threads=1):
        self.i=Interpreter(model_path=str(path),num_threads=threads); self.i.allocate_tensors(); self.a=self.i.get_input_details()[0]; self.b=self.i.get_output_details()[0]; self.input_shape=tuple(int(v) for v in self.a['shape'][1:])
        if len(self.input_shape)!=3 or self.input_shape[0]!=self.input_shape[1] or self.input_shape[2]!=1: raise ValueError('Expected square grayscale input')
    def prepare(self,x):
        x=np.asarray(x,dtype=np.float32).reshape((1,*self.input_shape))
        if self.a['dtype']!=np.float32:
            s,z=self.a['quantization']; d=np.iinfo(self.a['dtype']); x=np.clip(np.rint(x/s+z),d.min,d.max).astype(self.a['dtype'])
        return x
    def predict(self,x):
        self.i.set_tensor(self.a['index'],self.prepare(x)); t=perf_counter_ns(); self.i.invoke(); ms=(perf_counter_ns()-t)/1e6
        y=self.i.get_tensor(self.b['index']).reshape(-1)
        if self.b['dtype']!=np.float32:
            s,z=self.b['quantization']; y=(y.astype(np.float32)-z)*s
        return y,ms
