import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.run import lite_main
if __name__=='__main__': lite_main('laptop')
