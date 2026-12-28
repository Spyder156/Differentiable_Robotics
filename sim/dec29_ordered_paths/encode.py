"""Stream feature extraction and archives without retaining footage on the simulator."""
import io,sys,tarfile
from pathlib import Path
import numpy as np
from capture import send,receive
from visual import full
if __name__=='__main__':
    if sys.argv[1]=='receive':receive(Path(sys.argv[2]))
    else:
        with tarfile.open(fileobj=sys.stdin.buffer,mode='r|*') as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith('.npz'):continue
                with np.load(io.BytesIO(tar.extractfile(member).read())) as f:
                    im=f['rgb'];assert np.array_equal(im[0,0],im[1,0]);out=dict(raw=np.stack([full(im[k,0],im[k])for k in range(2)]).astype('f2'),q=f['q'],a=f['a'])
                    send(Path(member.name).stem,out)
