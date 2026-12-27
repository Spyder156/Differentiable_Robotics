"""Complete the raw-camera 2×2 metric by path-cost comparison without changing the frozen primary."""
from pathlib import Path
import argparse,json
import native
from control import Controller
from protocol import save,sha


ARMS=('raw_euclidean_zero','raw_metric_intermediate')


class CrossedPenalty(Controller):
    def __init__(self,path):
        super().__init__(path)
        self.forward['raw_euclidean'].penalty=0.
        self.forward['raw_metric'].penalty=.03

    def select(self,arm,current,goal,remaining,previous):
        name='raw_euclidean' if arm=='raw_euclidean_zero' else 'raw_metric'
        return super().select(name,current,goal,remaining,previous)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','run','receive']);p.add_argument('root',type=Path);p.add_argument('--dino',type=Path)
    p.add_argument('--port',type=int,default=21982);p.add_argument('--shards',type=int,default=1);p.add_argument('--shard',type=int,default=0);p.add_argument('--skip',default='');a=p.parse_args()
    if a.mode=='register':
        d=a.root/'penalty_protocol.json';r=dict(arms=ARMS,primary=sha(a.root/'launch.json'),code=sha(Path(__file__)),
                    reason='Source-only tuning chose raw Euclidean penalty .03 and raw calibrated penalty 0. Register both complementary cells across both held native panels before inspecting any target outcomes. Straightened primary uses 0 in both arms. Both arms reuse the main frozen command templates and solver; only the intermediate-distance penalty changes.',
                    payload='All 72 original task/starts × five goals × two additional controls; unmodified initial physics, target image, and sequence checked against primary. Same 16 control ticks, 4 visual decisions, source weights and native measurements. Primary stay frozen. Bootstrap tests compare metric with Euclidean within each path-cost value.')
        if d.exists():assert json.loads(d.read_text())==json.loads(json.dumps(r))
        else:save(d,r)
    else:
        native.ARMS=ARMS;native.Controller=CrossedPenalty
        if a.mode=='run':native.run(a)
        else:native.receive(a.root)
