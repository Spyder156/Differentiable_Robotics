"""Attach passive named-object ground truth to the LIBERO process for post-terminal audit."""
from pathlib import Path
import sys

RECORDER = '''
class NamedRecorder:
    def __init__(self, wrapper):
        self.native = wrapper.env
        free = free_objects(self.native)
        self.names = sorted(free)
        self.joints = [free[n][0] for n in self.names]
        self.z0 = np.array([free[n][1][2] for n in self.names])
        self.gripper = self.native.robots[0].gripper
        self.goals = self.native.parsed_problem['goal_state']
        self.targets = sorted({self.names.index(g[1]) for g in self.goals if len(g)>1 and g[0] in ('in','on') and g[1] in self.names})
        self.grasp = []; self.rise = []; self.clauses = []

    def record(self):
        self.grasp.append([bool(self.native._check_grasp(self.gripper,self.native.objects_dict[n])) for n in self.names])
        self.rise.append(np.asarray([self.native.sim.data.get_joint_qpos(j)[2] for j in self.joints])-self.z0)
        self.clauses.append([bool(self.native._eval_predicate(g)) for g in self.goals])

    def result(self):
        return dict(objects=self.names, targets=self.targets, goals=self.goals, grasp=np.asarray(self.grasp,dtype=bool), rise=np.asarray(self.rise,dtype=np.float32), clauses=np.asarray(self.clauses,dtype=bool))

native_original_send = send
native_recorder = None
def send(conn, obj):
    global native_recorder
    if isinstance(obj,dict) and 'img' in obj and 'state' in obj:
        if m['cmd']=='reset': native_recorder=NamedRecorder(env)
        native_recorder.record()
    return native_original_send(conn,obj)
'''

def build(source,destination):
    body=Path(source).read_text();a='bench = benchmark.get_benchmark_dict()';b='    elif m["cmd"] == "fingerprint":'
    assert body.count(a)==body.count(b)==1
    op='    elif m["cmd"] == "attention_terminal":\n        send(conn,{"success":bool(env.check_success())})\n    elif m["cmd"] == "intention_metrics":\n        send(conn,native_recorder.result())\n'
    Path(destination).write_text(body.replace(a,RECORDER+'\n'+a).replace(b,op+b))

if __name__=='__main__':build(*sys.argv[1:])
