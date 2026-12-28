from pathlib import Path
import hashlib,json,sys
def main(root):
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'inputs').glob('*')}
    spec=dict(suites=['spatial','object','goal','10'],tasks=[1,5,8],inits=[13,36],seeds=[11,22,33],
              methods=['geometry','direct','fixed','prior','geometry_fixed','geometry_previous','geometry_zero'],
              cases=[dict(suite=s,task=t,init=i) for s in ('spatial','object','goal','10') for t in (1,5,8) for i in (13,36)],
              controls=504,updates=1500,batch=24,inputs=files,protocol=hashlib.sha256((root/'code/PROTOCOL.md').read_bytes()).hexdigest())
    path=root/'protocol.json';body=json.dumps(spec,sort_keys=True,indent=2)
    if path.exists() and path.read_text()!=body:raise ValueError('Registration changed')
    path.write_text(body)
if __name__=='__main__':main(Path(sys.argv[1]))
