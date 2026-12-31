"""Choose regularization from source validation only and emit a deployable frozen ensemble of comparisons."""
import argparse
from pathlib import Path
import numpy as np

from data import load_observed, reward_rows, training_labels, audit_splits
from features import METHODS, BUDGETS, PENALTIES, ReturnModel, sample
from protocol import OPTIONS, sha, save
from runtime import pack, Selector


def support(y):
    return {key: int((y == sign).sum()) for key,sign in (("gains",1),("losses",-1),("ties",0))}


def run(root):
    files = {"fit":root/"fit/observed.npz", "validation":root/"validation/observed.npz",
             "fit_goals":root/"fit/rewards.json", "validation_goals":root/"validation/rewards.json"}
    a,b = (load_observed(files[key]) for key in ("fit","validation"))
    audit_splits(a,b)
    ya,ma = training_labels(a,reward_rows(files["fit_goals"]))
    yb,mb = training_labels(b,reward_rows(files["validation_goals"]))
    a=sample(a,ma);b=sample(b,mb);ya=ya[ma];yb=yb[mb]
    if len(ya)<2 or len(yb)<2:
        raise ValueError("Insufficient paired native source cases")
    ledger=dict(fit_count=len(ya),validation_count=len(yb),support={},methods={},source_digests={k:sha(f) for k,f in files.items()})
    for col, option in enumerate(OPTIONS):
        ledger["support"][option]=dict(fit=support(ya[:,col]),validation=support(yb[:,col]))
    weights={}; checks={}
    for method in METHODS:
        ledger["methods"][method]={}
        for col,option in enumerate(OPTIONS):
            y=ya[:,col];v=yb[:,col];history=[];candidates=[]
            for l2 in PENALTIES:
                model=ReturnModel(method,l2).fit(a,y)
                prediction=model.predict(b); loss=np.mean((prediction-v)**2)
                candidates.append((loss,-l2,model,prediction))
                history.append([l2,float(loss)])
            loss,_,best,pred=min(candidates,key=lambda rec:(rec[0],rec[1]))
            prefix=method+"__"+option+"__"
            for key, value in pack(best).items():weights[prefix+key]=value
            prices={str(int(100*rate)):float(np.quantile(pred,1-rate)) for rate in BUDGETS}
            for pct,value in prices.items():weights[prefix+"price"+pct]=value
            ledger["methods"][method][option]=dict(penalty=best.penalty,validation_mse=float(loss),sweep=history,
                                                    prices=prices,validation_score_range=[float(pred.min()),float(pred.max())])
            checks[(method,option)]=pred
    dest=root/"models";dest.mkdir(parents=True,exist_ok=True)
    with (dest/"selector_weights.part").open("wb") as f:np.savez_compressed(f,**weights)
    out=dest/"selector_weights.npz";(dest/"selector_weights.part").replace(out)
    for method in METHODS:
        runtime=Selector(out,method);batch=runtime.batch(b)
        for ix in range(len(yb)):
            native=runtime.score(b["z_obs"][ix],b["h"][ix],b["robot"][ix],b["plan"][ix],b["tick"][ix],b["age"][ix])
            for option in OPTIONS:
                assert np.allclose(batch[option],checks[(method,option)],rtol=1e-11,atol=1e-11)
                assert abs(native[option]-batch[option][ix])<1e-10
    ledger["weights_sha256"]=sha(out)
    ledger["runtime_code"]={p:sha(Path(__file__).with_name(p)) for p in ("features.py","runtime.py","fit.py","data.py")}
    save(dest/"weights_lock.json",ledger,immutable=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
