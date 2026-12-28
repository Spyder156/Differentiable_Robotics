"""Online detection and paired error statistics. Labels are consulted only after predictions."""
import numpy as np

def detect(prob,threshold):
    d=np.argmax(prob[:,1:],axis=1)+1;s=np.max(prob[:,1:],axis=1)
    chosen=[];last=-10
    for t in np.flatnonzero(s>=threshold):
        if t and t-last>=4:chosen.append((int(t),int(d[t])));last=t
    return chosen
def tally(prob,target,threshold):
    predicted=detect(prob,threshold);actual={int(t):int(target[t]) for t in np.flatnonzero(target)};matched=[]
    for t,d in predicted:
        candidates=[i for i in range(t-2,t+3) if actual.get(i)==d]
        if candidates:
            i=min(candidates,key=lambda j:(abs(t-j),j));matched.append(t-i);del actual[i]
    return len(matched),len(predicted),int(np.sum(target>0)),sum(abs(x) for x in matched),sum(matched)
def records(pred,threshold):
    out=[]
    for r in pred:
        tp,n,gt,ae,bias=tally(r['switch'],r['event'],threshold)
        out.append(dict(id=r['id'],task=r['task'],n=len(r['event']),tp=tp,pred=n,events=gt,match_abs_error=ae,match_signed_error=bias,
            scaled_arm_error=float(r['scaled_error'].mean()),native_arm_error=float(r['arm_error'].mean()),gripper_accuracy=float(r['sign_correct'].mean()),
            gain_at_event=float(r['gain'][r['event']>0].mean()) if gt else None,gain_else=float(r['gain'][r['event']==0].mean())))
    return out
def aggregate(rows):
    result={}
    for task in sorted({r['task'] for r in rows}):
        chunk=[r for r in rows if r['task']==task];tp,n,gt,ae,bias=[sum(r[k] for r in chunk) for k in ('tp','pred','events','match_abs_error','match_signed_error')]
        result[str(task)]=dict(f1=2*tp/max(1,n+gt) if gt else None,recall=tp/max(1,gt) if gt else None,precision=tp/max(1,n) if gt else None,
            tp=tp,pred=n,events=gt,false_alarms=n-tp,matched_timing_mae=ae/max(1,tp) if tp else None,matched_signed_lag=bias/max(1,tp) if tp else None,
            arm_error=float(np.mean([r['scaled_arm_error'] for r in chunk])),native_arm_error=float(np.mean([r['native_arm_error'] for r in chunk])),gripper_accuracy=float(np.mean([r['gripper_accuracy'] for r in chunk])))
    keys=['f1','recall','precision','arm_error','native_arm_error','gripper_accuracy','matched_timing_mae','matched_signed_lag']
    macro={k:float(np.mean(v)) if (v:=[r[k] for r in result.values() if r[k] is not None]) else None for k in keys}
    return dict(macro=macro,tasks=result,episodes=len(rows),ticks=sum(r['n'] for r in rows),events=sum(r['events'] for r in rows))

