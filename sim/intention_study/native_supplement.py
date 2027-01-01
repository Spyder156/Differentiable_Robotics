"""Freeze warm-parent reference and source-selected independent decoder comparisons."""
import json
from native_roster import H
from native_plan import save

def main():
 n=H/'native';cases=[x['id'] for x in json.loads((n/'roster.json').read_text())['nominal']];vs=[dict(tag='warm_fixed_11_9600',kind='command',study='warm',seed=11,budget=9600,schedule='fixed',cases=cases)]
 for k in ('command','intention'):
  for s in ('fixed','geometry'):vs.append(dict(tag='direct_'+k+'_11_selected_'+s,kind=k,schedule=s,seed=11,budget=-1,study='direct',cases=cases))
 print(save(n/'supplement.json',dict(variants=vs,source_choice='Independently fitted direct readouts choose a common source-selected epoch from 1800/5400 using the preregistered aggregate criterion. All 80 same physical states, four policies, independent of any earlier native outcomes. No mature primary weights are substituted. Warm reference directly invokes the original immutable PixelPolicy.step at every actual live frame, with singleton deployed camera arithmetic identical to its original canonical API.',n=400)))
if __name__=='__main__':main()
