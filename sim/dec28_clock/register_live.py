"""Freeze sequential task IDs, costs and conditions independently of fork outcomes."""
import json
from pathlib import Path
import sys


def main(root):
    rosters=[dict(suite=s,task=t,init=i) for i in (27,42) for s in ('object','spatial') for t in (6,7,8,9)]
    protocol=dict(roster=rosters,variants=['fixed6','geo','direct','signed','forecast_direct','forecast_signed'],
                  changes=['none','shift'],offset=.065,block=12,query_options=[2,10],
                  source='Freeze three seed-ensembled guarded temporal straightening readers learned from the original train fork returns, median threshold on source. All thresholds, weights and source split shared with one-decision evaluation.',
                  primary='Paired eventual success across fresh initializations; forecast_signed minus forecast_direct and signed minus direct. Both get identical current and previous inputs and call limits. Paired source-calibrated direct versus geometric efficacy.',
                  stratification='Count every started case separately by condition. Both environments acquire a fresh age-two observation; shift applied once at first eligible block at or after tick 12, falling back at tick 60. Clock has no access to target, intervention flag, real object pose, reward, or future observations. Fixed and Geo query every 12 steps plus at 6 or their own clipped issue horizon (2 to 10).',
                  budget='Two queries per complete twelve-control block, including issuance, for all six controllers. Baseline frozen official actions. Compare success plus total executed controls/calls.')
    p=root/'live_protocol.json';v=json.dumps(protocol,indent=2)
    if p.exists() and p.read_text()!=v:raise ValueError('Conflicting registration')
    p.write_text(v)


if __name__=='__main__':main(Path(sys.argv[1]))
