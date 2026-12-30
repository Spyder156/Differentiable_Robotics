"""Build case-matched dual-camera films and distinct primary replication evidence."""
from mature_repeat import OUT,CORE,SWAP,read
from confirmation_reader import build_films


def build(root):
    study=root/'mature_replication'
    if not (study/'verified.json').is_file():return 0
    summary=read(study/'summary.json')
    if not summary['core_wave']:return 0
    swapped=summary['swap_wave']==summary['core_wave']
    treatments=(*CORE,SWAP) if swapped else CORE
    jobs=[r for r in read(study/'roster.json')if r['wave']<=summary['core_wave']]
    names=dict(fixed10='Fixed every ten',true_turn='Signed · genuine physical reward',masked_turn='Signed · masked physical reward',
               true_direct='Direct · genuine physical reward',masked_direct='Direct · masked physical reward',reciprocal_turn='Signed schedule from the other layout')
    limits={k:dict(selected_updates=60)for k in CORE if k!='fixed10'}
    desc='Six return-clock comparisons share one frozen action motor. The two new layouts were selected before any reset. The schedule exchange applies the other layout’s recorded query intervals for the same instruction while the motor acts on the present view. A marker counts each real paid query.'
    if not swapped:desc='Five policies with frozen weights and thresholds run on both new layouts. All use the same action motor.'
    donors=read(study/'swap_mapping.json') if swapped else {}
    return build_films(study/'native',root/'reader/replication',jobs,treatments,summary['matched_core_starts'],limits,
               dict(names=names,donors=donors,initial=['true_turn',SWAP if swapped else 'fixed10'],headline='Can the same signed policy repeat its advantage on two new layouts?',description=desc),
               by_tag={SWAP:study/'swap'} if swapped else None)
