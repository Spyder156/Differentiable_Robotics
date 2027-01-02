"""Independently query absence after the lifecycle guard and compute the quoted GPU cost."""
import datetime,json,time
from pathlib import Path
import worker
from score import DEFAULT,sha,save
def main():
    r=DEFAULT/'worker'
    while not (r/'retired.json').exists():time.sleep(45)
    closed=json.loads((r/'retired.json').read_text());created=json.loads((r/'receipt.json').read_text())
    exact=worker.base.graphql('{pod(input:{podId:'+json.dumps(created['id'])+'}){id name}}')['pod']
    owned=worker.base.named()
    assert exact is None and owned is None and closed['id']==created['id'] and closed['verified_absent']
    hours=(datetime.datetime.fromisoformat(closed['utc'])-datetime.datetime.fromisoformat(created['utc'])).total_seconds()/3600
    quote=created['secure_quote']
    save(r/'billing_estimate.json',dict(id=created['id'],created=created['utc'],terminated=closed['utc'],independent_checked_utc=worker.base.utc(),provider_id_absent=True,provider_name_absent=True,
        elapsed_hours=hours,secure_gpu_quote_usd_per_hour=quote,estimated_gpu_usd=quote*hours,invoice_obtained=False,retirement_receipt_sha256=sha(r/'retired.json'),scope='Estimate from the secure GPU quote and actual allocation lifetime. Separate storage charges and the provider invoice are unavailable here.'))
if __name__=='__main__':main()
