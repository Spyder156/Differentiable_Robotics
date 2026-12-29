"""Use the project's existing GraphQL lifecycle and shared ledger for this named worker only."""
import importlib.util
import sys


if __name__=="__main__":
    op=sys.argv[1]
    if op not in {"create","address","retire"}:raise ValueError(op)
    sys.argv=[__file__,op,"policy"]
    spec=importlib.util.spec_from_file_location("project_worker","artifacts/dec28/workers.py")
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    worker.folder=worker.old.ROOT/"recovery_integration/model/worker"
    worker.folder.mkdir(parents=True,exist_ok=True)
    worker.receipt=worker.folder/"native_worker.json"
    worker.name="aktok-recovery-integration-motor"
    {"create":worker.create,"address":worker.addr,"retire":worker.retire}[op]()
