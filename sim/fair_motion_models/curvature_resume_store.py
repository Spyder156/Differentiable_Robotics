"""Keep every signed older snapshot immutable when replaying a partially completed independent seed."""
import hashlib,json
import storage
from resume_control import preload


class ResumeStore(storage.Artifacts):
    def __init__(self,old):
        super().__init__();self.old=old;preload(self,old)
    def put(self,key,data):
        if hasattr(self,'old') and key in self.old['hashes']:
            if isinstance(data,dict):
                # The rerun records new wall time and acquisition provenance separately, while the earlier verified reading stays immutable.
                return super().put('replay/'+key,data)
            sha=hashlib.sha256(data).hexdigest()
            if key.endswith('.pt') and key in self.hashes:
                super().put('replay/'+key,data);super().put('replay/'+key+'.comparison.json',dict(original=self.old['hashes'][key],replayed=sha,same=sha==self.old['hashes'][key]));return sha
        return super().put(key,data)
