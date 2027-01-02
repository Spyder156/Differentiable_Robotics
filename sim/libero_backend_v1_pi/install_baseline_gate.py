"""Enforce baseline-only admission inside the existing owned work/transfer lease."""
from pathlib import Path

root=Path("/workspace/libero_backend_v1")
path=root/"code/job.sh"
source=path.read_text()
needle='if [[ "$type" != archive && -e stop_new_work ]]; then exit 75; fi'
gate='''if [[ -e activity/baseline_only && "$type" != archive ]]; then
    case "$type" in
        fit)
            [[ " $* " == *" code/bench/train_entry.py "* && " $* " == *" --mode stock "* ]] || exit 75 ;;
        eval)
            [[ " $* " == *" code/held.py score "* && " $* " == *" --arm native "* ]] || exit 75 ;;
        *) exit 75 ;;
    esac
fi'''
assert source.count(needle)==1
if gate not in source:
    tmp=path.with_suffix(".baseline_only.tmp");tmp.write_text(source.replace(needle,needle+"\n"+gate))
    tmp.chmod(path.stat().st_mode);tmp.replace(path)
