"""Optionally displace a named free object. Nominal cases use ordinary native physics."""
from pathlib import Path

source=Path(__file__).with_name("stress_server.py").read_text()
needle="        if age==22:"
assert source.count(needle)==1
source=source.replace(needle,"        if age==22 and dy is not None:")
exec(compile(source,"fair_motion_displacement","exec"))
