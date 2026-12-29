"""Use the same signed-turn and direct readers with the learned token's own real returns."""
import sys
from pathlib import Path
import gate

if __name__=="__main__":
    gate.FAMILIES={"learned_option":("early_active","late_active")}
    gate.KINDS=("signed","direct","age")
    gate.fit(Path(sys.argv[1]))
