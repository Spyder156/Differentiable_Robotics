"""Build the read-only BDDL success check in the otherwise original native server."""
import argparse
from pathlib import Path


def build(source, destination):
    body = source.read_text()
    marker = '    elif m["cmd"] == "fingerprint":\n'
    if body.count(marker) != 1:
        raise ValueError('Unexpected native simulator source')
    terminal = ('    elif m["cmd"] == "attention_terminal":\n'
                '        send(conn, {"success":bool(env.check_success())})\n')
    destination.write_text(body.replace(marker, terminal + marker))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('destination', type=Path)
    args = ap.parse_args()
    build(args.source, args.destination)
