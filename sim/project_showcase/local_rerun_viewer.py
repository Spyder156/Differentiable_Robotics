"""Copy the web player bundled in the installed Rerun SDK for same-origin playback."""
import argparse
from pathlib import Path
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request

import rerun as rr


def build(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    address = f"http://127.0.0.1:{port}"
    command = [shutil.which("rerun"), "--serve-web", "--bind", "127.0.0.1",
               "--web-viewer-port", str(port), "http://127.0.0.1/example.rrd"]
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
        try:
            for _ in range(60):
                try:
                    urllib.request.urlopen(address + "/", timeout=1).close()
                    break
                except urllib.error.URLError:
                    if server.poll() is not None:
                        raise RuntimeError("Installed SDK could not serve its embedded player")
                    time.sleep(.1)
            for file in ("re_viewer_bg.wasm", "re_viewer.js"):
                target = directory / file
                partial = target.with_suffix(target.suffix + ".partial")
                with urllib.request.urlopen(address + "/" + file) as response, partial.open("wb") as out:
                    shutil.copyfileobj(response, out)
                    assert partial.stat().st_size == int(response.headers["rerun-final-length"])
                partial.replace(target)
        finally:
            server.terminate()
    shutil.copyfile(Path(__file__).with_name("rrd_viewer.html"), directory / "index.html")
    shutil.copyfile("/usr/share/common-licenses/Apache-2.0", directory / "LICENSE-APACHE.txt")
    (directory / "NOTICE.txt").write_text(
        f"Rerun web viewer {rr.__version__}\nCopyright Rerun contributors.\n"
        "https://github.com/rerun-io/rerun\nRerun is dual licensed under MIT or Apache-2.0. "
        "The installed SDK supplied the unmodified WebAssembly and JavaScript distributions.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    build(parser.parse_args().project / "recordings/viewer")
