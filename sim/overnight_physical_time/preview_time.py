"""Publish a portable camera and geometry reader as soon as its real feature archive is available."""
import shutil,sys
from pathlib import Path
def main(root):
    dst=root/'reader';assert (dst/'geometry.js').stat().st_size>100000
    for src in ('reader.js','architecture.svg'):shutil.copyfile(root/'code'/src,dst/src)
    html=(root/'code/reader.html').read_text()
    html=html.replace('<script src="replays.js"></script><script src="results.js"></script>','').replace('<title>Where does a visual action trajectory turn?</title>','<title>Matched native camera and geometry atlas</title>')
    (dst/'geometry.html').write_text(html)
if __name__=='__main__':main(Path(sys.argv[1]))
