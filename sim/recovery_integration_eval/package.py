"""Produce an offline reader ZIP atomically on the study HDD and register its content."""
import argparse
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
from common import digest,save


def build(root):
    reader=root/'reader';dest=root/'recovery-study.zip';temp=root/'recovery-study.partial'
    foundation_released=(root/'analysis/public_foundation_release.json').is_file()
    paths=sorted(p for p in reader.rglob('*') if p.is_file() and not p.name.endswith(('.partial','.part'))
                 and (p.relative_to(reader).parts[0]!='foundation-recovery' or foundation_released))
    assert reader/'index.html' in paths and len(paths)>500
    with ZipFile(temp,'w',compression=ZIP_DEFLATED,compresslevel=5) as pack:
        for p in paths:
            name=p.relative_to(reader)
            assert not p.is_symlink(),name
            pack.write(p,str(name),compress_type=ZIP_STORED if p.suffix.lower() in ('.webp','.jpg','.png','.pdf') else ZIP_DEFLATED)
    with ZipFile(temp) as z:
        assert len(z.namelist())==len(paths) and z.testzip() is None
    temp.replace(dest)
    result=dict(path=str(dest),files=len(paths),bytes=dest.stat().st_size,sha256=digest(dest))
    save(root/'package.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();print(build(a.root))
