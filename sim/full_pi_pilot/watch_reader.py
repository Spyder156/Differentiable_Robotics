"""Rebuild local evidence only when a full producer-verified set has arrived."""
from pathlib import Path
import json
import time
from score import NATIVE,BASE
from reader import make

def main():
    previous=None
    while True:
        groups=[]
        for mark in (NATIVE/'trials').glob('*/*/verified.json'):
            row=json.loads(mark.read_text())
            if all((mark.parent/(i+'.npz')).exists() for i in row['files']):groups.append(str(mark))
        signature=sorted(groups)
        if signature and signature!=previous:
            make();previous=signature
        if (BASE/'worker/retired.json').exists():return
        time.sleep(18)

if __name__=='__main__':main()
