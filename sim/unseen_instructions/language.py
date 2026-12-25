"""Encode previously unregistered natural-language instructions with the original frozen text tower."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPTokenizer,CLIPTextModel


def run(root,cont,local_model=None):
    spec=json.loads((root/'protocol.json').read_text())
    with np.load(cont/'text_clip.npz') as f:
        refs=f['tokens'];masks=f['mask'];sentences=f['sentences'].tolist()
    extra=[r['instruction'] for r in spec['instructions']];words=sentences+extra
    model_id=str(local_model) if local_model else 'openai/clip-vit-base-patch32';cache=str(cont/'hf/hub')
    tokenizer=CLIPTokenizer.from_pretrained(model_id,cache_dir=cache)
    model=CLIPTextModel.from_pretrained(model_id,cache_dir=cache).eval().cuda()
    batch=tokenizer(words,padding='max_length',max_length=77,truncation=True,return_tensors='pt').to('cuda')
    with torch.no_grad():h=model(**batch).last_hidden_state.cpu().numpy().astype(np.float16)
    mask=batch['attention_mask'].cpu().numpy().astype(bool)
    n=len(refs)
    if not np.array_equal(masks,mask[:n]):raise ValueError('Original token masks disagree')
    a=refs[masks].astype('float32');b=h[:n][masks].astype('float32')
    cos=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    parity=dict(known_instructions=n,all_masks_match=True,min_known_token_cosine=float(cos.min()),
            mean_known_token_cosine=float(cos.mean()),known_mae=float(np.abs(a-b).mean()),
            max_known_abs_difference=float(np.abs(a-b).max()),new_instructions=extra)
    if parity['min_known_token_cosine']<.999:raise ValueError('Original text tower failed to reproduce its known features')
    output=root/'new_language.npz';np.savez_compressed(output,tokens=h[n:],mask=mask[n:],sentences=np.array(extra))
    parity['file_sha256']=hashlib.sha256(output.read_bytes()).hexdigest()
    (root/'language_parity.json').write_text(json.dumps(parity,indent=2));print(parity,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('assets',type=Path);p.add_argument('--local-model',type=Path);a=p.parse_args();run(a.root,a.assets,a.local_model)
