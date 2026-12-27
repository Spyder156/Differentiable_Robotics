"""Accessible inline projection and exact cut probability for one source window."""
import math

def figure(example):
    colors={'white':'#286589','original':'#27754b','permuted':'#ae622e'}
    dots=[]
    for k in colors:
        points=example['charts'][k]['xyz']
        dots.append([(x-.5*z,y+.25*z) for x,y,z in points])
    flat=[p for xy in dots for p in xy];minx=min(x for x,y in flat);maxx=max(x for x,y in flat);miny=min(y for x,y in flat);maxy=max(y for x,y in flat)
    scale=min(240/max(maxx-minx,1e-9),155/max(maxy-miny,1e-9))
    parts=['<svg viewBox="0 0 960 340" role="img" aria-label="The same recorded embedding path and nine candidate cuts under three metrics">']
    for n,((k,color),points) in enumerate(zip(colors.items(),dots)):
        left=320*n
        pts=[(left+45+(x-minx)*scale,170-(y-miny)*scale) for x,y in points]
        parts.append(f'<text x="{left+15}" y="20" fill="{color}" font-weight="700">{k.capitalize()} scale</text>')
        parts.append('<polyline fill="none" stroke="'+color+'" stroke-width="2" points="'+' '.join(f'{x:.1f},{y:.1f}' for x,y in pts)+'"/>')
        for i,(x,y) in enumerate(pts):
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{4 if i in [0,19] else 2}" fill="{color}"><title>Control offset {i}</title></circle>')
        p=example['charts'][k]['prior'];post=example['charts'][k]['posterior']
        parts.append(f'<text x="{left+15}" y="202" font-size="13">Probability of a new action plan</text>')
        for j,(v,w) in enumerate(zip(p,post)):
            x=left+24+j*30
            parts.append(f'<rect x="{x}" y="{300-v*86}" width="9" height="{v*86}" fill="{color}"><title>Phase {j+6}, prior {v:.4f}</title></rect><rect x="{x+10}" y="{300-w*86}" width="9" height="{w*86}" fill="#242e29"><title>Phase {j+6}, after action cost {w:.4f}</title></rect><text x="{x}" y="321" font-size="11">{j+6}</text>')
    return ''.join(parts)+'</svg>'
