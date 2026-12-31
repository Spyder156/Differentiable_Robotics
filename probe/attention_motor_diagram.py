"""Plain SVG of the two actual locations where the experiments inject temporal information."""
from html import escape


def diagram(internal):
    visual=('5 paired views','measured q, prior command') if internal else ('3 paired views','8 camera regions per time')
    flow=('Noisy action suffix','10 ordered latent slots') if internal else ('Released π0.5 proposal','10 ordered arm/gripper slots')
    final=('OpenPI action expert','2 original blocks → velocity') if internal else ('Residual action write','10 revised native controls')
    caption=('The history message is inserted before the action expert on every velocity evaluation. Four Euler steps produce the final plan.'
             if internal else 'The released motor proposes the full plan. A separate current-state token supplies measured pose, fingers and their displacement to the action attention. The second pass reuses the first-pass cache.')
    nodes=[(15,27,208,48,*visual),(15,100,208,48,'Known instruction','available before acting'),
           (260,42,214,85,'Observed state path','signed change of tangent' if internal else 'causal temporal attention'),
           (260,167,214,54,*flow),(518,91,210,70,'Recurrent attention','1 or 2 iterations'),
           (768,91,218,70,*final)]
    svg='<svg viewBox="0 0 1000 244" style="width:100%;height:auto" role="img" aria-label="'+escape(caption)+'"><defs><marker id="arr" markerWidth="9" markerHeight="9" refX="7" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7" fill="none" stroke="#397471" stroke-width="1.4"/></marker></defs>'
    for d in ('M223 51 H241 L258 67','M223 125 H238 L258 106','M474 82 H491 L515 105','M474 194 H492 L515 153','M728 125 H765'):
        svg+=f'<path d="{d}" fill="none" stroke="#397471" stroke-width="2.4" marker-end="url(#arr)"/>'
    for j,(x,y,w,h,title,detail) in enumerate(nodes):
        fill='#eef3ed' if j in (2,4,5) else '#f6f3e9';cx=x+w/2
        svg+=f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}" stroke="#76a09b"/><text x="{cx}" y="{y+h/2-3}" text-anchor="middle" font-family="sans-serif" font-weight="bold" font-size="16" fill="#1a3839">{escape(title)}</text><text x="{cx}" y="{y+h/2+16}" text-anchor="middle" font-family="sans-serif" font-size="13" fill="#3d5c5e">{escape(detail)}</text>'
    return '<figure style="margin:18px 0">'+svg+'</svg><figcaption style="font-size:.91em;color:#4b6264">'+caption+'</figcaption></figure>'
