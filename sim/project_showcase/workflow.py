"""Draw the online policy as a directed computation graph, with an explicit timing branch."""
import argparse
import base64
from html import escape
from pathlib import Path

from architecture_figure import render_files

INK = "#183c37"
MUTED = "#485f59"
TEAL = "#207668"
RUST = "#aa5135"
LINE = "#617c72"
PAPER = "#fdfcf7"
STUDY = Path("/media/raghav/HardDrive1/ActionTokenisation/fair_motion")


class Drawing:
    def __init__(self, width, height):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img"><title>Online workflow for geometric action tokenization</title>',
                      '<defs>']
        for name, color in [('teal', TEAL), ('rust', RUST), ('line', LINE)]:
            self.parts.append(f'<marker id="{name}" viewBox="0 0 9 8" refX="8.4" refY="4" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0 0 L9 4 L0 8 Z" fill="{color}"/></marker>')
        self.parts.append('</defs>')
        self.box(0,0,width,height,PAPER,"none",0)

    def box(self,x,y,w,h,fill="#fffefa",stroke="#b5c6bb",radius=7):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')

    def text(self,x,y,s,size=16,color=INK,weight=400,align="start"):
        self.parts.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-family="DejaVu Sans, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(s)}</text>')

    def line(self,path,name="line",arrow=True,dash=False):
        colors={"teal":TEAL,"rust":RUST,"line":LINE}
        marker=f' marker-end="url(#{name})"' if arrow else ''
        dotted=' stroke-dasharray="5 5"' if dash else ''
        self.parts.append(f'<path d="{path}" fill="none" stroke="{colors[name]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"{marker}{dotted}/>')

    def image(self,path,x,y,w,h):
        encoded=base64.b64encode(path.read_bytes()).decode()
        self.parts.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid meet" xlink:href="data:image/webp;base64,{encoded}"/>')

    def save(self,path):
        raw=("".join(self.parts)+"</svg>").encode()
        path.write_bytes(raw)
        return raw


def workflow(root):
    d=Drawing(1460,666)
    d.text(34,49,"From observations to the next robot command",32,INK,700)
    d.text(35,78,"Online forward pass  /  measured-motion OpenPI miniature",16,MUTED)
    d.line("M35 97 H1426",arrow=False)
    # The axes of the graph are data dependencies. Labels sit inside nodes or in dedicated channels.
    d.box(34,136,192,200)
    d.text(47,161,"1   Observe",19,INK,700)
    for j,(key,label) in enumerate([("front","Exterior"),("wrist","Wrist")]):
        x=47+84*j
        d.image(root/"media"/f"hero-{key}.webp",x,176,76,76)
        d.text(x,270,label,13,MUTED)
    d.text(47,300,"Hand pose, measured",14)
    d.text(47,320,"motion, finger aperture",14)
    d.box(34,353,192,43,"#edf3e9")
    d.text(48,380,"Task instruction",16)
    d.box(266,153,194,165)
    d.text(280,180,"2   Encode",19,INK,700)
    for k in range(10):
        for j in range(2):
            d.box(281+k*14,195+j*11,10,8,("#9bbfb2","#c7dccf","#60968a")[(k+j)%3],"none",1)
    d.text(280,244,"Camera patch tokens",15)
    d.text(280,267,"read using the goal",15)
    d.text(280,290,"and robot state",15)
    d.line("M226 211 H265","teal")
    d.line("M226 375 H249 V268 H265","teal")
    d.box(498,153,195,165,"#eaf4ed","#639c8a")
    d.text(512,180,"3   Mix in time",19,INK,700)
    for j in range(5):
        d.box(514+j*28,201,20,17,("#cedeD0" if j<4 else TEAL),"none",2)
    d.text(512,245,"Causal attention",15)
    d.text(512,267,"over five observations",15)
    d.text(512,291,"Enriched state  hₜ",16,TEAL,700)
    d.line("M460 231 H497","teal")
    d.box(732,153,215,165,"#eaf4ed","#639c8a")
    d.text(747,180,"4   Measure turn",19,INK,700)
    d.text(747,213,"Three plan-conditioned",15)
    d.text(747,235,"states → two tangents",15)
    d.text(747,264,"Signed change in",15)
    d.text(747,286,"direction + plan age",15)
    d.line("M693 231 H731","teal")
    d.box(734,354,211,43,"#f2f1e8")
    d.text(839,381,"Queued actions + age",15,INK,400,"middle")
    d.line("M839 353 V319","teal")
    d.parts.append('<path d="M976 230 L1052 171 L1128 230 L1052 289 Z" fill="#f7ecd9" stroke="#b48351" stroke-width="1.8"/>')
    d.text(1052,227,"New",16,INK,700,"middle")
    d.text(1052,249,"plan?",16,INK,700,"middle")
    d.line("M947 230 H975","teal")
    d.line("M1128 230 H1157 V164 H1189","rust")
    d.line("M1128 230 H1157 V303 H1189","teal")
    d.text(1147,151,"YES",12,RUST,700)
    d.text(1146,329,"NO",12,TEAL,700)
    d.box(1191,115,225,102,"#f8ebe4","#c79277")
    d.text(1205,141,"5a   Replan",18,RUST,700)
    d.text(1205,168,"Motor reads hₜ + current",14)
    d.text(1205,189,"inputs. Queue 10 actions.",14)
    d.box(1191,261,225,84,"#eaf4ed","#639c8a")
    d.text(1205,288,"5b   Continue",18,TEAL,700)
    d.text(1205,315,"Keep the queued sequence.",14)
    d.line("M1416 166 H1434 V373 H1304 V409","line")
    d.line("M1304 345 V409","teal")
    d.box(1164,411,250,64,"#1c4840","#1c4840")
    d.text(1289,437,"6   Apply next action",17,"#ffffff",700,"middle")
    d.text(1289,459,"One arm + gripper command",14,"#e5eee3",400,"middle")
    d.line("M1164 443 H15 V232 H33","teal")
    d.box(382,426,449,31,PAPER,"none",0)
    d.text(606,447,"Next control tick  ·  observe the physical outcome",15,TEAL,700,"middle")
    d.text(1052,328,"Threshold crossed,",13,MUTED,400,"middle")
    d.text(1052,348,"deadline or empty queue",13,MUTED,400,"middle")
    d.box(34,508,1382,123,"#f1f3eb","#c3ccbf")
    d.text(52,536,"TRAINING SIGNAL",13,TEAL,700)
    d.text(52,566,"Ordered action loss",16,INK,700)
    d.text(52,593,"Supervise the sequence of expert commands.",14,MUTED)
    d.line("M425 563 H486","teal",dash=True)
    d.text(502,566,"Update the motor and representation",16,INK,700)
    d.text(502,593,"Action credit can shape where the learned path turns.",14,MUTED)
    d.line("M967 526 V613",arrow=False)
    d.text(988,551,"Separate outcome-credit experiment",15,INK,700)
    d.text(988,577,"With the motor frozen, compare goal outcomes",14,MUTED)
    d.text(988,598,"after continuing versus requesting a fresh plan.",14,MUTED)
    return d


MOBILE = [
    ("1   Observe","Exterior and wrist images, goal,","hand pose, motion and finger aperture."),
    ("2   Encode","Read camera patches in the context","of the task and measured robot state."),
    ("3   Mix in time","Causal attention over five observations","produces the enriched state hₜ."),
    ("4   Measure the turn","Combine recent states with queued actions.","Read the signed tangent change and plan age."),
]


def mobile():
    d=Drawing(438,905)
    d.text(15,34,"One control tick",25,INK,700)
    for i,(title,a,b) in enumerate(MOBILE):
        y=53+i*114
        d.box(18,y,402,90,"#eaf4ed" if i>1 else "#fffefa")
        d.text(31,y+27,title,18,INK,700)
        d.text(31,y+52,a,15)
        d.text(31,y+73,b,15)
        d.line(f"M219 {y+90} v23","teal")
    d.box(109,509,220,46,"#f7ecd9","#b48351")
    d.text(219,538,"Request a new plan?",17,INK,700,"middle")
    d.line("M173 555 V572 H116 V588","rust")
    d.line("M266 555 V572 H323 V588","teal")
    d.box(14,589,202,92,"#f8ebe4","#c79277")
    d.box(230,589,194,92,"#eaf4ed","#639c8a")
    d.text(26,617,"5a   Yes · Replan",17,RUST,700)
    d.text(26,643,"Predict and queue ten",14)
    d.text(26,664,"ordered actions.",14)
    d.text(242,617,"5b   No · Continue",16,TEAL,700)
    d.text(242,643,"Keep the remaining",14)
    d.text(242,664,"sequence.",14)
    d.line("M116 682 V703 H219 V723","rust")
    d.line("M324 682 V703 H219 V723","teal")
    d.box(33,724,370,84,"#1c4840","#1c4840")
    d.text(218,753,"6   Apply the next command",19,"white",700,"middle")
    d.text(218,780,"One arm + gripper action per control tick.",15,"#e5eee3",400,"middle")
    d.text(18,846,"Repeat from step 1 with the new observation.",15,TEAL,700)
    d.text(18,876,"An empty queue or plan deadline also triggers a replan.",13,MUTED)
    return d


def main(root):
    folder=root/"figures"
    folder.mkdir(parents=True,exist_ok=True)
    workflow(root).save(folder/"workflow.svg")
    render_files(folder/"workflow.svg",1460,666)
    mobile().save(folder/"workflow-mobile.svg")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--project",type=Path,default=STUDY/"project")
    main(parser.parse_args().project)

