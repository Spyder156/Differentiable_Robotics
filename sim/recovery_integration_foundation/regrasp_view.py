"""Display two observed grasp sequences with timestamped exterior and wrist photographs."""
import json
import shutil
import sys
from pathlib import Path
from html import escape

import numpy as np
from PIL import Image
from paired_film import render_film


def render(root):
    output = root / "reader/regrasp"
    output.mkdir(exist_ok=True, parents=True)
    source = root / "foundation/spontaneous_regrasp.json"
    shutil.copy2(source, output / "cases.json")
    scores = json.loads(source.read_text())
    rows = scores["rows"]
    examples = [("pi", "10_3_i16_slip", "Released π0.5 after an imposed slip"),
                ("integrated", "object_6_i30_slip", "Our compact actor with learned recovery after an imposed slip")]
    sections = []
    for arm, case, title in examples:
        rec = next(r for r in rows if r["id"] == case and r["arm"] == arm)
        path = root / "native/intent/test/signed" / (case + ".npz")
        if arm == "pi":
            path = root / "foundation/results" / (case + "_carry10.npz")
        with np.load(path) as trajectory:
            instruction = str(trajectory["instruction"])
            frames = trajectory["frames"]
            cards = []
            labels = ("First grasp", "Object released", "Object grasped again", "Held above 25 mm")
            for (name, tick), label in zip(rec["event"].items(), labels):
                i = int(np.abs(frames - tick).argmin())
                filename = arm + "-" + name + ".png"
                strip = np.concatenate([trajectory[k][i] for k in ("rgb", "wrist")], axis=1)
                Image.fromarray(strip).save(output / filename)
                cards.append(f'<figure><img src="{filename}" alt="Exterior and wrist cameras at tick {frames[i]}"><figcaption><strong>{label}</strong><br>Event {tick} · image {frames[i]}</figcaption></figure>')
        outcomes = [r for r in rows if r["id"] == case]
        names = {"pi": "π0.5", "act": "Ordinary ACT", "integrated": "Our integrated policy"}
        line = " · ".join(f'{names[r["arm"]]} {"finished" if r["success"] else "missed"}' for r in outcomes)
        video = case + '.mp4'
        render_film(root, case, output / video)
        sections.append(f'<section><h2>{title}</h2><p><b>Task</b>　{escape(instruction)}</p><div class="grid">{"".join(cards)}</div><p>{line}.</p><video controls preload="metadata" playsinline style="width:100%;max-width:780px" src="{video}" aria-label="Synchronized video of all three policies"></video><p>All three rollouts start together. Playback advances 40 simulator ticks per second. Each controller holds its final frame when its episode ends.</p></section>')
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Who regrasped?</title><style>
    *{box-sizing:border-box}body{max-width:1150px;margin:40px auto;padding:0 24px;color:#182b37;font:16px/1.55 system-ui,sans-serif;background:#f7f9f8}main{background:white;border:1px solid #d3dfda;border-radius:12px;padding:clamp(20px,4vw,48px)}h1,h2{line-height:1.2}h1{font-size:clamp(30px,4vw,49px);margin:.4em 0}h2{font-size:24px}a{color:#00665a}section{border-top:1px solid #cddbd5;margin-top:28px;padding-top:10px}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}figure{margin:0}img{width:100%;image-rendering:pixelated;background:#ddd}figcaption{font-size:13px}table{border-collapse:collapse;width:min(680px,100%)}th,td{text-align:left;padding:8px;border-bottom:1px solid #dae4df}@media(max-width:700px){.grid{grid-template-columns:1fr 1fr}}</style>
    <main><a href="../index.html">← Interactive study</a><h1>Who regrasped the object?</h1><p>We replayed all 90 matched starts for three controllers and searched the applied commands and measured object contacts for the same sequence. The released policy had no external retry command.</p>
    <table><thead><tr><th>Controller</th><th>Held then released</th><th>Also regrasped and lifted</th><th>Also finished the task</th></tr></thead><tbody>"""
    for arm, name in (("pi", "Released π0.5"), ("act", "Ordinary miniature ACT"), ("integrated", "ACT with learned recovery and timing")):
        c = scores["counts"][arm]
        html += f'<tr><td>{name}</td><td>{c["held_then_released"]} / {c["n"]}</td><td>{c["event"]}</td><td>{c["event_with_goal"]}</td></tr>'
    html += "</tbody></table><p>The sequence requires a bilateral grasp lasting three ticks, at least five ticks without a grasp, reopening and closing the fingers, and a second bilateral grasp lasting three ticks during which the object rises over 25 mm from its initial height. It can include deliberate placement and pickup. The simulator measures what happened. It does not label the policy’s intent.</p><p>Each image pairs the exterior camera on the left with the wrist camera on the right. Each caption gives the measured event tick and the closest stored camera tick.</p>"
    (output / "index.html").write_text(html + "".join(sections) + '<p><a href="cases.json">All 270 sequences, ticks and terminal outcomes</a></p></main></html>\n')


if __name__ == "__main__":
    render(Path(sys.argv[1]))
