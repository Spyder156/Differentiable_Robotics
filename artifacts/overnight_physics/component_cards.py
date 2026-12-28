"""Component evidence, read directly from each archived experiment's own score file."""
import json

def cards(root):
    result=[]
    camera=root/'camera/analysis.json'
    if camera.exists():
        data=json.loads(camera.read_text())
        servo=data.get('native_servo',{}).get('rows',{})
        if all(k in servo for k in ('original','hold','displacement')):
            v=lambda k:servo[k]['mean'][0]
            result.append(dict(name='Mixed · closed-loop visual control',color='mixed',
                text=f"Across {servo['original']['observations']} reachable camera targets, ending hand-and-jaw error averaged {v('hold'):.1f} mm holding still, {v('original'):.1f} mm using original INERTIA and {v('displacement'):.1f} mm using the new finite-displacement version. These are physical reaching targets.",href='../camera/index.html'))
        movement=data.get('fresh_material_attribution',{}).get('all',{}).get('rows',{})
        if all(k in movement for k in ('frozen_measured','measured_transport')):
            a,b=[movement[k] for k in ('frozen_measured','measured_transport')]
            result.append(dict(name='Verified · supervision for surface motion',color='positive',
                text=f"With identical supervision from material motion, updating the camera's last block reduced moving-surface error from {a['mean'][0]:.2f} to {b['mean'][0]:.2f} pixels on {a['observations']} fresh recordings from {a['groups']} instructions. Static regions and motor control have separate scores in the camera study.",href='../camera/index.html'))
    rev=root/'actor/revision/scores.json'
    if rev.exists():
        d=json.loads(rev.read_text())
        r=d['score']['all']['rates']
        if all(k in r for k in ('bidi_revised','bidi_prefix_only','causal_revised','causal_prefix_only')):
            a,b,c,e=[r[k] for k in ('bidi_revised','bidi_prefix_only','causal_revised','causal_prefix_only')]
            status='Complete' if d['complete'] else 'Partial'
            result.append(dict(name=status+' · attention across observed time',color='mixed',
                text=f"Allowing previous frames to acquire a new interpretation as later evidence arrived produced {a['successes']}/{a['trials']} solves. Preserving each frame's original interpretation produced {b['successes']}/{b['trials']} with the same trained weights. The causal control scored {c['successes']}/{c['trials']} and {e['successes']}/{e['trials']}.",href='../actor/site/index.html'))
    prec=root/'actor/contrast/paired_camera/precision/summary.json'
    if prec.exists():
        r=json.loads(prec.read_text())['all_cases']
        num=lambda k:r[k]['fp32_storage']['median_turn']
        result.append(dict(name='Verified · the units of a visual turn matter',color='mixed',
            text=f"On the same eight recorded action tapes, the median angle between adjacent visual displacements in original camera coordinates measured {num('fp32_raw'):.1f}° for DINO and {num('fp32_v1c'):.1f}° for INERTIA in FP32. Running INERTIA in BF16 moved the angle to {num('bf16_v1c'):.1f}°. The actor's standardized coordinates and the learned mixer's coordinates have their own geometry.",href='../actor/contrast/site/index.html'))
    for panel,label in [('newlayout','familiar instructions in new layouts'),('newtask','unseen instructions')]:
        source=root/'evidence/sensory_split'/(panel+'.json')
        if source.exists():
            d=json.loads(source.read_text());e=d['methods']['prefix_all']['all'];n=d['eligible']
            result.append(dict(name='Verified · distinguishing a held object on '+label,color='positive',
                text=f"Among {n} matched pairs where physical acquisition differed under the same action tape, the trained reader ranked the successful grasp higher {100*e['natural']['first']:.1f}% of the time. Giving it the identical nominal robot-state history on both sides yielded {100*e['vision_with_nominal_robot']['first']:.1f}%. This measures recognition under acquisition supervision. Native retries separately test whether acting on that evidence helps.",href='../evidence/sensory_split/'+panel+'.json'))
    return result
