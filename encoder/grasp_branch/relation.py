"""Instruction-selected visual relational features from an RGB-only tracker."""
import re
import numpy as np


def desired_object(instruction):
    words=set(re.findall(r'[a-z]+',instruction.lower()))
    found=[i for i,color in enumerate(('white','red')) if color in words]
    if len(found)!=1:
        raise ValueError(f'Expected exactly one desired mug color in {instruction!r}')
    return found[0]


def relation_features(uv, confidence, hw, instruction):
    target=desired_object(instruction)
    # Canonicalize object order for each goal. Opposite goals use the same pixels
    # and different selected edges in the observed object-to-gripper graph.
    objects=uv[:,[target,1-target]].astype('float32')
    hand=uv[:,2].astype('float32')
    scale=np.array([hw[1]-1,hw[0]-1],dtype='float32')
    relative=(objects-hand[:,None])/scale
    diff=relative[:,0]-relative[:,1]
    pieces=[relative.reshape(len(uv),4),np.linalg.norm(relative,axis=2),diff]
    for lag in (2,5):
        old=np.maximum(0,np.arange(len(uv))-lag)
        hand_motion=(hand-hand[old])/scale
        object_motion=(objects-objects[old])/scale
        residual=object_motion-hand_motion[:,None]
        dot=(object_motion*hand_motion[:,None]).sum(2)
        lengths=np.linalg.norm(object_motion,axis=2)*np.linalg.norm(hand_motion,axis=1)[:,None]
        pieces.extend([residual.reshape(len(uv),4),np.linalg.norm(residual,axis=2),dot/(lengths+1e-5)])
    pieces.append(confidence[:,[target,1-target,2]].astype('float32'))
    return np.concatenate(pieces,axis=1)
