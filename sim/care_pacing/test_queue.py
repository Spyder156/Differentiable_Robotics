"""The hypothetical remaining tape is constructed entirely from already known motor state."""
import numpy as np
from phase import advance
from queue_geometry import queue_at


def main():
    p=np.random.default_rng(17).uniform(-.9,.9,(20,7)).astype('f');p[:,6]=np.where(np.arange(20)%3==0,-1,1)
    for age in range(3,16):
        q,m=queue_at(p,age,age,0,1.,p[age-1]);assert m.sum()==20-age and np.array_equal(q[m],p[age:])
    for phase,pulse,speed in [(3.,3,0.),(4.5,2,.5),(5.5,0,1.),(18.5,2,.5)]:
        prev=p[1].copy();q,m=queue_at(p,7,phase,pulse,speed,prev)
        for row in q[m]:
            d=min(speed if pulse>0 else 1.,len(p)-phase)
            expected,phase=advance(p,phase,d,prev);np.testing.assert_array_equal(row,expected)
            prev=row;pulse-=int(pulse>0)
    print('Normal identity, fractional rotation/translation and pending jaw holds verified')

if __name__=='__main__':main()
