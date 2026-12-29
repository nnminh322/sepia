"""Reference decision functions for the proposal. All inputs to choose() are from current-task validation.
No model training or test-data access here. Supports Python 3.10+ without external packages.
"""
from collections import defaultdict
from math import isfinite, sqrt
from statistics import mean, stdev

def _check(values):
    if not values or any(not isfinite(x) or x < 0 for x in values):
        raise ValueError("Expected nonempty finite nonnegative NLL values.")

def shortlist(ordered_ids, label_cv, k=2):
    """Rank eligible parents by out-of-fold B+L loss on T, with ties broken chronologically."""
    if k<1 or len(set(ordered_ids))!=len(ordered_ids):
        raise ValueError("Invalid k or duplicate candidate.")
    if not ordered_ids: return []
    _check([label_cv[s] for s in ordered_ids])
    return sorted(ordered_ids, key=label_cv.__getitem__)[:k]

def select_source(short_ids, frozen_cv):
    """Score only the shortlisted parents, again on T and without using V."""
    if not short_ids: return None
    _check([frozen_cv[s] for s in short_ids])
    # Pass short_ids in prefix order, not label score order, to break ties by age.
    return min(short_ids,key=frozen_cv.__getitem__)

def grouped(losses, group_ids):
    if not group_ids or len(losses)!=len(group_ids):
        raise ValueError("Each validation example needs a group.")
    _check(losses)
    groups=defaultdict(list)
    for g,v in zip(group_ids,losses):groups[g].append(v)
    return [mean(g) for g in groups.values()]

def margin(x,y):
    if len(x)!=len(y) or len(x)<2:
        raise ValueError("Paired standard errors need at least two groups.")
    diff=[u-v for u,v in zip(x,y)]
    return mean(diff),stdev(diff)/sqrt(len(diff))

def choose(*, frozen, independent, group_ids, residual=None, multiplier=1.0):
    """frozen is the validation loss of the SINGLE frozen route preselected using T only.
    independent and residual give per-example NLL after the SAME q steps on T.
    Rows must be aligned by example ID before calling. Lower NLL is better.
    """
    if not isfinite(multiplier) or multiplier<0: raise ValueError("Invalid threshold.")
    f=grouped(frozen,group_ids); i=grouped(independent,group_ids)
    r=None if residual is None else grouped(residual,group_ids)
    out={'route':'F','groups':len(f)}
    if len(f)<2:
        out['status']='insufficient_groups'
        return out
    out['status']='ok'
    fi=margin(f,i)
    out['F_minus_I']=fi
    if r is not None:
        fr,ir=margin(f,r),margin(i,r)
        out.update(F_minus_R=fr,I_minus_R=ir,G_pilot=min(fr[0],ir[0]))
        if all(m>multiplier*se for m,se in (fr,ir)):
            out['route']='R'
            return out
    if fi[0]>multiplier*fi[1]:
        out['route']='I'
    return out

def audit_final(*, frozen_risks, independent, residual, selected, label, source):
    """Offline only. All scalar risks are evaluated on held-out data after full fits.
    selected is an ACTUAL final risk, not the oracle risk of a route category.
    """
    _check(frozen_risks)
    _check([independent,residual,selected,label,source])
    f=min(frozen_risks)
    if selected < min(f,independent,residual)-1e-9:
        raise ValueError("Selected route missing from oracle candidate set.")
    return dict(U=label-source,delta_F=f-residual,delta_I=independent-residual,
                G=min(f,independent)-residual,regret=selected-min(f,independent,residual))

if __name__=='__main__':
    assert shortlist(['b','a','c'],dict(a=.3,b=.3,c=.5))==['b','a']
    assert select_source([], {}) is None
    assert select_source(['a','b'],dict(a=.2,b=.1))=='b'
    def demo(f,i,r):return choose(frozen=f,independent=i,residual=r,group_ids=['x','y','z'])
    assert demo([.8]*3,[.7]*3,[.4]*3)['route']=='R'
    assert demo([.8]*3,[.5]*3,[.6]*3)['route']=='I'
    assert demo([.5]*3,[.5]*3,[.5]*3)['route']=='F'
    assert demo([.6]*3,[.61]*3,[.2,.7,.8])['route']=='F'
    assert demo([.7]*3,[.6]*3,None)['route']=='I'
    assert grouped([.1,.3,.8],['a','a','b'])==[.2,.8]
    assert choose(frozen=[1.],independent=[.7],group_ids=['one'])['status']=='insufficient_groups'
    q=audit_final(frozen_risks=[.7,.4],independent=.5,residual=.45,selected=.5,label=.7,source=.4)
    assert q['U']>0 and q['G']<0 and abs(q['regret']-.1)<1e-8
    print("Decision rules and offline contrasts passed on synthetic examples.")
