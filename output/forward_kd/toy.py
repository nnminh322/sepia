"""Positive control. Two students with equal predictions but orthogonal updates.
Teacher 1 knows only feature 1, teacher 2 knows only feature 2.
"""
import torch
from torch.nn import functional as F
from query import make_query, score, virtual_loss

eye=torch.eye(2,dtype=torch.float64)
x=torch.cat([eye,-eye])
y=torch.tensor([1,1,0,0])
fit=(x,y)
probe=(1.5*x,y)
bank=[[(torch.tensor([[2.]],dtype=x.dtype),v.view(1,-1),1.)] for v in eye]


def logits(w,inputs):
    z=inputs@w.flatten()
    return torch.stack([torch.zeros_like(z),z],1)


def teacher(delta,inputs):
    return logits(delta[0],inputs)


def check():
    direct=[float(F.cross_entropy(logits(b@a,x),y)) for [(b,a,_)] in bank]
    assert abs(direct[0]-direct[1])<1.e-10
    for i,v in enumerate(eye):
        def student(params,inputs):
            return logits(params[0]*v,inputs)
        p=(torch.zeros(1,dtype=x.dtype,requires_grad=True),)
        q=make_query(student,teacher,p,[(1,2)],fit,probe,lr=.5)
        ranking=[score(q,adapter) for adapter in bank]
        losses=[float(virtual_loss(student,teacher,p,[b@a],fit,probe,.5,1.,False).detach())
                for [(b,a,_)] in bank]
        assert ranking[i]>ranking[1-i] and losses[i]<losses[1-i]
        print('student',i,'scores',ranking,'probe CE',losses)


if __name__=='__main__':
    check()
