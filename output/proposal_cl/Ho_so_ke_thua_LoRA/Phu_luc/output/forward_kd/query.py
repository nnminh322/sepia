"""Compute the marginal reduction in probe CE for a single SGD distillation step.
student(p, x) and teacher(delta, x) return logits [n, classes].
For sequence models, first index the positions to score, excluding padding.
The teacher is a functional copy of the base plus independent perturbations.
"""
import torch
from torch.nn import functional as F


def virtual_loss(student, teacher, params, delta, fit, probe, lr, kd_weight=1.,
                 differentiable=True):
    x, y=fit
    xb, yb=probe
    s=student(params,x)
    p=teacher(delta,x).softmax(-1)
    # The teacher and student parameter tensors are disjoint. The student
    # gradient of soft CE equals that of KL(teacher || student).
    objective=F.cross_entropy(s,y)+kd_weight*F.cross_entropy(s,p)
    grads=torch.autograd.grad(objective,params,create_graph=differentiable)
    fast=tuple(v-lr*g for v,g in zip(params,grads))
    return F.cross_entropy(student(fast,xb),yb)


def make_query(student, teacher, params, shapes, fit, probe, lr, kd_weight=1.):
    # Each zero is an additive perturbation of a frozen effective matrix W.
    # Never use two zero LoRA factors: their first derivative would vanish.
    zero=tuple(params[0].new_zeros(shape,requires_grad=True) for shape in shapes)
    objective=virtual_loss(student,teacher,params,zero,fit,probe,lr,kd_weight)
    return tuple(g.detach() for g in torch.autograd.grad(-objective,zero))


@torch.no_grad()
def score(query,adapter):
    # Each triple is (B,A,scaling) with effective update scaling * B @ A.
    # Avoid forming any dense donor matrix. For large models stream by layer.
    if len(query)!=len(adapter):
        raise ValueError('mismatched LoRA sites')
    return float(sum(scale*((h @ a.T)*b).sum()
                     for h,(b,a,scale) in zip(query,adapter)))
