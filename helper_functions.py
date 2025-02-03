from enum import Enum
from typing import List

import numpy as np
import portion
import torch
from gpyconform import PredictionIntervals
from linear_operator import LinearOperator
from matplotlib import pyplot as plt
from torch import Tensor


class Axis(Enum):
    X = 'x'
    Y = 'y'


class SamplePlacement(Enum):
    Random = 'Scattered'
    Grid = 'Grid'


class Estimator(Enum):
    GPR_CP = 'GPR_CP'
    GPR = 'GPR'
    JK = 'JK'
    JKP = 'JKP'


class KernelType(Enum):
    ComplexRBF = 'ComplexRBF'
    Matern32 = 'Matern32'
    RQ = 'RQ'
    Bessel = 'Bessel'


def prediction_regions_symmetric(L: LinearOperator,
                                 Amult: Tensor,
                                 Bmult: Tensor,
                                 confs: Tensor,
                                 gamma: float,
                                 lb,
                                 rb
                                 ):
    dtype = L.dtype
    Amult = Amult.to(dtype)
    Bmult = Bmult.to(dtype)

    MAX_VAL = 4.7
    MIN_VAL = 2.7

    PIs = torch.zeros(len(confs), 2)
    power = 1 - 1 / gamma
    train_size = Amult.size(0) - 1
    identity = torch.eye(train_size + 1, dtype=dtype)
    inf_ninf_tensor = torch.tensor([float('inf'), float('-inf')])

    A = L._cholesky_solve(Amult, upper=False).squeeze_(-1)
    B = L._cholesky_solve(Bmult, upper=False).squeeze_(-1)

    D = torch.pow(L._cholesky_solve(identity, upper=False).diagonal(dim1=-1, dim2=-2), power)

    A /= D
    B /= D

    # Element-wise modification of A and B
    modifier = ((2 * (B >= 0)) - 1)
    A *= modifier
    B *= modifier

    # Extract the test example and remove it from A and B
    Atest = A[-1].item()
    Btest = B[-1].item()
    A = A[:-1]
    B = B[:-1]

    listLl = []
    listRr = []

    mask_lt = B < Btest
    mask_gt = B > Btest

    if mask_lt.any():
        Axx = A[mask_lt]
        Bxx = B[mask_lt]
        P1xx = - (Axx - Atest) / (Bxx - Btest)
        P2xx = - (Axx + Atest) / (Bxx + Btest)
        listLl.append(torch.clamp(torch.min(P1xx, P2xx), min=MIN_VAL))
        listRr.append(torch.clamp(torch.max(P1xx, P2xx), max=MAX_VAL))

    if (listLl[0] == MIN_VAL).all():
        return PredictionIntervals(confs, torch.tensor([[interval.lower, interval.upper] for interval in lb]))

    elif (listRr[0] == MAX_VAL).all():
        return PredictionIntervals(confs, torch.tensor([[interval.lower, interval.upper] for interval in rb]))

    if mask_gt.any():
        Axx = A[mask_gt]
        Bxx = B[mask_gt]
        P1xx = - (Axx - Atest) / (Bxx - Btest)
        P2xx = - (Axx + Atest) / (Bxx + Btest)
        min_Pxx = torch.clamp(torch.min(P1xx, P2xx), min=MIN_VAL)
        max_Pxx = torch.clamp(torch.max(P1xx, P2xx), max=MAX_VAL)
        listLl.extend([-torch.inf + torch.zeros_like(min_Pxx), max_Pxx])
        listRr.extend([min_Pxx, torch.inf + torch.zeros_like(max_Pxx)])

    if Btest != 0:
        xx = B == Btest
        Axx = A[xx]
        Bxx = B[xx]
        Pxx = - (Axx + Atest) / (2 * Bxx)

        greater = Axx > Atest
        lesser = Axx < Atest
        equal = Axx == Atest

        listLl.extend([Pxx[greater], -torch.inf + torch.zeros_like(Pxx[lesser]),
                       -torch.inf + torch.zeros_like(Pxx[equal])])
        listRr.extend(
            [torch.inf + torch.zeros_like(Pxx[greater]), Pxx[lesser], torch.inf + torch.zeros_like(Pxx[equal])])
    else:
        condition = (B == 0) & (torch.abs(A) >= torch.abs(Atest))
        listLl.append(-torch.inf + torch.zeros_like(A[condition]))
        listRr.append(torch.inf + torch.zeros_like(A[condition]))

    # Concatenate lists of tensors -> Ll and Rr are tensors
    Ll = torch.cat(listLl)
    Rr = torch.cat(listRr)

    P = torch.unique(torch.cat([Ll, Rr, inf_ninf_tensor]), sorted=True)

    Ll.unsqueeze_(1)
    Rr.unsqueeze_(1)

    Llcount = (Ll == P).sum(dim=0)
    Rrcount = (Rr == P).sum(dim=0)

    M = torch.zeros(P.numel(), device=P.device)
    M[0] = 1
    M += Llcount
    M[1:] -= Rrcount[:-1]

    M = M.cumsum(0)
    M /= train_size + 1

    for j in range(len(confs)):
        Mbig = M > 1 - confs[j]
        indices_of_ones = torch.nonzero(Mbig).squeeze_(-1)

        if indices_of_ones.numel() > 0:
            min_index = indices_of_ones.min().item()
            max_index = indices_of_ones.max().item()

            PIs[j, 0] = P[min_index]
            PIs[j, 1] = P[max_index]
        else:
            max_M = M.max()
            max_indices = torch.nonzero(M == max_M).flatten()
            min_index = max_indices.min().item()
            max_index = max_indices.max().item()
            Point = (P[min_index] + P[max_index]) / 2
            PIs[j, 0] = Point
            PIs[j, 1] = Point

    return PredictionIntervals(confs, PIs)


def gen_rl_rb(snr, reverb):
    """
    For tail effect where predictive interval tends to explode.
    This is used to constrain the predictive interval to lie inside the ROI
    Assumed X-axis range is [2.7, 4.7]
    """
    if snr == 5:
        if reverb == 0.3:
            PIs_lb = [portion.closed(2.7, 2.8), portion.closed(2.7, 2.85), portion.closed(2.7, 2.9)]
            PIs_rb = [portion.closed(4.6, 4.7), portion.closed(4.6, 4.7), portion.closed(4.5, 4.7)]
        elif reverb == 0.7:
            PIs_lb = [portion.closed(2.7, 2.9), portion.closed(2.7, 2.95), portion.closed(2.7, 3.0)]
            PIs_rb = [portion.closed(4.5, 4.7), portion.closed(4.45, 4.7), portion.closed(4.4, 4.7)]
    elif snr == 15:
        if reverb == 0.3:
            PIs_lb = [portion.closed(2.7, 2.8), portion.closed(2.7, 2.85), portion.closed(2.7, 2.9)]
            PIs_rb = [portion.closed(4.6, 4.7), portion.closed(4.6, 4.7), portion.closed(4.5, 4.7)]
        elif reverb == 0.7:
            PIs_lb = [portion.closed(2.7, 2.8), portion.closed(2.7, 2.8), portion.closed(2.7, 2.9)]
            PIs_rb = [portion.closed(4.6, 4.7), portion.closed(4.6, 4.7), portion.closed(4.5, 4.7)]
    else:
        raise Exception(f"Unsupported snr: {snr} and reverberation{reverb}")

    return PIs_lb, PIs_rb
