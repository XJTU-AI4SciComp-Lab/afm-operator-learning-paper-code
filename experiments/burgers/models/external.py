"""Load selected definitions from immutable upstream snapshots.

Imports used only by upstream training/data utilities are deliberately excluded.
No global sys.modules aliases or external repository paths are installed.
"""
from __future__ import annotations

import ast
import io
import math
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..sources import basis_bytes, verified_bytes


def definitions(relative, names=None, extra=None, transform=None):
    """Use selected definitions only. The exact bytes are pinned in sources.json."""
    tree = ast.parse(verified_bytes(relative), filename=relative)
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.Assign))
                 and (names is None or getattr(node, "name", None) in names)]
    if transform is not None:
        transform(tree)
        ast.fix_missing_locations(tree)
    namespace = dict(__name__="burgers_" + Path(relative).stem, torch=torch,
                     np=np, nn=nn, F=F, math=math, OrderedDict=OrderedDict)
    namespace.update(extra or {})
    exec(compile(tree, relative, "exec"), namespace)
    return SimpleNamespace(**namespace)


class PointGraph:
    """Only the ndata interface consumed by upstream GNOT's forward."""
    def __init__(self, coordinates):
        self.ndata = {"x": coordinates}


class PointGraphBatch:
    def __init__(self, coordinates):
        self.graphs = [PointGraph(x) for x in coordinates]

    def batch_num_nodes(self):
        return [g.ndata["x"].shape[0] for g in self.graphs]


def gnot_module():
    from einops import rearrange, repeat
    mlp = definitions("gnot/mlp.py")
    container = definitions("gnot/utils.py", {"MultipleTensors"})
    return definitions("gnot/mmgpt.py", extra=dict(
        rearrange=rearrange, repeat=repeat, MLP=mlp.MLP,
        MultipleTensors=container.MultipleTensors,
        dgl=SimpleNamespace(unbatch=lambda batch: batch.graphs),
        pad_sequence=torch.nn.utils.rnn.pad_sequence,
        GELU=nn.GELU, ReLU=nn.ReLU, Tanh=nn.Tanh, Sigmoid=nn.Sigmoid))


def hpm_module():
    from einops import rearrange
    embedding = definitions("hpm/Embedding.py", {"timestep_embedding"})
    return definitions("hpm/HPM_Irregular_Mesh.py", extra=dict(
        rearrange=rearrange, trunc_normal_=nn.init.trunc_normal_,
        timestep_embedding=embedding.timestep_embedding))


def fixed_hpm_basis():
    """Use the exact audited upstream-generated basis across all runs/restarts."""
    raw = basis_bytes()
    basis = np.load(io.BytesIO(raw), allow_pickle=False)
    if basis.shape != (256, 32) or basis.dtype != np.float32 or not np.isfinite(basis).all():
        raise RuntimeError("Frozen HPM basis shape/dtype/finiteness check failed")
    return basis


def linearno_module():
    from einops import rearrange
    embedding = definitions("linearno/Embedding.py", {"timestep_embedding"})
    return definitions("linearno/LinearAttnNeuralOperator.py", extra=dict(
        rearrange=rearrange, timestep_embedding=embedding.timestep_embedding,
        trunc_normal_=nn.init.trunc_normal_))


def mwt_module():
    from functools import partial
    from typing import List, Tuple
    from scipy.special import eval_legendre
    from sympy import Poly, legendre, Symbol, chebyshevt

    filters = definitions("mwt/utils.py", {"legendreDer", "phi_", "get_phi_psi", "get_filter"},
                          dict(partial=partial, eval_legendre=eval_legendre, Poly=Poly, legendre=legendre,
                               Symbol=Symbol, chebyshevt=chebyshevt))
    return definitions("mwt/models.py", {"compl_mul1d", "sparseKernelFT1d", "MWT_CZ1d", "MWT1d"},
                       dict(get_filter=filters.get_filter, Tensor=torch.Tensor, List=List, Tuple=Tuple))


def _adapt_amfno(tree):
    """Restore the missing 1-D output head and place frequencies on the model device."""
    model = next(node for node in tree.body if node.name == "FNO1dMLP")
    init = next(method for method in model.body if method.name == "__init__")
    revised = []
    for node in init.body:
        target = node.targets[0] if isinstance(node, ast.Assign) else None
        field = getattr(target, "attr", None)
        if field == "n1":
            revised.extend(ast.parse("self.q = MLP1d(self.width, output_dim, self.width * 4)").body)
        if field == "Tx":
            # Skip the temporary zeros and register the computed tensor before .cuda().
            if getattr(node.value.func, "attr", None) == "cuda":
                register = ast.parse("self.register_buffer('Tx', None)").body[0]
                register.value.args[1] = node.value.func.value
                revised.append(register)
        else:
            revised.append(node)
    init.body = revised


def amfno_module():
    return definitions("amfno/AM_FNO.py", {"MLP1d", "SpectralConv1dMLP", "FNO1dMLP"},
                       transform=_adapt_amfno)
