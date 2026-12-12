"""Regression test for pv3.repair.delivered: a correctly delivered annotated finding must not be erased
by padding columns or by extra unmatched / wrong cycles mapped to the same annotated slot."""
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from layout import locate as _loc  # noqa: E402
from pv3 import repair as R   # noqa: E402


def fake_data(G=4):
    d = types.SimpleNamespace()
    d.gt_s = torch.tensor([[0.0, 2.0, 4.0, -1.0]])
    d.gt_e = torch.tensor([[2.0, 4.0, 6.0, -1.0]])
    d.gt_m = torch.tensor([[True, True, True, False]])
    d.find = torch.tensor([[1, 2, 0, -100]])
    d.find_valid = torch.tensor([[True, True, True, False]])
    return d


def logits_for(labels, n_cls=3):
    return torch.nn.functional.one_hot(torch.tensor([labels]), n_cls).float() * 5.0


def test_perfect_cycles_with_padding_give_full_share():
    d = fake_data()
    idx = torch.tensor([0])
    s = torch.tensor([[0.0, 2.0, 4.0, -1.0, -1.0, -1.0]])
    e = torch.tensor([[2.0, 4.0, 6.0, -1.0, -1.0, -1.0]])
    m = torch.tensor([[True, True, True, False, False, False]])
    f = logits_for([1, 2, 0, 0, 0, 0])
    share, has = R.delivered(d, idx, f, s, e, m)
    assert has.item()
    assert abs(share.item() - 1.0) < 1e-6, share


def test_extra_wrong_overlapping_cycle_does_not_erase_a_hit():
    d = fake_data()
    idx = torch.tensor([0])
    # cycle 0 hits annotated cycle 0 with the right label; cycle 3 also matches annotated cycle 0 (IoU 0.8) but is wrong
    s = torch.tensor([[0.0, 2.0, 4.0, 0.1]])
    e = torch.tensor([[2.0, 4.0, 6.0, 2.0]])
    m = torch.tensor([[True, True, True, True]])
    f = logits_for([1, 2, 0, 2])
    share, _ = R.delivered(d, idx, f, s, e, m)
    assert abs(share.item() - 1.0) < 1e-6, share


def test_no_match_gives_zero():
    d = fake_data()
    idx = torch.tensor([0])
    s = torch.tensor([[0.5, -1.0]]); e = torch.tensor([[0.9, -1.0]]); m = torch.tensor([[True, False]])
    share, _ = R.delivered(d, idx, logits_for([1, 0]), s, e, m)
    assert share.item() == 0.0
