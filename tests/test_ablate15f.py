from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch
from scripts.ablate15f import ROOT, MODES, configure, Ordinary
from src.learning.data.input_validation import FrozenContract
from src.learning.models.dhstgn import DHSTGN
from src.learning.training.inputs import DESIGN, TRAIN
from src.learning.losses.multitask_loss import MultitaskLoss, ObjectiveSettings
from src.learning.losses.hierarchical_consistency import DelayMoments


@pytest.mark.parametrize("variant,count",list(zip(MODES,[2111239,1876263,1999011,2171943,2171943])))
def test_switches(variant,count):
    model = DHSTGN(FrozenContract.read(ROOT),DESIGN)
    heads = list(map(id,model.heads.parameters()))
    assert configure(model,variant)==count
    assert heads==list(map(id,model.heads.parameters()))
    assert all(p.requires_grad for p in model.queries.parameters())
    if variant=='A1':
        for name,p in model.named_parameters():
            if any(k in name for k in ['edge_values','edge_scores','edge_projections']):
                assert not p.requires_grad and not p.any()
    if variant=='A3':
        layers = [m for m in model.modules() if isinstance(m,Ordinary)]
        assert len(layers)==6 and all(not hasattr(m,'gate') for m in layers)
    if variant=='A8':
        assert not any(p.requires_grad for p in model.encoder.hierarchy.parameters())
        assert model.encoder._forward_pre_hooks
    cfg = replace(ObjectiveSettings.from_config(DESIGN,TRAIN),hierarchy_mode=MODES[variant])
    assert cfg.coefficients(8)['hierarchy']==(0 if variant=='A9' else .1)
    if variant=='A10':
        def moment(m,v):
            return DelayMoments(torch.tensor([m],dtype=torch.float64),torch.tensor([v],dtype=torch.float64))
        for var in [1.,100.]:
            terms = MultitaskLoss.hierarchy_terms(SimpleNamespace(settings=cfg),moment(5,var),moment(2,4))
            assert terms.combined(cfg.variance_coefficient).item()==2.5
