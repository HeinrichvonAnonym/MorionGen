"""Post-bugfix Zero-tuning Regression Re-verification; not a second blind test."""
from ..protocol_d_v2_phase1 import ROOT,OUT,HISTORY,R3,read,asset,write_new,verify_asset
from ..core.kx1_freeze import HELDOUT

ACTORS=tuple('han/'+s for s in ('s003','s005','s007'))+tuple(sorted(HELDOUT))
DEV_RUN=OUT/'phase1_JlUWVZtJ'
LEGACY_A=HISTORY/'20261130_kx2a_k_heldout_blind'
LEGACY_B=HISTORY/'20261130_kx2b_han_kxtest_blind'
LABEL='Post-bugfix Zero-tuning Regression Re-verification'
