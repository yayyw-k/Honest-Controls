"""Read frozen user-specified analysis policy; independent sign and margin rules."""
import json,math,hashlib
from pathlib import Path
FILE=Path(__file__).resolve().parent/'decision_policy.json'
POLICY=json.loads(FILE.read_text())
POLICY_HASH=hashlib.sha256(FILE.read_bytes()).hexdigest()
assert POLICY['X4']['delta']==0.02 and POLICY['X5']['delta']==0.73
def classify(lo,hi,delta,sensitivity_ok=None):
    lo=float(lo);hi=float(hi);delta=float(delta)
    assert math.isfinite(lo) and math.isfinite(hi) and lo<=hi and delta>0
    inside=bool(lo>-delta and hi<delta)
    sign='positive' if lo>0 else 'negative' if hi<0 else 'not_resolved'
    return dict(ci_low=lo,ci_high=hi,delta=delta,sign=sign,zero_included=lo<=0<=hi,
                interval_inside_margin=inside,small_effect_supported=inside if sensitivity_ok is not False else None,
                sensitivity_confirmed=sensitivity_ok,
                interpretation=('not_assessed_sensitivity_unconfirmed' if sensitivity_ok is False else 'CI_entirely_inside_margin' if inside else 'small_effect_not_established'))
