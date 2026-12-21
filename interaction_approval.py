"""Normalize new-run interaction mode into the existing approval contract."""
from pydantic import ValidationError

from agent_types import RunRequest


def normalize_approval(request):
    request=RunRequest.model_validate(request)
    if request.interaction_mode!='deep' or request.mode=='answer':return request
    policy=request.approval.model_copy(update={
        'plan':'confirm','code':'every_execution',
        'result_review':request.approval.result_review.model_copy(update={'mode':'all','step_ids':()})})
    return request.model_copy(update={'approval':policy})


def matches_recorded_request(recorded, current):
    """Older HTTP rows stored raw deep approval while the signed seed used its normalized form."""
    if recorded == current:
        return True
    if (not isinstance(recorded, dict) or recorded.get('interaction_mode') != 'deep'
            or recorded.get('mode') == 'answer'):
        return False
    try:
        approval = normalize_approval(recorded).approval.model_dump(mode='json')
    except ValidationError:
        return False
    return {**recorded, 'approval': approval} == current
