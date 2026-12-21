"""Native model input checks. No application Query budget or text rewriting."""
from memory_types import MemoryDataIntegrityError
from parameter_contracts import ContractIssue


class ModelInputError(MemoryDataIntegrityError):
    def __init__(self, issues, details):
        self.issues = tuple(ContractIssue.model_validate(i) for i in issues)
        self.details = dict(details)
        self.code = self.public_code = self.issues[0].error_code
        super().__init__(f'{self.code}: {self.details}')

    def envelope(self):
        return {'code': self.code, 'issues': [i.model_dump(mode='json') for i in self.issues], 'details': self.details}

    @classmethod
    def from_envelope(cls, value):
        return cls(value['issues'], value['details'])


def input_error(stage, index, *, model_id, limit, actual=None, configuration=False):
    code = 'model_input_configuration_unknown' if configuration else 'model_input_context_exceeded'
    details = {'model_id': model_id, 'max_tokens': limit, 'actual_tokens': actual, 'input_index': index}
    issue = ContractIssue(stage=stage, component='BGEEmbedding' if stage == 'embedding.input' else 'BGEReranker',
        field_path=('texts' if stage == 'embedding.input' else 'pairs', index), error_code=code,
        expected={'max_tokens': limit}, actual_type='string' if stage == 'embedding.input' else 'pair',
        operation_state='not_started', side_effects_possible=False, retryable=False)
    return ModelInputError((issue,), details)


def validate_model_inputs(model, texts, limit, *, model_id, pairs=False):
    """Use the exact loaded tokenizer, including SDK reranker instructions and specials."""
    stage = 'reranker.input' if pairs else 'embedding.input'
    tokenizer = getattr(model, 'tokenizer', None)
    if not callable(tokenizer) or (pairs and not callable(getattr(tokenizer, 'prepare_for_model', None))):
        raise input_error(stage, 0, model_id=model_id, limit=limit, configuration=True)
    if pairs:
        formatter = getattr(model, 'get_detailed_inputs', None)
        if callable(formatter):
            texts = formatter(texts)
        elif any(getattr(model, name, None) for name in ('query_instruction_for_rerank', 'passage_instruction_for_rerank')):
            raise input_error(stage, 0, model_id=model_id, limit=limit, configuration=True)
        for index, (query, passage) in enumerate(texts):
            q = tokenizer(query, add_special_tokens=False, truncation=False)['input_ids']
            p = tokenizer(passage, add_special_tokens=False, truncation=False)['input_ids']
            actual = len(tokenizer.prepare_for_model(q, p, truncation=False, padding=False)['input_ids'])
            if actual > limit:
                raise input_error(stage, index, model_id=model_id, limit=limit, actual=actual)
    else:
        encoded = tokenizer(list(texts), truncation=False, padding=False, add_special_tokens=True)['input_ids']
        if len(encoded) != len(texts):
            raise input_error(stage, 0, model_id=model_id, limit=limit, configuration=True)
        for index, ids in enumerate(encoded):
            if len(ids) > limit:
                raise input_error(stage, index, model_id=model_id, limit=limit, actual=len(ids))
