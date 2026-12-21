"""Model-facing projections; authoritative documents and solver inventories stay intact."""
from copy import deepcopy
import re


def diagnostic_view(value, limit):
    """The original exception/receipt remains authoritative; this is model-only."""
    import json, hashlib
    from execution_evidence import diagnostic_value, excerpt
    safe = diagnostic_value(value)
    text = json.dumps(safe, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return safe
    return {'excerpt': excerpt(text, limit), 'sha256': hashlib.sha256(text.encode()).hexdigest(),
            'characters': len(text), 'omitted': True,
            'exception_artifact_id': safe.get('exception_artifact_id') if isinstance(safe, dict) else None}


def environment_view(environment):
    if not isinstance(environment, dict):
        return environment
    result = deepcopy(environment)
    for key in ('trusted_templates', 'templates', 'retained_templates'):
        if key not in result:
            continue
        result[key] = [{
            **{k: v for k, v in template.items() if k not in {
                'base_packages', 'wheel_tags', 'aliases', 'solver_executable', 'solver_sha256',
                'parser_sha256', 'prefix'}},
            'inventory': {'package_count': len(template['base_packages']) if 'base_packages' in template else template.get('inventory', {}).get('package_count', 0),
                          'retained_by': 'EnvironmentManager',
                          'instruction': 'Declare required packages and constraints; the backend checks the full inventory.'},
        } for template in result[key]]
    return result


def document_view(documents, query):
    """Original method sections plus shared prerequisites, never an invented summary."""
    from know_how import focused_spans, operation_schema_scope, operation_sections
    result = []
    for doc in documents:
        text = doc.get('text', '')
        sections, prerequisites = operation_schema_scope(query, doc.get('schemas', ()))
        spans = focused_spans(query, text, prerequisite_refs=prerequisites, candidate_refs=sections)
        conditions = []
        for section in operation_sections(text):
            explicit = bool(set(prerequisites) & {section['ref'], section['title'], section['path']})
            if explicit or re.search(r'prerequis|requirement|warning|caution|limitation|assumption|safety|security|mandatory|rules|前置|注意|警告|适用|限制|假设|安全|禁止', section['title'], re.I):
                end = section['end'] if explicit or section['level'] > 1 else section['body_end']
                conditions.append({'start': section['start'], 'end': end, 'text': text[section['start']:end]})
        result.append({
            **{k: v for k, v in doc.items() if k != 'text'},
            'read_mode': 'focused',
            'conditions': conditions,
            'excerpts': [{'start': start, 'end': end, 'text': text[start:end]} for start, end in spans],
            'gap': None if spans else 'No reliable matching section. Request original evidence before choosing this method.',
        })
    return result


def repair_packet(packet):
    """Retain task, plan, parameters and contracts; remove previously read bulk evidence.

    This projection only supports correction of a rejected value. It does not
    authorize a new scientific method on the basis of document titles/indices.
    """
    result = deepcopy(packet)
    for key in ('reviewed_know_how', 'full_selected_documents', 'rag_context'):
        text = result.pop(key, None)
        if text:
            import hashlib
            result.setdefault('retained_evidence', {})[key] = {
                'sha256': hashlib.sha256(str(text).encode()).hexdigest(),
                'characters': len(str(text)), 'read_mode': 'reference_only'}
    if 'execution_environment' in result:
        result['execution_environment'] = environment_view(result['execution_environment'])
    if 'knowledge_index' in result:
        result['knowledge_index'] = [{**{key: value for key, value in item.items() if key != 'sections'},
            'section_count': len(item['sections']) if 'sections' in item else item.get('section_count', 0),
            'section_lookup': 'Original sections remain in the approved source; request specific knowledge if needed.'}
            for item in result['knowledge_index']]
    # Metadata/conditions stay, but method excerpts already read on the initial
    # call are not re-sent on every format correction.
    for key in ('method_evidence', 'selected_document_evidence'):
        if key in result:
            result[key] = [{k: v for k, v in doc.items() if k != 'excerpts'} for doc in result[key]]
    result['correction_scope'] = (
        'Correct only the rejected fields. Preserve the task constraints, scientific methods, '
        'parameters, design, inputs, dependency requirements and valid plan fields exactly. '
        'Referenced documents are not new method evidence. If correction requires unseen method '
        'evidence, request knowledge_question without a plan; do not guess or change the science.')
    return result


def rejected_value(raw):
    """Keep one complete rejected value, not duplicate SDK/wire representations."""
    if isinstance(raw, dict):
        calls = raw.get('tool_calls') or ()
        if len(calls) == 1 and isinstance(calls[0].get('args'), dict):
            return {'tool_name': calls[0].get('name'), 'value': calls[0]['args']}
        for calls in (raw.get('invalid_tool_calls') or (), raw.get('wire_tool_calls') or ()):
            if len(calls) == 1:
                call = calls[0]
                return {'tool_name': call.get('name') or call.get('function', {}).get('name'),
                        'arguments': call.get('args', call.get('function', {}).get('arguments'))}
        if raw.get('legacy_function_call'):
            return {'function_call': raw['legacy_function_call']}
        if isinstance(raw.get('content'), str) and raw['content']:
            return {'content': raw['content']}
    return raw


def planning_view(packet):
    """Project instruction/provenance envelopes without changing authoritative state."""
    result = deepcopy(packet)
    query = result.get('query', '')
    failures=result.get('invalid_plan',{}).get('errors',())
    issues=[issue for failure in failures for issue in failure.get('issues',())]
    binding_codes={'invalid_resource_reference','ambiguous_resource_reference','inactive_step_skill',
        'incompatible_resource_kind','derived_service_dependency','unknown_logical_input','ambiguous_logical_input',
        'duplicate_tool_reference','missing_tool_call_rule','missing_tool_call_policy','invalid_tool_argument_binding'}
    binding_only=bool(issues) and all(item.get('code') in binding_codes for item in issues)
    correction = bool(result.get('planner_control_feedback') or result.get('automatic_output_repair') or binding_only)
    for field in ('operation_skills', 'operation_skill_references'):
        views = {}
        for name, entry in result.get(field, {}).items():
            package = entry.get('package', {})
            text = package.get('instructions', '') if field == 'operation_skills' else entry.get('text', '')
            doc = document_view([{'id': name, 'text': text, 'schemas': []}], query)[0]
            # Preserve verbatim introduction and applicability/safety conditions;
            # API details remain original focused passages, never invented summaries.
            introduction = text.split('\n## ', 1)[0]
            views[name] = {'source': {key: entry[key] for key in ('resource_id', 'revision', 'owner_id', 'artifact', 'source') if key in entry},
                           'introduction': introduction, 'declared_files': package.get('files', ()), 'conditions': doc['conditions'],
                           'excerpts': [] if correction and doc['conditions'] else [item for item in doc['excerpts'] if item.get('text') not in
                               [introduction,*[condition.get('text') for condition in doc['conditions']]]],
                           'projection_reason':'Reference-only repair: current introduction, safety/applicability conditions and exact catalog retained' if correction else 'Necessary original guidance retained',
                           'reference_access': 'Use the pinned Skill and its declared reference files for missing operation details.'}
        if field in result:
            result[field] = views
    discovery = result.get('external_discovery_result')
    if discovery and not result.get('current_plan') and 'method_evidence' in result:
        result['method_evidence'] = [{**{key: value for key, value in doc.items() if key != 'excerpts'},
            'method_details_deferred': 'Resource acquisition/inspection planning only. Original scientific method passages remain pinned; '
                'request the required original evidence before choosing an analysis method, never infer it from titles.'}
            for doc in result['method_evidence']]
    if discovery and isinstance(discovery.get('candidates'), dict):
        from external_discovery import candidate_groups
        discovery['groups'] = candidate_groups(discovery['candidates'])
        discovery['candidate_count'] = len(discovery['candidates'])
        discovery.pop('candidates')
        discovery['identity_contract']='Select exact group candidates[].id; grouping never merges versions or permissions.'
    return result
