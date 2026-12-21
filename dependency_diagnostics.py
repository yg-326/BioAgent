"""Bounded, credential-free dependency audit helpers; no execution authority."""
import json
import re
from itertools import chain
from pathlib import Path


def redact(value):
    text = str(value)
    text = re.sub(r'([A-Za-z][A-Za-z0-9+.-]*://)[^\s/@]+:[^\s/@]+@', r'\1[redacted]@', text)
    # Repository queries and private bridge routes are never required in public diagnostics.
    text = re.sub(r'(https?://[^\s?"<>]+)\?[^\s"<>]*', r'\1?[redacted]', text)
    text = re.sub(r'(http://(?:127\.0\.0\.1|localhost):\d+)/[^\s/]+/', r'\1/[private]/', text)
    text = re.sub(r'(?i)((?:proxy-)?authorization\s*[:=]\s*)(?:Bearer|Basic)?\s*[^\r\n]+', r'\1[redacted]', text)
    text = re.sub(r'(?i)((?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*)[^\s,;]+', r'\1[redacted]', text)
    return text



def missing_executable_names(stderr):
    """Observed shell lookup failures, never installation or authorization."""
    pattern = r"^(?:/[^\s:]+/)?bash: line \d+: ([A-Za-z_][A-Za-z0-9_.+-]{0,127}): command not found$"
    return sorted(set(re.findall(pattern, str(stderr), flags=re.MULTILINE)))


def classify_failure(text, *, state=None, cgroup=None, lines=()):
    # A killed compiler or exit 137 alone is not proof of OOM.
    events = {}
    for line in (cgroup or {}).get('memory.events', '').splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].isdigit():
            events[fields[0]] = int(fields[1])
    if (state or {}).get('OOMKilled') is True or events.get('oom_kill', 0) > 0:
        return 'oom'
    rules = (
        ('log_budget_exceeded', ('controlled linux installer exceeded the log budget',)),
        *((kind, ('bioagent_error ' + kind,)) for kind in (
            'r_bioconductor_incompatible', 'version_conflict', 'system_dependency_missing',
            'package_unavailable', 'source_unavailable', 'candidate_scope_incomplete', 'build_preflight_timeout')),
        ('disk_full', ('no space left', 'enospc', 'disk full')),
        ('compilation_failed', ('compilation failed', 'configuration failed', 'fatal error:', 'error: dependency')),
        ('installation_failed', ('bioagent_error installation_failed',)),
        ('timeout', ('timed out', 'timeouterror', 'timeout exceeded')),
        ('source_unavailable', ('http ', 'certificate', 'sslerror', 'tls', 'connection refused',
                                'name resolution', 'outside approved repository', 'redirect')),
    )
    best = len(rules)
    for line in chain((str(text),), lines):
        line = line.casefold()
        for index, (_, markers) in enumerate(rules[:best]):
            if any(marker in line for marker in markers):
                best = index
                break
        if best == 0:
            break
    return rules[best][0] if best < len(rules) else 'unknown'


def save_private(path, value):
    """Existing cache audit files, owned by the controller, never a new log DB."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    def clean(item):
        if isinstance(item, dict):
            return {k:clean(v) for k,v in item.items()}
        if isinstance(item, (list,tuple)):
            return [clean(v) for v in item]
        return redact(item) if isinstance(item,str) else item
    text = json.dumps(clean(value), ensure_ascii=False, indent=2) if not isinstance(value, str) else redact(value)
    with path.open('w', encoding='utf-8') as stream:
        path.chmod(0o600)
        stream.write(text)
