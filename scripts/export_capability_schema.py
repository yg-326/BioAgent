"""Export/check the JSON Schema derived from the authoritative Python contracts."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pydantic import TypeAdapter

from capability_contracts import (
    CapabilityApprovalRef,
    DocumentDependency,
    FinalCapabilityScope,
    MigrationProof,
    PreparedReceipt,
    RequirementSource,
    ResourceRef,
    StepCapabilityGrant,
)
from environment_contracts import EnvironmentSpec, EnvironmentLockfile, EnvironmentManifest


def schema():
    value = TypeAdapter(ResourceRef | FinalCapabilityScope | StepCapabilityGrant | PreparedReceipt |
        RequirementSource | MigrationProof | DocumentDependency | CapabilityApprovalRef |
        EnvironmentSpec | EnvironmentLockfile | EnvironmentManifest).json_schema()
    value['$schema'] = 'https://json-schema.org/draft/2020-12/schema'
    value['$id'] = 'urn:bioagent:capability:v1'
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    target = Path(__file__).resolve().parents[1] / 'docs' / 'capability-v1.schema.json'
    if args.check:
        if not target.is_file() or target.read_text(encoding='utf-8') != schema():
            raise SystemExit('Capability schema differs; run scripts/export_capability_schema.py')
    else:
        target.write_text(schema(), encoding='utf-8')
