"""Opt-in tiny HTTP fixture; no downloads, implicit approvals or scientific claims."""

from fastapi import APIRouter, Request
from pydantic import Field

from agent_types import ApprovalPolicy, PlanDraft, PlanStep, ReviewSelection, RunLimits, RunRequest
from api_resources import current
from resources import (
    DataRegistration,
    HTTPConnection,
    MCPServiceDefinition,
    ResourceNotFound,
    SoftwareDefinition,
    StrictModel,
)

router = APIRouter(prefix="/v1/demo", tags=["local demo"])


class DemoSetup(StrictModel):
    task_id: str = Field(min_length=1, max_length=128)


@router.post("/setup", status_code=201)
async def setup(body: DemoSetup, request: Request):
    services, context, user = current(request)
    if services.account_models is not None or services.settings.profile != "lite" or not services.local_mcp_endpoint:
        raise ResourceNotFound("Local demo is disabled")
    async with services.lock(context, body.task_id):
        await services.jobs.assert_task_idle(context, body.task_id)
        agent = user.agent
        registration = await agent.add_mcp(MCPServiceDefinition(name="api-local-demo",
            description="Local offline integration fixture", connection=HTTPConnection(
                url=services.local_mcp_endpoint, timeout_seconds=5, max_concurrency=2)))
        tool = next(item for item in registration.tools if item.definition.name == "local_sequence_stats")
        data = await agent.add_data(DataRegistration(name="demo-sequence", description="Synthetic demo input",
            filename="sequence.txt", content="ACGTACGT", format="txt"))
        await agent.add_software(SoftwareDefinition(name="local-python", description="Current local smoke Python",
            environment_id="local-python", executable="python"))
        selection = await agent.prepare_task(body.task_id)
        tool = next(item for item in selection.resources if item.definition.name == "local_sequence_stats")
        plan = PlanDraft(goal="Verify HTTP generation/execution/MCP feedback", steps=(PlanStep(id="count",
            goal="Count the known sequence", method="local_sequence_stats", parameters={"sequence": "ACGTACGT"},
            resource_ids=(tool.id, data.id), checks=("execution_success", "nonempty_observation"), automatic_review=False),))
        run = RunRequest(task_id=body.task_id, query="Sequence demo: count letters", mode="agent", plan=plan,
            know_how_ids=(),  # Fixed smoke plan uses its own guide, not biological protocols.
            update_working_memory=True, approval=ApprovalPolicy(plan="confirm", result_review=ReviewSelection(mode="all")),
            limits=RunLimits(max_generations=5, max_executions=2, max_model_calls=12,
                             execution_timeout_seconds=10, run_timeout_seconds=60))
        return {"request": run, "binding_revision": selection.binding_revision,
                "limitations": ["Simulated model", "Fixed operator script only", "No biological validation"]}
