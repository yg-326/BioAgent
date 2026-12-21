"""Shared, redacted error envelopes for account and scientific boundaries."""
import json

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from api_contracts import APIError, ErrorDetail
from parameter_contracts import ContractViolation


def error_response(code, *, status, message=None, details=(), legacy_detail=None, headers=None):
    body = APIError(code=code, message=message or {
        "invalid_input": "输入参数不符合要求，请检查后重试。",
        "invalid_credentials": "当前连接身份已失效，请重新连接。",
        "session_expired": "登录会话已过期，请重新登录。",
        "invalid_request_source": "请求来源未通过校验。",
    }.get(code, "请求未完成，请检查输入或服务状态。"), details=list(details),
        error=code, detail=legacy_detail)
    return JSONResponse(body.model_dump(mode="json"), status_code=status, headers=headers)


def validation_details(error, *, private=False):
    # Never serialize Pydantic input/ctx/url: these can include keys or passwords.
    return [ErrorDetail(loc=list(item["loc"]), type=item["type"],
        msg="输入值不符合要求" if private else item["msg"]) for item in error.errors()]


def install_error_handlers(app):
    from model_input_contracts import ModelInputError

    @app.exception_handler(ModelInputError)
    async def model_input_error(request, error):
        return error_response(error.code, status=422, message='模型无法完整处理该输入；原文未截断。',
                              legacy_detail=error.envelope())

    @app.exception_handler(ContractViolation)
    async def contract_violation(request, error):
        details = [ErrorDetail(loc=list(issue.field_path), type=issue.error_code,
            msg=f"{issue.error_code}；期望 {json.dumps(issue.expected, ensure_ascii=False)}；实际类型 {issue.actual_type}")
            for issue in error.issues]
        return error_response("parameter_contract_violation", status=422, details=details,
                              legacy_detail={"issues": [issue.model_dump(mode="json") for issue in error.issues],
                                             "tool_call": error.call_context})
    @app.exception_handler(RequestValidationError)
    async def invalid_input(request, error):
        details = validation_details(error)
        return error_response("invalid_input", status=422, details=details,
                              legacy_detail=[item.model_dump() for item in details])

    @app.exception_handler(HTTPException)
    async def http_error(request, error):
        return error_response(f"http_{error.status_code}", status=error.status_code,
                              message=str(error.detail), headers=error.headers)
