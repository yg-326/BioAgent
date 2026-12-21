"""Private stdlib worker for operator-registered local smoke scripts; NOT a sandbox."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import traceback
import uuid

MAX_LINE = 262144
MAX_OUTPUT = 16000
_input, _output = sys.stdin, sys.stdout


def send(message):
    data = json.dumps(message, ensure_ascii=False, allow_nan=False)
    if len(data.encode()) > MAX_LINE:
        raise ValueError("Local worker message exceeds size limit")
    _output.write(data + "\n")
    _output.flush()


def receive():
    line = _input.buffer.readline(MAX_LINE + 1)
    if not line:
        raise EOFError("Local worker input closed")
    if len(line) > MAX_LINE or not line.endswith(b"\n"):
        raise ValueError("Local worker input exceeds size limit")
    return json.loads(line)


class BoundedOutput(io.StringIO):
    def __init__(self):
        super().__init__()
        self.head, self.tail, self.total = '', '', 0

    def write(self, text):
        count = len(text)
        self.total += count
        self.head += text[:max(0, MAX_OUTPUT//4-len(self.head))]
        self.tail = (self.tail + text)[-MAX_OUTPUT:]
        return count

    def getvalue(self):
        if self.total <= MAX_OUTPUT:
            return self.tail
        return self.head + '\n[stream middle omitted]\n' + self.tail[-(MAX_OUTPUT-len(self.head)-25):]


def tool_proxy(name):
    def call(**arguments):
        call_id = uuid.uuid4().hex
        send({"type": "tool_call", "id": call_id, "name": name, "arguments": arguments})
        response = receive()
        if response.get("id") != call_id or response.get("type") != "tool_result":
            raise ValueError("Unexpected tool response")
        if response.get("error"):
            raise RuntimeError(response["error"])
        return response["result"]
    return call


def main():
    namespace = {"__name__": "__bioagent_local_smoke__"}
    installed_tools = set()
    while True:
        try:
            request = receive()
        except EOFError:
            return
        for name in installed_tools:
            namespace.pop(name, None)
        installed_tools = set(request["tools"])
        namespace.update({name: tool_proxy(name) for name in installed_tools})
        namespace["_bioagent_parameters"] = request["parameters"]
        stdout, stderr = BoundedOutput(), BoundedOutput()
        status = "success"
        error_trace = ''
        send({"type": "started", "execution_id": request["execution_id"]})
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                exec(compile(request["code"], "<registered-local-smoke>", "exec"), namespace)
            except Exception:
                status = "error"
                trace = BoundedOutput()
                trace.write(traceback.format_exc())
                error_trace = trace.getvalue()
        send({"type": "result", "execution_id": request["execution_id"], "status": status,
              "stdout": stdout.getvalue(), "stderr": error_trace + ('\n[stderr preview]\n' if error_trace else '') + stderr.getvalue(),
              "summary": "Local registered script " + ('failed' if status == 'error' else 'completed')
                         + "; stream output uses bounded head/tail previews"})


if __name__ == "__main__":
    main()
