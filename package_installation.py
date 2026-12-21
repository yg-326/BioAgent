"""Controlled package installer primitives used inside the existing Docker builder.

No environment selection, resource registration or standalone manager lives here.
"""

from __future__ import annotations

import asyncio
import codecs
import hashlib
import json
import os
import shutil
import signal
import stat
import time
from collections import deque
from contextlib import suppress
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from capability_types import (
    DependencyPreparationBlocked,
    validate_package_requirements,
)
from planning import fingerprint


class DependencyVerificationIncomplete(DependencyPreparationBlocked):
    """Probe facts that cannot authorize installation or execution."""

    def __init__(self, verification):
        self.verification = verification
        super().__init__("Dependency capability not verified: " + "; ".join(
            name + ": " + fact["reason"] for name, fact in verification.items()))


class DependencyCommandFailed(DependencyPreparationBlocked):
    """Keep the actual failure; only repository failures justify mirror failover."""

    def __init__(self, message):
        super().__init__(message)
        text = message.casefold()
        # Deterministic errors take precedence over incidental HTTP warnings.
        permanent = (
            "invalid requirement", "invalid version", "invalid wheel", "invalid metadata",
            "resolutionimpossible", "conflicting dependencies", "dependency conflict",
            "requires a different python", "require a different python", "not a supported wheel", "unsupported wheel",
            "externally-managed-environment", "failed building wheel", "could not build wheels",
            "subprocess-exited-with-error", "do not match the hashes", "hash mismatch",
            "no space left", "disk full", "permission denied", "access is denied",
            "read-only file system", "[errno 13]", "[errno 28]", "[winerror 5]", "[winerror 112]",
        )
        source = (
            "timeouterror", "timeout error", "timed out", "connection reset", "connection refused", "connection aborted",
            "failed to establish a new connection", "temporary failure in name resolution",
            "name or service not known", "network is unreachable", "remote end closed",
            "sslerror", "certificate verify failed", "http error", "server error",
            "http 401", "http 403", "http 404", "http 410", "http 429", "http 500", "http 502", "http 503", "http 504",
        )
        missing = ("no matching distribution", "no matching wheel", "could not find a version that satisfies",
                   "offline dependency missing")
        self.failure_kind = ("invalid_environment_or_specification" if any(p in text for p in permanent)
                             else "source_unavailable" if any(p in text for p in source)
                             else "package_unavailable" if any(p in text for p in missing)
                             else "unknown")
        from dependency_diagnostics import classify_failure
        diagnosed=classify_failure(message)
        if diagnosed in {'r_bioconductor_incompatible','version_conflict','system_dependency_missing',
                         'compilation_failed','disk_full'} or (diagnosed=='timeout' and self.failure_kind=='unknown'):
            self.failure_kind=diagnosed

    def can_retry_source(self, *, local_only=False):
        # A complete offline cache may still lack a transitive dependency; the
        # native resolver may then consult the approved remote repository once.
        return self.failure_kind == "source_unavailable" or (local_only and self.failure_kind == "package_unavailable")


def dependency_cache_key(owner, backend, packages, source_identity=None):
    value={'owner':owner,'backend':backend,'requirements':sorted((p.ecosystem,p.name,p.version) for p in packages)}
    if source_identity is not None:
        value['source_identity']=source_identity
    return fingerprint(value)


class DependencyProgress:
    def __init__(self, callback=None):
        self.callback = callback
        self.started = time.monotonic()
        self.last_sent = 0.0
        self.logs = deque(maxlen=20)
        self.packet = {"attempt_id": uuid4().hex, "stage": "checking", "message": "正在核查分析依赖"}

    async def emit(self, *, log=None, force=True, **updates):
        self.packet.update(updates)
        if log:
            self.logs.append(log[-400:])
        now = time.monotonic()
        if self.callback is not None and (force or now - self.last_sent >= 1):
            self.last_sent = now
            await self.callback({**self.packet, "elapsed_seconds": round(now - self.started), "log_tail": list(self.logs)})


def live_directory_bytes(directory):
    """Observe a changing build tree without mistaking cleanup for failure."""
    total=0
    for path in directory.rglob("*"):
        try:
            info=path.stat()
        except FileNotFoundError:
            # R removes installation/test trees while the monitor is scanning.
            continue
        if stat.S_ISREG(info.st_mode):
            total+=info.st_size
    return total


def tree_manifest(directory, ceiling):
    total, files = 0, {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise DependencyPreparationBlocked("Managed libraries cannot contain symbolic links")
        if path.is_file() and path != directory / "ready.json":
            total += path.stat().st_size
            if ceiling is not None and total > ceiling:
                raise DependencyPreparationBlocked("Managed library storage budget exceeded")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            files[path.relative_to(directory).as_posix()] = digest.hexdigest()
    return {"bytes": total, "digest": fingerprint(files)}


PYTHON_PROBE = """import sys,json,importlib,importlib.metadata as m
from pathlib import Path
sys.dont_write_bytecode = True
sys.path[:0] = [sys.argv[1]] if sys.argv[1] else []
result = {}
for name in sys.argv[2:]:
    try:
        dist = m.distribution(name)
    except m.PackageNotFoundError:
        result[name] = None
        continue
    except Exception as error:
        result[name] = {'status':'unverified','reason':type(error).__name__ + ': ' + str(error)}
        continue
    try:
        owned = {Path(dist.locate_file(f)).resolve() for f in dist.files or []}
        modules = (dist.read_text('top_level.txt') or '').split()
        if not modules:
            modules = set()
            for f in dist.files or []:
                parts = str(f).replace('\\\\', '/').split('/')
                if parts[-1].endswith('.py'):
                    parts[-1] = parts[-1][:-3]
                    if parts[-1] == '__init__': parts.pop()
                    if parts and all(p.isidentifier() for p in parts): modules.add('.'.join(parts))
            modules = sorted(modules)
            modules = [module for module in modules if not any(
                other != module and module.startswith(other + '.') for other in modules)]
            # A root import suffices; do not execute every optional submodule or CLI __main__.
            by_root = {}
            for module in modules:
                if module.split('.')[-1] != '__main__': by_root.setdefault(module.split('.')[0], module)
            modules = list(by_root.values())
        modules = [module for module in modules if all(p.isidentifier() for p in module.split('.'))]
        if not modules:
            result[name] = {'status':'unverified','reason':'Installed metadata has no verifiable import targets'}
            continue
        for module in modules:
            loaded = importlib.import_module(module)
            origin = getattr(loaded, '__file__', None)
            if origin is None:
                # Loading only an empty namespace says nothing about its installed code.
                concrete = []
                prefix = module.replace('.', '/') + '/'
                for f in dist.files or []:
                    path = str(f).replace('\\\\', '/')
                    if path.startswith(prefix) and path.endswith('.py'):
                        parts = path[:-3].split('/')
                        if parts[-1] == '__init__': parts.pop()
                        if parts and parts[-1] != '__main__' and all(p.isidentifier() for p in parts):
                            concrete.append('.'.join(parts))
                if not concrete:
                    result[name] = {'status':'unverified','reason':'Namespace has no verifiable concrete import target'}
                    break
                loaded = importlib.import_module(min(concrete, key=lambda item: (item.count('.'), item)))
                origin = getattr(loaded, '__file__', None)
            paths = [Path(p).resolve() for p in getattr(loaded, '__path__', ())]
            if not ((origin and Path(origin).resolve() in owned) or
                    (not origin and any(any(f.is_relative_to(p) for f in owned) for p in paths))):
                result[name] = {'status':'unverified','reason':'Imported module ownership cannot be established from distribution files'}
                break
        else:
            result[name] = dist.version
            continue
    except Exception as error: result[name] = {'status':'failed','reason':type(error).__name__ + ': ' + str(error)}
print(json.dumps(result))
"""
R_PROBE = r"""a <- commandArgs(TRUE)
if (nzchar(a[1])) .libPaths(c(a[1], .libPaths()))
for (n in a[-1]) {
  v <- ""
  installed <- find.package(n,quiet=TRUE)
  if (length(installed)) {
    v <- tryCatch({loadNamespace(n); as.character(packageVersion(n))}, error=function(e) {
      reason <- conditionMessage(e)
      kind <- if(grepl("shared object|shared library|cannot open|DLL|dynamic library",reason,ignore.case=TRUE)) "system_dependency_missing" else "r_load_failed"
      jsonlite::toJSON(list(status="failed",reason_code=kind,reason=reason,library=installed[1]),auto_unbox=TRUE)
    })
  }
  cat(n, v, sep="\t"); cat("\n")
}
"""
from r_dependency_support import R_BUILD_PREFLIGHT

R_OFFLINE_INSTALL = R_BUILD_PREFLIGHT + r'''a <- commandArgs(TRUE); lib <- a[1]; collection <- a[2]
.libPaths(c(lib, .libPaths()))
files <- list.files(collection, full.names=TRUE, pattern="\\.(zip|tar.gz|tgz)$")
catalog <- list()
for (file in files) {
  tmp <- tempfile(); dir.create(tmp)
  if (grepl("\\.zip$", file)) {
    members <- unzip(file, list=TRUE)$Name
    desc <- members[grepl("^[^/]+/DESCRIPTION$", members)]
    unzip(file, files=desc, exdir=tmp)
  } else {
    members <- untar(file, list=TRUE)
    desc <- members[grepl("^[^/]+/DESCRIPTION$", members)]
    untar(file, files=desc, exdir=tmp)
  }
  fields <- read.dcf(file.path(tmp, desc))[1,]
  name <- fields[["Package"]]
  catalog[[name]] <- c(catalog[[name]], list(list(file=file, fields=fields)))
  unlink(tmp, recursive=TRUE)
}
visiting <- character(); done <- character()
install_one <- function(name, constraint="", force=FALSE) {
  if (name == "R") {
    if (nzchar(constraint) && !satisfies(as.character(getRversion()), constraint)) stop("R version is incompatible")
    return(invisible(NULL))
  }
  if (!force && requireNamespace(name, quietly=TRUE) && satisfies(as.character(packageVersion(name)), constraint)) return(invisible(NULL))
  if (name %in% done) return(invisible(NULL))
  choices <- catalog[[name]]; item <- NULL
  # A present package can fail to load solely because one of its dependencies is absent.
  # Resolve that installed DESCRIPTION before incorrectly demanding its archive.
  installed <- find.package(name, quiet=TRUE)
  if (!force && length(installed)) {
    fields <- read.dcf(file.path(installed[1], "DESCRIPTION"))[1,]
    if (satisfies(fields[["Version"]], constraint)) item <- list(file=NULL, fields=fields)
  }
  for (choice in if (is.null(item)) choices else list()) {
    if (satisfies(choice$fields[["Version"]], constraint) &&
      (is.null(item) || compareVersion(choice$fields[["Version"]], item$fields[["Version"]]) > 0)) item <- choice
  }
  if (is.null(item)) stop(paste("Offline dependency missing or version incompatible; please upload:", name, constraint))
  if (!is.null(item$file) && !grepl("\\.zip$", item$file) &&
      "NeedsCompilation" %in% names(item$fields) && identical(item$fields[["NeedsCompilation"]], "yes")) {
    requirements <- item$fields[intersect(names(item$fields), "SystemRequirements")]
    check_build_tools(name, requirements)
  }
  if (name %in% visiting) stop(paste("Offline dependency cycle:", name))
  visiting <<- c(visiting, name)
  for (field in intersect(c("Depends", "Imports", "LinkingTo"), names(item$fields))) {
    for (value in strsplit(item$fields[[field]], ",", fixed=TRUE)[[1]]) {
      value <- trimws(value); dep <- sub("[[:space:]]*\\(.*$", "", value)
      condition <- if (grepl("(", value, fixed=TRUE)) sub("^.*\\((.*)\\).*$", "\\1", value) else ""
      install_one(dep, condition)
    }
  }
  if (!is.null(item$file)) install.packages(item$file, lib=lib, repos=NULL, type=if (grepl("\\.zip$", item$file)) "win.binary" else "source")
  if (!requireNamespace(name, quietly=TRUE)) stop(paste("Offline package load failed:", name))
  visiting <<- setdiff(visiting, name); done <<- c(done, name)
}
satisfies <- function(version, condition) {
  if (!nzchar(condition)) return(TRUE)
  operator <- sub("^([><=]+).*$", "\\1", condition)
  required <- trimws(sub("^[><=]+", "", condition)); comparison <- compareVersion(version, required)
  switch(operator, ">="=comparison>=0, "<="=comparison<=0, "=="=comparison==0, ">"=comparison>0, "<"=comparison<0, FALSE)
}
for (requested in a[-c(1,2)]) {
  parts <- strsplit(requested, "@", fixed=TRUE)[[1]]
  install_one(parts[1], if (length(parts)>1) paste("==", parts[2]) else "", force=TRUE)
}
'''


class PackageInstaller:
    """Installer commands run only inside the controlled Linux build container."""

    material_install_order = ("python", "r")

    def __init__(self, executor, *, progress=None):
        self.executor = executor
        self.settings = executor.settings
        self.identity = executor.config_hash
        self.progress = progress or DependencyProgress()
        self.materials = None
        self.offline = False

    def download_broker(self):
        from package_materials import DownloadBroker
        return DownloadBroker(self.materials)

    async def _run(self, command, directory, policy):
        # Serialize installer subprocesses within the build container.
        async with self.executor._slots:
            return await self._subprocess(command, directory, policy)

    async def _run_r(self, script_name, source, arguments, directory, policy):
        # Keep fixed installer scripts separate from package arguments.
        directory = Path(directory).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        script = directory / script_name
        script.write_text(source, encoding="utf-8")
        return await self._run([str(self.settings.rscript), "--vanilla", str(script), *arguments], directory, policy)

    async def _subprocess(self, command, directory, policy):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "tmp").mkdir(exist_ok=True)
        environment = self.executor._child_environment(directory)
        options = {"start_new_session": True}
        process = await asyncio.create_subprocess_exec(*command, cwd=directory, env=environment,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, **options)
        log_directory = directory.parent / "_logs" / uuid4().hex
        log_directory.mkdir(parents=True)
        stdout_log, stderr_log = log_directory / "stdout.log", log_directory / "stderr.log"
        stdout_log.touch()
        stderr_log.touch()
        output, output_tail, errors, size = [], bytearray(), bytearray(), 0
        log_limit = policy.max_log_bytes if policy.enforce_limits else None
        transfers = {}
        self.progress.packet.update(download_file=None, downloaded_bytes=None, active_downloads=0)

        def transfer_size(paths):
            total = 0
            for path in paths:
                with suppress(FileNotFoundError):
                    total += path.stat().st_size
            return total

        def active_transfer(items):
            # Vector downloads can queue the last file while an earlier one is
            # receiving data. Report a file with observed bytes, not a queued 0.
            return max(((path, label, transfer_size((path,))) for path, label in items), key=lambda item: item[2])

        async def transfer(line):
            if self.materials is not None:
                return  # Broker counts real network bytes; an R destination may still be empty.
            parts = line.split("\t", 3)
            if len(parts) != 4 or parts[1] not in {"start", "end"}:
                return
            path = Path(parts[2])
            path = (path if path.is_absolute() else directory / path).resolve()
            # Never inspect a path outside this private preparation directory.
            if not path.is_relative_to(directory.resolve()) or path == directory.resolve():
                return
            if parts[1] == "start":
                transfers[path] = unquote(Path(urlsplit(parts[3]).path).name)[:200] or path.name[:200]
            label = transfers.get(path, path.name[:200])
            if parts[1] == "end":
                transfers.pop(path, None)
            _, label, count = active_transfer(tuple(transfers.items())) if transfers else (path, label, transfer_size((path,)))
            await self.progress.emit(download_file=label, downloaded_bytes=count,
                                     active_downloads=len(transfers))

        async def read(stream, capture):
            nonlocal size
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            pending = ""
            while chunk := await stream.read(8192):
                remaining = max(0, log_limit - size) if log_limit is not None else len(chunk)
                size += len(chunk)
                def append_log():
                    with (stdout_log if capture else stderr_log).open("ab") as stream_log:
                        stream_log.write(chunk[:remaining])
                if remaining:
                    await asyncio.to_thread(append_log)
                if capture:
                    if getattr(self, 'retain_stdout', True):
                        output.append(chunk)
                    output_tail.extend(chunk)
                    del output_tail[:-1800]
                else:
                    errors.extend(chunk)
                    del errors[:-1600]
                decoded = decoder.decode(chunk)
                observer = getattr(self, 'output_observer', None)
                if observer is not None:
                    await observer('stdout' if capture else 'stderr', decoded)
                pending += decoded
                lines = pending.split("\n")
                pending = lines.pop()[-1600:]
                for line in lines:
                    line = line.strip()
                    if line.startswith("BIOAGENT_TRANSFER\t"):
                        await transfer(line)
                    elif line.startswith("BIOAGENT_DEPENDENCY\t"):
                        parts = line.split("\t", 4)
                        if len(parts) == 5:
                            _, stage, package, repository, message = parts
                            await self.progress.emit(stage=stage, package=package[:400], repository=repository, message=message[:400])
                    elif line:
                        await self.progress.emit(log=line, force=False)
            if pending.strip():
                await self.progress.emit(log=pending.strip(), force=False)

        async def size_watch():
            heartbeat = time.monotonic()
            while True:
                if policy.enforce_limits:
                    used = await asyncio.to_thread(live_directory_bytes,directory)
                    if used > policy.max_environment_bytes:
                        raise DependencyPreparationBlocked("Dependency storage budget exceeded")
                if transfers:
                    _, label, count = await asyncio.to_thread(active_transfer, tuple(transfers.items()))
                    await self.progress.emit(force=False, download_file=label, downloaded_bytes=count, active_downloads=len(transfers))
                if time.monotonic() - heartbeat >= 5:
                    heartbeat = time.monotonic()
                    await self.progress.emit()
                await asyncio.sleep(0.2)

        try:
            try:
                async with asyncio.timeout(policy.timeout_seconds if policy.enforce_limits else None):
                    async with asyncio.TaskGroup() as group:
                        group.create_task(read(process.stdout, True))
                        group.create_task(read(process.stderr, False))
                        watcher = group.create_task(size_watch())
                        await process.wait()
                        watcher.cancel()
            except* DependencyPreparationBlocked as failures:
                # Preserve a useful resumable reason from the pipe/size guards.
                raise failures.exceptions[0] from failures
            if process.returncode:
                detail = errors.decode("utf-8", errors="replace").strip()
                detail += "\nComplete subprocess logs: " + str(log_directory)
                if output_tail:
                    detail += "\nRecent stdout: " + output_tail.decode("utf-8", errors="replace").strip()
                raise DependencyCommandFailed(f"Dependency subprocess failed (exit {process.returncode}); no environment was published"
                    + (": " + detail if detail else ""))
            return b"".join(output).decode("utf-8", errors="replace")
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()

    async def probe(self, requirements, directory, policy, library=None):
        versions = {}
        for language in ("r", "python"):
            names = [r.name for r in requirements if r.ecosystem == language]
            if not names:
                continue
            executable = getattr(self.settings, "rscript" if language == "r" else "python", None)
            if executable is None:
                raise DependencyPreparationBlocked(f"No {language} interpreter configured for this executor")
            extra = str(library / language) if library else ""
            if language == "python":
                result = json.loads(await self._run([str(executable), "-I", "-c", PYTHON_PROBE, extra, *names], directory, policy))
            else:
                # Pass an actual library path instead of an empty leading
                # argument, which Rscript may drop on Windows.
                extra = extra or str(self.settings.library)
                text = await self._run_r("probe-dependencies.R", R_PROBE, [extra, *names], directory, policy)
                result = {}
                for line in text.splitlines():
                    if "\t" not in line:
                        continue  # Package startup messages are not probe rows.
                    name, version = line.split("\t", 1)
                    if name not in names or name in result:
                        raise DependencyPreparationBlocked("R dependency probe returned invalid results; no installation was attempted")
                    result[name] = json.loads(version) if version.startswith("{") else version or None
                if set(result) != set(names):
                    raise DependencyPreparationBlocked("R dependency probe returned incomplete results; no installation was attempted")
            if set(result) != set(names):
                raise DependencyPreparationBlocked("Dependency probe returned incomplete results; no installation was attempted")
            versions.update({language + ":" + name: result[name] for name in names})
        return versions

    def _r_arguments(self, packages, policy):
        import sys
        return ["--sha-python=" + str(getattr(self.settings, 'python', sys.executable)),
                *(["--bioconductor=" + policy.bioconductor_version] if policy.bioconductor_version else []),
                *(["--r-version=" + policy.required_r_version] if policy.required_r_version else []),
                *[p.name + ("@" + p.version if p.version else "") for p in packages]]

    async def install(self, requirements, directory, policy):
        requirements = validate_package_requirements(requirements)
        if self.materials is None:
            raise DependencyPreparationBlocked('Controlled package materials are required')
        return await self._install_materials(requirements, directory, policy)

    async def _install_materials(self, requirements, directory, policy):
        # EnvironmentManager supplies a closed exact Lock. The immutable base
        # already supplies base dependencies; the installer never resolves or downloads.
        for language in self.material_install_order:
            packages = [p for p in requirements if p.ecosystem == language]
            if not packages:
                continue
            target = directory / language
            collection = directory / (language + "-archives")
            await self.materials.collection(language, collection)
            if language == 'python':
                candidate = directory / 'python-source-0'
                if target.exists():
                    await asyncio.to_thread(shutil.copytree, target, candidate)
                else:
                    candidate.mkdir()
                try:
                    await self._run([str(self.settings.python), '-I', '-m', 'pip', '--isolated', 'install',
                        '--disable-pip-version-check', '--no-input', '--no-cache-dir', '--only-binary=:all:',
                        '--no-index', '--no-deps', '--no-compile', '--upgrade', '--target', str(candidate),
                        '--find-links', str(collection), *[p.python_requirement() for p in packages]], directory, policy)
                    if target.exists():
                        await asyncio.to_thread(shutil.rmtree, target)
                    candidate.rename(target)
                finally:
                    if candidate.exists():
                        await asyncio.to_thread(shutil.rmtree, candidate)
            else:
                target.mkdir(exist_ok=True)
                await self._run_r('install-offline.R', R_OFFLINE_INSTALL,
                    [str(target), str(collection), *[p.name + ('@' + p.version if p.version else '') for p in packages]], directory, policy)
            await asyncio.to_thread(shutil.rmtree, collection)


DOCKER_IMAGE_PROBE = r'''import hashlib,json,platform,subprocess,sys,sysconfig,importlib.metadata as metadata
from pathlib import Path
requirements=json.loads(sys.argv[1]); versions={}
for language in ('python','r'):
    names=[p['name'] for p in requirements if p['ecosystem']==language]
    if not names: continue
    if language=='python':
        result=json.loads(subprocess.check_output([sys.executable,'-I','-c',sys.argv[2],'',*names],text=True))
        for name in names:
            installed={dist.version for dist in metadata.distributions(name=name)}
            if len(installed)>1:
                result[name]={'status':'unverified','reason':'Conflicting installed distribution versions: '+', '.join(sorted(installed))}
    else:
        output=subprocess.check_output(['Rscript','--vanilla','-e',sys.argv[3],'/usr/local/lib/R/site-library',*names],text=True)
        result={}
        for line in output.splitlines():
            if '\t' in line:
                key,value=line.split('\t',1)
                if key in result: raise ValueError('Duplicate package probe')
                result[key]=json.loads(value) if value.startswith("{") else value or None
    if set(result)!=set(names): raise ValueError('Incomplete package probe')
    versions.update({language+':'+k:v for k,v in result.items()})
r_runtime=json.loads(subprocess.check_output(['Rscript','--vanilla','-e','cat(jsonlite::toJSON(list(version=R.version.string,platform=R.version$platform,libraries=.libPaths(),bioconductor_installed=if(requireNamespace("BiocVersion",quietly=TRUE)) as.character(packageVersion("BiocVersion")) else NULL,IRkernel=as.character(packageVersion("IRkernel")),jsonlite=as.character(packageVersion("jsonlite"))),auto_unbox=TRUE))'],text=True))
rscript=Path('/usr/bin/Rscript')
print(json.dumps({'versions':versions,'runtime':{'os':platform.system(),'architecture':platform.machine(),
    'python':sys.version,'python_abi':sysconfig.get_config_var('SOABI'),'r':r_runtime['version'],'r_platform':r_runtime['platform'],'r_libraries':r_runtime.get('libraries'),'bioconductor_installed':r_runtime.get('bioconductor_installed'),'r_packages':{k:v for k,v in r_runtime.items() if k not in {'version','platform','libraries','bioconductor_installed'}},
    'python_packages':{p:metadata.version(p) for p in ['ipykernel','jupyter_client']},
    'rscript_sha256':hashlib.sha256(rscript.read_bytes()).hexdigest()}},sort_keys=True))
'''


