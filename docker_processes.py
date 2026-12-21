"""Host-side process identity checks for local Linux Docker attempts."""
import asyncio
import json
import os
from pathlib import Path
import time

from resources import InvalidResource


def process_identity(pid):
    root = Path('/proc') / str(pid)
    fields = (root / 'stat').read_text().rsplit(')', 1)[1].split()
    executable = (root / 'exe').stat()
    identity = {'pid': int(pid), 'start': int(fields[19]),
        'executable': [executable.st_dev, executable.st_ino],
        'cgroup': (root / 'cgroup').read_text(),
        'threads': sorted((int(task.name), int((task / 'stat').read_text().rsplit(')', 1)[1].split()[19]))
            for task in (root / 'task').iterdir())}
    if int((root / 'stat').read_text().rsplit(')', 1)[1].split()[19]) != identity['start']:
        raise InvalidResource('Process identity changed during the host census')
    return identity


def process_snapshot(info):
    if os.name != 'posix' or not info['State']['Running'] or info['State'].get('Paused'):
        raise InvalidResource('Writer verification requires a live local Linux Docker domain')
    init = process_identity(info['State']['Pid'])
    entries = init['cgroup'].splitlines()
    path = next((line[3:] for line in entries if line.startswith('0::')), None)
    if path is None or info['Id'] not in path:
        raise InvalidResource('Cannot bind the local process cgroup to the Docker container')
    cgroup = Path('/sys/fs/cgroup') / path.lstrip('/')
    if not cgroup.is_dir():
        raise InvalidResource('Docker cgroup is outside the controller process namespace')
    pids = set()
    for source in cgroup.rglob('cgroup.procs'):
        pids.update(map(int, source.read_text().split()))
    return {'container_id': info['Id'], 'image': info['Image'], 'init': init,
        'processes': [process_identity(pid) for pid in sorted(pids)]}


async def observe(executor, observation):
    deadline = time.monotonic() + 1
    while True:
        _, output, _ = await executor._cli('inspect', observation['container_id'])
        info = json.loads(output)[0]
        if (info['Id'] != observation['container_id']
                or info['Config']['Labels'].get('bioagent.attempt') != observation['identity']
                or info['Image'] != observation['inspect']['Image']):
            raise InvalidResource('Writer verification container identity changed')
        try:
            return await asyncio.to_thread(process_snapshot, info)
        except (FileNotFoundError, ProcessLookupError) as error:
            # A just-exited Docker exec/task may disappear during enumeration.
            # Never omit it from a positive proof: repeat the entire census.
            if time.monotonic() >= deadline:
                raise InvalidResource('Host process census did not converge') from error
            await asyncio.sleep(.025)


async def wait_for_baseline(executor, observation, baseline, *, timeout):
    deadline = time.monotonic() + timeout
    while True:
        current = await observe(executor, observation)
        if current == baseline:
            return current
        original = {p['pid']: p for p in baseline['processes']}
        actual = {p['pid']: p for p in current['processes']}
        if any(pid not in actual or any(actual[pid][key] != process[key]
                for key in ('start', 'executable', 'cgroup')) for pid, process in original.items()):
            raise InvalidResource('Prepared process identity changed during computation')
        if time.monotonic() >= deadline:
            raise InvalidResource('Background writers did not return to the prepared process and thread baseline')
        await asyncio.sleep(.05)
