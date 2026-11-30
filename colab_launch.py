"""Starts a Colab runner script fully detached (own session, no terminal), so a restart of
the agent or terminal does not stop the run; the runner always releases the runtime on exit.

Usage:
    python3 colab_launch.py logs/gen_pilot.out ./colab_gen.sh G4,A100 pilot --count 50
    python3 colab_launch.py logs/v01.out ./colab_run.sh A100,G4,L4 v01-byt5-small --epochs 3
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def detach(log: str, argv: list[str], env=None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    if os.fork():
        return
    os.setsid()
    if os.fork():
        os._exit(0)
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.execve(argv[0], argv, env if env is not None else os.environ)


if __name__ == "__main__":
    script = sys.argv[2]
    if not os.path.isabs(script):
        script = os.path.join(HERE, script)
    detach(sys.argv[1], [script, *sys.argv[3:]])
