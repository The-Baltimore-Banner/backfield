"""The agate-api prod image must install every third-party dependency of backfield-cli.

The builder stage installs ``backfield-cli`` with ``--no-deps``, so each third-party package
that the CLI needs must come from another line of that stage: by name, or as a declared
dependency of a package that the stage installs with its dependencies. When a dependency is
missing, the image builds and the APIs start, but the CLI command that needs it fails at run
time. That happened once with ``pyshp`` and ``backfield boundaries load-tiger``.

The test reads the Dockerfile and the package ``pyproject.toml`` files. It builds nothing.
"""

from __future__ import annotations

import re
import shlex
import tomllib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DOCKERFILE = _REPO_ROOT / "apps" / "agate-api" / "Dockerfile"


def _name(requirement: str) -> str:
    """The normalized project name of a requirement string, such as ``pyshp>=2.3.1,<3``."""
    name = re.split(r"[\s<>=!~\[;,(]", requirement.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


def _dependencies(package_dir: Path) -> list[str]:
    data = tomllib.loads((package_dir / "pyproject.toml").read_text(encoding="utf-8"))
    return list(data.get("project", {}).get("dependencies", []))


def _stage(dockerfile_text: str, name: str) -> str:
    match = re.search(rf"^FROM .* AS {name}\b", dockerfile_text, re.M)
    assert match is not None, f"no {name} stage"
    remainder = dockerfile_text[match.end() :]
    following = re.search(r"^FROM ", remainder, re.M)
    return remainder[: following.start()] if following else remainder


def _pip_installs(stage_text: str) -> list[tuple[bool, list[str]]]:
    """Each ``uv pip install`` of the stage: (with dependencies, its arguments)."""
    joined = stage_text.replace("\\\n", " ")
    installs = []
    for command in re.split(r"&&|\n", joined):
        tokens = shlex.split(command.replace("RUN ", " ", 1))
        if tokens[:3] != ["uv", "pip", "install"]:
            continue
        flags = {token for token in tokens[3:] if token.startswith("-")}
        arguments = [token for token in tokens[3:] if not token.startswith("-")]
        installs.append(("--no-deps" not in flags, arguments))
    return installs


def _available_in_builder(stage_text: str) -> tuple[set[str], set[str]]:
    """Names the builder stage installs, and the workspace packages it installs without deps."""
    available: set[str] = set()
    without_dependencies: set[str] = set()
    for with_dependencies, arguments in _pip_installs(stage_text):
        for argument in arguments:
            if argument.startswith("/app/"):
                package_dir = _REPO_ROOT / argument.removeprefix("/app/")
                package = _name(
                    tomllib.loads((package_dir / "pyproject.toml").read_text())["project"]["name"]
                )
                available.add(package)
                if with_dependencies:
                    available.update(_name(dep) for dep in _dependencies(package_dir))
                else:
                    without_dependencies.add(package)
            else:
                available.add(_name(argument))
    return available, without_dependencies


def _missing_cli_dependencies(dockerfile_text: str) -> list[str]:
    available, _ = _available_in_builder(_stage(dockerfile_text, "builder"))
    cli = [_name(dep) for dep in _dependencies(_REPO_ROOT / "packages" / "backfield-cli")]
    return sorted(dep for dep in cli if not dep.startswith("backfield-") and dep not in available)


def test_the_builder_installs_backfield_cli_without_its_dependencies() -> None:
    # The premise of this file. If the CLI is installed with its dependencies, this file can go.
    _, without_dependencies = _available_in_builder(
        _stage(_DOCKERFILE.read_text(encoding="utf-8"), "builder")
    )
    assert "backfield-cli" in without_dependencies


def test_the_prod_image_installs_every_third_party_dependency_of_the_cli() -> None:
    assert _missing_cli_dependencies(_DOCKERFILE.read_text(encoding="utf-8")) == []


def test_a_dependency_missing_from_the_builder_is_found() -> None:
    text = _DOCKERFILE.read_text(encoding="utf-8")
    without_rich = re.sub(r'uv pip install --system "rich[^"]*"[^\n]*\n', "", text)
    assert without_rich != text, "the builder no longer installs rich by name; update this test"

    assert "rich" in _missing_cli_dependencies(without_rich)
