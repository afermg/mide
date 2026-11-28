import nox

PYTHON_VERSIONS = ["3.11", "3.12", "3.13", "3.14"]

nox.options.default_venv_backend = "uv"


def sync(session: nox.Session, group: str, *options: str) -> None:
    session.run_install(
        "uv",
        "sync",
        "--locked",
        "--active",
        "--no-default-groups",
        "--group",
        group,
        *options,
    )


@nox.session(python=PYTHON_VERSIONS)
def tests(session: nox.Session) -> None:
    """Test the installed package."""
    sync(session, "test", "--no-editable", "--extra", "numba")
    session.run("pytest", "-q", *session.posargs)


@nox.session(python=PYTHON_VERSIONS)
def mypy(session: nox.Session) -> None:
    """Type-check the package under each supported Python version."""
    sync(session, "typing")
    session.run("mypy", "src/mide", *session.posargs)


@nox.session(python="3.14")
def lint(session: nox.Session) -> None:
    """Check Python formatting and lint rules."""
    sync(session, "lint", "--no-install-project")
    session.run("ruff", "format", "--check", ".")
    session.run("ruff", "check", ".")
