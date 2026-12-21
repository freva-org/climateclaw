import pytest

from climateclaw.tools.code.safety_check import check_code_safety


@pytest.mark.parametrize(
    "code",
    [
        "%pip install xarray",
        "%matplotlib inline",
        "%%bash\nls -la",
        "%%writefile out.txt\nhello",
        "!pip install x",
        "!ls",
        "!rm -rf /",
        "! ls",
        "!!ls",
        "x = 1\n    %timeit x + 1",
        "for f in files:\n    !cat {f}",
    ],
)
def test_magic_and_shell_lines_are_blocked(code):
    violation = check_code_safety(code)
    assert violation is not None
    assert violation.rule_id == "jupyter_magic_or_shell"


@pytest.mark.parametrize(
    "code",
    [
        'print("db=%.1f K | nbins=%4d"\n      % (db, nbins))',
        'msg = ("a=%s"\n       % (a,))',
        'msg = ("a=%s"\n       % x)',
        "y = (a\n     % 3)",
        "ok = (a\n      != 3)",
        "if (x\n    != y):\n    pass",
        "print('Hello World!')",
        "s = '%d' % 5",
    ],
)
def test_python_operators_at_line_start_are_allowed(code):
    assert check_code_safety(code) is None
