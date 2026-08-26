"""Import-hygiene guards.

These are the regression tests that stop a plotting or analysis layer creeping
back into the core. An eager ``__init__.py`` that imports every subpackage drags
matplotlib and PIL into any import of the package — including pure-XGBoost work
that needs neither — so the root package resolves subpackages lazily instead.

Each check runs in a **subprocess**. By the time pytest reaches this file its
own ``sys.modules`` is polluted by every other test, so an in-process
assertion would be meaningless.
"""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

PLOTTING_MODULES = ("matplotlib", "umap", "PIL", "seaborn")

CORE_MODULES = (
    "nfml.data",
    "nfml.models",
    "nfml.train.workflow",
    "nfml.train.xgboost",
    "nfml.train.kfold",
    "nfml.predict.pipeline",
    "nfml.predict.inference",
    "nfml.generate",
    "nfml.utils.io",
)


def _run(code: str) -> subprocess.CompletedProcess:
    """Execute a snippet in a clean interpreter."""
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=REPO_ROOT,
    )


class TestNoPlottingStack:
    def test_no_plotting_in_core(self):
        """Importing the whole core must not load any plotting library."""
        modules = ", ".join(repr(m) for m in CORE_MODULES)
        names = ", ".join(repr(m) for m in PLOTTING_MODULES)
        result = _run(f"""
import sys
for mod in [{modules}]:
    __import__(mod)
leaked = [m for m in [{names}] if m in sys.modules]
assert not leaked, f"plotting stack leaked into core: {{leaked}}"
print("OK")
""")
        assert result.returncode == 0, result.stderr
        assert "OK" in result.stdout

    @pytest.mark.parametrize("module", CORE_MODULES)
    def test_module_imports_no_plotting(self, module):
        """Each core module individually, so a failure names the culprit."""
        names = ", ".join(repr(m) for m in PLOTTING_MODULES)
        result = _run(f"""
import sys
__import__({module!r})
leaked = [m for m in [{names}] if m in sys.modules]
assert not leaked, f"{module} pulled in {{leaked}}"
print("OK")
""")
        assert result.returncode == 0, result.stderr

    def test_no_plotting_dependency_declared(self):
        """matplotlib, umap-learn and shap are not project dependencies."""
        pyproject = (REPO_ROOT / "pyproject.toml").read_text()
        for name in ("matplotlib", "umap-learn", "shap"):
            assert name not in pyproject, f"{name} is declared in pyproject.toml"


class TestLazyRootImport:
    def test_bare_import_is_light(self):
        """`import nfml` alone pulls in no heavy scientific dependency."""
        result = _run("""
import sys
before = set(sys.modules)
import nfml
new = {m.split('.')[0] for m in set(sys.modules) - before}
heavy = {'torch', 'torch_geometric', 'rdkit', 'pandas', 'sklearn',
         'xgboost', 'skfp', 'optuna'} & new
assert not heavy, f"bare `import nfml` pulled in {heavy}"
print("OK")
""")
        assert result.returncode == 0, result.stderr

    def test_subpackages_resolve_lazily(self):
        result = _run("""
import nfml
for name in ('data', 'models', 'train', 'predict', 'generate', 'utils'):
    assert getattr(nfml, name).__name__ == f'nfml.{name}'
print("OK")
""")
        assert result.returncode == 0, result.stderr

    def test_unknown_attribute_raises(self):
        import nfml

        with pytest.raises(AttributeError):
            nfml.does_not_exist


class TestWorkflowImportStructure:
    def test_workflow_has_no_top_level_package_imports(self):
        """workflow.py keeps every nfml import function-local.

        This avoids a circular-import knot. A stray top-level import would
        not fail loudly, so it needs asserting.
        """
        source = (REPO_ROOT / "nfml" / "train" / "workflow.py").read_text()
        offenders = [
            node.lineno
            for node in ast.parse(source).body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            and "nfml" in ast.dump(node)
        ]
        assert not offenders, f"top-level nfml imports at lines {offenders}"


class TestNoRemovedCode:
    def test_no_legacy_package_references(self):
        """No stale references to the pre-rename package name in code.

        models/xgboost.py is the one intentional exception: it aliases the old
        module path while unpickling bundles saved before the rename, so the
        string there is load-bearing rather than a leftover.
        """
        offenders = []
        for path in (REPO_ROOT / "nfml").rglob("*.py"):
            if path.name == "xgboost.py" and path.parent.name == "models":
                continue
            for i, line in enumerate(path.read_text().splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#") or '"""' in stripped:
                    continue
                if "lcdl" in stripped:
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{i}")
        assert not offenders, f"legacy package references: {offenders}"

    def test_mlp_is_gone(self):
        """No MLP model family survives.

        EnhancedModel's ``self.mlp`` prediction head is a legitimate part of
        that architecture and is not the removed model family.
        """
        import nfml.models as models

        for name in ("MLPModel", "MLPClassifier", "MLPRegressor", "MLPConfig"):
            assert not hasattr(models, name), f"{name} still exported"

    def test_removed_workflow_is_gone(self):
        """run_full_xgboost_workflow was dropped in Stage 3 (zero callers)."""
        import nfml.train as train

        with pytest.raises(AttributeError):
            train.run_full_xgboost_workflow
