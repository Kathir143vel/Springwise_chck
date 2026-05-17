"""Project Structure and Code Content Validator.

Checks PEP8 file/folder names, project structure, and .py file code quality using AST.
Outputs summary and detailed checks. Uses loguru for structured logging.
"""

import ast
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StructureValidator:
    """Validates project directory structure and naming conventions."""

    PEP8_REGEX = re.compile(r"^[a-z0-9_]+(\.[a-z0-9]+)?$")
    ALLOWED_EXTENSIONS_IN_ROOT = {
        ".md",
        ".gitignore",
        ".yaml",
        ".yml",
        ".toml",
        ".cfg",
    }
    EXCLUDED_DIRS = {
        ".git",
        "__pycache__",
        ".venv",
        ".mypy_cache",
        ".pytest_cache",
        ".github",
        ".custom_hooks",
        "config_modules",
        ".vscode",
        "prompts",
        "scraping",
        "notebook",
    }
    ALLOWED_DOTFILES = {
        ".secrets.baseline",
        ".pre-commit-config.yaml",
        ".flake8",
        ".gitignore",
        ".editorconfig",
        ".pylintrc",
        ".env",
        ".yml",
        ".python-version",
        "README.md",
    }

    def __init__(self, root_path: str = ".") -> None:
        """Initialize with project root.

        Args:
            root_path: Base path to start checks.
        """
        self.root_path = root_path

    def is_pep8_compliant(self, name: str) -> bool:
        """Check if name is PEP8-compliant.

        Args:
            name: File or folder name.

        Returns:
            True if compliant, False otherwise.
        """
        return bool(self.PEP8_REGEX.match(name))

    def validate_names(self) -> List[Dict[str, Any]]:
        """Find files/folders not conforming to PEP8.

        Returns:
            List of issue dicts.
        """
        issues = []
        try:
            for dirpath, dirnames, filenames in os.walk(self.root_path):
                dirnames[:] = [d for d in dirnames if d not in self.EXCLUDED_DIRS]
                for dirname in dirnames:
                    if not self.is_pep8_compliant(dirname):
                        issues.append(
                            {
                                "type": "folder",
                                "path": os.path.join(dirpath, dirname),
                            }
                        )
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    # Exempt allowed dotfiles at root level
                    if (
                        Path(dirpath).resolve() == Path(self.root_path).resolve()
                        and filename in self.ALLOWED_DOTFILES
                    ):
                        continue
                    if filename != "__init__.py" and not self.is_pep8_compliant(
                        filename
                    ):
                        issues.append({"type": "file", "path": filepath})
        except Exception as ex:
            issues.append(
                {
                    "type": "error",
                    "path": self.root_path,
                    "msg": f"Error during name validation: {ex}",
                }
            )
        return issues

    def check_empty_folders(self) -> List[str]:
        """Find empty folders in directory tree.

        Returns:
            List of empty folder paths.
        """
        empty_folders = []
        try:
            for dirpath, dirnames, filenames in os.walk(self.root_path):
                dirnames[:] = [d for d in dirnames if d not in self.EXCLUDED_DIRS]
                if not dirnames and not filenames:
                    empty_folders.append(dirpath)
        except Exception as ex:
            empty_folders.append(f"[Error] {self.root_path} : {ex}")
        return empty_folders

    def check_unorganized_files(self) -> List[str]:
        """Detect misplaced data files in project root.

        Returns:
            List of file paths.
        """
        misplaced_files = []
        try:
            root = Path(self.root_path)
            for file in root.glob("*"):
                if (
                    file.is_file()
                    and file.suffix not in self.ALLOWED_EXTENSIONS_IN_ROOT
                ):
                    if file.suffix in [
                        ".csv",
                        ".json",
                        ".txt",
                        ".pdf",
                        ".xlsx",
                        ".ipynb",
                    ]:
                        misplaced_files.append(str(file))
        except Exception as ex:
            misplaced_files.append(f"[Error] {self.root_path} : {ex}")
        return misplaced_files

    def run_all_checks(self) -> Dict[str, List[Any]]:
        """Run all structure checks.

        Returns:
            Dict of all results.
        """
        return {
            "naming_issues": self.validate_names(),
            "empty_folders": self.check_empty_folders(),
            "unorganized_files": self.check_unorganized_files(),
        }

    @staticmethod
    def print_summary(results: Dict[str, List[Any]]) -> None:
        """Print summary of structure validation.

        Args:
            results: Output of run_all_checks().
        """
        sys.stdout.write("\n🔍 Project Structure Validation Summary:\n")
        if results["naming_issues"]:
            sys.stdout.write("❌ [Naming Issues]\n")
            for issue in results["naming_issues"]:
                if issue.get("type") == "error":
                    sys.stdout.write(f"\t - Error: {issue['msg']}\n")
                else:
                    sys.stdout.write(f"\t - {issue['type']}: {issue['path']}\n")
        else:
            sys.stdout.write("✅ All file names are PEP8-compliant.")

        if results["empty_folders"]:
            sys.stdout.write("\n❌ [Empty Folders]\n")
            for folder in results["empty_folders"]:
                sys.stdout.write(f"\t - {folder}\n")
        else:
            sys.stdout.write("\n✅ No empty folders found.\n")

        if results["unorganized_files"]:
            sys.stdout.write("\n❌ [Misplaced Files in Root]\n")
            for file in results["unorganized_files"]:
                sys.stdout.write(f"\t - {file}\n")
        else:
            sys.stdout.write("✅ No misplaced files in root.\n")


class FileLevelValidator(ast.NodeVisitor):
    """Validates Python code for class/function/try/logging standards using AST."""

    EXCLUDED_DIRS = {
        ".git",
        "__pycache__",
        ".venv",
        ".mypy_cache",
        ".pytest_cache",
        ".github",
        ".custom_hooks",
        "config_modules",
        ".venv",
        "prompts",
        "scraping",
        "notebook",
    }

    def __init__(self) -> None:
        """Set up class state for .py analysis."""
        self.has_class = False
        self.functions_outside_class: list[dict] = []
        self.found_try = False
        self.has_logger_in_except = False
        self.current_class = ""

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Mark class found and traverse methods."""
        self.has_class = True
        self.current_class = node.name
        self.generic_visit(node)
        self.current_class = ""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Track top-level functions not inside classes."""
        if not self.current_class:
            self.functions_outside_class.append(
                {"function": node.name, "line": node.lineno}
            )
        self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> None:
        """Detect try-except blocks and logger usage."""
        self.found_try = True
        for handler in node.handlers:
            if any(self._is_logging_call(stmt) for stmt in handler.body):
                self.has_logger_in_except = True
        self.generic_visit(node)

    def _is_logging_call(self, stmt: ast.stmt) -> bool:
        """Detect if AST statement is a logger call.

        Args:
            stmt: AST statement node.

        Returns:
            True if logger called, else False.
        """
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            func = stmt.value.func
            if isinstance(func, ast.Attribute):
                return func.attr in {
                    "debug",
                    "info",
                    "warning",
                    "error",
                    "critical",
                }
        return False

    @staticmethod
    def validate_py_file(filepath: Path) -> Dict[str, Any]:
        """Validate a .py file for required standards.

        Args:
            filepath: Path to .py file.

        Returns:
            Dict of found issues.
        """
        print(filepath)
        if filepath.parts[-1] != "__init__.py":
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    source = f.read()
                tree = ast.parse(source, filename=str(filepath))
            except SyntaxError as e:
                return {
                    "file": str(filepath),
                    "error": f"SyntaxError: {e}",
                }
            except Exception as e:
                return {
                    "file": str(filepath),
                    "error": f"Read/Parse error: {e}",
                }

            validator = FileLevelValidator()
            validator.visit(tree)
            return {
                "file": str(filepath),
                "has_class": validator.has_class,
                "functions_outside_class": validator.functions_outside_class,
                "has_try": validator.found_try,
                "has_logger_in_except": validator.has_logger_in_except,
            }
        else:
            return {
                "file": str(filepath),
                "has_class": True,
                "functions_outside_class": [],
                "has_try": True,
                "has_logger_in_except": True,
            }

    @staticmethod
    def print_summary(result: Dict[str, Any]) -> None:
        """Print linter-style lines for .py issues.

        Args:
            result: Dict returned by validate_py_file.
        """
        if "error" in result:
            sys.stdout.write(f"[ERROR] {result['error']}\n")
            return

        if not result["has_class"]:
            sys.stdout.write(f"{result['file']}:\n\t- No classes found in the file.\n")

        if result["functions_outside_class"]:
            for issue in result["functions_outside_class"]:
                sys.stdout.write(f"{result['file']}:{issue['line']}:1:\n")
                sys.stdout.write(f"\t- '{issue['function']}' (not inside a class).\n")

        if not result["has_try"]:
            sys.stdout.write(
                f"{result['file']}:\n\t- No try-except found anywhere in the file.\n"
            )
        elif not result["has_logger_in_except"]:
            sys.stdout.write(
                f"{result['file']}:\n\t- No log call found inside any except block.\n"
            )


if __name__ == "__main__":
    structure_validator = StructureValidator(root_path=".")
    structure_results = structure_validator.run_all_checks()
    StructureValidator.print_summary(structure_results)

    failed = (
        structure_results["naming_issues"]
        or structure_results["empty_folders"]
        or structure_results["unorganized_files"]
    )

    # Run AST/content validator for every .py file
    py_files = list(Path(".").rglob("*.py"))
    ast_failed = False
    sys.stdout.write("\n🔍 Code Content (AST) Validator:\n")
    for py_file in py_files:
        if os.path.dirname(py_file) in FileLevelValidator.EXCLUDED_DIRS:
            continue
        elif any(excl in py_file.parts for excl in FileLevelValidator.EXCLUDED_DIRS):
            continue
        result = FileLevelValidator.validate_py_file(py_file)
        FileLevelValidator.print_summary(result)
        if (
            "error" in result
            or not result.get("has_class")
            or result.get("functions_outside_class")
            or not result.get("has_try")
            or not result.get("has_logger_in_except")
        ):
            ast_failed = True
    if not ast_failed:
        sys.stdout.write("✅ All checks passed!\n")

    # Exit codes: 1 = structure fail, 2 = ast fail, 3 = both
    if failed and ast_failed:
        sys.exit(3)
    elif failed:
        sys.exit(1)
    elif ast_failed:
        sys.exit(2)
    else:
        sys.exit(0)
