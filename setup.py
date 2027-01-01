"""Включаем штатные YAML в wheel без копирования пользовательских настроек окружения."""
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        super().run()
        destination = Path(self.build_lib) / "llm_client" / "config"
        self.mkpath(str(destination))
        for name in ("models.yaml", "pricing.yaml"):
            self.copy_file(str(Path("config") / name), str(destination / name))


# Набор llm-client[semantic] с NumPy задан в [project.optional-dependencies]
# pyproject.toml. setuptools читает его и при запуске setup.py; не дублируем версии.
setup(cmdclass={"build_py": BuildPy})
