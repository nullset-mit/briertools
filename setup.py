from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class build_py(_build_py):
    excluded_modules = {("briertools.assel", "test")}

    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        return [
            module
            for module in modules
            if (module[0], module[1]) not in self.excluded_modules
        ]


setup(cmdclass={"build_py": build_py})
