from setuptools import find_packages, setup
from typing import List

HYPHEN_E_DOT = '-e .'

def get_requirements(file_path: str) -> List[str]:
    requirements = []
    with open(file_path, "r", encoding="utf-8") as file_obj:
        requirements = [req.strip() for req in file_obj.read().splitlines() if req.strip()]

    if HYPHEN_E_DOT in requirements:
        requirements.remove(HYPHEN_E_DOT)

    return requirements

setup(
    name="MLprojects",
    version='0.0.1',
    author="Ayush",
    author_email='ayush9838502403@gmail.com',
    packages=find_packages(),
    install_requires=get_requirements('requirements.txt')
)
