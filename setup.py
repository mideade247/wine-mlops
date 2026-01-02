from setuptools import setup, find_packages

setup(
    name="wine-mlops",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "fastapi>=0.104.1",
        "uvicorn>=0.24.0",
        "scikit-learn>=1.3.2",
        "pandas>=2.1.3",
        "joblib>=1.3.2",
        "pydantic>=2.5.0",
    ],
)