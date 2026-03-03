from pathlib import Path
from setuptools import find_packages, setup

HERE = Path(__file__).parent
LONG_DESCRIPTION = (HERE / "README.md").read_text(encoding="utf-8")

setup(
    name="swing-scanner",
    version="0.1.0",
    description="AI-powered NSE Swing Market Scanner — Data Ingestion Engine",
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    author="Swing Scanner Team",
    python_requires=">=3.10",
    packages=find_packages(exclude=["tests*"]),
    install_requires=[
        "yfinance>=0.2.36",
        "pandas>=2.1.0",
        "numpy>=1.26.0",
        "pytz>=2024.1",
        "pyarrow>=14.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "pytest-mock>=3.12.0",
            "ruff>=0.3.0",
            "mypy>=1.8.0",
        ],
        "api":       ["fastapi>=0.109.0", "uvicorn[standard]>=0.27.0", "pydantic>=2.6.0"],
        "ml":        ["lightgbm>=4.2.0", "xgboost>=2.0.0", "scikit-learn>=1.4.0"],
        "dashboard": ["streamlit>=1.30.0", "plotly>=5.18.0"],
    },
)
