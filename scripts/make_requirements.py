from importlib.metadata import PackageNotFoundError, version

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "shap", "torch",
            "joblib", "fastapi", "uvicorn", "pydantic", "httpx", "transformers", "sentence-transformers",
            "chromadb", "rank-bm25", "langchain-text-splitters", "accelerate"]
lines = ["--extra-index-url https://download.pytorch.org/whl/cpu"]
for p in PACKAGES:
    try:
        lines.append(f"{p}=={version(p).split('+')[0]}")
    except PackageNotFoundError:
        print("not installed:", p)
open("requirements.txt", "w").write("\n".join(lines) + "\n")
print("wrote requirements.txt with", len(lines) - 1, "pinned packages")