import os

PROXY_BASE = os.environ.get("PROXY_BASE_URL", "http://localhost:9099")
API_KEY = os.environ.get("PROXY_API_KEY", "sk-any")
MODEL = os.environ.get("PROXY_MODEL", "gpt-4o")
MODELS = os.environ.get("TEST_MODELS", MODEL).split(",")
IMAGE_URL = os.environ.get(
    "TEST_IMAGE_URL",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/481px-Cat03.jpg",
)

PASS = "✓"
FAIL = "✗"
