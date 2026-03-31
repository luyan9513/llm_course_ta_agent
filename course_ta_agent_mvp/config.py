from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

LAB_ROOT = PROJECT_ROOT / "lab"
SLIDES_ROOT = PROJECT_ROOT / "slides"
MATERIALS_ROOT = PROJECT_ROOT / "materials"
CACHE_PATH = PROJECT_ROOT / "data" / "course_index.json"
CHAT_HISTORY_PATH = PROJECT_ROOT / "data" / "chat_history.json"
ENV_PATH = PROJECT_ROOT / ".env"
UPLOAD_EXTENSIONS = ("pdf", "md", "txt", "py")

DEFAULT_HISTORY_LIMIT = 8
DEFAULT_TOP_K = 6
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
