import os
import logging
from dotenv import load_dotenv

# Load environment variables from a local .env file
load_dotenv()

# Setup console logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("rbac_rag")

# API Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Role Hierarchy Definition
# Higher integers represent higher security clearance levels.
ROLE_HIERARCHY = {
    "Guest": 1,
    "Analyst": 2,
    "Manager": 3,
    "Admin": 4
}

def is_authorized(user_role: str, required_role: str) -> bool:
    """
    Compares two roles using the hierarchy mapping.
    Returns True if the user's role has equal or higher clearance than required.
    """
    user_level = ROLE_HIERARCHY.get(user_role, 1)
    required_level = ROLE_HIERARCHY.get(required_role, 1)
    return user_level >= required_level
