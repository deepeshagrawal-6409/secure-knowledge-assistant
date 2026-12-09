"""Server-side API key authentication and team resolution."""

from dataclasses import dataclass
from typing import Optional

from app.config import API_KEYS


class AuthError(Exception):
    """Raised when an API key is missing, invalid, or revoked."""

    def __init__(self, detail: str = "Unauthorized") -> None:
        super().__init__(detail)
        self.status_code = 401
        self.detail = detail


@dataclass(frozen=True)
class AuthContext:
    """Authenticated caller identity resolved strictly on the server."""

    team: str
    allowed_teams: tuple[str, ...]


def authenticate_api_key(api_key: Optional[str]) -> AuthContext:
    """Validate an API key and return its server-resolved AuthContext.

    Args:
        api_key: Raw API key from request header or MCP transport context.

    Returns:
        AuthContext containing the resolved team and allowed document team tags.

    Raises:
        AuthError: With status_code 401 if key is missing, unknown, or revoked.
    """
    if not api_key or not isinstance(api_key, str):
        raise AuthError("Missing API key")

    token = api_key.strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()

    record = API_KEYS.get(token)
    if not record or not record.get("active", False):
        raise AuthError("Invalid or revoked API key")

    team = str(record["team"])
    allowed = ("all",) if team == "general" else (team, "all")
    return AuthContext(team=team, allowed_teams=allowed)
