"""Settings loaded from the environment (.env), plus fixed constants and paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
ME_DIR = ROOT_DIR / "me"
LOGS_DIR = ROOT_DIR / "logs"

MAX_ATTEMPTS = 3

# Free-tier requests-per-minute per model (AI Studio, verified Nov 2026).
#   gemini-4-hydrogen      5 RPM / 250K TPM /  20 RPD
#   gemini-3.5-flash-lite 15 RPM / 250K TPM / 500 RPD
KNOWN_MODEL_RPM: dict[str, int] = {
    "gemini-4-hydrogen": 5,
    "gemini-3.5-flash-lite": 15,
}
# A model we have no numbers for is paced at the strictest free-tier limit.
DEFAULT_RPM = 5

# Upper bound on the server-suggested wait before the single 429 retry.
MAX_RETRY_DELAY_S = 60.0
# Fixed wait before the single 503 (server overloaded) retry; 503s carry no suggested delay.
UNAVAILABLE_RETRY_DELAY_S = 8.0
# Per-request HTTP timeout.
REQUEST_TIMEOUT_S = 90.0

MOCK_CRITIC_LABEL = "MOCK_ALWAYS_REJECT (control-flow test)"


class ConfigError(RuntimeError):
    """A required environment variable is missing or malformed."""


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    actor_model: str
    critic_model: str
    actor_reasoning_effort: str | None
    critic_reasoning_effort: str | None
    actor_rpm: int
    critic_rpm: int

    def models_info(self, critic_label: str | None = None) -> dict[str, str | None]:
        """What goes into the `models` field of every audit entry (never the key)."""
        return {
            "actor": self.actor_model,
            "actor_reasoning_effort": self.actor_reasoning_effort,
            "critic": critic_label or self.critic_model,
            "critic_reasoning_effort": None if critic_label else self.critic_reasoning_effort,
        }

    def rpm_by_model(self) -> dict[str, int]:
        """RPM per model name. If both roles share a model, they share its (stricter) budget."""
        rpm: dict[str, int] = {self.actor_model: self.actor_rpm}
        rpm[self.critic_model] = min(rpm.get(self.critic_model, self.critic_rpm), self.critic_rpm)
        return rpm


def rpm_for_model(model: str, override: str | None = None) -> int:
    """RPM for pacing: an explicit override wins, then the known table, then DEFAULT_RPM."""
    if override:
        try:
            value = int(override)
        except ValueError as exc:
            raise ConfigError(f"RPM override must be a positive integer, got {override!r}") from exc
        if value <= 0:
            raise ConfigError(f"RPM override must be a positive integer, got {override!r}")
        return value
    return KNOWN_MODEL_RPM.get(model, DEFAULT_RPM)


def _optional(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return value or None


def _required(name: str) -> str:
    value = _optional(name)
    if value is None:
        raise ConfigError(f"Missing required environment variable {name} (see .env.example)")
    return value


def load_settings(env_file: Path | None = ROOT_DIR / ".env") -> Settings:
    """Read settings from the process environment, after loading `.env` if it exists."""
    if env_file is not None:
        load_dotenv(env_file, override=False)
    actor_model = _required("ACTOR_MODEL")
    critic_model = _required("CRITIC_MODEL")
    critic_effort = os.getenv("CRITIC_REASONING_EFFORT")
    return Settings(
        base_url=_required("LLM_BASE_URL"),
        api_key=_required("LLM_API_KEY"),
        actor_model=actor_model,
        critic_model=critic_model,
        actor_reasoning_effort=_optional("ACTOR_REASONING_EFFORT"),
        # Unset -> "low" (the documented default); set but empty -> omit the parameter.
        critic_reasoning_effort="low" if critic_effort is None else (critic_effort.strip() or None),
        actor_rpm=rpm_for_model(actor_model, _optional("ACTOR_RPM")),
        critic_rpm=rpm_for_model(critic_model, _optional("CRITIC_RPM")),
    )
