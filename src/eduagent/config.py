"""EduAgent configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings

load_dotenv()


class Settings(BaseSettings):
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    model: str = Field(default="gpt-4o-mini", alias="EDUAGENT_MODEL")
    temperature: float = Field(default=0.7, alias="EDUAGENT_TEMPERATURE")
    db_path: Path = Field(default=Path("eduagent.db"), alias="EDUAGENT_DB_PATH")

    model_config = {"populate_by_name": True}


def get_settings() -> Settings:
    return Settings()
