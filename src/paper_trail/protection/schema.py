from pydantic import BaseModel, ConfigDict, Field


class DeletionSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    deleted_turns: int = Field(ge=0)
    deleted_index_entries: int = Field(ge=0)
