"""Shared validation options, independent of propagation and observation products."""

from pydantic import BaseModel, ConfigDict


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
