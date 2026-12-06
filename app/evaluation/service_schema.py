import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.evaluation.scenario_schema import VehicleScenario, VehicleStep
from app.services.contracts import SERVICE_INPUTS, ServiceName


class ExpectedService(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: ServiceName
    args: dict[str, Any]
    status: Literal["ok", "clarify", "unavailable"]
    source: str
    data: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_args(self):
        SERVICE_INPUTS[self.name].model_validate(self.args)
        return self


class ServiceStep(VehicleStep):
    expected_services: list[ExpectedService] = Field(default_factory=list)


class ServiceScenario(VehicleScenario):
    category: Literal[
        "compound", "service_boundary", "service_recovery", "service_choice"
    ]
    steps: list[ServiceStep] = Field(min_length=1)
    fixture: Literal["standard", "weather_timeout", "route_choice"] = "standard"


def load_service_scenarios(path: Path) -> list[ServiceScenario]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))

    if not isinstance(raw, list):
        raise ValueError("service 用例文件必须是一个 JSON 数组")

    cases = [ServiceScenario.model_validate(item) for item in raw]
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("service 用例 ID 不能重复")

    return cases
