from functools import partial
from unittest.mock import patch

from app.agent.graph import build_agent
from app.evaluation.scenario_runner import run_scenario
from app.evaluation.service_fixtures import (
    fetch_fixed_route,
    fetch_fixed_weather,
    fetch_weather_timeout,
)
from app.evaluation.service_schema import ServiceScenario


def run_service_scenario(case: ServiceScenario) -> dict:
    build = partial(build_agent, enable_services=True)
    fetchers = {
        "standard": fetch_fixed_weather,
        "weather_timeout": fetch_weather_timeout,
        "route_choice": fetch_fixed_route,
    }

    with (patch.dict("os.environ", {"CABINPILOT_MAP_PROVIDER": "osm"}),
          patch("app.services.providers.fetch", fetchers[case.fixture])):
        return run_scenario(case, build=build)
