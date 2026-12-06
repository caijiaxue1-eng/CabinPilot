from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
Choice = Annotated[int, Field(strict=True, ge=1, le=5)]
Limit = Annotated[int, Field(strict=True, ge=1, le=5)]
Category = Literal["charging_station", "parking", "cafe", "restaurant", "fuel"]


class ServiceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RouteInput(ServiceInput):
    origin: Text
    destination: Text
    waypoints: list[Text] = Field(default_factory=list, max_length=3)
    origin_choice: Choice | None = None
    destination_choice: Choice | None = None


class PlacesInput(ServiceInput):
    query: Text | None = None
    near: Text | None = None
    category: Category | None = None
    near_choice: Choice | None = None
    limit: Limit = 5

    @model_validator(mode="after")
    def check_query(self):
        if self.category and not self.near:
            raise ValueError("附近类别查询需要一个明确地点")
        if not self.query and not self.category:
            raise ValueError("请填写地点名称或选择附近类别")
        if self.near_choice and not self.near:
            raise ValueError("候选编号需要对应的附近地点")
        return self


class WeatherInput(ServiceInput):
    location: Text
    location_choice: Choice | None = None


class NewsInput(ServiceInput):
    topic: Text | None = None
    limit: Limit = 5


class WebInput(ServiceInput):
    query: Text
    limit: Limit = 5


ServiceName = Literal["plan_route", "search_places", "get_weather", "get_news", "search_web"]

SERVICE_INPUTS: dict[str, type[ServiceInput]] = {
    "plan_route": RouteInput,
    "search_places": PlacesInput,
    "get_weather": WeatherInput,
    "get_news": NewsInput,
    "search_web": WebInput,
}
