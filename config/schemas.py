# schemas.py - pydantic models that all agents share
# basically the "contract" so every agent outputs the same shape of data

from pydantic import BaseModel, Field
from typing import Optional
from datetime import date


class ForecastRecord(BaseModel):
    # one row per item-store-date from the forecaster
    item_id: str
    store_id: str
    date: date
    predicted_sales: float = Field(ge=0)
    model_used: str  # e.g. "xgboost", "prophet", "arima"


class UncertaintyRecord(BaseModel):
    # prediction intervals from the uncertainty agent
    item_id: str
    store_id: str
    date: date
    point_forecast: float = Field(ge=0)
    lower_80: float
    upper_80: float
    lower_95: float
    upper_95: float
    confidence_score: float = Field(ge=0, le=1)  # 0 = very uncertain, 1 = very confident


class PlannerRecord(BaseModel):
    # inventory decision for one item-store combo
    item_id: str
    store_id: str
    current_inventory: float
    reorder_point: float
    order_quantity: float = Field(ge=0)
    safety_stock: float = Field(ge=0)
    policy_used: str  # "sQ" or "sS"
    should_order: bool
    reasoning: str


class CriticRecord(BaseModel):
    # critic's review of forecasts and plans
    item_id: str
    store_id: str
    date: date
    shock_detected: bool
    shock_type: Optional[str] = None  # "holiday", "weather", "trend_break", None
    forecast_acceptable: bool
    plan_acceptable: bool
    recommendation: str  # "accept", "revise_forecast", "revise_plan"
    reasoning: str


class AgentState(BaseModel):
    # this gets passed through the langgraph pipeline
    # each agent fills in its section
    item_id: str
    store_id: str
    horizon_days: int = 28

    forecasts: list[ForecastRecord] = []
    uncertainties: list[UncertaintyRecord] = []
    plans: list[PlannerRecord] = []
    critic_reviews: list[CriticRecord] = []

    revision_count: int = 0
    final_decision: str = ""  # llm summary goes here
