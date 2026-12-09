"""The structured output of the information extraction, as Pydantic models.

The same models give the JSON schema sent to the LLM (so it can only answer in this shape, with
values from the fixed lists below) and validate its answer.
"""
from typing import Literal

from pydantic import BaseModel, Field

Sentiment = Literal["positive", "negative", "neutral"]

# How a company appears in the article
CompanyRole = Literal[
    "subject",      # the article is about this company
    "investor",     # a fund or firm buying or selling its shares
    "competitor",
    "partner",      # client, supplier, partner or counterparty in a deal
    "mentioned",    # cited without a central role
]

EventType = Literal[
    "earnings",                 # quarterly or annual results
    "guidance",                 # outlook or forecast
    "merger_acquisition",
    "analyst_rating",           # upgrade, downgrade, price target
    "institutional_trading",    # funds or insiders buying or selling shares
    "dividend_buyback",
    "product_launch",
    "legal_regulatory",
    "management_change",
    "partnership_contract",
    "macro_geopolitical",
    "stock_price_movement",     # price moves and technical analysis
    "other",
]

RiskType = Literal[
    "market",                   # volatility, demand, interest rates
    "regulatory_legal",
    "geopolitical",
    "operational_supply_chain",
    "financial",                # debt, liquidity, earnings pressure
    "competition",
    "valuation",
    "other",
]

# Every evidence field holds a sentence copied from the article; the code then checks it is really there
EVIDENCE = "an exact quote copied word for word from the article that supports this item"


class CompanyMention(BaseModel):
    name: str = Field(description="company name as written in the article")
    role: CompanyRole
    sentiment: Sentiment = Field(description="impact of this news for the company's investors")
    justification: str = Field(description="one short sentence explaining the sentiment")
    evidence: str = Field(description=EVIDENCE)


class Event(BaseModel):
    type: EventType
    description: str = Field(description="what happened, in at most 12 words")
    evidence: str = Field(description=EVIDENCE)


class Risk(BaseModel):
    type: RiskType
    description: str = Field(description="the risk, in at most 12 words")
    evidence: str = Field(description=EVIDENCE)


class ArticleExtraction(BaseModel):
    companies: list[CompanyMention]
    events: list[Event]
    risks: list[Risk] = Field(description="only risks the article states; empty if it states none")


def inline_json_schema(model):
    """JSON schema of a Pydantic model with every $ref replaced by its definition:
    some providers do not resolve references in a response schema."""
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(definitions[node["$ref"].split("/")[-1]])
            return {key: resolve(value) for key, value in node.items()}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve(schema)
