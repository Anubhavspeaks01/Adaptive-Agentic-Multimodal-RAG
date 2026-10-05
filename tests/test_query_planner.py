"""Tests for Query Planning and Modality Routing (Milestone 3)."""

from agent.planner import QueryPlanner
from ingestion.schemas import ModalityType


def test_query_planner_modality_detection():
    planner = QueryPlanner()

    # Table question
    plan_table = planner.create_plan("What was the enterprise growth rate in Table 4?")
    assert ModalityType.TABLE in plan_table.required_modalities
    assert "Table 4" in plan_table.target_tables

    # Figure / Chart question
    plan_chart = planner.create_plan("Examine Figure 3 to determine the quarterly revenue trend.")
    assert ModalityType.IMAGE in plan_chart.required_modalities
    assert "Figure 3" in plan_chart.target_figures

    # Cross-modal comparison
    plan_comp = planner.create_plan("Compare Q4 revenue on page 8 with Figure 2.")
    assert 8 in plan_comp.target_pages
    assert len(plan_comp.sub_queries) >= 2
    assert plan_comp.reasoning_intent == "cross_modal_comparison"


def test_query_planner_entities():
    planner = QueryPlanner()
    plan = planner.create_plan("What is the FY24 Q3 revenue for LoRA Transformer models?")
    assert any("FY24" in e for e in plan.target_entities)
    assert any("Q3" in e for e in plan.target_entities)
    assert any("LoRA" in e or "Transformer" in e for e in plan.target_entities)
