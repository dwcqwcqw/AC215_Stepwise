"""Deterministic provider responses for the real Stepwise HTTP and browser paths."""

from types import SimpleNamespace

from services.api import main as api
from shared import qwen_flow, research_scorer
from shared.gemini import ModelUnavailable
from tests.support.rubric import fixture

CHECKPOINT = "9a0348f147fe4fce580bcbb38bafc282f820c11affbf24e27da520a17582b77f"
FAILURE_MARKER = "Test provider unavailable."
DRAFT = """A city's digital services and libraries both widen access to essential resources. The city should fund accessible digital services while keeping libraries available to residents.

A digital application portal saves time for people who work during council office hours. For example, a resident can submit a permit application from home and track its progress without making two trips. Clear instructions, translation and mobile access would help more people use the service. Public funding can deliver these changes across multiple departments.

Libraries reach residents who cannot rely on a computer or the internet at home. A branch near a bus route can offer public computers and help residents complete the same applications. Libraries also support reading groups, study spaces and community classes. Those services matter in neighborhoods with few affordable places to study or meet other people.

The city should improve its most frequently used digital services first and pair the rollout with library support. Staff could help visitors complete the new forms and report common problems to the council. The city could measure which tasks people complete without help and which still need in-person support. Those results would guide the next spending decision, while preserving an alternative for residents who cannot use the portal.

Both investments make public services easier to reach. A modest digital expansion, combined with continued library access, gives residents practical ways to participate in city life. The council should review usage before shifting funding between them again. It should publish these findings so that residents can comment on the next budget."""
POSITION = "The city should fund accessible digital services while keeping libraries available to residents."


def score(prompt, essay):
    return {
        "mode": "modernbert_moe_finetuned", "model": "answerdotai/ModernBERT-base",
        "scores": {"TR": 6.5, "CC": 7.0, "LR": 7.0, "GRA": 7.5},
        "target_blind": True, "actual_encoder_finetune_selected": True,
        "checkpoint_sha256": CHECKPOINT, "training_run_id": "z6r59g8o",
    }


def generate(system, payload, schema, temperature):
    receipt = {"provider": "Test fixture", "response_id": "test-response"}
    if "requirements" in payload:
        return {
            "essay": DRAFT, "position_sentence": POSITION, "requirement_notes": [],
            "title": "Balancing digital services and public libraries",
        }, receipt

    if FAILURE_MARKER in payload["essay"]:
        raise ModelUnavailable("Test generation provider temporarily unavailable. Please retry.")
    criteria = {}
    evidence = payload["essay_evidence"]
    for code in qwen_flow.CRITERIA:
        references = [item for item in payload["official_rubric_evidence"] if item["criterion"] == code]
        criteria[code] = {
            "title": "Develop concrete support",
            "rationale": "This passage states a position. A specific example would develop the reasoning.",
            "higher_band_gap": "Develop the reasoning with a relevant example.",
            "next_step": "Explain a practical effect with a specific example.",
            "essay_evidence_id": evidence[0]["evidence_id"],
            "standard_id": next(item["standard_id"] for item in references if item["kind"] == "band_descriptor"),
            "examples": [
                {
                    "before_evidence_id": item["evidence_id"],
                    "after": "Providing public computer access helps residents submit forms outside office hours.",
                    "reason": "This connects the proposal to a practical effect.",
                    "kind": "refinement",
                }
                for item in evidence[:payload["revision_examples_per_criterion"]]
            ],
            "subcriteria": {
                item["subcriterion_id"]: {
                    "judgment": "develop", "explanation": "Connect the claim to its practical effect.",
                    "essay_evidence_id": evidence[0]["evidence_id"],
                }
                for item in references if item["kind"] == "subcriterion"
            },
        }
    return {"overall_feedback": "Support the main argument with a specific example.", "criteria": criteria}, receipt


def install(patch):
    """Replace only the provider calls and index boundary."""
    patch.setenv("STEPWISE_SCORING_FLOW", "qwen-gemini-v1")
    patch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    patch.setattr(api, "active_index", lambda: {"collection": "test-rubric", "points": 359, "index_id": "test-index"})
    patch.setattr(api, "database", lambda: SimpleNamespace(count=lambda *args, **kwargs: SimpleNamespace(count=359)))
    patch.setattr(api, "research_score", score)
    patch.setattr(research_scorer, "numeric_artifact_status", lambda: {"scorer_format": "modernbert-moe-v1"})
    patch.setattr(qwen_flow, "assessment_context", lambda _: fixture()[1])
    patch.setattr(qwen_flow, "research_score", score)
    patch.setattr(qwen_flow, "generate", generate)
