"""Check the local Compose stack through the same gateway the browser uses."""

import argparse
import json
import os
from pathlib import Path

from ms3.verify_moe_release import call, digest, feedback_checks, gemini_models, require, verified_score

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/ms3/demo-request.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true", help="Skip billable Gemini calls")
    parser.add_argument("--url", default=os.getenv("STEPWISE_URL",
                        f"http://localhost:{os.getenv('STEPWISE_WEB_PORT', '8080')}"))
    args = parser.parse_args()
    sample = json.loads(SAMPLE.read_text())
    ready, ready_id = call(args.url, "/api/ready")
    require(ready["status"] == "ready" and ready["points"] == 359
            and ready["scorer"]["scorer_format"] == "modernbert-moe-v1",
            "Expected the complete official rubric index and ModernBERT MoE")
    result, score_id = call(args.url, "/api/research-score", sample)
    scores = verified_score(result)
    receipt = {
        "status": "passed", "scope": "local_score" if args.score_only else "live_vertex",
        "rubric_points": ready["points"], "checkpoint_sha256": result["checkpoint_sha256"],
        "scores": scores, "request_ids": {"ready": ready_id, "score": score_id},
    }
    if not args.score_only:
        feedback, feedback_id = call(args.url, "/api/feedback/stream", sample)
        feedback_models = feedback_checks(feedback, sample["essay"], scores)
        generated, generation_id = call(args.url, "/api/model-essay/stream", {
            "prompt": sample["prompt"], "source_essay": sample["essay"], "target_band": 7,
        })
        require(generated["status"] == "generated_and_independently_checked",
                "Missing independently checked reference essay")
        text = generated["essay"]
        history = generated["revision_history"]
        final_scores = verified_score(generated["evaluation"])
        require(1 <= len(history) <= 2 and all(item["target_blind"] for item in history)
                and history[-1]["essay_sha256"] == digest(text)
                and history[-1]["scores"] == final_scores
                and 250 <= generated["word_count"] == len(text.split()) <= 450,
                "Returned essay does not match the final target-blind check")
        final_check, audit_id = call(args.url, "/api/research-score", {
            "prompt": sample["prompt"], "essay": text,
        })
        require(verified_score(final_check) == final_scores, "Final independent rescore differs")
        receipt.update({
            "feedback_models": feedback_models,
            "generation_models": gemini_models(generated["generation_calls"]),
            "generated_feedback_models": feedback_checks(generated["commentary"], text, final_scores),
            "reference_scores": final_scores, "drafts_checked": len(history),
        })
        receipt["request_ids"].update(feedback=feedback_id, generation=generation_id, audit=audit_id)
    output = ROOT / "runtime/artifacts"
    output.mkdir(parents=True, exist_ok=True)
    destination = output / ("score-verification.json" if args.score_only else "verification.json")
    summary = json.dumps(receipt, indent=2) + "\n"
    destination.write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
