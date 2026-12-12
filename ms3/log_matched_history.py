"""Publish verified historical aggregates separately from the new cloud run."""
import argparse
import json
from pathlib import Path


def publish(record):
    import wandb
    assert record["status"] == "historical_colab_result"
    assert record["locked"] == 72 and record["matched"] == 70
    assert record["new_4096_modernbert_moe"] == "pending"
    columns = ["model", "macro_mae", "TR", "CC", "LR", "GRA", "low", "mid", "high"]
    rows = [[name, *(values[c] for c in columns[1:])]
            for name, values in record["results"].items()]
    with wandb.init(entity="bel472-kkr", project="stepwise-ms3", id="hist72v1",
                    resume="never", job_type="historical-evaluation", group="ms3-matched-cloud",
                    name="writing9-72-colab-historical-comparison",
                    config={k: v for k, v in record.items() if k != "results"},
                    settings=wandb.Settings(base_url="https://api.forge.coreweave.com",
                                            disable_git=True)) as run:
        table = wandb.Table(columns=columns, data=rows)
        run.log({"historical_matched_comparison": table,
                 "historical_macro_mae": wandb.plot.bar(table, "model", "macro_mae",
                     title="Historical comparison on 70 matched essays")})
        print("WANDB_HISTORICAL_URL", run.url, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    publish(json.loads(args.receipt.read_text()))
