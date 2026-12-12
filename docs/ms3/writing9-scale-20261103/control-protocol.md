# Prepared independent Gemini control

The paid control is pending, not running. `ms3.scale_gemini` wraps the original `ms3.bounded_gemini.main` in a private source snapshot. It changes only funding checks and progress persistence. The assessor, full official retrieval context, model/fallback, output limit, parsing checks and retry behavior remain unchanged.

The wrapper verifies the exact original comparison and resume provenance manifests and every required original `shared/` source hash. Two currently changed application files are reconstructed from the matching Git history in the private snapshot; production source files are not reverted. The snapshot contains the frozen Qwen artifact checksums and locked 16 test rows, but no Qwen test predictions are provided to Gemini.

Before any authentication or provider request it requires:

- Actual fresh historical-job and credit reviews, including unbilled costs and retained previous control spending.
- A verified 4 USD cap within the cumulative 50 USD allowance, with at least 10 USD in remaining daily credits and an additional unallocated dollar under the cumulative estimate.
- The development-selected, actually updated Qwen checkpoint and the unchanged 16 families.
- Complete hashes of the original assessor, current metering wrapper, candidate artifacts and funding evidence.

It rechecks the funding evidence before each provider attempt. Existing ledgers and start markers cannot be reset. Failure or incomplete control output remains recorded and cannot become a favorable model comparison. Progress and final receipts are written only to the existing private MS3 bucket prefix. Tokens are read by the original CLI helper at runtime and are not saved or printed by the wrapper.

The private snapshot is staged locally, but deliberately lacks the three files that authorize execution: `reviewed-budget.json` with real new evidence, `fresh-control-plan.json` with its hash, and the compatibility `comparison-plan.json` retaining prior allowances. Synthetic unit-test fixtures must never be copied into those execution files.

After the real review, run from the snapshot using its own package sources:

```sh
python -m ms3.scale_gemini --root . --check-only
python -m ms3.scale_gemini --root .
```

`--check-only` does not authenticate or call a provider. A successful unit test is not a real budget review or completed control. The final prediction, ledger and completion artifacts must be downloaded and hash-verified before `ms3.qwen_scale_select --stage compare`. Both models require all 16 valid outputs, and the registered paired-interval, absolute/relative gain and per-criterion regression gates still apply.
