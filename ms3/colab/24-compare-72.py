# @title 24 · Gemini with and without RAG · 70 of 72 essays paired
expanded_gemini_receipt = json.loads((expanded_root / "gemini-predictions.json").read_text())
assert expanded_gemini_receipt["inputs_sha256"] == expanded_input_sha
assert expanded_gemini_receipt["model"] == "gemini-3.8-flash"
assert expanded_gemini_receipt["requested_per_arm"] == 72
assert expanded_gemini_receipt["budget"]["worst_case_cumulative_usd"] <= 50

gemini_arms = ("Gemini + RAG", "Gemini no RAG")
gemini_scores = expanded_gemini_receipt["predictions"]
assert all(set(gemini_scores[arm]).issubset(expanded_ids) for arm in gemini_arms)
matched_index = [i for i, row_id in enumerate(expanded_ids)
                 if all(gemini_scores[arm].get(row_id, {}).get("prediction") is not None for arm in gemini_arms)]
matched_ids = [expanded_ids[i] for i in matched_index]
matched_n = len(matched_ids)
assert matched_n == expanded_gemini_receipt["matched"] and matched_n > 0

matched_y = expanded_y[matched_index]
matched_predictions = {name: scores[matched_index] for name, scores in expanded_predictions.items()}
for arm in gemini_arms:
    matched_predictions[arm] = np.array([
        [gemini_scores[arm][i]["prediction"][c] for c in targeted_criteria] for i in matched_ids
    ])
assert all(p.shape == matched_y.shape and np.isfinite(p).all() for p in matched_predictions.values())
matched_errors = {name: np.abs(p - matched_y) for name, p in matched_predictions.items()}
matched_metrics = {name: moe_metrics(p, matched_y) for name, p in matched_predictions.items()}
matched_draws = np.random.default_rng(215).integers(0, matched_n, size=(20000, matched_n))
matched_pairs = {}
for candidate, baseline in (
    *((c, b) for c in ("Qwen LoRA", "ModernBERT MoE") for b in gemini_arms),
    ("ModernBERT MoE", "ModernBERT MLP"),
    ("Gemini + RAG", "Gemini no RAG"),
):
    gain = matched_errors[baseline] - matched_errors[candidate]
    matched_pairs[f"{candidate} vs {baseline}"] = {
        "Macro MAE gain": float(gain.mean()),
        "Macro gain 95% CI": np.quantile(gain.mean(axis=1)[matched_draws].mean(axis=1), [.025, .975]).tolist(),
        "GRA MAE gain": float(gain[:, 3].mean()),
        "GRA gain 95% CI": np.quantile(gain[:, 3][matched_draws].mean(axis=1), [.025, .975]).tolist(),
    }

matched_table = pd.DataFrame.from_dict({
    name: {"Macro MAE": m["macro_mae"], **m["criterion_mae"],
           "≤5.5": m["band_mae"]["low"], "6–7": m["band_mae"]["mid"], "≥7.5": m["band_mae"]["high"]}
    for name, m in matched_metrics.items()
}, orient="index")
display(Markdown(f"### Six systems on {matched_n}/72 matched Writing9 essays"))
display(matched_table.sort_values("Macro MAE").round(3))
display(Markdown("A positive gain means the first model had lower error. Intervals resample whole question families. The Gemini arms used the same scoring instructions and format. The RAG arm also received 69 rubric excerpts."))
paired_frame = pd.DataFrame.from_dict(matched_pairs, orient="index")
for interval in ("Macro gain 95% CI", "GRA gain 95% CI"):
    paired_frame[interval] = paired_frame[interval].map(lambda v: f"[{v[0]:.3f}, {v[1]:.3f}]")
display(paired_frame.round(3))

fig72, axes72 = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
colors72 = ["#007f76", "#336b9a", "#956b42", "#6e5489", "#66717e", "#b2a497"]
matched_table[["TR", "CC", "LR", "GRA"]].T.plot.bar(ax=axes72[0], rot=0, legend=False, color=colors72)
matched_table[["≤5.5", "6–7", "≥7.5", "Macro MAE"]].T.plot.bar(ax=axes72[1], rot=0, color=colors72)
axes72[0].set(title="Errors by IELTS criterion", ylabel="MAE in band points")
axes72[1].set(title="Errors by reference band and overall")
for axis in axes72:
    axis.grid(axis="y", alpha=.2)
axes72[1].legend(fontsize=8, ncols=2)
fig72.suptitle(f"Frozen Stepwise checkpoints vs Gemini 3.8 Flash · {matched_n} paired essays")
fig72.savefig(expanded_root / "matched-mae.png", dpi=160)
plt.show()

matched_result = {
    "planned": 72, "matched": matched_n, "input_sha256": expanded_input_sha,
    "reference_sha256": expanded_reference_sha, "reference": "Writing9 site scores",
    "metrics": matched_metrics, "paired": matched_pairs,
    "prediction_files_sha256": expanded_summary["prediction_files_sha256"],
    "gemini_api_allowance_usd": expanded_gemini_receipt["additional_api_allowance_usd"],
    "cumulative_allowance_with_reserves_usd": (
        expanded_gemini_receipt["budget"]["prior_with_reserves_usd"]
        + expanded_gemini_receipt["additional_api_allowance_usd"]
    ),
}
bench.write_json(expanded_root / "matched-comparison.json", matched_result)
print(f"Saved comparison · {matched_n}/72 matched essays")
