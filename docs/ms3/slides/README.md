# MS3 presentation

[Download the 11-slide English deck](Stepwise_MS3_Presentation.pptx) and read the [speaker notes](speaker-notes.md). Target duration: 15 minutes, then TF Q&A.

The deck uses actual formal receipts, test metrics and screenshots. Slides 3, 5 and 6 contain editable native charts with embedded Excel data. Chart data are rounded to six decimals for portability; full-precision results remain in the source JSON. Screenshots are actual captures, with detail crops for legibility.

All 11 full-slide renders were reviewed. Package, font, layout, chart/workbook and first-party reimport checks passed; [validation receipt](validation.json). The file was not opened in Microsoft PowerPoint as part of validation.

The negative model result is explicit: fine-tuning did not improve held-out agreement, and LR/GRA were constant at 4 in the 96-example test. The main Gemini feedback flow is retained.
