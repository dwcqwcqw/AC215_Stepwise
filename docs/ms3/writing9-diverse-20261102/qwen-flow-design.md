# Conditional Qwen / Gemini product flow

Implementation is staged in `shared/qwen_flow.py` and disabled in production until an actual fine-tuned Qwen checkpoint passes the registered quality gate. The current ModernBERT mixture is a separate research control, not the Qwen product model.

1. Qwen sees exactly the question and the user's original essay and returns TR, CC, LR and GRA numeric estimates. The target, site feedback, IDs and reference scores never enter its input.
2. Gemini receives these fixed scores, original-text evidence and the official criterion definitions/descriptors. It writes detailed coaching and exact original-text revisions. Its output schema cannot award scores, and the server attaches the original Qwen scores.
3. After target selection, Gemini writes a reference essay that follows the user's original or overridden stance and ideas.
4. Qwen independently checks this essay through the same two-field scoring interface, without the target or previous scores. If any criterion differs from its writing target profile by more than half a band, Gemini may revise once using the differences and official guidance, then Qwen checks again.
5. The final response contains the **last** checked essay and its matching Qwen score receipt, hash and revision history. Gemini explains that exact final essay. The UI displays actual estimates, even if they miss the requested target.

A small Writing9-label comparison cannot prove official IELTS examiner accuracy. No unbounded revision loop, target-achievement guarantee, hidden Gemini rescoring, or replacement of Qwen by the research encoder is allowed. Production activation additionally requires CPU checkpoint parity, real end-to-end provider calls, smoke tests, and a fresh balance review with daily operation funds retained.

The unit tests validate score immutability, evidence IDs, cross-criterion citation rejection, target-blind scorer calls, bounded revisions and final-version consistency. These tests do not constitute real provider or deployment verification.
