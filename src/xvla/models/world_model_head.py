"""Latent world-model head and loss (PLAN.md, Stage 2). Not implemented yet.

Planned behaviour: from the action expert's features, predict the frozen vision
encoder's embedding of the camera frame at the end of the executed action chunk
(time t + H). Loss = 1 - cosine similarity against the stop-gradient target,
added to the flow-matching action loss with weight lambda (FLARE-style).
"""
