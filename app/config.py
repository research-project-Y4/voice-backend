import os

# Below this, a classifier field is treated as "not confident enough" and can
# trigger a clarifying question instead of a final answer.
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.55"))

# How many clarifying-question rounds a single chat/case can go through
# before the system commits to a best-guess answer regardless of confidence.
MAX_CLARIFICATION_ROUNDS = int(os.getenv("MAX_CLARIFICATION_ROUNDS", "1"))
