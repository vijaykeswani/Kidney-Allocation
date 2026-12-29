"""
Study wording that changes between study iterations.

The approved IRB text has several places where one of three phrasings is chosen per iteration
("make these judgments" / "want to make these judgments" / "think these judgments should be made").
Set STUDY_FRAMING to "make", "want" or "should" (environment variable) to switch ALL of them at once:
the intro screen before the model, the end-of-study survey, and anything else that reads FRAMING.
Default: "want".
"""
import os

_FRAMINGS = {
    "make": dict(
        judge="make these judgments",                       # "how you, specifically, [make these judgments]"
        process="you use",                                  # "the decision process [you use]"
        would_judge="you would make judgments",             # "the way [you would make judgments] as a member of the board"
        kind="actual",                                      # "your [actual] decision process"
        choice="you would make",                            # survey: "what choice [you would make]"
    ),
    "want": dict(
        judge="want to make these judgments",
        process="you want to use",
        would_judge="you would want to make judgments",
        kind="desired",
        choice="you want to make",
    ),
    "should": dict(
        judge="think these judgments should be made",
        process="you believe should be used",
        would_judge="you think judgments should be made",
        kind="desired",
        choice="you think should be made",
    ),
}

NAME = os.environ.get("STUDY_FRAMING", "want").strip().lower()
if NAME not in _FRAMINGS:
    NAME = "want"
FRAMING = _FRAMINGS[NAME]
