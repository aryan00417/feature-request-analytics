"""
Phase 2 (Option A): rule-based auto-labeling  -- v3

Each sentence gets ONE label, checked in this order:
feature_request -> bug_report -> complaint -> praise -> other

LABELING GUIDELINE (write this in your report):
  feature_request = the user asks for NEW or CHANGED functionality
                    ("add dark mode", "bring back the widget", "let me download").
  NOT a feature request: asking for lower prices or fewer ads, nostalgia,
  or a bug the user wants fixed.
"""
import re

# ---- Feature requests (high-precision patterns) ----
_VERBS = r"(add|make|bring|include|allow|let|give|put|enable|release|support|remove|change|improve|restore|create|offer)"

FEATURE_PATTERNS = [
    rf"\b(plz|pls|please)\b.{{0,25}}\b{_VERBS}\b",
    r"\bi wish\b",
    r"\bwish (it|there|they|you|spotify|we|i could)\b",
    r"\bwould be (great|nice|good|awesome|amazing|helpful|better|perfect|cool|useful)\b",
    rf"\b(can|could|will|would) you (please )?{_VERBS}\b",
    r"\bi('d| would) (like|love) (to see|it if|you to|a|an|some|more)\b",
    r"\bi want (a|an|the|to be able|you to|more|an option)\b",
    r"\bwe (need|want)\b",
    r"\bneeds? (a|an|an option|option|features?|two|three|to add|to include|more (features?|options?|control|settings?|ways?))\b",
    r"\bi request\b", r"\brequest (you|spotify|to|for)\b", r"\bfeature request\b",
    r"\bbring (it |them |this )?back\b",
    r"\bshould (really )?(add|include|allow|support|let|offer|be able to|be added|be possible)\b",
    r"\b(should|could|must) have (a|an|the option|more|some|feature|features|the ability)\b",
    r"\b(add|adding|include|enable|allow|give) (an?|the|us|me) (option|feature|button|way|ability|setting|toggle|mode)\b",
    r"\bno (option|way|ability|feature|button|setting) (to|for)\b",
    r"\b(lack|lacks|lacking|missing)( of)? (a |an |the )?(\w+ )?(option|feature|button|setting|mode|support|function)\b",
    rf"\bhope (you|they|spotify|devs?|developers) (will |can |could )?{_VERBS}\b",
        rf"\bhope (you|they|spotify|devs?|developers) (will |can |could )?{_VERBS}\b",
    r"\b(wonder|wondering) if (there('s| is| are)?|you|they|it)\b.{0,40}\b(feature|option|way|setting|add|could|can)\b",
    r"\bis there (a|any) (way|option|feature|setting|plan)\b",
    r"\bany (way|plans?) to\b",
    r"\bshould be (required|optional|an option)\b",
]


# Mentions of money/ads without naming a feature -> probably a complaint, not a request
PRICING_GUARD = r"\b(ads?|advertisements?|adverts?|price|prices|pricing|cheaper|expensive|cost|costs|dollars?|money)\b"
FEATURE_NOUN = r"\b(feature|option|button|mode|setting|widget|support|ability|toggle)\b"
# "let me disable ads" asks for a control, so it is NOT blocked by the pricing guard
CONTROL_VERBS = r"\b(let|allow|give) (me|us|users)\b|\b(disable|turn off|hide|toggle|opt out)\b|\boption to\b"

# Sentences that look like requests but are not (see labeling guideline)
NOT_A_REQUEST = [
    r"\bneeds? (some |a lot of |a major |major |serious |more )?(work|fixing|fix|improvements?|love|attention)\b",
    r"\bwish\b.{0,40}\b(stop|quit)\b",
]
# nostalgia ("I wish it was like it used to be") is a complaint unless they ask to bring something back
NOSTALGIA = r"\bused to\b|\byears? ago\b|\bhow it was\b"
BRING_BACK = r"\bbring (it |them |this )?back\b|\brestore\b|\bplease\b|\bplz\b"

BUG_PATTERNS = [
    r"\b(crash(es|ed|ing)?|freez(e|es|ing)|frozen|bugs?|buggy|glitch(es|y)?|errors?|broken|laggy|lagging|stutter(s|ing)?)\b",
    r"\b(not|n't|never|stopped|stops|won'?t|will not|doesn'?t|does not|didn'?t|can'?t|cannot|unable)\b.{0,12}"
    r"\b(work(ing)?|load(ing)?|open(ing)?|start|play(ing)?|sync(ing)?|connect(ing)?|appear|show(ing)?|remember|log ?in|update)\b",
    r"\bfails? to\b|\bfailed to\b",
]

COMPLAINT_PATTERNS = [
    r"\b(hate|terrible|awful|worst|horrible|useless|waste|disappointed|disappointing|annoying|frustrating|"
    r"slow|expensive|ripoff|scam|poor|bad|nonsense|ruin(s|ed)?|mad|sucks?)\b",
    r"\b(ads?|advertisements?|adverts?|premium|pay|paying|paid|money|free|forced|forces|force (me|us|you|people|users|payment)|limit(s|ed)?|"
    r"restrict\w*|price|subscription|dollars?|cheaper|cost|costs)\b",
]

PRAISE_PATTERNS = [
    r"\b(love|loved|great|awesome|amazing|excellent|fantastic|perfect|best|good|nice|wonderful|brilliant|superb|"
    r"smooth|easy to use|helpful|useful|enjoy|enjoys|enjoyed|cool|favou?rites?|recommend\w*|fun|discover(ed)?)\b",
    r"\bi like\b|\blike(d)? it\b|\b5 stars?\b",
]


def _any(patterns, text):
    return any(re.search(p, text) for p in patterns)


def is_feature_request(s: str) -> bool:
    if not _any(FEATURE_PATTERNS, s):
        return False
    if re.search(PRICING_GUARD, s) and not re.search(FEATURE_NOUN, s) and not re.search(CONTROL_VERBS, s):
        return False
    if _any(NOT_A_REQUEST, s):
        return False
    if re.search(NOSTALGIA, s) and not re.search(BRING_BACK, s):
        return False
    return True


def label_sentence(sentence: str) -> str:
    s = sentence.lower()
    if is_feature_request(s):
        return "feature_request"
    if _any(BUG_PATTERNS, s):
        return "bug_report"
    if _any(COMPLAINT_PATTERNS, s):
        return "complaint"
    if _any(PRAISE_PATTERNS, s):
        return "praise"
    return "other"