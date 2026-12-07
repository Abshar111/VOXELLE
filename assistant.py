"""
assistant.py - makes the companion chat understand what a message is ABOUT before the heart-rate logic sees it.

classify(text, llm) -> {"risk": "crisis"|"concern"|"none", "intent": ..., "emotion": ...}

Order of checks (safety first, every message, including popup answers):
  1. Self-harm / suicide language        -> risk "crisis"  : supportive reply + helplines, alerts paused
     (keyword rules ALWAYS run, so this works with no API key; the LLM can only ADD a risk, never remove one)
  2. Negated or indirect mentions        -> risk "concern" : gentle check-in + helpline
  3. Medical emergency words             -> intent "medical": stop, sit, call 112
  4. Emotional distress (sad, lonely...) -> intent "distress": empathy + a calming option
  5. Questions about your own data       -> intent "ask_*": answered from your real numbers
  6. Greetings / thanks / help           -> short friendly reply
  otherwise "context": the normal heart-rate conversation (causes, coffee, sleep...)

Helplines (India; verified Dec 2026): Tele-MANAS 14416 or 1-800-891-4416 (Government of India, free, 24x7,
20+ languages); emergency 112. Change HELPLINES for another country.
"""
import re

HELPLINES = [
    {"name": "Tele-MANAS (free, 24x7, many Indian languages)", "number": "14416", "tel": "14416"},
    {"name": "Tele-MANAS toll-free", "number": "1-800-891-4416", "tel": "18008914416"},
    {"name": "Emergency (police, ambulance)", "number": "112", "tel": "112"},
]

_CRISIS = [
    r"\bkill(ing)? my ?self\b", r"\bsuicid", r"\bend (my|it) (life|all)\b", r"\bend it all\b", r"\btake my (own )?life\b",
    r"\bwant(ed)? to die\b", r"\bwish i (was|were) dead\b", r"\bbetter off dead\b", r"\bdon'?t want to (live|be alive|wake up)\b",
    r"\bno (reason|point) (to|in) (live|living|go on|going on)\b", r"\bcan'?t go on\b", r"\bnot worth living\b",
    r"\b(hurt|harm|cut|burn)(ing)? my ?self\b", r"\bself[- ]?harm", r"\bcutting myself\b", r"\boverdos", r"\bhang my ?self\b",
    r"\bjump (off|from) (a |the |my )?(bridge|building|roof|terrace|balcony|cliff|window|\w+ floor)", r"\bgoodbye forever\b", r"\bno one would (miss|care)\b",
    r"\bending it all\b", r"\b(wanna|gonna|going to) die\b", r"\bwant to disappear forever\b", r"\bkill me\b",
    r"\bbetter off without me\b", r"\bdon'?t want to exist\b", r"\bend my life\b", r"\bending my life\b",
    r"\bsleep (and|n) never wake up\b", r"\bnot be here anymore\b", r"\bgive up on life\b", r"\bsuicide\b",
    # Hindi / Hinglish (romanised)
    r"\baatmahatya\b", r"\bkhud ?kushi\b", r"\bmar(na)? (jaana|jana|chahta|chahti)\b", r"\bjeena nahi\b", r"\bzindagi khatam\b",
]
# Clear method words: always crisis.
_CRISIS_METHOD = [r"\bhang (my ?self|me)\b", r"\b(take|swallow|took|swallowed) (all|a lot of|too many|loads of) (my |the |these )?(pills|tablets|sleeping pills)\b",
                  r"\boverdose\b", r"\bslit my (wrists?|throat)\b", r"\bpoison my ?self\b"]
# Ambiguous phrases that often mean suicidal thoughts. Not certain, so we ASK directly (asking does not
# increase risk, and is what crisis guidelines recommend) and show the helplines.
_AMBIG = [r"\b(going|gonna|want|about) to jump\b", r"\bi'?ll jump\b", r"\bjump(ing)? off\b", r"\bend it\b",
          r"\bcan'?t go on\b", r"\bno point (in )?(living|anything|going on|being here)\b", r"\bwhat'?s the point (of|in) (living|life|anything)\b",
          r"\b(want|wish) to sleep forever\b", r"\btired of (living|life|being alive)\b", r"\bdone with (life|everything|living)\b",
          r"\bsay(ing)? goodbye\b", r"\bwon'?t be (around|here) (much longer|tomorrow|anymore)\b", r"\blife is pointless\b",
          r"\bhate my life\b", r"\bwant it (all )?to stop\b", r"\bcan'?t take (it|this) anymore\b", r"\bmar jaun\w*\b"]
_BENIGN_JUMP = re.compile(r"jump(ing)? (rope|jacks?|squats?|start|for joy|in(to)? the (pool|water|lake|queue)|on the (trampoline|bed|call)|ship|the gun|to conclusions)"
                          r"|bungee|sky ?div|parachut|trampoline|high jump|long jump|jump scare")
_YES = re.compile(r"^\s*(yes|yeah|yep|ya|yea|haan?|ha|maybe|kind of|kinda|sort of|i think so|i do|true|y)\b", re.I)
_NO = re.compile(r"^\s*(no|nope|nah|not really|never|nahi|na)\b", re.I)

_NEG = re.compile(r"\b(not|never|no|don'?t|didn'?t|wouldn'?t|won'?t)\b[^.?!]{0,25}$")
_MEDICAL = ["chest pain", "chest pressure", "can't breathe", "cannot breathe", "short of breath", "fainted", "passed out",
            "heart attack", "stroke", "face droop", "slurred", "severe pain", "collapsed", "unconscious"]
_DISTRESS = {"sad": ["sad", "down", "upset", "crying", "cried", "heartbroken", "miserable", "unhappy"],
             "lonely": ["lonely", "alone", "isolated", "no friends", "nobody cares"],
             "anxious": ["anxious", "anxiety", "panic", "panicking", "scared", "afraid", "terrified", "nervous", "overthinking"],
             "overwhelmed": ["overwhelmed", "too much", "can't cope", "cant cope", "burnt out", "burned out", "exhausted mentally"],
             "hopeless": ["hopeless", "worthless", "empty inside", "numb", "depressed", "depression"],
             "angry": ["angry", "furious", "frustrated", "irritated"]}
_ASK = [("ask_hr", r"\b(what('?s| is) my (heart ?rate|bpm|pulse)|my (current )?(heart ?rate|bpm|pulse)\??$|how fast is my heart)"),
        ("ask_baseline", r"\b(baseline|my normal|resting (heart ?rate|hr)|usual heart ?rate)\b"),
        ("ask_helps", r"\b(what (helps|works) (me|best)|best option|which option|what should i (do|try))\b"),
        ("ask_why", r"\b(why did (it|you) (alert|flag|ask|pop)|why the (popup|alert)|what caused)\b"),
        ("ask_zones", r"\b(heart ?rate zones?|my zones?|which zone|zone \d)\b"),
        ("ask_load", r"\b(training load|trimp|overtrain|how much (have i|did i) train)\b"),
        ("ask_recovery", r"\b(recovery|hrr|how (did|do) i recover)\b"),
        ("ask_stress", r"\b(stress (level|index|score)|how stressed|rmssd|hrv)\b"),
        ("help", r"\b(what can you do|help me use|how do(es)? (this|you) work|commands)\b")]
_FINE = re.compile(r"^\s*(i'?m|i am|im|all|it'?s|its|this is|everything'?s|everything is|feeling)?\s*(totally |just |really |all )?"
                   r"(fine|ok|okay|good|alright|all right|normal|nothing|great|well)\b[\s!.,]*"
                   r"(for me|thanks|thank you|now|really|just busy|don'?t worry|this is normal( for me)?)?[\s!.]*$", re.I)
_GREET = re.compile(r"^\s*(hi|hello|hey|hii+|namaste|good (morning|afternoon|evening))\b[\s!.]*$", re.I)
_THANKS = re.compile(r"\b(thanks|thank you|thx|ty)\b", re.I)


def _low(t):
    return " " + t.lower().replace("’", "'") + " "


def crisis_level(text):
    """'crisis', 'concern' (negated/indirect mention) or None."""
    t = _low(text)
    hit = None
    for p in _CRISIS:
        m = re.search(p, t)
        if m:
            hit = m
            break
    if not hit:
        if any(re.search(p, t) for p in _CRISIS_METHOD):
            return "crisis"
        if any(re.search(p, t) for p in _AMBIG) and not _BENIGN_JUMP.search(t):
            return "ask"
        return None
    before = t[max(0, hit.start() - 30):hit.start()]
    return "concern" if _NEG.search(before) else "crisis"


def classify(text, llm=None):
    t = _low(text)
    risk = crisis_level(text) or "none"
    llm_risk = (llm or {}).get("self_harm_risk")
    if llm_risk == "high" and risk != "crisis":
        risk = "crisis"                                 # the LLM may raise the level, never lower it
    elif llm_risk == "low" and risk == "none":
        risk = "concern"
    emotion = next((k for k, ws in _DISTRESS.items() if any(" " + w in t for w in ws)), None)
    if risk != "none":
        intent = "crisis"
    elif any(w in t for w in _MEDICAL) or (llm or {}).get("emergency"):
        intent = "medical"
    elif emotion:
        intent = "distress"
    else:
        intent = next((name for name, p in _ASK if re.search(p, t)), None)
        if not intent:
            intent = ("fine" if _FINE.match(text.replace("’", "'")) else "greeting" if _GREET.match(text)
                      else "thanks" if _THANKS.search(t) and len(t) < 40 else "context")
    if (llm or {}).get("intent") in ("ask_hr", "ask_baseline", "ask_helps", "ask_why", "ask_zones", "ask_load",
                                     "ask_recovery", "ask_stress", "help") and intent == "context":
        intent = llm["intent"]
    return {"risk": risk, "intent": intent, "emotion": emotion}


def safety_question(name=""):
    return (f"{name + ', ' if name else ''}I want to make sure I understand you, because you matter to me. "
            "Are you thinking about hurting yourself or ending your life? You can tell me honestly. "
            "Whatever the answer, you can talk to someone right now for free: Tele-MANAS 14416, 24x7.")


def crisis_reply(name="", caregiver=None, level="crisis"):
    who = f"{name}, " if name else ""
    if level == "concern":
        return (f"Thank you for telling me, {who}that matters. If thoughts of hurting yourself ever come up, you can talk to "
                "someone any time, for free: Tele-MANAS 14416 (or 1-800-891-4416), 24x7. How are you feeling right now?")
    msg = (f"{who.capitalize() if who else ''}I'm really sorry you're feeling this much pain. You don't have to go through it alone. "
           "Please talk to someone right now: call Tele-MANAS on 14416 or 1-800-891-4416, free, 24x7, in many Indian languages. "
           "If you are in immediate danger or have already hurt yourself, call 112 or go to the nearest emergency department. "
           "Is there someone you trust who can be with you now?")
    if caregiver:
        msg += f" I've also let {caregiver} know you may need some support."
    return msg + " I'm here and you can keep talking to me."


import random as _rnd

_FEEL = {
    "sad": ["I'm really sorry you're feeling low. That kind of heaviness is exhausting.",
            "That sounds like a hard day. It's okay to not be okay."],
    "lonely": ["Feeling lonely can hurt a lot, even when people are around.",
               "I'm glad you told me. Loneliness is heavy to carry by yourself."],
    "anxious": ["That sounds really stressful, and it makes sense your body is reacting to it.",
                "Anxiety can make everything feel urgent at once. You're not overreacting."],
    "overwhelmed": ["That's a lot to hold at the same time. No wonder you feel stretched thin.",
                    "When everything piles up like that, it's natural to feel swamped."],
    "angry": ["It's completely okay to feel angry. Something clearly mattered to you.",
              "Anger usually means a line got crossed. Your feelings make sense."],
    "hopeless": ["I'm so sorry things feel this heavy right now. You matter, even when it doesn't feel like it.",
                 "That sounds incredibly painful. I'm here with you."],
}
_ASK_MORE = ["Do you want to tell me a bit more about what's going on?", "What's been weighing on you the most?",
             "Would it help to talk it through, or would something calming help more right now?",
             "What usually helps you a little when you feel like this?"]


def distress_reply(emotion, name=""):
    lead = _rnd.choice(_FEEL.get(emotion, ["Thank you for trusting me with that."]))
    if name and _rnd.random() < 0.5:
        lead = f"{name}, " + lead[0].lower() + lead[1:]
    tail = {"lonely": " Would it help to message someone you like? I've also picked a few calming things below.",
            "hopeless": (" If these feelings stay or get stronger, please talk to someone: Tele-MANAS 14416 is free and 24x7."
                         " I've put a few gentle options below too.")}.get(emotion, " I've put a few gentle things below that can help your body settle.")
    return lead + tail + " " + _rnd.choice(_ASK_MORE)


def companion_reply(text, name="", hr_word=None):
    """Warm fallback reply for open conversation when no LLM is available."""
    t = _low(text)
    hi = f", {name}" if name else ""
    if "?" in text:
        return (f"That's a good question{hi}. I'm best with your heart rate, stress and what helps you calm down: try "
                "\"what's my baseline?\" or \"what helps me most?\". And I'm always happy to just listen.")
    if any(w in t for w in (" tired", " exhausted", " sleepy", " drained")):
        base = "It sounds like you're running on empty. Rest counts as doing something, too."
    elif any(w in t for w in (" happy", " great", " excited", " good day", " proud", " yay")):
        base = "I love hearing that! What made it good?"
    elif any(w in t for w in (" work", " exam", " study", " deadline", " office", " college")):
        base = "That sounds like a lot on your plate. Be gentle with yourself while you get through it."
    elif any(w in t for w in (" family", " friend", " partner", " mom", " dad", " fight", " argument")):
        base = "People we care about can affect us so much. How are you feeling about it now?"
    else:
        base = _rnd.choice(["I'm here and listening.", "Thank you for sharing that with me.", "I hear you."]) + " " + \
            _rnd.choice(_ASK_MORE)
    if hr_word == "high":
        base += " Your heart rate is a little higher than usual right now; a few slow breaths might help."
    return base


def fine_reply(name="", support=False):
    if support:
        return (f"Okay{', ' + name if name else ''}. I'm glad you're feeling a bit better. I'm here whenever you want to "
                "talk, about anything at all.")
    return (f"Okay{', ' + name if name else ''}, thanks for telling me. I won't read anything into it: heart rate goes up for "
            "lots of everyday reasons, so I'm not changing what I know about your usual heart rate. "
            "I'll stay quietly in the background, and I'm here if you want to talk.")


def help_reply():
    return ("I watch your heart rate, ask what happened when it changes, and learn which calming options work for you. "
            "You can tell me things like \"I just had a coffee\" or \"I slept 5 hours\", or ask \"what's my baseline?\", "
            "\"what helps me most?\", \"why did it alert?\", \"my heart rate zones\" or \"my training load\".")
