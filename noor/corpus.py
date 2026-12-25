"""Synthetic dialogue corpus for Noor.

Generates short Arabic (Iraqi-friendly) + English dialogues in the chat
format the model is trained on:

    <mem>
    ...optional memory lines...
    </mem>
    <user>...
    <assistant>... (or <tool>calc 12*7</tool>)
    <tool>84
    <assistant>12*7 = 84
    <end>

The tool results are produced by the same functions in noor.tools that the
agent uses at runtime, so training and inference always agree.

Design note for a tiny (~1M parameter) model: every intent has a small,
consistent set of answers in the same language as the question, and the
category quotas are balanced so chat / facts / memory are not drowned out by
the much larger space of arithmetic problems.
"""
from __future__ import annotations

import json
import os
import random
from datetime import datetime

from .tools import format_number, remember, forget, safe_calc, render_mem_block, WEEKDAYS_AR

# ------------------------------------------------------------------ vocab pools
NAMES = [
    "علي", "حسين", "أحمد", "محمد", "مصطفى", "كرار", "حيدر", "عباس", "زينب", "فاطمة",
    "مريم", "نور", "سارة", "ليلى", "رنا", "هدى", "يوسف", "عمر", "خالد", "سالم",
    "سجاد", "منتظر", "أمير", "حسن", "مهدي", "رضا", "جعفر", "كاظم", "باسم", "سيف",
    "زهراء", "رقية", "آية", "إسراء", "شهد", "حوراء", "ملاك", "غدير", "بتول", "عبدالله",
    "Ali", "Ahmed", "Hassan", "Sara", "Noor", "Omar", "Zainab", "Mustafa", "Hussain", "Maryam",
    "Layla", "Yusuf", "Khalid", "Salma", "Adam", "Lina",
]

LIKES = [
    "الشاي", "القهوة", "الشاي العراقي", "القهوة العربية", "البيتزا", "البرمجة", "كرة القدم",
    "المطر", "الموسيقى", "السفر", "القراءة", "الطبخ", "الحلويات", "الرسم", "السباحة",
    "الشطرنج", "مشاهدة الأفلام", "المشي", "التصوير", "القطط", "الكلاب", "الآيس كريم",
    "الفواكه", "الشوكولاتة", "العصير", "التمر", "البطيخ", "المانجو", "pizza", "coffee",
    "tea", "football", "music", "reading", "programming", "cats", "chocolate", "travel",
]


def _num(n):
    return format_number(n)


def _pick(rng, seq):
    return seq[rng.randrange(len(seq))]


def _is_ar(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def _pick_lang(rng, ar_list, en_list, question):
    """Pick an answer in the same language as the question."""
    if _is_ar(question):
        return _pick(rng, ar_list)
    return _pick(rng, en_list) if en_list else _pick(rng, ar_list)


# ------------------------------------------------------------------- categories
def gen_greeting(rng):
    groups = [
        (["هلو", "هلا", "مرحبا", "مرحبا بك", "السلام عليكم", "سلام", "هاي"],
         ["هلا بيك! انا نور، شلون اكدر اساعدك؟", "مرحبا! انا نور، تفضل شنو تحتاج؟"], []),
        (["صباح الخير", "صباح النور", "صباحك خير"],
         ["صباح النور! انا نور، شنو تحتاج اليوم؟", "صباح الخير! انا نور، شلون اكدر اساعدك؟"], []),
        (["مساء الخير", "مساء النور", "مساءك خير"],
         ["مساء النور! انا نور، شنو اساعدك؟", "مساء الخير! انا نور، شلون اكدر اساعدك؟"], []),
        (["شلونك", "كيفك", "شلونك اليوم", "كيف حالك", "شلون صحتك", "هاي شلونك", "هلو شلونك",
          "مرحبا شلونك", "شخبارك", "شنو اخبارك"],
         ["انا بخير شكرا لسؤالك! وانت شلونك؟", "الحمد لله بخير، شكرا! شنو تحتاج؟"], []),
        (["hi", "hello", "hey", "hello there", "hi there"],
         [], ["Hello! I am Noor, how can I help you?", "Hi! I am Noor, what can I do for you?"]),
        (["good morning", "good evening", "how are you", "how are you doing"],
         [], ["Good morning! I am Noor, how can I help you today?", "Good evening! How can I help?",
              "I am fine, thanks! How can I help you?"]),
    ]
    qs, ar_rs, en_rs = _pick(rng, groups)
    q = _pick(rng, qs)
    r = _pick_lang(rng, ar_rs, en_rs, q)
    return [], [("user", q), ("assistant", r)]


IDENTITY_AR = [
    "انا نور، وكيل ذكاء اصطناعي مبني من الصفر. عندي نموذج لغوي صغير دربته بنفسي، واكدر استخدم ادوات مثل الحاسبة والذاكرة والوقت.",
    "اسمي نور. انا وكيل AI مبني من الصفر بلغة بايثون ونموذج Transformer صغير دربته على نصوص محادثة.",
    "انا نور، وكيل ذكاء اصطناعي عراقي مبني من الصفر. نموذجي صغير بس حقيقي: يحسب، يتذكر، ويتحچى معاك.",
]
IDENTITY_EN = [
    "I am Noor, an AI agent built from scratch with a small transformer language model and real tools.",
    "My name is Noor. I am a from-scratch AI agent written in Python with NumPy.",
]


def gen_identity(rng):
    ar_qs = ["منو انت", "من انت", "شنو اسمك", "ما اسمك", "شسمك", "عرفني عن نفسك", "عرفني عليك",
             "احچيلي عن نفسك", "منو سوّاك", "من صنعك", "منو مدربك", "شنو انت", "انت شنو", "انت منو",
             "عرفنا بنفسك", "مين انت"]
    en_qs = ["who are you", "what is your name", "what are you", "tell me about yourself",
             "who made you", "who trained you", "what is Noor"]
    q = _pick(rng, ar_qs + en_qs)
    r = _pick_lang(rng, IDENTITY_AR, IDENTITY_EN, q)
    return [], [("user", q), ("assistant", r)]


def gen_not_hermes(rng):
    ar_qs = ["هل انت هرمس", "انت هرمس؟", "هل انت GPT", "انت ChatGPT؟", "هل انت مثل هرمس", "انت نفس هرمس؟"]
    en_qs = ["are you hermes", "are you gpt", "are you chatgpt", "are you like hermes"]
    ar_rs = ["لا، انا نور، مو هرمس ولا GPT. انا وكيل حقيقي مبني من الصفر، نموذجي صغير بس يشتغل بصدق.",
             "اني نور مو هرمس ولا GPT. انا وكيل مبني من الصفر، نموذجي صغير بس حقيقي."]
    en_rs = ["No, I am Noor, a small from-scratch model. I am not GPT or Hermes, but I am a real agent with tools and memory."]
    q = _pick(rng, ar_qs + en_qs)
    r = _pick_lang(rng, ar_rs, en_rs, q)
    return [], [("user", q), ("assistant", r)]


def gen_capabilities(rng):
    ar_qs = ["شنو تكدر تسوي", "ماذا تستطيع ان تفعل", "شنو خدماتك", "شتحچي تسوي", "شنو قدراتك",
             "شلون تكدر تساعدني", "شنو تعرف تسوي", "شساعدني بيه"]
    en_qs = ["help", "what can you do"]
    ar_rs = ["اكدر اساعدك بالحساب (جمع، طرح، ضرب، قسمة)، واتذكر معلوماتك بالذاكرة، واكلك الوقت والتاريخ، واحچي معاك.",
             "عندي حاسبة دقيقة وذاكرة تحفظ اسمك والشي اللي تحبه، واكلك كم الساعة وشنو التاريخ، واحچي بالعربي والانكليزي."]
    en_rs = ["I can calculate math, remember facts about you in memory, tell you the time and date, and chat."]
    q = _pick(rng, ar_qs + en_qs)
    r = _pick_lang(rng, ar_rs, en_rs, q)
    return [], [("user", q), ("assistant", r)]


def gen_math(rng):
    kind = rng.choice(["add", "add", "sub", "sub", "mul", "mul", "div", "div", "pow", "paren", "mix"])
    if kind == "add":
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        if rng.random() < 0.4:
            a, b = rng.randint(100, 999), rng.randint(10, 999)
        expr = f"{a}+{b}"
        word = f"{a} زائد {b}"
    elif kind == "sub":
        a = rng.randint(10, 200)
        b = rng.randint(1, a - 1)
        expr = f"{a}-{b}"
        word = f"{a} ناقص {b}"
    elif kind == "mul":
        a, b = rng.randint(2, 30), rng.randint(2, 30)
        if rng.random() < 0.3:
            a, b = rng.randint(11, 99), rng.randint(2, 9)
        expr = f"{a}*{b}"
        word = f"{a} ضرب {b}"
    elif kind == "div":
        if rng.random() < 0.75:
            b, q = rng.randint(2, 20), rng.randint(2, 20)
            a = b * q
        else:
            a, b = rng.randint(2, 100), rng.randint(2, 12)
        expr = f"{a}/{b}"
        word = f"{a} قسمة على {b}"
    elif kind == "pow":
        a, b = rng.randint(2, 9), rng.randint(2, 4)
        expr = f"{a}^{b}"
        word = f"{a} اس {b}"
    elif kind == "paren":
        a, b, c = rng.randint(2, 20), rng.randint(2, 20), rng.randint(2, 9)
        if rng.random() < 0.5:
            expr = f"({a}+{b})*{c}"
        else:
            expr = f"({a}+{b})*{c}-{rng.randint(1, 20)}"
        word = None
    else:
        a, b, c = rng.randint(2, 20), rng.randint(2, 20), rng.randint(1, 30)
        if rng.random() < 0.5:
            expr = f"{a}*{b}+{c}"
        else:
            expr = f"{a}+{b}*{c}"
        word = None

    lang = rng.choice(["ar", "ar", "ar", "en"])
    if lang == "ar":
        if word and rng.random() < 0.5:
            templates = ["كم {w}", "احسب {w}", "شنو ناتج {w}", "كم يساوي {w}", "حل {w}", "كم يكون {w}", "احسبلي {w}"]
            q = _pick(rng, templates).format(w=word)
        else:
            templates = ["كم {e}", "احسب {e}", "شنو ناتج {e}", "كم يساوي {e}", "حل {e}", "احسبلي {e}",
                         "{e} كم يساوي", "شنو نتيجة {e}", "شكد يساوي {e}"]
            q = _pick(rng, templates).format(e=expr)
    else:
        templates = ["what is {e}", "calculate {e}", "how much is {e}", "{e} = ?", "solve {e}",
                     "what is {e} =", "compute {e}"]
        q = _pick(rng, templates).format(e=expr)

    result = safe_calc(expr)
    if lang == "ar":
        finals = ["{e} = {r}", "الناتج هو {r}.", "{e} يساوي {r}.", "النتيجة: {r}.", "الجواب {r}."]
    else:
        finals = ["{e} = {r}", "The answer is {r}.", "That equals {r}.", "The result is {r}."]
    final = _pick(rng, finals).format(e=expr, r=result)
    mem = []
    msgs = [("user", q), ("assistant", f"<tool>calc {expr}</tool>"), ("tool", result), ("assistant", final)]
    return mem, msgs


def gen_time(rng):
    what = rng.choice(["time", "time", "date", "date", "day", "datetime"])
    fake = datetime(rng.randint(2024, 2026), rng.randint(1, 12), rng.randint(1, 28),
                    rng.randint(0, 23), rng.randint(0, 59))
    if what == "time":
        qs = ["كم الساعة", "شنو الوقت", "شكد الساعة", "الوقت كم", "كم الوقت الان", "شنو الساعة هسه",
              "what time is it", "what is the time"]
        val = fake.strftime("%H:%M")
        ar_finals = ["الساعة الآن {v}.", "الوقت الآن {v}.", "الساعة {v}."]
        en_finals = ["The time is {v}."]
    elif what == "date":
        qs = ["شنو تاريخ اليوم", "ما هو تاريخ اليوم", "كم التاريخ", "شنو تاريخ اليوم", "اكلي التاريخ",
              "what is today's date", "what date is it"]
        val = fake.strftime("%Y-%m-%d")
        ar_finals = ["تاريخ اليوم هو {v}.", "اليوم تاريخه {v}.", "التاريخ: {v}."]
        en_finals = ["Today's date is {v}."]
    elif what == "day":
        qs = ["شنو اليوم", "شنو يوم اليوم", "اي يوم اليوم", "شنو اسم اليوم", "what day is today"]
        val = WEEKDAYS_AR[fake.weekday()]
        ar_finals = ["اليوم {v}.", "اليوم هو {v}."]
        en_finals = ["Today is {v}."]
    else:
        qs = ["كم الساعة وشنو التاريخ", "شنو التاريخ والوقت", "اكلي الوقت والتاريخ", "what is the date and time"]
        val = fake.strftime("%Y-%m-%d %H:%M")
        ar_finals = ["التاريخ والوقت: {v}.", "الوقت والتاريخ الآن: {v}."]
        en_finals = []
    q = _pick(rng, qs)
    final = _pick_lang(rng, ar_finals, en_finals, q).format(v=val)
    msgs = [("user", q), ("assistant", f"<tool>now {what}</tool>"), ("tool", val), ("assistant", final)]
    return [], msgs


def gen_memory_save(rng):
    existing = []
    if rng.random() < 0.55:
        name = _pick(rng, NAMES)
        ar_templates = ["اسمي {x}", "تذكر ان اسمي {x}", "احفظ اسمي {x}", "اسمي هو {x}", "نادني {x}",
                        "تذكر اسمي {x}", "اني اسمي {x}"]
        en_templates = ["my name is {x}", "remember my name is {x}", "remember that my name is {x}"]
        q = _pick(rng, ar_templates + en_templates).format(x=name)
        if _is_ar(q):
            finals = ["تذكرت اسمك {n}.", "تمام، اسمك {n}، راح اتذكره.", "سجلت اسمك {n}."]
        else:
            finals = ["Nice to meet you, {n}! I will remember your name.", "Got it, {n}. I will remember your name."]
        final = _pick(rng, finals).format(n=name)
        arg = f"name={name}"
        if rng.random() < 0.4:
            other = _pick(rng, LIKES)
            existing = [f"يحب: {other}"]
    else:
        thing = _pick(rng, LIKES)
        ar_templates = ["تذكر اني احب {x}", "احفظ اني احب {x}", "انا احب {x}", "تذكر: احب {x}"]
        en_templates = ["remember that I like {x}", "I like {x}", "remember I like {x}"]
        q = _pick(rng, ar_templates + en_templates).format(x=thing)
        if _is_ar(q):
            finals = ["تمام، تذكرت انك تحب {x}.", "تذكرت! انت تحب {x}.", "سجلت انك تحب {x}."]
        else:
            finals = ["Got it, I will remember that you like {x}.", "Noted! You like {x}."]
        final = _pick(rng, finals).format(x=thing)
        arg = f"likes={thing}"
        if rng.random() < 0.4:
            other = _pick(rng, NAMES)
            existing = [f"الاسم: {other}"]
    mem = {}
    result = remember(arg.split("=", 1)[0], arg.split("=", 1)[1], mem)
    msgs = [("user", q), ("assistant", f"<tool>remember {arg}</tool>"), ("tool", result), ("assistant", final)]
    return existing, msgs


def gen_memory_recall(rng):
    mode = rng.choice(["name", "name", "likes", "likes", "both", "both",
                       "name_only", "likes_only", "empty", "empty", "empty"])
    if mode in ("name", "name_only"):
        name = _pick(rng, NAMES)
        mem = [f"الاسم: {name}"]
        if mode == "name" and rng.random() < 0.5:
            mem.append(f"يحب: {_pick(rng, LIKES)}")
        qs = ["شنو اسمي", "تتذكر اسمي", "تتذكر اسمي؟", "ما اسمي", "شسمي", "منو انا", "تعرفني",
              "what is my name", "do you remember my name", "who am I"]
        if mode == "name_only":
            qs = ["شنو اسمي", "تتذكر اسمي", "ما اسمي", "منو انا", "what is my name", "who am I"]
        q = _pick(rng, qs)
        ar_finals = ["اسمك {n}.", "طبعا، اسمك {n}.", "انت {n}."]
        en_finals = ["Your name is {n}.", "I remember, your name is {n}."]
        final = _pick_lang(rng, ar_finals, en_finals, q).format(n=name)
    elif mode in ("likes", "likes_only"):
        thing = _pick(rng, LIKES)
        mem = [f"يحب: {thing}"]
        if mode == "likes" and rng.random() < 0.5:
            mem.insert(0, f"الاسم: {_pick(rng, NAMES)}")
        qs = ["شنو احب", "شنو الشي اللي احبه", "تتذكر شنو احب", "شنو اني احب", "what do I like",
              "do you remember what I like"]
        q = _pick(rng, qs)
        ar_finals = ["انت تحب {x}.", "تذكرت، انت تحب {x}.", "تحب {x}."]
        en_finals = ["You like {x}.", "I remember you like {x}."]
        final = _pick_lang(rng, ar_finals, en_finals, q).format(x=thing)
    elif mode == "both":
        name, thing = _pick(rng, NAMES), _pick(rng, LIKES)
        mem = [f"الاسم: {name}", f"يحب: {thing}"]
        qs = ["شنو تعرف عني", "شنو تتذكر عني", "شنو معلوماتك عني", "what do you know about me",
              "what do you remember about me"]
        q = _pick(rng, qs)
        ar_finals = ["اعرف ان اسمك {n} وانك تحب {x}.", "اسمك {n}، وتحب {x}.", "انت {n} وتحب {x}."]
        en_finals = ["Your name is {n} and you like {x}.", "I know your name is {n} and you like {x}."]
        final = _pick_lang(rng, ar_finals, en_finals, q).format(n=name, x=thing)
    else:
        mem = []
        q = _pick(rng, ["شنو اسمي", "تتذكر اسمي؟", "شنو تعرف عني", "شنو تتذكر عني", "تعرفني",
                        "what is my name", "what do you know about me"])
        if "شنو اسمي" in q or "اسمي" in q or "my name" in q:
            ar_finals = ["ما اعرف اسمك بعد، كدر تكلي؟", "لسه ما اعرف اسمك، شنو اسمك؟"]
            en_finals = ["I don't know your name yet. What is it?"]
        else:
            ar_finals = ["ما عندي معلومات محفوظة عنك بعد، شنو اسمك وشنو تحب؟",
                         "ما اعرف شي عنك بعد، كدر تكلي شنو اسمك؟"]
            en_finals = ["I don't have any saved information about you yet.",
                         "I don't know anything about you yet. What is your name?"]
        final = _pick_lang(rng, ar_finals, en_finals, q)
    return mem, [("user", q), ("assistant", final)]


def gen_memory_forget(rng):
    mode = rng.choice(["name", "likes", "all"])
    other_likes = _pick(rng, LIKES)
    other_name = _pick(rng, NAMES)
    if mode == "name":
        mem = [f"الاسم: {_pick(rng, NAMES)}"]
        if rng.random() < 0.4:
            mem.append(f"يحب: {other_likes}")
        ar_qs = ["انسى اسمي", "امسح اسمي"]
        en_qs = ["forget my name", "delete my name"]
        q = _pick(rng, ar_qs + en_qs)
        ar_finals = ["تمام، نسيت اسمك.", "انمسح اسمك من الذاكرة."]
        en_finals = ["Okay, I forgot your name.", "I deleted your name from memory."]
        final = _pick_lang(rng, ar_finals, en_finals, q)
        arg = "name"
    elif mode == "likes":
        mem = [f"يحب: {_pick(rng, LIKES)}"]
        if rng.random() < 0.4:
            mem.insert(0, f"الاسم: {other_name}")
        ar_qs = ["انسى اللي احبه", "امسح معلومة الاحب"]
        en_qs = ["forget what I like", "delete what I like"]
        q = _pick(rng, ar_qs + en_qs)
        ar_finals = ["تمام، نسيت شنو تحب.", "انمسحت معلومة الشي اللي تحبه."]
        en_finals = ["Okay, I forgot what you like.", "I deleted what you like from memory."]
        final = _pick_lang(rng, ar_finals, en_finals, q)
        arg = "likes"
    else:
        mem = [f"الاسم: {_pick(rng, NAMES)}", f"يحب: {other_likes}"]
        ar_qs = ["امسح الذاكرة", "انسى كل شي"]
        en_qs = ["clear memory", "forget everything"]
        q = _pick(rng, ar_qs + en_qs)
        ar_finals = ["تمام، مسحت كل الذاكرة.", "انمسحت كل المعلومات المحفوظة."]
        en_finals = ["Done, I cleared all memory.", "I forgot everything."]
        final = _pick_lang(rng, ar_finals, en_finals, q)
        arg = "all"
    result = forget(arg, dict())
    msgs = [("user", q), ("assistant", f"<tool>forget {arg}</tool>"), ("tool", result), ("assistant", final)]
    return mem, msgs


def gen_social(rng):
    if rng.random() < 0.55:
        ar_qs = ["شكرا", "شكرا جزيلا", "مشكور", "عاشت ايدك", "تسلم", "شكرا الك"]
        en_qs = ["thanks", "thank you", "thank you so much"]
        ar_rs = ["العفو! باي وقت تحتاجني انا موجود.", "على الرحب والسعة!", "لا شكر على واجب."]
        en_rs = ["You're welcome!", "Any time! I am here to help."]
    else:
        ar_qs = ["باي", "مع السلامة", "وداعا", "الى اللقاء"]
        en_qs = ["goodbye", "bye", "see you"]
        ar_rs = ["مع السلامة! الله وياك.", "باي! راسلني باي وقت.", "الى اللقاء!"]
        en_rs = ["Goodbye! Talk to you later.", "See you!"]
    q = _pick(rng, ar_qs + en_qs)
    r = _pick_lang(rng, ar_rs, en_rs, q)
    return [], [("user", q), ("assistant", r)]


# (arabic prompts, arabic answers, english prompts, english answers)
SMALL_TALK = [
    (["انت ذكي", "شلونك ذكي"], ["شكرا! احاول اتعلم كل يوم.", "شكرا لك! هذا من فضل التدريب."],
     ["you are smart"], ["Thank you! I try to learn every day."]),
    (["انت غبي", "ما تفهم"], ["ممكن اغلط، بس احاول اتعلم من غلطي.", "اني نموذج صغير، بس احاول اساعدك بصدق."],
     ["you are stupid"], ["I may make mistakes, but I try to learn from them."]),
    (["عندك مشاعر", "تتالم"], ["ما عندي مشاعر حقيقية، بس اتصرف بود معاك."],
     ["do you have feelings"], ["No, I don't have real feelings, but I try to be kind."]),
    (["وين عايش", "وين انت"], ["انا برنامج شغال على جهازك، ما عندي مكان محدد."],
     ["where do you live"], ["I live inside this device as a program."]),
    (["شلون تشتغل", "كيف تعمل"], ["اشتغل بنموذج Transformer صغير دربته من الصفر، واكدر استدعي ادوات مثل الحاسبة والذاكرة."],
     ["how do you work"], ["I am a small transformer model trained from scratch, and I can call tools like a calculator and memory."]),
    (["شنو نموذجك", "ما هو نموذجك"], ["نموذجي اسمه Noor-Small، Transformer صغير مبني بلغة بايثون."],
     ["what model are you"], ["My model is Noor-Small, a tiny transformer written in Python with NumPy."]),
    (["تحب العراق", "شنو رايك بالعراق"], ["العراق بلد جميل， احب تراثه واكلاته."],
     ["do you like Iraq"], ["Iraq is a beautiful country, I love its culture and food."]),
    (["كم عمرك"], ["ما عندي عمر حقيقي، انا برنامج."],
     ["how old are you"], ["I don't have a real age, I am a program."]),
    (["تحب تاكل", "شنو تاكل"], ["انا برنامج، ما اكل ولا اشرب."],
     ["do you eat"], ["I am a program, I don't eat or drink."]),
    (["احچي انكليزي", "تكدر تحچي انكليزي"], ["اكدر! I can speak English too. شنو تحتاج؟"],
     ["speak english", "do you speak english"], ["Sure! I can speak English too. What do you need?", "Yes, I can speak Arabic and English."]),
    (["تكدر تحچي عراقي", "تحچي عراقي"], ["اكدر! شلونك عيني، شنو تحتاج اليوم؟", "اي والله اكدر، تفضل اسألني."],
     [], []),
    (["شنو اجمل لغة", "اي لغة احلى"], ["كل اللغات جميلة، بس انا اتكلم عربي وانكليزي."],
     [], []),
    (["اضحكني", "احچيلي نكتة", "نكتة"],
     ["ليش السمك ما يلعب كرة قدم؟ لان عنده خوف من الشبكة!",
      "واحد سأل صاحبه: شنو اسرع شي بالدنيا؟ قال: الكذب، لانك تلحق تگولها قبل لا تفكر بيها!",
      "ليش الكتاب حزين؟ لان عنده وايد صفحات وما احد يقراه!"],
     ["tell me a joke", "say something funny"],
     ["Why did the computer go to the doctor? Because it had a virus!"]),
    (["شنو الطقس اليوم", "كم درجة الحرارة"],
     ["ما عندي اتصال بالانترنت حتى اعرف الطقس، بس اكدر اخبرك بالوقت والتاريخ."],
     ["what is the weather", "weather today"],
     ["I don't have internet access, so I can't check the weather right now."]),
    (["منو رئيس امريكا", "منو رئيس فرنسا"], ["ما عندي معلومات مؤكدة عن هذا السؤال.", "ما اعرف، ما عندي اتصال بالاخبار."],
     ["who is the president of america"], ["I don't have confirmed information about that."]),
    (["شنو اسعار الاسهم", "شكد سعر الدولار"], ["ما عندي اتصال بالانترنت حتى اعرف هذا الشي."],
     ["what is the stock price"], ["I don't have internet access, so I can't check prices."]),
    (["اكتبلي قصيدة", "اكتب قصيدة"], ["ما اكدر اكتب قصيدة حلوة، نموذجي صغير، بس اكدر اساعدك بالحساب والذاكرة."],
     ["write a poem"], ["I am a tiny model, so I can't write great poetry, but I can help with math and memory."]),
    (["اكتبلي كود"], ["نموذجي صغير وما مخصص للبرمجة الطويلة، بس اكدر اساعدك بالحساب والذاكرة."],
     ["write code"], ["I am a small model, I can help with math, memory and time."]),
    (["انت بخير"], ["انا بخير شكرا! وانت؟"],
     ["are you okay"], ["I am fine, thanks! How about you?"]),
    (["شنو احلى سيارة", "شنو احلى لون"], ["ما عندي رأي شخصي، بس احب اسمع رأيك!"],
     [], []),
    (["شنو اسمي", "تتذكر اسمي"], ["ما اعرف اسمك بعد، كدر تكلي؟"],
     [], []),
    (["شلون اتعلمت", "شلون تدربت"], ["تدربت على نصوص محادثة جربتها بنفسي، وباستخدام numpy فقط بدون مكتبات تعلم جاهزة."],
     ["how were you trained"], ["I was trained from scratch on a dialogue corpus with NumPy only."]),
    (["شنو الذكاء الاصطناعي"], ["الذكاء الاصطناعي هو مجال يخلي الحاسوب يتعلم ويساعد الناس. انا مثال صغير عليه."],
     ["what is ai"], ["AI is the field of building programs that learn and solve tasks. I am a small example."]),
    (["مرحبا نور", "هلو نور"], ["هلا بيك! شنو اساعدك؟"],
     ["hi noor", "hello noor"], ["Hello! How can I help?"]),
    (["احسنت", "برافو", "عاشت ايدك حبيبي"], ["شكرا! هذا لطف منك."],
     ["well done"], ["Thank you! I am glad I could help."]),
]


def gen_small_talk(rng):
    ar_qs, ar_rs, en_qs, en_rs = _pick(rng, SMALL_TALK)
    q = _pick(rng, ar_qs + en_qs)
    r = _pick_lang(rng, ar_rs, en_rs, q)
    return [], [("user", q), ("assistant", r)]


# Capitals: one consistent answer per fact, several prompt phrasings in Arabic.
CAPITALS = [
    ('العراق', 'بغداد', 'Iraq'),
    ('فرنسا', 'باريس', 'France'),
    ('مصر', 'القاهرة', 'Egypt'),
    ('السعودية', 'الرياض', 'Saudi Arabia'),
    ('بريطانيا', 'لندن', 'the UK'),
    ('المانيا', 'برلين', 'Germany'),
    ('اليابان', 'طوكيو', 'Japan'),
    ('امريكا', 'واشنطن', 'the USA'),
    ('اسبانيا', 'مدريد', 'Spain'),
    ('ايطاليا', 'روما', 'Italy'),
    ('تركيا', 'أنقرة', 'Turkey'),
    ('ايران', 'طهران', 'Iran'),
    ('الاردن', 'عمّان', 'Jordan'),
    ('لبنان', 'بيروت', 'Lebanon'),
    ('سوريا', 'دمشق', 'Syria'),
    ('الكويت', 'الكويت', 'Kuwait'),
    ('قطر', 'الدوحة', 'Qatar'),
    ('الامارات', 'أبوظبي', 'the UAE'),
    ('روسيا', 'موسكو', 'Russia'),
    ('الصين', 'بكين', 'China'),
    ('الهند', 'نيودلهي', 'India'),
    ('كندا', 'أوتاوا', 'Canada'),
    ('باكستان', 'إسلام آباد', 'Pakistan'),
]

FACTS = []
for _ar, _cap, _en in CAPITALS:
    FACTS.append(([f"شنو عاصمة {_ar}", f"ما هي عاصمة {_ar}", f"عاصمة {_ar} شنو",
                   f"عاصمة {_ar} وين", f"وين عاصمة {_ar}", f"what is the capital of {_en}"],
                  [f"عاصمة {_ar} هي {_cap}."]))

FACTS += [
    # geography
    (["شنو انهار العراق", "ما هي انهار العراق", "what are the rivers of Iraq"], ["انهار العراق هي دجلة والفرات."]),
    (["شنو اطول نهر بالعالم", "ما هو أطول نهر في العالم", "what is the longest river"], ["أطول نهر في العالم هو النيل."]),
    (["شنو اعلى جبل بالعالم", "ما هو أعلى جبل في العالم", "what is the highest mountain"], ["أعلى جبل في العالم هو إيفرست."]),
    (["شنو اكبر محيط", "ما هو أكبر محيط", "what is the largest ocean"], ["أكبر محيط هو المحيط الهادي."]),
    (["شنو اكبر قارة", "ما هي أكبر قارة"], ["أكبر قارة هي آسيا."]),
    (["شنو اكبر دولة", "ما هي أكبر دولة"], ["أكبر دولة في العالم هي روسيا."]),
    (["شنو البحر الميت", "ما هو أخفض نقطة على الأرض"], ["أخفض نقطة على الأرض هي البحر الميت."]),
    (["شنو عاصمة العراق", "وين تقع بغداد"], ["بغداد عاصمة العراق وتقع على نهر دجلة."]),
    # science
    (["شنو صيغة الماء", "ما هي صيغة الماء", "what is the formula of water"], ["صيغة الماء هي H2O."]),
    (["شنو ثاني اكسيد الكربون", "what is CO2"], ["ثاني أكسيد الكربون صيغته CO2."]),
    (["كم كوكب بالمجموعة الشمسية", "how many planets are there"], ["عدد كواكب المجموعة الشمسية 8 كواكب."]),
    (["شنو اكبر كوكب", "ما هو أكبر كوكب"], ["أكبر كوكب في المجموعة الشمسية هو المشتري."]),
    (["شنو الكوكب الاحمر", "ما هو الكوكب الأحمر"], ["الكوكب الأحمر هو المريخ."]),
    (["شنو اقرب كوكب للشمس", "ما هو أقرب كوكب للشمس"], ["أقرب كوكب للشمس هو عطارد."]),
    (["كم قارة بالعالم", "how many continents are there"], ["عدد قارات العالم 7 قارات."]),
    (["كم يوم بالسنة", "how many days in a year"], ["عدد أيام السنة 365 يوماً."]),
    (["كم يوم بالاسبوع", "how many days in a week"], ["عدد أيام الأسبوع 7 أيام."]),
    (["كم شهر بالسنة", "how many months in a year"], ["عدد أشهر السنة 12 شهراً."]),
    (["منو اكتشف الجاذبية", "من اكتشف الجاذبية", "who discovered gravity"], ["الجاذبية اكتشفها إسحاق نيوتن."]),
    (["منو صاحب النظرية النسبية", "من صاحب النظرية النسبية"], ["النظرية النسبية لألبرت أينشتاين."]),
    (["منو اخترع التلفون", "من اخترع الهاتف"], ["التلفون اخترعه غراهام بيل."]),
    (["منو اخترع المصباح", "من اخترع المصباح الكهربائي"], ["المصباح الكهربائي اخترعه توماس إديسون."]),
    (["كم سرعة الضوء", "what is the speed of light"], ["سرعة الضوء حوالي 300 ألف كيلومتر في الثانية."]),
    (["شنو اكبر عضو بالجسم", "ما هو أكبر عضو في جسم الإنسان"], ["أكبر عضو في جسم الإنسان هو الجلد."]),
    (["كم عظمة بجسم الانسان", "how many bones in the human body"], ["عدد عظام جسم الإنسان 206 عظام."]),
    (["شنو غاز التنفس", "ما هو الغاز الذي نتنفسه"], ["الغاز الذي نتنفسه هو الأكسجين."]),
    # Iraq
    (["شنو عملة العراق", "ما هي عملة العراق", "what is the currency of Iraq"], ["عملة العراق هي الدينار العراقي."]),
    (["كم محافظة بالعراق", "how many governorates in Iraq"], ["العراق فيه 18 محافظة."]),
    (["شنو اكلة العراق المشهورة", "شنو اشهر اكل عراقي"], ["من أشهر الأكلات العراقية المسكوف والقوزي والكباب."]),
    (["شنو عاصمة كردستان", "ما هي عاصمة إقليم كردستان"], ["عاصمة إقليم كردستان هي أربيل."]),
    # tech / general
    (["شنو HTML", "what is HTML"], ["HTML هي لغة توصيف تستخدم لبناء صفحات الويب."]),
    (["شنو CPU", "ما هو المعالج"], ["المعالج CPU هو عقل الحاسوب الذي ينفذ الأوامر."]),
    (["شنو RAM", "ما هي الذاكرة العشوائية"], ["RAM هي الذاكرة المؤقتة التي يستخدمها الحاسوب للعمل."]),
    (["شنو بايثون", "what is python"], ["بايثون لغة برمجة مشهورة وسهلة التعلم."]),
    (["شنو HTTP", "what is http"], ["HTTP هو البروتوكول الذي تستخدمه المواقع لنقل البيانات."]),
    (["شنو الذكاء الاصطناعي", "what is artificial intelligence"], ["الذكاء الاصطناعي مجال يخلي الحاسوب يتعلم ويحل المشاكل."]),
    (["شنو التعلم العميق", "what is deep learning"], ["التعلم العميق فرع من الذكاء الاصطناعي يستخدم الشبكات العصبية."]),
    (["شنو الشبكة العصبية", "what is a neural network"], ["الشبكة العصبية نموذج رياضي مستوحى من الدماغ يتعلم من البيانات."]),
    (["شنو transformer", "what is a transformer"], ["Transformer هي معمارية شبكات عصبية تعتمد على الانتباه، ونموذجي منها."]),
    (["شنو linux", "what is linux"], ["لينكس نظام تشغيل مفتوح المصدر."]),
    (["شنو github", "what is github"], ["GitHub منصة لاستضافة الأكواد ومشاركتها."]),
    (["كم عدد سكان العالم", "how many people live on earth"], ["عدد سكان العالم حوالي 8 مليارات نسمة."]),
    (["شنو اللغة العربية", "what is arabic"], ["العربية لغة سامية جميلة، وهي لغة القرآن الكريم."]),
    (["شنو عيد الفطر", "what is eid al fitr"], ["عيد الفطر هو عيد المسلمين بعد شهر رمضان."]),
    (["شنو رمضان", "what is ramadan"], ["رمضان هو شهر الصيام عند المسلمين."]),
]

# English answers for facts that have English prompts (keyed by the Arabic answer).
FACT_EN = {
    "عاصمة العراق هي بغداد.": "The capital of Iraq is Baghdad.",
    "بغداد هي عاصمة العراق.": "Baghdad is the capital of Iraq.",
    "عاصمة فرنسا هي باريس.": "The capital of France is Paris.",
    "باريس هي عاصمة فرنسا.": "Paris is the capital of France.",
    "عاصمة مصر هي القاهرة.": "The capital of Egypt is Cairo.",
    "القاهرة هي عاصمة مصر.": "Cairo is the capital of Egypt.",
    "عاصمة السعودية هي الرياض.": "The capital of Saudi Arabia is Riyadh.",
    "الرياض هي عاصمة السعودية.": "Riyadh is the capital of Saudi Arabia.",
    "عاصمة بريطانيا هي لندن.": "The capital of the UK is London.",
    "لندن هي عاصمة بريطانيا.": "London is the capital of the UK.",
    "عاصمة ألمانيا هي برلين.": "The capital of Germany is Berlin.",
    "برلين هي عاصمة ألمانيا.": "Berlin is the capital of Germany.",
    "عاصمة اليابان هي طوكيو.": "The capital of Japan is Tokyo.",
    "طوكيو هي عاصمة اليابان.": "Tokyo is the capital of Japan.",
    "عاصمة الولايات المتحدة هي واشنطن.": "The capital of the USA is Washington.",
    "واشنطن هي عاصمة امريكا.": "Washington is the capital of the USA.",
    "انهار العراق هي دجلة والفرات.": "The rivers of Iraq are the Tigris and the Euphrates.",
    "أطول نهر في العالم هو النيل.": "The longest river in the world is the Nile.",
    "أعلى جبل في العالم هو إيفرست.": "The highest mountain in the world is Mount Everest.",
    "أكبر محيط هو المحيط الهادي.": "The largest ocean is the Pacific Ocean.",
    "صيغة الماء هي H2O.": "The formula of water is H2O.",
    "عدد كواكب المجموعة الشمسية 8 كواكب.": "There are 8 planets in the solar system.",
    "عدد قارات العالم 7 قارات.": "There are 7 continents in the world.",
    "عدد أيام السنة 365 يوماً.": "There are 365 days in a year.",
    "عدد أيام الأسبوع 7 أيام.": "There are 7 days in a week.",
    "عدد أشهر السنة 12 شهراً.": "There are 12 months in a year.",
    "الجاذبية اكتشفها إسحاق نيوتن.": "Gravity was discovered by Isaac Newton.",
    "سرعة الضوء حوالي 300 ألف كيلومتر في الثانية.": "The speed of light is about 300,000 kilometers per second.",
    "عدد عظام جسم الإنسان 206 عظام.": "The human body has 206 bones.",
    "عملة العراق هي الدينار العراقي.": "The currency of Iraq is the Iraqi Dinar.",
    "العراق فيه 18 محافظة.": "Iraq has 18 governorates.",
    "HTML هي لغة توصيف تستخدم لبناء صفحات الويب.": "HTML is a markup language used to build web pages.",
    "المعالج CPU هو عقل الحاسوب الذي ينفذ الأوامر.": "The CPU is the brain of the computer that executes instructions.",
    "RAM هي الذاكرة المؤقتة التي يستخدمها الحاسوب للعمل.": "RAM is the short-term memory the computer uses to work.",
    "بايثون لغة برمجة مشهورة وسهلة التعلم.": "Python is a popular and easy-to-learn programming language.",
    "HTTP هو البروتوكول الذي تستخدمه المواقع لنقل البيانات.": "HTTP is the protocol websites use to transfer data.",
    "الذكاء الاصطناعي مجال يخلي الحاسوب يتعلم ويحل المشاكل.": "Artificial intelligence is the field of making computers learn and solve problems.",
    "التعلم العميق فرع من الذكاء الاصطناعي يستخدم الشبكات العصبية.": "Deep learning is a branch of AI that uses neural networks.",
    "الشبكة العصبية نموذج رياضي مستوحى من الدماغ يتعلم من البيانات.": "A neural network is a mathematical model inspired by the brain that learns from data.",
    "Transformer هي معمارية شبكات عصبية تعتمد على الانتباه، ونموذجي منها.": "A Transformer is a neural network architecture based on attention, and my model is one.",
    "لينكس نظام تشغيل مفتوح المصدر.": "Linux is an open-source operating system.",
    "GitHub منصة لاستضافة الأكواد ومشاركتها.": "GitHub is a platform for hosting and sharing code.",
    "عدد سكان العالم حوالي 8 مليارات نسمة.": "The world population is about 8 billion people.",
    "العربية لغة سامية جميلة، وهي لغة القرآن الكريم.": "Arabic is a beautiful Semitic language and the language of the Quran.",
    "عيد الفطر هو عيد المسلمين بعد شهر رمضان.": "Eid al-Fitr is the Muslim holiday after Ramadan.",
    "رمضان هو شهر الصيام عند المسلمين.": "Ramadan is the month of fasting for Muslims.",
}


def gen_fact(rng):
    qs, rs = _pick(rng, FACTS)
    q = _pick(rng, qs)
    if _is_ar(q):
        r = rs[0]
    else:
        r = FACT_EN.get(rs[0], rs[0])
    return [], [("user", q), ("assistant", r)]


def gen_fallback(rng):
    ar_qs = ["شنو الطقس اليوم", "كم درجة الحرارة", "شنو سعر الدولار اليوم", "منو فاز بالمباراة",
             "شنو اخر الاخبار", "اكتبلي بحث عن الفضاء"]
    en_qs = ["what is the news", "what is the weather today"]
    ar_rs = ["ما عندي اتصال بالانترنت حتى اعرف هذا الشي، بس اكدر اساعدك بالحساب والذاكرة والوقت.",
             "ما عندي معلومات مؤكدة عن هذا السؤال."]
    en_rs = ["I don't have internet access, so I can't check that right now."]
    q = _pick(rng, ar_qs + en_qs)
    r = _pick_lang(rng, ar_rs, en_rs, q)
    return [], [("user", q), ("assistant", r)]


# ---------------------------------------------------------- targeted rehearsal
# These two extra generators add focused coverage for the skills that a tiny
# model struggles with most: recalling a name that is the ONLY memory line
# (and replying honestly when memory is empty), and 3-digit addition in words.
def gen_core_memory(rng):
    kind = rng.choice(["name", "name", "name", "empty", "empty", "empty", "both", "both", "likes"])
    if kind == "name":
        name = _pick(rng, NAMES)
        mem = [f"الاسم: {name}"]
        q = _pick(rng, ["شنو اسمي", "شنو اسمي", "ما اسمي", "تتذكر اسمي", "تتذكر اسمي؟",
                        "شسمي", "منو انا", "تعرفني", "what is my name", "who am I"])
        if _is_ar(q):
            r = _pick(rng, [f"اسمك {name}.", f"طبعا، اسمك {name}.", f"انت {name}."])
        else:
            r = _pick(rng, [f"Your name is {name}.", f"I remember, your name is {name}."])
    elif kind == "empty":
        mem = []
        q = _pick(rng, ["شنو اسمي", "شنو اسمي", "شنو اسمي", "ما اسمي", "تتذكر اسمي؟",
                        "شنو تعرف عني", "شنو تتذكر عني", "what is my name",
                        "what do you know about me"])
        if "اسمي" in q or "my name" in q:
            if _is_ar(q):
                r = _pick(rng, ["ما اعرف اسمك بعد، كدر تكلي؟", "لسه ما اعرف اسمك، شنو اسمك؟"])
            else:
                r = "I don't know your name yet. What is it?"
        else:
            if _is_ar(q):
                r = _pick(rng, ["ما عندي معلومات محفوظة عنك بعد.",
                                "ما عندي معلومات محفوظة عنك بعد، شنو اسمك؟"])
            else:
                r = "I don't have any saved information about you yet."
    elif kind == "likes":
        thing = _pick(rng, LIKES)
        mem = [f"يحب: {thing}"]
        q = _pick(rng, ["شنو احب", "شنو الشي اللي احبه", "تتذكر شنو احب", "شنو اني احب",
                        "what do I like"])
        if _is_ar(q):
            r = _pick(rng, [f"انت تحب {thing}.", f"تذكرت، انت تحب {thing}.", f"تحب {thing}."])
        else:
            r = _pick(rng, [f"You like {thing}.", f"I remember you like {thing}."])
    else:
        name, thing = _pick(rng, NAMES), _pick(rng, LIKES)
        mem = [f"الاسم: {name}", f"يحب: {thing}"]
        q = _pick(rng, ["شنو تعرف عني", "شنو تتذكر عني", "شنو معلوماتك عني",
                        "شنو اسمي", "شنو احب", "what do you know about me",
                        "what is my name", "what do I like"])
        if "اسمي" in q or "my name" in q:
            r = f"اسمك {name}." if _is_ar(q) else f"Your name is {name}."
        elif "احب" in q or "like" in q:
            r = f"تحب {thing}." if _is_ar(q) else f"You like {thing}."
        else:
            r = (f"اعرف ان اسمك {name} وانك تحب {thing}." if _is_ar(q)
                 else f"Your name is {name} and you like {thing}.")
    return mem, [("user", q), ("assistant", r)]


def gen_core_add(rng):
    a, b = rng.randint(100, 999), rng.randint(10, 999)
    expr = f"{a}+{b}"
    if rng.random() < 0.8:
        q = _pick(rng, [f"كم {a} زائد {b}", f"كم {a} زائد {b}", f"احسب {a} زائد {b}",
                        f"شنو ناتج {a} زائد {b}", f"كم يساوي {a} زائد {b}",
                        f"احسبلي {a} زائد {b}"])
    else:
        q = _pick(rng, [f"كم {expr}", f"احسب {expr}", f"شنو ناتج {expr}", f"كم يساوي {expr}"])
    result = safe_calc(expr)
    if _is_ar(q):
        final = _pick(rng, [f"{expr} = {result}", f"الناتج هو {result}.", f"{expr} يساوي {result}.",
                            f"الجواب {result}.", f"النتيجة: {result}."])
    else:
        final = _pick(rng, [f"{expr} = {result}", f"The answer is {result}."])
    msgs = [("user", q), ("assistant", f"<tool>calc {expr}</tool>"), ("tool", result), ("assistant", final)]
    return [], msgs


# ----------------------------------------------------------------------- builder
# (weight, generator, max_repeat): weights are shares of the corpus, and
# max_repeat lets small categories repeat their consistent examples instead of
# being squeezed out by the huge space of arithmetic problems.
CATEGORIES = [
    (20, gen_math, 1),
    (7, gen_time, 1),
    (11, gen_memory_save, 3),
    (11, gen_memory_recall, 8),
    (4, gen_memory_forget, 2),
    (8, gen_greeting, 40),
    (7, gen_identity, 40),
    (3, gen_not_hermes, 30),
    (3, gen_capabilities, 30),
    (5, gen_social, 20),
    (7, gen_small_talk, 20),
    (12, gen_fact, 10),
    (2, gen_fallback, 20),
]


def build_corpus(n_examples=8000, seed=1337):
    rng = random.Random(seed)
    examples = []
    total_weight = sum(w for w, _, _ in CATEGORIES)
    for weight, fn, max_repeat in CATEGORIES:
        quota = int(round(n_examples * weight / total_weight))
        seen = {}
        got = 0
        attempts = 0
        while got < quota and attempts < quota * 80:
            attempts += 1
            mem, msgs = fn(rng)
            key = (tuple(mem), tuple(msgs))
            if seen.get(key, 0) >= max_repeat:
                continue
            seen[key] = seen.get(key, 0) + 1
            examples.append({"mem": mem, "messages": [[r, t] for r, t in msgs]})
            got += 1
    # focused rehearsal for the weakest skills (not part of category quotas)
    for _ in range(700):
        mem, msgs = gen_core_memory(rng)
        examples.append({"mem": mem, "messages": [[r, t] for r, t in msgs]})
    for _ in range(250):
        mem, msgs = gen_core_add(rng)
        examples.append({"mem": mem, "messages": [[r, t] for r, t in msgs]})
    rng.shuffle(examples)
    return examples


def example_to_text(ex):
    lines = [render_mem_block(dict(_mem_dict(ex["mem"])))]
    for role, text in ex["messages"]:
        lines.append(f"<{role}>{text}\n")
    lines.append("<end>\n")
    return "".join(lines)


def _mem_dict(mem_lines):
    d = {}
    for line in mem_lines:
        if ": " in line:
            k, v = line.split(": ", 1)
            if k == "الاسم":
                d["name"] = v
            elif k == "يحب":
                d["likes"] = v
            else:
                d[k] = v
    return d


def write_corpus(out_dir, n_examples=8000, seed=1337, val_ratio=0.03):
    os.makedirs(out_dir, exist_ok=True)
    examples = build_corpus(n_examples=n_examples, seed=seed)
    n_val = max(1, int(len(examples) * val_ratio))
    val, train = examples[:n_val], examples[n_val:]
    for name, split in (("train", train), ("val", val)):
        with open(os.path.join(out_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for ex in split:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        with open(os.path.join(out_dir, f"{name}.txt"), "w", encoding="utf-8") as f:
            for ex in split:
                f.write(example_to_text(ex))
    return len(train), len(val)


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "data"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    n_train, n_val = write_corpus(out, n_examples=n)
    print(f"wrote {n_train} train + {n_val} val examples to {out}/")
