#!/usr/bin/env python3
"""Build a focused rehearsal set for programming and image-design questions.

This adds short, consistent Arabic (Iraqi-friendly) and English answers about
programming basics and image design / photo editing, mixed with a slice of the
general corpus and the memory/math focus set so earlier skills are rehearsed.

Usage:
    python3 scripts/build_domain_data.py [out_dir]   # default: data/domains
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from noor.corpus import example_to_text  # noqa: E402

# (arabic prompts, arabic answer, english prompts, english answer)
PROGRAMMING = [
    (["شنو بايثون", "شنو هي بايثون", "شنو لغة بايثون"],
     "بايثون لغة برمجة سهلة ومشهورة، تستخدم بالذكاء الاصطناعي والويب والأتمتة.",
     ["what is python", "what is python used for"],
     "Python is an easy, popular language used for AI, web apps and automation."),
    (["شنو المتغير", "شنو هو المتغير بالبرمجة", "شنو متغير variable"],
     "المتغير اسم نخزن بيه قيمة مثل رقم أو نص، ونكدر نغيره.",
     ["what is a variable", "what is a variable in programming"],
     "A variable is a named box that stores a value like a number or text."),
    (["شنو الدالة", "شنو هي Function", "شنو دالة بالبرمجة"],
     "الدالة بلوك كود له اسم يستقبل مدخلات ويرجع نتيجة، ونستفيد منها حتى ما نكرر الكود.",
     ["what is a function", "what is a function in programming"],
     "A function is a named block of code that takes inputs and returns a result."),
    (["شنو الحلقة", "شنو loop", "شنو هي الحلقة بالبرمجة"],
     "الحلقة تكرر الكود عدة مرات، مثل for للتكرار بعدد معروف وwhile لحين تحقق شرط.",
     ["what is a loop", "what is a loop in programming"],
     "A loop repeats code: for repeats a known number of times, while repeats until a condition is false."),
    (["شنو جملة if", "شنو الشرط if", "شنو if بالبرمجة"],
     "if تستخدم لاتخاذ قرار: إذا الشرط صحيح ينفذ الكود، وإلا يروح للـ else.",
     ["what is if statement", "how does if work in programming"],
     "if makes a decision: when the condition is true it runs the code, otherwise it goes to else."),
    (["شنو القائمة", "شنو list", "شنو القائمة بالبرمجة"],
     "القائمة list مجموعة قيم مرتبة، نكدر نضيف ونحذف منها ونوصل للعنصر بالرقم.",
     ["what is a list", "what is a list in python"],
     "A list is an ordered collection of values you can add to, remove from and index."),
    (["شنو القاموس", "شنو dict", "شنو dictionary بالبرمجة"],
     "القاموس dict يخزن أزواج مفتاح وقيمة، مثل دفتر تلفونات.",
     ["what is a dictionary", "what is a dict in python"],
     "A dictionary stores key-value pairs, like a phone book."),
    (["شنو تصحيح الاخطاء", "شنو debugging", "شلون نصلح خطأ بالكود"],
     "تصحيح الأخطاء debugging هو البحث عن سبب الخطأ وإصلاحه بتجربة الكود وقراءة رسائل الخطأ.",
     ["what is debugging", "how do you debug code"],
     "Debugging is finding the cause of a bug by testing the code and reading error messages."),
    (["شنو API", "شنو هو الـ API", "شنو واجهة برمجة التطبيقات"],
     "API واجهة تسمح لبرنامج يتكلم مع برنامج ثاني، مثل تطبيق يطلب بيانات من سيرفر.",
     ["what is an api", "what is an api used for"],
     "An API lets one program talk to another, like an app requesting data from a server."),
    (["شنو HTML", "شنو HTML و CSS", "شنو JavaScript"],
     "HTML تبني هيكل الصفحة، CSS تصمم شكلها، JavaScript تضيف تفاعل.",
     ["what is html css javascript", "what do html css and javascript do"],
     "HTML builds the page structure, CSS styles it, and JavaScript adds interactivity."),
    (["شنو قاعدة البيانات", "شنو database", "شنو الداتابيس"],
     "قاعدة البيانات database مكان نخزن بيه البيانات بشكل منظم ونكدر نبحث ونعدل.",
     ["what is a database", "what is a database used for"],
     "A database stores data in an organized way so we can search and update it."),
    (["شنو git", "شنو جت", "شنو GitHub"],
     "Git أداة لحفظ تاريخ تغييرات الكود والتعاون مع الفريق، وGitHub منصة لاستضافة المشاريع.",
     ["what is git", "what is github"],
     "Git tracks code changes and helps teams collaborate; GitHub hosts git repositories."),
    (["شنو recursion", "شنو الدالة التكرارية", "شنو الخوارزمية"],
     "الخوارزمية خطوات مرتبة لحل مشكلة، وrecursion لما الدالة تنادي نفسها لحل نسخة أصغر.",
     ["what is an algorithm", "what is recursion"],
     "An algorithm is ordered steps to solve a problem; recursion is when a function calls itself."),
    (["شلون اتعلم برمجة", "شنو اول شي اتعلمه بالبرمجة", "شلون ابدي برمجة"],
     "ابدأ ببايثون وتعلم الأساسيات، وبعدها طبق مشاريع صغيرة كل يوم.",
     ["how to learn programming", "how do I start programming"],
     "Start with Python basics, then build a small project every day."),
    (["شنو OOP", "شنو البرمجة الكائنية", "شنو class"],
     "OOP أسلوب ينظم الكود على شكل classes وكائنات، كل واحد بيه بيانات ودوال.",
     ["what is oop", "what is object oriented programming"],
     "OOP organizes code into classes and objects that hold data and methods together."),
    (["شنو JSON", "شنو ملف JSON"],
     "JSON صيغة نصية لتبادل البيانات، سهلة للقراءة للبشر والبرامج.",
     ["what is json", "what is json used for"],
     "JSON is a text format for exchanging data that is easy for humans and programs to read."),
    (["شنو bug", "شنو البك", "شنو الخطأ بالكود"],
     "bug خطأ بالكود يخلي البرنامج يشتغل غلط أو يتوقف، والحل نقراه ونصلحه.",
     ["what is a bug in code", "what is a software bug"],
     "A bug is a mistake in code that makes a program misbehave or crash."),
    (["شنو الواجهة الامامية والخلفية", "شنو front end و back end"],
     "الواجهة الأمامية اللي يشوفها المستخدم، والخلفية السيرفر وقواعد البيانات.",
     ["what is frontend and backend", "what is front end and back end"],
     "The frontend is what the user sees; the backend is the server and databases."),
    (["شنو المكتبة البرمجية", "شنو library", "شنو numpy"],
     "المكتبة library كود جاهز نستفيد منه، مثل numpy للحسابات وMatplotlib للرسم.",
     ["what is a library in programming", "what is numpy"],
     "A library is ready-made code we reuse, like numpy for math and Matplotlib for plots."),
    (["شنو متغير نصي", "شنو string", "شنو int و float"],
     "النص string سلسلة أحرف، وint رقم صحيح وfloat رقم عشري.",
     ["what is a string", "what are int and float"],
     "A string is text, an int is a whole number, and a float is a decimal number."),
]

DESIGN = [
    (["شنو تصميم الصور", "شنو تصميم الجرافيك", "شنو التصميم"],
     "تصميم الصور هو ترتيب العناصر والألوان والخطوط حتى توصل فكرة أو جمال بصري.",
     ["what is graphic design", "what is image design"],
     "Graphic design arranges elements, colors and type to communicate an idea visually."),
    (["شنو الالوان الاساسية", "شنو الألوان الأساسية"],
     "الألوان الأساسية هي الأحمر والأزرق والأصفر، ومن خلطها تطلع ألوان ثانية.",
     ["what are primary colors", "what are the primary colors"],
     "The primary colors are red, blue and yellow; mixing them makes other colors."),
    (["شنو الالوان المتكاملة", "شنو الألوان المتقابلة"],
     "الألوان المتكاملة مثل الأزرق والبرتقالي تعطي تباين قوي وتخلي التصميم يبرز.",
     ["what are complementary colors", "what are complementary colors used for"],
     "Complementary colors like blue and orange create strong contrast and make designs pop."),
    (["شنو قاعدة الاثلاث", "شنو rule of thirds", "شنو قاعدة الثلث"],
     "قاعدة الأثلاث تقسم الصورة لتسع أقسام، وتحط الهدف المهم على خطوط التقاطع حتى تكون أحلى.",
     ["what is the rule of thirds", "how to use the rule of thirds"],
     "The rule of thirds splits the frame into a 3x3 grid and places key subjects on the lines."),
    (["شنو الاضاءة الناعمة", "شنو soft light", "شنو الاضاءة القوية"],
     "الإضاءة الناعمة توزع الظل بهدوء، مناسبة للبورتريه؛ والإضاءة القوية تعطي ظلال حادة وتباين.",
     ["what is soft light", "soft light vs hard light"],
     "Soft light spreads shadows gently and flatters portraits; hard light gives sharp shadows and contrast."),
    (["شنو RAW", "شنو صيغة RAW", "شنو الفرق بين RAW و JPEG"],
     "RAW صيغة تحفظ بيانات أكثر للتعديل، احسن من JPEG إذا تريد تعدل الصورة.",
     ["what is raw image format", "raw vs jpeg"],
     "RAW keeps more image data for editing, while JPEG is smaller but compressed."),
    (["شنو فتحة العدسة", "شنو aperture", "شنو الـ f"],
     "فتحة العدسة aperture تتحكم بالضوء وعمق الميدان، رقم أصغر يعني خلفية أضبب.",
     ["what is aperture", "what does aperture do"],
     "Aperture controls light and depth of field; a smaller f-number blurs the background more."),
    (["شنو ISO", "شنو الحساسية ISO"],
     "ISO حساسية الكاميرا للضوء، ISO عالي يوضح الصورة بالظلام بس يزيد التحبب.",
     ["what is iso", "what does iso do in photography"],
     "ISO is camera sensitivity to light; high ISO brightens dark scenes but adds noise."),
    (["شنو سرعة الغالق", "شنو shutter speed"],
     "سرعة الغالق تحدد وقت فتح العدسة، السرعة العالية توقف الحركة والبطيئة تعمل حركة ناعمة.",
     ["what is shutter speed", "what does shutter speed do"],
     "Shutter speed is how long the sensor is exposed; fast freezes motion, slow blurs it."),
    (["شنو contrast", "شنو التباين بالتصميم"],
     "التباين contrast هو الفرق بين الفاتح والغامق، تباين عالي يخلي التصميم أقوى وأوضح.",
     ["what is contrast", "what does contrast mean in design"],
     "Contrast is the difference between light and dark; strong contrast makes a design bolder."),
    (["شنو saturation", "شنو تشبع اللون"],
     "Saturation شدة اللون، زيادتها تخلي الألوان أقوى وتقليلها تخليها باهتة.",
     ["what is saturation", "what does saturation do"],
     "Saturation is color intensity; more makes colors vivid, less makes them muted."),
    (["شنو hue", "شنو hue و saturation"],
     "Hue هو نوع اللون مثل أحمر أو أزرق، وsaturation شدته وbrightness سطوعه.",
     ["what is hue", "what is hue saturation brightness"],
     "Hue is the color itself, saturation is its intensity, and brightness is how light it is."),
    (["شنو فوتوشوب", "شنو برنامج فوتوشوب", "شنو photoshop"],
     "فوتوشوب برنامج لتعديل الصور وتصميم الجرافيك، بيه طبقات وأدوات ألوان وتنقيح.",
     ["what is photoshop", "what is photoshop used for"],
     "Photoshop is software for photo editing and graphic design with layers, color tools and retouching."),
    (["شنو الطبقات", "شنو layers", "شنو الطبقات بالتصميم"],
     "الطبقات layers مثل ورق شفاف نرتب بيه أجزاء التصميم، وكل طبقة تنعدل لحالها.",
     ["what are layers in photoshop", "what are layers in design"],
     "Layers are like stacked transparent sheets; each part of a design can be edited separately."),
    (["شنو الهوية البصرية", "شنو brand identity"],
     "الهوية البصرية هي الشعار والألوان والخطوط اللي تعرّف العلامة التجارية.",
     ["what is brand identity", "what is visual identity"],
     "Brand identity is the logo, colors and fonts that represent a brand."),
    (["شنو الشعار", "شنو logo", "شلون اسوي شعار"],
     "الشعار علامة بسيطة ومميزة تعرّف شركة أو شخص، لازم يكون واضح ويشتغل بالأسود والأبيض.",
     ["what is a logo", "what makes a good logo"],
     "A logo is a simple, memorable mark; a good one stays clear even in black and white."),
    (["شنو الخطوط بالتصميم", "شنو typography", "شنو تايبوغرافي"],
     "Typography فن اختيار وترتيب الخطوط، والوضوح أهم من الزخرفة.",
     ["what is typography", "why is typography important"],
     "Typography is choosing and arranging type; readability matters more than decoration."),
    (["شنو prompt للصور", "شلون اكتب وصف لصورة بالذكاء الاصطناعي"],
     "الوصف الجيد يحدد الموضوع والأسلوب والإضاءة والألوان والزاوية، حتى تطلع الصورة أقرب للي تريده.",
     ["how to write an ai image prompt", "what makes a good image prompt"],
     "A good prompt names the subject, style, lighting, colors and camera angle."),
    (["شنو دقة الصورة", "شنو resolution", "شنو pixels"],
     "الدقة resolution عدد البكسل بالعرض والارتفاع، دقة أعلى تعني تفاصيل أوضح للطباعة أو العرض.",
     ["what is image resolution", "what are pixels"],
     "Resolution is the pixel width and height; more pixels mean sharper detail for print or screens."),
    (["شنو PNG و JPEG", "شنو الفرق بين PNG و JPEG"],
     "PNG يحفظ جودة عالية ويدعم الشفافية، JPEG حجمه أصغر بس يضغط الصورة.",
     ["png vs jpeg", "what is the difference between png and jpeg"],
     "PNG keeps quality and supports transparency; JPEG is smaller but lossy."),
    (["شنو التكوين", "شنو composition", "شلون ارتب العناصر بالصورة"],
     "التكوين composition هو ترتيب العناصر داخل الصورة حتى عين المشاهد تروح للهدف المهم.",
     ["what is composition", "what is composition in photography"],
     "Composition is how elements are arranged in the frame so the eye goes to the main subject."),
    (["شنو موازنة اللون الابيض", "شنو white balance"],
     "توازن اللون الأبيض يعدل ألوان الصورة حسب نوع الإضاءة حتى الأبيض يطلع أبيض.",
     ["what is white balance", "what does white balance do"],
     "White balance adjusts colors for the light source so white objects look white."),
    (["شنو شبكة التصميم", "شنو grid", "شنو grid بالتصميم"],
     "شبكة التصميم grid تقسيم الصفحة لأعمدة ومسافات حتى ترتب العناصر بشكل متناسق.",
     ["what is a grid in design", "what is a layout grid"],
     "A design grid divides the page into columns and spaces to align elements consistently."),
    (["شنو التصميم البسيط", "شنو minimalism", "شنو البساطة بالتصميم"],
     "التصميم البسيط minimalism يقلل العناصر ويخلي مساحات فارغة حتى الرسالة تطلع أوضح.",
     ["what is minimalism in design", "what is minimal design"],
     "Minimal design removes extra elements and uses whitespace so the message is clearer."),
    (["شنو اول شي اسويه بتصميم صورة", "شلون ابدي تصميم"],
     "أول شي أحدد الهدف والجمهور، بعدين أختار تكوين بسيط وبعدها الألوان والخطوط.",
     ["how to start a design", "first step in graphic design"],
     "Start by defining the goal and audience, then choose a simple layout, colors and fonts."),
]


def build_dataset(seed, n_prog, n_design, n_general, n_focus, general, focus):
    rng = random.Random(seed)
    out = []

    def add(ex):
        out.append(ex)

    def qa_fact(fact):
        ar_qs, ar_a, en_qs, en_a = fact
        if rng.random() < 0.78:
            q, a = rng.choice(ar_qs), ar_a
        else:
            q, a = rng.choice(en_qs), en_a
        return {"mem": [], "messages": [["user", q], ["assistant", a]]}

    for _ in range(n_prog):
        add(qa_fact(rng.choice(PROGRAMMING)))
    for _ in range(n_design):
        add(qa_fact(rng.choice(DESIGN)))
    for _ in range(n_general):
        add(rng.choice(general))
    for _ in range(n_focus):
        add(rng.choice(focus))
    rng.shuffle(out)
    return out


def write_split(out_dir, name, examples):
    with open(os.path.join(out_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, f"{name}.txt"), "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(example_to_text(ex))


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "domains")
    with open(os.path.join(ROOT, "data", "train.jsonl"), encoding="utf-8") as f:
        general = [json.loads(line) for line in f]
    with open(os.path.join(ROOT, "data", "focus", "train.jsonl"), encoding="utf-8") as f:
        focus = [json.loads(line) for line in f]
    train = build_dataset(4242, 1300, 1300, 700, 300, general, focus)
    val = build_dataset(4243, 120, 120, 80, 30, general, focus)
    os.makedirs(out_dir, exist_ok=True)
    write_split(out_dir, "train", train)
    write_split(out_dir, "val", val)
    print(f"wrote {len(train)} domain train + {len(val)} domain val examples to {out_dir}")


if __name__ == "__main__":
    main()
