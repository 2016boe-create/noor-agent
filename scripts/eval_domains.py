#!/usr/bin/env python3
"""Held-out question check for the programming / image-design material.

Each question is a paraphrase that was NOT in the training data, so this is
a real check of whether the model learned the facts, not just memorized the
exact prompts.

Usage:
    python3 scripts/eval_domains.py [model.npz] [temperature] [seed]
    python3 scripts/eval_domains.py --trained [model.npz] [temperature] [seed]
"""
from __future__ import annotations

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from noor.agent import NoorAgent  # noqa: E402

CHECKS = [
    # ---- programming ----------------------------------------------------
    ("prog_python", "بايثون شنو نوع لغة", ["برمجة", "سهلة", "مشهورة"]),
    ("prog_variable", "شلون نشرح المتغير بالبرمجة", ["قيمة", "قيم", "تخزن", "نخزن", "اسم"]),
    ("prog_function", "شنو يعني دالة", ["كود", "مدخلات", "نتيجة", "بلوك"]),
    ("prog_loop", "شنو يعني loop", ["تكرر", "تكرار", "عدة", "شرط"]),
    ("prog_if", "شنو يسوي if", ["شرط", "قرار", "صحيح"]),
    ("prog_list", "شنو الـ list", ["قيم", "قيمة", "مجموعة", "مرتبة"]),
    ("prog_dict", "شنو يعني dict", ["مفتاح", "قيمة", "أزواج", "قاموس", "دفتر"]),
    ("prog_debug", "شلون نصلح البك بالكود", ["خطأ", "تجربة", "تصلح", "إصلاح", "تصلحه"]),
    ("prog_api", "شنو يعني API", ["واجهة", "برنامج", "برامج", "سيرفر"]),
    ("prog_html", "شنو الفرق بين HTML و CSS", ["هيكل", "شكل", "تصميم", "تفاعل"]),
    ("prog_database", "شنو يعني database", ["بيانات", "تخزن", "منظم", "قاعدة"]),
    ("prog_git", "شنو يعني git", ["كود", "تغييرات", "مشاريع", "تاريخ", "الفريق"]),
    ("prog_algorithm", "شنو يعني algorithm", ["خطوات", "مشكلة", "حل", "مرتبة"]),
    ("prog_learn", "منين ابدي اتعلم برمجة", ["بايثون", "أساسيات", "مشاريع", "كل يوم"]),
    ("prog_oop", "شنو يعني OOP", ["classes", "كائنات", "أسلوب", "بيانات", "دوال"]),
    ("prog_json", "شنو يعني JSON", ["بيانات", "نصية", "صيغة", "تبادل"]),
    ("prog_bug", "شنو يعني bug", ["خطأ", "الكود", "البرنامج", "يتوقف"]),
    ("prog_frontback", "شنو الفرق بين frontend و backend", ["واجهة", "سيرفر", "خلفية", "المستخدم", "قواعد"]),
    ("prog_library", "شنو يعني library", ["كود", "مكتبة", "جاهز", "نستفيد", "نستعمل"]),
    ("prog_types", "شنو الفرق بين int و float", ["رقم", "صحيح", "عشري", "أرقام"]),
    # ---- image design ---------------------------------------------------
    ("design_what", "شنو يعني جرافيك ديزاين", ["ترتيب", "ألوان", "خطوط", "تصميم", "فكرة"]),
    ("design_primary", "شنو الألوان الرئيسية", ["أحمر", "أزرق", "أصفر"]),
    ("design_complementary", "شنو يعني ألوان متكاملة", ["تباين", "أزرق", "برتقالي", "متقابلة"]),
    ("design_thirds", "شنو يعني قاعدة الأثلاث", ["ثلث", "تسع", "أقسام", "تقاطع", "شبكة", "خطوط"]),
    ("design_softlight", "شنو يعني سوفت لايت", ["ظل", "ظلال", "ناعمة", "بورتريه", "تباين"]),
    ("design_raw", "شنو فائدة صيغة RAW", ["تعديل", "بيانات", "جودة", "JPEG", "تعدل"]),
    ("design_aperture", "شنو يعني aperture", ["عدسة", "ضوء", "خلفية", "عمق", "فتحة"]),
    ("design_iso", "شنو يعني ISO", ["حساسية", "ضوء", "ضوضاء", "تحبب", "الكاميرا"]),
    ("design_shutter", "شنو يعني shutter speed", ["غالق", "حركة", "سرعة", "ضوء", "العدسة"]),
    ("design_contrast", "شنو يعني contrast", ["تباين", "فاتح", "غامق", "الفرق"]),
    ("design_saturation", "شنو يعني saturation", ["تشبع", "اللون", "ألوان", "شدة", "باهتة"]),
    ("design_hue", "شنو يعني hue", ["لون", "نوع", "درجة", "أحمر", "أزرق"]),
    ("design_photoshop", "شنو يسوي فوتوشوب", ["تعديل", "تصميم", "صور", "طبقات", "أدوات"]),
    ("design_layers", "شنو يعني layers", ["طبقات", "ورق", "شفاف", "أجزاء", "طبقة"]),
    ("design_brand", "شنو يعني هوية بصرية", ["شعار", "ألوان", "علامة", "خطوط"]),
    ("design_logo", "شنو مواصفات الشعار الزين", ["بسيط", "مميز", "واضح", "الأبيض", "الأسود"]),
    ("design_typo", "شنو يعني typography", ["خطوط", "خط", "وضوح", "ترتيب", "فن"]),
    ("design_prompt", "شلون اكتب برومبت لصورة", ["موضوع", "أسلوب", "إضاءة", "ألوان", "زاوية"]),
    ("design_resolution", "شنو يعني resolution", ["بكسل", "دقة", "وضوح", "العرض", "الارتفاع"]),
    ("design_png", "شنو الفرق بين PNG و JPEG", ["شفافية", "جودة", "ضغط", "حجم", "JPEG"]),
    ("design_composition", "شنو يعني composition بالتصوير", ["ترتيب", "عناصر", "الصورة", "هدف", "عين"]),
    ("design_wb", "شنو يعني white balance", ["لون", "ألوان", "أبيض", "إضاءة"]),
    ("design_grid", "شنو يعني grid بالتصميم", ["شبكة", "أعمدة", "ترتيب", "عناصر", "مسافات"]),
    ("design_minimal", "شنو يعني minimalism", ["بسيط", "عناصر", "مساحات", "فارغة", "أوضح"]),
    ("design_start", "منين ابدي بتصميم بوستر", ["هدف", "جمهور", "تكوين", "ألوان", "خطوط", "الهدف"]),
]


def run_trained(agent):
    """The 90 Arabic prompts actually present in the domain training data."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import build_domain_data as bdd  # noqa: E402

    passed = total = 0
    for tag, facts in (("PROG", bdd.PROGRAMMING), ("DESIGN", bdd.DESIGN)):
        for i, (ar_qs, ar_a, _en_qs, _en_a) in enumerate(facts, 1):
            keys_word = [w for w in ar_a.split() if len(w) > 3]
            for q in ar_qs[:2]:
                agent.reset_history()
                reply = agent.chat(q)
                hit = sum(1 for w in keys_word if w in reply) / max(1, len(keys_word))
                ok = hit > 0.35
                passed += int(ok)
                total += 1
                print(f"[{'PASS' if ok else 'FAIL'}] {tag}{i}: {q!r} -> {reply!r} (overlap={hit:.2f})")
    print(f"\n{passed}/{total} trained Arabic domain prompts roughly correct")
    return passed, total


def main():
    args = sys.argv[1:]
    model = os.path.join(ROOT, "checkpoints", "noor-small.npz")
    trained = False
    if args and args[0] == "--trained":
        trained = True
        args.pop(0)
    if args and args[0].endswith(".npz"):
        model = args.pop(0)
    temperature = float(args[0]) if len(args) > 0 else 0.3
    seed = int(args[1]) if len(args) > 1 else 7
    tok = os.path.join(ROOT, "checkpoints", "tokenizer.json")
    with tempfile.TemporaryDirectory() as td:
        agent = NoorAgent(model, tok, memory_path=os.path.join(td, "m.json"),
                          temperature=temperature, seed=seed)
        if trained:
            return run_trained(agent)
        passed = 0
        for name, q, keys in CHECKS:
            agent.reset_history()
            reply = agent.chat(q)
            ok = any(k in reply for k in keys)
            passed += int(ok)
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {q!r} -> {reply!r}")
    print(f"\n{passed}/{len(CHECKS)} held-out domain checks passed")
    return passed, len(CHECKS)


if __name__ == "__main__":
    p, t = main()
    sys.exit(0 if p == t else 1)
