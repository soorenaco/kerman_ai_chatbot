#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ساخت دیتاست گفتگومحور برای fine-tuning یک «مشاور سرمایه‌گذاری».
ورودی : projects.json (۹۹ پروژه)  +  system_prompt.txt
خروجی : finetune.jsonl  (+ split آموزش/ارزیابی)
فرمت  : OpenAI chat fine-tuning  ->  {"messages":[{role,content}, ...]}
"""
import os, json, random, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
random.seed(42)

# ---------------------------------------------------------------- بارگذاری داده
ZWNJ = "\u200c"
def strip_zwnj_keys(o):
    """حذف نیم‌فاصله از کلیدها تا دسترسی به دیکشنری مقاوم و قابل‌اعتماد شود."""
    if isinstance(o, dict):
        return {k.replace(ZWNJ, ""): strip_zwnj_keys(v) for k, v in o.items()}
    if isinstance(o, list):
        return [strip_zwnj_keys(x) for x in o]
    return o

with open(os.path.join(HERE, "dataset_v11.json"), encoding="utf-8") as f:
    RAW = strip_zwnj_keys(json.load(f))
PROJECTS_RAW = RAW[list(RAW.keys())[0]]      # کلید سطح‌بالا: «پروژه‌ها»

with open(os.path.join(HERE, "system_prompt.txt"), encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read().strip()

# ---------------------------------------------------------------- ابزار کمکی
_FA = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
def fa(s):  return str(s).translate(_FA)
def num(x):
    if x is None: return "—"
    if isinstance(x, float) and x.is_integer(): x = int(x)
    return fa(str(x).replace(".", "٫"))

def g(d, *keys, default=None):
    """دسترسی تودرتوی امن (با کلیدهای بدون نیم‌فاصله)."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def flat(p):
    pr = p.get("پروژه", {})
    fi = p.get("مالی", {})
    return {
        "title":       pr.get("عنوان"),
        "subtitle":    pr.get("زیرعنوان"),
        "industry":    pr.get("صنعت"),
        "subindustry": pr.get("زیرصنعت"),
        "location":    pr.get("موقعیت"),
        "desc":        pr.get("توضیحات"),
        "exec_status": pr.get("وضعیت اجرا"),
        "fin_status":  pr.get("وضعیت تأمین مالی"),
        "risks":       pr.get("ریسکهای کلیدی", []) or [],
        "region":      pr.get("منطقه"),
        "cap_range":   pr.get("رنج سرمایه"),
        "payback":     pr.get("دوره بازگشت سرمایه (سال)"),
        "risk_level":  pr.get("سطح ریسک"),
        "currency":    fi.get("واحد پول", "میلیون یورو"),
        "total_inv":   g(fi, "تفکیک سرمایهگذاری", "کل سرمایهگذاری"),
        "inv":         fi.get("تفکیک سرمایهگذاری", {}) or {},
        "fx_cap":      g(fi, "تحلیل سرمایهگذاری", "درصد سرمایه به ارز خارجی"),
        "build_years": g(fi, "تحلیل سرمایهگذاری", "دوره ساخت (سال)"),
        "ebit":        g(fi, "تحلیل سرمایهگذاری", "سود عملیاتی (EBIT)"),
        "net_profit":  g(fi, "تحلیل سرمایهگذاری", "سود خالص"),
        "irr":         g(fi, "تحلیل سرمایهگذاری", "نرخ بازده داخلی (IRR) درصد"),
        "npv":         g(fi, "تحلیل سرمایهگذاری", "ارزش فعلی خالص با نرخ تنزیل ۱۰٪"),
        "products":    g(fi, "تفکیک درآمد", "محصولات", default=[]) or [],
        "annual_rev":  g(fi, "تفکیک درآمد", "درآمد سالانه"),
        "fx_rev":      g(fi, "تفکیک درآمد", "درصد درآمد به ارز خارجی"),
        "market":      g(fi, "تفکیک درآمد", "بازار"),
        "cost_cats":   g(fi, "تفکیک هزینهها", "دستهها", default=[]) or [],
        "annual_cost": g(fi, "تفکیک هزینهها", "هزینه سالانه"),
        "fx_cost":     g(fi, "تفکیک هزینهها", "درصد هزینه به ارز خارجی"),
        "cf_years":    g(fi, "جریان نقدی", "سالها", default=[]) or [],
        "cf_values":   g(fi, "جریان نقدی", "مقادیر", default=[]) or [],
    }

P = [flat(p) for p in PROJECTS_RAW]

def breakeven(d):
    cum = 0.0
    for y, v in zip(d["cf_years"], d["cf_values"]):
        cum += v
        if cum >= 0: return y
    return None

def card(d):
    return (f"• **{d['title']}** — {d['industry']}/{d['subindustry']}، {d['location']}؛ "
            f"سرمایه {num(d['total_inv'])} م.یورو، IRR {num(d['irr'])}٪، "
            f"بازگشت {num(d['payback'])} سال، ریسک {d['risk_level']}.")

DISCLAIMER = [
    "\n\nیادآوری: این تحلیل جنبهٔ مشاوره‌ای دارد و تصمیم نهایی پس از راستی‌آزمایی (Due Diligence) با شماست.",
    "\n\n(توجه: ارقام بر پایهٔ پیش‌بینی طرح است؛ پیش از سرمایه‌گذاری، بررسی میدانی و حقوقی توصیه می‌شود.)",
    "", "",   # گاهی بدون disclaimer تا تکراری نشود
]

CONVS = []
def add(messages):
    CONVS.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages})

# ---------------------------------------------------------------- سناریو ۱: معرفی پروژه
ASK_OVERVIEW = [
    "درباره پروژه «{t}» توضیح بده.",
    "پروژه «{t}» چیست؟ یک معرفی کامل بده.",
    "می‌خواهم دربارهٔ «{t}» بیشتر بدانم.",
    "اطلاعات کلی پروژهٔ «{t}» را برایم بگو.",
]
def a_overview(d):
    s = [f"**{d['title']}**"]
    if d["subtitle"]: s.append(f"_{d['subtitle']}_")
    s.append("")
    s.append(f"این فرصت در حوزهٔ «{d['industry']} – {d['subindustry']}» و در {d['location']} (منطقهٔ {d['region']}) تعریف شده است.")
    if d["desc"]: s.append(d["desc"] + ".")
    s.append("")
    s.append("**نگاه کلی مالی:**")
    s.append(f"- کل سرمایهٔ موردنیاز: {num(d['total_inv'])} {d['currency']}")
    s.append(f"- نرخ بازده داخلی (IRR): {num(d['irr'])}٪")
    s.append(f"- دورهٔ بازگشت سرمایه: حدود {num(d['payback'])} سال")
    if d["annual_rev"] is not None:
        s.append(f"- درآمد سالانهٔ پیش‌بینی‌شده: {num(d['annual_rev'])} {d['currency']}")
    s.append(f"- سطح ریسک: {d['risk_level']} | محدودهٔ سرمایه: {d['cap_range']}")
    if d["exec_status"]:
        s.append(f"\n**وضعیت اجرا:** {d['exec_status']}")
    if d["risks"]:
        s.append("\n**ریسک‌های کلیدی:** " + "، ".join(d["risks"]) + ".")
    s.append(random.choice(DISCLAIMER))
    return "\n".join(x for x in s if x is not None)

for d in P:
    add([{"role": "user", "content": random.choice(ASK_OVERVIEW).format(t=d["title"])},
         {"role": "assistant", "content": a_overview(d)}])

# ---------------------------------------------------------------- سناریو ۲: تحلیل مالی
ASK_FIN = [
    "تحلیل مالی پروژه «{t}» را بده.",
    "وضعیت مالی و بازدهی «{t}» چطور است؟",
    "IRR و بازگشت سرمایهٔ «{t}» چقدر است؟",
    "سودآوری پروژهٔ «{t}» را بررسی کن.",
]
def a_fin(d):
    s = [f"**تحلیل مالی پروژه «{d['title']}»**", "", "**ساختار سرمایه‌گذاری:**",
         f"- کل سرمایه‌گذاری: {num(d['total_inv'])} {d['currency']}"]
    for k in ["تجهیزات", "ساخت و راهاندازی", "مهندسی و دانش فنی", "سرمایه در گردش"]:
        if k in d["inv"]:
            label = k.replace("راهاندازی", "راه‌اندازی")
            s.append(f"  - {label}: {num(d['inv'][k])} م.یورو")
    if d["fx_cap"] is not None:
        s.append(f"- سهم ارز خارجی در سرمایه: {num(d['fx_cap'])}٪")
    s += ["", "**بازدهی و سودآوری:**", f"- نرخ بازده داخلی (IRR): {num(d['irr'])}٪"]
    if d["npv"] is not None:
        s.append(f"- ارزش فعلی خالص (NPV با نرخ تنزیل ۱۰٪): {num(d['npv'])} م.یورو")
    s.append(f"- دورهٔ بازگشت سرمایه: {num(d['payback'])} سال")
    if d["ebit"] is not None:       s.append(f"- سود عملیاتی (EBIT): {num(d['ebit'])} م.یورو در سال")
    if d["net_profit"] is not None: s.append(f"- سود خالص: {num(d['net_profit'])} م.یورو در سال")
    if d["annual_rev"] is not None or d["annual_cost"] is not None:
        s += ["", "**درآمد و هزینهٔ سالانه:**"]
        if d["annual_rev"] is not None:
            s.append(f"- درآمد: {num(d['annual_rev'])} م.یورو (سهم صادرات/ارز: {num(d['fx_rev'])}٪)")
        if d["annual_cost"] is not None:
            s.append(f"- هزینه: {num(d['annual_cost'])} م.یورو")
        if d["products"]:
            prod = "، ".join(
                f"{x.get('نام')} ({num(x.get('ظرفیت (تن در سال)'))} تن/سال)"
                if x.get("ظرفیت (تن در سال)") else str(x.get("نام"))
                for x in d["products"])
            s.append(f"- محصولات: {prod}")
    be = breakeven(d)
    if be is not None:
        s.append(f"\n**جریان نقدی:** نقطهٔ سربه‌سری نقدیِ تجمعی حدود سال {num(be)} برآورد می‌شود.")
    irr = d["irr"] or 0
    verdict = ("بازدهی این طرح در سطح بسیار جذابی است" if irr >= 35 else
               "بازدهی این طرح رقابتی و قابل‌قبول است" if irr >= 20 else
               "بازدهی این طرح محافظه‌کارانه است")
    s.append(f"\n**جمع‌بندی:** {verdict} (IRR {num(d['irr'])}٪) با سطح ریسک {d['risk_level']}.")
    s.append(random.choice(DISCLAIMER))
    return "\n".join(x for x in s if x is not None)

for d in P:
    add([{"role": "user", "content": random.choice(ASK_FIN).format(t=d["title"])},
         {"role": "assistant", "content": a_fin(d)}])

# ---------------------------------------------------------------- سناریو ۳: ریسک‌ها
ASK_RISK = [
    "ریسک‌های پروژه «{t}» چیست؟",
    "خطرات اصلی سرمایه‌گذاری در «{t}» کدام‌اند؟",
    "چه ریسک‌هایی در «{t}» وجود دارد و چطور مدیریت می‌شوند؟",
]
MITIG = {
    "تغییر کیفیت مواد اولیه": "عقد قراردادهای بلندمدت تأمین و استقرار سامانهٔ کنترل کیفیت ورودی",
    "شدت انرژی بالا": "بهینه‌سازی مصرف انرژی و بهره‌گیری از تعرفه‌های صنعتی یا تولید هم‌زمان برق و حرارت",
    "آگاهی محدود بازار داخلی": "سرمایه‌گذاری در بازارسازی و معرفی کاربردهای محصول به مشتریان صنعتی",
    "رقابت با تولیدکنندگان مستقر الیاف شیشه/کربن": "تمرکز بر مزیت قیمتی و کاربردهای تخصصی به‌جای رقابت مستقیم",
}
def mitigation(r):
    return MITIG.get(r, "پایش مستمر، تنوع‌بخشی به تأمین/فروش و تدوین برنامهٔ کاهش ریسک اختصاصی")
def a_risk(d):
    s = [f"**ریسک‌های کلیدی پروژه «{d['title']}»** (سطح کلی ریسک: {d['risk_level']})", ""]
    if not d["risks"]:
        s.append("در داده‌های موجود ریسک خاصی فهرست نشده است؛ با این حال بررسی بازار و تأمین مالی توصیه می‌شود.")
    else:
        for r in d["risks"]:
            s.append(f"- **{r}** ← راهکار کاهش: {mitigation(r)}.")
    s.append(f"\nبا توجه به دورهٔ بازگشت {num(d['payback'])} ساله و IRR {num(d['irr'])}٪، این ریسک‌ها باید در ارزیابی نهایی لحاظ شوند.")
    s.append(random.choice(DISCLAIMER))
    return "\n".join(s)

for d in P:
    add([{"role": "user", "content": random.choice(ASK_RISK).format(t=d["title"])},
         {"role": "assistant", "content": a_risk(d)}])

# ---------------------------------------------------------------- سناریو ۴: تناسب با پروفایل سرمایه‌گذار
PERSONAS = [
    ("محافظه‌کار", "کم",    "حفظ اصل سرمایه و ریسک پایین"),
    ("متعادل",     "متوسط", "توازن میان بازده و ریسک"),
    ("ریسک‌پذیر",  "بالا",  "بازدهی بالا حتی با پذیرش ریسک بیشتر"),
]
def a_suit(d, persona):
    name, pref, goal = persona
    order = {"کم": 0, "متوسط": 1, "بالا": 2}
    diff = order.get(d["risk_level"], 1) - order.get(pref, 1)
    if diff == 0:
        head = f"این پروژه با پروفایل «{name}» شما (هدف: {goal}) هم‌خوانی خوبی دارد."
    elif diff > 0:
        head = f"سطح ریسک این پروژه ({d['risk_level']}) از سطح موردپسند شما ({pref}) بالاتر است؛ پس کمی محتاطانه به آن نگاه کنید."
    else:
        head = f"این پروژه از پروفایل شما محافظه‌کارانه‌تر است؛ امن‌تر اما با بازدهی محتمل کمتر."
    s = [head, "", card(d),
         f"\nبا IRR {num(d['irr'])}٪ و بازگشت {num(d['payback'])} ساله، "
         + ("می‌تواند گزینهٔ مناسبی برای شما باشد." if diff <= 0 or (d['irr'] or 0) >= 30
            else "در صورت پذیرش ریسک بالاتر ارزش بررسی دارد."),
         random.choice(DISCLAIMER)]
    return "\n".join(s)

for d in random.sample(P, 55):
    persona = random.choice(PERSONAS)
    q = random.choice([
        f"من سرمایه‌گذار {persona[0]} هستم؛ پروژهٔ «{d['title']}» برایم مناسب است؟",
        f"با روحیهٔ {persona[0]}، آیا «{d['title']}» انتخاب خوبی است؟",
    ])
    add([{"role": "user", "content": q},
         {"role": "assistant", "content": a_suit(d, persona)}])

# ---------------------------------------------------------------- موتور پیشنهاد (چندپروژه‌ای)
def recommend(filtered, intro, top=3, sort_key=lambda d: -(d["irr"] or 0), empty=None):
    fl = sorted(filtered, key=sort_key)[:top]
    s = [intro, ""]
    if not fl:
        s.append(empty or "متأسفانه موردی دقیقاً منطبق با این معیار یافت نشد. اگر معیار را کمی منعطف کنید، گزینه‌های بیشتری معرفی می‌کنم.")
    else:
        for d in fl: s.append(card(d))
        best = fl[0]
        s.append(f"\n**پیشنهاد نخست:** «{best['title']}» با IRR {num(best['irr'])}٪ و بازگشت {num(best['payback'])} ساله، توازن مناسبی میان بازده و ریسک ({best['risk_level']}) دارد.")
    s.append(random.choice(DISCLAIMER))
    return "\n".join(s)

def push(q, ans):
    add([{"role": "user", "content": q}, {"role": "assistant", "content": ans}])

# فیلتر بر اساس سرمایه
for thr in [1, 2, 5, 10, 20, 50]:
    flt = [d for d in P if (d["total_inv"] is not None and d["total_inv"] <= thr)]
    push(random.choice([
            f"پروژه‌هایی با سرمایهٔ کمتر از {fa(thr)} میلیون یورو معرفی کن.",
            f"با بودجهٔ حدود {fa(thr)} میلیون یورو چه گزینه‌هایی دارم؟",
         ]),
         recommend(flt, f"بر اساس بودجهٔ تا {fa(thr)} میلیون یورو، این گزینه‌ها مناسب‌اند:"))

# فیلتر بر اساس ریسک
for lvl in ["کم", "متوسط", "بالا"]:
    flt = [d for d in P if d["risk_level"] == lvl]
    push(random.choice([
            f"پروژه‌های با ریسک {lvl} را نشانم بده.",
            f"دنبال فرصت‌های کم‌ریسک هستم." if lvl == "کم" else f"چه پروژه‌هایی ریسک {lvl} دارند؟",
         ]),
         recommend(flt, f"پروژه‌های با سطح ریسک «{lvl}» (مرتب‌شده بر اساس بازدهی):"))

# فیلتر بر اساس صنعت
for ind in sorted({d["industry"] for d in P if d["industry"]}):
    flt = [d for d in P if d["industry"] == ind]
    push(random.choice([
            f"بهترین پروژه‌ها در صنعت «{ind}» کدام‌اند؟",
            f"در حوزهٔ {ind} چه فرصت‌هایی هست؟",
         ]),
         recommend(flt, f"برترین فرصت‌های حوزهٔ «{ind}» بر اساس بازدهی:"))

# فیلتر بر اساس منطقه
for reg in sorted({d["region"] for d in P if d["region"]}):
    flt = [d for d in P if d["region"] == reg]
    push(f"پروژه‌های منطقهٔ «{reg}» را معرفی کن.",
         recommend(flt, f"فرصت‌های سرمایه‌گذاری در منطقهٔ «{reg}»:"))

# فیلتر بر اساس بازدهی (IRR)
for thr in [20, 30, 40, 50]:
    flt = [d for d in P if (d["irr"] or 0) >= thr]
    push(random.choice([
            f"پروژه‌هایی با IRR بالای {fa(thr)} درصد می‌خواهم.",
            f"کدام طرح‌ها بازدهی بیشتر از {fa(thr)}٪ دارند؟",
         ]),
         recommend(flt, f"پروژه‌های با نرخ بازده داخلی بالای {fa(thr)}٪:"))

# صادرات‌محور
flt = [d for d in P if (d["fx_rev"] or 0) >= 70]
push("پروژه‌های صادرات‌محور با درآمد ارزی بالا را معرفی کن.",
     recommend(flt, "فرصت‌های با سهم بالای درآمد ارزی (مناسب صادرات):",
               sort_key=lambda d: -(d["fx_rev"] or 0)))

# بازگشت سریع سرمایه
flt = [d for d in P if (d["payback"] is not None and d["payback"] <= 3)]
push("پروژه‌هایی با بازگشت سرمایهٔ سریع (کمتر از ۳ سال) می‌خواهم.",
     recommend(flt, "پروژه‌های با سریع‌ترین بازگشت سرمایه:",
               sort_key=lambda d: (d["payback"] or 99)))

# ---------------------------------------------------------------- معیار ترکیبی
def combined_query(caps, lvl, ind):
    flt = [d for d in P
           if (d["total_inv"] is not None and d["total_inv"] <= caps)
           and d["risk_level"] == lvl
           and (ind is None or d["industry"] == ind)]
    cond = f"سرمایهٔ تا {fa(caps)} میلیون یورو و ریسک {lvl}"
    if ind: cond += f" در حوزهٔ {ind}"
    q = f"دنبال فرصتی با {cond} هستم. چه پیشنهادی داری؟"
    push(q, recommend(flt, f"بر اساس معیار شما ({cond})، گزینه‌های زیر را پیشنهاد می‌کنم:",
                      empty=f"با معیار «{cond}» موردی نیافتم؛ اگر سقف سرمایه را کمی بالا ببرید یا سطح ریسک را منعطف کنید، گزینه‌ها بازتر می‌شوند."))

for _ in range(28):
    caps = random.choice([1, 2, 5, 10, 20, 50, 100])
    lvl  = random.choice(["کم", "متوسط", "بالا"])
    ind  = random.choice([None, None, "صنعت و معدن", "کشاورزی", "خدمات", "انرژی"])
    combined_query(caps, lvl, ind)

# ---------------------------------------------------------------- مقایسهٔ دو پروژه
def a_compare(a, b):
    s = [f"**مقایسهٔ «{a['title']}» و «{b['title']}»**", "",
         f"| شاخص | {a['title']} | {b['title']} |", "|---|---|---|",
         f"| کل سرمایه (م.یورو) | {num(a['total_inv'])} | {num(b['total_inv'])} |",
         f"| IRR (٪) | {num(a['irr'])} | {num(b['irr'])} |",
         f"| بازگشت سرمایه (سال) | {num(a['payback'])} | {num(b['payback'])} |",
         f"| درآمد سالانه (م.یورو) | {num(a['annual_rev'])} | {num(b['annual_rev'])} |",
         f"| سطح ریسک | {a['risk_level']} | {b['risk_level']} |",
         f"| منطقه | {a['region']} | {b['region']} |"]
    better = a if (a["irr"] or 0) >= (b["irr"] or 0) else b
    other  = b if better is a else a
    s.append(f"\n**جمع‌بندی:** از نظر بازدهی، «{better['title']}» (IRR {num(better['irr'])}٪) جلوتر است، "
             f"اما «{other['title']}» ممکن است از نظر ریسک یا حجم سرمایه برای شما مناسب‌تر باشد. "
             f"انتخاب نهایی به بودجه و میزان ریسک‌پذیری شما بستگی دارد.")
    s.append(random.choice(DISCLAIMER))
    return "\n".join(s)

by_ind = {}
for d in P:
    by_ind.setdefault(d["industry"], []).append(d)
pairs = []
for ind, lst in by_ind.items():
    if len(lst) >= 2:
        for _ in range(min(8, len(lst))):
            a, b = random.sample(lst, 2)
            pairs.append((a, b))
random.shuffle(pairs)
for a, b in pairs[:26]:
    push(random.choice([
            f"پروژهٔ «{a['title']}» را با «{b['title']}» مقایسه کن.",
            f"بین «{a['title']}» و «{b['title']}» کدام بهتر است؟",
         ]),
         a_compare(a, b))

# ---------------------------------------------------------------- مکالمهٔ چندمرحله‌ای (پرسش روشن‌کننده)
for _ in range(26):
    caps = random.choice([2, 5, 10, 20, 50])
    lvl  = random.choice(["کم", "متوسط", "بالا"])
    ind  = random.choice(["صنعت و معدن", "کشاورزی", "خدمات", "انرژی"])
    flt = [d for d in P if (d["total_inv"] or 1e9) <= caps and d["risk_level"] == lvl and d["industry"] == ind]
    add([
        {"role": "user", "content": "می‌خواهم سرمایه‌گذاری کنم اما مطمئن نیستم کجا. کمکم می‌کنی؟"},
        {"role": "assistant", "content": "حتماً. برای پیشنهاد دقیق، سه نکته را بگویید:\n۱) چه میزان سرمایه‌ای در نظر دارید (میلیون یورو)؟\n۲) سطح ریسک‌پذیری شما چقدر است (کم / متوسط / بالا)؟\n۳) صنعت یا منطقهٔ موردعلاقه‌ای دارید؟"},
        {"role": "user", "content": f"حدود {fa(caps)} میلیون یورو، ریسک {lvl}، ترجیحاً در حوزهٔ {ind}."},
        {"role": "assistant", "content": recommend(
            flt, f"عالی. بر اساس سرمایهٔ تا {fa(caps)} میلیون یورو، ریسک {lvl} و حوزهٔ {ind}، این گزینه‌ها را پیشنهاد می‌کنم:",
            empty=f"با این معیار دقیق موردی نبود؛ اما اگر سطح ریسک یا سقف سرمایه را کمی تغییر دهید، گزینه‌های خوبی در حوزهٔ {ind} داریم. مایل‌اید معیار را منعطف کنم؟")},
    ])

# ---------------------------------------------------------------- ذخیره و split
seen, out = set(), []
for c in CONVS:
    key = hashlib.md5(json.dumps(c["messages"], ensure_ascii=False).encode()).hexdigest()
    if key in seen: continue
    seen.add(key); out.append(c)
random.shuffle(out)

def dump(path, rows):
    with open(os.path.join(HERE, path), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

dump("finetune.jsonl", out)
split = max(1, int(len(out) * 0.1))
dump("finetune_val.jsonl",   out[:split])
dump("finetune_train.jsonl", out[split:])

print(f"✓ مجموع مکالمات یکتا : {len(out)}")
print(f"  - آموزش (train)     : {len(out) - split}")
print(f"  - ارزیابی (val)     : {split}")
print(f"  - خروجی             : finetune.jsonl / finetune_train.jsonl / finetune_val.jsonl")
