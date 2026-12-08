# -*- coding: utf-8 -*-
"""
Nutrition calculation module (table lookup)

Input: the 4 fields collected by the agent
    {"dish": ..., "serving_size": ..., "cooking_style": ..., "condiments": ...}

Output:
    grams / kcal / protein / fat / carbs for every item, plus totals and notes.

Data notes:
    Values are approximate per 100 g of edible portion, based on common entries
    of the China Food Composition Table. Home cooking varies +/-20%, so treat
    these as demo-grade numbers, not clinical data.

Run standalone (no network, no model call):
    python nutrition.py
"""

import re

# ==========================================
# Data tables
# ==========================================
# name -> (per 100 g: kcal, protein g, fat g, carbs g), default serving in g, aliases
FOODS = {
    "Braised chicken rice": ((165, 7.5, 6.0, 20.0), 550,
                             ("黄焖鸡米饭", "黄焖鸡", "黄焖鸡饭", "braised chicken with rice")),
    "Steamed rice": ((116, 2.6, 0.3, 25.9), 200, ("白米饭", "米饭", "饭", "rice")),
    "Egg fried rice": ((186, 5.0, 6.5, 26.0), 350, ("蛋炒饭", "炒饭", "fried rice")),
    "Tomato and egg stir-fry": ((105, 5.5, 7.0, 4.5), 250,
                                ("番茄炒蛋", "西红柿炒鸡蛋", "番茄炒鸡蛋", "西红柿炒蛋",
                                 "tomato and egg", "tomato egg")),
    "Kung Pao chicken": ((190, 14.0, 12.0, 7.0), 200, ("宫保鸡丁",)),
    "Yu-xiang shredded pork": ((185, 10.0, 13.0, 8.0), 200, ("鱼香肉丝",)),
    "Braised pork belly": ((400, 9.0, 38.0, 8.0), 150, ("红烧肉",)),
    "Mapo tofu": ((130, 8.5, 9.0, 5.0), 250, ("麻婆豆腐",)),
    "Shredded pork with green pepper": ((145, 11.0, 9.5, 5.0), 200, ("青椒肉丝",)),
    "Hot and sour potato shreds": ((95, 2.0, 5.0, 11.0), 200, ("酸辣土豆丝", "土豆丝")),
    "Beef noodles": ((110, 6.0, 3.0, 14.0), 550, ("牛肉面", "拉面", "兰州拉面")),
    "Dumplings": ((220, 7.0, 10.0, 25.0), 250, ("饺子", "水饺", "猪肉饺子")),
    "Steamed pork bun": ((225, 7.5, 9.0, 28.0), 150, ("包子", "肉包", "肉包子")),
    "Fried dough stick": ((388, 7.0, 22.0, 40.0), 100, ("油条",)),
    "Soy milk": ((31, 3.0, 1.6, 1.2), 300, ("豆浆",)),
    "Milk": ((54, 3.0, 3.2, 3.4), 250, ("牛奶", "纯牛奶")),
    "Yogurt": ((72, 2.5, 2.7, 9.3), 200, ("酸奶",)),
    "Fried chicken": ((279, 20.0, 18.0, 10.0), 200, ("炸鸡", "鸡块", "炸鸡块")),
    "Hamburger": ((250, 12.0, 11.0, 26.0), 220, ("汉堡", "汉堡包")),
    "French fries": ((298, 3.4, 15.0, 38.0), 120, ("薯条", "fries")),
    "Pizza": ((266, 11.0, 10.0, 33.0), 200, ("披萨", "比萨")),
    "Malatang": ((120, 8.0, 6.0, 8.0), 500, ("麻辣烫",)),
    "Rice noodles": ((105, 4.0, 2.5, 16.0), 500, ("米线", "过桥米线")),
    "Rice porridge": ((46, 1.1, 0.3, 9.9), 300, ("白粥", "粥", "稀饭", "小米粥", "congee")),
    "Steamed fish": ((105, 17.0, 3.5, 1.0), 250, ("清蒸鱼", "蒸鱼", "清蒸鲈鱼")),
    "Boiled fish in chili broth": ((160, 14.0, 10.0, 3.0), 350, ("水煮鱼", "酸菜鱼")),
    "Stir-fried greens": ((60, 1.8, 4.0, 4.0), 200,
                          ("炒青菜", "青菜", "小白菜", "炒时蔬", "清炒时蔬")),
    "Cucumber salad": ((45, 1.0, 2.5, 4.0), 150, ("凉拌黄瓜", "拍黄瓜")),
    "Chicken salad": ((90, 10.0, 4.0, 5.0), 300, ("鸡胸肉沙拉", "沙拉", "蔬菜沙拉")),
    "Sandwich": ((230, 9.0, 8.0, 28.0), 180, ("三明治",)),
    "Jianbing": ((260, 8.0, 12.0, 30.0), 250, ("煎饼果子", "煎饼")),
    "BBQ skewers": ((250, 20.0, 16.0, 5.0), 200, ("烧烤", "烤肉", "烤串", "撸串")),
    "Hot pot": ((150, 9.0, 9.0, 6.0), 600, ("火锅",)),
    "Luosifen": ((130, 5.0, 5.5, 16.0), 500, ("螺蛳粉",)),
    "Rice bowl with topping": ((155, 6.0, 5.0, 21.0), 500, ("盖浇饭", "盖饭")),
    "Boiled egg": ((144, 13.0, 9.0, 1.0), 50, ("水煮蛋", "鸡蛋", "煮鸡蛋", "白煮蛋", "egg")),
    "Cola": ((43, 0.0, 0.0, 10.8), 330, ("可乐", "汽水", "碳酸饮料")),
}

# Fallback for anything not in the table (flagged as an estimate)
GENERIC = ((150, 6.0, 6.0, 18.0), 300)

# Cooking style adjusts the whole dish (home-style tables already contain oil)
COOKING_FACTORS = (
    (("deep-fried", "deep fried", "fried", "crispy", "tempura",
      "油炸", "炸", "干锅", "干煸", "酥"), 1.25, 1.35),
    (("braised", "stewed", "roasted", "grilled", "red-braised",
      "红烧", "焖", "卤", "烧", "炖", "烤", "回锅"), 1.10, 1.15),
    (("stir-fried", "stir fried", "sauteed", "sautéed", "pan-fried",
      "爆炒", "炒", "煎", "焗", "铁板"), 1.05, 1.08),
    (("steamed", "boiled", "poached", "cold", "raw",
      "清蒸", "蒸", "白灼", "水煮", "凉拌", "拌"), 1.00, 1.00),
    (("soup", "broth", "汤", "煮", "汆"), 0.95, 0.95),
)

# Extra condiments: keyword -> (kcal, protein g, fat g, carbs g) per typical serving
CONDIMENT_ADDONS = {
    "chili oil": (90, 0.0, 10.0, 0.0),
    "辣椒油": (90, 0.0, 10.0, 0.0),
    "红油": (90, 0.0, 10.0, 0.0),
    "sesame paste": (120, 2.0, 11.0, 4.0),
    "芝麻酱": (120, 2.0, 11.0, 4.0),
    "mayonnaise": (140, 0.5, 15.0, 2.0),
    "mayo": (140, 0.5, 15.0, 2.0),
    "沙拉酱": (140, 0.5, 15.0, 2.0),
    "cheese": (80, 4.0, 6.0, 1.0),
    "芝士": (80, 4.0, 6.0, 1.0),
    "butter": (100, 0.1, 11.0, 0.0),
    "黄油": (100, 0.1, 11.0, 0.0),
    "sugar": (50, 0.0, 0.0, 12.0),
    "糖": (50, 0.0, 0.0, 12.0),
    "honey": (60, 0.0, 0.0, 15.0),
    "蜂蜜": (60, 0.0, 0.0, 15.0),
    "sesame": (35, 1.2, 3.0, 1.5),
    "芝麻": (35, 1.2, 3.0, 1.5),
    "peanuts": (60, 2.5, 5.0, 2.0),
    "花生": (60, 2.5, 5.0, 2.0),
    "ketchup": (30, 0.3, 0.0, 7.0),
    "番茄酱": (30, 0.3, 0.0, 7.0),
    "sauce": (60, 1.0, 4.0, 5.0),
    "gravy": (60, 1.0, 4.0, 5.0),
    "酱汁": (60, 1.0, 4.0, 5.0),
    "卤汁": (60, 1.0, 4.0, 5.0),
    "soy sauce": (10, 0.8, 0.0, 1.0),
    "酱油": (10, 0.8, 0.0, 1.0),
    "生抽": (10, 0.8, 0.0, 1.0),
    "vinegar": (5, 0.0, 0.0, 1.0),
    "醋": (5, 0.0, 0.0, 1.0),
}

# Serving words -> multiplier of the default serving
SERVING_WORDS = (
    (("extra large", "double", "two servings", "two bowls",
      "超大", "两份", "两碗", "2份", "2碗"), 2.0),
    (("large", "big", "generous", "大份", "一大份", "很多", "加量", "大碗"), 1.3),
    (("medium", "regular", "normal", "one serving",
      "中份", "正常", "一份", "一碗", "标准"), 1.0),
    (("small", "half", "little", "小份", "一小份", "半份", "小碗", "一点", "少量", "半碗"), 0.7),
)

_NUM_UNIT = re.compile(
    r"(\d+(?:\.\d+)?)\s*(kilograms|kilogram|kg|Kg|KG|lbs|lb|ounces|ounce|oz|grams|gram|克|g|G|ml|ML|斤|两)"
)


# ==========================================
# Helpers
# ==========================================
def _norm(text):
    """Normalise: drop spaces and punctuation, lowercase, to make matching easier."""
    if not text:
        return ""
    text = str(text).lower()
    return re.sub(r"[\s，,。.、+＋/|｜和与及]+", "", text)


def split_dishes(dish):
    """Split 'Steamed rice + Tomato and egg stir-fry' into separate foods."""
    if not dish:
        return []
    # Only split on explicit separators: "Tomato and egg stir-fry" is one dish.
    parts = re.split(r"[+＋、,，/|｜]| plus ", str(dish))
    return [p.strip() for p in parts if p.strip()]


def match_food(name):
    """Return (canonical name, data). Longest alias wins so 'rice' cannot steal the match."""
    key = _norm(name)
    if not key:
        return None, None
    candidates = []
    for food, (per100, serving, aliases) in FOODS.items():
        for alias in (food,) + tuple(aliases):
            candidates.append((_norm(alias), food))
    candidates.sort(key=lambda x: len(x[0]), reverse=True)
    for alias_key, food in candidates:
        if alias_key and alias_key in key:
            return food, FOODS[food]
    return None, None


def parse_grams(text):
    """Pull grams out of 'a large portion, about 400 g'; return None if not found."""
    if not text:
        return None
    s = str(text)
    if "半斤" in s:
        return 250.0
    m = _NUM_UNIT.search(s)
    if not m:
        return None
    value = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("kilogram") or unit == "kg":
        return value * 1000
    if unit in ("lbs", "lb"):
        return value * 453.6
    if unit in ("ounces", "ounce", "oz"):
        return value * 28.35
    if unit == "斤":
        return value * 500
    if unit == "两":
        return value * 50
    return value  # grams / ml, treated as 1:1


def serving_factor(text):
    """Multiplier from wording like 'large portion'; defaults to 1.0."""
    s = _norm(text)
    if not s:
        return 1.0
    for words, factor in SERVING_WORDS:
        for w in words:
            if _norm(w) in s:
                return factor
    return 1.0


def cooking_factor(style):
    """Return (kcal multiplier, fat multiplier)."""
    s = _norm(style)
    if not s:
        return 1.0, 1.0
    for words, kcal_f, fat_f in COOKING_FACTORS:
        for w in words:
            if _norm(w) in s:
                return kcal_f, fat_f
    return 1.0, 1.0


def condiment_items(text):
    """Turn 'chili oil and sauce' into a list of add-on items."""
    s = _norm(text)
    found = []
    if not s:
        return found
    for word, addon in CONDIMENT_ADDONS.items():
        if _norm(word) in s:
            found.append((word, addon))
    return found


# ==========================================
# Main
# ==========================================
def analyze(state):
    """Analyse one meal from the 4 fields; returns a dict, or None when no dish."""
    state = state or {}
    dish = (state.get("dish") or "").strip()
    if not dish:
        return None

    parts = split_dishes(dish) or [dish]
    grams = parse_grams(state.get("serving_size"))
    factor = serving_factor(state.get("serving_size"))

    matched = []
    for p in parts:
        food, data = match_food(p)
        matched.append({"input": p, "food": food, "data": data})

    # With a total gram figure, split it by default serving weights;
    # otherwise use each dish's default serving times the wording multiplier.
    known_defaults = sum(m["data"][1] for m in matched if m["data"])
    items = []
    for m in matched:
        data = m["data"] or GENERIC
        per100, default_serving = data[0], data[1]
        if grams:
            ratio = (default_serving / known_defaults) if known_defaults else 1.0 / len(matched)
            g = grams * ratio
        else:
            g = default_serving * factor
        items.append({
            "name": m["food"] or m["input"],
            "matched": m["data"] is not None,
            "grams": round(g, 1),
            "kcal": per100[0] * g / 100,
            "protein": per100[1] * g / 100,
            "fat": per100[2] * g / 100,
            "carbs": per100[3] * g / 100,
        })

    kcal = sum(i["kcal"] for i in items)
    protein = sum(i["protein"] for i in items)
    fat = sum(i["fat"] for i in items)
    carbs = sum(i["carbs"] for i in items)

    # Cooking style adjustment
    kcal_f, fat_f = cooking_factor(state.get("cooking_style"))
    kcal *= kcal_f
    fat *= fat_f
    notes = []
    if kcal_f != 1.0 or fat_f != 1.0:
        notes.append(f"{state.get('cooking_style')}: kcal x{kcal_f:.2f}, fat x{fat_f:.2f}")

    # Condiment add-ons
    for word, (add_kcal, add_p, add_fat, add_c) in condiment_items(state.get("condiments")):
        kcal += add_kcal
        protein += add_p
        fat += add_fat
        carbs += add_c
        items.append({
            "name": f"Condiment: {word}",
            "matched": True,
            "grams": None,
            "kcal": add_kcal,
            "protein": add_p,
            "fat": add_fat,
            "carbs": add_c,
        })
        notes.append(f"added {word}, +{add_kcal:.0f} kcal")

    unmatched = [i["name"] for i in items if not i["matched"]]
    if unmatched:
        notes.append("not in the table, estimated: " + ", ".join(unmatched))

    result = {
        "items": [{
            "name": i["name"],
            "grams": i["grams"],
            "kcal": round(i["kcal"]),
            "protein": round(i["protein"], 1),
            "fat": round(i["fat"], 1),
            "carbs": round(i["carbs"], 1),
        } for i in items],
        "totals": {
            "kcal": round(kcal),
            "protein": round(protein, 1),
            "fat": round(fat, 1),
            "carbs": round(carbs, 1),
            "grams": round(sum(i["grams"] for i in items if i["grams"])),
        },
        "notes": notes,
        "confidence": "table" if not unmatched else "estimate",
        "text": "",
    }
    result["text"] = format_text(result)
    return result


def advice(result):
    """One short, non-medical tip."""
    t = result["totals"]
    if t["kcal"] >= 900:
        return "That is a heavy meal - consider half the rice next time."
    if t["kcal"] <= 350:
        return "Quite light - add a fruit or an egg so you do not get hungry."
    if t["fat"] >= 35:
        return "Fairly high in fat - go easy on the oil next time."
    if t["protein"] <= 12:
        return "Low on protein - add an egg or some tofu."
    return "Reasonably balanced overall."


def format_text(result):
    t = result["totals"]
    head = (f"About {t['kcal']} kcal "
            f"(protein {t['protein']} g / fat {t['fat']} g / carbs {t['carbs']} g). ")
    return head + advice(result)


# ==========================================
# Self test (python nutrition.py)
# ==========================================
if __name__ == "__main__":
    samples = [
        {"dish": "Braised chicken rice", "serving_size": "a large portion, about 400 g",
         "cooking_style": "braised", "condiments": "chili oil and sauce"},
        {"dish": "Steamed rice + Tomato and egg stir-fry", "serving_size": None,
         "cooking_style": None, "condiments": None},
        {"dish": "Fried chicken", "serving_size": "two pieces",
         "cooking_style": "deep-fried", "condiments": "ketchup"},
        {"dish": "黄焖鸡米饭", "serving_size": "400克",
         "cooking_style": "红烧", "condiments": "辣椒油"},
        {"dish": "Unknown dish", "serving_size": "one serving",
         "cooking_style": None, "condiments": None},
    ]
    for s in samples:
        print("=" * 60)
        print("input:", s)
        r = analyze(s)
        if r is None:
            print("  -> None (no dish)")
            continue
        for it in r["items"]:
            print(f"  - {it['name']}: {it['kcal']} kcal, P {it['protein']}g, "
                  f"F {it['fat']}g, C {it['carbs']}g")
        print("  totals:", r["totals"], "| confidence:", r["confidence"])
        if r["notes"]:
            print("  notes:", " / ".join(r["notes"]))
        print("  text:", r["text"])
