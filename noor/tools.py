"""Real tools the agent can call: calculator, clock, and persistent memory."""
from __future__ import annotations

import ast
import operator
import re
from datetime import datetime

WEEKDAYS_AR = {
    0: "الاثنين",
    1: "الثلاثاء",
    2: "الأربعاء",
    3: "الخميس",
    4: "الجمعة",
    5: "السبت",
    6: "الأحد",
}

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def format_number(value):
    if isinstance(value, bool):
        return "خطأ"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return "خطأ"
        if abs(value - round(value)) < 1e-9 and abs(value) < 1e15:
            return str(int(round(value)))
        s = f"{value:.4f}".rstrip("0").rstrip(".")
        return s if s not in ("", "-0") else "0"
    return "خطأ"


def safe_calc(expr: str) -> str:
    """Evaluate a basic arithmetic expression safely (no eval)."""
    expr = (expr or "").strip().replace("×", "*").replace("÷", "/").replace("^", "**")
    if not expr or len(expr) > 80:
        return "خطأ"
    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_node(tree.body)
    except Exception:
        return "خطأ"
    if isinstance(value, complex):
        return "خطأ"
    return format_number(value)


def _eval_node(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("bad constant")
    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise ValueError("bad op")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 12 or abs(left) > 1e6:
                raise ValueError("too big")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        op = _UNARY.get(type(node.op))
        if op is None:
            raise ValueError("bad unary")
        return op(_eval_node(node.operand))
    raise ValueError("unsupported node")


def now_value(what: str = "time", now: datetime | None = None) -> str:
    now = now or datetime.now()
    what = (what or "time").strip().lower()
    if what in ("time", "الوقت", "ساعة", "الساعة"):
        return now.strftime("%H:%M")
    if what in ("date", "التاريخ", "تاريخ"):
        return now.strftime("%Y-%m-%d")
    if what in ("day", "اليوم", "يوم"):
        return WEEKDAYS_AR[now.weekday()]
    if what in ("datetime", "now", "الوقت والتاريخ"):
        return now.strftime("%Y-%m-%d %H:%M")
    return now.strftime("%H:%M")


# --------------------------------------------------------------- memory helpers
def memory_lines(memory: dict) -> list[str]:
    """Render stored memory as lines for the <mem> block (order is fixed)."""
    lines = []
    if memory.get("name"):
        lines.append(f"الاسم: {memory['name']}")
    if memory.get("likes"):
        lines.append(f"يحب: {memory['likes']}")
    for k in sorted(memory):
        if k in ("name", "likes") or not memory[k]:
            continue
        lines.append(f"{k}: {memory[k]}")
    return lines


def render_mem_block(memory: dict) -> str:
    lines = memory_lines(memory)
    body = "".join(line + "\n" for line in lines)
    return f"<mem>\n{body}</mem>\n"


def remember(key: str, value: str, memory: dict) -> str:
    key = key.strip()
    value = value.strip()
    if not key or not value:
        return "خطأ في الحفظ"
    memory[key] = value
    if key == "name":
        return f"تم حفظ الاسم: {value}"
    if key == "likes":
        return f"تم حفظ: يحب {value}"
    return f"تم حفظ: {key}={value}"


def forget(key: str, memory: dict) -> str:
    key = key.strip()
    if key == "all":
        memory.clear()
        return "تم مسح كل الذاكرة"
    if key in memory:
        del memory[key]
    if key == "name":
        return "تم مسح الاسم"
    if key == "likes":
        return "تم مسح: يحب"
    return f"تم مسح: {key}"


# ----------------------------------------------------------------- tool runner
TOOL_RE = re.compile(r"<tool>(.*?)</tool>", re.S)


def parse_tool_call(text: str):
    """Extract (name, arg) from the first <tool>...</tool> in text, or None."""
    m = TOOL_RE.search(text or "")
    if not m:
        return None
    inner = m.group(1).strip()
    if not inner:
        return None
    parts = inner.split(None, 1)
    name = parts[0].strip().lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    return name, arg


def run_tool(name: str, arg: str, memory: dict, now: datetime | None = None) -> str:
    """Execute a tool call. Returns the text that goes into <tool>RESULT."""
    name = (name or "").strip().lower()
    if name in ("calc", "calculator", "حاسبة"):
        return safe_calc(arg)
    if name in ("now", "time", "date", "clock", "وقت"):
        return now_value(arg or "time", now=now)
    if name in ("remember", "remember_name", "remember_likes", "save", "تذكر"):
        if "=" in arg:
            key, value = arg.split("=", 1)
        elif name == "remember_name":
            key, value = "name", arg
        elif name == "remember_likes":
            key, value = "likes", arg
        else:
            key, value = arg, ""
        return remember(key, value, memory)
    if name in ("forget", "forget_name", "forget_likes", "delete", "انسى"):
        if name == "forget_name":
            arg = "name"
        elif name == "forget_likes":
            arg = "likes"
        return forget(arg or "all", memory)
    return f"أداة غير معروفة: {name}"


def execute_tool_text(call_text: str, memory: dict, now: datetime | None = None):
    """Run the tool inside a '<tool>...</tool>' string. Returns (result, name, arg)."""
    parsed = parse_tool_call(call_text)
    if parsed is None:
        return None, None, None
    name, arg = parsed
    result = run_tool(name, arg, memory, now=now)
    return result, name, arg
