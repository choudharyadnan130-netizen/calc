import ast
import math
import operator

import streamlit as st

st.set_page_config(page_title="Calculator", page_icon="🧮", layout="centered")

st.markdown(
    """
    <style>
    :root { --bg:#0f172a; --panel:#172554; --display:#020617; --key:#334155; --accent:#8b5cf6; }
    .stApp { background: radial-gradient(circle at top, #1e1b4b 0, #0f172a 55%, #020617 100%); }
    .block-container { max-width: 520px !important; padding-top: 2.5rem; }
    h1 { color: #f8fafc !important; text-align: center; letter-spacing: -1px; }
    [data-testid="stMarkdownContainer"] p { color: #cbd5e1; }
    .calc-shell { background: rgba(15,23,42,.82); border: 1px solid rgba(148,163,184,.14); border-radius: 28px; padding: 22px; box-shadow: 0 24px 70px rgba(0,0,0,.35); }
    .display { background: var(--display); color: #fff; min-height: 112px; border-radius: 18px; padding: 18px 20px; margin-bottom: 14px; display: flex; flex-direction: column; justify-content: center; align-items: flex-end; overflow: hidden; }
    .expression { color: #94a3b8; font-size: 17px; min-height: 24px; }
    .result { font-size: 42px; font-weight: 700, line-height: 1.15; }
    div.stButton > button { width: 100%; height: 68px; border-radius: 16px; border: 1px solid rgba(148,163,184,.12); background: #334155; color: #f8fafc; font-size: 21px; font-weight: 700; box-shadow: 0 5px 0 #1e293b; }
    div.stButton > button:hover { border-color: #8b5cf6; background: #475569; color: #fff; }
    div.stButton > button:active { transform: translateY(3px); box-shadow: 0 2px 0 #1e293b; }
    .operator-key button { background: #7c3aed !important; box-shadow: 0 5px 0 #4c1d95 !important; }
    .action-key button { background: #475569 !important; box-shadow: 0 5px 0 #1e293b !important; }
    .equals-key button { background: #2563eb !important; box-shadow: 0 5px 0 #1e3a8a !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧮 Calculator")

if "expression" not in st.session_state:
    st.session_state.expression = ""
if "answer" not in st.session_state:
    st.session_state.answer = "0"
if "history" not in st.session_state:
    st.session_state.history = []


def calculate(value: str):
    allowed = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in allowed:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(left) > 1e6:
                raise ValueError("Number too large")
            return allowed[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed:
            return allowed[type(node.op)](evaluate(node.operand))
        raise ValueError("Invalid expression")

    tree = ast.parse(value, mode="eval")
    result = evaluate(tree)
    if isinstance(result, float) and not math.isfinite(result):
        raise ValueError("Result is not a finite number")
    if abs(result) > 1e15:
        raise ValueError("Number too large")
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return format(result, ".12g")


def press(label: str):
    expression = st.session_state.expression

    if label == "AC":
        st.session_state.expression = ""
        st.session_state.answer = "0"
    elif label == "⌫":
        st.session_state.expression = expression[:-1]
    elif label == "=":
        if expression:
            try:
                answer = calculate(expression)
                st.session_state.history.insert(0, (expression, answer))
                st.session_state.history = st.session_state.history[:8]
                st.session_state.answer = answer
                st.session_state.expression = answer
            except (SyntaxError, ArithmeticError, ValueError, ZeroDivisionError):
                st.session_state.answer = "Error"
    elif label == "%":
        if expression and expression[-1] not in "+-*/":
            st.session_state.expression = expression + "/100"
    else:
        replacements = {"×": "*", "÷": "/", "−": "-"}
        token = replacements.get(label, label)
        if st.session_state.answer == "Error":
            st.session_state.expression = ""
            st.session_state.answer = "0"
        st.session_state.expression = st.session_state.expression + token


st.markdown('<div class="calc-shell">', unsafe_allow_html=True)
st.markdown(
    f'<div class="display"><div class="expression">{st.session_state.expression or "Ready"}</div><div class="result">{st.session_state.answer}</div></div>',
    unsafe_allow_html=True,
)

keys = [
    ["AC", "⌫", "%", "÷"],
    ["7", "8", "9", "×"],
    ["4", "5", "6", "−"],
    ["1", "2", "3", "+"],
    ["(", "0", ".", "="],
]

for row in keys:
    cols = st.columns(4)
    for index, (label, col) in enumerate(zip(row, cols)):
        css_class = ""
        if label in {"÷", "×", "−", "+", "%"}:
            css_class = "operator-key"
        elif label in {"AC", "⌫", "("}:
            css_class = "action-key"
        elif label == "=":
            css_class = "equals-key"
        with col:
            st.markdown(f'<div class="{css_class}">', unsafe_allow_html=True)
            st.button(label, key=f"key_{label}", on_click=press, args=(label,))
            st.markdown("</div>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

if st.session_state.history:
    st.subheader("Recent calculations")
    for expression, answer in st.session_state.history:
        left, right = st.columns([4, 1])
        left.caption(expression)
        right.markdown(f"**{answer}**")
