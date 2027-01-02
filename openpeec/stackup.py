"""
General plain-text .proc stackup parser for OpenPEEC.
Parses arbitrary N-layer dielectric/substrate stacks, conductors, vias, GDS layer/datatype
mappings, and companion definition files (layers_gds/geom/elect.txt).
"""
from __future__ import annotations

import ast
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .green import DielectricLayer


@dataclass
class ParsedConductor:
    name: str
    gds_layer: int
    gds_datatype: int
    z_bot_um: float
    thickness_um: float
    sigma_S_m: float
    bias_um: float = 0.0
    is_metal_like: bool = True
    sigma_expr: str = ""
    sigma_unit: str = "s/m"
    sigma_unit_explicit: bool = False
    bias_expr: str = ""


@dataclass
class ParsedVia:
    name: str
    from_layer: str
    to_layer: str
    gds_layer: int
    gds_datatype: int
    z_bot_um: float
    thickness_um: float
    sigma_S_m: float
    r_ohm_per_via: Optional[float] = None
    merge_dist_um: Optional[float] = None
    uses_count: bool = False
    via_area_table: Optional[List[Tuple[float, float]]] = None


@dataclass
class ParsedProcess:
    pdk_name: str
    proc_path: str
    def_files: List[str]
    dielectric_layers: List[DielectricLayer]
    bottom_bc: str
    conductors: Dict[str, ParsedConductor]
    vias: Dict[str, ParsedVia]
    m_top: str
    m_under: str
    via_connect: Optional[str]
    geom_scale: float = 1.0
    num_env: Dict[str, float] = None
    expr_defs: Dict[str, str] = None
    length_scale_um: float = 1.0

    def _eval_dynamic(self, expr: str, width_um: float, spacing_um: float) -> Optional[float]:
        if not expr:
            return None
        env = dict(self.num_env or {})
        env["width"] = float(width_um)
        env["spacing"] = float(spacing_um)
        env.setdefault("via_case", 0.0)
        s = expr
        # Transitively expand all width/spacing/table-dependent define symbols (e.g. metal_clipped_width, uxrho)!
        ed = self.expr_defs or {}
        for _ in range(10):
            changed = False
            for tok in sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s)), key=len, reverse=True):
                raw_def = ed.get(tok) or ed.get(tok.lower())
                if raw_def is not None:
                    s = re.sub(rf"\b{re.escape(tok)}\b", f"({raw_def})", s)
                    changed = True
            if not changed:
                break
        if "table" in s.lower():
            s = _eval_table_expr(s, env, width_um=float(width_um), spacing_um=float(spacing_um))
        return _safe_eval_num(s, env)

    def eval_conductor_bias_um(self, cname: str, width_um: float, spacing_um: float = 3.0) -> float:
        c = self.conductors.get(cname)
        if c is None:
            return 0.0
        if c.bias_expr:
            val = self._eval_dynamic(c.bias_expr, width_um, spacing_um)
            if val is None or (not math.isfinite(val)):
                raise ValueError(
                    f"Dynamic bias expression '{c.bias_expr}' for conductor '{cname}' failed to evaluate "
                    f"at width={width_um} um, spacing={spacing_um} um (got {val!r}); silent fallback is forbidden."
                )
            return float(val * self.length_scale_um)
        return float(c.bias_um)

    def eval_conductor_sigma(self, cname: str, width_um: float, spacing_um: float = 3.0) -> float:
        c = self.conductors.get(cname)
        if c is None:
            return 3.0e7
        if c.sigma_expr:
            val = self._eval_dynamic(c.sigma_expr, width_um, spacing_um)
            if val is None or (not math.isfinite(val)) or val <= 0.0:
                raise ValueError(
                    f"Dynamic conductivity/Rsq expression '{c.sigma_expr}' for conductor '{cname}' failed to evaluate "
                    f"to a positive finite number at width={width_um} um, spacing={spacing_um} um (got {val!r}); "
                    "silent fallback to nominal sigma_S_m is forbidden."
                )
            if c.sigma_unit == "ohms/sq":
                return float(1.0 / (val * c.thickness_um * 1e-6))
            elif c.sigma_unit == "ohm-cm":
                return float(100.0 / val)
            elif getattr(c, "sigma_unit_explicit", False):
                return float(val)
            else:
                return float(val if val > 100.0 else 1.0 / (val * c.thickness_um * 1e-6))
        return float(c.sigma_S_m)


def _eval_table_expr(expr: str, env: Dict[str, float], width_um: float = 4.0, spacing_um: float = 3.0) -> str:
    """Replace any table(var) { ... } blocks in expr with exact 1D/2D bilinearly interpolated float value."""
    while "table" in expr.lower():
        m = re.search(r"table\s*\(([^)]*)\)\s*\{", expr, flags=re.IGNORECASE)
        if not m:
            break
        start = m.start()
        var_name = m.group(1).strip().lower()
        depth = 0
        end = m.end() - 1
        for i in range(m.end() - 1, len(expr)):
            if expr[i] == "{":
                depth += 1
            elif expr[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        body = expr[m.end():end]
        if "table" in body.lower():
            body = _eval_table_expr(body, env, width_um=width_um, spacing_um=spacing_um)
        xs_list, ys_list = [], []
        for entry in _split_top_level_commas(body):
            sp_arr = _split_top_level_arrow(entry)
            if sp_arr is None:
                continue
            lhs, rhs = sp_arr
            xv = _safe_eval_num(lhs, env)
            yv = _safe_eval_num(rhs, env)
            if xv is not None and yv is not None:
                xs_list.append(xv)
                ys_list.append(yv)
        if xs_list:
            xs = np.array(xs_list, dtype=float)
            ys = np.array(ys_list, dtype=float)
            order = np.argsort(xs)
            xs, ys = xs[order], ys[order]
            if "spac" in var_name or var_name == "s":
                q = float(spacing_um)
            elif "wid" in var_name or var_name == "w":
                q = float(width_um)
            elif var_name in env:
                q = float(env[var_name])
            else:
                q = _safe_eval_num(var_name, env)
                if q is None:
                    q = float(np.median(xs))
            val = float(np.interp(q, xs, ys))
        else:
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", body)]
            val = float(np.median(nums)) if nums else 0.05
        expr = expr[:start] + f"({val})" + expr[end + 1:]
    return expr


class _ProcExprSecurityError(ValueError):
    """Raised when a .proc expression contains disallowed Python syntax (e.g. attribute access / code injection)."""


def _strip_proc_tolerance(s: str) -> str:
    """
    Strip `.proc` tolerance clauses (`+/- <term>` and `-/+ <term>`) to preserve the exact nominal value.
    Example: `1.0 +/- 0.1` -> `1.0`, `(3.9 +/- 0.2) * 1.0` -> `(3.9) * 1.0`.
    """
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        if i + 2 < n and s[i:i + 3] in ("+/-", "-/+"):
            j = i + 3
            while j < n and s[j].isspace():
                j += 1
            if j < n and s[j] in "+-":
                j += 1
                while j < n and s[j].isspace():
                    j += 1
            depth = 0
            while j < n:
                ch = s[j]
                if ch in "([{":
                    depth += 1
                    j += 1
                elif ch in ")]}":
                    if depth == 0:
                        break
                    depth -= 1
                    j += 1
                elif depth == 0 and ch in ",;":
                    break
                elif depth == 0 and ch in "+-":
                    prev = s[j - 1] if j > 0 else ""
                    if prev in "eE" and j >= 2 and (s[j - 2].isdigit() or s[j - 2] == "."):
                        j += 1
                    else:
                        break
                else:
                    j += 1
            out.append(" ")
            i = j
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _proc_if_fn(cond: float, a: float, b: float) -> float:
    return float(a) if bool(cond) else float(b)


_AST_ALLOWED_FUNCS = {
    "_proc_if": _proc_if_fn,
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pow": pow,
}

_FORBIDDEN_CALL_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "dir", "type", "object", "breakpoint", "input",
    "memoryview", "bytearray", "bytes", "chr", "ord", "system", "popen",
}


def _ast_eval_node(node: ast.AST, ns: Dict[str, float]) -> Any:
    if isinstance(node, ast.Expression):
        return _ast_eval_node(node.body, ns)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return float(node.value) if not isinstance(node.value, bool) else node.value
        raise _ProcExprSecurityError(f"Disallowed constant type in .proc expression: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        ident = node.id
        if ident.startswith("__") or ident in _FORBIDDEN_CALL_NAMES:
            raise _ProcExprSecurityError(f"Disallowed identifier '{ident}' in .proc expression")
        if ident in ns:
            return ns[ident]
        if ident.lower() in ns:
            return ns[ident.lower()]
        raise KeyError(ident)
    if isinstance(node, ast.UnaryOp):
        v = _ast_eval_node(node.operand, ns)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.Not):
            return not bool(v)
        raise _ProcExprSecurityError(f"Disallowed unary operator: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        lhs = _ast_eval_node(node.left, ns)
        rhs = _ast_eval_node(node.right, ns)
        if isinstance(node.op, ast.Add):
            return lhs + rhs
        if isinstance(node.op, ast.Sub):
            return lhs - rhs
        if isinstance(node.op, ast.Mult):
            return lhs * rhs
        if isinstance(node.op, ast.Div):
            return lhs / rhs
        if isinstance(node.op, ast.Pow):
            if abs(float(rhs)) > 1000.0:
                raise ValueError(f"Exponent out of safe bounds: {rhs}")
            return lhs ** rhs
        raise _ProcExprSecurityError(f"Disallowed binary operator: {type(node.op).__name__}")
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            res = True
            for vnode in node.values:
                res = bool(_ast_eval_node(vnode, ns))
                if not res:
                    return False
            return res
        if isinstance(node.op, ast.Or):
            for vnode in node.values:
                if bool(_ast_eval_node(vnode, ns)):
                    return True
            return False
        raise _ProcExprSecurityError(f"Disallowed boolean operator: {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = _ast_eval_node(node.left, ns)
        for op, comp in zip(node.ops, node.comparators):
            right = _ast_eval_node(comp, ns)
            if isinstance(op, ast.Lt):
                ok = left < right
            elif isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            elif isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            else:
                raise _ProcExprSecurityError(f"Disallowed comparison operator: {type(op).__name__}")
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        return _ast_eval_node(node.body, ns) if bool(_ast_eval_node(node.test, ns)) else _ast_eval_node(node.orelse, ns)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise _ProcExprSecurityError("Indirect/attribute calls are forbidden in .proc expressions")
        if node.keywords:
            raise _ProcExprSecurityError("Keyword arguments are forbidden in .proc expressions")
        fname = node.func.id.lower()
        if fname.startswith("__") or fname in _FORBIDDEN_CALL_NAMES:
            raise _ProcExprSecurityError(f"Disallowed function call '{node.func.id}' in .proc expression")
        fn = _AST_ALLOWED_FUNCS.get(fname)
        if fn is None:
            # Non-math .proc geometry function (e.g. count/merge/size) -> unresolved numeric expression
            raise KeyError(node.func.id)
        args = [_ast_eval_node(a, ns) for a in node.args]
        return fn(*args)
    # Explicitly reject Attribute, Subscript, Lambda, Comprehensions, Tuple/List/Dict, etc.
    raise _ProcExprSecurityError(f"Disallowed Python AST node '{type(node).__name__}' in .proc expression")


def _safe_eval_num(expr: str, env: Dict[str, float]) -> Optional[float]:
    s = expr.strip()
    if not s:
        return None
    if "table" in s.lower():
        s = _eval_table_expr(s, env)
    # Replace any random(...) blocks (even inside larger expressions) with nominal corner value or 0.0
    while re.search(r"\brandom\s*\(", s, flags=re.IGNORECASE):
        m = re.search(r"\brandom\s*\(", s, flags=re.IGNORECASE)
        start = m.start()
        depth = 0
        end = m.end() - 1
        for i in range(m.end() - 1, len(s)):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        inner = s[m.end():end]
        mnom = re.search(r"\bcorner\s+nominal\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", inner, flags=re.IGNORECASE)
        rep = mnom.group(1) if mnom else "0.0"
        s = s[:start] + f"({rep})" + s[end + 1:]
    if re.search(r"\brandom\b", s, flags=re.IGNORECASE):
        mnom = re.search(r"\bcorner\s+nominal\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", s, flags=re.IGNORECASE)
        s = mnom.group(1) if mnom else "0.0"
    # Support .proc if(cond, a, b) ternary function
    s = re.sub(r"\bif\s*\(", "_proc_if(", s, flags=re.IGNORECASE)
    # P1-8: Strip .proc tolerance clauses (+/- or -/+) to extract exact nominal value (NOT add delta!)
    s = _strip_proc_tolerance(s).replace("^", "**")

    safe_ns: Dict[str, float] = {}
    for k, v in env.items():
        safe_ns[k] = float(v)
        safe_ns[k.lower()] = float(v)
    for dv in ("dtemp", "deltat", "dt", "dt1", "dt25", "dt_25", "shvar", "sigrlc", "sigpar", "setvar"):
        safe_ns.setdefault(dv, 0.0)
    safe_ns.setdefault("temp", 25.0)
    safe_ns.setdefault("temperature", 25.0)
    safe_ns.setdefault("rscale", 1.0)
    safe_ns.setdefault("subt", 200.0)
    safe_ns.setdefault("width", 4.0)
    safe_ns.setdefault("spacing", 3.0)
    safe_ns.setdefault("via_case", 0.0)
    safe_ns.setdefault("rsh_var", 0.0)
    safe_ns.setdefault("dsvthick", 0.0)
    safe_ns.setdefault("surfthick", 0.0)

    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None
    try:
        val = _ast_eval_node(tree, safe_ns)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    except _ProcExprSecurityError:
        raise
    except (KeyError, ZeroDivisionError, ValueError, TypeError, OverflowError):
        return None
    return None


def _extract_gds_layer_dt(expr: str, gds_defs: Dict[str, Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    """Extract first primary GDS (layer, datatype) from a define expression like L39T0+L139T0 or merge(l58t0, 0.68)."""
    # Check direct L<n>T<m> or l<n>t<m> or L<n>
    m = re.search(r"\bl(\d+)(?:t(\d+))?\b", expr, flags=re.IGNORECASE)
    if m:
        return (int(m.group(1)), int(m.group(2)) if m.group(2) is not None else 0)
    # Check reference to another defined GDS symbol
    for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr):
        if tok in gds_defs:
            return gds_defs[tok]
        if tok.lower() in gds_defs:
            return gds_defs[tok.lower()]
    return None


def _split_top_level_commas(text: str) -> List[str]:
    """Split text by commas at brace/paren nesting depth 0."""
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in text:
        if ch in "{(":
            depth += 1
            buf.append(ch)
        elif ch in "})":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _split_top_level_arrow(entry: str) -> Optional[Tuple[str, str]]:
    """Split an entry on the first top-level '=>' (outside nested braces/parens)."""
    depth = 0
    for i in range(len(entry) - 1):
        ch = entry[i]
        if ch in "{(":
            depth += 1
        elif ch in "})":
            depth = max(0, depth - 1)
        elif depth == 0 and entry[i:i+2] == "=>":
            return entry[:i].strip(), entry[i+2:].strip()
    return None


def _join_multiline_statements_with_lines(text: str) -> List[Tuple[int, str]]:
    """Join multiline statements while preserving 1-based starting line numbers for diagnostics."""
    lines: List[Tuple[int, str]] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append((lineno, s))
    out: List[Tuple[int, str]] = []
    buf = ""
    buf_line = 1
    depth = 0
    i = 0
    while i < len(lines):
        lineno, s = lines[i]
        if not buf:
            buf_line = lineno
            buf = s
        else:
            buf = (buf + " " + s).strip()
        depth += s.count("{") - s.count("}") + s.count("(") - s.count(")")
        nxt = lines[i + 1][1] if i + 1 < len(lines) else ""
        continues = (
            (depth > 0)
            or nxt.startswith("{")
            or nxt.startswith(")")
            or bool(re.match(r"^[+*/,]\s*", nxt))
            or bool(re.search(r"[=+\-*/,]\s*$", buf))
            or bool(re.search(r"table\s*\([^)]*\)\s*$", buf, flags=re.IGNORECASE))
        )
        if not continues:
            out.append((buf_line, buf))
            buf = ""
            depth = 0
        i += 1
    if buf:
        out.append((buf_line, buf))
    return out


def _join_multiline_statements(text: str) -> List[str]:
    """Join lines where braces {}, parentheses (), or trailing table()/= continue onto next line."""
    return [stmt for _, stmt in _join_multiline_statements_with_lines(text)]


def parse_proc_file(pdk_name: str, proc_path: str, def_files: Optional[List[str]] = None) -> ParsedProcess:
    """Parse a plain-text .proc file (plus optional definition files) into an OpenPEEC ParsedProcess."""
    def_files = list(def_files or [])
    full_text_parts = []
    for df in def_files:
        with open(df, "r", errors="ignore") as f:
            full_text_parts.append(f.read())
    with open(proc_path, "r", errors="ignore") as f:
        full_text_parts.append(f.read())

    stmts_with_lines = _join_multiline_statements_with_lines("\n".join(full_text_parts))
    stmts = [s for _, s in stmts_with_lines]

    # Defaults per plain-text .proc stackup spec
    length_scale_um = 1.0  # microns
    default_cond_unit = "s/m"
    cond_unit_explicit = False
    default_via_unit = "s/m"
    via_unit_explicit = False
    default_layer_loss_unit = "s/m"

    num_env: Dict[str, float] = {"dtemp": 0.0, "temp": 25.0}
    expr_defs: Dict[str, str] = {}
    gds_defs: Dict[str, Tuple[int, int]] = {}
    via_meta: Dict[str, Tuple[Optional[float], bool]] = {}  # name -> (merge_dist, uses_count)
    geom_scale = 1.0

    # Multi-pass pre-resolution of all 'define' statements (handles forward variable refs!)
    for _pass in range(10):
        for stmt in stmts:
            toks = stmt.split()
            if not toks or toks[0].lower() != "define":
                continue
            m = re.match(r"define\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", stmt, flags=re.IGNORECASE)
            if not m:
                continue
            name, expr = m.group(1), m.group(2).strip()
            if "table" in expr.lower() or re.search(r"\b(width|spacing)\b", expr, flags=re.IGNORECASE):
                expr_defs[name] = expr
                expr_defs[name.lower()] = expr
            uses_cnt = "count(" in expr.lower()
            mm = re.search(r"merge\s*\([^,]+,\s*([^)]+)\)", expr, flags=re.IGNORECASE)
            mdist = _safe_eval_num(mm.group(1), num_env) if mm else None
            if mdist is not None or uses_cnt:
                via_meta[name] = (mdist, uses_cnt)
                via_meta[name.lower()] = (mdist, uses_cnt)
            gds_pair = _extract_gds_layer_dt(expr, gds_defs)
            if gds_pair is not None:
                gds_defs[name] = gds_pair
                gds_defs[name.lower()] = gds_pair
            else:
                val = _safe_eval_num(expr, num_env)
                if val is not None:
                    num_env[name] = val
                    num_env[name.lower()] = val

    # Transitively mark any define referencing an expr_defs symbol (e.g. metal_clipped_width, uxrho -> uxwcu -> width)
    all_raw_defs: Dict[str, str] = {}
    for stmt in stmts:
        m = re.match(r"define\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", stmt, flags=re.IGNORECASE)
        if m:
            nm, ex = m.group(1), m.group(2).strip()
            if nm not in gds_defs and nm.lower() not in gds_defs:
                all_raw_defs[nm] = ex
    for _ in range(10):
        added_any = False
        for nm, ex in all_raw_defs.items():
            if nm in expr_defs or nm.lower() in expr_defs:
                continue
            toks_ex = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", ex))
            if any((t in expr_defs or t.lower() in expr_defs) for t in toks_ex):
                expr_defs[nm] = ex
                expr_defs[nm.lower()] = ex
                added_any = True
        if not added_any:
            break

    dielectric_layers: List[DielectricLayer] = []
    bottom_bc = "PEC"
    z_top_cur = 0.0       # current top of dielectric stack (um)
    z_last_bot = 0.0      # bottom of most recent dielectric layer (um)
    z_cursor = 0.0        # conductor placement cursor (um)
    last_cond_name: Optional[str] = None

    conductors: Dict[str, ParsedConductor] = {}
    vias: Dict[str, ParsedVia] = {}

    for lineno, stmt in stmts_with_lines:
        toks = stmt.split()
        if not toks:
            continue
        kw = toks[0].lower()

        if kw == "geometry":
            mg = re.search(r"scaling\s+([^\s]+)", stmt, flags=re.IGNORECASE)
            if mg:
                gv = _safe_eval_num(mg.group(1), num_env)
                if gv is not None and 0.1 < gv < 10.0:
                    geom_scale = gv
            continue

        if kw == "assume":
            low = stmt.lower()
            if "ohms/sq" in low or "ohm/sq" in low:
                default_cond_unit = "ohms/sq"
                cond_unit_explicit = True
            elif "ohms/via" in low or "ohm/via" in low:
                default_via_unit = "ohms/via"
                via_unit_explicit = True
            elif "ohm-cm" in low or "ohm*cm" in low:
                default_layer_loss_unit = "ohm-cm"
                if default_cond_unit == "s/m" and not cond_unit_explicit:
                    default_cond_unit = "ohm-cm"
                    cond_unit_explicit = True
            elif "s/m" in low:
                default_cond_unit = "s/m"
                cond_unit_explicit = True
                if not via_unit_explicit:
                    default_via_unit = "s/m"
                    via_unit_explicit = True
            elif "meters" in low:
                length_scale_um = 1e6
            continue

        if kw == "define":
            # Format: define NAME = EXPR
            m = re.match(r"define\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", stmt, flags=re.IGNORECASE)
            if not m:
                continue
            name, expr = m.group(1), m.group(2).strip()
            # Check for merge(...) and count(...)
            uses_cnt = "count(" in expr.lower()
            mm = re.search(r"merge\s*\([^,]+,\s*([^)]+)\)", expr, flags=re.IGNORECASE)
            mdist = _safe_eval_num(mm.group(1), num_env) if mm else None
            if mdist is not None or uses_cnt:
                via_meta[name] = (mdist, uses_cnt)
                via_meta[name.lower()] = (mdist, uses_cnt)

            gds_pair = _extract_gds_layer_dt(expr, gds_defs)
            if gds_pair is not None:
                gds_defs[name] = gds_pair
                gds_defs[name.lower()] = gds_pair
            else:
                val = _safe_eval_num(expr, num_env)
                if val is not None:
                    num_env[name] = val
                    num_env[name.lower()] = val
            continue

        if kw == "layer":
            # layer <thick|infinity> <eps_r> [1] [conductivity <val> S/m | <val> ohm-cm | tan <val> ...]
            rest = toks[1:]
            if not rest:
                raise ValueError(f"{proc_path}:{lineno}: empty 'layer' statement: '{stmt}'")
            is_inf = rest[0].lower() in ("infinity", "inf")
            if is_inf:
                thick_um = float("inf")
            else:
                tv = _safe_eval_num(rest[0], num_env)
                if tv is None or tv <= 0:
                    raise ValueError(
                        f"{proc_path}:{lineno}: failed to evaluate positive layer thickness '{rest[0]}' in '{stmt}'"
                    )
                thick_um = tv * length_scale_um

            # Clean optional 'name <id>' before evaluating eps_r and loss fields
            rest_clean = re.sub(r"\bname\s+\S+", "", " ".join(rest[1:]), flags=re.IGNORECASE).strip()
            # Separate trailing loss / conductivity clauses from eps_r expression
            loss_m = re.search(r"\b(conductivity|losstangent|tan\s+delta|tan)\b|[^\s]+\s+(?:ohm[-*]cm|s/m)\b", rest_clean, flags=re.IGNORECASE)
            eps_part = rest_clean[:loss_m.start()].strip() if loss_m else rest_clean
            if not eps_part and is_inf and len(rest) == 1:
                # Valid .proc shorthand `layer infinity` for unbounded top air
                eps_r = 1.0
            else:
                # Try evaluating full eps_part as expression first (handles spaces in arithmetic expressions)
                eps_r = _safe_eval_num(eps_part, num_env) if eps_part else None
                if eps_r is None or eps_r <= 0:
                    eps_tok = eps_part.split()[0] if eps_part else (rest[1] if len(rest) >= 2 else "")
                    eps_r = _safe_eval_num(eps_tok, num_env) if eps_tok else None
                if eps_r is None or eps_r <= 0:
                    raise ValueError(
                        f"{proc_path}:{lineno}: failed to evaluate positive dielectric eps_r '{eps_part}' in '{stmt}'"
                    )

            # Parse optional conductivity / resistivity / loss tangent from remaining tokens
            tail_str = " ".join(rest[2:])
            sigma = 0.0
            tan_d = 0.0

            # Check explicit 'tan delta <expr>', 'tan <expr>', or 'losstangent <expr>'
            mtan = re.search(r"(?:losstangent|tan\s+delta|tan)\s+([^\s]+)", tail_str, flags=re.IGNORECASE)
            if mtan:
                tv = _safe_eval_num(mtan.group(1), num_env)
                if tv is None or tv < 0:
                    raise ValueError(
                        f"{proc_path}:{lineno}: failed to evaluate non-negative loss tangent '{mtan.group(1)}' in '{stmt}'"
                    )
                tan_d = tv

            # Check explicit 'conductivity <expr> [S/m]'
            mcond = re.search(r"conductivity\s+([^\s]+)", tail_str, flags=re.IGNORECASE)
            if mcond:
                cv = _safe_eval_num(mcond.group(1), num_env)
                if cv is None or cv < 0:
                    raise ValueError(
                        f"{proc_path}:{lineno}: failed to evaluate non-negative conductivity '{mcond.group(1)}' in '{stmt}'"
                    )
                sigma = cv
            else:
                # Check '<expr> ohm-cm' or '<expr> S/m'
                mohm = re.search(r"([^\s]+)\s+ohm[-*]cm", tail_str, flags=re.IGNORECASE)
                msm = re.search(r"([^\s]+)\s+s/m", tail_str, flags=re.IGNORECASE)
                if mohm:
                    rv = _safe_eval_num(mohm.group(1), num_env)
                    if rv is None or rv <= 0:
                        raise ValueError(
                            f"{proc_path}:{lineno}: failed to evaluate positive ohm-cm resistivity '{mohm.group(1)}' in '{stmt}'"
                        )
                    sigma = 100.0 / rv
                elif msm:
                    sv = _safe_eval_num(msm.group(1), num_env)
                    if sv is None or sv < 0:
                        raise ValueError(
                            f"{proc_path}:{lineno}: failed to evaluate non-negative S/m conductivity '{msm.group(1)}' in '{stmt}'"
                        )
                    sigma = sv
                elif len(rest) >= 4 and not mtan:
                    rv = _safe_eval_num(rest[3], num_env)
                    if rv is not None and rv > 0:
                        sigma = (100.0 / rv) if (default_layer_loss_unit == "ohm-cm") else rv

            if is_inf and len(dielectric_layers) == 0:
                bottom_bc = "INF"
                # P0-12: Preserve true bottom infinite substrate permittivity, conductivity & tan_delta!
                dielectric_layers.append(DielectricLayer(-np.inf, 0.0, np.inf, eps_r, sigma, tan_d))
                z_last_bot = 0.0
                z_cursor = 0.0
                continue

            if is_inf:
                dielectric_layers.append(DielectricLayer(z_top_cur * 1e-6, np.inf, np.inf, eps_r, sigma, tan_d))
                z_last_bot = z_top_cur
                z_cursor = z_top_cur
            else:
                z_last_bot = z_top_cur
                z_next = z_top_cur + thick_um
                dielectric_layers.append(DielectricLayer(z_top_cur * 1e-6, z_next * 1e-6, thick_um * 1e-6, eps_r, sigma, tan_d))
                z_top_cur = z_next
                # Conductors placed directly after a layer start at the bottom of that layer
                z_cursor = z_last_bot
            continue

        if kw == "position":
            pv = _safe_eval_num(" ".join(toks[1:]), num_env)
            if pv is not None:
                # Per .proc stackup specification: positive position measures up from the bottom (z_last_bot)
                # of the most recent dielectric layer; negative position measures down from its top (z_top_cur).
                z_cursor = (z_top_cur + pv * length_scale_um) if pv < 0.0 else (z_last_bot + pv * length_scale_um)
            continue

        if kw == "offset":
            ov = _safe_eval_num(" ".join(toks[1:]), num_env)
            if ov is not None:
                z_cursor += ov * length_scale_um
            continue

        if kw == "bias":
            if last_cond_name and last_cond_name in conductors:
                b_expr = " ".join(toks[1:]).strip()
                conductors[last_cond_name].bias_expr = b_expr
                bv = _safe_eval_num(b_expr, num_env)
                if bv is not None:
                    conductors[last_cond_name].bias_um = bv * length_scale_um
            continue

        if kw == "conductor":
            # conductor <thick> <res_or_cond_expr> [ohms/sq|S/m|ohm-cm] <name> [bias ... color ... stipple ... alpha ... name ...]
            inline_bias_um = 0.0
            inline_bias_expr = ""
            mbias = re.search(r"\bbias\s+(\S+)", stmt, flags=re.IGNORECASE)
            if mbias:
                inline_bias_expr = mbias.group(1).strip()
                bv = _safe_eval_num(inline_bias_expr, num_env)
                if bv is not None:
                    inline_bias_um = bv * length_scale_um
            clean = re.sub(r"\b(bias|color|stipple|alpha|angle|slope|sidewall|planar|metal|plane|name)\s+\S+", "", stmt, flags=re.IGNORECASE)
            # First extract thickness token (toks[1]) and conductor name (last token!)
            ctoks = clean.split()
            if len(ctoks) < 4:
                raise ValueError(f"{proc_path}:{lineno}: malformed conductor statement: '{stmt}'")
            cname = ctoks[-1]
            gds_pair = gds_defs.get(cname) or gds_defs.get(cname.lower())
            thick_v = _safe_eval_num(ctoks[1], num_env)
            if thick_v is None or thick_v <= 0:
                raise ValueError(
                    f"{proc_path}:{lineno}: failed to evaluate positive conductor thickness '{ctoks[1]}' in '{stmt}'"
                )
            thick_um = thick_v * length_scale_um

            mid_str = " ".join(ctoks[2:-1]).strip()
            unit_mode = default_cond_unit
            line_unit_explicit = False
            for u_pat, u_val in [(r"\bohms?/sq\b", "ohms/sq"), (r"\bs/m\b", "s/m"), (r"\bohm[-*]cm\b", "ohm-cm")]:
                if re.search(u_pat, mid_str, flags=re.IGNORECASE):
                    unit_mode = u_val
                    line_unit_explicit = True
                    mid_str = re.sub(u_pat, "", mid_str, flags=re.IGNORECASE).strip()

            val = _safe_eval_num(mid_str, num_env)
            if val is None or val <= 0:
                raise ValueError(
                    f"{proc_path}:{lineno}: failed to evaluate positive conductor conductivity/Rsq '{mid_str}' in '{stmt}'"
                )

            is_unit_explicit = bool(cond_unit_explicit or line_unit_explicit)
            if unit_mode == "ohms/sq":
                sigma = 1.0 / (val * thick_um * 1e-6)
            elif unit_mode == "ohm-cm":
                sigma = 100.0 / val
            elif is_unit_explicit:
                # Honor explicit S/m unit (even low-conductivity poly/substrate layers < 1e3 S/m!)
                sigma = float(val)
            else:
                # Only auto-detect bare unlabeled small sheet resistance (< 100) when no unit/assume was given
                sigma = float(val) if val > 100.0 else 1.0 / (val * thick_um * 1e-6)

            if gds_pair is None:
                continue
            _cl = cname.lower()
            _has_good_kw = any(kw in _cl for kw in ("gnd", "metal", "shield", "plane", "mim", "pad", "rdl", "ind"))
            _has_bad_kw = any(bad in _cl for bad in ("sub", "diff", "poly", "pwell", "nwell", "active", "od", "rx", "ca"))
            is_ml = (sigma >= 5.0e5) or _has_good_kw or (not _has_bad_kw)
            conductors[cname] = ParsedConductor(
                name=cname, gds_layer=gds_pair[0], gds_datatype=gds_pair[1],
                z_bot_um=z_cursor, thickness_um=thick_um, sigma_S_m=sigma,
                bias_um=inline_bias_um, is_metal_like=is_ml,
                sigma_expr=mid_str, sigma_unit=unit_mode, sigma_unit_explicit=is_unit_explicit,
                bias_expr=inline_bias_expr,
            )
            last_cond_name = cname
            continue

        if kw == "via":
            # via <m1> <m2> <val_expr> [ohms/via|S/m|ohm-cm] <vname> [color ...]
            clean = re.sub(r"\b(color|angle|slope|sidewall)\s+\S+", "", stmt, flags=re.IGNORECASE)
            vtoks = clean.split()
            if len(vtoks) < 5:
                continue
            m1, m2 = vtoks[1], vtoks[2]
            vname = vtoks[-1]
            # Find matching conductor keys (case-insensitive)
            cmap = {k.lower(): k for k in conductors}
            if m1.lower() not in cmap or m2.lower() not in cmap:
                continue
            c1, c2 = conductors[cmap[m1.lower()]], conductors[cmap[m2.lower()]]
            if c1.z_bot_um > c2.z_bot_um:
                c1, c2 = c2, c1

            mid_str = " ".join(vtoks[3:-1]).strip()
            gds_pair = gds_defs.get(vname) or gds_defs.get(vname.lower())
            if gds_pair is None:
                continue

            z_bot_v = c1.z_bot_um + c1.thickness_um
            thick_v = max(0.05, c2.z_bot_um - z_bot_v)
            mdist, ucnt = via_meta.get(vname, via_meta.get(vname.lower(), (None, False)))
            via_area_tbl: Optional[List[Tuple[float, float]]] = None

            if mid_str.startswith("{") and mid_str.endswith("}"):
                # Piecewise-area via block: { area1 => R_via1 [ohms/via], ..., default_sigma [S/m|ohm-cm] }
                body = mid_str[1:-1].strip()
                entries = _split_top_level_commas(body)
                area_pairs: List[Tuple[float, float]] = []
                default_entry: Optional[str] = None
                for ent in entries:
                    sp = _split_top_level_arrow(ent)
                    if sp is not None:
                        a_expr, r_expr = sp
                        r_clean = re.sub(r"\bohms?/via\b", "", r_expr, flags=re.IGNORECASE).strip()
                        av = _safe_eval_num(a_expr, num_env)
                        rv = _safe_eval_num(r_clean, num_env)
                        if av is not None and rv is not None and av > 0 and rv > 0:
                            area_pairs.append((float(av), float(rv)))
                    else:
                        default_entry = ent
                if area_pairs:
                    via_area_tbl = sorted(area_pairs, key=lambda t: t[0])
                r_via_nom = None
                sigma_v = None
                if default_entry is not None:
                    d_unit = default_via_unit
                    d_str = default_entry
                    for u_pat, u_val in [(r"\bohms?/via\b", "ohms/via"), (r"\bs/m\b", "s/m"), (r"\bohm[-*]cm\b", "ohm-cm")]:
                        if re.search(u_pat, d_str, flags=re.IGNORECASE):
                            d_unit = u_val
                            d_str = re.sub(u_pat, "", d_str, flags=re.IGNORECASE).strip()
                    d_val = _safe_eval_num(d_str, num_env)
                    if d_val is not None and d_val > 0:
                        if d_unit == "s/m":
                            sigma_v = float(d_val)
                        elif d_unit == "ohm-cm":
                            sigma_v = float(100.0 / d_val)
                        elif d_unit == "ohms/via":
                            r_via_nom = float(d_val)
                            sigma_v = float(np.clip((thick_v * 1e-6) / (r_via_nom * (4.0e-6) ** 2), 1e4, 5e7))
                if sigma_v is None:
                    if via_area_tbl:
                        # Infer bulk conductivity from largest area entry if no explicit default conductivity
                        a_ref, r_ref = via_area_tbl[-1]
                        sigma_v = float(np.clip((thick_v * 1e-6) / (r_ref * a_ref * 1e-12), 1e4, 5e7))
                    else:
                        sigma_v = 1e6
            else:
                unit_mode = default_via_unit
                via_line_exp = False
                for u_pat, u_val in [(r"\bohms?/via\b", "ohms/via"), (r"\bs/m\b", "s/m"), (r"\bohm[-*]cm\b", "ohm-cm")]:
                    if re.search(u_pat, mid_str, flags=re.IGNORECASE):
                        unit_mode = u_val
                        via_line_exp = True
                        mid_str = re.sub(u_pat, "", mid_str, flags=re.IGNORECASE).strip()

                val = _safe_eval_num(mid_str, num_env)
                if val is None or val <= 0:
                    raise ValueError(
                        f"{proc_path}:{lineno}: failed to evaluate positive via conductivity/R_via '{mid_str}' in '{stmt}'"
                    )

                if unit_mode == "ohms/via":
                    r_via_nom = val
                    area_ref = (4.0e-6) ** 2
                    sigma_v = (thick_v * 1e-6) / (r_via_nom * area_ref)
                    sigma_v = float(np.clip(sigma_v, 1e4, 5e7))
                elif unit_mode == "ohm-cm":
                    sigma_v = 100.0 / val
                    r_via_nom = None
                elif via_unit_explicit or via_line_exp:
                    sigma_v = float(val)
                    r_via_nom = None
                else:
                    sigma_v = val if val > 100.0 else 1e6
                    r_via_nom = None

            vias[vname] = ParsedVia(
                name=vname, from_layer=c1.name, to_layer=c2.name,
                gds_layer=gds_pair[0], gds_datatype=gds_pair[1],
                z_bot_um=z_bot_v, thickness_um=thick_v, sigma_S_m=sigma_v,
                r_ohm_per_via=r_via_nom, merge_dist_um=mdist, uses_count=ucnt,
                via_area_table=via_area_tbl,
            )

    # Select best top-2 RF/mmWave routing metals connected by a valid via!
    # Exclude bondpad / passivation Al layers if a thick high-conductivity Cu RF layer sits right below it
    metal_list = [c for c in conductors.values() if c.is_metal_like and c.sigma_S_m >= 1e6]
    metal_list.sort(key=lambda c: c.z_bot_um + 0.5 * c.thickness_um, reverse=True)

    # Score candidate (m_top, m_under, via) pairs preferring high thickness * sigma on m_top
    best_pair = None
    best_score = -1.0
    for v in vias.values():
        c_top = conductors.get(v.to_layer)
        c_bot = conductors.get(v.from_layer)
        if not c_top or not c_bot:
            continue
        if not (c_top.is_metal_like and c_bot.is_metal_like):
            continue
        if c_top.sigma_S_m < 5e6 or c_bot.sigma_S_m < 5e6:
            continue
        if any(bad in c_top.name.lower() for bad in ("cbm", "ctm", "mim", "cap", "pass", "bump", "ubm", "bar", "via", "tsv", "ap", "alrdl", "alpa")):
            continue
        if any(bad in c_bot.name.lower() for bad in ("cbm", "ctm", "mim", "cap", "bar", "via", "tsv", "qt", "ht")):
            continue
        # Exclude ultra-thin capacitor/MIM plate layers (< 0.25 um) as primary RF underpass routing metal
        if c_bot.thickness_um < 0.25:
            continue
        # Ensure real vertical separation between top and bottom routing metals (>= 0.10 um)
        if c_top.z_bot_um - (c_bot.z_bot_um + c_bot.thickness_um) < 0.10:
            continue
        # Score by top + bottom routing conductance & height preference, slight penalty for aluminum RDL pad
        al_pen = 0.65 if any(k in c_top.name.lower() for k in ("ap", "al", "rdl", "lb", "pad")) else 1.0
        score = al_pen * (c_top.thickness_um * (c_top.sigma_S_m / 1e7)) * (1.0 + 0.05 * c_top.z_bot_um)
        if score > best_score:
            best_score = score
            best_pair = (c_top.name, c_bot.name, v.name)

    if best_pair is None:
        fallback_list = metal_list if metal_list else sorted(
            conductors.values(), key=lambda c: c.z_bot_um + 0.5 * c.thickness_um, reverse=True
        )
        m_top = fallback_list[0].name if fallback_list else ""
        m_under = fallback_list[1].name if len(fallback_list) > 1 else m_top
        via_conn = None
    else:
        m_top, m_under, via_conn = best_pair

    return ParsedProcess(
        pdk_name=pdk_name,
        proc_path=proc_path,
        def_files=def_files,
        dielectric_layers=dielectric_layers,
        bottom_bc=bottom_bc,
        conductors=conductors,
        vias=vias,
        m_top=m_top,
        m_under=m_under,
        via_connect=via_conn,
        geom_scale=geom_scale,
        num_env=num_env,
        expr_defs=expr_defs,
        length_scale_um=length_scale_um,
    )


# ============================================================================
# Unified Stackup Dict, Cross-PDK Via Resistance & Memoized Loader
# ============================================================================
def parsed_process_to_stackup_dict(pp) -> dict:
    """Convert ParsedProcess to OpenPEEC stackup dict for build_arbitrary_mesh & export_traces_to_gds."""
    layers_dict = {}
    for cname, c in pp.conductors.items():
        layers_dict[cname] = {
            "gds_layer": c.gds_layer,
            "gds_datatype": c.gds_datatype,
            "type": "metal",
            "z_bot_um": c.z_bot_um,
            "thickness_um": c.thickness_um,
            "sigma_S_m": c.sigma_S_m,
        }
    for vname, v in pp.vias.items():
        layers_dict[vname] = {
            "gds_layer": v.gds_layer,
            "gds_datatype": v.gds_datatype,
            "type": "via",
            "from_layer": v.from_layer,
            "to_layer": v.to_layer,
            "z_bot_um": v.z_bot_um,
            "thickness_um": v.thickness_um,
            "sigma_S_m": v.sigma_S_m,
            "r_ohm_per_via": v.r_ohm_per_via,
            "merge_dist_um": v.merge_dist_um,
            "uses_count": v.uses_count,
            "via_area_table": v.via_area_table,
        }
    return {"name": pp.pdk_name, "units": "um", "layers": layers_dict}


def lookup_via_area_table(
    via_area_table: Optional[List[Tuple[float, float]]],
    area_um2: float,
    rel_tol: float = 0.15,
) -> Optional[float]:
    """P0-8 authoritative via area-table lookup: compares polygon AREA (um^2), NEVER sqrt(area)."""
    if not via_area_table or area_um2 <= 0.0:
        return None
    best_r: Optional[float] = None
    best_rel = float(rel_tol)
    a_val = float(area_um2)
    for a_tbl, r_tbl in via_area_table:
        if a_tbl <= 0.0:
            continue
        rel = abs(a_val - float(a_tbl)) / float(a_tbl)
        if rel <= best_rel:
            best_rel = rel
            best_r = float(r_tbl)
    return best_r


def compute_via_resistance_ohm(
    via_spec: Any,
    area_um2: float,
    dz_m: float,
    *,
    k_merged: int = 1,
    raw_areas_um2: Optional[Sequence[float]] = None,
    scale_overlap: float = 1.0,
    rel_tol: float = 0.15,
) -> Tuple[float, float]:
    """
    Single authoritative P0-8 / P0-9 via resistance & effective conductivity rule shared by ALL 5 mesher paths:
      1) Merged block of k >= 2 raw vias (raw_areas_um2 or k_merged): exact parallel conductance sum (ZERO area/merge_dist^2 guessing!)
      2) Explicit ohms/via (`r_ohm_per_via`) -> exact `r_ohm_per_via / k_merged`
      3) Braced piecewise-area table (`via_area_table`) -> match AREA directly (um^2)
      4) Bulk volumetric fallback -> `dz / (sigma * area)`
    Returns `(r_total_ohm, sigma_eff_S_m)`.
    """
    if isinstance(via_spec, dict):
        r_opv = via_spec.get("r_ohm_per_via")
        vat = via_spec.get("via_area_table")
        sig_bulk = max(float(via_spec.get("sigma_S_m", 1e6)), 1e4)
    else:
        r_opv = getattr(via_spec, "r_ohm_per_via", None)
        vat = getattr(via_spec, "via_area_table", None)
        sig_bulk = max(float(getattr(via_spec, "sigma_S_m", 1e6)), 1e4)

    dz_eff = max(float(dz_m), 1e-9)
    a_eff_um2 = max(float(area_um2), 1e-6)
    a_eff_m2 = a_eff_um2 * 1e-12
    k_eff = max(int(k_merged), 1)

    if raw_areas_um2 is not None and len(raw_areas_um2) >= 2:
        k_raw = max(len(raw_areas_um2), 1)
        if r_opv is not None and float(r_opv) > 0.0:
            r_tot = float(r_opv) / max(k_eff, 1)
        elif vat:
            g_tot = 0.0
            for a_i in raw_areas_um2:
                a_f = max(float(a_i), 1e-6)
                r_i = lookup_via_area_table(vat, a_f, rel_tol=rel_tol)
                if r_i is None:
                    r_i = dz_eff / (sig_bulk * a_f * 1e-12)
                g_tot += 1.0 / max(r_i, 1e-15)
            g_tot *= max(float(scale_overlap), 1e-9)
            r_tot = 1.0 / max(g_tot, 1e-15)
        else:
            r_tot = dz_eff / (sig_bulk * a_eff_m2)
        sig_eff = dz_eff / max(r_tot * a_eff_m2, 1e-18)
        return float(r_tot), float(sig_eff)

    r_tot = None
    if r_opv is not None and float(r_opv) > 0.0:
        r_tot = float(r_opv) / float(k_eff)
    elif vat:
        r_hit = lookup_via_area_table(vat, a_eff_um2, rel_tol=rel_tol)
        if r_hit is not None:
            r_tot = float(r_hit) / float(k_eff)
    if r_tot is None:
        r_tot = dz_eff / (sig_bulk * a_eff_m2)
        return float(r_tot), float(sig_bulk)
    sig_eff = dz_eff / max(r_tot * a_eff_m2, 1e-18)
    return float(r_tot), float(sig_eff)


def parse_ohms_per_via_map(proc_path: str, temp_c: float = 25.0) -> Dict[str, float]:
    """Generic .proc parser for 'assume ohms/via' via resistance definitions (returns {} for bulk S/m PDKs)."""
    import re
    if not proc_path or not os.path.exists(proc_path):
        return {}
    txt = open(proc_path, errors="ignore").read()
    has_assume_opv = bool(re.search(r'^\s*assume\s+ohms/via\b', txt, re.I | re.M))
    env = {"dtemp": temp_c - 25.0, "temp": temp_c, "T": temp_c}
    for m in re.finditer(r'^\s*define\s+([A-Za-z_]\w*)\s*=\s*([^\n;#]+)', txt, re.M):
        k, expr = m.group(1), m.group(2).strip()
        if any(w in expr.lower() for w in ("table", "merge", "nolabels", "count", "{", "}")):
            continue
        v = _safe_eval_num(expr, env)
        if v is not None:
            env[k] = float(v)
    out: Dict[str, float] = {}
    for m in re.finditer(r'^\s*via\s+(\S+)\s+(\S+)\s+([^\n;#]+)', txt, re.M):
        rest = m.group(3).strip()
        if "{" in rest or "s/m" in rest.lower() or "ohm-cm" in rest.lower() or "ohm-m" in rest.lower():
            continue
        toks = rest.split()
        explicit_opv = any(t.lower() == "ohms/via" for t in toks)
        if not (has_assume_opv or explicit_opv):
            continue
        val_tok, vname = toks[0], toks[-1]
        r_opv = _safe_eval_num(val_tok, env)
        if r_opv is not None and r_opv > 0:
            out[vname] = float(r_opv)
    return out


def load_process(
    pdk_name_or_path: str,
    proc_path: Optional[str] = None,
    def_files: Optional[List[str]] = None,
    memoize_evals: bool = True,
) -> ParsedProcess:
    """Parse a plain-text .proc stackup file (accepts either `(proc_path)` or `(pdk_name, proc_path)`)."""
    if proc_path is None:
        proc_path = pdk_name_or_path
        pdk_name = os.path.splitext(os.path.basename(proc_path))[0]
    else:
        pdk_name = pdk_name_or_path
    pp = parse_proc_file(pdk_name, proc_path, def_files=list(def_files or []))
    if memoize_evals:
        for mname in ("eval_conductor_sigma", "eval_conductor_bias_um", "eval_conductor_bias", "eval_conductor_thickness"):
            if hasattr(pp, mname):
                orig_fn = getattr(pp, mname)
                cache = {}
                def _make_cached(fn, c):
                    def _wrapped(*args, **kwargs):
                        # A3: State-aware & history-independent memoization.
                        # Key includes mutable conductor parameters, num_env, expr_defs, and scales,
                        # and evaluates using the canonicalized arguments so call order never changes results.
                        cname = args[0] if args else kwargs.get("cname")
                        cond = pp.conductors.get(cname) if isinstance(cname, str) else None
                        cond_sig = (
                            (
                                cond.sigma_S_m, cond.sigma_expr, cond.sigma_unit,
                                getattr(cond, "sigma_unit_explicit", False),
                                cond.thickness_um, cond.bias_um, cond.bias_expr,
                            )
                            if cond is not None else None
                        )
                        env_sig = (
                            pp.length_scale_um,
                            pp.geom_scale,
                            tuple(sorted((pp.num_env or {}).items())),
                            tuple(sorted((pp.expr_defs or {}).items())),
                        )
                        norm_args = tuple(round(a, 6) if isinstance(a, float) else a for a in args)
                        norm_kw = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in kwargs.items()}
                        key = (cond_sig, env_sig, norm_args, tuple(sorted(norm_kw.items())))
                        if key not in c:
                            if len(c) >= 4096:
                                c.clear()
                            c[key] = fn(*norm_args, **norm_kw)
                        return c[key]
                    return _wrapped
                setattr(pp, mname, _make_cached(orig_fn, cache))
    return pp
