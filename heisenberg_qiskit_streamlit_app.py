"""
Heisenberg time-evolution circuit builder
=========================================

Streamlit app for building a small open-chain Heisenberg Hamiltonian and
synthesizing an actual product-formula circuit for

    U(T) = exp(-i T H).

This version has a Lieb-Robinson style block-decomposition toggle. The pretty
visualization is generated from the exact same product-formula block sequence
used to build the Qiskit implementation circuit. It does not use matplotlib,
pylatex, or Qiskit's mpl drawer.

Run:
    streamlit run heisenberg_qiskit_streamlit_app.py
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from scipy.linalg import expm

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector


# -----------------------------------------------------------------------------
# Page setup + CSS
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="Heisenberg time-evolution circuit builder",
    page_icon="🧲",
    layout="wide",
)

st.markdown(
    """
    <style>
    .pretty-circuit-box {
        overflow-x: auto;
        white-space: pre;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas,
                     "Liberation Mono", "DejaVu Sans Mono", monospace;
        font-size: 0.84rem;
        line-height: 1.35;
        padding: 0.9rem 1rem;
        border-radius: 0.6rem;
        border: 1px solid rgba(128, 128, 128, 0.28);
        background: rgba(127, 127, 127, 0.08);
        margin-bottom: 0.65rem;
    }
    .note-box {
        padding: 0.8rem 1rem;
        border-radius: 0.6rem;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background: rgba(127, 127, 127, 0.07);
        margin-bottom: 0.8rem;
    }
    .small-muted {
        color: rgba(128,128,128,0.95);
        font-size: 0.86rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Data containers
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Term:
    """One Pauli term c P acting on one or two qubits."""

    name: str
    pauli: str
    qubits: Tuple[int, ...]
    coeff: float
    family: str


@dataclass(frozen=True)
class SeqOp:
    """One actual Pauli exponential exp(-i tau * coeff * P)."""

    term: Term
    tau: float
    block_label: str
    block_role: str
    slice_index: int


@dataclass(frozen=True)
class CircuitColumn:
    """
    A visual / scheduling column.

    All ops in a column act on disjoint qubits. The Qiskit circuit is built by
    appending exactly these operations in exactly this column order.
    """

    ops: Tuple[SeqOp, ...]
    title: str


@dataclass(frozen=True)
class BlockUnit:
    """A block time-evolution unit in the LR decomposition sequence."""

    lo: int
    hi: int
    tau: float
    role: str
    depth: int
    slice_index: int

    @property
    def label(self) -> str:
        sign = "+" if self.tau >= 0 else "-"
        return f"{self.role} [{self.lo},{self.hi}] {sign}"

    @property
    def size(self) -> int:
        return self.hi - self.lo + 1


# -----------------------------------------------------------------------------
# Formatting helpers
# -----------------------------------------------------------------------------

SUBSCRIPT = str.maketrans("0123456789-", "₀₁₂₃₄₅₆₇₈₉₋")


def sub_num(x: int) -> str:
    return str(x).translate(SUBSCRIPT)


def fmt_float(x: float, digits: int = 5) -> str:
    """Compact numeric formatting for labels."""
    if abs(x) < 5e-13:
        return "0"
    if abs(x) >= 1e4 or abs(x) < 1e-3:
        return f"{x:.2e}"
    return f"{x:.{digits}g}"


def fmt_angle(theta: float) -> str:
    """Compact angle label; tries to detect simple multiples of pi."""
    if abs(theta) < 1e-12:
        return "0"
    ratio = theta / math.pi
    for den in [1, 2, 4, 8, 16, 32]:
        num = round(ratio * den)
        if abs(ratio - num / den) < 1e-10:
            if num == 0:
                return "0"
            sign = "-" if num < 0 else ""
            num_abs = abs(num)
            if den == 1:
                return f"{sign}π" if num_abs == 1 else f"{sign}{num_abs}π"
            return f"{sign}π/{den}" if num_abs == 1 else f"{sign}{num_abs}π/{den}"
    return fmt_float(theta, 5)


def fmt_complex_matrix(M: np.ndarray, precision: int = 3) -> str:
    """Readable text rendering for a small complex matrix."""
    return np.array2string(
        M,
        precision=precision,
        suppress_small=True,
        max_line_width=140,
    )


def parse_float_list(text: str, expected_len: int, default: float = 0.0) -> List[float]:
    """Parse a comma-separated float list and pad/truncate to expected_len."""
    try:
        values = [float(x.strip()) for x in text.split(",") if x.strip() != ""]
    except ValueError:
        values = []

    if len(values) < expected_len:
        values = values + [default] * (expected_len - len(values))
    if len(values) > expected_len:
        values = values[:expected_len]
    return values


def sanitize_initial_state(bitstring: str, n: int) -> str:
    """Return a valid n-bit computational-basis label."""
    bitstring = bitstring.strip().replace(" ", "")
    if len(bitstring) != n or any(ch not in "01" for ch in bitstring):
        return "0" * n
    return bitstring


# -----------------------------------------------------------------------------
# Hamiltonian construction
# -----------------------------------------------------------------------------


def make_term(pauli: str, qubits: Sequence[int], coeff: float, family: str) -> Term:
    """Construct a display-friendly Term."""
    qtxt = "".join(sub_num(q) for q in qubits)
    name = f"{pauli}{qtxt}"
    return Term(name=name, pauli=pauli, qubits=tuple(qubits), coeff=float(coeff), family=family)


def all_heisenberg_terms(
    n: int,
    jx: float,
    jy: float,
    jz: float,
    z_fields: Sequence[float],
) -> List[Term]:
    """All local terms in the open-chain Heisenberg model."""
    terms: List[Term] = []
    for j in range(n - 1):
        if abs(jx) > 1e-14:
            terms.append(make_term("XX", [j, j + 1], jx, "XX"))
        if abs(jy) > 1e-14:
            terms.append(make_term("YY", [j, j + 1], jy, "YY"))
        if abs(jz) > 1e-14:
            terms.append(make_term("ZZ", [j, j + 1], jz, "ZZ"))
    for j, zj in enumerate(z_fields):
        if abs(float(zj)) > 1e-14:
            terms.append(make_term("Z", [j], float(zj), "Z-field"))
    return terms


def terms_in_block(all_terms: Sequence[Term], lo: int, hi: int) -> List[Term]:
    """Keep terms whose support is fully contained in [lo, hi]."""
    return [term for term in all_terms if all(lo <= q <= hi for q in term.qubits)]


def schedule_terms_as_columns(terms: Sequence[Term], parallel_even_odd: bool = True) -> List[List[Term]]:
    """
    Schedule a block Hamiltonian into non-overlapping columns.

    For nearest-neighbor pairs, even and odd edges are separated so gates in a
    column can be interpreted as parallel. Local Z fields are in one column.
    """
    columns: List[List[Term]] = []

    for family in ["XX", "YY", "ZZ"]:
        fam_terms = [t for t in terms if t.family == family]
        if not fam_terms:
            continue
        if parallel_even_odd:
            even_terms = [t for t in fam_terms if min(t.qubits) % 2 == 0]
            odd_terms = [t for t in fam_terms if min(t.qubits) % 2 == 1]
            if even_terms:
                columns.append(even_terms)
            if odd_terms:
                columns.append(odd_terms)
        else:
            for t in fam_terms:
                columns.append([t])

    z_terms = [t for t in terms if t.family == "Z-field"]
    if z_terms:
        columns.append(z_terms)
    return columns


def build_sparse_op_from_terms(n: int, terms: Sequence[Term]) -> SparsePauliOp:
    """Build a SparsePauliOp from app-level Term objects."""
    if not terms:
        return SparsePauliOp.from_list([("I" * n, 0.0)])
    sparse_terms = [
        (term.pauli, list(term.qubits), complex(term.coeff))
        for term in terms
        if abs(term.coeff) > 1e-14
    ]
    if not sparse_terms:
        return SparsePauliOp.from_list([("I" * n, 0.0)])
    return SparsePauliOp.from_sparse_list(sparse_terms, num_qubits=n).simplify(atol=1e-12)


def hamiltonian_as_text(terms: Sequence[Term], n: int) -> str:
    H = build_sparse_op_from_terms(n, terms)
    return repr(H)


# -----------------------------------------------------------------------------
# Block decomposition
# -----------------------------------------------------------------------------


def lr_decompose_interval(
    lo: int,
    hi: int,
    tau: float,
    split_depth: int,
    overlap_size: int,
    slice_index: int,
    depth: int = 0,
    role_prefix: str = "B",
) -> List[BlockUnit]:
    """
    Recursive 1D Lieb-Robinson style decomposition.

    For one split of interval [lo, hi], with overlap Y, this uses

        U_[lo,hi](tau) ≈ U_left(tau) U_overlap(-tau) U_right(tau),

    where left and right overlap on Y. Then left/right blocks can be split again.
    The returned block units are the actual block evolutions later approximated
    with product formulas.
    """
    length = hi - lo + 1
    if split_depth <= 0 or length <= 2 or overlap_size <= 0:
        return [BlockUnit(lo=lo, hi=hi, tau=tau, role=f"{role_prefix}{depth}", depth=depth, slice_index=slice_index)]

    ell = min(overlap_size, max(1, length - 2))
    if ell >= length:
        return [BlockUnit(lo=lo, hi=hi, tau=tau, role=f"{role_prefix}{depth}", depth=depth, slice_index=slice_index)]

    # Choose an overlap centered near the midpoint/cut.
    cut = (lo + hi + 1) // 2
    start = cut - ell // 2
    start = max(lo + 1, min(start, hi - ell))
    end = start + ell - 1

    left_lo, left_hi = lo, end
    right_lo, right_hi = start, hi

    # If clipping made a non-shrinking split, stop to avoid recursion loops.
    if (left_lo == lo and left_hi == hi) or (right_lo == lo and right_hi == hi):
        return [BlockUnit(lo=lo, hi=hi, tau=tau, role=f"{role_prefix}{depth}", depth=depth, slice_index=slice_index)]

    left = lr_decompose_interval(
        left_lo,
        left_hi,
        tau,
        split_depth - 1,
        overlap_size,
        slice_index=slice_index,
        depth=depth + 1,
        role_prefix="L",
    )
    overlap = [BlockUnit(lo=start, hi=end, tau=-tau, role="overlap", depth=depth + 1, slice_index=slice_index)]
    right = lr_decompose_interval(
        right_lo,
        right_hi,
        tau,
        split_depth - 1,
        overlap_size,
        slice_index=slice_index,
        depth=depth + 1,
        role_prefix="R",
    )
    return left + overlap + right


def make_block_units(
    n: int,
    total_time: float,
    time_slices: int,
    use_lr_blocks: bool,
    split_depth: int,
    overlap_size: int,
) -> List[BlockUnit]:
    """Generate the block-evolution units for the selected strategy."""
    units: List[BlockUnit] = []
    tau = total_time / max(time_slices, 1)
    for s in range(time_slices):
        if use_lr_blocks:
            units.extend(
                lr_decompose_interval(
                    0,
                    n - 1,
                    tau,
                    split_depth=split_depth,
                    overlap_size=overlap_size,
                    slice_index=s + 1,
                )
            )
        else:
            units.append(BlockUnit(lo=0, hi=n - 1, tau=tau, role="full", depth=0, slice_index=s + 1))
    return units


# -----------------------------------------------------------------------------
# Product-formula sequence construction
# -----------------------------------------------------------------------------


def columns_from_term_columns(
    term_columns: Sequence[Sequence[Term]],
    tau: float,
    block: BlockUnit,
    suffix: str = "",
) -> List[CircuitColumn]:
    """Convert scheduled term columns into actual SeqOp columns with a time tau."""
    out: List[CircuitColumn] = []
    for idx, col_terms in enumerate(term_columns):
        ops = tuple(
            SeqOp(
                term=t,
                tau=tau,
                block_label=f"[{block.lo},{block.hi}]",
                block_role=block.role,
                slice_index=block.slice_index,
            )
            for t in col_terms
        )
        if not ops:
            continue
        families = "+".join(sorted(set(t.family for t in col_terms)))
        title = f"s{block.slice_index} {block.role} {block.lo}:{block.hi} {families}{suffix}"
        out.append(CircuitColumn(ops=ops, title=title))
    return out


def lie_columns(term_columns: Sequence[Sequence[Term]], tau: float, block: BlockUnit) -> List[CircuitColumn]:
    return columns_from_term_columns(term_columns, tau, block)


def suzuki2_columns(term_columns: Sequence[Sequence[Term]], tau: float, block: BlockUnit) -> List[CircuitColumn]:
    """Second-order symmetric product formula over scheduled columns."""
    m = len(term_columns)
    if m == 0:
        return []
    if m == 1:
        return columns_from_term_columns(term_columns, tau, block)
    out: List[CircuitColumn] = []
    out.extend(columns_from_term_columns(term_columns[:-1], tau / 2.0, block, suffix=" /2"))
    out.extend(columns_from_term_columns(term_columns[-1:], tau, block))
    out.extend(columns_from_term_columns(list(reversed(term_columns[:-1])), tau / 2.0, block, suffix=" /2"))
    return out


def suzuki4_columns(term_columns: Sequence[Sequence[Term]], tau: float, block: BlockUnit) -> List[CircuitColumn]:
    """Fourth-order Suzuki formula using the standard recursive composition."""
    p = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
    out: List[CircuitColumn] = []
    for scale in [p, p, 1.0 - 4.0 * p, p, p]:
        out.extend(suzuki2_columns(term_columns, scale * tau, block))
    return out


def product_formula_columns_for_block(
    all_terms: Sequence[Term],
    block: BlockUnit,
    formula_name: str,
    reps_per_block: int,
    parallel_even_odd: bool,
) -> List[CircuitColumn]:
    """Actual Pauli-exponential columns for one block evolution."""
    block_terms = terms_in_block(all_terms, block.lo, block.hi)
    term_columns = schedule_terms_as_columns(block_terms, parallel_even_odd=parallel_even_odd)
    if not term_columns:
        return []

    out: List[CircuitColumn] = []
    tau_rep = block.tau / max(1, reps_per_block)
    for _ in range(max(1, reps_per_block)):
        if formula_name == "LieTrotter":
            out.extend(lie_columns(term_columns, tau_rep, block))
        elif formula_name == "SuzukiTrotter order 2":
            out.extend(suzuki2_columns(term_columns, tau_rep, block))
        elif formula_name == "SuzukiTrotter order 4":
            out.extend(suzuki4_columns(term_columns, tau_rep, block))
        else:
            out.extend(lie_columns(term_columns, tau_rep, block))
    return out


def build_sequence_columns(
    n: int,
    jx: float,
    jy: float,
    jz: float,
    z_fields: Sequence[float],
    total_time: float,
    formula_name: str,
    reps_per_block: int,
    time_slices: int,
    use_lr_blocks: bool,
    split_depth: int,
    overlap_size: int,
    parallel_even_odd: bool,
) -> Tuple[List[Term], List[BlockUnit], List[CircuitColumn]]:
    """Build all data needed for display + implementation."""
    terms = all_heisenberg_terms(n, jx, jy, jz, z_fields)
    blocks = make_block_units(
        n=n,
        total_time=total_time,
        time_slices=time_slices,
        use_lr_blocks=use_lr_blocks,
        split_depth=split_depth,
        overlap_size=overlap_size,
    )
    columns: List[CircuitColumn] = []
    for block in blocks:
        columns.extend(
            product_formula_columns_for_block(
                terms,
                block=block,
                formula_name=formula_name,
                reps_per_block=reps_per_block,
                parallel_even_odd=parallel_even_odd,
            )
        )
    return terms, blocks, columns


# -----------------------------------------------------------------------------
# Circuit implementation: Pauli exponentials to primitive gates
# -----------------------------------------------------------------------------


def append_pauli_evolution(qc: QuantumCircuit, op: SeqOp) -> None:
    """
    Append a concrete implementation of exp(-i tau * coeff * P).

    For a Pauli string P, we use the standard basis-change + CNOT staircase + Rz
    construction. For the one- and two-qubit terms in this app, this is compact:

      Z_j:      Rz(2 tau c)
      ZZ_jk:    CX j,k; Rz(2 tau c) on k; CX j,k
      XX_jk:    H/H, then ZZ_jk, then H/H
      YY_jk:    Sdg,H on both, then ZZ_jk, then H,S on both
    """
    term = op.term
    theta = 2.0 * op.tau * term.coeff
    qubits = list(term.qubits)

    if abs(theta) < 1e-15:
        return

    if term.pauli == "Z" and len(qubits) == 1:
        qc.rz(theta, qubits[0])
        return

    if len(qubits) != 2:
        raise ValueError(f"Only 1- and 2-qubit terms are supported, got {term}")

    q0, q1 = qubits

    if term.pauli == "XX":
        qc.h(q0)
        qc.h(q1)
    elif term.pauli == "YY":
        qc.sdg(q0)
        qc.sdg(q1)
        qc.h(q0)
        qc.h(q1)
    elif term.pauli == "ZZ":
        pass
    else:
        raise ValueError(f"Unsupported two-qubit Pauli term: {term.pauli}")

    qc.cx(q0, q1)
    qc.rz(theta, q1)
    qc.cx(q0, q1)

    if term.pauli == "XX":
        qc.h(q0)
        qc.h(q1)
    elif term.pauli == "YY":
        qc.h(q0)
        qc.h(q1)
        qc.s(q0)
        qc.s(q1)


def build_circuit_from_columns(n: int, columns: Sequence[CircuitColumn]) -> QuantumCircuit:
    """Build the actual Qiskit implementation circuit from sequence columns."""
    qc = QuantumCircuit(n, name="U_selected")
    for col in columns:
        for op in col.ops:
            append_pauli_evolution(qc, op)
    return qc


def transpile_to_count_basis(qc: QuantumCircuit) -> QuantumCircuit:
    """Lower to a basis useful for honest gate counting."""
    return transpile(
        qc,
        basis_gates=["rz", "h", "s", "sdg", "x", "cx"],
        optimization_level=0,
    )


# -----------------------------------------------------------------------------
# Pretty SVG rendering
# -----------------------------------------------------------------------------


def op_label(op: SeqOp, mode: str = "compact") -> str:
    theta = 2.0 * op.tau * op.term.coeff
    sign = "−" if op.tau < 0 else "+"
    if mode == "compact":
        return f"{op.term.name}\nθ={fmt_angle(theta)}"
    if mode == "block":
        return f"{op.block_role} {op.block_label}\n{op.term.name} θ={fmt_angle(theta)}"
    return f"exp(-iτ·{fmt_float(op.term.coeff)}·{op.term.name})\nτ={fmt_float(op.tau)}"


def render_sequence_svg(
    columns: Sequence[CircuitColumn],
    n: int,
    label_mode: str = "compact",
    max_columns: int = 240,
) -> str:
    """Render the actual Pauli-exponential sequence as a scrollable SVG."""
    shown = list(columns[:max_columns])
    truncated = len(columns) > max_columns

    wire_gap = 72
    top = 56
    left = 78
    right = 40
    col_w = 105 if label_mode == "compact" else 135
    rect_w = col_w - 20
    rect_pad_y = 19
    height = top + (n - 1) * wire_gap + 72
    width = left + len(shown) * col_w + right
    if truncated:
        width += 220

    def y_of(q: int) -> int:
        return top + q * wire_gap

    parts: List[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">' 
    )
    parts.append('<rect x="0" y="0" width="100%" height="100%" rx="14" fill="#0f1117"/>')

    # Wires and labels
    for q in range(n):
        y = y_of(q)
        parts.append(f'<text x="18" y="{y + 5}" fill="#d9dde7" font-size="14" font-family="monospace">q_{q}</text>')
        parts.append(f'<line x1="{left}" y1="{y}" x2="{width - right}" y2="{y}" stroke="#8b93a6" stroke-width="1.2"/>')

    # Columns
    for i, col in enumerate(shown):
        x = left + i * col_w + col_w / 2
        if i > 0 and col.title.split()[0] != shown[i - 1].title.split()[0]:
            parts.append(f'<line x1="{x - col_w/2}" y1="20" x2="{x - col_w/2}" y2="{height - 28}" stroke="#303746" stroke-width="1" stroke-dasharray="4 4"/>')

        # tiny title every few columns / changed block
        if i == 0 or col.title != shown[i - 1].title:
            safe_title = html.escape(col.title[:24])
            parts.append(f'<text x="{x}" y="24" fill="#98a2b3" font-size="10" text-anchor="middle" font-family="monospace">{safe_title}</text>')

        for op in col.ops:
            qs = list(op.term.qubits)
            q_min, q_max = min(qs), max(qs)
            y0 = y_of(q_min) - rect_pad_y
            y1 = y_of(q_max) + rect_pad_y
            rect_h = max(34, y1 - y0)
            color = {
                "XX": "#2b6cb0",
                "YY": "#805ad5",
                "ZZ": "#2f855a",
                "Z-field": "#b7791f",
            }.get(op.term.family, "#4a5568")
            stroke = "#f56565" if op.tau < 0 else "#cbd5e0"
            parts.append(
                f'<rect x="{x - rect_w/2:.1f}" y="{y0:.1f}" width="{rect_w}" height="{rect_h:.1f}" '
                f'rx="8" fill="{color}" fill-opacity="0.88" stroke="{stroke}" stroke-width="1.3"/>'
            )
            # vertical connector inside two-qubit box
            if q_max > q_min:
                parts.append(
                    f'<line x1="{x}" y1="{y_of(q_min)}" x2="{x}" y2="{y_of(q_max)}" '
                    f'stroke="#e6edf7" stroke-width="1.0" stroke-opacity="0.8"/>'
                )
            label = op_label(op, mode=label_mode)
            lines = label.split("\n")
            start_y = (y0 + rect_h / 2) - (len(lines) - 1) * 6
            for k, line in enumerate(lines):
                safe = html.escape(line)
                parts.append(
                    f'<text x="{x}" y="{start_y + 12*k:.1f}" fill="#ffffff" font-size="10.5" '
                    f'text-anchor="middle" dominant-baseline="middle" font-family="monospace">{safe}</text>'
                )

    if truncated:
        x = left + len(shown) * col_w + 60
        parts.append(f'<text x="{x}" y="{height/2}" fill="#e2e8f0" font-size="18" font-family="monospace">… {len(columns)-max_columns} more columns</text>')

    parts.append("</svg>")
    return "".join(parts)


def render_svg_in_streamlit(svg: str, height: int) -> None:
    """Embed SVG with horizontal scroll."""
    components.html(
        f"""
        <div style="width:100%; overflow-x:auto; border:1px solid rgba(128,128,128,0.25); border-radius:12px; background:#0f1117;">
            {svg}
        </div>
        """,
        height=height,
        scrolling=True,
    )


def make_pretty_text_sequence(columns: Sequence[CircuitColumn], max_lines: int = 150) -> str:
    """Readable text fallback directly from the actual implementation sequence."""
    lines: List[str] = []
    for i, col in enumerate(columns):
        if len(lines) >= max_lines:
            lines.append(f"... {len(columns) - i} more columns omitted from text fallback ...")
            break
        op_txt = "; ".join(
            f"{op.block_role} {op.block_label} {op.term.name}: theta={fmt_angle(2*op.tau*op.term.coeff)}"
            for op in col.ops
        )
        lines.append(f"{i+1:04d}. {op_txt}")
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Verification helpers
# -----------------------------------------------------------------------------


def exact_unitary_from_hamiltonian(H: SparsePauliOp, t: float) -> np.ndarray:
    """Dense exact unitary exp(-i t H). Only suitable for small n."""
    return expm(-1j * t * H.to_matrix())


def remove_global_phase(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Return U multiplied by a phase so it is globally phase-aligned to V."""
    overlap = np.vdot(V.reshape(-1), U.reshape(-1))
    if abs(overlap) < 1e-15:
        return U
    phase = np.conj(overlap / abs(overlap))
    return phase * U


def phase_adjusted_operator_error(U_impl: np.ndarray, U_exact: np.ndarray) -> float:
    U_aligned = remove_global_phase(U_impl, U_exact)
    return float(np.linalg.norm(U_aligned - U_exact, ord=2))


def state_fidelity(psi_a: np.ndarray, psi_b: np.ndarray) -> float:
    return float(abs(np.vdot(psi_a, psi_b)) ** 2)


def verify_circuit(H: SparsePauliOp, qc: QuantumCircuit, t: float, initial_state: str) -> Dict[str, float]:
    U_impl = Operator(qc).data
    U_exact = exact_unitary_from_hamiltonian(H, t)
    op_error = phase_adjusted_operator_error(U_impl, U_exact)
    psi0 = Statevector.from_label(initial_state)
    psi_impl = psi0.evolve(qc).data
    psi_exact = U_exact @ psi0.data
    fid = state_fidelity(psi_impl, psi_exact)
    return {"operator_error": op_error, "state_fidelity": fid}


# -----------------------------------------------------------------------------
# Gate accounting
# -----------------------------------------------------------------------------

CLIFFORD_GATES = {"h", "s", "sdg", "x", "y", "z", "cx", "cz", "swap"}
IGNORED_GATES = {"barrier", "measure", "delay"}


def angle_mod_2pi(theta: float) -> float:
    return (theta + math.pi) % (2 * math.pi) - math.pi


def classify_rz(theta: float, tol: float = 1e-8) -> str:
    """Classify Rz(theta) as Clifford, exact T-like, or arbitrary."""
    x = angle_mod_2pi(theta)
    k = round(x / (math.pi / 4.0))
    if abs(x - k * math.pi / 4.0) < tol:
        # Even multiples of pi/4 are multiples of pi/2: Clifford phase gates.
        if k % 2 == 0:
            return "clifford"
        return "t_like"
    return "arbitrary"


def gate_accounting(qc: QuantumCircuit, t_per_arbitrary_rz: int) -> Dict[str, int]:
    """
    Count actual primitive gates and a Clifford+T accounting estimate.

    Exact arbitrary-angle Rz gates are not finite Clifford+T circuits, so each
    arbitrary Rz is counted separately and also assigned a user-selected T cost.
    """
    raw_counts = dict(qc.count_ops())
    clifford_exact = 0
    t_exact = 0
    rz_clifford = 0
    rz_t_like = 0
    rz_arbitrary = 0
    ignored = 0
    other = 0

    for inst in qc.data:
        name = inst.operation.name.lower()
        if name in IGNORED_GATES:
            ignored += 1
            continue
        if name == "rz":
            theta = float(inst.operation.params[0])
            cls = classify_rz(theta)
            if cls == "clifford":
                rz_clifford += 1
                clifford_exact += 1
            elif cls == "t_like":
                rz_t_like += 1
                t_exact += 1
            else:
                rz_arbitrary += 1
            continue
        if name in {"t", "tdg"}:
            t_exact += 1
            continue
        if name in CLIFFORD_GATES:
            clifford_exact += 1
            continue
        other += 1

    t_estimated = t_exact + rz_arbitrary * int(t_per_arbitrary_rz)
    total_physical = sum(v for k, v in raw_counts.items() if k not in IGNORED_GATES)

    return {
        "depth": int(qc.depth()),
        "size": int(total_physical),
        "cx": int(raw_counts.get("cx", 0)),
        "h": int(raw_counts.get("h", 0)),
        "s/sdg": int(raw_counts.get("s", 0) + raw_counts.get("sdg", 0)),
        "rz_total": int(raw_counts.get("rz", 0)),
        "rz_arbitrary": int(rz_arbitrary),
        "rz_clifford": int(rz_clifford),
        "rz_t_like": int(rz_t_like),
        "clifford_exact_no_synth": int(clifford_exact),
        "T_exact_no_synth": int(t_exact),
        "T_est_with_Rz_synth": int(t_estimated),
        "other_non_basis": int(other),
    }


# -----------------------------------------------------------------------------
# Strategy builder for comparisons
# -----------------------------------------------------------------------------


def build_strategy(
    name: str,
    n: int,
    jx: float,
    jy: float,
    jz: float,
    z_fields: Sequence[float],
    total_time: float,
    formula_name: str,
    reps_per_block: int,
    time_slices: int,
    use_lr_blocks: bool,
    split_depth: int,
    overlap_size: int,
    parallel_even_odd: bool,
) -> Dict[str, object]:
    terms, blocks, columns = build_sequence_columns(
        n=n,
        jx=jx,
        jy=jy,
        jz=jz,
        z_fields=z_fields,
        total_time=total_time,
        formula_name=formula_name,
        reps_per_block=reps_per_block,
        time_slices=time_slices,
        use_lr_blocks=use_lr_blocks,
        split_depth=split_depth,
        overlap_size=overlap_size,
        parallel_even_odd=parallel_even_odd,
    )
    qc = build_circuit_from_columns(n, columns)
    compiled = transpile_to_count_basis(qc)
    return {
        "name": name,
        "terms": terms,
        "blocks": blocks,
        "columns": columns,
        "qc": qc,
        "compiled": compiled,
    }


# -----------------------------------------------------------------------------
# Sidebar UI
# -----------------------------------------------------------------------------

st.sidebar.header("Hamiltonian parameters")

n = st.sidebar.slider("number of qubits / spins n", min_value=2, max_value=10, value=4, step=1)

jx = st.sidebar.number_input("Jx coefficient for XX", value=1.0, step=0.1, format="%.6f")
jy = st.sidebar.number_input("Jy coefficient for YY", value=1.0, step=0.1, format="%.6f")
jz = st.sidebar.number_input("Jz coefficient for ZZ", value=1.0, step=0.1, format="%.6f")

z_default = ",".join(["0.2" if i % 2 == 0 else "-0.2" for i in range(n)])
z_text = st.sidebar.text_input("z_j fields, comma-separated", value=z_default)
z_fields = parse_float_list(z_text, expected_len=n, default=0.0)

st.sidebar.header("Evolution parameters")

evolution_time = st.sidebar.number_input("total evolution time T", value=0.25, min_value=0.0, step=0.05, format="%.6f")
time_slices = st.sidebar.slider("time slices", min_value=1, max_value=12, value=1, step=1)

formula_name = st.sidebar.selectbox(
    "product formula inside each block",
    ["LieTrotter", "SuzukiTrotter order 2", "SuzukiTrotter order 4"],
    index=0,
)

reps_per_block = st.sidebar.slider("product-formula repetitions per block", min_value=1, max_value=12, value=2, step=1)
parallel_even_odd = st.sidebar.checkbox("parallelize even/odd nearest-neighbor layers", value=True)

st.sidebar.header("Lieb-Robinson block decomposition")
use_lr_blocks = st.sidebar.checkbox("apply block decomposition", value=False)
split_depth = st.sidebar.slider("recursive spatial split depth", min_value=1, max_value=4, value=1, step=1, disabled=not use_lr_blocks)
overlap_size = st.sidebar.slider("overlap size ℓ", min_value=1, max_value=max(1, n - 2), value=1, step=1, disabled=not use_lr_blocks)

st.sidebar.header("Verification / counting")
initial_state = st.sidebar.text_input("initial state bitstring", value="0" * n)
initial_state = sanitize_initial_state(initial_state, n)

rot_eps = st.sidebar.number_input(
    "target ε per arbitrary Rz synthesis",
    min_value=1e-12,
    max_value=1e-1,
    value=1e-4,
    format="%.1e",
)
default_t_per_rz = int(math.ceil(3 * math.log2(1.0 / rot_eps) + 4))
t_per_arbitrary_rz = st.sidebar.number_input(
    "T gates per arbitrary Rz",
    min_value=0,
    max_value=500,
    value=default_t_per_rz,
    step=1,
    help="Used only for Clifford+T accounting. Arbitrary-angle Rz gates need approximation; this is a synthesis-cost estimate.",
)

st.sidebar.header("Rendering")
label_mode = st.sidebar.radio("box labels", ["compact", "block", "full"], index=0)
max_columns_to_render = st.sidebar.slider("max columns to render", min_value=20, max_value=400, value=180, step=20)


# -----------------------------------------------------------------------------
# Build selected and comparison strategies
# -----------------------------------------------------------------------------

selected = build_strategy(
    name="Selected strategy",
    n=n,
    jx=jx,
    jy=jy,
    jz=jz,
    z_fields=z_fields,
    total_time=evolution_time,
    formula_name=formula_name,
    reps_per_block=reps_per_block,
    time_slices=time_slices,
    use_lr_blocks=use_lr_blocks,
    split_depth=split_depth,
    overlap_size=overlap_size,
    parallel_even_odd=parallel_even_odd,
)

# Baselines for gate comparison.
direct_full = build_strategy(
    name="Direct full chain, 1 time slice",
    n=n,
    jx=jx,
    jy=jy,
    jz=jz,
    z_fields=z_fields,
    total_time=evolution_time,
    formula_name=formula_name,
    reps_per_block=reps_per_block,
    time_slices=1,
    use_lr_blocks=False,
    split_depth=split_depth,
    overlap_size=overlap_size,
    parallel_even_odd=parallel_even_odd,
)

time_sliced_full = build_strategy(
    name=f"Direct full chain, {time_slices} time slice(s)",
    n=n,
    jx=jx,
    jy=jy,
    jz=jz,
    z_fields=z_fields,
    total_time=evolution_time,
    formula_name=formula_name,
    reps_per_block=reps_per_block,
    time_slices=time_slices,
    use_lr_blocks=False,
    split_depth=split_depth,
    overlap_size=overlap_size,
    parallel_even_odd=parallel_even_odd,
)

if use_lr_blocks:
    lr_comparison = selected
else:
    lr_comparison = build_strategy(
        name="LR block decomposition preview",
        n=n,
        jx=jx,
        jy=jy,
        jz=jz,
        z_fields=z_fields,
        total_time=evolution_time,
        formula_name=formula_name,
        reps_per_block=reps_per_block,
        time_slices=time_slices,
        use_lr_blocks=True,
        split_depth=split_depth,
        overlap_size=overlap_size,
        parallel_even_odd=parallel_even_odd,
    )

full_terms = all_heisenberg_terms(n, jx, jy, jz, z_fields)
full_H = build_sparse_op_from_terms(n, full_terms)


# -----------------------------------------------------------------------------
# Main app
# -----------------------------------------------------------------------------

st.title("Heisenberg time-evolution circuit builder")
st.caption(
    "Build and verify product-formula circuits for an open-chain Heisenberg model, "
    "with an optional Lieb-Robinson style spatial block decomposition."
)

left_col, right_col = st.columns([3.2, 1.25])

with left_col:
    st.subheader("Hamiltonian")
    st.latex(
        r"H = \sum_{j=0}^{n-2}\left(J_x X_jX_{j+1} + J_y Y_jY_{j+1} + J_z Z_jZ_{j+1}\right)"
        r" + \sum_{j=0}^{n-1} z_j Z_j"
    )

    with st.expander("Show SparsePauliOp terms", expanded=False):
        st.code(hamiltonian_as_text(full_terms, n), language="text")

    st.subheader("Actual implementation sequence")
    st.markdown(
        """
        <div class="note-box">
        Each box below is an actual Pauli exponential used by the implementation sequence. Internally,
        every box is expanded into primitive <code>H</code>, <code>S</code>/<code>Sdg</code>, <code>CX</code>, and <code>Rz</code> gates.
        The gate-count table counts the compiled primitive circuit, not an asymptotic order.
        </div>
        """,
        unsafe_allow_html=True,
    )

    columns = selected["columns"]
    svg = render_sequence_svg(columns, n=n, label_mode=label_mode, max_columns=max_columns_to_render)
    svg_height = min(760, 150 + n * 76)
    render_svg_in_streamlit(svg, height=svg_height)

    with st.expander("Text fallback for the same implementation sequence"):
        st.markdown(
            f'<div class="pretty-circuit-box">{html.escape(make_pretty_text_sequence(columns))}</div>',
            unsafe_allow_html=True,
        )

    with st.expander("Low-level compiled Qiskit text circuit", expanded=False):
        try:
            st.code(str(selected["compiled"].draw(output="text", fold=-1, idle_wires=False)), language="text")
        except Exception as exc:
            st.warning(f"Could not draw compiled text circuit: {exc}")

with right_col:
    st.subheader("Selected strategy")
    selected_blocks: List[BlockUnit] = selected["blocks"]
    selected_compiled: QuantumCircuit = selected["compiled"]
    selected_counts = gate_accounting(selected_compiled, int(t_per_arbitrary_rz))

    st.metric("primitive gates", selected_counts["size"])
    st.metric("depth", selected_counts["depth"])
    st.metric("estimated T gates", selected_counts["T_est_with_Rz_synth"])
    st.metric("Clifford gates before Rz synthesis", selected_counts["clifford_exact_no_synth"])

    st.json(
        {
            "time_slices": time_slices,
            "LR_blocks_enabled": use_lr_blocks,
            "spatial_split_depth": split_depth if use_lr_blocks else 0,
            "overlap_size_l": overlap_size if use_lr_blocks else None,
            "block_units": len(selected_blocks),
            "max_block_size": max((b.size for b in selected_blocks), default=0),
            "columns": len(columns),
            "primitive_counts": dict(selected_compiled.count_ops()),
            "Rz_accounting": {
                "arbitrary_Rz": selected_counts["rz_arbitrary"],
                "T_per_arbitrary_Rz": int(t_per_arbitrary_rz),
            },
        }
    )

    st.subheader("Verification")
    if n > 6:
        st.warning("Exact dense verification is disabled for n > 6.")
    else:
        try:
            metrics = verify_circuit(full_H, selected_compiled, evolution_time, initial_state)
            st.metric("operator error", f"{metrics['operator_error']:.3e}")
            st.metric("state fidelity", f"{metrics['state_fidelity']:.12f}")
        except Exception as exc:
            st.error(f"Verification failed: {exc}")

st.divider()

# -----------------------------------------------------------------------------
# Gate-count comparison section
# -----------------------------------------------------------------------------

st.header("Gate-count comparison: direct vs time-sliced vs block-decomposed")

comparison_strategies = [direct_full]
if time_slices != 1:
    comparison_strategies.append(time_sliced_full)
comparison_strategies.append(lr_comparison)

rows: List[Dict[str, object]] = []
for strat in comparison_strategies:
    counts = gate_accounting(strat["compiled"], int(t_per_arbitrary_rz))
    blocks = strat["blocks"]
    rows.append(
        {
            "strategy": strat["name"],
            "block_units": len(blocks),
            "max_block_size": max((b.size for b in blocks), default=0),
            "columns": len(strat["columns"]),
            "primitive_gates": counts["size"],
            "depth": counts["depth"],
            "CX": counts["cx"],
            "Rz": counts["rz_total"],
            "arbitrary_Rz": counts["rz_arbitrary"],
            "Clifford_no_synth": counts["clifford_exact_no_synth"],
            "T_exact_no_synth": counts["T_exact_no_synth"],
            "T_est_with_Rz_synth": counts["T_est_with_Rz_synth"],
        }
    )

comparison_df = pd.DataFrame(rows)
st.dataframe(comparison_df, use_container_width=True, hide_index=True)

chart_df = comparison_df.set_index("strategy")[["primitive_gates", "T_est_with_Rz_synth", "Clifford_no_synth"]]
st.bar_chart(chart_df)

st.markdown(
    f"""
    <div class="note-box">
    <b>How the Clifford+T accounting is done here.</b><br>
    The primitive circuit contains exact arbitrary-angle <code>Rz</code> rotations. A generic arbitrary-angle
    rotation is not an exact finite Clifford+T circuit, so the table reports the actual number of arbitrary
    <code>Rz</code> gates and then estimates their synthesis cost as
    <code>{int(t_per_arbitrary_rz)}</code> T gates per arbitrary <code>Rz</code>. The decomposition comparison itself is
    still based on the actual number of primitive gates generated by this app, not on Big-O scaling.
    </div>
    """,
    unsafe_allow_html=True,
)

if n <= 6:
    with st.expander("Also compare numerical errors for the listed strategies", expanded=False):
        err_rows = []
        for strat in comparison_strategies:
            try:
                m = verify_circuit(full_H, strat["compiled"], evolution_time, initial_state)
                err_rows.append({"strategy": strat["name"], **m})
            except Exception as exc:
                err_rows.append({"strategy": strat["name"], "operator_error": str(exc), "state_fidelity": "failed"})
        st.dataframe(pd.DataFrame(err_rows), use_container_width=True, hide_index=True)

st.divider()

# -----------------------------------------------------------------------------
# Block decomposition plan
# -----------------------------------------------------------------------------

st.header("Block decomposition plan")

if use_lr_blocks:
    st.markdown(
        """
        The selected circuit uses the recursive approximation
        """
    )
    st.latex(r"U_{[a,c]}(\tau) \approx U_{[a,b]}(\tau)\,U_{Y}(-\tau)\,U_{[b,c]}(\tau)")
    st.markdown(
        "where the middle interval is the overlap. This is the finite-size version of the Lieb-Robinson block idea: replace one large evolution by smaller forward evolutions plus a backward overlap correction."
    )
else:
    st.info("Block decomposition is currently off. Enable it in the sidebar to split the chain into overlapping spatial blocks.")

block_rows = [
    {
        "slice": b.slice_index,
        "role": b.role,
        "lo": b.lo,
        "hi": b.hi,
        "size": b.size,
        "tau": b.tau,
        "direction": "forward" if b.tau >= 0 else "backward overlap correction",
    }
    for b in selected_blocks
]
st.dataframe(pd.DataFrame(block_rows), use_container_width=True, hide_index=True)

st.divider()

# -----------------------------------------------------------------------------
# Size-2 exact block unitary
# -----------------------------------------------------------------------------

st.header("Exact two-qubit block unitary")

if n >= 2:
    pair_index = st.slider("two-qubit block start index", min_value=0, max_value=n - 2, value=0, step=1)
    tau_block = st.number_input("two-qubit block evolution time τ", value=evolution_time, step=0.05, format="%.6f")
    pair_terms = [
        make_term("XX", [pair_index, pair_index + 1], jx, "XX"),
        make_term("YY", [pair_index, pair_index + 1], jy, "YY"),
        make_term("ZZ", [pair_index, pair_index + 1], jz, "ZZ"),
        make_term("Z", [pair_index], z_fields[pair_index], "Z-field"),
        make_term("Z", [pair_index + 1], z_fields[pair_index + 1], "Z-field"),
    ]
    pair_terms_local = [
        make_term("XX", [0, 1], jx, "XX"),
        make_term("YY", [0, 1], jy, "YY"),
        make_term("ZZ", [0, 1], jz, "ZZ"),
        make_term("Z", [0], z_fields[pair_index], "Z-field"),
        make_term("Z", [1], z_fields[pair_index + 1], "Z-field"),
    ]
    H2 = build_sparse_op_from_terms(2, pair_terms_local)
    U2 = exact_unitary_from_hamiltonian(H2, tau_block)
    st.latex(
        r"U_2(\tau)=\exp\{-i\tau(J_xX_0X_1+J_yY_0Y_1+J_zZ_0Z_1+z_0Z_0+z_1Z_1)\}"
    )
    st.code(fmt_complex_matrix(U2, precision=4), language="text")

st.divider()

st.markdown(
    """
### Notes

- The paper's high-level Lieb-Robinson decomposition replaces one large local time-evolution unitary by smaller overlapping block unitaries; the overlap correction is evolved backward in time.
- For this explicit Heisenberg chain, no sparse-Hamiltonian oracle is needed. We know the local Pauli terms directly, so the app builds the circuit from local Pauli exponentials.
- The gate comparison in this app is a concrete compiled-gate comparison for the selected small system. It is not trying to reproduce the paper's large-`n` QSP/qubitization benchmark constants exactly.
"""
)
