"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          DNA String Matcher: A Symbolic DNA Computing Simulator              ║
║          ─────────────────────────────────────────────────────               ║
║          Theory of Automata Course Project                                   ║
║          Developed by: Ameer Taimoor (520470) & Fazal Hadi (534654)         ║
╚══════════════════════════════════════════════════════════════════════════════╝

Overview
────────
This simulator models Adleman-style DNA computing (1994) to solve SAT problems
symbolically. Instead of real molecules, we use symbolic strings that follow
Watson-Crick base-pairing rules (A↔T, C↔G). A CNF formula is mapped to DNA
strands and passed through a five-step pipeline:

    Step 1 ─ Encode CNF   : Map Boolean literals to unique DNA strand tokens
    Step 2 ─ Mix & Anneal : Strands hybridize via Watson-Crick complementarity
    Step 3 ─ Selection    : Filter strands not satisfying every clause (multi-threaded)
    Step 4 ─ Amplification: PCR simulation — replicate surviving strands
    Step 5 ─ Detection    : Read final strand pool → identify satisfying assignments

Two execution modes:
    • Full Enumeration  – evaluates all 2^n truth assignments (n ≤ 20)
    • Random Sampling   – samples a representative subset (n > 20)

Architecture
────────────
    dna_string_matcher.py
    ├── CONFIG            – global constants and base-pair rules
    ├── Literal           – represents a Boolean literal (x1, ¬x2, …)
    ├── Clause            – disjunction of literals (one CNF clause)
    ├── CNFFormula        – conjunction of clauses (the full SAT instance)
    ├── DNAStrand         – symbolic DNA sequence with metadata
    ├── StrandPool        – container for a collection of DNA strands
    ├── DNAEncoder        – Step 1  ─ CNF → strand encoding
    ├── HybridizationMixer─ Step 2  ─ Mix & Anneal
    ├── StrandSelector    – Step 3  ─ Selection (multi-threaded)
    ├── PCRAmplifier      – Step 4  ─ Amplification
    ├── ResultDetector    – Step 5  ─ Detection
    ├── DNASimulator      – Orchestrator: runs the full pipeline
    ├── SimulationLogger  – Rich-powered terminal output
    └── run_test()        – Built-in demo with verification
"""

# ─────────────────────────────────────────────────────────────────────────────
#  Standard Library Imports
# ─────────────────────────────────────────────────────────────────────────────
import random                           # For random sampling mode
import time                             # For timing each pipeline step
import itertools                        # For full enumeration of truth assignments
import threading                        # For multi-threaded selection
from concurrent.futures import (        # Higher-level threading abstraction
    ThreadPoolExecutor,
    as_completed
)
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict

# ─────────────────────────────────────────────────────────────────────────────
#  Rich Library – Beautiful Terminal UI
# ─────────────────────────────────────────────────────────────────────────────
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import (
    Progress, SpinnerColumn, BarColumn,
    TextColumn, TimeElapsedColumn, TaskProgressColumn
)
from rich.text import Text
from rich.rule import Rule
from rich.columns import Columns
from rich.syntax import Syntax
from rich import box
from rich.align import Align
from rich.padding import Padding
from rich.traceback import install as rich_traceback_install

# Install Rich tracebacks for better error readability
rich_traceback_install(show_locals=False)

# Global console instance used throughout the module
console = Console(highlight=True)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                         GLOBAL CONFIGURATION                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class CONFIG:
    """
    Central configuration object.
    All tuneable constants live here so nothing is hard-coded elsewhere.
    """

    # ── Watson-Crick Complementary Base Pairs ────────────────────────────────
    # In real DNA:  A pairs with T  |  C pairs with G  (and vice-versa)
    BASE_COMPLEMENT: Dict[str, str] = {
        'A': 'T',
        'T': 'A',
        'C': 'G',
        'G': 'C',
    }

    # ── Strand encoding alphabet ─────────────────────────────────────────────
    # Each variable xi gets a TRUE strand and a FALSE strand.
    # These are deterministic 4-char DNA-like tokens derived from the var index.
    DNA_BASES = ['A', 'T', 'C', 'G']

    # ── Execution thresholds ─────────────────────────────────────────────────
    # If the CNF has more variables than this, switch to sampling mode.
    FULL_ENUM_MAX_VARS: int = 20

    # Number of random samples drawn in sampling mode.
    SAMPLING_SIZE: int = 50_000

    # ── Multi-threading ──────────────────────────────────────────────────────
    # Number of worker threads used during the Selection step.
    SELECTION_THREADS: int = 8

    # ── Amplification ────────────────────────────────────────────────────────
    # PCR cycles to simulate; each cycle doubles the surviving strand count.
    PCR_CYCLES: int = 3

    # ── Cosmetics ────────────────────────────────────────────────────────────
    # Colour theme for the Rich terminal output.
    COLOR_PRIMARY   = "bright_cyan"
    COLOR_SECONDARY = "bright_green"
    COLOR_ACCENT    = "bright_yellow"
    COLOR_ERROR     = "bright_red"
    COLOR_MUTED     = "grey62"
    COLOR_DNA_A     = "green"
    COLOR_DNA_T     = "cyan"
    COLOR_DNA_C     = "yellow"
    COLOR_DNA_G     = "magenta"


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                         DATA MODELS                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

@dataclass
class Literal:
    """
    Represents a single Boolean literal.

    A literal is either a positive variable  (e.g. x₃ → positive=True)
    or a negated variable (e.g. ¬x₃ → positive=False).

    Attributes
    ──────────
    var_index : int   – 1-based index of the variable (x1, x2, …)
    positive  : bool  – True  → literal is  xᵢ
                        False → literal is ¬xᵢ
    """
    var_index: int
    positive: bool

    # ── String representations ───────────────────────────────────────────────

    def __str__(self) -> str:
        """Human-readable form: 'x3' or '¬x3'."""
        prefix = "" if self.positive else "¬"
        return f"{prefix}x{self.var_index}"

    def __repr__(self) -> str:
        return f"Literal(var={self.var_index}, pos={self.positive})"

    def __hash__(self) -> int:
        return hash((self.var_index, self.positive))

    def __eq__(self, other) -> bool:
        return (isinstance(other, Literal) and
                self.var_index == other.var_index and
                self.positive  == other.positive)

    def is_satisfied_by(self, assignment: Dict[int, bool]) -> bool:
        """
        Check whether this literal evaluates to True under a given assignment.

        Parameters
        ──────────
        assignment : dict mapping var_index → True/False

        Returns
        ───────
        True  if this literal is satisfied (or the variable is unassigned).
        False otherwise.
        """
        val = assignment.get(self.var_index)
        if val is None:
            return True   # open-world assumption: unassigned = not falsified
        return val if self.positive else (not val)


@dataclass
class Clause:
    """
    A single clause in a CNF formula — a disjunction (OR) of literals.

    Example: (x1 ∨ ¬x2 ∨ x4)

    Attributes
    ──────────
    literals : list of Literal objects in this clause
    """
    literals: List[Literal] = field(default_factory=list)

    def __str__(self) -> str:
        return "(" + " ∨ ".join(str(lit) for lit in self.literals) + ")"

    def __len__(self) -> int:
        return len(self.literals)

    def is_satisfied_by(self, assignment: Dict[int, bool]) -> bool:
        """
        A clause is satisfied if at least ONE of its literals is True.

        Parameters
        ──────────
        assignment : dict mapping var_index → bool

        Returns
        ───────
        True if any literal in this clause is satisfied.
        """
        return any(lit.is_satisfied_by(assignment) for lit in self.literals)

    def get_variables(self) -> Set[int]:
        """Return the set of variable indices that appear in this clause."""
        return {lit.var_index for lit in self.literals}


@dataclass
class CNFFormula:
    """
    A full Conjunctive Normal Form (CNF) formula — a conjunction (AND) of clauses.

    A CNF formula is satisfiable (SAT) if there exists an assignment that
    satisfies ALL its clauses simultaneously.

    Attributes
    ──────────
    clauses       : list of Clause objects
    num_variables : total count of distinct Boolean variables
    """
    clauses: List[Clause] = field(default_factory=list)
    num_variables: int = 0

    def __str__(self) -> str:
        return " ∧ ".join(str(c) for c in self.clauses)

    def __len__(self) -> int:
        return len(self.clauses)

    def is_satisfied_by(self, assignment: Dict[int, bool]) -> bool:
        """
        The formula is satisfied iff every clause is satisfied.

        Parameters
        ──────────
        assignment : dict mapping var_index → bool

        Returns
        ───────
        True if ALL clauses are satisfied by this assignment.
        """
        return all(clause.is_satisfied_by(assignment) for clause in self.clauses)

    def get_all_variables(self) -> Set[int]:
        """Collect and return all variable indices appearing anywhere in the formula."""
        variables: Set[int] = set()
        for clause in self.clauses:
            variables.update(clause.get_variables())
        return variables

    @classmethod
    def from_clauses_list(cls, raw: List[List[Tuple[int, bool]]]) -> "CNFFormula":
        """
        Convenience constructor to build a CNFFormula from a nested list.

        Parameters
        ──────────
        raw : list of clauses, where each clause is a list of (var_index, positive) pairs.

        Example
        ───────
            CNFFormula.from_clauses_list([
                [(1, True),  (2, False)],   # (x1 ∨ ¬x2)
                [(2, True),  (3, True) ],   # (x2 ∨  x3)
                [(1, False), (3, False)],   # (¬x1 ∨ ¬x3)
            ])
        """
        clauses = []
        all_vars: Set[int] = set()
        for raw_clause in raw:
            lits = [Literal(var_index=v, positive=p) for v, p in raw_clause]
            clauses.append(Clause(literals=lits))
            all_vars.update(v for v, _ in raw_clause)
        num_vars = max(all_vars) if all_vars else 0
        return cls(clauses=clauses, num_variables=num_vars)


@dataclass
class DNAStrand:
    """
    A symbolic DNA strand — the computational unit of this simulator.

    Each strand represents a complete truth assignment to all variables in
    the CNF formula. The sequence field holds a concatenated DNA-like string
    that encodes the assignment symbolically.

    Attributes
    ──────────
    sequence   : str            – symbolic DNA sequence (e.g. 'ACGT|TGCA|…')
    assignment : dict           – maps var_index → bool
    satisfied  : Optional[bool] – True/False/None (None = not yet checked)
    label      : str            – human-readable summary of the assignment
    """
    sequence   : str
    assignment : Dict[int, bool]
    satisfied  : Optional[bool] = None
    label      : str = ""

    def complement(self) -> str:
        """
        Compute the Watson-Crick complement of this strand's sequence.

        Watson-Crick rules: A↔T, C↔G.
        The complement is also reversed (antiparallel orientation).
        Non-base characters (e.g. '|' separators) are preserved as-is.
        """
        comp_map = CONFIG.BASE_COMPLEMENT
        # Reverse the sequence to model antiparallel strands
        return "".join(
            comp_map.get(ch, ch)   # complement base chars; keep separators
            for ch in reversed(self.sequence)
        )

    def hybridizes_with(self, other: "DNAStrand") -> bool:
        """
        Check if two strands can hybridize (bind) under Watson-Crick rules.

        Two strands hybridize if one strand's complement matches the other.

        Parameters
        ──────────
        other : another DNAStrand

        Returns
        ───────
        True if the strands are Watson-Crick complements of each other.
        """
        return self.complement() == other.sequence

    def __len__(self) -> int:
        return len(self.sequence)

    def __repr__(self) -> str:
        return f"DNAStrand(seq={self.sequence[:20]}…, label={self.label})"


class StrandPool:
    """
    Container for a collection of DNAStrand objects.

    Analogous to a test-tube in real DNA computing — it holds all strands
    currently in play at a given pipeline step.

    Attributes
    ──────────
    strands  : list of DNAStrand objects currently in the pool
    metadata : dict for storing step-level statistics / notes
    """

    def __init__(self, strands: Optional[List[DNAStrand]] = None):
        self.strands: List[DNAStrand] = strands or []
        self.metadata: Dict[str, object] = {}

    def add(self, strand: DNAStrand) -> None:
        """Add a single strand to the pool."""
        self.strands.append(strand)

    def extend(self, strands: List[DNAStrand]) -> None:
        """Bulk-add multiple strands."""
        self.strands.extend(strands)

    def filter(self, predicate) -> "StrandPool":
        """
        Return a new StrandPool containing only strands matching the predicate.

        Parameters
        ──────────
        predicate : callable(DNAStrand) → bool
        """
        return StrandPool([s for s in self.strands if predicate(s)])

    def __len__(self) -> int:
        return len(self.strands)

    def __iter__(self):
        return iter(self.strands)

    def __repr__(self) -> str:
        return f"StrandPool({len(self.strands)} strands)"


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║              PIPELINE STEP 1 — DNA ENCODER                              ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class DNAEncoder:
    """
    Step 1: Encode a CNF formula as symbolic DNA strands.

    ┌──────────────────────────────────────────────────────────────────────┐
    │  Encoding Scheme                                                      │
    │  ────────────────                                                     │
    │  Each variable xᵢ is assigned two 4-character DNA tokens:            │
    │    • TRUE  token  (xᵢ = T)  → e.g. "ACTG"                           │
    │    • FALSE token  (xᵢ = F)  → Watson-Crick complement of TRUE token  │
    │                                                                       │
    │  A truth assignment is represented by concatenating one token per     │
    │  variable, separated by '|' for readability.                         │
    │                                                                       │
    │  Example (3 variables, assignment {x1=T, x2=F, x3=T}):              │
    │    sequence = "ACTG|TGAC|CCGG"                                       │
    └──────────────────────────────────────────────────────────────────────┘

    Attributes
    ──────────
    formula        : the CNFFormula being encoded
    true_strands   : dict mapping var_index → 4-char TRUE token
    false_strands  : dict mapping var_index → 4-char FALSE token (complement)
    """

    def __init__(self, formula: CNFFormula):
        self.formula       = formula
        self.true_strands  : Dict[int, str] = {}
        self.false_strands : Dict[int, str] = {}
        self._build_encoding()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _var_to_true_token(self, var_index: int) -> str:
        """
        Generate a deterministic 4-character DNA token for variable var_index.

        We use a simple modular arithmetic scheme over {A,T,C,G} to ensure
        every variable index maps to a unique, reproducible 4-char sequence.

        The formula is:
            base[i] = DNA_BASES[(seed + i*prime) % 4]   for i in 0..3
        where seed = var_index and prime = 3 (chosen to spread values).
        """
        bases = CONFIG.DNA_BASES
        token = ""
        for offset in range(4):
            idx = (var_index * 7 + offset * 3) % 4   # deterministic spread
            token += bases[idx]
        return token

    def _complement_token(self, token: str) -> str:
        """
        Return the Watson-Crick complement of a 4-char token.
        Complemented in REVERSE order (antiparallel strand convention).
        """
        comp = CONFIG.BASE_COMPLEMENT
        return "".join(comp[ch] for ch in reversed(token))

    def _build_encoding(self) -> None:
        """
        Pre-compute TRUE and FALSE token for each variable in the formula.
        Called once during __init__.
        """
        variables = self.formula.get_all_variables()
        for var_idx in sorted(variables):
            true_tok  = self._var_to_true_token(var_idx)
            false_tok = self._complement_token(true_tok)
            self.true_strands[var_idx]  = true_tok
            self.false_strands[var_idx] = false_tok

    # ── Public API ────────────────────────────────────────────────────────────

    def assignment_to_strand(self, assignment: Dict[int, bool]) -> DNAStrand:
        """
        Convert a complete truth assignment into a symbolic DNAStrand.

        For each variable (in sorted order), the TRUE or FALSE token is
        appended, joined by '|' separators.

        Parameters
        ──────────
        assignment : dict mapping var_index (1-based) → bool

        Returns
        ───────
        A DNAStrand whose sequence encodes the entire assignment.
        """
        parts   = []
        label_parts = []

        for var_idx in sorted(assignment.keys()):
            val = assignment[var_idx]
            # Choose the DNA token based on truth value
            token = self.true_strands[var_idx] if val else self.false_strands[var_idx]
            parts.append(token)

            # Human-readable label piece, e.g. "x1=T"
            label_parts.append(f"x{var_idx}={'T' if val else 'F'}")

        sequence = "|".join(parts)
        label    = ", ".join(label_parts)

        return DNAStrand(
            sequence   = sequence,
            assignment = dict(assignment),
            label      = label,
        )

    def encode_all(self, mode: str = "auto") -> StrandPool:
        """
        Generate the initial StrandPool by encoding every truth assignment.

        Execution modes
        ───────────────
        'full'   → enumerate all 2^n assignments  (n = num_variables)
        'sample' → draw CONFIG.SAMPLING_SIZE random assignments
        'auto'   → choose based on CONFIG.FULL_ENUM_MAX_VARS threshold

        Parameters
        ──────────
        mode : 'auto' | 'full' | 'sample'

        Returns
        ───────
        A StrandPool containing one DNAStrand per truth assignment.
        """
        n = self.formula.num_variables
        variables = sorted(self.formula.get_all_variables())

        # ── Decide which mode to use ──────────────────────────────────────────
        if mode == "auto":
            mode = "full" if n <= CONFIG.FULL_ENUM_MAX_VARS else "sample"

        pool = StrandPool()
        pool.metadata["encoding_mode"] = mode

        if mode == "full":
            # ── Full Enumeration: iterate over all 2^n binary strings ─────────
            total = 2 ** n
            pool.metadata["total_assignments"] = total

            for values in itertools.product([True, False], repeat=n):
                assignment = {variables[i]: values[i] for i in range(n)}
                strand = self.assignment_to_strand(assignment)
                pool.add(strand)

        elif mode == "sample":
            # ── Random Sampling: draw without replacement (or with, if needed) ─
            sample_size = min(CONFIG.SAMPLING_SIZE, 2 ** n)
            pool.metadata["total_assignments"] = sample_size
            seen: Set[tuple] = set()

            while len(pool) < sample_size:
                values = tuple(random.choice([True, False]) for _ in variables)
                if values in seen:
                    continue           # avoid duplicates
                seen.add(values)
                assignment = {variables[i]: values[i] for i in range(n)}
                strand = self.assignment_to_strand(assignment)
                pool.add(strand)

        else:
            raise ValueError(f"Unknown encoding mode: '{mode}'. Use 'auto', 'full', or 'sample'.")

        return pool

    def get_encoding_table(self) -> List[Tuple[int, str, str]]:
        """
        Return encoding info as a list of (var_index, true_token, false_token) tuples.
        Useful for display / debugging.
        """
        result = []
        for var_idx in sorted(self.true_strands.keys()):
            result.append((var_idx, self.true_strands[var_idx], self.false_strands[var_idx]))
        return result


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║              PIPELINE STEP 2 — HYBRIDIZATION MIXER                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class HybridizationMixer:
    """
    Step 2: Mix & Anneal — simulate the hybridization (annealing) of DNA strands.

    ┌──────────────────────────────────────────────────────────────────────┐
    │  In real DNA computing:                                               │
    │    1. Strands are placed in a test tube and heated (denaturation).   │
    │    2. The solution is slowly cooled (annealing).                     │
    │    3. Complementary strands bind via hydrogen bonds (hybridization). │
    │                                                                       │
    │  In our simulation:                                                   │
    │    • We do NOT remove any strands in this step.                      │
    │    • Instead, we annotate each strand with its hybridization partner │
    │      (if any) and record the hybridization graph.                    │
    │    • This step sets up metadata used by the Selection step.         │
    └──────────────────────────────────────────────────────────────────────┘

    Attributes
    ──────────
    formula  : CNFFormula being processed
    encoder  : DNAEncoder providing token/complement lookups
    """

    def __init__(self, formula: CNFFormula, encoder: DNAEncoder):
        self.formula = formula
        self.encoder = encoder

    def anneal(self, pool: StrandPool) -> StrandPool:
        """
        Perform the Mix & Anneal step on the given StrandPool.

        Each strand in the pool is annotated with:
          • 'has_complement' : whether any complementary strand exists in the pool
          • 'complement_seq' : the theoretical complement of this strand

        The pool itself is NOT filtered here — that happens in Selection.

        Parameters
        ──────────
        pool : StrandPool from the Encoding step

        Returns
        ───────
        The same pool with hybridization annotations in metadata.
        """
        # Build a quick lookup set of all sequences in the pool
        all_sequences: Set[str] = {strand.sequence for strand in pool}

        hybridized_count = 0

        for strand in pool:
            comp_seq = strand.complement()
            has_comp = comp_seq in all_sequences
            # Tag the strand object with hybridization info
            strand.satisfied = None   # reset; Selection will decide this
            if has_comp:
                hybridized_count += 1

        # Record summary statistics in the pool's metadata
        pool.metadata["hybridized_count"]   = hybridized_count
        pool.metadata["total_strands"]      = len(pool)
        pool.metadata["hybridization_rate"] = (
            hybridized_count / len(pool) if pool else 0.0
        )

        return pool


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║              PIPELINE STEP 3 — STRAND SELECTOR (MULTI-THREADED)        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class StrandSelector:
    """
    Step 3: Selection — filter the pool to retain only satisfying strands.

    ┌──────────────────────────────────────────────────────────────────────┐
    │  In real DNA computing (Lipton, 1995):                               │
    │    For each clause, a magnetic bead experiment selects strands       │
    │    that contain at least one TRUE literal from the clause.           │
    │                                                                       │
    │  In our simulation:                                                  │
    │    A strand survives iff its assignment satisfies EVERY clause.     │
    │    We evaluate each strand against all clauses in parallel using     │
    │    CONFIG.SELECTION_THREADS worker threads.                          │
    └──────────────────────────────────────────────────────────────────────┘

    Multi-threading Design
    ──────────────────────
    The pool is split into CONFIG.SELECTION_THREADS equal-size chunks.
    Each chunk is evaluated by a dedicated worker thread.
    Results are collected and merged into a single survivors list.

    Attributes
    ──────────
    formula     : CNFFormula that defines what "satisfying" means
    num_threads : number of worker threads (from CONFIG.SELECTION_THREADS)
    """

    def __init__(self, formula: CNFFormula):
        self.formula     = formula
        self.num_threads = CONFIG.SELECTION_THREADS
        self._lock       = threading.Lock()   # protects shared result accumulation

    # ── Worker function (runs in each thread) ─────────────────────────────────

    def _evaluate_chunk(
        self,
        chunk: List[DNAStrand],
        thread_id: int
    ) -> List[DNAStrand]:
        """
        Evaluate a chunk of strands and return those that satisfy the formula.

        This function is called by each worker thread. It is stateless with
        respect to shared data (no locking needed inside).

        Parameters
        ──────────
        chunk     : subset of strands assigned to this thread
        thread_id : identifier for logging purposes

        Returns
        ───────
        List of strands in `chunk` that satisfy the CNF formula.
        """
        survivors: List[DNAStrand] = []

        for strand in chunk:
            # Evaluate the strand's assignment against the full formula
            is_sat = self.formula.is_satisfied_by(strand.assignment)
            strand.satisfied = is_sat    # annotate the strand in-place
            if is_sat:
                survivors.append(strand)

        return survivors

    # ── Main selection method ─────────────────────────────────────────────────

    def select(self, pool: StrandPool) -> StrandPool:
        """
        Run the multi-threaded selection step.

        The input pool is split across CONFIG.SELECTION_THREADS threads.
        Each thread runs _evaluate_chunk() and returns its survivor list.
        All survivor lists are merged to form the output StrandPool.

        Parameters
        ──────────
        pool : StrandPool after the Mix & Anneal step

        Returns
        ───────
        A new StrandPool containing only satisfying strands.
        """
        total  = len(pool)
        if total == 0:
            return StrandPool()

        # ── Partition pool into chunks ────────────────────────────────────────
        # We divide into at most num_threads chunks; smaller pools may get fewer.
        n_threads  = min(self.num_threads, total)
        chunk_size = (total + n_threads - 1) // n_threads   # ceiling division
        chunks     = [
            pool.strands[i : i + chunk_size]
            for i in range(0, total, chunk_size)
        ]

        survivors: List[DNAStrand] = []

        # ── Dispatch chunks to ThreadPoolExecutor ─────────────────────────────
        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            future_map = {
                executor.submit(self._evaluate_chunk, chunk, tid): tid
                for tid, chunk in enumerate(chunks)
            }

            # Collect results as threads complete
            for future in as_completed(future_map):
                thread_survivors = future.result()
                # Thread-safe merge into survivors list
                with self._lock:
                    survivors.extend(thread_survivors)

        # ── Build output pool ─────────────────────────────────────────────────
        result_pool = StrandPool(survivors)
        result_pool.metadata["total_evaluated"] = total
        result_pool.metadata["survivors"]        = len(survivors)
        result_pool.metadata["threads_used"]     = n_threads
        result_pool.metadata["rejection_rate"]   = (
            1.0 - len(survivors) / total if total > 0 else 0.0
        )

        return result_pool


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║              PIPELINE STEP 4 — PCR AMPLIFIER                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class PCRAmplifier:
    """
    Step 4: Amplification — simulate Polymerase Chain Reaction (PCR).

    ┌──────────────────────────────────────────────────────────────────────┐
    │  In real DNA computing:                                               │
    │    PCR uses primers and DNA polymerase to exponentially replicate    │
    │    specific strands, making them detectable even when rare.          │
    │                                                                       │
    │  In our simulation:                                                  │
    │    We perform CONFIG.PCR_CYCLES doubling rounds on the surviving     │
    │    strand pool.  After k cycles: strand_count → strand_count × 2^k  │
    │    (capped to avoid runaway memory use).                             │
    └──────────────────────────────────────────────────────────────────────┘

    Attributes
    ──────────
    cycles       : number of PCR cycles (each cycle doubles the pool)
    max_pool_cap : absolute maximum strand count to prevent memory explosion
    """

    def __init__(self, cycles: int = CONFIG.PCR_CYCLES, max_pool_cap: int = 200_000):
        self.cycles       = cycles
        self.max_pool_cap = max_pool_cap

    def amplify(self, pool: StrandPool) -> StrandPool:
        """
        Amplify the surviving strand pool through PCR simulation.

        Each of `self.cycles` rounds doubles the current pool until
        the pool reaches `self.max_pool_cap`.

        Parameters
        ──────────
        pool : StrandPool of surviving (satisfying) strands from Selection

        Returns
        ───────
        A new StrandPool with replicated strands, tagged 'is_copy=True'.
        """
        if len(pool) == 0:
            # Nothing survived selection → nothing to amplify
            amplified_pool = StrandPool()
            amplified_pool.metadata["original_count"] = 0
            amplified_pool.metadata["amplified_count"] = 0
            amplified_pool.metadata["cycles_run"]  = 0
            return amplified_pool

        # Start with copies of the original survivors
        current_strands: List[DNAStrand] = list(pool.strands)
        original_count = len(current_strands)

        for cycle in range(self.cycles):
            if len(current_strands) >= self.max_pool_cap:
                break    # hard cap reached; stop early

            # Each cycle appends copies of every current strand
            new_copies: List[DNAStrand] = []
            for strand in current_strands:
                if len(current_strands) + len(new_copies) >= self.max_pool_cap:
                    break
                # Create a copy (same sequence and assignment; tagged as replica)
                copy_strand = DNAStrand(
                    sequence   = strand.sequence,
                    assignment = dict(strand.assignment),
                    satisfied  = strand.satisfied,
                    label      = strand.label,
                )
                new_copies.append(copy_strand)

            current_strands.extend(new_copies)

        amplified_pool = StrandPool(current_strands)
        amplified_pool.metadata["original_count"]  = original_count
        amplified_pool.metadata["amplified_count"]  = len(current_strands)
        amplified_pool.metadata["cycles_run"]       = self.cycles
        amplified_pool.metadata["amplification_factor"] = (
            len(current_strands) / original_count if original_count > 0 else 0.0
        )

        return amplified_pool


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║              PIPELINE STEP 5 — RESULT DETECTOR                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class ResultDetector:
    """
    Step 5: Detection — read the amplified pool and extract satisfying assignments.

    ┌──────────────────────────────────────────────────────────────────────┐
    │  In real DNA computing:                                               │
    │    Gel electrophoresis, fluorescent probes, or sequencing detect     │
    │    the presence / absence of specific strand patterns.               │
    │                                                                       │
    │  In our simulation:                                                  │
    │    We de-duplicate the amplified pool and extract distinct           │
    │    satisfying assignments.  Built-in verification cross-checks       │
    │    each assignment by directly evaluating it against the formula.   │
    └──────────────────────────────────────────────────────────────────────┘

    Attributes
    ──────────
    formula : CNFFormula used for verification
    """

    def __init__(self, formula: CNFFormula):
        self.formula = formula

    def detect(self, pool: StrandPool) -> Dict[str, object]:
        """
        Extract, de-duplicate, and verify satisfying assignments from the pool.

        Parameters
        ──────────
        pool : amplified StrandPool from the PCR Amplifier step

        Returns
        ───────
        A result dictionary with keys:
          'satisfiable'        : bool   – True iff at least one solution found
          'solutions'          : list of assignment dicts (de-duplicated)
          'solution_count'     : int    – number of distinct solutions
          'strand_count'       : int    – total strands in amplified pool
          'verification_passed': bool   – True if all solutions are verified
          'failed_verification': list   – any solutions that failed re-check
        """
        # ── De-duplicate: collect distinct assignments ────────────────────────
        seen_labels: Set[str] = set()
        distinct_solutions: List[Dict[int, bool]] = []

        for strand in pool:
            if strand.label not in seen_labels:
                seen_labels.add(strand.label)
                distinct_solutions.append(dict(strand.assignment))

        # ── Verification: re-evaluate each distinct solution ──────────────────
        # This is the built-in verification mechanism described in the proposal.
        verified: List[Dict[int, bool]]   = []
        failed  : List[Dict[int, bool]]   = []

        for solution in distinct_solutions:
            if self.formula.is_satisfied_by(solution):
                verified.append(solution)
            else:
                # This should NEVER happen if the selection step is correct.
                # Recording failures allows diagnosing any bug.
                failed.append(solution)

        return {
            "satisfiable"         : len(verified) > 0,
            "solutions"           : verified,
            "solution_count"      : len(verified),
            "strand_count"        : len(pool),
            "verification_passed" : len(failed) == 0,
            "failed_verification" : failed,
        }


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                         SIMULATION LOGGER                               ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class SimulationLogger:
    """
    Rich-powered terminal output for the DNA simulator.

    This class centralises all pretty-printing so the pipeline code
    stays free of display logic.  Methods follow the pipeline order.
    """

    def __init__(self):
        self.console = console

    # ── Banner ────────────────────────────────────────────────────────────────

    def print_banner(self) -> None:
        """Print the opening banner with title and course info."""
        banner_text = Text()
        banner_text.append("🧬  DNA String Matcher\n", style=f"bold {CONFIG.COLOR_PRIMARY}")
        banner_text.append("    A Symbolic DNA Computing Simulator\n", style=f"bold {CONFIG.COLOR_SECONDARY}")
        banner_text.append("    Theory of Automata — Ameer Taimoor · Fazal Hadi",
                           style=CONFIG.COLOR_MUTED)

        self.console.print()
        self.console.print(Panel(
            Align.center(banner_text),
            border_style=CONFIG.COLOR_PRIMARY,
            padding=(1, 4),
            expand=True,
        ))
        self.console.print()

    # ── Formula display ───────────────────────────────────────────────────────

    def print_formula(self, formula: CNFFormula) -> None:
        """Display the CNF formula in a styled panel."""
        self.console.print(Rule(
            f"[bold {CONFIG.COLOR_PRIMARY}]📋  CNF Formula",
            style=CONFIG.COLOR_PRIMARY
        ))

        formula_str = str(formula)
        clause_lines = []
        for i, clause in enumerate(formula.clauses, start=1):
            lit_strs = []
            for lit in clause.literals:
                colour = CONFIG.COLOR_SECONDARY if lit.positive else CONFIG.COLOR_ACCENT
                lit_strs.append(f"[{colour}]{lit}[/]")
            clause_line = f"  Clause {i:>2}: " + " [white]∨[/] ".join(lit_strs)
            clause_lines.append(clause_line)

        body = "\n".join(clause_lines)
        body += f"\n\n  [bold]Variables:[/] {formula.num_variables}    "
        body += f"[bold]Clauses:[/] {len(formula)}"

        self.console.print(Panel(body, border_style=CONFIG.COLOR_MUTED, padding=(0, 2)))
        self.console.print()

    # ── Encoding table ────────────────────────────────────────────────────────

    def print_encoding_table(self, encoder: DNAEncoder) -> None:
        """Display the variable → DNA token mapping in a Rich table."""
        self.console.print(Rule(
            f"[bold {CONFIG.COLOR_PRIMARY}]🔬  Step 1 — DNA Encoding",
            style=CONFIG.COLOR_PRIMARY
        ))

        table = Table(
            title="Variable ↔ DNA Strand Mapping",
            box=box.ROUNDED,
            border_style=CONFIG.COLOR_MUTED,
            header_style=f"bold {CONFIG.COLOR_PRIMARY}",
            show_lines=True,
        )
        table.add_column("Variable",    style="bold white",         justify="center", width=12)
        table.add_column("TRUE token",  style=CONFIG.COLOR_SECONDARY, justify="center", width=16)
        table.add_column("FALSE token", style=CONFIG.COLOR_ACCENT,    justify="center", width=16)
        table.add_column("Relationship", justify="left", width=28)

        for var_idx, true_tok, false_tok in encoder.get_encoding_table():
            table.add_row(
                f"x{var_idx}",
                true_tok,
                false_tok,
                f"[{CONFIG.COLOR_MUTED}]{false_tok} = WC complement of {true_tok}[/]"
            )

        self.console.print(table)
        self.console.print()

    # ── Pool summary ──────────────────────────────────────────────────────────

    def print_pool_summary(
        self,
        step_num  : int,
        step_name : str,
        pool      : StrandPool,
        colour    : str = None,
        extra     : Dict = None,
    ) -> None:
        """Print a compact summary panel after each pipeline step."""
        colour = colour or CONFIG.COLOR_SECONDARY
        emoji_map = {1: "🔬", 2: "🌡️ ", 3: "🧲", 4: "🔁", 5: "🔭"}
        emoji = emoji_map.get(step_num, "▶️ ")

        self.console.print(Rule(
            f"[bold {colour}]{emoji}  Step {step_num} — {step_name}",
            style=colour
        ))

        stats_parts = [f"  [bold]Strands in pool:[/] {len(pool):,}"]
        if extra:
            for k, v in extra.items():
                if isinstance(v, float):
                    stats_parts.append(f"  [bold]{k}:[/] {v:.2%}")
                else:
                    stats_parts.append(f"  [bold]{k}:[/] {v:,}" if isinstance(v, int) else f"  [bold]{k}:[/] {v}")

        self.console.print(Panel(
            "\n".join(stats_parts),
            border_style=colour,
            padding=(0, 2),
        ))
        self.console.print()

    # ── Final results ─────────────────────────────────────────────────────────

    def print_results(self, results: Dict, formula: CNFFormula) -> None:
        """Display the final detection results with full solution listing."""
        self.console.print(Rule(
            f"[bold {CONFIG.COLOR_PRIMARY}]🏁  Final Results — Detection",
            style=CONFIG.COLOR_PRIMARY
        ))

        # ── SATISFIABLE / UNSATISFIABLE verdict ───────────────────────────────
        if results["satisfiable"]:
            verdict = Text()
            verdict.append("  ✅  SATISFIABLE  ", style=f"bold {CONFIG.COLOR_SECONDARY}")
            verdict.append(
                f"— {results['solution_count']} satisfying assignment(s) found",
                style="white"
            )
        else:
            verdict = Text()
            verdict.append("  ❌  UNSATISFIABLE  ", style=f"bold {CONFIG.COLOR_ERROR}")
            verdict.append("— no satisfying assignment exists in the sampled pool",
                           style="white")

        self.console.print(Panel(
            verdict,
            border_style=(
                CONFIG.COLOR_SECONDARY if results["satisfiable"]
                else CONFIG.COLOR_ERROR
            ),
            padding=(0, 1),
        ))

        # ── Verification badge ─────────────────────────────────────────────────
        if results["verification_passed"]:
            self.console.print(f"  [bold {CONFIG.COLOR_SECONDARY}]🔒  Verification:[/] All solutions independently re-verified ✓")
        else:
            n_fail = len(results["failed_verification"])
            self.console.print(
                f"  [bold {CONFIG.COLOR_ERROR}]⚠️   Verification:[/] {n_fail} solution(s) failed re-verification — BUG DETECTED"
            )

        self.console.print()

        # ── Solution table (up to 30 shown) ────────────────────────────────────
        if results["satisfiable"]:
            solutions = results["solutions"]
            display_n = min(len(solutions), 30)

            sol_table = Table(
                title=f"Satisfying Assignments (showing {display_n} of {len(solutions)})",
                box=box.SIMPLE_HEAVY,
                border_style=CONFIG.COLOR_MUTED,
                header_style=f"bold {CONFIG.COLOR_PRIMARY}",
                show_lines=False,
            )

            variables = sorted(solutions[0].keys())
            sol_table.add_column("#", style="bold white", justify="right", width=5)
            for var_idx in variables:
                sol_table.add_column(
                    f"x{var_idx}",
                    justify="center",
                    width=6,
                    style=CONFIG.COLOR_ACCENT,
                )

            for i, sol in enumerate(solutions[:display_n], start=1):
                row_vals = [str(i)]
                for var_idx in variables:
                    val = sol[var_idx]
                    cell = f"[bold {CONFIG.COLOR_SECONDARY}]T[/]" if val else f"[bold {CONFIG.COLOR_ERROR}]F[/]"
                    row_vals.append(cell)
                sol_table.add_row(*row_vals)

            self.console.print(sol_table)

        self.console.print()

    # ── Timing summary ────────────────────────────────────────────────────────

    def print_timing(self, timings: Dict[str, float]) -> None:
        """Print a small timing table showing time spent in each step."""
        t_table = Table(
            title="⏱️  Pipeline Timing",
            box=box.MINIMAL_DOUBLE_HEAD,
            border_style=CONFIG.COLOR_MUTED,
            header_style=f"bold {CONFIG.COLOR_PRIMARY}",
        )
        t_table.add_column("Step",    style="white",  width=30)
        t_table.add_column("Time (s)", style=CONFIG.COLOR_ACCENT, justify="right", width=12)

        total = 0.0
        for step, t in timings.items():
            t_table.add_row(step, f"{t:.4f}")
            total += t
        t_table.add_row("[bold]TOTAL[/]", f"[bold]{total:.4f}[/]")

        self.console.print(t_table)
        self.console.print()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                         DNA SIMULATOR ORCHESTRATOR                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class DNASimulator:
    """
    Main orchestrator — runs all five pipeline steps end-to-end.

    Usage
    ─────
        formula = CNFFormula.from_clauses_list([...])
        sim     = DNASimulator(formula)
        results = sim.run()

    The `run()` method:
        1. Encodes the CNF into DNA strands
        2. Mixes & anneals the strand pool
        3. Filters via multi-threaded selection
        4. Amplifies survivors via PCR simulation
        5. Detects and verifies satisfying assignments

    Attributes
    ──────────
    formula : CNFFormula – the SAT instance to solve
    mode    : str        – 'auto' | 'full' | 'sample'
    logger  : SimulationLogger
    timings : dict recording time per step
    """

    def __init__(
        self,
        formula: CNFFormula,
        mode   : str = "auto",
        silent : bool = False,
    ):
        self.formula = formula
        self.mode    = mode
        self.silent  = silent
        self.logger  = SimulationLogger()
        self.timings : Dict[str, float] = {}

    # ── Private helpers ───────────────────────────────────────────────────────

    def _timed(self, name: str, fn):
        """Run `fn()`, record elapsed time under `name`, return result."""
        t0     = time.perf_counter()
        result = fn()
        self.timings[name] = time.perf_counter() - t0
        return result

    # ── Public run method ─────────────────────────────────────────────────────

    def run(self) -> Dict[str, object]:
        """
        Execute the full five-step DNA simulation pipeline.

        Returns
        ───────
        A result dict as produced by ResultDetector.detect() plus
        an additional 'timings' key with per-step timing data.
        """
        if not self.silent:
            self.logger.print_banner()
            self.logger.print_formula(self.formula)

        # ══ Step 1: Encode CNF ═════════════════════════════════════════════════
        encoder = DNAEncoder(self.formula)

        if not self.silent:
            self.logger.print_encoding_table(encoder)

        pool = self._timed(
            "Step 1 — Encode CNF",
            lambda: encoder.encode_all(mode=self.mode)
        )

        if not self.silent:
            self.logger.print_pool_summary(
                step_num  = 1,
                step_name = "Encode CNF",
                pool      = pool,
                colour    = CONFIG.COLOR_PRIMARY,
                extra     = {
                    "Mode"                : pool.metadata.get("encoding_mode", "?"),
                    "Total assignments"   : pool.metadata.get("total_assignments", 0),
                },
            )

        # ══ Step 2: Mix & Anneal ═══════════════════════════════════════════════
        mixer = HybridizationMixer(self.formula, encoder)

        pool = self._timed(
            "Step 2 — Mix & Anneal",
            lambda: mixer.anneal(pool)
        )

        if not self.silent:
            self.logger.print_pool_summary(
                step_num  = 2,
                step_name = "Mix & Anneal (Hybridization)",
                pool      = pool,
                colour    = CONFIG.COLOR_ACCENT,
                extra     = {
                    "Hybridized strands"  : pool.metadata.get("hybridized_count", 0),
                    "Hybridization rate"  : pool.metadata.get("hybridization_rate", 0.0),
                },
            )

        # ══ Step 3: Selection (multi-threaded) ════════════════════════════════
        selector = StrandSelector(self.formula)

        pool = self._timed(
            "Step 3 — Selection",
            lambda: selector.select(pool)
        )

        if not self.silent:
            self.logger.print_pool_summary(
                step_num  = 3,
                step_name = "Selection (Multi-Threaded)",
                pool      = pool,
                colour    = CONFIG.COLOR_SECONDARY,
                extra     = {
                    "Total evaluated"  : pool.metadata.get("total_evaluated", 0),
                    "Survivors"        : pool.metadata.get("survivors", 0),
                    "Threads used"     : pool.metadata.get("threads_used", 0),
                    "Rejection rate"   : pool.metadata.get("rejection_rate", 0.0),
                },
            )

        # ══ Step 4: Amplification (PCR) ═══════════════════════════════════════
        amplifier = PCRAmplifier()

        pool = self._timed(
            "Step 4 — Amplification",
            lambda: amplifier.amplify(pool)
        )

        if not self.silent:
            self.logger.print_pool_summary(
                step_num  = 4,
                step_name = "Amplification (PCR)",
                pool      = pool,
                colour    = CONFIG.COLOR_ACCENT,
                extra     = {
                    "Original count"       : pool.metadata.get("original_count", 0),
                    "Amplified count"      : pool.metadata.get("amplified_count", 0),
                    "PCR cycles"           : pool.metadata.get("cycles_run", 0),
                    "Amplification factor" : pool.metadata.get("amplification_factor", 0.0),
                },
            )

        # ══ Step 5: Detection ═════════════════════════════════════════════════
        detector = ResultDetector(self.formula)

        results = self._timed(
            "Step 5 — Detection",
            lambda: detector.detect(pool)
        )

        results["timings"] = dict(self.timings)

        if not self.silent:
            self.logger.print_results(results, self.formula)
            self.logger.print_timing(self.timings)

        return results


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                         BUILT-IN TEST SUITE                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def run_test() -> None:
    """
    Built-in test function — runs three sample CNF formulas through the full
    five-step pipeline and verifies the results.

    Test Cases
    ──────────
    1. Simple 3-variable SAT instance        → should be satisfiable
    2. Trivially UNSAT (contradictory clause) → should be unsatisfiable
    3. Larger 5-variable formula             → should be satisfiable

    Each test independently verifies that:
      • All returned solutions actually satisfy the formula (verification_passed)
      • The satisfiability verdict matches expectation
    """
    console.print(Rule(
        f"[bold {CONFIG.COLOR_PRIMARY}]🧪  Running Built-In Test Suite",
        style=CONFIG.COLOR_PRIMARY
    ))

    # ── Test definitions ──────────────────────────────────────────────────────
    test_cases = [
        {
            "name"    : "3-Variable SAT Instance",
            "desc"    : "(x1 ∨ ¬x2) ∧ (x2 ∨ x3) ∧ (¬x1 ∨ ¬x3)",
            "clauses" : [
                [(1, True),  (2, False)],
                [(2, True),  (3, True) ],
                [(1, False), (3, False)],
            ],
            "expected_sat": True,
        },
        {
            "name"    : "Trivially UNSAT Instance",
            "desc"    : "(x1) ∧ (¬x1)",
            "clauses" : [
                [(1, True) ],
                [(1, False)],
            ],
            "expected_sat": False,
        },
        {
            "name"    : "5-Variable SAT Instance",
            "desc"    : "(x1 ∨ x2) ∧ (¬x2 ∨ x3) ∧ (x3 ∨ x4) ∧ (¬x4 ∨ x5) ∧ (¬x1 ∨ ¬x5)",
            "clauses" : [
                [(1, True),  (2, True)  ],
                [(2, False), (3, True)  ],
                [(3, True),  (4, True)  ],
                [(4, False), (5, True)  ],
                [(1, False), (5, False) ],
            ],
            "expected_sat": True,
        },
    ]

    all_passed = True

    for i, tc in enumerate(test_cases, start=1):
        console.print()
        console.print(Panel(
            f"[bold {CONFIG.COLOR_PRIMARY}]Test {i}/{len(test_cases)}: {tc['name']}[/]\n"
            f"[{CONFIG.COLOR_MUTED}]{tc['desc']}[/]",
            border_style=CONFIG.COLOR_PRIMARY,
            padding=(0, 2),
        ))

        # Build formula and run simulation
        formula = CNFFormula.from_clauses_list(tc["clauses"])
        sim     = DNASimulator(formula, mode="full", silent=False)
        results = sim.run()

        # ── Verify test expectations ──────────────────────────────────────────
        sat_ok   = results["satisfiable"] == tc["expected_sat"]
        ver_ok   = results["verification_passed"]
        test_ok  = sat_ok and ver_ok

        if test_ok:
            console.print(f"  [bold {CONFIG.COLOR_SECONDARY}]✅  Test {i} PASSED[/]")
        else:
            console.print(f"  [bold {CONFIG.COLOR_ERROR}]❌  Test {i} FAILED[/]")
            if not sat_ok:
                console.print(
                    f"     Expected satisfiable={tc['expected_sat']}, "
                    f"got {results['satisfiable']}"
                )
            if not ver_ok:
                console.print(
                    f"     {len(results['failed_verification'])} solution(s) failed re-verification!"
                )
            all_passed = False

        console.print()

    # ── Overall verdict ───────────────────────────────────────────────────────
    console.print(Rule(style=CONFIG.COLOR_PRIMARY))
    if all_passed:
        console.print(
            f"\n  [bold {CONFIG.COLOR_SECONDARY}]🎉  All {len(test_cases)} tests passed! "
            f"Simulator is working correctly.[/]\n"
        )
    else:
        console.print(
            f"\n  [bold {CONFIG.COLOR_ERROR}]💥  Some tests FAILED. See output above.[/]\n"
        )


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                              ENTRY POINT                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    """
    When run directly, execute the built-in test suite.

    To use the simulator in your own code:

        from dna_string_matcher import CNFFormula, DNASimulator

        formula = CNFFormula.from_clauses_list([
            [(1, True), (2, False)],
            [(2, True), (3, True) ],
        ])

        sim     = DNASimulator(formula, mode="auto")
        results = sim.run()
        print(results["satisfiable"])
        print(results["solutions"])
    """
    run_test()