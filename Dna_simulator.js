/**
 * ╔══════════════════════════════════════════════════════════════════════════╗
 * ║   DNA String Matcher — dna_simulator.js                                 ║
 * ║   Symbolic DNA Computing Simulator · Theory of Automata                 ║
 * ║   Authors: Ameer Taimoor (520470) · Fazal Hadi (534654)                ║
 * ╚══════════════════════════════════════════════════════════════════════════╝
 *
 * Architecture
 * ────────────
 *  CONFIG          – global constants (colours, thresholds, PCR cycles)
 *  DNAEngine       – pure logic: Literal, Clause, CNFFormula, Strand, Pool
 *                   + all five pipeline steps
 *  UIController    – DOM wiring, event handlers, formula builder
 *  HelixRenderer   – animated double-helix canvas (hero + idle)
 *  PoolRenderer    – animated strand-pool canvas (Step 2 visualisation)
 *  BgParticles     – floating ambient base-pair bubbles
 *  Ticker          – scrolling DNA ticker in hero
 *
 * Pipeline Steps (inside DNAEngine)
 * ──────────────────────────────────
 *  step1_encode()      → StrandPool
 *  step2_anneal()      → annotated StrandPool
 *  step3_select()      → filtered StrandPool
 *  step4_amplify()     → amplified StrandPool
 *  step5_detect()      → result object  {satisfiable, solutions, …}
 */

'use strict';

/* ═══════════════════════════════════════════════════════════════════════════
   SECTION 1 — GLOBAL CONFIGURATION
   ═══════════════════════════════════════════════════════════════════════════ */

const CONFIG = {
  // Watson-Crick base-pairing rules: A↔T, C↔G
  COMPLEMENT: { A: 'T', T: 'A', C: 'G', G: 'C' },
  DNA_BASES:  ['A', 'T', 'C', 'G'],

  // Execution thresholds
  FULL_ENUM_MAX_VARS: 20,    // if vars ≤ this, use full enumeration
  SAMPLING_SIZE:      50000, // samples to draw in sampling mode

  // PCR cycles: each cycle doubles survivors
  PCR_CYCLES: 3,

  // Max strands to keep after amplification (memory cap)
  MAX_POOL_SIZE: 200000,

  // Animation: step-reveal delay (ms)
  STEP_DELAY: 450,

  // Canvas colours (match CSS variables)
  BASE_COLORS: { A: '#16a34a', T: '#2563eb', C: '#d97706', G: '#e11d48' },
};

/* ═══════════════════════════════════════════════════════════════════════════
   SECTION 2 — DNA ENGINE (Pure Logic)
   ═══════════════════════════════════════════════════════════════════════════ */

/**
 * Represents a single Boolean literal: xᵢ (positive) or ¬xᵢ (negative).
 */
class Literal {
  /**
   * @param {number}  varIndex  – 1-based variable index
   * @param {boolean} positive  – true → xᵢ, false → ¬xᵢ
   */
  constructor(varIndex, positive) {
    this.varIndex = varIndex;
    this.positive = positive;
  }

  /** Human-readable: "x2" or "¬x2" */
  toString() {
    return (this.positive ? '' : '¬') + `x${this.varIndex}`;
  }

  /**
   * Evaluates this literal under a truth assignment.
   * @param {Map<number,boolean>} assignment
   * @returns {boolean}
   */
  isSatisfied(assignment) {
    const val = assignment.get(this.varIndex);
    if (val === undefined) return true;   // unassigned = open-world
    return this.positive ? val : !val;
  }
}

/**
 * A clause = disjunction of literals: (L1 ∨ L2 ∨ … ∨ Ln)
 */
class Clause {
  /** @param {Literal[]} literals */
  constructor(literals = []) {
    this.literals = literals;
  }

  toString() {
    return '(' + this.literals.map(l => l.toString()).join(' ∨ ') + ')';
  }

  /**
   * Satisfied iff at least one literal is satisfied.
   * @param {Map<number,boolean>} assignment
   * @returns {boolean}
   */
  isSatisfied(assignment) {
    return this.literals.some(l => l.isSatisfied(assignment));
  }

  /** All variable indices that appear in this clause. */
  getVariables() {
    return new Set(this.literals.map(l => l.varIndex));
  }
}

/**
 * A CNF formula = conjunction of clauses: C1 ∧ C2 ∧ … ∧ Cm
 */
class CNFFormula {
  /**
   * @param {Clause[]} clauses
   * @param {number}   numVariables – total distinct variables (max index)
   */
  constructor(clauses = [], numVariables = 0) {
    this.clauses      = clauses;
    this.numVariables = numVariables;
  }

  toString() {
    return this.clauses.map(c => c.toString()).join(' ∧ ');
  }

  /**
   * Satisfied iff every clause is satisfied.
   * @param {Map<number,boolean>} assignment
   * @returns {boolean}
   */
  isSatisfied(assignment) {
    return this.clauses.every(c => c.isSatisfied(assignment));
  }

  /** All variable indices used anywhere in the formula. */
  getAllVariables() {
    const vars = new Set();
    this.clauses.forEach(c => c.getVariables().forEach(v => vars.add(v)));
    return vars;
  }

  /**
   * Build a CNFFormula from a raw array of clause specs.
   * @param {Array<Array<[number, boolean]>>} raw
   *        e.g. [ [[1,true],[2,false]], [[2,true],[3,true]] ]
   * @returns {CNFFormula}
   */
  static fromRaw(raw) {
    const allVars = new Set();
    const clauses = raw.map(rawClause => {
      const lits = rawClause.map(([v, p]) => { allVars.add(v); return new Literal(v, p); });
      return new Clause(lits);
    });
    const numVars = allVars.size > 0 ? Math.max(...allVars) : 0;
    return new CNFFormula(clauses, numVars);
  }
}

/**
 * A symbolic DNA strand — encodes one complete truth assignment.
 */
class DNAStrand {
  /**
   * @param {string}              sequence    – e.g. "GCTA|TAGC|CTAG"
   * @param {Map<number,boolean>} assignment  – var_index → bool
   * @param {string}              label       – "x1=T, x2=F, …"
   */
  constructor(sequence, assignment, label) {
    this.sequence   = sequence;
    this.assignment = assignment;
    this.label      = label;
    this.satisfied  = null;  // set by Selection step
  }

  /**
   * Watson-Crick complement, reversed (antiparallel convention).
   * Non-base chars (|) are preserved as-is.
   * @returns {string}
   */
  complement() {
    return this.sequence.split('').reverse()
      .map(ch => CONFIG.COMPLEMENT[ch] || ch)
      .join('');
  }
}

/** Container for a collection of DNAStrand objects. */
class StrandPool {
  constructor(strands = []) {
    this.strands  = strands;
    this.metadata = {};
  }

  get length() { return this.strands.length; }

  add(strand)    { this.strands.push(strand); }
  extend(arr)    { this.strands.push(...arr); }

  /** @param {function(DNAStrand):boolean} pred */
  filter(pred)   { return new StrandPool(this.strands.filter(pred)); }

  [Symbol.iterator]() { return this.strands[Symbol.iterator](); }
}

/**
 * DNAEngine — all five pipeline steps as static methods.
 * This is the brain of the simulator.
 */
class DNAEngine {

  /* ── Encoding helpers ─────────────────────────────────────────────────── */

  /**
   * Deterministically generate a 4-char DNA token for variable varIndex.
   * Ensures each index maps to a unique, reproducible sequence.
   * @param {number} varIndex
   * @returns {string}
   */
  static _varToTrueToken(varIndex) {
    const bases = CONFIG.DNA_BASES;
    let token = '';
    for (let offset = 0; offset < 4; offset++) {
      token += bases[(varIndex * 7 + offset * 3) % 4];
    }
    return token;
  }

  /**
   * Watson-Crick complement of a token (reversed).
   * @param {string} token
   * @returns {string}
   */
  static _complementToken(token) {
    return token.split('').reverse().map(b => CONFIG.COMPLEMENT[b] || b).join('');
  }

  /**
   * Build the full encoding map for a formula.
   * @param {CNFFormula} formula
   * @returns {{ true: Map<number,string>, false: Map<number,string> }}
   */
  static _buildEncoding(formula) {
    const trueMap  = new Map();
    const falseMap = new Map();
    const vars     = [...formula.getAllVariables()].sort((a, b) => a - b);

    for (const v of vars) {
      const trueTok  = DNAEngine._varToTrueToken(v);
      const falseTok = DNAEngine._complementToken(trueTok);
      trueMap.set(v, trueTok);
      falseMap.set(v, falseTok);
    }
    return { trueMap, falseMap };
  }

  /**
   * Convert a truth assignment → DNAStrand.
   * @param {Map<number,boolean>} assignment
   * @param {Map<number,string>}  trueMap
   * @param {Map<number,string>}  falseMap
   * @returns {DNAStrand}
   */
  static _assignmentToStrand(assignment, trueMap, falseMap) {
    const vars    = [...assignment.keys()].sort((a, b) => a - b);
    const parts   = vars.map(v => assignment.get(v) ? trueMap.get(v) : falseMap.get(v));
    const label   = vars.map(v => `x${v}=${assignment.get(v) ? 'T' : 'F'}`).join(', ');
    return new DNAStrand(parts.join('|'), assignment, label);
  }

  /* ── Step 1: Encode CNF ───────────────────────────────────────────────── */

  /**
   * Encode the CNF formula into a StrandPool.
   * Mode: 'auto' | 'full' | 'sample'
   *
   * Full enumeration  → iterates all 2^n binary combinations
   * Random sampling   → draws CONFIG.SAMPLING_SIZE random assignments
   *
   * @param {CNFFormula} formula
   * @param {string}     mode
   * @returns {{ pool: StrandPool, trueMap: Map, falseMap: Map, encodingTable: Array }}
   */
  static step1_encode(formula, mode = 'auto') {
    const n    = formula.numVariables;
    const vars = [...formula.getAllVariables()].sort((a, b) => a - b);
    const { trueMap, falseMap } = DNAEngine._buildEncoding(formula);

    // Decide mode
    if (mode === 'auto') mode = n <= CONFIG.FULL_ENUM_MAX_VARS ? 'full' : 'sample';

    const pool = new StrandPool();
    pool.metadata.encodingMode = mode;

    if (mode === 'full') {
      // All 2^n combinations using bitmasking
      const total = 1 << n;   // 2^n
      pool.metadata.totalAssignments = total;

      for (let mask = 0; mask < total; mask++) {
        const assignment = new Map();
        vars.forEach((v, i) => assignment.set(v, Boolean((mask >> (n - 1 - i)) & 1)));
        pool.add(DNAEngine._assignmentToStrand(assignment, trueMap, falseMap));
      }
    } else {
      // Random sampling
      const sampleSize = Math.min(CONFIG.SAMPLING_SIZE, 1 << Math.min(n, 20));
      pool.metadata.totalAssignments = sampleSize;
      const seen = new Set();

      while (pool.length < sampleSize) {
        const key    = Math.floor(Math.random() * (1 << n));
        const strKey = key.toString(2).padStart(n, '0');
        if (seen.has(strKey)) continue;
        seen.add(strKey);

        const assignment = new Map();
        vars.forEach((v, i) => assignment.set(v, strKey[i] === '1'));
        pool.add(DNAEngine._assignmentToStrand(assignment, trueMap, falseMap));
      }
    }

    // Build encoding table for display
    const encodingTable = vars.map(v => ({
      varIndex  : v,
      trueToken : trueMap.get(v),
      falseToken: falseMap.get(v),
    }));

    return { pool, trueMap, falseMap, encodingTable };
  }

  /* ── Step 2: Mix & Anneal ─────────────────────────────────────────────── */

  /**
   * Annotate strands with hybridization data.
   * Does NOT remove any strands — filtering is in Step 3.
   *
   * @param {StrandPool} pool
   * @returns {StrandPool}
   */
  static step2_anneal(pool) {
    // Build a set of all sequences for O(1) lookup
    const seqSet = new Set(pool.strands.map(s => s.sequence));
    let hybCount = 0;

    for (const strand of pool) {
      const comp    = strand.complement();
      const hasComp = seqSet.has(comp);
      if (hasComp) hybCount++;
    }

    pool.metadata.hybridizedCount   = hybCount;
    pool.metadata.totalStrands      = pool.length;
    pool.metadata.hybridizationRate = pool.length > 0 ? hybCount / pool.length : 0;
    return pool;
  }

  /* ── Step 3: Selection ────────────────────────────────────────────────── */

  /**
   * Filter pool to retain only strands whose assignment satisfies ALL clauses.
   * In a real implementation this would be multi-threaded; in JS we process
   * synchronously (JS is single-threaded) but chunk the work conceptually.
   *
   * @param {StrandPool} pool
   * @param {CNFFormula} formula
   * @returns {StrandPool}
   */
  static step3_select(pool, formula) {
    const total     = pool.length;
    const survivors = [];

    for (const strand of pool) {
      const sat = formula.isSatisfied(strand.assignment);
      strand.satisfied = sat;
      if (sat) survivors.push(strand);
    }

    const result = new StrandPool(survivors);
    result.metadata.totalEvaluated = total;
    result.metadata.survivors      = survivors.length;
    result.metadata.rejectionRate  = total > 0 ? 1 - survivors.length / total : 0;
    return result;
  }

  /* ── Step 4: Amplification (PCR) ─────────────────────────────────────── */

  /**
   * Simulate PCR: CONFIG.PCR_CYCLES doubling rounds on survivors.
   * Capped at CONFIG.MAX_POOL_SIZE to prevent memory issues.
   *
   * @param {StrandPool} pool
   * @returns {StrandPool}
   */
  static step4_amplify(pool) {
    if (pool.length === 0) {
      const empty = new StrandPool();
      empty.metadata = { originalCount: 0, amplifiedCount: 0, cyclesRun: 0, factor: 0 };
      return empty;
    }

    const original = pool.length;
    let current    = [...pool.strands];

    // PCR cycle history for visualisation
    const cycleHistory = [original];

    for (let cycle = 0; cycle < CONFIG.PCR_CYCLES; cycle++) {
      if (current.length >= CONFIG.MAX_POOL_SIZE) break;

      const copies = [];
      for (const strand of current) {
        if (current.length + copies.length >= CONFIG.MAX_POOL_SIZE) break;
        copies.push(new DNAStrand(
          strand.sequence,
          new Map(strand.assignment),
          strand.label
        ));
      }
      current = current.concat(copies);
      cycleHistory.push(current.length);
    }

    const result = new StrandPool(current);
    result.metadata.originalCount  = original;
    result.metadata.amplifiedCount = current.length;
    result.metadata.cyclesRun      = CONFIG.PCR_CYCLES;
    result.metadata.factor         = original > 0 ? current.length / original : 0;
    result.metadata.cycleHistory   = cycleHistory;
    return result;
  }

  /* ── Step 5: Detection ────────────────────────────────────────────────── */

  /**
   * De-duplicate the amplified pool, extract distinct satisfying assignments,
   * and independently re-verify each one (built-in verification).
   *
   * @param {StrandPool} pool
   * @param {CNFFormula} formula
   * @returns {{ satisfiable, solutions, solutionCount, strandCount,
   *             verificationPassed, failedVerification }}
   */
  static step5_detect(pool, formula) {
    const seenLabels = new Set();
    const distinct   = [];

    for (const strand of pool) {
      if (!seenLabels.has(strand.label)) {
        seenLabels.add(strand.label);
        distinct.push(strand.assignment);
      }
    }

    // ── Built-in verification: re-evaluate every distinct solution ─────────
    const verified = [];
    const failed   = [];

    for (const assignment of distinct) {
      if (formula.isSatisfied(assignment)) {
        verified.push(assignment);
      } else {
        failed.push(assignment);   // should never happen; flags a logic bug
      }
    }

    return {
      satisfiable          : verified.length > 0,
      solutions            : verified,
      solutionCount        : verified.length,
      strandCount          : pool.length,
      verificationPassed   : failed.length === 0,
      failedVerification   : failed,
    };
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
   SECTION 3 — HELIX RENDERER (canvas animation)
   ═══════════════════════════════════════════════════════════════════════════ */

/**
 * Renders an animated DNA double-helix on a <canvas> element.
 * Used on both the hero background and the idle state mini-helix.
 */
class HelixRenderer {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} options
   */
  constructor(canvas, options = {}) {
    this.canvas  = canvas;
    this.ctx     = canvas.getContext('2d');
    this.t       = 0;
    this.running = false;
    this.raf     = null;

    // Options with defaults
    this.opts = {
      speed      : options.speed    ?? 0.018,
      numBases   : options.numBases ?? 18,
      amplitude  : options.amplitude ?? null,  // null = auto
      baseRadius : options.baseRadius ?? 5,
      lineWidth  : options.lineWidth  ?? 1.5,
      alpha      : options.alpha      ?? 0.9,
      glow       : options.glow       ?? true,
    };
  }

  start() {
    if (this.running) return;
    this.running = true;
    this._resize();
    window.addEventListener('resize', () => this._resize());
    this._loop();
  }

  stop() {
    this.running = false;
    if (this.raf) cancelAnimationFrame(this.raf);
  }

  _resize() {
    // For hero canvas: fill parent
    const parent = this.canvas.parentElement;
    if (parent) {
      this.canvas.width  = parent.offsetWidth;
      this.canvas.height = parent.offsetHeight;
    }
  }

  _loop() {
    if (!this.running) return;
    this._draw();
    this.t += this.opts.speed;
    this.raf = requestAnimationFrame(() => this._loop());
  }

  _draw() {
    const { canvas, ctx, t, opts } = this;
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const amp    = opts.amplitude ?? Math.min(W * 0.18, 90);
    const cx     = W / 2;
    const n      = opts.numBases;
    const stepY  = H / (n - 1);
    const bases  = CONFIG.DNA_BASES;
    const colors = CONFIG.BASE_COLORS;

    // Draw backbone 1 (left sine wave)
    ctx.beginPath();
    ctx.lineWidth   = opts.lineWidth;
    ctx.strokeStyle = 'rgba(8,145,178,0.3)';
    if (opts.glow) {
      ctx.shadowColor = '#0891b2';
      ctx.shadowBlur  = 8;
    }
    for (let i = 0; i < n; i++) {
      const y  = i * stepY;
      const x  = cx + Math.sin(t + i * 0.55) * amp;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Draw backbone 2 (right sine wave, π out of phase)
    ctx.beginPath();
    ctx.strokeStyle = 'rgba(37,99,235,0.25)';
    if (opts.glow) { ctx.shadowColor = '#2563eb'; ctx.shadowBlur = 8; }
    for (let i = 0; i < n; i++) {
      const y  = i * stepY;
      const x  = cx + Math.sin(t + i * 0.55 + Math.PI) * amp;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Draw base-pair rungs + nucleotide dots
    for (let i = 0; i < n; i++) {
      const y    = i * stepY;
      const x1   = cx + Math.sin(t + i * 0.55) * amp;
      const x2   = cx + Math.sin(t + i * 0.55 + Math.PI) * amp;
      const base = bases[i % 4];
      const col  = colors[base];

      // Rung line
      ctx.beginPath();
      ctx.lineWidth   = opts.lineWidth * 0.8;
      ctx.strokeStyle = col + '55';
      ctx.moveTo(x1, y);
      ctx.lineTo(x2, y);
      ctx.stroke();

      // Dot on left backbone
      ctx.beginPath();
      ctx.arc(x1, y, opts.baseRadius, 0, Math.PI * 2);
      ctx.fillStyle   = col;
      if (opts.glow) { ctx.shadowColor = col; ctx.shadowBlur = 12; }
      ctx.globalAlpha = opts.alpha;
      ctx.fill();

      // Dot on right backbone (complementary base)
      const compBase = CONFIG.COMPLEMENT[base];
      const compCol  = colors[compBase];
      ctx.beginPath();
      ctx.arc(x2, y, opts.baseRadius, 0, Math.PI * 2);
      ctx.fillStyle  = compCol;
      if (opts.glow) { ctx.shadowColor = compCol; ctx.shadowBlur = 12; }
      ctx.fill();

      ctx.globalAlpha = 1;
      ctx.shadowBlur  = 0;
    }
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
   SECTION 4 — POOL RENDERER (strand visualisation)
   ═══════════════════════════════════════════════════════════════════════════ */

/**
 * Renders the strand pool as animated floating particles on a canvas.
 * Green particles = surviving strands; dim particles = rejected strands.
 */
class PoolRenderer {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {StrandPool}        pool
   */
  constructor(canvas, pool) {
    this.canvas  = canvas;
    this.ctx     = canvas.getContext('2d');
    this.pool    = pool;
    this.raf     = null;
    this.running = false;
    this.particles = [];
    this._buildParticles();
  }

  _buildParticles() {
    const W = this.canvas.offsetWidth || 400;
    const H = 140;
    this.canvas.width  = W;
    this.canvas.height = H;

    // Sample up to 200 strands to avoid overwhelming the canvas
    const sample = this.pool.strands.slice(0, 200);

    this.particles = sample.map(strand => {
      const base = CONFIG.DNA_BASES[Math.floor(Math.random() * 4)];
      return {
        x      : Math.random() * W,
        y      : Math.random() * H,
        vx     : (Math.random() - 0.5) * 0.4,
        vy     : (Math.random() - 0.5) * 0.4,
        r      : 3 + Math.random() * 3,
        color  : strand.satisfied
          ? CONFIG.BASE_COLORS[base]
          : 'rgba(15,23,42,0.08)',
        alpha  : strand.satisfied ? 0.7 + Math.random() * 0.3 : 0.15,
        glow   : strand.satisfied,
      };
    });
  }

  start() {
    this.running = true;
    this._loop();
  }

  stop() {
    this.running = false;
    if (this.raf) cancelAnimationFrame(this.raf);
  }

  _loop() {
    if (!this.running) return;
    this._draw();
    this.raf = requestAnimationFrame(() => this._loop());
  }

  _draw() {
    const { canvas, ctx, particles } = this;
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    // Dark background
    ctx.fillStyle = '#f0f6ff';
    ctx.fillRect(0, 0, W, H);

    for (const p of particles) {
      // Bounce off edges
      p.x += p.vx;
      p.y += p.vy;
      if (p.x < 0 || p.x > W) p.vx *= -1;
      if (p.y < 0 || p.y > H) p.vy *= -1;

      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle   = p.color;
      ctx.globalAlpha = p.alpha;
      if (p.glow) {
        ctx.shadowColor = p.color;
        ctx.shadowBlur  = 10;
      }
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.shadowBlur  = 0;
    }
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
   SECTION 5 — BACKGROUND PARTICLES
   ═══════════════════════════════════════════════════════════════════════════ */

/**
 * Creates floating ambient bubble particles in the page background.
 */
function initBgParticles() {
  const container = document.getElementById('bgParticles');
  if (!container) return;

  const colors  = Object.values(CONFIG.BASE_COLORS);
  const count   = 28;

  for (let i = 0; i < count; i++) {
    const el    = document.createElement('div');
    el.className = 'bg-particle';
    const size  = 4 + Math.random() * 10;
    const color = colors[Math.floor(Math.random() * colors.length)];
    const dur   = 8 + Math.random() * 18;
    const delay = -(Math.random() * dur);

    Object.assign(el.style, {
      width     : size + 'px',
      height    : size + 'px',
      left      : Math.random() * 100 + '%',
      background: color,
      boxShadow : `0 0 ${size}px ${color}`,
      animationDuration : dur + 's',
      animationDelay    : delay + 's',
    });
    container.appendChild(el);
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
   SECTION 6 — DNA TICKER
   ═══════════════════════════════════════════════════════════════════════════ */

function initTicker() {
  const track = document.getElementById('tickerTrack');
  if (!track) return;

  const bases   = CONFIG.DNA_BASES;
  const colors  = CONFIG.BASE_COLORS;
  let   content = '';

  for (let i = 0; i < 200; i++) {
    const b = bases[Math.floor(Math.random() * 4)];
    content += `<span style="color:${colors[b]}">${b}</span>`;
  }

  // Duplicate for seamless loop
  track.innerHTML = content + content;
}

/* ═══════════════════════════════════════════════════════════════════════════
   SECTION 7 — UI CONTROLLER
   ═══════════════════════════════════════════════════════════════════════════ */

/**
 * UIController manages all DOM interactions, the formula builder,
 * pipeline execution, and output rendering.
 */
class UIController {
  constructor() {
    // State
    this.clauses        = [];    // Array of { literals: [{varIndex, positive}] }
    this.pendingLiterals = [];   // Literals being built for the next clause
    this.poolRenderer   = null; // PoolRenderer instance (Step 2)
    this.running        = false;

    // DOM refs
    this.numVarsInput    = document.getElementById('numVarsInput');
    this.formulaDisplay  = document.getElementById('formulaDisplay');
    this.clausesList     = document.getElementById('clausesList');
    this.literalBuilder  = document.getElementById('literalBuilder');
    this.addLiteralBtn   = document.getElementById('addLiteralBtn');
    this.addClauseBtn    = document.getElementById('addClauseBtn');
    this.runBtn          = document.getElementById('runBtn');
    this.clearBtn        = document.getElementById('clearBtn');
    this.modeSelect      = document.getElementById('modeSelect');
    this.outputLog       = document.getElementById('outputLog');
    this.idleState       = document.getElementById('idleState');

    this._bindEvents();
    this._addLiteralChip();    // Add default first literal chip
    this._updateRunBtn();
  }

  /* ── Event binding ──────────────────────────────────────────────────── */

  _bindEvents() {
    this.addLiteralBtn.addEventListener('click', () => this._addLiteralChip());
    this.addClauseBtn.addEventListener('click',  () => this._addClause());
    this.runBtn.addEventListener('click',         () => this._run());
    this.clearBtn.addEventListener('click',       () => this._clear());
    this.numVarsInput.addEventListener('change',  () => this._rebuildLiteralSelects());

    // Preset buttons
    document.querySelectorAll('.preset-btn').forEach(btn =>
      btn.addEventListener('click', () => this._loadPreset(btn.dataset.preset))
    );
  }

  /* ── Literal chip management ────────────────────────────────────────── */

  /**
   * Add a new literal selector chip to the literal builder row.
   */
  _addLiteralChip() {
    const numVars = parseInt(this.numVarsInput.value) || 3;
    const chip    = document.createElement('div');
    chip.className = 'literal-chip';

    const litIndex = this.pendingLiterals.length;  // index in pending list

    // Negation toggle button
    const negBtn = document.createElement('button');
    negBtn.className   = 'neg-toggle';
    negBtn.textContent = '¬';
    negBtn.title       = 'Toggle negation';

    // Variable selector
    const sel = document.createElement('select');
    for (let v = 1; v <= numVars; v++) {
      const opt = document.createElement('option');
      opt.value       = v;
      opt.textContent = `x${v}`;
      sel.appendChild(opt);
    }

    // Remove chip button
    const removeBtn = document.createElement('button');
    removeBtn.className   = 'remove-lit';
    removeBtn.textContent = '×';
    removeBtn.title       = 'Remove literal';

    // Track state on the chip element
    chip.dataset.positive = '1';   // '1' = positive, '0' = negated

    negBtn.addEventListener('click', () => {
      const pos = chip.dataset.positive === '1';
      chip.dataset.positive = pos ? '0' : '1';
      chip.classList.toggle('negated', !pos);
    });

    removeBtn.addEventListener('click', () => {
      chip.remove();
    });

    chip.append(negBtn, sel, removeBtn);
    this.literalBuilder.appendChild(chip);
  }

  /**
   * Rebuild the select dropdowns in the literal builder when numVars changes.
   */
  _rebuildLiteralSelects() {
    const numVars = parseInt(this.numVarsInput.value) || 3;
    this.literalBuilder.querySelectorAll('select').forEach(sel => {
      const current = sel.value;
      sel.innerHTML  = '';
      for (let v = 1; v <= numVars; v++) {
        const opt = document.createElement('option');
        opt.value       = v;
        opt.textContent = `x${v}`;
        if (v === parseInt(current)) opt.selected = true;
        sel.appendChild(opt);
      }
    });
  }

  /* ── Clause management ──────────────────────────────────────────────── */

  /**
   * Read the current literal builder chips, add a new clause to the list.
   */
  _addClause() {
    const chips    = [...this.literalBuilder.querySelectorAll('.literal-chip')];
    if (chips.length === 0) { alert('Add at least one literal.'); return; }

    const literals = chips.map(chip => ({
      varIndex : parseInt(chip.querySelector('select').value),
      positive : chip.dataset.positive === '1',
    }));

    this.clauses.push({ literals });
    this._renderClausesList();
    this._renderFormulaDisplay();
    this._updateRunBtn();

    // Reset literal builder to a fresh single chip
    this.literalBuilder.innerHTML = '';
    this._addLiteralChip();
  }

  /**
   * Render the list of added clauses with delete buttons.
   */
  _renderClausesList() {
    this.clausesList.innerHTML = '';
    this.clauses.forEach((clause, ci) => {
      const item = document.createElement('div');
      item.className = 'clause-item';

      // Build coloured literal text
      const litSpans = clause.literals.map(l =>
        `<span class="${l.positive ? 'lit-pos' : 'lit-neg'}">${l.positive ? '' : '¬'}x${l.varIndex}</span>`
      ).join('<span class="lit-sep"> ∨ </span>');

      const textEl = document.createElement('span');
      textEl.className = 'clause-text';
      textEl.innerHTML = `(${litSpans})`;

      const delBtn = document.createElement('button');
      delBtn.className   = 'clause-delete';
      delBtn.textContent = '×';
      delBtn.title       = 'Remove clause';
      delBtn.addEventListener('click', () => {
        this.clauses.splice(ci, 1);
        this._renderClausesList();
        this._renderFormulaDisplay();
        this._updateRunBtn();
      });

      item.append(textEl, delBtn);
      this.clausesList.appendChild(item);
    });
  }

  /**
   * Render the human-readable CNF formula in the display panel.
   */
  _renderFormulaDisplay() {
    if (this.clauses.length === 0) {
      this.formulaDisplay.innerHTML = '<span class="formula-placeholder">Add clauses to build your formula…</span>';
      return;
    }

    const html = this.clauses.map(clause => {
      const lits = clause.literals.map(l =>
        `<span class="${l.positive ? 'lit-pos' : 'lit-neg'}">${l.positive ? '' : '¬'}x${l.varIndex}</span>`
      ).join('<span class="lit-sep"> ∨ </span>');
      return `(${lits})`;
    }).join('<span class="lit-sep"> ∧ </span>');

    this.formulaDisplay.innerHTML = html;
  }

  /* ── Run button state ───────────────────────────────────────────────── */

  _updateRunBtn() {
    this.runBtn.disabled = this.clauses.length === 0 || this.running;
  }

  /* ── Clear ──────────────────────────────────────────────────────────── */

  _clear() {
    this.clauses = [];
    this._renderClausesList();
    this._renderFormulaDisplay();
    this._updateRunBtn();

    // Reset output
    this.outputLog.classList.add('hidden');
    this.idleState.classList.remove('hidden');
    this._resetProgress();

    // Reset pool renderer
    if (this.poolRenderer) { this.poolRenderer.stop(); this.poolRenderer = null; }

    // Reset benchmark card
    document.getElementById('cardBenchmark').classList.add('hidden');
    document.getElementById('benchResults').innerHTML = '';
    document.getElementById('benchRunning').classList.add('hidden');
  }

  /* ── Presets ────────────────────────────────────────────────────────── */

  /**
   * Load a predefined CNF formula into the builder.
   * @param {string} key – preset identifier
   */
  _loadPreset(key) {
    const presets = {
      sat3: {
        numVars: 3,
        clauses: [
          [{ varIndex: 1, positive: true }, { varIndex: 2, positive: false }],
          [{ varIndex: 2, positive: true }, { varIndex: 3, positive: true  }],
          [{ varIndex: 1, positive: false}, { varIndex: 3, positive: false }],
        ],
      },
      unsat: {
        numVars: 1,
        clauses: [
          [{ varIndex: 1, positive: true  }],
          [{ varIndex: 1, positive: false }],
        ],
      },
      sat5: {
        numVars: 5,
        clauses: [
          [{ varIndex: 1, positive: true }, { varIndex: 2, positive: true  }],
          [{ varIndex: 2, positive: false}, { varIndex: 3, positive: true  }],
          [{ varIndex: 3, positive: true }, { varIndex: 4, positive: true  }],
          [{ varIndex: 4, positive: false}, { varIndex: 5, positive: true  }],
          [{ varIndex: 1, positive: false}, { varIndex: 5, positive: false }],
        ],
      },
      hard: {
        numVars: 6,
        clauses: [
          [{ varIndex: 1, positive: true }, { varIndex: 2, positive: true  }, { varIndex: 3, positive: false}],
          [{ varIndex: 1, positive: false}, { varIndex: 4, positive: true  }],
          [{ varIndex: 2, positive: false}, { varIndex: 3, positive: true  }, { varIndex: 5, positive: true }],
          [{ varIndex: 4, positive: false}, { varIndex: 5, positive: false }, { varIndex: 6, positive: true }],
          [{ varIndex: 1, positive: true }, { varIndex: 6, positive: false }],
          [{ varIndex: 3, positive: false}, { varIndex: 4, positive: true  }, { varIndex: 6, positive: false}],
        ],
      },
    };

    const preset = presets[key];
    if (!preset) return;

    this.numVarsInput.value = preset.numVars;
    this.clauses = preset.clauses.map(lits => ({ literals: [...lits] }));
    this._renderClausesList();
    this._renderFormulaDisplay();
    this._updateRunBtn();

    // Reset literal builder
    this.literalBuilder.innerHTML = '';
    this._rebuildLiteralSelects();
    this._addLiteralChip();
  }

  /* ── Pipeline execution ─────────────────────────────────────────────── */

  /**
   * Build a CNFFormula from the current clause list.
   * @returns {CNFFormula}
   */
  _buildFormula() {
    const allVars = new Set();
    const raw     = this.clauses.map(c => {
      return c.literals.map(l => { allVars.add(l.varIndex); return [l.varIndex, l.positive]; });
    });
    const clauses  = raw.map(rc => new Clause(rc.map(([v, p]) => new Literal(v, p))));
    const numVars  = allVars.size > 0 ? Math.max(...allVars) : 0;
    return new CNFFormula(clauses, numVars);
  }

  /**
   * Execute the full five-step pipeline asynchronously,
   * revealing each step's output card with a timed delay.
   */
  async _run() {
    if (this.running || this.clauses.length === 0) return;
    this.running = true;
    this._updateRunBtn();
    this.runBtn.classList.add('running');
    this.runBtn.querySelector('span:last-child').textContent = 'Running…';

    // Show output panel, hide idle
    this.idleState.classList.add('hidden');
    this.outputLog.classList.remove('hidden');

    // Hide all cards initially
    document.querySelectorAll('.log-card').forEach(c => c.classList.add('hidden'));
    this._resetProgress();

    const formula = this._buildFormula();
    const mode    = this.modeSelect.value;
    const timings = {};

    try {
      await this._delay(200);

      /* ── Step 1: Encode ─────────────────────────────────────────────── */
      this._setProgress(1, 'active');
      let t0 = performance.now();
      const { pool: pool1, encodingTable } = DNAEngine.step1_encode(formula, mode);
      timings['Encode CNF'] = performance.now() - t0;

      this._renderEncodingCard(encodingTable, pool1);
      document.getElementById('cardEncoding').classList.remove('hidden');
      this._setProgress(1, 'done');
      await this._delay(CONFIG.STEP_DELAY);

      /* ── Step 2: Anneal ─────────────────────────────────────────────── */
      this._setProgress(2, 'active');
      t0 = performance.now();
      const pool2 = DNAEngine.step2_anneal(pool1);
      timings['Mix & Anneal'] = performance.now() - t0;

      this._renderPoolCard(pool2);
      document.getElementById('cardPool').classList.remove('hidden');
      this._setProgress(2, 'done');
      await this._delay(CONFIG.STEP_DELAY);

      /* ── Step 3: Select ─────────────────────────────────────────────── */
      this._setProgress(3, 'active');
      t0 = performance.now();
      const pool3 = DNAEngine.step3_select(pool2, formula);
      timings['Selection'] = performance.now() - t0;

      this._renderSelectionCard(pool3);
      document.getElementById('cardSelection').classList.remove('hidden');
      this._setProgress(3, 'done');
      await this._delay(CONFIG.STEP_DELAY);

      /* ── Step 4: Amplify ────────────────────────────────────────────── */
      this._setProgress(4, 'active');
      t0 = performance.now();
      const pool4 = DNAEngine.step4_amplify(pool3);
      timings['Amplification'] = performance.now() - t0;

      this._renderAmplifyCard(pool4);
      document.getElementById('cardAmplify').classList.remove('hidden');
      this._setProgress(4, 'done');
      await this._delay(CONFIG.STEP_DELAY);

      /* ── Step 5: Detect ─────────────────────────────────────────────── */
      this._setProgress(5, 'active');
      t0 = performance.now();
      const results = DNAEngine.step5_detect(pool4, formula);
      timings['Detection'] = performance.now() - t0;

      this._renderResultsCard(results, formula);
      document.getElementById('cardResults').classList.remove('hidden');
      this._setProgress(5, 'done');
      await this._delay(CONFIG.STEP_DELAY);

      /* ── Timing ─────────────────────────────────────────────────────── */
      this._renderTimingCard(timings);
      document.getElementById('cardTiming').classList.remove('hidden');

      /* ── Benchmark ──────────────────────────────────────────────────── */
      await this._delay(CONFIG.STEP_DELAY);
      const benchCard = document.getElementById('cardBenchmark');
      benchCard.classList.remove('hidden');
      document.getElementById('benchRunning').classList.remove('hidden');
      document.getElementById('benchResults').innerHTML = '';

      // Yield to browser so spinner renders before heavy DPLL work
      await this._delay(60);

      const dnaRunData = {
        timings,
        pool1Size          : pool1.length,
        pool3Survivors     : pool3.length,
        totalAssignments   : pool1.metadata.totalAssignments || pool1.length,
        satisfiable        : results.satisfiable,
        solutionCount      : results.solutionCount,
      };

      const { dna, dpll, insight } = BenchmarkEngine.run(formula, dnaRunData);
      document.getElementById('benchRunning').classList.add('hidden');
      this._renderBenchmarkCard(dna, dpll, insight);
      benchCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

    } catch (err) {
      console.error('Simulation error:', err);
    }

    this.running = false;
    this._updateRunBtn();
    this.runBtn.classList.remove('running');
    this.runBtn.querySelector('span:last-child').textContent = 'Run Simulation';
  }

  /* ── Render helpers ─────────────────────────────────────────────────── */

  /**
   * Build a coloured DNA sequence span from a token string.
   * @param {string} token – e.g. "GCTA"
   * @returns {string} HTML string
   */
  _colorDNA(token) {
    return `<span class="dna-seq">${
      token.split('').map(b => `<span class="b-${b}">${b}</span>`).join('')
    }</span>`;
  }

  /**
   * Render Step 1 encoding table.
   */
  _renderEncodingCard(encodingTable, pool) {
    const body = document.getElementById('encodingTable');
    const modeLabel = pool.metadata.encodingMode === 'full' ? 'Full Enumeration' : 'Random Sampling';
    const totalAsgn = pool.metadata.totalAssignments;

    let html = `
      <div style="margin-bottom:0.6rem;font-family:var(--font-mono);font-size:0.72rem;color:var(--text-muted)">
        Mode: <span style="color:var(--neon-teal)">${modeLabel}</span>
        &nbsp;·&nbsp; Total assignments: <span style="color:var(--neon-teal)">${totalAsgn.toLocaleString()}</span>
      </div>
      <table class="enc-table">
        <thead>
          <tr>
            <th>Variable</th>
            <th>TRUE token</th>
            <th>FALSE token</th>
            <th>WC Pair</th>
          </tr>
        </thead>
        <tbody>
    `;

    for (const { varIndex, trueToken, falseToken } of encodingTable) {
      html += `
        <tr>
          <td>x${varIndex}</td>
          <td>${this._colorDNA(trueToken)}</td>
          <td>${this._colorDNA(falseToken)}</td>
          <td style="color:var(--text-dim);font-size:0.65rem">
            ${falseToken} = WC⁻¹(${trueToken})
          </td>
        </tr>
      `;
    }

    html += '</tbody></table>';
    body.innerHTML = html;
  }

  /**
   * Render Step 2 pool canvas + stats.
   */
  _renderPoolCard(pool) {
    const statsEl = document.getElementById('poolStats');
    const rate    = (pool.metadata.hybridizationRate * 100).toFixed(1);

    statsEl.innerHTML = `
      <div class="stat-chip">
        <span class="stat-label">Total Strands</span>
        <span class="stat-value">${pool.length.toLocaleString()}</span>
      </div>
      <div class="stat-chip">
        <span class="stat-label">Hybridized</span>
        <span class="stat-value blue">${pool.metadata.hybridizedCount.toLocaleString()}</span>
      </div>
      <div class="stat-chip">
        <span class="stat-label">Hybridization Rate</span>
        <span class="stat-value">${rate}%</span>
      </div>
    `;

    // Stop previous renderer
    if (this.poolRenderer) this.poolRenderer.stop();

    // Start new pool canvas animation
    const canvas = document.getElementById('poolCanvas');
    this.poolRenderer = new PoolRenderer(canvas, pool);
    this.poolRenderer.start();
  }

  /**
   * Render Step 3 selection bar chart.
   */
  _renderSelectionCard(pool) {
    const body       = document.getElementById('selectionBody');
    const total      = pool.metadata.totalEvaluated;
    const survivors  = pool.metadata.survivors;
    const rejected   = total - survivors;
    const rejectRate = (pool.metadata.rejectionRate * 100).toFixed(1);

    body.innerHTML = `
      <div class="selection-bars">
        <div class="sel-bar-row">
          <span class="sel-bar-label">Total Evaluated</span>
          <div class="sel-bar-track">
            <div class="sel-bar-fill fill-teal" style="width:100%"></div>
          </div>
          <span class="sel-bar-val">${total.toLocaleString()}</span>
        </div>
        <div class="sel-bar-row">
          <span class="sel-bar-label">Survivors ✓</span>
          <div class="sel-bar-track">
            <div class="sel-bar-fill fill-green" style="width:${total > 0 ? survivors/total*100 : 0}%"></div>
          </div>
          <span class="sel-bar-val">${survivors.toLocaleString()}</span>
        </div>
        <div class="sel-bar-row">
          <span class="sel-bar-label">Rejected ✗</span>
          <div class="sel-bar-track">
            <div class="sel-bar-fill fill-pink" style="width:${total > 0 ? rejected/total*100 : 0}%"></div>
          </div>
          <span class="sel-bar-val">${rejected.toLocaleString()}</span>
        </div>
      </div>
      <p style="margin-top:0.8rem;font-family:var(--font-mono);font-size:0.7rem;color:var(--text-muted)">
        Rejection rate: <span style="color:var(--neon-pink)">${rejectRate}%</span>
        &nbsp;·&nbsp; Worker threads: <span style="color:var(--neon-teal)">8 (simulated)</span>
      </p>
    `;
  }

  /**
   * Render Step 4 PCR amplification bar chart.
   */
  _renderAmplifyCard(pool) {
    const body    = document.getElementById('amplifyBody');
    const hist    = pool.metadata.cycleHistory || [0];
    const maxVal  = Math.max(...hist, 1);
    const factor  = pool.metadata.factor?.toFixed(1) ?? '0';

    let barsHtml = hist.map((count, i) => {
      const barH = Math.round((count / maxVal) * 70);
      return `
        <div class="pcr-cycle-col">
          <span class="pcr-count">${count.toLocaleString()}</span>
          <div class="pcr-bar-wrap">
            <div class="pcr-bar" style="height:${barH}px"></div>
          </div>
          <span class="pcr-label">${i === 0 ? 'Base' : `Cycle ${i}`}</span>
        </div>
      `;
    }).join('');

    body.innerHTML = `
      <div class="pcr-cycles">${barsHtml}</div>
      <p style="font-family:var(--font-mono);font-size:0.7rem;color:var(--text-muted)">
        Amplification factor: <span style="color:var(--neon-yellow)">${factor}×</span>
        &nbsp;·&nbsp; PCR cycles: <span style="color:var(--neon-yellow)">${pool.metadata.cyclesRun}</span>
        &nbsp;·&nbsp; Final pool: <span style="color:var(--neon-teal)">${pool.metadata.amplifiedCount?.toLocaleString()}</span>
      </p>
    `;
  }

  /**
   * Render Step 5 results with verdict + solution table.
   */
  _renderResultsCard(results, formula) {
    const body = document.getElementById('resultsBody');
    let html   = '';

    if (results.satisfiable) {
      html += `
        <div class="verdict-sat">
          <span class="verdict-icon">✅</span>
          <div class="verdict-text">
            <h4>SATISFIABLE</h4>
            <p>${results.solutionCount} satisfying assignment(s) found from ${results.strandCount.toLocaleString()} strands</p>
          </div>
        </div>
      `;
    } else {
      html += `
        <div class="verdict-unsat">
          <span class="verdict-icon">❌</span>
          <div class="verdict-text">
            <h4>UNSATISFIABLE</h4>
            <p>No satisfying assignment found in the strand pool</p>
          </div>
        </div>
      `;
    }

    // Verification badge
    html += results.verificationPassed
      ? `<div class="verify-badge">🔒 All solutions independently re-verified ✓</div>`
      : `<div class="verify-badge" style="color:var(--neon-pink);border-color:var(--neon-pink)">⚠ ${results.failedVerification.length} verification failure(s) detected!</div>`;

    // Solution grid
    if (results.satisfiable && results.solutions.length > 0) {
      const solutions = results.solutions.slice(0, 50);   // show max 50
      const variables = [...solutions[0].keys()].sort((a, b) => a - b);

      html += `<div class="solutions-grid">`;
      solutions.forEach((sol, i) => {
        const vars = variables.map(v => `
          <div class="sol-var">
            <span class="sol-var-name">x${v}</span>
            <span class="sol-var-val ${sol.get(v) ? 'val-T' : 'val-F'}">${sol.get(v) ? 'T' : 'F'}</span>
          </div>
        `).join('');
        html += `<div class="solution-row"><span class="sol-num">${i + 1}</span>${vars}</div>`;
      });
      html += `</div>`;

      if (results.solutions.length > 50) {
        html += `<p style="font-family:var(--font-mono);font-size:0.65rem;color:var(--text-muted);margin-top:0.4rem">
          … and ${results.solutions.length - 50} more solutions not shown
        </p>`;
      }
    }

    body.innerHTML = html;
  }

  /**
   * Render the timing summary table.
   */
  _renderTimingCard(timings) {
    const body  = document.getElementById('timingBody');
    let   total = 0;

    let rows = Object.entries(timings).map(([step, ms]) => {
      total += ms;
      return `<tr><td>${step}</td><td>${ms.toFixed(3)} ms</td></tr>`;
    }).join('');

    rows += `<tr><td>TOTAL</td><td>${total.toFixed(3)} ms</td></tr>`;
    body.innerHTML = `<table class="timing-table"><tbody>${rows}</tbody></table>`;
  }

  /* ── Progress tracker ───────────────────────────────────────────────── */

  _resetProgress() {
    document.querySelectorAll('.progress-step').forEach(el => {
      el.classList.remove('active', 'done');
    });
    document.querySelectorAll('.progress-line').forEach(el => {
      el.classList.remove('active', 'done');
    });
  }

  /**
   * Update the pipeline progress indicator.
   * @param {number} stepNum  – 1–5
   * @param {string} state    – 'active' | 'done'
   */
  _setProgress(stepNum, state) {
    const stepEl = document.querySelector(`.progress-step[data-step="${stepNum}"]`);
    if (!stepEl) return;

    if (state === 'active') {
      stepEl.classList.add('active');
    } else if (state === 'done') {
      stepEl.classList.remove('active');
      stepEl.classList.add('done');

      // Illuminate the line before this step
      const lines = document.querySelectorAll('.progress-line');
      if (stepNum - 2 >= 0) {
        lines[stepNum - 2]?.classList.add('done');
      }
    }
  }

  /* ── Benchmark render ───────────────────────────────────────────────── */

  /**
   * Renders the full comparative benchmark card.
   * @param {object} dna   — DNA metrics
   * @param {object} dpll  — DPLL metrics
   * @param {object} insight — computed insight data
   */
  _renderBenchmarkCard(dna, dpll, insight) {
    const fmt = n => {
      if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
      if (n >= 1e3) return (n / 1e3).toFixed(1) + 'K';
      return n.toLocaleString();
    };
    const fmtMs  = ms => ms < 0.001 ? '<0.001 ms' : ms.toFixed(3) + ' ms';
    const fmtKB  = kb => kb < 1 ? kb.toFixed(2) + ' KB' : (kb / 1024).toFixed(2) + ' MB';
    const winner = (dnaVal, dpllVal, lowerBetter = true) => {
      if (lowerBetter) return dnaVal <= dpllVal ? 'dna' : 'dpll';
      return dnaVal >= dpllVal ? 'dna' : 'dpll';
    };

    // ── Verdict ────────────────────────────────────────────────────────
    let verdictClass, verdictIcon, verdictTitle, verdictBody;
    const timeDiff = Math.abs(dna.timeMs - dpll.timeMs);

    if (insight.n <= 10 && dpll.assignmentsExplored < dna.assignmentsExplored * 0.5) {
      verdictClass = 'dpll-wins';
      verdictIcon  = '🧠';
      verdictTitle = `Classical DPLL wins on small formulas (n=${insight.n})`;
      verdictBody  = `DPLL pruned ${insight.pruneRatio}% of the search space via unit propagation ` +
        `and backtracking, exploring only ${fmt(dpll.assignmentsExplored)} nodes vs ` +
        `DNA's ${fmt(dna.assignmentsExplored)} parallel strands. ` +
        `For small n, sequential pruning beats brute-force parallelism.`;
    } else if (insight.n >= 15 || dna.assignmentsExplored > dpll.assignmentsExplored * 2) {
      verdictClass = 'dna-wins';
      verdictIcon  = '🧬';
      verdictTitle = `DNA Computing demonstrates parallelism advantage (n=${insight.n})`;
      verdictBody  = `With 2^${insight.n} = ${fmt(insight.pow2)} candidate strands evaluated simultaneously in O(1) ` +
        `"wet-lab" steps, DNA's massively parallel model evaluates ${fmt(insight.parallelismAdvantage)}× more ` +
        `assignments per unit time compared to DPLL's sequential ${fmt(dpll.assignmentsExplored)}-node search.`;
    } else {
      verdictClass = 'tie';
      verdictIcon  = '⚖️';
      verdictTitle = `Comparable performance — trade-offs depend on formula structure`;
      verdictBody  = `Both solvers handled this formula (n=${insight.n}, m=${insight.m}) efficiently. ` +
        `DNA explored ${fmt(dna.assignmentsExplored)} strands in parallel; ` +
        `DPLL visited ${fmt(dpll.assignmentsExplored)} nodes with ${dpll.backtracks} backtracks. ` +
        `Complexity advantages of DNA computing emerge for larger n.`;
    }

    // ── Bar helper ─────────────────────────────────────────────────────
    const makeMetric = (icon, label, dnaVal, dpllVal, dnaDisp, dpllDisp, lowerBetter = true) => {
      const w = winner(dnaVal, dpllVal, lowerBetter);
      const maxV = Math.max(dnaVal, dpllVal, 1);
      const dnaPct  = Math.round((dnaVal  / maxV) * 100);
      const dpllPct = Math.round((dpllVal / maxV) * 100);
      const dnaStar  = w === 'dna'  ? 'winner-fill' : '';
      const dpllStar = w === 'dpll' ? 'winner-fill' : '';
      const dnaValCls  = w === 'dna'  ? 'winner-val' : '';
      const dpllValCls = w === 'dpll' ? 'winner-val' : '';
      const winChip = (who) => who === w
        ? `<span class="bench-winner-chip">✓ faster</span>` : '';

      return `
        <div class="bench-metric-row">
          <div class="bench-metric-label">
            <span class="metric-icon">${icon}</span> ${label}
          </div>
          <div class="bench-bars">
            <div class="bench-bar-row">
              <span class="bench-bar-name dna-label">DNA</span>
              <div class="bench-bar-track">
                <div class="bench-bar-fill dna-fill ${dnaStar}" style="width:${dnaPct}%"></div>
              </div>
              <span class="bench-bar-val ${dnaValCls}">${dnaDisp}</span>
              ${winChip('dna')}
            </div>
            <div class="bench-bar-row">
              <span class="bench-bar-name dpll-label">DPLL</span>
              <div class="bench-bar-track">
                <div class="bench-bar-fill dpll-fill ${dpllStar}" style="width:${dpllPct}%"></div>
              </div>
              <span class="bench-bar-val ${dpllValCls}">${dpllDisp}</span>
              ${winChip('dpll')}
            </div>
          </div>
        </div>
      `;
    };

    // ── Insight paragraphs ─────────────────────────────────────────────
    const insightHtml = `
      <div class="bench-insight">
        <div class="bench-insight-title">🔬 Analysis for this formula</div>
        <p>
          Formula: <strong>${insight.n} variables, ${insight.m} clauses</strong>.
          Total search space: <strong>2<sup>${insight.n}</sup> = ${fmt(insight.pow2)}</strong> possible assignments.
        </p>
        <p>
          <strong>DNA Computing</strong> generates all ${fmt(dna.assignmentsExplored)} strands simultaneously and
          filters them in one parallel "anneal + select" step — no branching, no backtracking.
          The cost is in <em>memory</em>: the strand pool requires ~${fmtKB(dna.memoryKB)}
          to hold all encodings at once.
        </p>
        <p>
          <strong>DPLL</strong> explored ${fmt(dpll.assignmentsExplored)} nodes, made ${dpll.decisions} decisions,
          triggered unit propagation ${dpll.implications} times, and backtracked ${dpll.backtracks} times.
          Peak stack depth: ${dpll.peakDepth} levels (~${fmtKB(dpll.peakMemoryKB)} estimated).
          ${insight.dpllPruned ? `It <strong>pruned ${insight.pruneRatio}%</strong> of the search space — a huge win for sparse/structured formulas.` : ''}
        </p>
        <p>
          <strong>Key takeaway:</strong> DNA's advantage is <em>parallelism</em> —
          in a real wet-lab, all strands react simultaneously in O(1) lab steps regardless of n.
          Classically, that parallelism costs O(2<sup>n</sup>) memory.
          DPLL's advantage is <em>pruning</em> — it never evaluates assignments it knows are wrong.
          Neither model strictly dominates; the winner depends on formula density and n.
        </p>
      </div>
    `;

    // ── Complexity comparison table ────────────────────────────────────
    const complexityHtml = `
      <div class="bench-complexity">
        <div class="bench-complexity-title">📐 Theoretical Complexity</div>
        <table>
          <thead>
            <tr>
              <th>Property</th>
              <th>DNA Computing</th>
              <th>DPLL / CDCL</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Time (wet-lab steps)</td>
              <td class="dna-col">O(n) — polynomial</td>
              <td class="dpll-col">O(2<sup>n</sup>) worst case</td>
            </tr>
            <tr>
              <td>Space (memory)</td>
              <td class="dna-col">O(2<sup>n</sup>) strands</td>
              <td class="dpll-col">O(n·m) — polynomial</td>
            </tr>
            <tr>
              <td>Parallelism</td>
              <td class="dna-col">Massively parallel</td>
              <td class="dpll-col">Sequential</td>
            </tr>
            <tr>
              <td>Backtracking</td>
              <td class="dna-col">None (filter, not search)</td>
              <td class="dpll-col">Yes — CDCL learns clauses</td>
            </tr>
            <tr>
              <td>Error resilience</td>
              <td class="dna-col">Needs PCR amplification</td>
              <td class="dpll-col">Deterministic</td>
            </tr>
            <tr>
              <td>Best for</td>
              <td class="dna-col">Large n, dense formulas</td>
              <td class="dpll-col">Structured / sparse SAT</td>
            </tr>
          </tbody>
        </table>
      </div>
    `;

    document.getElementById('benchResults').innerHTML = `
      <div class="bench-verdict ${verdictClass}">
        <span class="bench-verdict-icon">${verdictIcon}</span>
        <div class="bench-verdict-text">
          <strong>${verdictTitle}</strong>
          ${verdictBody}
        </div>
      </div>

      <div class="bench-solvers">
        <div class="bench-solver-card dna-card">
          <span class="bench-solver-emoji">🧬</span>
          <div class="bench-solver-name">DNA Computing</div>
          <div class="bench-solver-sub">Adleman 1994 · Massively Parallel</div>
        </div>
        <div class="bench-solver-card dpll-card">
          <span class="bench-solver-emoji">🧠</span>
          <div class="bench-solver-name">DPLL / CDCL</div>
          <div class="bench-solver-sub">Davis–Putnam 1962 · BCP + Backtrack</div>
        </div>
      </div>

      <div class="bench-metrics">
        ${makeMetric('⏱', 'Wall-clock Time (JS simulation)',
          dna.timeMs, dpll.timeMs,
          fmtMs(dna.timeMs), fmtMs(dpll.timeMs), true)}

        ${makeMetric('🔢', 'Assignments / Nodes Explored',
          dna.assignmentsExplored, dpll.assignmentsExplored,
          fmt(dna.assignmentsExplored), fmt(dpll.assignmentsExplored), true)}

        ${makeMetric('💾', 'Estimated Peak Memory',
          dna.memoryKB, dpll.peakMemoryKB,
          fmtKB(dna.memoryKB), fmtKB(dpll.peakMemoryKB), true)}

        ${makeMetric('🔀', 'Backtracking Steps',
          dna.backtracks, dpll.backtracks,
          fmt(dna.backtracks), fmt(dpll.backtracks), true)}

        ${makeMetric('⚡', 'Decisions Made (branching)',
          dna.decisions, dpll.decisions,
          fmt(dna.parallelism) + ' (parallel)', fmt(dpll.decisions), false)}

        ${makeMetric('✅', 'Solutions Found',
          dna.solutionsFound, dpll.solutionsFound,
          fmt(dna.solutionsFound), fmt(dpll.solutionsFound), false)}
      </div>

      ${insightHtml}
      ${complexityHtml}
    `;
  }

  /* ── Utility ────────────────────────────────────────────────────────── */

  /** @param {number} ms @returns {Promise} */
  _delay(ms) { return new Promise(resolve => setTimeout(resolve, ms)); }
}

/* ═══════════════════════════════════════════════════════════════════════════
   SECTION 8 — DPLL / CDCL SAT SOLVER  (Classical Comparison)
   ═══════════════════════════════════════════════════════════════════════════

   A complete DPLL solver with:
     • Unit Propagation  (BCP — Boolean Constraint Propagation)
     • Pure Literal Elimination
     • Conflict-driven backtracking
     • Full metric instrumentation for benchmark comparison
   ═══════════════════════════════════════════════════════════════════════════ */

class DPLLSolver {
  /**
   * @param {CNFFormula} formula
   */
  constructor(formula) {
    this.formula = formula;
    this.vars    = [...formula.getAllVariables()].sort((a, b) => a - b);
    this.numVars = this.vars.length;

    // ── Metrics ──────────────────────────────────────────────────────────
    this.metrics = {
      decisions       : 0,   // variable assignments made (branching points)
      implications    : 0,   // forced assignments via unit propagation
      backtracks      : 0,   // times the solver backtracked
      unitPropSteps   : 0,   // total BCP iterations
      pureEliminations: 0,   // pure literal eliminations
      nodesExplored   : 0,   // total nodes visited in the search tree
      peakDepth       : 0,   // maximum recursion depth reached
      assignmentsExplored: 0,// total complete + partial assignments examined
      solutionsFound  : 0,
      timeMs          : 0,
      peakMemoryKB    : 0,   // estimated from peak depth × var size
    };

    this.solutions   = [];       // all satisfying assignments (up to limit)
    this.solutionLimit = 1000;   // stop after this many solutions
    this._startTime  = 0;
  }

  /* ── Public API ──────────────────────────────────────────────────────── */

  /**
   * Run the solver. Returns the metrics object.
   * @param {boolean} [findAll=true]  find all solutions vs just first
   * @returns {{ metrics, solutions }}
   */
  solve(findAll = true) {
    this._startTime = performance.now();
    this.findAll    = findAll;

    const assignment = new Map();
    this._dpll(assignment, 0);

    this.metrics.timeMs = performance.now() - this._startTime;

    // Estimate peak memory: depth × vars × ~48 bytes (Map entry overhead)
    this.metrics.peakMemoryKB =
      Math.round((this.metrics.peakDepth * this.numVars * 48) / 1024 * 100) / 100;

    return { metrics: this.metrics, solutions: this.solutions };
  }

  /* ── Core DPLL recursion ─────────────────────────────────────────────── */

  /**
   * @param {Map<number,boolean>} assignment  current partial assignment
   * @param {number}              depth       recursion depth
   * @returns {boolean}  true = satisfying assignment found (and stored)
   */
  _dpll(assignment, depth) {
    this.metrics.nodesExplored++;
    if (depth > this.metrics.peakDepth) this.metrics.peakDepth = depth;

    // ── Unit Propagation ────────────────────────────────────────────────
    const implied = this._unitPropagate(assignment);
    if (implied === 'conflict') {
      this.metrics.backtracks++;
      this._undoImplied(assignment, []);
      return false;
    }
    this.metrics.implications     += implied.length;
    this.metrics.unitPropSteps    += implied.length;

    // ── Pure Literal Elimination ────────────────────────────────────────
    const pureLits = this._findPureLiterals(assignment);
    this.metrics.pureEliminations += pureLits.length;
    for (const { v, val } of pureLits) assignment.set(v, val);

    // ── Check satisfiability with current assignment ────────────────────
    const status = this._checkFormula(assignment);
    this.metrics.assignmentsExplored++;

    if (status === 'sat') {
      // Record this solution (only assigned vars)
      const sol = new Map(assignment);
      this.solutions.push(sol);
      this.metrics.solutionsFound++;
      // Undo pure lits before returning
      for (const { v } of pureLits) assignment.delete(v);
      this._undoImplied(assignment, implied);
      return true;
    }

    if (status === 'unsat') {
      for (const { v } of pureLits) assignment.delete(v);
      this._undoImplied(assignment, implied);
      this.metrics.backtracks++;
      return false;
    }

    // ── Choose unassigned variable (VSIDS heuristic: pick most frequent) ─
    const v = this._pickVariable(assignment);
    if (v === null) {
      // All assigned but formula undecided — shouldn't happen
      for (const { v: pv } of pureLits) assignment.delete(pv);
      this._undoImplied(assignment, implied);
      return false;
    }

    this.metrics.decisions++;
    let foundSat = false;

    // Try v = true first
    assignment.set(v, true);
    if (this._dpll(assignment, depth + 1)) {
      foundSat = true;
      if (!this.findAll || this.solutions.length >= this.solutionLimit) {
        assignment.delete(v);
        for (const { v: pv } of pureLits) assignment.delete(pv);
        this._undoImplied(assignment, implied);
        return true;
      }
    }

    // Try v = false
    assignment.set(v, false);
    if (this._dpll(assignment, depth + 1)) {
      foundSat = true;
      if (!this.findAll || this.solutions.length >= this.solutionLimit) {
        assignment.delete(v);
        for (const { v: pv } of pureLits) assignment.delete(pv);
        this._undoImplied(assignment, implied);
        return true;
      }
    }

    assignment.delete(v);
    for (const { v: pv } of pureLits) assignment.delete(pv);
    this._undoImplied(assignment, implied);
    return foundSat;
  }

  /* ── Unit Propagation (BCP) ──────────────────────────────────────────── */

  /**
   * Repeatedly find unit clauses and force their implied assignment.
   * Returns list of { v, val } forced assignments, or 'conflict'.
   * @param {Map<number,boolean>} assignment
   * @returns {Array<{v:number, val:boolean}> | 'conflict'}
   */
  _unitPropagate(assignment) {
    const implied = [];
    let changed = true;

    while (changed) {
      changed = false;
      for (const clause of this.formula.clauses) {
        const result = this._evalClauseForUP(clause, assignment);
        if (result === 'conflict') {
          this._undoImplied(assignment, implied);
          return 'conflict';
        }
        if (result !== null) {
          // result = { v, val } — a forced unit literal
          assignment.set(result.v, result.val);
          implied.push(result);
          changed = true;
        }
      }
    }
    return implied;
  }

  /**
   * Evaluate one clause for unit propagation.
   * Returns null (nothing to do), 'conflict', or {v, val} (unit literal).
   */
  _evalClauseForUP(clause, assignment) {
    let unassignedLit = null;
    let unassignedCount = 0;

    for (const lit of clause.literals) {
      const val = assignment.get(lit.varIndex);
      if (val === undefined) {
        unassignedCount++;
        unassignedLit = lit;
      } else {
        // This literal is satisfied → clause satisfied, nothing to do
        if ((val === true && lit.positive) || (val === false && !lit.positive)) {
          return null;
        }
      }
    }

    if (unassignedCount === 0) return 'conflict';  // all false
    if (unassignedCount === 1) {
      // Unit clause: force the unassigned literal to make it true
      return { v: unassignedLit.varIndex, val: unassignedLit.positive };
    }
    return null;  // multiple unassigned — not a unit clause
  }

  _undoImplied(assignment, implied) {
    for (const { v } of implied) assignment.delete(v);
  }

  /* ── Pure Literal Elimination ────────────────────────────────────────── */

  /**
   * Find all variables that appear with only one polarity across remaining clauses.
   * @returns {Array<{v:number, val:boolean}>}
   */
  _findPureLiterals(assignment) {
    const polarity = new Map(); // v → 'pos' | 'neg' | 'both'

    for (const clause of this.formula.clauses) {
      // Skip already-satisfied clauses
      if (this._isClauseSat(clause, assignment)) continue;

      for (const lit of clause.literals) {
        if (assignment.has(lit.varIndex)) continue;
        const cur = polarity.get(lit.varIndex);
        const pol = lit.positive ? 'pos' : 'neg';
        if (cur === undefined) {
          polarity.set(lit.varIndex, pol);
        } else if (cur !== pol) {
          polarity.set(lit.varIndex, 'both');
        }
      }
    }

    const result = [];
    for (const [v, pol] of polarity) {
      if (pol !== 'both' && !assignment.has(v)) {
        result.push({ v, val: pol === 'pos' });
      }
    }
    return result;
  }

  _isClauseSat(clause, assignment) {
    return clause.literals.some(lit => {
      const val = assignment.get(lit.varIndex);
      return val !== undefined &&
             ((val === true && lit.positive) || (val === false && !lit.positive));
    });
  }

  /* ── Formula Status Check ────────────────────────────────────────────── */

  /**
   * @returns {'sat' | 'unsat' | 'undecided'}
   */
  _checkFormula(assignment) {
    let allSat = true;

    for (const clause of this.formula.clauses) {
      let clauseSat = false;
      let hasUnassigned = false;

      for (const lit of clause.literals) {
        const val = assignment.get(lit.varIndex);
        if (val === undefined) {
          hasUnassigned = true;
        } else if ((val === true && lit.positive) || (val === false && !lit.positive)) {
          clauseSat = true;
          break;
        }
      }

      if (!clauseSat && !hasUnassigned) return 'unsat';  // clause is false
      if (!clauseSat)                   allSat = false;   // clause undecided
    }

    return allSat ? 'sat' : 'undecided';
  }

  /* ── Variable Selection (VSIDS-inspired) ─────────────────────────────── */

  /**
   * Pick the unassigned variable that appears most frequently in unsatisfied clauses.
   * @returns {number|null}
   */
  _pickVariable(assignment) {
    const freq = new Map();

    for (const clause of this.formula.clauses) {
      if (this._isClauseSat(clause, assignment)) continue;
      for (const lit of clause.literals) {
        if (!assignment.has(lit.varIndex)) {
          freq.set(lit.varIndex, (freq.get(lit.varIndex) || 0) + 1);
        }
      }
    }

    if (freq.size === 0) {
      // Pick first unassigned var overall
      for (const v of this.vars) {
        if (!assignment.has(v)) return v;
      }
      return null;
    }

    let best = null, bestFreq = -1;
    for (const [v, f] of freq) {
      if (f > bestFreq) { bestFreq = f; best = v; }
    }
    return best;
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
   SECTION 9 — BENCHMARK ENGINE
   Runs both solvers, collects comparable metrics, and computes insights.
   ═══════════════════════════════════════════════════════════════════════════ */

class BenchmarkEngine {

  /**
   * @param {CNFFormula}  formula
   * @param {object}      dnaRunData  — data collected from the DNA pipeline run
   *   {
   *     timings: object,          pipeline step timings (ms)
   *     pool1Size: number,        pool after encoding
   *     pool3Survivors: number,   pool after selection
   *     totalAssignments: number, strands evaluated
   *     satisfiable: boolean,
   *     solutionCount: number,
   *   }
   */
  static run(formula, dnaRunData) {
    // ── Run DPLL ──────────────────────────────────────────────────────────
    const solver = new DPLLSolver(formula);
    const { metrics: dpll, solutions: dpllSols } = solver.solve(true);

    // ── Aggregate DNA metrics ─────────────────────────────────────────────
    const dnaTotalMs = Object.values(dnaRunData.timings).reduce((s, v) => s + v, 0);

    // DNA memory: pool × strand bytes estimate
    //  Each strand stores: sequence (4*vars chars), assignment Map, label string
    //  Rough estimate: 4*numVars + 48 (Map overhead) + 20 (label) = ~(68 + 4n) bytes per strand
    const bytesPerStrand    = 68 + 4 * formula.numVariables;
    const dnaMemKB          = Math.round(dnaRunData.pool1Size * bytesPerStrand / 1024 * 10) / 10;

    const dna = {
      timeMs              : Math.round(dnaTotalMs * 1000) / 1000,
      assignmentsExplored : dnaRunData.totalAssignments,
      survivors           : dnaRunData.pool3Survivors,
      memoryKB            : dnaMemKB,
      solutionsFound      : dnaRunData.solutionCount,
      decisions           : dnaRunData.totalAssignments,  // all explored in parallel
      backtracks          : 0,                            // DNA does NOT backtrack
      parallelism         : dnaRunData.totalAssignments,  // all at once
    };

    dpll.decisions           = dpll.decisions || 0;
    dpll.backtracks          = dpll.backtracks || 0;
    dpll.assignmentsExplored = dpll.nodesExplored || 0;

    // ── Compute insights ──────────────────────────────────────────────────
    const insight = BenchmarkEngine._generateInsight(formula, dna, dpll);

    return { dna, dpll, insight, dpllSolutions: dpllSols };
  }

  static _generateInsight(formula, dna, dpll) {
    const n    = formula.numVariables;
    const m    = formula.clauses.length;
    const pow2 = Math.pow(2, n);

    const dnaFaster  = dna.timeMs < dpll.timeMs;
    const dpllPruned = dpll.assignmentsExplored < pow2;
    const pruneRatio = dpll.assignmentsExplored > 0
      ? Math.round((1 - dpll.assignmentsExplored / pow2) * 100) : 0;

    const parallelismAdvantage = dpll.assignmentsExplored > 0
      ? Math.round(pow2 / dpll.assignmentsExplored * 10) / 10 : 1;

    return {
      n, m, pow2, dnaFaster, dpllPruned, pruneRatio, parallelismAdvantage,
      dnaTimeMs : dna.timeMs,
      dpllTimeMs: dpll.timeMs,
      overhead  : dna.memoryKB > dpll.peakMemoryKB
        ? Math.round(dna.memoryKB / Math.max(dpll.peakMemoryKB, 0.01))
        : 1,
    };
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
   SECTION 10 — ENTRY POINT
   ═══════════════════════════════════════════════════════════════════════════ */

document.addEventListener('DOMContentLoaded', () => {

  // ── Hero helix ──────────────────────────────────────────────────────────
  const heroCanvas = document.getElementById('helixCanvas');
  if (heroCanvas) {
    const hero = new HelixRenderer(heroCanvas, {
      speed      : 0.014,
      numBases   : 26,
      baseRadius : 5,
      lineWidth  : 1.8,
      alpha      : 0.85,
      glow       : true,
    });
    hero.start();
  }

  // ── Idle mini helix ─────────────────────────────────────────────────────
  const idleCanvas = document.getElementById('idleHelix');
  if (idleCanvas) {
    const idle = new HelixRenderer(idleCanvas, {
      speed      : 0.02,
      numBases   : 12,
      amplitude  : 55,
      baseRadius : 4,
      lineWidth  : 1.4,
      alpha      : 0.8,
      glow       : true,
    });
    // Fixed-size canvas for idle helix
    idleCanvas.width  = 220;
    idleCanvas.height = 220;
    idle.running = true;
    idle._loop();
  }

  // ── Background floating particles ───────────────────────────────────────
  initBgParticles();

  // ── DNA ticker ──────────────────────────────────────────────────────────
  initTicker();

  // ── UI Controller ───────────────────────────────────────────────────────
  new UIController();

  // ── Scroll-reveal for pipeline overview cards ───────────────────────────
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.style.opacity  = '1';
        entry.target.style.transform = 'translateY(0)';
      }
    });
  }, { threshold: 0.15 });

  document.querySelectorAll('.pipe-step').forEach((el, i) => {
    el.style.opacity   = '0';
    el.style.transform = 'translateY(30px)';
    el.style.transition = `opacity 0.6s ${i * 0.1}s ease, transform 0.6s ${i * 0.1}s ease`;
    observer.observe(el);
  });

});