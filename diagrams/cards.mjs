// The diagrams of the post "LLMs come with a vision encoder. Can we use it
// for vision tasks?": four cards with the families of the 32 encoders, an
// exploded view of one encoder, and the ways these models hand the image
// tokens to the language model. Drawn with the card of kit.mjs; what is
// measured comes from data.json (python -m llmenc.figures.diagram_data).

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Card, W, textWidth } from './kit.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const { encoders, view } = JSON.parse(
  readFileSync(join(here, 'data.json'), 'utf8'),
);

const n = (v) => Math.round(v * 100) / 100;
const MONTHS =
  'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ');
const month = (text) => {
  const [year, m] = text.split('-');
  return `${MONTHS[Number(m) - 1]} ${year}`;
};
const thousands = (v) => v.toLocaleString('en-US');

const INK = '#141c19';
const PALE = '#cdd4c6';
const LINE = '#56655b';

/** The color of a line of encoders: that of the public checkpoint it starts from. */
const HUE = {
  'siglip2-512': '#6fa8ff',
  'siglip2-l-512': '#6fa8ff',
  'siglip2-g384': '#6fa8ff',
  'siglip2-p14-384': '#6fa8ff',
  siglip: '#4fc6c0',
  'pe-core': '#e6b04c',
  'internvit-300m': '#b896f5',
  'rice-vit-l': '#f08aa8',
  dinov3: '#8fd18a',
};
const OWN = '#dfe3d6'; // no public start: the encoder's own color

// ---- strips: an encoder block by block ------------------------------------

const PITCH = 4.6; // one block
const STRIP_X = 60;
const LEFT = 60; // names
const ROW = 45;
const tall = (width) => (width / 1024) * 12; // the height of a cell is the width of the network

const LOW = 0.4; // a cosine similarity at or below this is drawn empty
const strength = (cosine) =>
  0.05 + 0.95 * Math.max(0, (cosine - LOW) / (1 - LOW)) ** 1.6;

/** Blocks that see the whole image, where the others see windows; and blocks read besides the last. */
const GLOBAL = {
  'qwen25vl-7b': [8, 16, 24, 32],
  'mimo-patches': [1, 10, 19, 28],
};
const READ = {
  'qwen3vl-2b': [6, 12, 18, 24],
  'qwen3vl-8b': [9, 17, 25, 27],
  'molmo2-4b': [19, 25],
  'molmo2-o-7b': [19, 25],
};
/** Blocks of the start that the encoder no longer has. */
const DROPPED = {
  'molmo2-4b': 2,
  'molmo2-o-7b': 2,
  'pe-lang': 1,
  'inkling2-patches': 1,
};

function strip(c, key, x, middle) {
  const e = encoders[key];
  const color = HUE[e.root] ?? OWN;
  const h = tall(e.width);
  const top = middle - h / 2;
  const cells = [];
  for (let b = 1; b <= e.blocks; b += 1) {
    const at = x + (b - 1) * PITCH + 0.4;
    const fill = e.cosine ? strength(e.cosine[b - 1]) : 1;
    const tip = e.cosine
      ? `${e.name}, layer ${b} of ${e.blocks}: weights at ${e.cosine[b - 1].toFixed(2)} of the start`
      : `${e.name}, layer ${b} of ${e.blocks}`;
    const windowed = GLOBAL[key] && !GLOBAL[key].includes(b);
    const parts = windowed ? 4 : 1; // a windowed block is cut into pieces
    const gap = 1.3;
    const piece = (h - gap * (parts - 1)) / parts;
    let d = '';
    for (let i = 0; i < parts; i += 1)
      d += `M${n(at)} ${n(top + i * (piece + gap))}h${n(PITCH - 0.8)}v${n(piece)}h${n(0.8 - PITCH)}z`;
    cells.push(
      `<path fill="${color}" fill-opacity="${n(fill)}" d="${d}"><title>${tip}</title></path>`,
    );
  }
  const w = e.blocks * PITCH;
  const outline = e.cosine
    ? `<rect fill="none" stroke="${color}" stroke-width="0.7" stroke-opacity="0.75" x="${n(x - 0.6)}" y="${n(top - 1)}" width="${n(w + 1.2)}" height="${n(h + 2)}" rx="1.6"/>`
    : '';
  let ghosts = '';
  for (let i = 0; i < (DROPPED[key] ?? 0); i += 1)
    ghosts += `<rect fill="none" stroke="${color}" stroke-width="0.7" stroke-opacity="0.8" stroke-dasharray="1.6 1.2" x="${n(x + w + 1.8 + i * PITCH)}" y="${n(top)}" width="${n(PITCH - 1.2)}" height="${n(h)}"/>`;
  c.add('nodes', `<g>${cells.join('')}${outline}${ghosts}</g>`);
  for (const b of READ[key] ?? []) {
    const at = x + (b - 0.5) * PITCH;
    c.add(
      'marks',
      `<path fill="#f1f0e8" d="M${n(at - 2.3)} ${n(top + h + 5.6)}h4.6L${n(at)} ${n(top + h + 2)}z"/>`,
    );
  }
  return w;
}

/** The name of an encoder, with its maker, and its month. */
const LABS = { 'Allen Institute for AI': 'Ai2', 'Google DeepMind': 'Google' };
function heading(c, key, y) {
  const e = encoders[key];
  c.text(LEFT, y, e.name, { kind: 'label' });
  c.text(LEFT + textWidth(e.name, 11) * 1.02 + 9, y, LABS[e.lab] ?? e.lab, {
    kind: 'sub',
    tone: 'dim',
  });
  c.text(W - 18, y, month(e.released), { kind: 'sub', anchor: 'end' });
}

/** The two lines of an encoder: name, maker, month; strip, size, what the number says. */
function row(c, key, y, { right, rightTone, sub } = {}) {
  const e = encoders[key];
  heading(c, key, y);
  const middle = y + 14.5;
  strip(c, key, STRIP_X, middle);
  const size = `${e.blocks}×${thousands(e.width)}`;
  c.text(W - 18, middle + 3.2, right, {
    kind: 'label',
    anchor: 'end',
    tone: rightTone,
  });
  c.text(W - 58, middle + 3, sub ?? size, { kind: 'sub', anchor: 'end' });
}

/** A public checkpoint and the encoders trained from it, as branches of one line. */
function tree(c, top, base, children, pitch) {
  const color = HUE[base];
  const lane = [26, 40, 51];
  let y = top;
  const at = new Map();
  const place = (key, depth) => {
    at.set(key, { y: y - 3.6, x: lane[depth] });
    const e = encoders[key];
    const mean = e.cosine
      ? e.cosine.reduce((a, b) => a + b, 0) / e.cosine.length
      : null;
    row(c, key, y, {
      right: mean === null ? 'start' : mean.toFixed(mean > 0.985 ? 3 : 2),
      rightTone: mean === null ? 'dim' : undefined,
    });
    y += pitch;
  };
  place(base, 0);
  for (const child of children) {
    const [key, ...rest] = [child].flat();
    place(key, 1);
    for (const k of rest) place(k, 2);
  }
  const link = (from, to) => {
    const p = at.get(from);
    const q = at.get(to);
    const r = Math.min(7, q.x - p.x);
    c.add(
      'edges',
      `<path fill="none" stroke="${color}" stroke-width="1.6" d="M${p.x} ${n(p.y)}V${n(q.y - r)}Q${p.x} ${n(q.y)} ${p.x + r} ${n(q.y)}H${q.x}"/>`,
    );
  };
  for (const child of children) {
    const [key, ...rest] = [child].flat();
    link(base, key);
    let from = key;
    for (const k of rest) {
      link(from, k);
      from = k;
    }
  }
  for (const [key, { x, y: cy }] of at)
    c.add(
      'marks',
      key === base
        ? `<rect fill="${color}" stroke="${INK}" stroke-width="1.4" x="${x - 5}" y="${n(cy - 5)}" width="10" height="10" rx="2"/>`
        : `<circle fill="${color}" stroke="${INK}" stroke-width="1.4" cx="${x}" cy="${n(cy)}" r="4.4"/>`,
    );
  return y;
}

/** The key under the families: the ramp, and the marks the card uses. */
function ramp(c, y, color, marks) {
  c.lane(y, null);
  const w = 70;
  const steps = 24;
  for (let i = 0; i < steps; i += 1) {
    const cosine = 1 - (i / (steps - 1)) * (1 - LOW);
    c.add(
      'nodes',
      `<rect fill="${color}" fill-opacity="${n(strength(cosine))}" x="${n(34 + (i * w) / steps)}" y="${y + 11}" width="${n(w / steps + 0.2)}" height="9"/>`,
    );
  }
  c.add(
    'nodes',
    `<rect fill="none" stroke="${color}" stroke-width="0.7" stroke-opacity="0.75" x="33.4" y="${y + 10.4}" width="${w + 1.2}" height="10.2" rx="1.6"/>`,
  );
  c.text(18, y + 19, '1', { kind: 'sub' });
  c.text(34 + w + 4, y + 19, '0.4', { kind: 'sub' });
  c.text(130, y + 19, 'similarity of a layer’s weights to the start', {
    kind: 'note',
  });
  let yy = y + 36;
  for (const mark of marks) {
    if (mark === 'read') {
      c.add(
        'marks',
        `<path fill="#f1f0e8" d="M24 ${yy - 2}h5.6l-2.8 -4.4z"/>`,
      );
      c.text(130, yy, 'layers the language model reads, if several', {
        kind: 'note',
      });
    }
    if (mark === 'dropped') {
      c.add(
        'nodes',
        `<rect fill="none" stroke="${color}" stroke-width="0.8" stroke-dasharray="1.6 1.2" x="24.6" y="${yy - 10}" width="4" height="12"/>`,
      );
      c.text(130, yy, 'a layer of the start that was removed', {
        kind: 'note',
      });
    }
    yy += 15;
  }
  return yy;
}

const trees = (id, title, meta, alt, groups, color, marks, { pitch = ROW, gap = 8 } = {}) => () => {
  const rows = groups.reduce(
    (sum, [, children]) => sum + 1 + children.flat().length,
    0,
  );
  const h = Math.round(82 + rows * pitch + (groups.length - 1) * gap + 34 + marks.length * 15);
  const c = new Card({ id, title, meta, h, alt, name: title });
  c.lane(60, null);
  let y = 82;
  groups.forEach(([base, children], i) => {
    if (i) y += gap;
    y = tree(c, y, base, children, pitch);
  });
  ramp(c, h - 40 - marks.length * 15, color, marks);
  return c;
};

const lines1 = trees(
  'encoders-siglip2',
  'From SigLIP 2',
  'patch 16 · three checkpoints, five encoders',
  'Three SigLIP 2 checkpoints with 16-pixel patches and the encoders trained from them, each drawn layer by layer. From So400m: Ovis2.5-9B, ' +
    'whose weights are at 0.987 of the start and changed mostly in the last layer; Qwen3-VL-8B at 0.85, and from it Qwen3.8-27B at 0.80, both ' +
    'changed most in the last third; Hy4-flash at 0.92. From Large: Qwen3-VL-2B at 0.96. From giant: Hy4 at 0.74, changed in all of its 40 layers.',
  [
    [
      'siglip2-512',
      ['ovis25-9b', ['qwen3vl-8b', 'qwen3.8-27b'], 'hy4-flash'],
    ],
    ['siglip2-l-512', ['qwen3vl-2b']],
    ['siglip2-g384', ['hy4-patches']],
  ],
  HUE['siglip2-512'],
  ['read'],
);

const lines2 = trees(
  'encoders-siglip',
  'From SigLIP 2 and SigLIP',
  'patch 14 · two checkpoints, five encoders',
  'SigLIP 2 So400m with 14-pixel patches and SigLIP So400m, with the encoders trained from them, layer by layer. From SigLIP 2: MiniCPM-V 4.5 at ' +
    '0.91 of the start; Molmo2-4B and Molmo2-O-7B at 0.999, without the last two layers. From SigLIP: Keye-VL 1.5 at 0.996 and Kimi K2.5 at 0.83, ' +
    'changed in all layers.',
  [
    ['siglip2-p14-384', ['minicpm-v45', 'molmo2-4b', 'molmo2-o-7b']],
    ['siglip', ['keye-vl15-8b', 'kimi-k25']],
  ],
  HUE.siglip,
  ['read', 'dropped'],
  { pitch: 53, gap: 35 },
);

const lines3 = trees(
  'encoders-others',
  'From PE, InternViT and RICE',
  'three checkpoints, five encoders',
  'Three more checkpoints and the encoders trained from them, layer by layer. From PE-Core L/14: PE-Lang at 0.98, and from it Inkling 2 Small at 0.96, ' +
    'both without the last layer. From InternViT-300M: InternVL3.5-1B at 0.94 and InternVL3.5-14B at 0.95. From RICE-ViT L/14: LLaVA-OneVision-1.5 at 0.997.',
  [
    ['pe-core', [['pe-lang', 'inkling2-patches']]],
    ['internvit-300m', ['internvl35-1b', 'internvl35-14b']],
    ['rice-vit-l', ['llava-ov15-8b']],
  ],
  HUE['pe-core'],
  ['dropped'],
  { gap: 9.5 },
);

function lines4() {
  const rows = [
    ['qwen25vl-7b', 'square', 'from scratch'],
    ['mistral-small4', 'older', 'continues Small 3.1’s'],
    ['mimo-patches', 'unknown', 'not stated'],
    ['gemma4-31b', 'unknown', 'not stated, kept frozen'],
    ['kimi-k3', 'square', 'from scratch'],
    ['deepseek-v41', 'square', 'from scratch'],
    ['glm54', 'unknown', 'close to GLM-OCR’s'],
  ];
  const h = 82 + rows.length * ROW + 8 + ROW + 34 + 26;
  const c = new Card({
    id: 'encoders-own',
    title: 'No public start',
    meta: 'seven encoders, and DINOv3',
    h,
    name: 'Encoders with no public start, and DINOv3',
    alt:
      'Seven encoders with no public checkpoint to compare with, drawn layer by layer. Trained from scratch: Qwen2.5-VL-7B, Kimi K3 and DeepSeek-ViT. ' +
      'Mistral Small 4 continues the encoder of Mistral Small 3.1. MiMo-V2.5, Gemma 4 and GLM-5.4 do not say; the weights of GLM-5.4 are at 0.96 of the ' +
      'encoder of GLM-OCR. In Qwen2.5-VL and MiMo-V2.5 only four layers see the whole image. Below them DINOv3 L/16, the reference, with no language model.',
  });
  c.lane(60, null);
  let y = 82;
  const origin = (key, kind, text) => {
    const e = encoders[key];
    const color = HUE[e.root] ?? OWN;
    const cy = y - 3.6;
    heading(c, key, y);
    strip(c, key, STRIP_X, y + 14.5);
    c.text(W - 18, y + 12.4, text, { kind: 'sub', anchor: 'end' });
    c.text(W - 18, y + 23, `${e.blocks}×${thousands(e.width)}`, {
      kind: 'sub',
      anchor: 'end',
    });
    if (kind === 'square')
      c.add(
        'marks',
        `<rect fill="${color}" x="29" y="${n(cy - 5)}" width="10" height="10" rx="2"/>`,
      );
    if (kind === 'unknown') c.badge(34, cy);
    if (kind === 'older')
      c.add(
        'marks',
        `<path fill="none" stroke="${color}" stroke-width="1.6" stroke-dasharray="2.4 2" d="M16 ${n(cy)}H30"/>` +
          `<circle fill="${color}" cx="34" cy="${n(cy)}" r="4.4"/>`,
      );
    y += ROW;
  };
  for (const [key, kind, text] of rows) origin(key, kind, text);
  c.lane(y - 13, null);
  y += 6;
  origin('dinov3', 'square', 'the reference');
  const k = y - 6;
  c.lane(k, null);
  const cut = (x, parts) => {
    const piece = (12 - 1.3 * (parts - 1)) / parts;
    let d = '';
    for (let i = 0; i < parts; i += 1)
      d += `M${x} ${n(k + 11 + i * (piece + 1.3))}h3.8v${n(piece)}h-3.8z`;
    return `<path fill="${OWN}" d="${d}"/>`;
  };
  c.add('nodes', cut(22, 4) + cut(26.6, 4) + cut(31.2, 4) + cut(200, 1));
  c.text(42, k + 20.5, 'sees part of the image only', { kind: 'note' });
  c.text(210, k + 20.5, 'sees all of it', { kind: 'note' });
  c.add(
    'marks',
    `<rect fill="${OWN}" x="22" y="${k + 30}" width="9" height="9" rx="2"/>`,
  );
  c.text(42, k + 38.4, 'its own start', { kind: 'note' });
  c.badge(204, k + 34.8);
  c.text(216, k + 38.4, 'start not stated', { kind: 'note' });
  return c;
}

// ---- the exploded view ------------------------------------------------------

const TALL = 668; // both architecture cards

/** One encoder taken apart: real token maps between slabs of blocks, and the cut. */
function exploded() {
  const [cols, rows] = view.grid;
  // A plane lying flat, seen from above: u to the right, v down and to the left.
  const PW = 166; // width on the page
  const SHEAR = 42; // how far the front edge is shifted to the left
  const PH = 47; // depth on the page
  const X0 = 18 + SHEAR; // the back left corner
  const quad = (y, dy = 0) =>
    `M${X0} ${n(y + dy)}h${PW}l${-SHEAR} ${PH}h${-PW}z`;
  const h = TALL;
  const e = encoders[view.key];
  const c = new Card({
    id: 'encoder-exploded',
    title: 'Inside one encoder',
    meta: 'one image through Qwen3.8-27B',
    h,
    name: 'One image through the encoder of Qwen3.8-27B, and where I cut',
    alt:
      'An exploded view, from top to bottom. A photo of flamingos, cut into 16-pixel patches, goes through the 27 layers of the encoder. After layers 1, 9, ' +
      '14, 20 and 27 a map shows its patch tokens, colored by their first three principal components: the birds stand out from layer 1 to 20 and break ' +
      'into speckle at layer 27. Beside them, the tasks this encoder does best at that layer: geometric correspondence at 9; depth, surface normals and point ' +
      'tracking at 13 and 14; semantic and part segmentation at 20; scene classification at 27. Below it the cut: the merger, which joins two by two tokens, and the 64 layers of the ' +
      'language model are left out.',
  });
  c.lane(60, null);
  const LABEL = 243;
  const color = HUE[e.root];
  // From top to bottom: the photo, then slabs of blocks and the token map after each.
  const parts = [];
  let y = 72;
  parts.push({ kind: 'photo', y });
  y += PH + 9;
  let before = 0;
  const notes = {
    1: ['Layer 1', null],
    9: ['Layer 9', ['best at geometric', 'correspondence']],
    14: ['Layer 14', ['best at depth,', 'surface normals,', 'point tracking']],
    20: ['Layer 20', ['best at semantic', 'and part', 'segmentation']],
    27: ['Layer 27, the last', ['best at scene', 'classification']],
  };
  for (const block of view.blocks) {
    const thick = (block - before) * 2.5;
    parts.push({ kind: 'slab', y, from: before + 1, to: block, thick });
    y += thick + 7;
    parts.push({ kind: 'map', y, block });
    y += PH + 5;
    before = block;
  }
  const cut = y + 6;
  parts.push({ kind: 'merger', y: cut + 13 });
  parts.push({ kind: 'model', y: cut + 13 + PH + 6 });

  const put = (href, y, w, hh, smooth) =>
    `<image href="${href}" width="${w}" height="${hh}" preserveAspectRatio="none" transform="matrix(${n((PW / w) * 1000) / 1000} 0 ${-Math.round((SHEAR / hh) * 10000) / 10000} ${Math.round((PH / hh) * 10000) / 10000} ${X0} ${n(y)})"${smooth ? '' : ' style="image-rendering:pixelated"'}/>`;
  const slab = (y, thick, fill, lines, opacity = 1) => {
    // Top face, front face and right face, with a line per block on the front.
    const fl = X0 - SHEAR; // front left corner
    let d = '';
    for (let i = 1; i < lines; i += 1) {
      const yy = y + PH + (thick * i) / lines;
      d += `M${fl} ${n(yy)}h${PW}l${SHEAR} ${-PH}`;
    }
    return (
      `<g opacity="${opacity}">` +
      `<path fill="${fill}" fill-opacity="0.92" d="M${fl} ${n(y + PH)}h${PW}v${n(thick)}h${-PW}z"/>` +
      `<path fill="${fill}" fill-opacity="0.55" d="M${fl + PW} ${n(y + PH)}l${SHEAR} ${-PH}v${n(thick)}l${-SHEAR} ${PH}z"/>` +
      `<path fill="${INK}" d="${quad(y)}"/><path fill="${fill}" fill-opacity="0.26" stroke="${fill}" stroke-width="0.8" d="${quad(y)}"/>` +
      (d
        ? `<path fill="none" stroke="${INK}" stroke-width="0.7" d="${d}"/>`
        : '') +
      '</g>'
    );
  };
  // The slabs are seen from above, so what is higher covers what is lower.
  for (const part of [...parts].reverse()) {
    const { kind } = part;
    if (kind === 'photo') {
      c.add(
        'nodes',
        put(view.pictures.photo, part.y, 352, 198, true) +
          `<path fill="none" stroke="#f1f0e8" stroke-width="0.8" d="${quad(part.y)}"/>`,
      );
    }
    if (kind === 'map')
      c.add(
        'nodes',
        `<g>${put(view.pictures[part.block], part.y, cols, rows, false)}<path fill="none" stroke="#f1f0e8" stroke-width="0.8" d="${quad(part.y)}"/></g>`,
      );
    if (kind === 'slab')
      c.add('nodes', slab(part.y - PH + 9, part.thick, color, part.to - part.from + 1));
    if (kind === 'merger' || kind === 'model') {
      const model = kind === 'model';
      c.add(
        'nodes',
        slab(part.y, model ? 34 : 6, '#8a978d', model ? 13 : 1, 0.55),
      );
    }
  }
  // Labels beside the planes, tied to them by a thin line.
  const tie = (yy) =>
    c.add(
      'edges',
      `<path class="dd-rule" fill="none" d="M${X0 + PW - 12} ${n(yy)}H${LABEL - 6}"/>`,
    );
  for (const part of parts) {
    const yy = part.y + 17;
    if (part.kind === 'photo') {
      c.text(LABEL, yy, 'A photo', { kind: 'label' });
      c.text(LABEL, yy + 12, ['96×54 patches', 'of 16×16 pixels'], {
        kind: 'sub',
      });
      tie(yy - 3.5);
    }
    if (part.kind === 'map') {
      const [head, lines] = notes[part.block];
      c.text(LABEL, yy, head, { kind: 'label' });
      c.text(LABEL, yy + 12, lines ?? ['a token per patch,', '1,152 numbers each'], {
        kind: 'sub',
      });
      tie(yy - 3.5);
    }
    if (part.kind === 'merger') {
      c.text(LABEL, yy + 4, 'Merger', { kind: 'label', tone: 'dim' });
      c.text(LABEL, yy + 16, '2×2 tokens into 1', { kind: 'sub', tone: 'dim' });
    }
    if (part.kind === 'model') {
      c.text(LABEL, yy + 14, 'Language model', { kind: 'label', tone: 'dim' });
      c.text(LABEL, yy + 26, '64 layers', { kind: 'sub', tone: 'dim' });
    }
  }
  // The cut.
  c.add(
    'marks',
    `<path fill="none" stroke="#f0785a" stroke-width="1.4" stroke-dasharray="5 3.5" d="M18 ${cut}H${W - 18}"/>` +
      `<g fill="none" stroke="#f0785a" stroke-width="1.3" transform="translate(${LABEL - 24} ${cut})"><circle cx="-7" cy="-4.2" r="2.5"/><circle cx="-7" cy="4.2" r="2.5"/><path d="M-4.8 -2.9L7 4.6M-4.8 2.9L7 -4.6"/></g>`,
  );
  c.text(LABEL, cut + 14, 'I cut here', { kind: 'label' });
  return c;
}

// ---- how the tokens reach the language model -------------------------------

function mergers() {
  const step = 80;
  const h = TALL;
  const c = new Card({
    id: 'encoder-mergers',
    title: 'What I left out',
    meta: 'how the tokens reach the language model',
    h,
    name: 'Seven ways the 23 models pass image tokens to the language model',
    alt:
      'Seven ways the 23 models pass their patch tokens to the language model. Four neighbors into one, by a small network: Qwen2.5-VL, Qwen3.8, Hy4, Hy4-flash, ' +
      'Kimi K2.5, Kimi K3, Keye-VL 1.5, Inkling 2 Small, both InternVL3.5, LLaVA-OneVision-1.5, Mistral Small 4, MiMo-V2.5 and GLM-5.4. The same from three ' +
      'more layers, added in the first three layers of the language model: the two Qwen3-VL. Nine into one: DeepSeek-ViT. An average: Gemma 4 over nine tokens, ' +
      'PerceptionLM over four. Attention over four tokens of two layers: the two Molmo2. A mix of 65,536 visual words: Ovis2.5. 64 learned queries that attend ' +
      'to the whole image: MiniCPM-V 4.5.',
  });
  const T = '#6fa8ff';
  const G = '#e6b04c';
  const out = '#dfe3d6';
  /** A grid of tokens; `on` says which are lit. */
  const grid = (x, y, cols, rows, s, on, fill = T) => {
    let lit = '';
    let dim = '';
    for (let r = 0; r < rows; r += 1)
      for (let q = 0; q < cols; q += 1) {
        const d = `M${n(x + q * s)} ${n(y + r * s)}h${n(s - 1.2)}v${n(s - 1.2)}h${n(1.2 - s)}z`;
        if (on(q, r)) lit += d;
        else dim += d;
      }
    c.add(
      'nodes',
      `<path fill="${fill}" fill-opacity="0.28" d="${dim}"/><path fill="${fill}" d="${lit}"/>`,
    );
  };
  const arrow = (x1, y, x2) =>
    c.add(
      'edges',
      `<path fill="none" stroke="${PALE}" stroke-width="1.1" d="M${x1} ${y}H${x2 - 4}"/><path fill="${PALE}" d="M${x2} ${y}l-5 -2.7v5.4z"/>`,
    );
  const token = (x, y, s = 13, fill = out) =>
    c.add(
      'nodes',
      `<rect fill="${fill}" x="${n(x)}" y="${n(y - s / 2)}" width="${s}" height="${s}" rx="2"/>`,
    );
  const box = (x, y, w, text) => {
    c.add(
      'nodes',
      `<rect class="dd-head" x="${x}" y="${y - 9}" width="${w}" height="18" rx="3"/>`,
    );
    c.text(x + w / 2, y + 3.2, text, { kind: 'head', anchor: 'middle' });
  };
  const X = 166;
  const rows = [
    {
      head: ['Four neighbors into one'],
      names: [
        'Qwen2.5-VL, Qwen3.8, Hy4, Hy4-flash,',
        'Kimi K2.5 and K3, Keye-VL, Inkling 2,',
        'both InternVL3.5, LLaVA-OV-1.5,',
        'Mistral Small 4, MiMo-V2.5, GLM-5.4',
      ],
      draw(y) {
        grid(18, y - 18, 4, 4, 9, (q, r) => q < 2 && r < 2);
        arrow(58, y, 74);
        box(76, y, 34, 'MLP');
        arrow(112, y, 128);
        token(131, y);
      },
    },
    {
      head: ['The same, from four layers'],
      names: ['Qwen3-VL-2B and -8B: three earlier', 'layers go into the first three layers', 'of the language model (DeepStack)'],
      draw(y) {
        // Encoder on the left, language model on the right, four links.
        for (let i = 0; i < 9; i += 1) {
          const on = [2, 5, 7, 8].includes(i);
          c.add(
            'nodes',
            `<rect fill="${T}" fill-opacity="${on ? 1 : 0.28}" x="18" y="${n(y + 20 - i * 5)}" width="38" height="3.8"/>`,
          );
          c.add(
            'nodes',
            `<rect fill="${out}" fill-opacity="${i < 4 ? (i === 0 ? 1 : 0.8) : 0.24}" x="106" y="${n(y + 20 - i * 5)}" width="38" height="3.8"/>`,
          );
        }
        const yOf = (i) => y + 21.9 - i * 5;
        [
          [8, 0],
          [2, 1],
          [5, 2],
          [7, 3],
        ].forEach(([a, b]) =>
          c.add(
            'edges',
            `<path fill="none" stroke="${PALE}" stroke-width="0.95" d="M57 ${n(yOf(a))}C80 ${n(yOf(a))} 82 ${n(yOf(b))} 103 ${n(yOf(b))}"/><path fill="${PALE}" d="M105 ${n(yOf(b))}l-4.4 -2.2v4.4z"/>`,
          ),
        );
      },
    },
    {
      head: ['Nine into one'],
      names: ['DeepSeek-ViT'],
      draw(y) {
        grid(18, y - 18, 6, 6, 6, (q, r) => q < 3 && r < 3);
        arrow(58, y, 74);
        box(76, y, 34, 'MLP');
        arrow(112, y, 128);
        token(131, y);
      },
    },
    {
      head: ['An average'],
      names: ['Gemma 4 (over 3×3 tokens),', 'PerceptionLM (over 2×2)'],
      draw(y) {
        grid(18, y - 18, 6, 6, 6, (q, r) => q < 3 && r < 3);
        arrow(58, y, 74);
        box(76, y, 34, 'mean');
        arrow(112, y, 128);
        token(131, y);
      },
    },
    {
      head: ['Attention over four'],
      names: ['Molmo2-4B and -O-7B: the tokens of', 'layers 19 and 25 side by side; their', 'mean asks which of the four matter'],
      draw(y) {
        grid(18, y - 19, 4, 4, 8, (q, r) => q < 2 && r < 2);
        c.add('nodes', `<rect fill="${INK}" x="24.6" y="${y - 11}" width="35" height="35"/>`);
        grid(26, y - 10, 4, 4, 8, (q, r) => q < 2 && r < 2, '#4fc6c0');
        arrow(61, y, 74);
        box(75, y, 54, 'attention');
        arrow(131, y, 143);
        token(145, y, 11);
      },
    },
    {
      head: ['A mix of visual words'],
      names: ['Ovis2.5: four tokens become a', 'probability over 65,536 words, and', 'the words’ vectors are averaged by it'],
      draw(y) {
        grid(18, y - 18, 4, 4, 9, (q, r) => q < 2 && r < 2);
        arrow(58, y, 71);
        const bars = [3, 6, 4, 22, 5, 3, 13, 4, 7, 3];
        bars.forEach((b, i) =>
          c.add(
            'nodes',
            `<rect fill="${G}" x="${74 + i * 3.9}" y="${y + 11 - b}" width="2.7" height="${b}"/>`,
          ),
        );
        arrow(115, y, 128);
        token(131, y);
      },
    },
    {
      head: ['64 learned queries'],
      names: ['MiniCPM-V 4.5: each query attends to', 'all patches, so a slice of the image', 'is always 64 tokens'],
      draw(y) {
        grid(18, y - 18, 4, 4, 9, () => true);
        for (const [i, dy] of [-14, 0, 14].entries())
          c.add(
            'edges',
            `<path fill="none" stroke="${PALE}" stroke-width="0.8" stroke-opacity="0.75" d="M56 ${y - 12}L84 ${y + dy}M56 ${y}L84 ${y + dy}M56 ${y + 12}L84 ${y + dy}"/>` +
              `<circle fill="${G}" cx="87" cy="${y + dy}" r="${i === 1 ? 3.6 : 3.6}"/>`,
          );
        arrow(95, y, 108);
        grid(111, y - 17, 8, 8, 4.4, () => true, out);
      },
    },
  ];
  rows.forEach((item, i) => {
    const top = 60 + i * (step + 5.6);
    c.lane(top, null);
    const y = top + step / 2 + 2;
    item.draw(y);
    const tall = 13 + item.names.length * 11.5;
    const start = y - tall / 2 + 9;
    c.text(X, start, item.head, { kind: 'label' });
    c.text(X, start + 13, item.names, { kind: 'note', lh: 11.5 });
  });
  return c;
}

export const cards = {
  'encoders-siglip2': lines1,
  'encoders-siglip': lines2,
  'encoders-others': lines3,
  'encoders-own': lines4,
  'encoder-exploded': exploded,
  'encoder-mergers': mergers,
};
