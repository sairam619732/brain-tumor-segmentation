/* Runs the trained network on a new MRI, inside the visitor's browser. Nothing is uploaded anywhere.
   The steps repeat the training notebook: prepare the scan, predict overlapping cubes, blend them, turn them into labels.
   Two differences from the published scores: one pass instead of ten dropout passes, and weights stored as 16-bit numbers. */
(() => {
const P = 128, CH = [16, 32, 64, 128, 192], REGIONS = ['WT', 'TC', 'ET', 'RC'], MODS = ['flair', 't1', 't1ce', 't2'], LEVELS = 25;
const models = new Map(); window.addModel = m => models.set(m.name, m);

/* ---------- weights ---------- */
const HALF = new Float32Array(65536);
for (let h = 0; h < 65536; h++) { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023; HALF[h] = e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15); }
function unpackWeights(m) {
  if (m.tensors) return m.tensors;
  const s = atob(m.data), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  const h = new Uint16Array(u.buffer), out = {};
  for (const [name, [at, shape]] of Object.entries(m.index)) { const n = shape.reduce((a, b) => a * b, 1), v = new Float32Array(n); for (let i = 0; i < n; i++) v[i] = HALF[h[at + i]]; out[name] = v; }
  m.data = null; return m.tensors = out;
}

/* ---------- transformer layers, on the processor: their grids are tiny ---------- */
const linear = (x, n, ci, W, b, co) => { const o = new Float32Array(n * co); for (let t = 0; t < n; t++) for (let j = 0, p = t * ci; j < co; j++) { let s = b[j]; for (let i = 0, w = j * ci; i < ci; i++) s += W[w + i] * x[p + i]; o[t * co + j] = s; } return o; };
const layerNorm = (x, n, c, w, b) => { const o = new Float32Array(n * c); for (let t = 0; t < n; t++) { const p = t * c; let m = 0, v = 0; for (let i = 0; i < c; i++) m += x[p + i]; m /= c; for (let i = 0; i < c; i++) v += (x[p + i] - m) ** 2; const k = 1 / Math.sqrt(v / c + 1e-5); for (let i = 0; i < c; i++) o[p + i] = (x[p + i] - m) * k * w[i] + b[i]; } return o; };
const erf = x => { const s = x < 0 ? -1 : 1, a = Math.abs(x), t = 1 / (1 + .3275911 * a); return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-a * a)); };
const gelu = x => { for (let i = 0; i < x.length; i++) x[i] *= .5 * (1 + erf(x[i] / Math.SQRT2)); return x; };
const add = (a, b) => { const o = new Float32Array(a.length); for (let i = 0; i < o.length; i++) o[i] = a[i] + b[i]; return o; };

/* Self-attention among n tokens. extra(head, i, j) is added to the scores: position bias and window mask. */
function attend(T, name, x, n, c, heads, extra) {
  const q = linear(x, n, c, T[name + '.qkv.weight'], T[name + '.qkv.bias'], 3 * c), d = c / heads, k = 1 / Math.sqrt(d), o = new Float32Array(n * c), row = new Float64Array(n);
  for (let h = 0; h < heads; h++) for (let i = 0; i < n; i++) {
    const qi = i * 3 * c + h * d; let top = -Infinity, sum = 0;
    for (let j = 0; j < n; j++) { const kj = j * 3 * c + c + h * d; let s = 0; for (let r = 0; r < d; r++) s += q[qi + r] * q[kj + r]; s = s * k + (extra ? extra(h, i, j) : 0); row[j] = s; if (s > top) top = s; }
    for (let j = 0; j < n; j++) sum += row[j] = Math.exp(row[j] - top);
    for (let j = 0, p = i * c + h * d; j < n; j++) { const a = row[j] / sum, vj = j * 3 * c + 2 * c + h * d; if (a > 1e-12) for (let r = 0; r < d; r++) o[p + r] += a * q[vj + r]; }
  }
  return linear(o, n, c, T[name + '.proj.weight'], T[name + '.proj.bias'], c);
}
const mlp = (T, name, x, n, c) => linear(gelu(linear(x, n, c, T[name + '.mlp.0.weight'], T[name + '.mlp.0.bias'], 2 * c)), n, 2 * c, T[name + '.mlp.3.weight'], T[name + '.mlp.3.bias'], c);
const norm = (T, name, x, n, c) => layerNorm(x, n, c, T[name + '.weight'], T[name + '.bias']);

function globalTransformer(T, x, g, c) {
  const n = g ** 3, pos = T['context.pos']; let t = new Float32Array(n * c);
  for (let i = 0; i < n; i++) for (let j = 0; j < c; j++) t[i * c + j] = x[i * c + j] + pos[j * n + i];
  for (const l of [0, 1]) { const a = `context.layers.${l}`; t = add(t, attend(T, a, norm(T, a + '.n1', t, n, c), n, c, 6)); t = add(t, mlp(T, a, norm(T, a + '.n2', t, n, c), n, c)); }
  return add(x, norm(T, 'context.norm', t, n, c));
}
function swinStage(T, stage, x, g, c) {
  const W = 4, n = W ** 3, side = 2 * W - 1, heads = c / 32, N = g ** 3, xyz = i => [Math.floor(i / 16), Math.floor(i / 4) % 4, i % 4], near = new Int32Array(n * n); let t = x;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const a = xyz(i), b = xyz(j); near[i * n + j] = (a[0] - b[0] + W - 1) * side * side + (a[1] - b[1] + W - 1) * side + a[2] - b[2] + W - 1; }
  for (const l of [0, 1]) {
    const name = `swins.${stage}.layers.${l}`, s = l && g > W ? W / 2 : 0, h = norm(T, name + '.n1', t, N, c), back = new Float32Array(N * c), bias = T[name + '.bias'], zone = v => v < g - W ? 0 : v < g - s ? 1 : 2;
    for (let wx = 0; wx < g; wx += W) for (let wy = 0; wy < g; wy += W) for (let wz = 0; wz < g; wz += W) {
      const at = new Int32Array(n), part = new Int32Array(n), win = new Float32Array(n * c);
      for (let i = 0; i < n; i++) { const [a, b, d] = xyz(i), X = wx + a, Y = wy + b, Z = wz + d; part[i] = zone(X) * 9 + zone(Y) * 3 + zone(Z); at[i] = (((X + s) % g) * g + (Y + s) % g) * g + (Z + s) % g; win.set(h.subarray(at[i] * c, at[i] * c + c), i * c); }
      const o = attend(T, name, win, n, c, heads, (e, i, j) => bias[near[i * n + j] * heads + e] - (s && part[i] !== part[j] ? 100 : 0));
      for (let i = 0; i < n; i++) back.set(o.subarray(i * c, i * c + c), at[i] * c);
    }
    t = add(t, back); t = add(t, mlp(T, name, norm(T, name + '.n2', t, N, c), N, c));
  }
  return add(x, norm(T, `swins.${stage}.norm`, t, N, c));
}

/* ---------- convolutions, on the graphics chip ----------
   A grid of g^3 voxels with c channels is a buffer of vec4: voxel (x*g + y)*g + z, then channel group. */
async function createEngine(model) {
  const adapter = navigator.gpu && await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('This browser cannot use the graphics chip for calculations. Open the page in an up-to-date Chrome or Edge on a computer.');
  const need = P ** 3 * 16 * 4;
  if (adapter.limits.maxStorageBufferBindingSize < need || adapter.limits.maxBufferSize < need) throw new Error('This graphics chip is too small for the network. Try another computer.');
  const dev = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: need } }), T = unpackWeights(model), fixed = new Map(), pipes = new Map(), pool = new Map();
  let problem = null; dev.addEventListener('uncapturederror', e => { problem ??= e.error.message; }); dev.lost.then(e => { problem ??= 'The graphics chip stopped responding. ' + e.message; });
  const STORE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const take = size => pool.get(size)?.pop() || dev.createBuffer({ size, usage: STORE }), drop = b => { if (!pool.has(b.size)) pool.set(b.size, []); pool.get(b.size).push(b); };
  const keep = (key, make) => { if (!fixed.has(key)) { const v = make(), b = dev.createBuffer({ size: v.byteLength, usage: STORE }); dev.queue.writeBuffer(b, 0, v); fixed.set(key, b); } return fixed.get(key); };
  /* Loop sizes reach the chip as numbers in a uniform. Written into the code, Windows unrolls the loops and takes minutes to compile them. */
  const sizes = v => { const key = 'u' + v; if (!fixed.has(key)) { const b = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(b, 0, new Uint32Array(v)); fixed.set(key, b); } return fixed.get(key); };
  let rehearsal = false;                           // true: only prepare the programs, all at once, without running them
  async function run(code, buffers, groups, [l0, l1 = 0, l2 = 0], slabs = 1, parts = 1) {
    if (problem) throw new Error(problem);
    if (!pipes.has(code)) pipes.set(code, dev.createComputePipelineAsync({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } }));
    if (rehearsal) return;
    const pipe = await pipes.get(code);
    for (let s = 0; s < slabs * parts; s++) {      // long jobs go in slices, so the screen never freezes
      const list = [...buffers, sizes([(s % slabs) * groups[2] * 4, l0 + 256 * WIDE * Math.floor(s / slabs), l1, l2])], enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: list.map((buffer, binding) => ({ binding, resource: { buffer } })) }));
      pass.dispatchWorkgroups(...groups); pass.end(); dev.queue.submit([enc.finish()]);
    }
  }
  async function read(b) {
    const m = dev.createBuffer({ size: b.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), enc = dev.createCommandEncoder(); enc.copyBufferToBuffer(b, 0, m, 0, b.size); dev.queue.submit([enc.finish()]);
    await m.mapAsync(GPUMapMode.READ); const v = new Float32Array(m.getMappedRange()).slice(); m.destroy(); if (problem) throw new Error(problem); return v;
  }
  /* 4x4 blocks ordered by kernel position, input group, output group. value(out, in, k) reads the original weight. */
  const blocks = (co, ci, K, value) => { const v = new Float32Array(co * ci * K); let p = 0; for (let k = 0; k < K; k++) for (let a = 0; a < ci; a += 4) for (let b = 0; b < co; b += 4) for (let i = 0; i < 4; i++) for (let o = 0; o < 4; o++) v[p++] = value(b + o, a + i, k); return v; };
  const convW = (name, co, ci, K) => keep(name + '.w', () => { const w = T[name + '.weight']; return blocks(co, ci, K, (o, i, k) => w[(o * ci + i) * K + k]); });
  const biasB = (name, co) => keep(name + '.b', () => T[name + '.bias'] || new Float32Array(co));
  const range = n => Array.from({ length: n }, (_, i) => i), bind = list => [...list, ['uniform', 'u:vec4u']].map((d, i) => `@group(0) @binding(${i}) var<${d[0]}> ${d[1]};`).join('\n');
  const WIDE = 8, R = 'storage,read', RW = 'storage,read_write', V = ':array<vec4f>', M = ':array<mat4x4f>';

  /* 3D convolution. B holds the second half of the input channels when two grids are joined. */
  async function conv(name, A, B, g, ci, co, k, stride) {
    const IG = ci / 4, OG = co / 4, GA = B ? IG / 2 : IG, n = g / stride, out = take(n ** 3 * co * 4), pad = k >> 1, S = Math.min(OG, WIDE), sum = range(S).map(o => `s${o}+=W[b+${o}]*v;`).join('');
    const loop = (src, a, z, off) => `for(var i=${a};i<i32(${z});i++){let v=${src}[at*${GA}+i-${off}];let b=(k*${IG}+i)*${OG}+f;${sum}}`;
    await run(`${bind([[R, 'A' + V], ...(B ? [[R, 'B' + V]] : []), [R, 'W' + M], [R, 'bias' + V], [RW, 'O' + V]])}
@compute @workgroup_size(4,4,4) fn main(@builtin(global_invocation_id) q:vec3u){
 let p=vec3i(vec3u(q.z+u.x,q.y,q.x)); if(any(p>=vec3i(${n}))){return;}
 let f=i32(u.y>>8u); let K=i32(u.y&255u); ${range(S).map(o => `var s${o}=bias[f+${o}];`).join('')}
 for(var x=0;x<K;x++){for(var y=0;y<K;y++){for(var z=0;z<K;z++){
  let r=p*${stride}+vec3i(x,y,z)-${pad}; if(any(r<vec3i(0))||any(r>=vec3i(${g}))){continue;}
  let at=(r.x*${g}+r.y)*${g}+r.z; let k=(x*${k}+y)*${k}+z;
  ${loop('A', 0, 'u.z', 0)}${B ? loop('B', GA, 'u.w', GA) : ''}
 }}}
 let o=((p.x*${n}+p.y)*${n}+p.z)*${OG}+f; ${range(S).map(o => `O[o+${o}]=s${o};`).join('')}
}`, [A, ...(B ? [B] : []), convW(name, co, ci, k ** 3), biasB(name, co), out], n >= 32 ? [n / 4, n / 4, n / 16] : [Math.ceil(n / 4), Math.ceil(n / 4), Math.ceil(n / 4)], [k, GA, IG], n >= 32 ? 4 : 1, OG / S);
    return out;
  }
  /* Instance normalization in place, then (x + rest) through a leaky ReLU */
  async function normAct(name, X, rest, g, c) {
    const G = c / 4, rows = take(g * g * c * 8), stat = take(c * 8);
    await run(`${bind([[R, 'X' + V], [RW, 'S' + V]])}
@compute @workgroup_size(4,4,4) fn main(@builtin(global_invocation_id) q:vec3u){ if(q.x>=${g}u||q.y>=${g}u||q.z>=${G}u){return;} let r=q.x*${g}u+q.y; var a=vec4f(0); var b=vec4f(0);
 for(var z=0u;z<u.y;z++){let v=X[(r*${g}u+z)*${G}u+q.z]; a+=v; b+=v*v;} let o=(r*${G}u+q.z)*2u; S[o]=a; S[o+1]=b; }`, [X, rows], [Math.ceil(g / 4), Math.ceil(g / 4), Math.ceil(G / 4)], [g]);
    await run(`${bind([[R, 'S' + V], [RW, 'O' + V]])}
@compute @workgroup_size(4) fn main(@builtin(global_invocation_id) q:vec3u){ if(q.x>=${G}u){return;} var a=vec4f(0); var b=vec4f(0);
 for(var x=0u;x<u.y;x++){var c=vec4f(0); var d=vec4f(0); for(var y=0u;y<u.y;y++){let o=((x*${g}u+y)*${G}u+q.x)*2u; c+=S[o]; d+=S[o+1];} a+=c/${g * g}.; b+=d/${g * g}.;}
 let m=a/${g}.; O[q.x*2u]=m; O[q.x*2u+1]=1./sqrt(max(b/${g}.-m*m,vec4f(0))+1e-5); }`, [rows, stat], [Math.ceil(G / 4), 1, 1], [g]);
    await run(`${bind([[RW, 'X' + V], [R, 'S' + V], [R, 'w' + V], [R, 'b' + V], ...(rest ? [[R, 'Y' + V]] : [])])}
@compute @workgroup_size(4,4,4) fn main(@builtin(global_invocation_id) q:vec3u){ if(any(q>=vec3u(${g}))){return;} let p=((q.z*${g}u+q.y)*${g}u+q.x)*${G}u;
 for(var i=0u;i<u.y;i++){let v=(X[p+i]-S[i*2u])*S[i*2u+1]*w[i]+b[i]${rest ? '+Y[p+i]' : ''}; X[p+i]=select(v*.01,v,v>vec4f(0));} }`, [X, stat, keep(name + '.w', () => T[name + '.weight']), biasB(name, c), ...(rest ? [rest] : [])], Array(3).fill(Math.ceil(g / 4)), [G]);
    drop(rows); drop(stat);
  }
  async function block(name, A, B, g, ci, co) {
    const a = await conv(name + '.conv1', A, B, g, ci, co, 3, 1); await normAct(name + '.norm1', a, null, g, co);
    const b = await conv(name + '.conv2', a, null, g, co, co, 3, 1); drop(a);
    const rest = T[name + '.skip.weight'] ? await conv(name + '.skip', A, B, g, ci, co, 1, 1) : A;
    await normAct(name + '.norm2', b, rest, g, co); if (rest !== A) drop(rest); drop(A); if (B) drop(B); return b;
  }
  async function grow(name, A, g, ci, co) {       // transposed convolution, kernel 2, stride 2
    const IG = ci / 4, OG = co / 4, S = Math.min(OG, WIDE), n = g * 2, out = take(n ** 3 * co * 4);
    await run(`${bind([[R, 'A' + V], [R, 'W' + M], [R, 'bias' + V], [RW, 'O' + V]])}
@compute @workgroup_size(4,4,4) fn main(@builtin(global_invocation_id) q:vec3u){ if(any(q>=vec3u(${n}))){return;} let p=q.zyx; let r=p/2u; let e=p%2u; let k=(e.x*2u+e.y)*2u+e.z; let at=(r.x*${g}u+r.y)*${g}u+r.z;
 let f=u.y>>8u; ${range(S).map(o => `var s${o}=bias[f+${o}];`).join('')} for(var i=0u;i<(u.y&255u);i++){let v=A[at*${IG}u+i]; let b=(k*${IG}u+i)*${OG}u+f; ${range(S).map(o => `s${o}+=W[b+${o}]*v;`).join('')}}
 let o=((p.x*${n}u+p.y)*${n}u+p.z)*${OG}u+f; ${range(S).map(o => `O[o+${o}]=s${o};`).join('')} }`, [A, keep(name + '.w', () => { const w = T[name + '.weight']; return blocks(co, ci, 8, (o, i, k) => w[(i * co + o) * 8 + k]); }), biasB(name, co), out], Array(3).fill(n / 4), [IG], 1, OG / S);
    return out;
  }
  async function gate(name, E, D, g, c) {         // attention gate, writes over E
    const G = c / 4, H = c / 8, rest = keep(name + '.r', () => { const v = new Float32Array(c + 4); const a = T[name + '.enc.bias'], b = T[name + '.dec.bias']; for (let i = 0; i < c / 2; i++) { v[i] = a[i] + b[i]; v[c / 2 + i] = T[name + '.psi.weight'][i]; } v[c] = T[name + '.psi.bias'][0]; return v; });
    await run(`${bind([[RW, 'E' + V], [R, 'D' + V], [R, 'WE' + M], [R, 'WD' + M], [R, 'r' + V]])}
@compute @workgroup_size(4,4,4) fn main(@builtin(global_invocation_id) q:vec3u){ if(any(q>=vec3u(${g}))){return;} let p=((q.z*${g}u+q.y)*${g}u+q.x)*${G}u; var t:array<vec4f,${H}>; for(var j=0u;j<u.y;j++){t[j]=r[j];}
 for(var i=0u;i<u.z;i++){let e=E[p+i]; let d=D[p+i]; for(var j=0u;j<u.y;j++){t[j]+=WE[i*${H}u+j]*e+WD[i*${H}u+j]*d;}}
 var a=r[${2 * H}].x; for(var j=0u;j<u.y;j++){a+=dot(r[${H}u+j],max(t[j],vec4f(0)));} let s=1./(1.+exp(-a)); for(var i=0u;i<u.z;i++){E[p+i]*=s;} }`, [E, D, convW(name + '.enc', c / 2, c, 1), convW(name + '.dec', c / 2, c, 1), rest], Array(3).fill(g / 4), [H, G]);
  }
  async function onProcessor(b, f) { if (!rehearsal) dev.queue.writeBuffer(b, 0, f(await read(b))); }

  /* One cube: 128^3 voxels x 4 scans in, 128^3 x 4 regions out */
  return { adapter, async forward(x, step) {      // step(name) is only for testing: it reports each finished stage
    if (!pipes.size && !rehearsal) { rehearsal = true; try { await this.forward(x); } finally { rehearsal = false; } }
    const done = async n => { if (step) { await dev.queue.onSubmittedWorkDone(); step(n); } };
    let g = P, cur = take(x.byteLength); dev.queue.writeBuffer(cur, 0, x); cur = await block('stem', cur, null, g, 4, CH[0]); const skips = []; await done('stem');
    for (let i = 0; i < 4; i++) {
      skips.push(cur); const d = await conv(`downs.${i}`, cur, null, g, CH[i], CH[i + 1], 3, 2); g /= 2; cur = await block(`encs.${i}`, d, null, g, CH[i + 1], CH[i + 1]);
      if (T[`swins.${i}.norm.weight`]) await onProcessor(cur, v => swinStage(T, i, v, g, CH[i + 1]));
      await done('encoder ' + i);
    }
    if (T['context.pos']) await onProcessor(cur, v => globalTransformer(T, v, g, CH[4]));
    for (let i = 0; i < 4; i++) {
      const l = 3 - i, up = await grow(`ups.${i}`, cur, g, CH[l + 1], CH[l]); drop(cur); g *= 2;
      if (T[`gates.${i}.psi.weight`]) await gate(`gates.${i}`, skips[l], up, g, CH[l]);
      cur = await block(`decs.${i}`, skips[l], up, g, 2 * CH[l], CH[l]); await done('decoder ' + i);
    }
    const o = await conv('head', cur, null, g, CH[0], 4, 1, 1), v = rehearsal ? null : await read(o); drop(cur); drop(o); if (rehearsal) await Promise.all(pipes.values()); return v;
  }, close() { dev.destroy(); } };
}

/* ---------- reading NIfTI files ---------- */
async function readNifti(file) {
  let buf = await file.arrayBuffer(); const head = new Uint8Array(buf, 0, 2);
  if (head[0] === 0x1f && head[1] === 0x8b) buf = await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const bad = why => new Error(`${file.name} ${why}`); if (buf.byteLength < 352) throw bad('is not a NIfTI scan.');
  const d = new DataView(buf), le = d.getInt32(0, true) === 348; if (!le && d.getInt32(0, false) !== 348) throw bad('is not a NIfTI scan.');
  const i16 = o => d.getInt16(o, le), f32 = o => d.getFloat32(o, le), nd = i16(40), dims = [1, 2, 3].map(i => i16(40 + 2 * i));
  if (nd < 3 || dims.some(n => n < 16 || n > 1024) || (nd > 3 && i16(48) > 1)) throw bad('is not a single 3D scan.');
  const type = i16(70), kinds = { 2: ['getUint8', 1], 4: ['getInt16', 2], 8: ['getInt32', 4], 16: ['getFloat32', 4], 64: ['getFloat64', 8], 256: ['getInt8', 1], 512: ['getUint16', 2], 768: ['getUint32', 4] }[type]; if (!kinds) throw bad('uses a number format this page cannot read.');
  const [get, step] = kinds, start = f32(108) || 352, total = dims[0] * dims[1] * dims[2]; if (buf.byteLength < start + total * step) throw bad('is incomplete.');
  let slope = f32(112), inter = f32(116); if (!slope || !isFinite(slope) || !isFinite(inter)) { slope = 1; inter = 0; }

  // Voxel axes -> body axes, from the same fields nibabel uses
  const pix = [1, 2, 3].map(i => f32(76 + 4 * i)); let A;
  if (i16(254) > 0) A = [0, 1, 2].map(r => [0, 1, 2].map(c => f32(280 + 16 * r + 4 * c)));
  else if (i16(252) > 0) { const b = f32(256), c = f32(260), e = f32(264), a = Math.sqrt(Math.max(0, 1 - b * b - c * c - e * e)), z = [pix[0], pix[1], pix[2] * (f32(76) < 0 ? -1 : 1)];
    A = [[a * a + b * b - c * c - e * e, 2 * (b * c - a * e), 2 * (b * e + a * c)], [2 * (b * c + a * e), a * a + c * c - b * b - e * e, 2 * (c * e - a * b)], [2 * (b * e - a * c), 2 * (c * e + a * b), a * a + e * e - b * b - c * c]].map(r => r.map((v, k) => v * z[k])); }
  else A = [[-pix[0], 0, 0], [0, pix[1], 0], [0, 0, pix[2]]];
  const ml = Math.abs(A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])) / 1000;
  const size = [0, 1, 2].map(c => Math.hypot(A[0][c], A[1][c], A[2][c]) || 1), used = [], to = [], flip = [];
  for (let c = 0; c < 3; c++) { let best = -1; for (let r = 0; r < 3; r++) if (!used[r] && (best < 0 || Math.abs(A[r][c]) > Math.abs(A[best][c]))) best = r; used[best] = true; to[c] = best; flip[c] = A[best][c] < 0; }

  // Turn to right, front, top. Result index: x + X*(y + Y*z)
  const out = [0, 0, 0]; to.forEach((r, c) => { out[r] = dims[c]; }); const strideOut = [1, out[0], out[0] * out[1]], v = new Float32Array(total); let p = start;
  for (let k = 0; k < dims[2]; k++) for (let j = 0; j < dims[1]; j++) { const base = (flip[2] ? dims[2] - 1 - k : k) * strideOut[to[2]] + (flip[1] ? dims[1] - 1 - j : j) * strideOut[to[1]];
    for (let i = 0; i < dims[0]; i++, p += step) { const x = d[get](p, le) * slope + inter; v[base + (flip[0] ? dims[0] - 1 - i : i) * strideOut[to[0]]] = isFinite(x) ? x : 0; } }
  return { v, dims: out, ml, mm: to.map((_, r) => size[to.indexOf(r)]) };
}

/* ---------- which file is which ---------- */
const ALIAS = { flair: 'flair', t2f: 'flair', t1ce: 't1ce', t1gd: 't1ce', t1c: 't1ce', t1n: 't1', t1: 't1', t2w: 't2', t2: 't2', segm: 'seg', seg: 'seg' };
const kind = name => { const m = /(?:^|[_\-. ])(flair|t1ce|t1gd|t1c|t1n|t1|t2f|t2w|t2|segm|seg)$/i.exec(name.replace(/\.nii(\.gz)?$/i, '')); return m ? ALIAS[m[1].toLowerCase()] : null; };

/* ---------- smooth surface of one part, for the 3D view ---------- */
function surface(inside, [X, Y, Z]) {
  let lo = [X, Y, Z], hi = [-1, -1, -1], count = 0;
  for (let z = 0, i = 0; z < Z; z++) for (let y = 0; y < Y; y++) for (let x = 0; x < X; x++, i++) if (inside(i)) { count++; const p = [x, y, z]; for (let a = 0; a < 3; a++) { if (p[a] < lo[a]) lo[a] = p[a]; if (p[a] > hi[a]) hi[a] = p[a]; } }
  if (count < 8) return null;
  lo = lo.map(v => v - 3); const n = hi.map((v, a) => v + 4 - lo[a]), st = [1, n[0], n[0] * n[1]]; let f = new Float32Array(n[0] * n[1] * n[2]);
  for (let z = 3; z < n[2] - 3; z++) for (let y = 3; y < n[1] - 3; y++) for (let x = 3; x < n[0] - 3; x++) if (inside(x + lo[0] + X * (y + lo[1] + Y * (z + lo[2])))) f[x + n[0] * (y + n[1] * z)] = 1;
  for (const s of st) { const o = new Float32Array(f.length); for (let i = s; i < f.length - s; i++) o[i] = (f[i - s] + 2 * f[i] + f[i + s]) / 4; f = o; }
  const L = .42, id = new Int32Array(f.length).fill(-1), pos = [], tri = [];
  for (let z = 0; z < n[2] - 1; z++) for (let y = 0; y < n[1] - 1; y++) for (let x = 0; x < n[0] - 1; x++) {
    const i = x + n[0] * (y + n[1] * z), sum = [0, 0, 0]; let hits = 0;
    for (let a = 0; a < 3; a++) for (let q = 0; q < 4; q++) { const b = (a + 1) % 3, c = (a + 2) % 3, u = q & 1, w = q >> 1, j = i + u * st[b] + w * st[c], p = f[j], r = f[j + st[a]]; if (p > L === r > L) continue; sum[a] += (L - p) / (r - p); sum[b] += u; sum[c] += w; hits++; }
    if (hits) { id[i] = pos.length / 3; pos.push(x + lo[0] + sum[0] / hits + .5, y + lo[1] + sum[1] / hits + .5, z + lo[2] + sum[2] / hits + .5); }
  }
  for (let z = 1; z < n[2] - 1; z++) for (let y = 1; y < n[1] - 1; y++) for (let x = 1; x < n[0] - 1; x++) for (let a = 0, i = x + n[0] * (y + n[1] * z); a < 3; a++) {
    const on = f[i] > L; if (on === f[i + st[a]] > L) continue; const b = st[(a + 1) % 3], c = st[(a + 2) % 3], q = [id[i], id[i - b], id[i - b - c], id[i - c]]; if (!on) q.reverse(); tri.push(q[0], q[1], q[2], q[0], q[2], q[3]);
  }
  return pos.length ? { v: new Float32Array(pos), t: new Uint32Array(tri) } : null;
}

/* ---------- the whole job ---------- */
const rint = v => { const r = Math.round(v); return Math.abs(v % 1) === .5 && r % 2 ? r - 1 : r; };          // halves go to the even number, as in NumPy
const starts = n => { if (n <= P) return [0]; const s = []; for (let i = 0; i < n - P; i += P / 2) s.push(i); return [...s, n - P]; };
const WEIGHT = Float32Array.from({ length: P }, (_, i) => Math.exp(-.5 * ((i - (P - 1) / 2) / (P / 8)) ** 2));
const pause = () => new Promise(r => setTimeout(r));
let engine = null, engineFor = null;

async function analyse(files, modelName, tell = () => {}) {
  const missing = MODS.filter(m => !files[m]); if (missing.length) throw new Error('All four scan types are needed.');
  const model = models.get(modelName); if (!model) throw new Error('The network file did not load.');
  tell('Reading the scans', 0); const raw = {}; for (const m of [...MODS, 'seg']) if (files[m]) { raw[m] = await readNifti(files[m]); await pause(); }
  const full = raw.flair.dims, notes = [], [X, Y, Z] = full, N = X * Y * Z;
  for (const m in raw) if (raw[m].dims.join() !== full.join()) throw new Error(`${files[m].name} has a different size from the FLAIR scan. The files must belong to the same patient and be aligned.`);
  let lo = [X, Y, Z], hi = [0, 0, 0], filled = 0; const brainAt = i => raw.flair.v[i] !== 0 || raw.t1.v[i] !== 0 || raw.t1ce.v[i] !== 0 || raw.t2.v[i] !== 0;
  for (let z = 0, i = 0; z < Z; z++) for (let y = 0; y < Y; y++) for (let x = 0; x < X; x++, i++) if (brainAt(i)) { filled++; if (x < lo[0]) lo[0] = x; if (y < lo[1]) lo[1] = y; if (z < lo[2]) lo[2] = z; if (x >= hi[0]) hi[0] = x + 1; if (y >= hi[1]) hi[1] = y + 1; if (z >= hi[2]) hi[2] = z + 1; }
  if (!filled) throw new Error('These scans are empty.');
  if (filled > .6 * N) notes.push('The skull or background does not look removed, so expect a wrong result.');
  if (raw.flair.mm.some(s => Math.abs(s - 1) > .15)) notes.push('The scan is not in 1 mm steps like the training data, so expect a worse result.');
  const [bx, by, bz] = hi.map((v, a) => v - lo[a]), at = (x, y, z) => x + lo[0] + X * (y + lo[1] + Y * (z + lo[2])), count = bx * by * bz, img = new Float32Array(4 * count);     // order of img: x, y, z, scan
  for (let c = 0; c < 4; c++) { const v = raw[MODS[c]].v; let n = 0, m = 0, s = 0;
    for (let i = 0; i < N; i++) if (v[i] !== 0) { n++; m += v[i]; } if (!n) throw new Error(`${files[MODS[c]].name} is empty.`); m /= n; for (let i = 0; i < N; i++) if (v[i] !== 0) s += (v[i] - m) ** 2; s = Math.sqrt(s / n) + 1e-6;
    for (let x = 0, p = c; x < bx; x++) for (let y = 0; y < by; y++) for (let z = 0; z < bz; z++, p += 4) { const r = v[at(x, y, z)]; if (r === 0) continue; const e = Math.fround(Math.min(5, Math.max(-5, (r - m) / s))); img[p] = e === 0 ? 0 : (rint(e * LEVELS) || 1) / LEVELS; } }

  if (engineFor !== modelName) { engine?.close(); engine = null; tell('Starting the graphics chip', 0); await pause(); engine = await createEngine(model); engineFor = modelName; }
  const spots = starts(bx).flatMap(a => starts(by).flatMap(b => starts(bz).map(c => [a, b, c]))), total = new Float32Array(4 * count), norm = new Float32Array(count), t0 = performance.now();
  try {
    for (let s = 0; s < spots.length; s++) {
      tell(`Looking at part ${s + 1} of ${spots.length}`, s / spots.length); const [a, b, c] = spots[s], cube = new Float32Array(4 * P ** 3), ex = Math.min(P, bx - a), ey = Math.min(P, by - b), ez = Math.min(P, bz - c);
      for (let x = 0; x < ex; x++) for (let y = 0; y < ey; y++) { const p = 4 * (((a + x) * by + b + y) * bz + c); cube.set(img.subarray(p, p + 4 * ez), 4 * ((x * P + y) * P)); }
      const o = await engine.forward(cube);
      for (let x = 0; x < ex; x++) for (let y = 0; y < ey; y++) for (let z = 0; z < ez; z++) { const w = Math.max(.001, WEIGHT[x] * WEIGHT[y] * WEIGHT[z]), p = ((a + x) * by + b + y) * bz + c + z, q = 4 * ((x * P + y) * P + z); norm[p] += w; for (let r = 0; r < 4; r++) total[4 * p + r] += o[q + r] * w; }
      await pause();
    }
  } catch (e) { engine?.close(); engine = engineFor = null; throw e; }
  tell('Drawing the result', 1); await pause(); const seconds = (performance.now() - t0) / 1000;

  // The viewer keeps a 2-voxel border around the brain
  const from = lo.map(v => Math.max(0, v - 2)), dims = hi.map((v, a) => Math.min(full[a], v + 2) - from[a]), [VX, VY, VZ] = dims, n = VX * VY * VZ, off = lo.map((v, a) => v - from[a]);
  const vol = { pred: new Uint8Array(n), expert: new Uint8Array(n), unc: new Uint8Array(n), t1ce: new Uint8Array(n), flair: new Uint8Array(n) }, region = new Uint8Array(n);
  for (const m of ['t1ce', 'flair']) { const v = raw[m].v, all = new Float32Array(filled); let k = 0; for (let i = 0; i < N; i++) if (brainAt(i)) all[k++] = v[i]; all.sort(); const a = all[Math.floor(.005 * (filled - 1))], b = all[Math.floor(.997 * (filled - 1))];
    for (let z = 0, i = 0; z < VZ; z++) for (let y = 0; y < VY; y++) for (let x = 0; x < VX; x++, i++) { const j = x + from[0] + X * (y + from[1] + Y * (z + from[2])); if (brainAt(j)) { vol[m][i] = Math.max(0, Math.min(1, (v[j] - a) / (b - a || 1))) * 255; vol.pred[i] = vol.expert[i] = 1; } } }
  for (let x = 0, p = 0; x < bx; x++) for (let y = 0; y < by; y++) for (let z = 0; z < bz; z++, p++) {
    const i = x + off[0] + VX * (y + off[1] + VY * (z + off[2])), on = [0, 1, 2, 3].map(r => total[4 * p + r] / norm[p]); let l = 0, doubt = 0;
    if (on[3] > 0) l = 4; if (on[0] > 0) l = 2; if (on[1] > 0) l = 1; if (on[2] > 0) l = 3; if (l) vol.pred[i] = l + 1; for (let r = 0; r < 4; r++) if (on[r] > 0) region[i] |= 1 << r;
    if (vol.expert[i]) { for (let r = 0; r < 4; r++) { const q = Math.min(1 - 1e-6, Math.max(1e-6, 1 / (1 + Math.exp(-on[r] / model.temperature[r])))); doubt = Math.max(doubt, -(q * Math.log2(q) + (1 - q) * Math.log2(1 - q))); } vol.unc[i] = rint(doubt * 31) * 8; }
  }
  let dice = null;
  if (raw.seg) {
    const s = raw.seg.v, seen = new Set(); for (let i = 0; i < N; i++) if (s[i] > 0) seen.add(Math.round(s[i])); const old = seen.has(4) && !seen.has(3) && /SSA/i.test(files.seg.name), a = [0, 0, 0, 0], b = [0, 0, 0, 0], both = [0, 0, 0, 0];
    if ([...seen].some(l => l > 4)) throw new Error(`${files.seg.name} does not use the BraTS labels.`);
    for (let z = 0, i = 0; z < VZ; z++) for (let y = 0; y < VY; y++) for (let x = 0; x < VX; x++, i++) { let l = Math.round(s[x + from[0] + X * (y + from[1] + Y * (z + from[2]))]); if (old && l === 4) l = 3; if (l > 0) vol.expert[i] = l + 1;
      const e = [l >= 1 && l <= 3, l === 1 || l === 3, l === 3, l === 4]; for (let r = 0; r < 4; r++) { const q = region[i] >> r & 1; a[r] += q; b[r] += e[r]; both[r] += q && e[r]; } }
    dice = Object.fromEntries(REGIONS.map((r, k) => [r, a[k] + b[k] ? 2 * both[k] / (a[k] + b[k]) : 1]));
  }
  const is = { wt: l => l > 1 && l < 5, nc: l => l === 2, et: l => l === 4, rc: l => l === 5 }, mesh = {}, ml = {}, best = [0, 1, 2].map(a => new Uint32Array(dims[a]));
  for (const by of ['pred', 'expert']) { mesh[by] = {}; ml[by] = {}; for (const p in is) { let k = 0; const v = vol[by]; for (let i = 0; i < n; i++) if (is[p](v[i])) k++; ml[by][p] = k * raw.flair.ml; mesh[by][p] = surface(i => is[p](v[i]), dims); await pause(); } }
  for (let z = 0, i = 0; z < VZ; z++) for (let y = 0; y < VY; y++) for (let x = 0; x < VX; x++, i++) if (vol.pred[i] > 1) { best[0][x]++; best[1][y]++; best[2][z]++; }
  return { dims, scale: Math.max(...dims), vol, mesh, ml, dice, notes, seconds, windows: spots.length, best: best.map((v, a) => { const m = v.reduce((p, q) => Math.max(p, q), 0); return m ? v.indexOf(m) : dims[a] >> 1; }) };
}
window.TumorReader = { analyse, kind, createEngine, models, MODS };
})();
