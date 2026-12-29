// 背景執行緒：ISNet 去背（1024×1024 遮罩）與 MobileSAM 點選主體。兩個模型各自要用才載入。
let ort, bytes, session, engine, enc, dec, fdet, fmesh, fill, whoS, hdet, hmark, cap = 65536;
// ONNX Runtime 固定要求 4 GB 共享記憶體，iPhone 會拒絕（RangeError）；改成依裝置設上限，被拒就減半再試。
{
  const M = WebAssembly.Memory;
  WebAssembly.Memory = new Proxy(M, { construct(t, [d]) {
    if (!d.shared) return new t(d);
    for (let max = Math.max(d.initial, Math.min(d.maximum, cap)); ; max = Math.max(d.initial, max >> 1)) {
      try { return new t({ ...d, maximum: max }); } catch (e) { if (max <= 6144) throw e; }
    }
  } });
}
const opt = ep => ({ executionProviders: [ep], extra: { session: { disable_quant_qdq: '1' } } });
async function open(ep) { session = await ort.InferenceSession.create(bytes, opt(ep)); engine = ep; }
async function infer(x) {
  const r = await session.run({ input_image: new ort.Tensor('float32', x, [1, 3, 1024, 1024]) });
  const d = await r.output_image.getData(), out = new Uint8Array(1048576);
  for (let i = 0; i < out.length; i++) {
    const v = d[i];
    if (!(v >= -0.01 && v <= 1.01)) throw Error('bad output');
    out[i] = Math.max(0, Math.min(255, v * 255 + .5));
  }
  r.output_image.dispose?.();
  return out;
}
// all：回傳同一點的 4 種範圍（各 256×256）與各自的把握程度
const ALL = ['/Reshape_5_output_0', '/iou_prediction_head/layers.2/Gemm_output_0'];
async function decode(m, all) {
  if (m.box) m.pts = [[m.box[0], m.box[1], 2], [m.box[2], m.box[3], 3]];
  const n = m.pts.length + (m.box ? 0 : 1), xy = new Float32Array(n * 2), lab = new Float32Array(n).fill(-1);
  m.pts.forEach((p, i) => { xy[i * 2] = p[0]; xy[i * 2 + 1] = p[1]; lab[i] = p[2]; });
  const T = (d, s) => new ort.Tensor('float32', d, s);
  const r = await dec.run({ image_embeddings: T(m.emb, [1, 256, 64, 64]), point_coords: T(xy, [1, n, 2]), point_labels: T(lab, [1, n]),
    mask_input: T(m.prev || new Float32Array(65536), [1, 1, 256, 256]), has_mask_input: T(new Float32Array([m.prev ? 1 : 0]), [1]),
    orig_im_size: T(new Float32Array([1024, 1024]), [2]) }, all ? ALL : ['low_res_masks']);
  if (all) { const o = new Float32Array(4 * 65536 + 4); o.set(r[ALL[0]].data); o.set(r[ALL[1]].data, 4 * 65536); return o; }
  return new Float32Array(r.low_res_masks.data);
}
onmessage = async ({ data: m }) => {
  try {
    let out;
    if (m.type === 'init') {
      cap = m.cap;
      // lite：只有 CPU 的精簡版。Safari 系列跑含顯示卡功能的版本會卡死，手機也用這版（下載小一半）
      const cdn = '__LIB__';
      ort = m.lite ? await import(cdn + 'ort.wasm.min.mjs') : await import(cdn + 'ort.webgpu.bundle.min.mjs');
      if (m.lite) ort.env.wasm.wasmPaths = { mjs: cdn + 'ort-wasm-simd-threaded.mjs' };
      ort.env.wasm.numThreads = 1; ort.env.wasm.wasmBinary = m.wasm; ort.env.logLevel = 'error';
      out = 'ready';
    } else if (m.type === 'net-init') {
      bytes = new Uint8Array(m.model);
      let gpu = false;
      if (!m.cpu) try { const a = await navigator.gpu?.requestAdapter(); gpu = !!a && !a.info?.isFallbackAdapter; } catch {}
      try { await open(gpu ? 'webgpu' : 'wasm'); } catch (e) { if (!gpu) throw e; await open('wasm'); }
      if (engine === 'wasm') bytes = null;
      out = engine;
    } else if (m.type === 'pick-init') {
      enc = await ort.InferenceSession.create(new Uint8Array(m.enc), opt('wasm'));
      dec = await ort.InferenceSession.create(new Uint8Array(m.dec), opt('wasm'));
      out = 'ok';
    } else if (m.type === 'pick-image') {
      const r = await enc.run({ input_image: new ort.Tensor('float32', m.x, [m.h, m.w, 3]) });
      out = new Float32Array(r.image_embeddings.data);
    } else if (m.type === 'face-init') {
      fdet = await ort.InferenceSession.create(new Uint8Array(m.det), { executionProviders: ['wasm'] });
      fmesh = await ort.InferenceSession.create(new Uint8Array(m.mesh), { executionProviders: ['wasm'] });
      out = 'ok';
    } else if (m.type === 'face-det') {
      const r = await fdet.run({ x: new ort.Tensor('float32', m.x, [1, 3, 128, 128]) });
      out = new Float32Array(896 * 17); out.set(r.reg.data); out.set(r.cls.data, 896 * 16);
    } else if (m.type === 'face-mesh') {
      const r = await fmesh.run({ x: new ort.Tensor('float32', m.x, [1, 3, 192, 192]) });
      out = new Float32Array(1405); out.set(r.pts.data); out[1404] = r.flag.data[0];
    } else if (m.type === 'hand-init') {
      hdet = await ort.InferenceSession.create(new Uint8Array(m.det), { executionProviders: ['wasm'] });
      hmark = await ort.InferenceSession.create(new Uint8Array(m.mark), { executionProviders: ['wasm'] });
      out = 'ok';
    } else if (m.type === 'hand-det') {
      const r = await hdet.run({ x: new ort.Tensor('float32', m.x, [1, 3, 192, 192]) });
      out = new Float32Array(2016 * 19); out.set(r.reg.data); out.set(r.cls.data, 2016 * 18);
    } else if (m.type === 'hand-mark') {
      const r = await hmark.run({ x: new ort.Tensor('float32', m.x, [1, 3, 224, 224]) });
      out = new Float32Array(64); out.set(r.pts.data); out[63] = r.flag.data[0];
    } else if (m.type === 'who-init') {
      whoS = await ort.InferenceSession.create(new Uint8Array(m.model), { executionProviders: ['wasm'] });
      out = 'ok';
    } else if (m.type === 'who') {
      const r = await whoS.run({ [whoS.inputNames[0]]: new ort.Tensor('float32', m.x, [1, 3, 416, 416]) });
      out = new Float32Array(r[whoS.outputNames[0]].data);
    } else if (m.type === 'fill-init') {
      fill = await ort.InferenceSession.create(new Uint8Array(m.model), { executionProviders: ['wasm'] });
      out = 'ok';
    } else if (m.type === 'fill') {
      const r = await fill.run({ x: new ort.Tensor('float32', m.x, [1, 4, 512, 512]) });
      out = new Float32Array(r.y.data);
    } else if (m.type === 'pick') out = await decode(m);
    else if (m.type === 'sizes') out = await decode(m, true);
    else {
      try { out = await infer(m.x); }
      catch (e) { if (engine !== 'webgpu') throw e; await open('wasm'); out = await infer(m.x); }
    }
    postMessage({ id: m.id, out }, out.buffer ? [out.buffer] : []);
  } catch (e) { postMessage({ id: m.id, error: String(e?.message ?? e) }); }
};
