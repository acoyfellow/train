const INPUT_DIM = 256;
const HIDDEN_DIM = 64;
const NUM_CLASSES = 4;
const PERT_STRIDE = HIDDEN_DIM + INPUT_DIM + HIDDEN_DIM + NUM_CLASSES + HIDDEN_DIM + NUM_CLASSES;
const MAX_BATCH = 64;

const WGSL_SOURCE = `
struct Params {
  count: u32,
  batchSize: u32,
  sigma: f32,
  pad: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> ys: array<u32>;
@group(0) @binding(3) var<storage, read> w1: array<f32>;
@group(0) @binding(4) var<storage, read> b1: array<f32>;
@group(0) @binding(5) var<storage, read> w2: array<f32>;
@group(0) @binding(6) var<storage, read> b2: array<f32>;
@group(0) @binding(7) var<storage, read> pert: array<f32>;
@group(0) @binding(8) var<storage, read_write> losses: array<f32>;
@group(0) @binding(9) var<storage, read_write> rewards: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn eval_examples(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  let b = gid.y;
  if (n >= params.count || b >= params.batchSize) {
    return;
  }
  let pBase = b * 456u;
  let u1Off = pBase;
  let v1Off = pBase + 64u;
  let db1Off = pBase + 320u;
  let u2Off = pBase + 384u;
  let v2Off = pBase + 388u;
  let db2Off = pBase + 452u;
  let xBase = n * 256u;

  var v1DotX: f32 = 0.0;
  for (var c: u32 = 0u; c < 256u; c = c + 1u) {
    v1DotX = v1DotX + pert[v1Off + c] * xs[xBase + c];
  }
  let s1Proj = params.sigma * v1DotX;

  var hidden: array<f32, 64>;
  for (var r: u32 = 0u; r < 64u; r = r + 1u) {
    var acc: f32 = b1[r] + params.sigma * pert[db1Off + r] + s1Proj * pert[u1Off + r];
    let wBase = r * 256u;
    for (var c: u32 = 0u; c < 256u; c = c + 1u) {
      acc = acc + w1[wBase + c] * xs[xBase + c];
    }
    hidden[r] = max(0.0, acc);
  }

  var v2DotH: f32 = 0.0;
  for (var c: u32 = 0u; c < 64u; c = c + 1u) {
    v2DotH = v2DotH + pert[v2Off + c] * hidden[c];
  }
  let s2Proj = params.sigma * v2DotH;

  var logits: array<f32, 4>;
  var maxLogit: f32 = -1e30;
  for (var r: u32 = 0u; r < 4u; r = r + 1u) {
    var acc: f32 = b2[r] + params.sigma * pert[db2Off + r] + s2Proj * pert[u2Off + r];
    let wBase = r * 64u;
    for (var c: u32 = 0u; c < 64u; c = c + 1u) {
      acc = acc + w2[wBase + c] * hidden[c];
    }
    logits[r] = acc;
    if (acc > maxLogit) {
      maxLogit = acc;
    }
  }

  var sumExp: f32 = 0.0;
  for (var r: u32 = 0u; r < 4u; r = r + 1u) {
    sumExp = sumExp + exp(logits[r] - maxLogit);
  }
  let lbl = ys[n];
  let loss = -(logits[lbl] - maxLogit - log(sumExp));
  losses[b * params.count + n] = loss;
}

@compute @workgroup_size(1, 1, 1)
fn reduce_rewards(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.batchSize) {
    return;
  }
  var total: f32 = 0.0;
  let base = b * params.count;
  for (var n: u32 = 0u; n < params.count; n = n + 1u) {
    total = total + losses[base + n];
  }
  rewards[b] = -(total / f32(params.count));
}
`;

export async function createWebGpuEvaluator(dataset) {
  if (!navigator.gpu) {
    throw new Error('WebGPU not available in this browser context');
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    throw new Error('No WebGPU adapter available');
  }
  const device = await adapter.requestDevice();
  const adapterInfo = adapter.info
    ? {
        vendor: adapter.info.vendor ?? '',
        architecture: adapter.info.architecture ?? '',
        device: adapter.info.device ?? '',
        description: adapter.info.description ?? '',
      }
    : { vendor: 'unknown', architecture: 'unknown', device: '', description: '' };

  const count = dataset.count;
  const xFlat = new Float32Array(count * INPUT_DIM);
  for (let n = 0; n < count; n += 1) {
    xFlat.set(dataset.features[n], n * INPUT_DIM);
  }
  const yFlat = new Uint32Array(dataset.labels);

  const makeStorage = (byteLength, usage) =>
    device.createBuffer({
      size: Math.max(16, Math.ceil(byteLength / 4) * 4),
      usage,
    });

  const paramsBuf = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const xBuf = makeStorage(xFlat.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const yBuf = makeStorage(yFlat.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const w1Buf = makeStorage(HIDDEN_DIM * INPUT_DIM * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const b1Buf = makeStorage(HIDDEN_DIM * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const w2Buf = makeStorage(NUM_CLASSES * HIDDEN_DIM * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const b2Buf = makeStorage(NUM_CLASSES * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const pertBuf = makeStorage(MAX_BATCH * PERT_STRIDE * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const lossesBuf = makeStorage(MAX_BATCH * count * 4, GPUBufferUsage.STORAGE);
  const rewardsBuf = makeStorage(MAX_BATCH * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const readBuf = makeStorage(MAX_BATCH * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

  device.queue.writeBuffer(xBuf, 0, xFlat);
  device.queue.writeBuffer(yBuf, 0, yFlat);

  const module = device.createShaderModule({ code: WGSL_SOURCE });
  const evalPipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: 'eval_examples' },
  });
  const reducePipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: 'reduce_rewards' },
  });

  const bindEntries = [
    { binding: 0, resource: { buffer: paramsBuf } },
    { binding: 1, resource: { buffer: xBuf } },
    { binding: 2, resource: { buffer: yBuf } },
    { binding: 3, resource: { buffer: w1Buf } },
    { binding: 4, resource: { buffer: b1Buf } },
    { binding: 5, resource: { buffer: w2Buf } },
    { binding: 6, resource: { buffer: b2Buf } },
    { binding: 7, resource: { buffer: pertBuf } },
    { binding: 8, resource: { buffer: lossesBuf } },
    { binding: 9, resource: { buffer: rewardsBuf } },
  ];
  const evalBindGroup = device.createBindGroup({
    layout: evalPipeline.getBindGroupLayout(0),
    entries: bindEntries.filter((e) => e.binding !== 9),
  });
  const reduceBindGroup = device.createBindGroup({
    layout: reducePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 8, resource: { buffer: lossesBuf } },
      { binding: 9, resource: { buffer: rewardsBuf } },
    ],
  });

  const pertStage = new Float32Array(MAX_BATCH * PERT_STRIDE);

  function syncWeights(weights) {
    device.queue.writeBuffer(w1Buf, 0, weights.w1);
    device.queue.writeBuffer(b1Buf, 0, weights.b1);
    device.queue.writeBuffer(w2Buf, 0, weights.w2);
    device.queue.writeBuffer(b2Buf, 0, weights.b2);
  }

  async function evalBatch(seeds, sigma, sampleRank1) {
    const batchSize = seeds.length;
    if (batchSize === 0) return [];
    if (batchSize > MAX_BATCH) {
      throw new Error(`batchSize ${batchSize} exceeds MAX_BATCH ${MAX_BATCH}`);
    }
    for (let b = 0; b < batchSize; b += 1) {
      const p = sampleRank1(seeds[b]);
      const base = b * PERT_STRIDE;
      pertStage.set(p.u1, base);
      pertStage.set(p.v1, base + 64);
      pertStage.set(p.db1, base + 320);
      pertStage.set(p.u2, base + 384);
      pertStage.set(p.v2, base + 388);
      pertStage.set(p.db2, base + 452);
    }
    const paramsRaw = new ArrayBuffer(16);
    const dv = new DataView(paramsRaw);
    dv.setUint32(0, count, true);
    dv.setUint32(4, batchSize, true);
    dv.setFloat32(8, sigma, true);
    dv.setFloat32(12, 0, true);

    device.queue.writeBuffer(paramsBuf, 0, paramsRaw);
    device.queue.writeBuffer(pertBuf, 0, pertStage.subarray(0, batchSize * PERT_STRIDE));

    const encoder = device.createCommandEncoder();
    const pass1 = encoder.beginComputePass();
    pass1.setPipeline(evalPipeline);
    pass1.setBindGroup(0, evalBindGroup);
    pass1.dispatchWorkgroups(Math.ceil(count / 64), batchSize, 1);
    pass1.end();

    const pass2 = encoder.beginComputePass();
    pass2.setPipeline(reducePipeline);
    pass2.setBindGroup(0, reduceBindGroup);
    pass2.dispatchWorkgroups(batchSize, 1, 1);
    pass2.end();

    encoder.copyBufferToBuffer(rewardsBuf, 0, readBuf, 0, batchSize * 4);
    device.queue.submit([encoder.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ, 0, batchSize * 4);
    const view = new Float32Array(readBuf.getMappedRange(0, batchSize * 4));
    const rewards = Array.from(view);
    readBuf.unmap();
    return rewards;
  }

  return { adapterInfo, syncWeights, evalBatch };
}
