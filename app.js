const canvas = document.getElementById("surface");
const ctx = canvas.getContext("2d");
const lrEl = document.getElementById("lr");
const epochsEl = document.getElementById("epochs");
const hiddenEl = document.getElementById("hidden");
const epochEl = document.getElementById("epoch");
const lossEl = document.getElementById("loss");
const accEl = document.getElementById("acc");

const data = [
  { x: [0, 0], y: 0 },
  { x: [0, 1], y: 1 },
  { x: [1, 0], y: 1 },
  { x: [1, 1], y: 0 }
];

let net;
let epoch = 0;
let running = true;

function rnd() {
  return (Math.random() * 2 - 1) * 0.8;
}

function sig(x) {
  return 1 / (1 + Math.exp(-x));
}

function dsig(y) {
  return y * (1 - y);
}

function initNet() {
  const h = Number(hiddenEl.value);
  net = {
    h,
    w1: Array.from({ length: h }, () => [rnd(), rnd()]),
    b1: Array.from({ length: h }, () => rnd()),
    w2: Array.from({ length: h }, () => rnd()),
    b2: rnd()
  };
  epoch = 0;
}

function forward(x) {
  const hOut = [];
  for (let i = 0; i < net.h; i += 1) {
    const z = x[0] * net.w1[i][0] + x[1] * net.w1[i][1] + net.b1[i];
    hOut.push(sig(z));
  }

  let outZ = net.b2;
  for (let i = 0; i < net.h; i += 1) outZ += hOut[i] * net.w2[i];
  const out = sig(outZ);
  return { hOut, out };
}

function trainStep() {
  const lr = Number(lrEl.value);
  let loss = 0;

  data.forEach((sample) => {
    const { hOut, out } = forward(sample.x);
    const err = out - sample.y;
    loss += err * err;

    const dOut = 2 * err * dsig(out);

    const oldW2 = [...net.w2];

    for (let i = 0; i < net.h; i += 1) {
      net.w2[i] -= lr * dOut * hOut[i];
    }
    net.b2 -= lr * dOut;

    for (let i = 0; i < net.h; i += 1) {
      const dHi = dOut * oldW2[i] * dsig(hOut[i]);
      net.w1[i][0] -= lr * dHi * sample.x[0];
      net.w1[i][1] -= lr * dHi * sample.x[1];
      net.b1[i] -= lr * dHi;
    }
  });

  epoch += 1;
  return loss / data.length;
}

function evaluate() {
  let correct = 0;
  data.forEach((s) => {
    const pred = forward(s.x).out >= 0.5 ? 1 : 0;
    if (pred === s.y) correct += 1;
  });
  return (correct / data.length) * 100;
}

function drawSurface() {
  const w = canvas.width;
  const h = canvas.height;
  const img = ctx.createImageData(w, h);
  const d = img.data;

  for (let py = 0; py < h; py += 1) {
    for (let px = 0; px < w; px += 1) {
      const x = px / w;
      const y = 1 - py / h;
      const p = forward([x, y]).out;

      const i = (py * w + px) * 4;
      d[i] = Math.round(60 + p * 180);
      d[i + 1] = Math.round(80 + p * 120);
      d[i + 2] = Math.round(220 - p * 150);
      d[i + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);

  data.forEach((s) => {
    const px = s.x[0] * w;
    const py = (1 - s.x[1]) * h;
    ctx.beginPath();
    ctx.fillStyle = s.y ? "#fff2a8" : "#0f1a2b";
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.arc(px, py, 9, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  });
}

function tick() {
  let loss = 0;
  if (running) {
    const ept = Number(epochsEl.value);
    for (let i = 0; i < ept; i += 1) loss = trainStep();
  }

  drawSurface();
  epochEl.textContent = String(epoch);
  lossEl.textContent = loss.toFixed(5);
  accEl.textContent = `${evaluate().toFixed(0)}%`;

  requestAnimationFrame(tick);
}

document.getElementById("toggle").addEventListener("click", (e) => {
  running = !running;
  e.target.textContent = running ? "Pause" : "Resume";
});

document.getElementById("step").addEventListener("click", () => {
  for (let i = 0; i < 200; i += 1) trainStep();
});

document.getElementById("reset").addEventListener("click", initNet);
hiddenEl.addEventListener("input", initNet);

initNet();
requestAnimationFrame(tick);
