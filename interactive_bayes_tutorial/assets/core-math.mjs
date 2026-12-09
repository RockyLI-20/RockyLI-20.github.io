export function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) sum += a[i] * b[i];
  return sum;
}

export function softplus(x) {
  return Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));
}

export function logistic(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const exp = Math.exp(x);
  return exp / (1 + exp);
}

export function stirlingCorrection(x) {
  const inv = 1 / x;
  const square = inv * inv;
  return inv * (1 / 12 - square * (1 / 360 - square * (1 / 1260 - square * (1 / 1680 - square / 1188))));
}

export function logGamma(x) {
  let shift = 0;
  for (; x < 10; x += 1) shift -= Math.log(x);
  return shift + (x - 0.5) * Math.log(x) - x + Math.log(2 * Math.PI) / 2 + stirlingCorrection(x);
}

export function logGammaRatio(x, delta) {
  // Evaluate log Γ(x + delta) − log Γ(x) without subtracting two large values.
  const shifted = x + delta;
  if (x < 10 || shifted < 10) return logGamma(shifted) - logGamma(x);
  return delta * Math.log(x) + (shifted - 0.5) * Math.log1p(delta / x) - delta
    + stirlingCorrection(shifted) - stirlingCorrection(x);
}
