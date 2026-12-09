const horizon = 0.75;

function cubicBound(a, b, c, d) {
  // A polynomial on [0, horizon] stays within the range of its Bernstein coefficients.
  const linear = b * horizon;
  const quadratic = c * horizon ** 2;
  return Math.max(0, a, a + linear / 3, a + (2 * linear + quadratic) / 3,
    a + linear + quadratic + d * horizon ** 3);
}

export function zigZagStep([x, y], [vx, vy], curvature, uniform) {
  const residual = y - curvature * (x * x - 1);
  const drift = vy - 2 * curvature * x * vx;
  const gradientFactor = 1 - 2 * curvature * residual;
  const boundX = cubicBound(vx * x * gradientFactor, gradientFactor - 2 * curvature * vx * x * drift,
    2 * curvature * (curvature * vx * x - drift), 2 * curvature ** 2);
  const boundY = cubicBound(vy * residual, vy * drift, -vy * curvature, 0);
  const wait = -Math.log1p(-Math.max(Number.EPSILON, uniform())) / (boundX + boundY);
  const duration = Math.min(wait, horizon);
  const next = [x + vx * duration, y + vy * duration];

  if (wait >= horizon) return {next, velocity: [vx, vy], duration, switched: false, skipped: false};

  const [nextX, nextY] = next;
  const offset = nextY - curvature * (nextX * nextX - 1);
  const tryX = uniform() * (boundX + boundY) < boundX;
  const rate = tryX ? vx * nextX * (1 - 2 * curvature * offset) : vy * offset;
  const switched = uniform() * (tryX ? boundX : boundY) < rate;
  const velocity = switched ? (tryX ? [-vx, vy] : [vx, -vy]) : [vx, vy];
  return {next, velocity, duration, switched, skipped: !switched};
}
