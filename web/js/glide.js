/** Moves `state[key]` towards `to` without ever overshooting: a critically damped spring. `time` is about how long it takes, in seconds. */
export function glide(state, key, to, time, dt) {
  const v = (state.speed ??= {}), w = 2 / time, x = w * dt, decay = 1 / (1 + x + 0.48 * x * x + 0.235 * x * x * x);
  const off = state[key] - to, push = ((v[key] ?? 0) + w * off) * dt;
  v[key] = ((v[key] ?? 0) - w * push) * decay; state[key] = to + (off + push) * decay;
}
