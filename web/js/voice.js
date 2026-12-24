// Plays the simulated mouth: one sine per harmonic, glided so that dragging doesn't click.
class Voice extends AudioWorkletProcessor {
  constructor() {
    super();
    this.want = new Float32Array(60); this.have = new Float32Array(60); this.phase = Float64Array.from({ length: 60 }, (_, n) => (n + 1) ** 2 * 0.7);
    this.f0 = 120; this.time = 0;
    this.port.onmessage = ({ data }) => { this.want = data.amps; this.f0 = data.f0; };
  }
  process(_, [[out]]) {
    for (let i = 0; i < out.length; i++) {
      this.time += 1 / sampleRate;
      const f = this.f0 * (1 + 0.012 * Math.sin(2 * Math.PI * 5.2 * this.time));
      let s = 0;
      for (let n = 0; n < 60; n++) {
        this.have[n] += (this.want[n] - this.have[n]) * 0.0015;
        this.phase[n] += (2 * Math.PI * (n + 1) * f) / sampleRate;
        if (this.phase[n] > 6.283185307) this.phase[n] -= 6.283185307;
        if (this.have[n] > 1e-4) s += this.have[n] * Math.sin(this.phase[n]);
      }
      out[i] = s * 0.12;
    }
    return true;
  }
}
registerProcessor("voice", Voice);
