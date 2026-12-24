// Hands microphone samples to the page in blocks of 1024.
registerProcessor("tap", class extends AudioWorkletProcessor {
  constructor() { super(); this.block = new Float32Array(1024); this.at = 0; }
  process([[x]]) {
    if (x) for (const v of x) {
      this.block[this.at++] = v;
      if (this.at === 1024) { this.port.postMessage(this.block.slice()); this.at = 0; }
    }
    return true;
  }
});
