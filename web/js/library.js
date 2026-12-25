// The words that can be practiced. model/library.py picks them and pairs each with a rival that differs in its vowel.
export const KEY_WORDS = { iy: "sheep", ih: "ship", eh: "bed", ae: "bad", ah: "hot", uh: "cup", uw: "two", er: "bird", aw: "dog" };
export const EXAMPLES = ["sheep", "tea", "work", "cheese", "walking", "wish", "fox", "meat"];

export class Library {
  /** One word to a line: word, vowel, where the vowel starts and ends (percent of the voiced part), rival word, rival's vowel, and 1 if there is a recording. */
  constructor(text) {
    this.words = new Map(text.trim().split("\n").map((line) => {
      const [word, vowel, from, to, rival, against, voice] = line.split(" ");
      return [word, { word, vowel, recorded: voice === "1", span: [from / 100, to / 100], rival: { word: rival, vowel: against } }];
    }));
    this.list = [...this.words.keys()];
  }
  /** The pair to practice. The rival brings its own span if it is in the library too. */
  pair(word) {
    const left = this.words.get(word);
    return left && { left, right: { ...left.rival, span: left.span, ...this.words.get(left.rival.word) } };
  }
  /** Words that start with what was typed, the most common first. */
  matches(typed, most = 6) {
    const found = [];
    if (this.words.has(typed)) found.push(typed);
    for (const word of this.list) {
      if (found.length === most) break;
      if (word.startsWith(typed) && word !== typed) found.push(word);
    }
    return found;
  }
  /** Any fairly common word that has a true minimal pair. */
  surprise() {
    for (;;) {
      const word = this.list[Math.floor(Math.random() ** 1.5 * this.list.length)], { rival } = this.words.get(word);
      if (rival.word !== KEY_WORDS[rival.vowel]) return word;
    }
  }
}
