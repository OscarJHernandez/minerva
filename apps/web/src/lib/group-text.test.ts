import { describe, expect, it } from "vitest";
import { groupLatex, groupUnicode, proseSegments } from "./group-text";

describe("groupLatex", () => {
  it("braces subscripts and exponents of any length", () => {
    expect(groupLatex("D_4")).toBe("D_{4}");
    expect(groupLatex("C_15")).toBe("C_{15}");
    expect(groupLatex("r^2")).toBe("r^{2}");
    expect(groupLatex("r^12")).toBe("r^{12}");
    expect(groupLatex("r^-1")).toBe("r^{-1}");
    expect(groupLatex("C_{12}")).toBe("C_{12}");
  });
  it("separates the letters of a word and keeps the identity", () => {
    expect(groupLatex("s r^3")).toBe("s\\,r^{3}");
    expect(groupLatex("e")).toBe("e");
    expect(groupLatex("s r^3 s")).toBe("s\\,r^{3}\\,s");
  });
  it("reads a standalone x as a product and * as a dot", () => {
    expect(groupLatex("C_2 x C_2")).toBe("C_{2}\\times C_{2}");
    expect(groupLatex("x*y")).toBe("x\\cdot y");
  });
  it("keeps cycle notation, with thin gaps inside a cycle", () => {
    expect(groupLatex("(1 2 3)")).toBe("(1\;2\;3)");
    expect(groupLatex("(1 2)(3 4)")).toBe("(1\;2)(3\;4)");
  });
  it("writes a word as text", () => {
    expect(groupLatex("trivial")).toBe("\\mathrm{trivial}");
  });
  it("refuses what it does not know", () => {
    expect(groupLatex("a -> b")).toBeNull();
    expect(groupLatex("`s r`")).toBeNull();
    expect(groupLatex("")).toBeNull();
    expect(groupLatex("\\frac{1}{2}")).toBeNull();
  });
});

describe("groupUnicode", () => {
  it("writes exponents and indices as characters", () => {
    expect(groupUnicode("s r^3")).toBe("s r³");
    expect(groupUnicode("D_4")).toBe("D₄");
  });
});

describe("proseSegments", () => {
  it("never leaves a backtick, and types a notation span as a formula", () => {
    const segs = proseSegments("so `s r^k` means first s, then r^k");
    expect(JSON.stringify(segs)).not.toContain("`");
    expect(
      segs.filter((s) => s.kind === "math").map((s) => (s as { latex: string }).latex),
    ).toEqual(["s\\,r^{k}", "r^{k}"]);
  });
  it("keeps other spans as code without backticks", () => {
    const segs = proseSegments("Accepted: `x mod k` or `a -> b`");
    expect(segs.filter((s) => s.kind === "code").map((s) => (s as { text: string }).text)).toEqual([
      "x mod k",
      "a -> b",
    ]);
  });
  it("types group names inside a sentence", () => {
    const segs = proseSegments("D_4: order 8; C_2 x C_2 inside S_4");
    const math = segs.filter((s) => s.kind === "math").map((s) => (s as { latex: string }).latex);
    expect(math).toEqual(["D_{4}", "C_{2}\\times C_{2}", "S_{4}"]);
  });
  it("drops an unpaired backtick", () => {
    expect(JSON.stringify(proseSegments("a ` b"))).not.toContain("`");
  });
});
