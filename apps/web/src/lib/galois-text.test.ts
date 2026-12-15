import { describe, expect, it } from "vitest";
import { complexNumberLatex, lagrangeLatex } from "./galois-text";

describe("complexNumberLatex", () => {
  it("reads integers and zero fractions", () => {
    expect(complexNumberLatex("-540.0")).toBe("-540");
    expect(complexNumberLatex("54")).toBe("54");
    expect(complexNumberLatex("0.0")).toBe("0");
  });
  it("reads a pure imaginary number with an ellipsis", () => {
    expect(complexNumberLatex("20.7846… i")).toBe("20.7846\\ldots\\,\\mathrm{i}");
    expect(complexNumberLatex("23.2379 i")).toBe("23.2379\\,\\mathrm{i}");
  });
  it("reads a complex number with either sign", () => {
    expect(complexNumberLatex("-1.88988 - 3.27337 i")).toBe("-1.88988 - 3.27337\\,\\mathrm{i}");
    expect(complexNumberLatex("5.27862 + 3.83514 i")).toBe("5.27862 + 3.83514\\,\\mathrm{i}");
  });
  it("cuts a long decimal and says so, without rounding", () => {
    expect(complexNumberLatex("-43.6869176962471609015238445279")).toBe("-43.6869176962\\ldots");
    expect(complexNumberLatex("1.99999999999999999999")).toBe("1.99999999999\\ldots");
  });
  it("reads an exponent", () => {
    expect(complexNumberLatex("-1.54903676593972730912721225331e-120")).toBe(
      "-1.54903676593\\ldots\\times 10^{-120}",
    );
    expect(complexNumberLatex("2e5")).toBe("2\\times 10^{5}");
  });
  it("refuses anything else", () => {
    for (const s of [
      "",
      "abc",
      "1 + x",
      "sqrt(2)",
      "i",
      "3 i + 4 i",
      "1.2.3",
      "\\frac{1}{2}",
      "1 2",
    ]) {
      expect(complexNumberLatex(s)).toBeNull();
    }
  });
});

describe("lagrangeLatex", () => {
  it("writes the resolvent power", () => {
    expect(lagrangeLatex(1, 2, "-432.0")).toBe("\\ell_{1}^{2} = -432");
    expect(lagrangeLatex(2, 3, "54")).toBe("\\ell_{2}^{3} = 54");
  });
  it("returns null for an unreadable power", () => {
    expect(lagrangeLatex(1, 2, "many")).toBeNull();
  });
});
