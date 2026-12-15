import { render } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { GRID } from "./__fixtures__/complex-fixtures";
import { DomainColouring, domainColourPixels, lightness } from "./domain-colouring";

describe("domainColourPixels", () => {
  it("leaves the undefined cell transparent and colours the rest", () => {
    const px = domainColourPixels(GRID);
    expect(px).toHaveLength(GRID.width * GRID.height * 4);
    const undefAt = (1 * GRID.width + 2) * 4;
    expect(px[undefAt + 3]).toBe(0);
    expect(px[3]).toBe(255);
    expect(px[(GRID.width * GRID.height - 1) * 4 + 3]).toBe(255);
  });

  it("takes hue from the phase and lightness from the magnitude", () => {
    expect(lightness(0)).toBeLessThan(lightness(128));
    expect(lightness(128)).toBeLessThan(lightness(255));
    const px = domainColourPixels(GRID);
    // two cells with different phases get different colours
    expect([px[0], px[1], px[2]]).not.toEqual([px[4 * 5], px[4 * 5 + 1], px[4 * 5 + 2]]);
  });

  it("darkens the level lines when asked", () => {
    const plain = domainColourPixels(GRID, false);
    const lines = domainColourPixels(GRID, true);
    let darker = 0;
    for (let k = 0; k < plain.length; k += 4) {
      if (
        lines[k + 3] &&
        lines[k]! + lines[k + 1]! + lines[k + 2]! < plain[k]! + plain[k + 1]! + plain[k + 2]!
      )
        darker++;
    }
    expect(darker).toBeGreaterThan(0);
  });
});

describe("DomainColouring", () => {
  it("writes the pixels to the canvas", () => {
    const put = vi.fn();
    const ctx = {
      createImageData: (w: number, h: number) => ({
        data: new Uint8ClampedArray(w * h * 4),
        width: w,
        height: h,
      }),
      putImageData: put,
    };
    const spy = vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(ctx as never);
    const { getByTestId } = render(<DomainColouring grid={GRID} />);
    expect(put).toHaveBeenCalledOnce();
    expect(getByTestId("domain-colouring")).toHaveAttribute("width", String(GRID.width));
    spy.mockRestore();
  });
});
