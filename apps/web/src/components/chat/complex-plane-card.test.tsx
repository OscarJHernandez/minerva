import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Card } from "@/lib/chat-types";
import type { ComplexPlaneArgs, ComplexPlaneResult } from "@/lib/complex-plane-types";
import { INTEGRATE, PICTURE } from "../complex/__fixtures__/complex-fixtures";
import { CardView } from "./card-view";

const request: ComplexPlaneArgs = {
  action: "picture",
  expression: "1/(z**2+1)",
  format: "text",
  window: { re: [-3, 3], im: [-3, 3] },
};

const card: Card = {
  id: "c1",
  tool: "complex_plane",
  type: "complex_plane",
  title: "Complex plane",
  data: { result: PICTURE, request },
} as Card;

beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});

function mount() {
  return render(<CardView card={card} />);
}

describe("ComplexPlaneCard", () => {
  it("is dispatched by card type and draws the picture with its points", () => {
    mount();
    expect(screen.getByTestId("complex-card")).toBeInTheDocument();
    expect(screen.getAllByTestId("point-marker")).toHaveLength(2);
    expect(screen.getByTestId("not-evidence")).toHaveTextContent(/not a proof/);
  });

  it("has no controls at all: the picture and sentences only", () => {
    const { container } = mount();
    for (const role of ["button", "combobox", "checkbox", "switch", "radio", "textbox"]) {
      expect(screen.queryAllByRole(role), role).toEqual([]);
    }
    expect(container.querySelectorAll("button, select, input, textarea, form")).toHaveLength(0);
  });

  it("shows a value as a sentence, with the picture drawn beside it and no controls", () => {
    const value: ComplexPlaneResult = {
      status: "ok",
      action: "value",
      value_re: 1.6449340668,
      value_im: 0,
      value_latex: "1.6449340668",
      value_modulus: 1.6449340668,
      value_argument: 0,
      value_digits: [30, 60],
      check: { agree: true, error: 1e-40 },
    };
    const stored: Card = {
      ...card,
      data: {
        result: value,
        picture: PICTURE,
        request: { ...request, action: "value", point: [2, 0] },
      },
    } as Card;
    const { container } = render(<CardView card={stored} />);
    const line = screen.getByTestId("value-line");
    expect(line).toHaveTextContent(/evaluated numerically/);
    expect(line).not.toHaveTextContent(/proved/);
    expect(screen.getByTestId("picked-marker")).toBeInTheDocument();
    expect(container.querySelectorAll("button, select, input, textarea, form")).toHaveLength(0);
  });

  it("labels a point the request wrote as text, unrounded and never NaN", () => {
    const value: ComplexPlaneResult = {
      status: "ok",
      action: "value",
      value_at: [0.5, 14.1347],
      value_re: 3.135364e-6,
      value_im: -1.969336e-5,
      value_latex: "3.135364e-6 - 1.969336e-5 i",
      value_digits: [30, 60],
      check: { agree: true, error: 1e-40 },
    };
    const stored: Card = {
      ...card,
      data: {
        result: value,
        request: { expression: "zeta(z)", action: "value", point: "0.5+14.1347*I" },
      },
    } as unknown as Card;
    render(<CardView card={stored} />);
    const line = screen.getByTestId("value-line");
    expect(line).toHaveTextContent("f(0.5 + 14.1347i)");
    expect(line).not.toHaveTextContent(/NaN/);
  });

  it("has no controls with an answer and a contour either", () => {
    const stored: Card = {
      ...card,
      data: {
        result: INTEGRATE,
        request: {
          ...request,
          action: "integrate",
          contour: { kind: "circle", center: [0, 1], radius: 1 },
        },
      },
    } as Card;
    const { container } = render(<CardView card={stored} />);
    expect(screen.getByTestId("quadrature")).toBeInTheDocument();
    expect(container.querySelectorAll("button, select, input, textarea, form")).toHaveLength(0);
    expect(screen.queryAllByRole("button")).toEqual([]);
  });

  it("shows a stored integral with its contour drawn, as a card that came back from the server", () => {
    const stored: Card = {
      ...card,
      data: {
        result: INTEGRATE,
        request: {
          ...request,
          action: "integrate",
          contour: { kind: "circle", center: [0, 1], radius: 1 },
        },
      },
    } as Card;
    render(<CardView card={stored} />);
    // no grid on the stored result and no window on the request's integrate action beyond what it kept
    expect(screen.getByTestId("quadrature")).toBeInTheDocument();
  });

  it("draws the user's window coloured beside an integral when the tool drew it", () => {
    const stored: Card = {
      ...card,
      data: {
        result: INTEGRATE,
        picture: PICTURE,
        request: {
          ...request,
          action: "integrate",
          contour: { kind: "circle", center: [0, 1], radius: 1 },
        },
      },
    } as Card;
    render(<CardView card={stored} />);
    expect(screen.getByTestId("domain-colouring")).toBeInTheDocument();
    expect(screen.getByTestId("quadrature")).toBeInTheDocument();
    expect(screen.queryByTestId("framed-note")).toBeNull();
  });

  it("says the contour goes anticlockwise by default when no direction was given", () => {
    const stored: Card = {
      ...card,
      data: {
        result: INTEGRATE,
        orientation_default: "ccw",
        request: {
          ...request,
          action: "integrate",
          contour: { kind: "circle", center: [0, 1], radius: 1 },
        },
      },
    } as Card;
    render(<CardView card={stored} />);
    expect(screen.getByTestId("orientation-note")).toHaveTextContent(
      /anticlockwise: the default, since no direction was given/,
    );
  });

  describe("a card stored with text numbers, and a card with no window", () => {
    const stringRequest = {
      action: "picture",
      expression: "1/(z**2+1)",
      format: "text",
      window: { re: ["-3", "3"], im: ["-3", "3"] },
    } as unknown as ComplexPlaneArgs;

    it("draws the ticks of a window that arrived as text", () => {
      render(
        <CardView card={{ ...card, data: { result: PICTURE, request: stringRequest } } as Card} />,
      );
      const fig = screen.getByTestId("complex-figure");
      const ticks = Array.from(fig.querySelectorAll("text")).map((t) => t.textContent);
      expect(ticks).toContain("-2");
      expect(ticks).toContain("2");
    });

    it("draws a hand-written contour whose numbers arrived as text", () => {
      const stored = {
        ...stringRequest,
        action: "integrate",
        contour: { kind: "circle", center: ["0", "1"], radius: "1" },
      } as unknown as ComplexPlaneArgs;
      render(<CardView card={{ ...card, data: { result: INTEGRATE, request: stored } } as Card} />);
      expect(screen.getByTestId("quadrature")).toBeInTheDocument();
      expect(screen.getAllByTestId("contour-path").length).toBeGreaterThan(0);
    });

    it("frames the contour and lists the winding numbers as text when no window was given", () => {
      const noWindow = {
        action: "integrate",
        expression: "1/(z**2+1)",
        format: "text",
        contour: { kind: "circle", center: ["0", "1"], radius: "1" },
      } as unknown as ComplexPlaneArgs;
      const result: ComplexPlaneResult = {
        ...INTEGRATE,
        points: [
          { kind: "pole", re: 0, im: 1, order: 1 },
          { kind: "pole", re: 0, im: -1, order: 1 },
        ],
      };
      render(<CardView card={{ ...card, data: { result, request: noWindow } } as Card} />);
      expect(screen.getByTestId("complex-figure")).toBeInTheDocument();
      expect(screen.getAllByTestId("point-marker")).toHaveLength(2);
      expect(screen.getByTestId("framed-note")).toHaveTextContent(/not a window you chose/);
      const list = screen.getByTestId("winding-list");
      expect(list).toHaveTextContent(/About the pole 0 \+ 1i: 1/);
      expect(list).toHaveTextContent(/About the pole 0 − 1i: 0/);
    });

    it("says which values the assistant chose, from the card's provenance", () => {
      render(
        <CardView
          card={
            {
              ...card,
              data: {
                result: PICTURE,
                request,
                provenance: {
                  who: "assistant",
                  values: ["-3", "3"],
                  label: "window, contour or numbers assumed by the assistant",
                },
              },
            } as Card
          }
        />,
      );
      const note = screen.getByTestId("assumed-note");
      expect(note).toHaveTextContent(/assumed by the assistant/);
      expect(note).toHaveTextContent("Not written by you: -3, 3");
    });

    it("shows no label for values the user wrote", () => {
      render(
        <CardView
          card={
            {
              ...card,
              data: {
                result: PICTURE,
                request,
                provenance: { who: "user", values: [], label: null },
              },
            } as Card
          }
        />,
      );
      expect(screen.queryByTestId("assumed-note")).toBeNull();
    });
  });
});
