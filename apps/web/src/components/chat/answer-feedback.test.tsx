import { fireEvent, render, screen } from "@testing-library/react";
import { it, expect, vi } from "vitest";
import { AnswerFeedback } from "./answer-feedback";

it("allows changing and clearing a saved reason and reports a failed save", async () => {
  const rate = vi.fn().mockRejectedValueOnce(new Error()).mockResolvedValue(undefined);
  const { rerender } = render(<AnswerFeedback onRate={rate} rating="slow" />);
  fireEvent.click(screen.getByText("Helpful"));
  expect(await screen.findByRole("alert")).toBeInTheDocument();
  expect(screen.getByRole("combobox")).toHaveValue("slow");
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "assumptions" } });
  expect(rate).toHaveBeenLastCalledWith("assumptions");
  rerender(<AnswerFeedback onRate={rate} rating="assumptions" />);
  await screen.findByRole("button", { name: "Clear feedback" });
  fireEvent.click(screen.getByText("Clear feedback"));
  expect(rate).toHaveBeenLastCalledWith(null);
});
