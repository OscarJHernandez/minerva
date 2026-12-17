import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ChatApp } from "./chat-app";

const sendMessage = vi.fn();
const get = vi.fn();
const router = { push: vi.fn() };
vi.mock("next/navigation", () => ({ useRouter: () => router }));
vi.mock("@/lib/api", async (original) => ({
  ...(await original<typeof import("@/lib/api")>()),
  api: { me: async () => ({ id: "user-1", email: "u@example.test" }) },
}));
vi.mock("@/lib/chat-api", () => ({
  sendMessage: (...args: unknown[]) => sendMessage(...args),
  chatApi: {
    status: async () => ({ enabled: true, images: false }),
    list: async () => ({
      before: null,
      items: [
        { id: "a", title: "First", updated_at: "2026-01-01" },
        { id: "b", title: "Second", updated_at: "2026-01-01" },
      ],
    }),
    get: (...args: unknown[]) => get(...args),
  },
}));
vi.mock("./composer", () => ({
  Composer: ({ onSend, disabled }: { onSend: (text: string) => void; disabled: boolean }) => (
    <button disabled={disabled} onClick={() => onSend("Question")}>
      Send mock
    </button>
  ),
}));
vi.mock("./message-view", () => ({
  MessageView: ({ message }: { message: { content: { text?: string } } }) => (
    <p>{message.content.text}</p>
  ),
}));

describe("ChatApp conversation isolation", () => {
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    sendMessage.mockReset();
    get.mockReset();
  });
  it("keeps the newest conversation when an earlier load resolves last", async () => {
    let finishOld!: () => void;
    const old = new Promise<void>((resolve) => {
      finishOld = resolve;
    });
    get.mockImplementation(async (id: string) => {
      if (id === "a") await old;
      return { id, messages: [{ id, role: "user", content: { text: id + " saved" } }] };
    });
    render(<ChatApp />);
    fireEvent.click((await screen.findByText("First")).closest("button")!);
    expect(screen.getByText("Send mock")).toBeDisabled();
    fireEvent.click(screen.getByText("Second").closest("button")!);
    expect(await screen.findByText("b saved")).toBeInTheDocument();
    await act(async () => {
      finishOld();
      await old;
    });
    expect(screen.queryByText("a saved")).not.toBeInTheDocument();
    expect(screen.getByText("Send mock")).toBeEnabled();
  });

  it("ignores a late streamed message after switching conversations", async () => {
    let onEvent: ((event: unknown) => void) | undefined;
    let finish: (() => void) | undefined;
    sendMessage.mockImplementation((_id, _text, callback) => {
      onEvent = callback;
      return new Promise<void>((resolve) => {
        finish = resolve;
      });
    });
    get.mockImplementation(async (id: string) => ({
      id,
      title: id,
      messages: [
        {
          id: id + "-message",
          role: "user",
          content: { text: id + " saved" },
          created_at: "2026-01-01",
        },
      ],
    }));
    render(<ChatApp />);
    fireEvent.click((await screen.findByText("First")).closest("button")!);
    expect(await screen.findByText("a saved")).toBeInTheDocument();
    fireEvent.click(screen.getByText("Send mock"));
    await waitFor(() => expect(sendMessage).toHaveBeenCalled());
    fireEvent.click(screen.getByText("Second").closest("button")!);
    expect(await screen.findByText("b saved")).toBeInTheDocument();
    onEvent?.({ event: "message", data: { text: "late reply", blocks: [], trace: [] } });
    finish?.();
    expect(screen.queryByText("late reply")).not.toBeInTheDocument();
    expect(screen.getByText("b saved")).toBeInTheDocument();
  });
});

it("recovers saved partial content after an error without a final message", async () => {
  Element.prototype.scrollIntoView = vi.fn();
  get.mockResolvedValueOnce({ messages: [] }).mockResolvedValueOnce({
    messages: [{ id: "saved", role: "assistant", content: { text: "Partial result" } }],
  });
  sendMessage.mockImplementationOnce(async (_id, _text, emit) => {
    emit({ event: "error", data: { message: "Internal failure" } });
    emit({ event: "done", data: {} });
  });
  render(<ChatApp />);
  fireEvent.click((await screen.findByText("First")).closest("button")!);
  await waitFor(() => expect(screen.getByText("Send mock")).toBeEnabled());
  fireEvent.click(screen.getByText("Send mock"));
  expect(await screen.findByText("Partial result")).toBeInTheDocument();
  expect(screen.getByText("Internal failure")).toBeInTheDocument();
});

it("limits initial rendering and requests full history for debug mode", async () => {
  Element.prototype.scrollIntoView = vi.fn();
  get.mockReset();
  const messages = Array.from({ length: 42 }, (_, i) => ({
    id: String(i),
    role: "assistant",
    content: { text: "Reply " + i, usage: { llm_calls: [] } },
  }));
  get.mockResolvedValue({ title: "First", messages });
  render(<ChatApp />);
  fireEvent.click((await screen.findByText("First")).closest("button")!);
  expect(await screen.findByText("Reply 41")).toBeInTheDocument();
  expect(screen.queryByText("Reply 0")).toBeNull();
  fireEvent.click(screen.getByText(/Show earlier messages/));
  expect(screen.getByText("Reply 0")).toBeInTheDocument();
  expect(get).toHaveBeenLastCalledWith("a", expect.any(AbortSignal), true);
  fireEvent.click(screen.getByLabelText("Debug mode"));
  await waitFor(() => expect(get).toHaveBeenLastCalledWith("a", expect.any(AbortSignal), false));
  localStorage.clear();
});

it("waits for the saved debug preference before loading a direct link", async () => {
  Element.prototype.scrollIntoView = vi.fn();
  get.mockReset().mockResolvedValue({ title: "First", messages: [] });
  localStorage.setItem("minerva.debug", "1");
  try {
    render(<ChatApp initialId="a" />);
    await waitFor(() => expect(get).toHaveBeenCalledWith("a", expect.any(AbortSignal), false));
    expect(get).toHaveBeenCalledTimes(1);
  } finally {
    localStorage.clear();
  }
});

describe("Chat sidebar", () => {
  it("remembers a collapsed sidebar and reopens it for search", async () => {
    const { unmount } = render(<ChatApp />);
    await screen.findByText("First");
    fireEvent.click(screen.getByRole("button", { name: "Hide sidebar" }));
    expect(screen.getByRole("complementary")).toHaveClass("hidden");
    expect(screen.getByRole("complementary")).not.toHaveClass("md:block");
    unmount();

    render(<ChatApp />);
    const toggle = await screen.findByRole("button", { name: "Show sidebar" });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("complementary")).toHaveClass("md:block");
    fireEvent.click(toggle);
    fireEvent.click(screen.getByRole("button", { name: "Show sidebar" }));
    expect(toggle).toHaveAttribute("aria-expanded", "true");
  });
});
