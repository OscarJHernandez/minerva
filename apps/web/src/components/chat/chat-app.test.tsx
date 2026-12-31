import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "@/lib/api";
import { ChatApp } from "./chat-app";

const sendMessage = vi.fn();
const get = vi.fn();
const answering = vi.fn();
const stop = vi.fn();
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
    answering: (...args: unknown[]) => answering(...args),
    stop: (...args: unknown[]) => stop(...args),
  },
}));
vi.mock("./composer", () => ({
  Composer: ({
    onSend,
    onStop,
    busy,
    disabled,
  }: {
    onSend: (text: string) => void;
    onStop: () => void;
    busy: boolean;
    disabled: boolean;
  }) => (
    <>
      <button disabled={disabled} onClick={() => onSend("Question")}>
        Send mock
      </button>
      {busy && <button onClick={onStop}>Stop mock</button>}
    </>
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

describe("a reply that goes on without the page", () => {
  const user = { id: "u1", role: "user", content: { text: "My question" } };
  const reply = { id: "r1", role: "assistant", content: { text: "The answer" } };

  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    for (const mock of [sendMessage, get, answering, stop]) mock.mockReset();
    vi.useFakeTimers({ shouldAdvanceTime: true });
    return () => vi.useRealTimers();
  });

  const openFirst = async () =>
    fireEvent.click((await screen.findByText("First")).closest("button")!);
  const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));

  it("opens a conversation that is still being answered and shows the reply when it is there", async () => {
    get.mockResolvedValueOnce({ title: "First", messages: [user], answering_seconds: 90 });
    answering
      .mockResolvedValueOnce({ seconds: 93 })
      .mockRejectedValueOnce(new TypeError("offline"))
      .mockResolvedValueOnce({ seconds: null });
    get.mockResolvedValueOnce({ title: "First", messages: [user, reply], answering_seconds: null });
    render(<ChatApp />);
    await openFirst();
    expect(await screen.findByText(/Still answering/)).toBeInTheDocument();
    expect(screen.getByText("Stop mock")).toBeInTheDocument();
    fireEvent.click(screen.getByText("Send mock")); // one question at a time
    expect(sendMessage).not.toHaveBeenCalled();
    await wait(6500);
    expect(screen.getByText(/Still answering/)).toBeInTheDocument();
    await wait(3500);
    expect(await screen.findByText("The answer")).toBeInTheDocument();
    expect(screen.queryByText(/Still answering/)).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(answering).toHaveBeenCalledTimes(3);
  });

  it.each(["ends early", "breaks"])("waits for the reply when the stream %s", async (how) => {
    get.mockResolvedValueOnce({ title: "First", messages: [] });
    sendMessage.mockImplementationOnce(async (...args: unknown[]) => {
      (args[2] as (e: unknown) => void)({ event: "text", data: { delta: "So far" } });
      if (how === "breaks") throw new TypeError("network error");
    });
    answering.mockResolvedValueOnce({ seconds: null });
    get.mockResolvedValueOnce({ title: "First", messages: [user, reply] });
    render(<ChatApp />);
    await openFirst();
    await waitFor(() => expect(screen.getByText("Send mock")).toBeEnabled());
    fireEvent.click(screen.getByText("Send mock"));
    expect(await screen.findByText(/Still answering/)).toBeInTheDocument();
    expect(screen.getByText("So far")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).toBeNull();
    await wait(3500);
    expect(await screen.findByText("The answer")).toBeInTheDocument();
    expect(screen.queryByText("So far")).toBeNull();
  });

  it("stops on the server, and only after the server has the message", async () => {
    get.mockResolvedValueOnce({ title: "First", messages: [] });
    stop.mockResolvedValue(undefined);
    let accept!: () => void;
    sendMessage.mockImplementationOnce((...args: unknown[]) => {
      const signal = args[3] as AbortSignal;
      accept = args[7] as () => void;
      return new Promise((_, reject) =>
        signal.addEventListener("abort", () => reject(new DOMException("", "AbortError"))),
      );
    });
    render(<ChatApp />);
    await openFirst();
    await waitFor(() => expect(screen.getByText("Send mock")).toBeEnabled());
    fireEvent.click(screen.getByText("Send mock"));
    fireEvent.click(await screen.findByText("Stop mock"));
    await wait(50);
    expect(stop).not.toHaveBeenCalled();
    accept();
    await waitFor(() => expect(stop).toHaveBeenCalledWith("a"));
    await waitFor(() => expect(screen.queryByText("Stop mock")).toBeNull());
  });

  it("does not stop the reply when another conversation is opened", async () => {
    get.mockImplementation(async (id: string) => ({ id, title: id, messages: [] }));
    sendMessage.mockImplementationOnce(() => new Promise(() => {}));
    render(<ChatApp />);
    await openFirst();
    await waitFor(() => expect(screen.getByText("Send mock")).toBeEnabled());
    fireEvent.click(screen.getByText("Send mock"));
    await waitFor(() => expect(sendMessage).toHaveBeenCalled());
    fireEvent.click(screen.getByText("Second").closest("button")!);
    await wait(100);
    expect((sendMessage.mock.calls[0]![3] as AbortSignal).aborted).toBe(true); // stopped reading
    expect(stop).not.toHaveBeenCalled();
  });

  it("shows the running reply when the server refuses a second question", async () => {
    get.mockResolvedValueOnce({ title: "First", messages: [] });
    sendMessage.mockRejectedValueOnce(
      new ApiError(409, "Minerva is still answering in this conversation."),
    );
    get.mockResolvedValueOnce({ title: "First", messages: [user], answering_seconds: 4 });
    answering.mockResolvedValue({ seconds: 8 });
    render(<ChatApp />);
    await openFirst();
    await waitFor(() => expect(screen.getByText("Send mock")).toBeEnabled());
    fireEvent.click(screen.getByText("Send mock"));
    expect(await screen.findByText("My question")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("still answering");
    expect(screen.getByText(/The reply appears here/)).toBeInTheDocument();
  });
});
