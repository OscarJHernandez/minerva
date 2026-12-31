"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { ApiError, api } from "@/lib/api";
import { safeNext } from "@/lib/next-path";

export function AuthForm({ mode }: { mode: "login" | "register" }) {
  const router = useRouter();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const isRegister = mode === "register";

  /** The other form, keeping where the user was going (an exploration opened while logged out). */
  function switchTo(event: React.MouseEvent, path: "/login" | "/register") {
    event.preventDefault();
    const next = safeNext(new URLSearchParams(window.location.search).get("next"));
    router.push(next === "/" ? path : `${path}?next=${encodeURIComponent(next)}`);
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await (isRegister ? api.register(email, password) : api.login(email, password));
      // Back to the page the user came from (the proxy adds `next`), if it is a path on this site. A full
      // page load, not router.push: the header's links were prefetched while logged out, and the router
      // would reuse that answer ("go to /login") and show this form again.
      window.location.replace(safeNext(new URLSearchParams(window.location.search).get("next")));
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Something went wrong. Try again.");
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto mt-16 max-w-sm pb-16">
      <h1 className="font-serif text-3xl">{isRegister ? "Create an account" : "Log in"}</h1>
      <p className="mt-2 text-sm text-muted">
        {isRegister
          ? "Your saved calculations are private to your account."
          : "Welcome back to your workspace."}
      </p>
      <form onSubmit={submit} className="mt-8 space-y-4" noValidate>
        <label className="block text-sm">
          <span className="mb-1 block font-medium">Email</span>
          <input
            type="email"
            autoComplete="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="w-full rounded border border-rule bg-raised px-3 py-2"
          />
        </label>
        <label className="block text-sm">
          <span className="mb-1 block font-medium">Password</span>
          <input
            type="password"
            autoComplete={isRegister ? "new-password" : "current-password"}
            required
            minLength={10}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="w-full rounded border border-rule bg-raised px-3 py-2"
          />
          {isRegister && (
            <span className="mt-1 block text-xs text-muted">At least 10 characters.</span>
          )}
        </label>
        {error && (
          <p role="alert" className="rounded bg-bad-soft px-3 py-2 text-sm text-bad">
            {error}
          </p>
        )}
        <button
          type="submit"
          disabled={busy}
          className="w-full rounded bg-accent px-4 py-2 font-medium text-accent-ink disabled:opacity-60"
        >
          {busy ? "Please wait…" : isRegister ? "Create account" : "Log in"}
        </button>
      </form>
      <p className="mt-6 text-sm text-muted">
        {isRegister ? (
          <>
            Already registered?{" "}
            <Link
              href="/login"
              onClick={(e) => switchTo(e, "/login")}
              className="text-accent hover:underline"
            >
              Log in
            </Link>
          </>
        ) : (
          <>
            New here?{" "}
            <Link
              href="/register"
              onClick={(e) => switchTo(e, "/register")}
              className="text-accent hover:underline"
            >
              Create an account
            </Link>
          </>
        )}
      </p>
    </div>
  );
}
