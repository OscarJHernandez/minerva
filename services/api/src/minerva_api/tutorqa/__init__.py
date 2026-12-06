"""Automated tutoring QA: simulated students ask Minerva for help with real problems.

A run samples problems across subjects (Apollo Lyceum's problems API and local text banks), lets a cheap
Claude model play a student who asks Minerva for help over several turns, stores each transcript locally,
scores every session (an LLM judge plus counters read from Minerva's own replies) and appends the run's
aggregate numbers to a history file so improvement over time is visible. `docs/tutor-qa.md` explains it.

Nothing here changes Minerva: it talks to the chat API over HTTP, or drives the same agent loop in process
with a model the caller names. Transcripts can hold copyrighted problem text and images, so they are written
only under a git-ignored folder (`qa-runs/`); the history file holds ids, counts and categories only.
"""
