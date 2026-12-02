---
name: Feature request
about: Suggest an improvement, data layer, or verification idea for Disaster Globe
title: "[Feature]: "
labels: enhancement
assignees: ""
---

> **Privacy & Security Reminder:** Do **NOT** paste secrets, `.env` contents, MongoDB connection URIs, API keys, tokens, or your exact home coordinates into an issue.

## Problem or motivation

Briefly explain what problem this solves or what insight it adds.

## Proposed solution

Describe the feature or change you have in mind.

## Project constraints to keep in mind

- **In-page UI:** All new UI inside `web/` must fit the responsive dock layout without external links (`window.open`, `target="_blank"`, external `<a href>`), with both English and Vietnamese strings.
- **Privacy:** User location ("Near Me") must stay 100% client-side in browser memory.
- **Performance & verification:** Keep the 60 fps WebGL budget (~30 draw calls) and back any forecast-accuracy claims with reproducible time-split metrics.

## Alternatives considered

Optional — any other approaches or workarounds you thought about.
