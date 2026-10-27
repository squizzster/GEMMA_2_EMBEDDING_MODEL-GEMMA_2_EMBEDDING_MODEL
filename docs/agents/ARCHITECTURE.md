# Agent-legible architecture

Minimise the context needed for one correct change and make that change easy to verify.

## Locality and boundaries

Let coherent domain boundaries keep related behaviour, data, interfaces, and evidence nearby. Vertical slices are useful when they make responsibility and ownership clearer.

A visible dependency direction can help the route reveal itself:

```text
API / UI → Application / Use Cases → Domain ← Adapters / Infrastructure
```

Let packages present small public contracts and keep their internals local. Cross-domain work is clearest through contracts rather than internal paths.

Cohesion matters more than line count. A large coherent unit can be clearer than many small fragments.

## One reality, one pipeline

Everything is a pipeline. Represent each domain operation, decision, and state transition through one authoritative pipeline. Different entry points and genuinely different mechanisms may adapt or branch within it; each branch returns to the same domain contract, where meaning, state transitions, success, failure, and results are defined once. Equivalent intent in equivalent state therefore produces the same observable behaviour, independent of route.

Mechanisms may diverge; behavioural truth converges.

## Reasoning radius

Notice how far a change spreads: the files it requires understanding, the domains it touches, the contracts it affects, and the commands needed to verify it. A growing radius is a signal to look for a missing boundary, an implicit contract, or knowledge that belongs nearer the work.

## Progressive disclosure

```text
AGENTS.md           → compass and map
local guidance      → relevant context
code, types, schema → implementation and contracts
tests and checks    → evidence
```

Place knowledge near the point where it becomes useful.

## Observable correctness

Let formatters, linters, types, schemas, architecture checks, and tests carry routine invariants. Keep prose for intent, local conventions, and judgement.

**Localise. Unify. Encapsulate. Clarify. Verify.**
