---
name: Soundness bug or language-design critique
about: Report a type/effect/FBIP/prover counterexample or challenge one of Ker's design bets
title: "[critique] "
labels: ["design-critique"]
assignees: ""
---

> **Security or sandbox bypasses:** if you found a `ker.caps` or `trust.ker` escape, a TLS shim bug, or a device use-after-free, please email `jack@jbkjr.me` privately first instead of opening a public issue.

### Area (check any that apply)
- [ ] Effects, `Mask[L]`, or `OneShot[e]` (`effects`)
- [ ] Perceus RC or `@fbip(0)` reuse (`fbip`)
- [ ] Law Zero, `total fn`, or contract prover (`contracts`)
- [ ] Capabilities, call-chain scoping, or `extern "C"` / `trust.ker` (`caps`)
- [ ] `Fin[n]` index sets, compile-time AD, or `std::device` (`device`)
- [ ] Soundness bug / counterexample (`soundness`)

### Minimal `.ker` reproducer (if applicable)
```ker

```

### Exact command and flags
```sh
ker ...
```

### Expected vs. observed
Include `--stats` or `--json` output if relevant.

### Environment
- Commit (`git rev-parse --short HEAD`):
- OS / arch:

### Credit preference
Tell me if you'd like credit in the commit and in `CRITIQUE.md`; I won't add anyone's name without asking.
