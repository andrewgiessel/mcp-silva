# Origins

Silva was inspired by the original TypeScript `mcp-reasoner` project by Jacck/frgmt0.

That project explored beam-search and MCTS-style reasoning traces for MCP clients. Silva uses that work as inspiration and attribution context, but it does not port the TypeScript implementation line by line. Silva is a clean Python design focused on arbitrary state/action planning with explicit client-provided states, actions, transitions, terminal status, and evaluations.

Silva's v0.1 implementation does not copy source code from `mcp-reasoner`. If future work incorporates MIT-licensed code or substantial copied text from that project, preserve the required MIT copyright notice:

```text
Copyright (c) 2025 Jacck, frgmt0
```

Silva itself is MIT licensed under the copyright notice in `LICENSE`.
