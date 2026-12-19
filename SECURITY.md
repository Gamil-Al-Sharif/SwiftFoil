# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `1.0.x` | Yes |
| `< 1.0` | No |

## Reporting a Vulnerability

If you discover a security vulnerability in SwiftFoil (for example, unsafe file parsing, command injection, deserialization issues, or dependency vulnerabilities), please **do not** open a public GitHub issue.

Instead, report it privately via email:

- **Contact:** `mely104haja@gmail.com`
- **Subject:** `[SwiftFoil Security] <short summary>`

Please include:
1. A clear description of the vulnerability and its potential impact.
2. Minimal steps to reproduce (or a proof-of-concept input/command).
3. Your environment details (OS, Python version, SwiftFoil version/commit).

You should receive an acknowledgment within 5 business days and follow-up updates as the issue is investigated and patched.

## Scope Notes

- SwiftFoil executes locally via Python CLI, library API, and optional Streamlit web dashboard (`app.py`).
- External tools referenced by optional workflows (`xfoil.exe` for benchmarking, external `AeroMoE_Net` checkout) are outside the core `swiftfoil` runtime; report issues strictly affecting those tools to their respective maintainers.
- When deploying the Streamlit dashboard on a shared network, follow standard Streamlit deployment and reverse-proxy hardening practices.
