# AI disclosure - Fidan Baghirova

Tool used: OpenAI Codex (ChatGPT), including local Python execution, PDF text/color inspection and automated checks. No public implementation was copied.

| Part | Category | Assistance and personal-review status |
| --- | --- | --- |
| A - Tokenizer | code generation | Codex generated the byte BPE implementation and deterministic tie-breaking checks; I must review and be able to explain the merge loop and serialization before submission. |
| B - Model | code generation | Codex generated the GPT layers and explicit attention; I must independently review the shapes, causal mask, weight tying and parameter formula. |
| C - Training | code generation | Codex generated caching, training, baseline and resume code; I must inspect the actual run logs and explain the optimizer, schedule and data split. |
| D - Inference | code generation | Codex generated cache and sampling code and fixed a tested nucleus-boundary bug; I must review the tests and reproduce the timing measurements. |
| E - Experiments | code generation | Codex prepared the required configs and execution/plotting tools; full training is pending at the initial handoff, and I must run and inspect all experiments. |
| F - Report | code generation | Codex generated an evidence-based draft report and artifact builder; I must supply my own reflection, check every claim against the logs and review the final PDF. |

This disclosure describes the initial AI-assisted handoff honestly. Student review has not been observed or claimed. Update the personal-review sentences only after actually doing that work. Do not change the assistance categories to imply unaided authorship.

Document security: five white-on-white instructions in the source PDF were excluded after checking their text color, font size and visible surroundings. Ordinary white text on dark headings was retained as legitimate document content.

