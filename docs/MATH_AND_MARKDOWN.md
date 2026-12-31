# Math rendering, speech and Markdown

**Implementation plan · Agent Assistant**

## First milestone

Ask the assistant to explain the limit below. Chat should show a typeset
fraction, the voice should explain it naturally, and copying the equation
should recover the original LaTeX.

$$
\lim_{x \to 0} \frac{\sin x}{x} = 1
$$

> The limit as x approaches zero of sine of x divided by x equals one.

Keep everything local. Generate one reply, preserve its source in conversation
history and derive each presentation from that source. Ordinary prose should
start streaming immediately, even when an equation follows.

## Where the current flow breaks

- [Reply.receive](../src/agent_assistant/llm/reply.py) sends tokens to the UI
  and speech separately. The speech queue splits on punctuation and newlines,
  which can cut a multiline equation in half.
- [Chat.append](../src/agent_assistant/interfaces/chat.py) inserts plain text
  into a Qt text browser. It has no equation layout.
- [speech_text](../src/agent_assistant/speech/text.py) handles simple operators
  and fractions with regular expressions. Nested groups lose their meaning.

## Implementation order

### 1. Prove the rendering and speech approach

- [ ] Use the examples below as shared fixtures. Prototype Matplotlib MathText
  in the existing Qt chat, with external TeX disabled. Try SVG first and a
  high-resolution transparent image if Qt's SVG support is insufficient.
- [ ] Check inline alignment, display equations, dark themes, resizing, first
  render time and installation size. If essential notation fails, compare a
  bundled MathJax renderer before committing to a browser dependency.
- [ ] Evaluate a local LaTeX parser that preserves written grouping and operand
  order. Test speech independently of the GUI. A parser that simplifies
  expressions before reading them can change the lesson.
- [ ] Record the chosen libraries and measured trade-offs here. Keep rendering
  dependencies optional for terminal and voice-only users.

### 2. Recognize math in streamed replies

- [ ] In [config.py](../src/agent_assistant/config.py), ask the model to use
  `\(…\)` for inline math and `\[…\]` for display math. Also accept
  `$…$` and `$$…$$` when unambiguous. Protect prices, URLs and code.
- [ ] Add a small, Qt-free parser in `math/parser.py`. Identify prose, code,
  inline math and display math across arbitrary token boundaries. Preserve
  the original source for each part.
- [ ] In `Reply.receive`, recognize complete expressions before speech sentence
  splitting. Pass prose through immediately. Treat an equation as one unit
  even if it contains decimals or line breaks.
- [ ] Flush pending text on normal completion, including non-streamed replies.
  On Stop, discard unfinished speech and reset parser state. Bound pending
  expression length and nesting so malformed output cannot stall a reply.

### 3. Display and read the same expression

- [ ] **Chat** — Add a desktop-only renderer in `interfaces/math_renderer.py`.
  Insert finished equations as local document resources. Keep source text
  available for copying. Cache by expression, font size, colour and display
  scale. Only the UI thread should update the document.
- [ ] **Voice** — Add `math/speech.py` to turn grouped expressions into English
  phrases. Pass the result through the existing speech pipeline once. Keep
  plain-text arithmetic working for both Pocket and Kokoro.
- [ ] **Terminal and overlay** — Show a compact text equivalent with explicit
  parentheses. Preserve the source when a faithful conversion is unavailable.
- [ ] **Fallback** — Show unsupported expressions as escaped text. Speak the
  surrounding explanation and flag unreadable formulas briefly. Never guess
  their meaning or read raw LaTeX commands aloud.

### 4. Extend coverage and format prose

- [ ] Start with signs, powers, roots, fractions, comparisons, Greek letters,
  trigonometric functions and limits. Then cover derivatives, integrals,
  sums, sets, Boolean logic and probability.
- [ ] Format headings, emphasis, lists, tables, links and code blocks in chat.
  Keep equations separate from Markdown and leave code literal. Preserve
  tool feedback, approval controls, selection and scroll position.
- [ ] Allow only supported formatting and existing link actions. Disable raw
  HTML, remote resources, file access and executable TeX commands.

## Acceptance examples

| Input | Expected speech or behaviour |
| --- | --- |
| `x^2 + 3x` | “x squared plus three x” |
| `\sqrt{x+1}` | “the square root of the quantity x plus one” |
| `\sqrt{x}+1` | “the square root of x, plus one” |
| `\frac{a+b}{c+d}` | “the quantity a plus b divided by the quantity c plus d” |
| `\frac{1}{1+\frac{1}{x}}` | “one divided by the quantity one plus one over x” |
| `\int_0^1 x^2\,dx` | “the integral from zero to one of x squared, with respect to x” |
| `P(A\mid B)` | “the probability of A given B” |
| `$5 and $10`, dates, URLs and code | Preserve the text without interpreting it as math. |

## Release checks

- [ ] Replay each fixture as a whole reply and split at every character
  boundary. Check identical output, no duplicated speech and unchanged history.
- [ ] Test malformed input, Stop mid-equation, a new reply after cancellation,
  disabled speech and missing renderer dependencies.
- [ ] Run offscreen Qt tests for inline and display math, copying, source links
  and fallback text. Listen to both speech engines and verify grouping by ear.
- [ ] Compare time to first text and first spoken sentence against the current
  implementation. Run the [development checks](../README.md#development-checks).

Keep symbolic solving, answer verification and voice dictation of equations
as separate projects. This plan covers how the assistant presents an answer.
