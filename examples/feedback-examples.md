# Four synthetic Java examples for discussing feedback

These small examples were written for discussion. They are independent of the published test set. The feedback below is an illustrative answer key, with no model outputs or experimental scores.

**Task** — Implement `static int last(int[] a)` for a non-null, non-empty array. Return the last element. Use `new int[]{4, 9}` as a distinguishing example. Each row is a separate candidate method body.

| Candidate body | Expected behavior | Example feedback |
|---|---|---|
| `return a[a.length - 1];` | Returns 9 | Correct for all allowed inputs. |
| `return a[a.length - 1]` | Compile-time syntax error | The return statement needs a terminating semicolon. |
| `return a[a.length];` | Runtime exception | The largest valid index is one less than the array length. |
| `return a[0];` | Logic error, returns 4 | The code returns the first element. A one-element test would miss this error. |

For each response, ask whether the feedback identifies the right number of errors, labels each error correctly and explains the reason. Compare two comments on the last candidate. “This returns the first item” diagnoses the issue. “This returns the first item, so use a[a.length]” also introduces a new error in the proposed fix. Discuss how your rubric treats those responses.

[Study and scoring rubric](https://doi.org/10.1145/3748522.3780023)
